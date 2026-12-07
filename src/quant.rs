//! Pre-unpacked Q8_0 (32-element block: f32 scale + contiguous i8 weights) & AVX2+FMA SIMD kernels.

#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Pre-unpacked Q8_0 matrix: scales unpacked from f16->f32 ONCE at load time!
pub struct Q8Matrix {
    pub rows: usize,
    pub cols: usize,
    pub blocks_per_row: usize,
    pub scales: Vec<f32>, // [rows * blocks_per_row]
    pub qs: Vec<i8>,      // [rows * cols]
}

impl Q8Matrix {
    pub fn from_gguf_q8_0(raw: &[u8], rows: usize, cols: usize) -> Self {
        let bpr = cols / 32;
        let mut scales = Vec::with_capacity(rows * bpr);
        let mut qs = Vec::with_capacity(rows * cols);
        let row_bytes = bpr * 34;
        for r in 0..rows {
            let row = &raw[r * row_bytes..(r + 1) * row_bytes];
            for b in 0..bpr {
                let off = b * 34;
                scales.push(f16_to_f32(u16::from_le_bytes([row[off], row[off + 1]])));
                for i in 0..32 {
                    qs.push(row[off + 2 + i] as i8);
                }
            }
        }
        Self { rows, cols, blocks_per_row: bpr, scales, qs }
    }

    #[inline]
    pub fn dequant_row(&self, row: usize, out: &mut [f32]) {
        let s_base = row * self.blocks_per_row;
        let q_base = row * self.cols;
        for b in 0..self.blocks_per_row {
            let d = self.scales[s_base + b];
            let dst = &mut out[b * 32..(b + 1) * 32];
            let src = &self.qs[q_base + b * 32..q_base + (b + 1) * 32];
            for i in 0..32 {
                dst[i] = (src[i] as f32) * d;
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct Q8ActBlock {
    pub scale: f32,
    pub sum128_scaled: f32,
    pub qs: [i8; 32],
}

#[inline]
pub fn quantize_row_q8(x: &[f32], out: &mut [Q8ActBlock]) {
    for (b_idx, chunk) in x.chunks_exact(32).enumerate() {
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = amax / 127.0;
        let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
        let mut qs = [0i8; 32];
        let mut sum_i: i32 = 0;
        for i in 0..32 {
            let q = (chunk[i] * inv).round().clamp(-127.0, 127.0) as i8;
            qs[i] = q;
            sum_i += q as i32;
        }
        out[b_idx] = Q8ActBlock {
            scale,
            sum128_scaled: (sum_i as f32) * 128.0 * scale,
            qs,
        };
    }
}

#[inline(always)]
pub fn dot_q8_row(w_scales: &[f32], w_qs: &[i8], act: &[Q8ActBlock]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
        {
            return unsafe { dot_q8_row_avx512_vnni(w_scales, w_qs, act) };
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_q8_row_avx2_fma(w_scales, w_qs, act) };
        }
    }
    let mut sum = 0.0f32;
    for (b, ab) in act.iter().enumerate() {
        let mut acc: i32 = 0;
        let base = b * 32;
        for i in 0..32 {
            acc += (w_qs[base + i] as i32) * (ab.qs[i] as i32);
        }
        sum += (acc as f32) * (w_scales[b] * ab.scale);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vl", enable = "avx512vnni", enable = "avx2", enable = "fma")]
unsafe fn dot_q8_row_avx512_vnni(w_scales: &[f32], w_qs: &[i8], act: &[Q8ActBlock]) -> f32 {
    use std::arch::x86_64::*;
    let x80 = _mm256_set1_epi8(-128i8);
    let zero = _mm256_setzero_si256();
    let mut acc_f = _mm256_setzero_ps();
    let mut corr = 0.0f32;

    for (b, ab) in act.iter().enumerate() {
        let va = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
        let vw = _mm256_loadu_si256(w_qs.as_ptr().add(b * 32) as *const __m256i);
        let prod32 = _mm256_dpbusd_epi32(zero, _mm256_xor_si256(vw, x80), va);
        let prodf = _mm256_cvtepi32_ps(prod32);
        let ws = *w_scales.get_unchecked(b);
        acc_f = _mm256_fmadd_ps(prodf, _mm256_set1_ps(ws * ab.scale), acc_f);
        corr += ws * ab.sum128_scaled;
    }

    let hi = _mm256_extractf128_ps(acc_f, 1);
    let lo = _mm256_castps256_ps128(acc_f);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2)) - corr
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vl", enable = "avx512vnni", enable = "avx2", enable = "fma")]
unsafe fn dot_q8_4rows_avx512_vnni(
    ws0: &[f32], wq0: &[i8],
    ws1: &[f32], wq1: &[i8],
    ws2: &[f32], wq2: &[i8],
    ws3: &[f32], wq3: &[i8],
    act: &[Q8ActBlock],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let x80 = _mm256_set1_epi8(-128i8);
    let zero = _mm256_setzero_si256();
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut c0 = 0.0f32;
    let mut c1 = 0.0f32;
    let mut c2 = 0.0f32;
    let mut c3 = 0.0f32;

    for (b, ab) in act.iter().enumerate() {
        let va = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
        let ascl = ab.scale;
        let ac = ab.sum128_scaled;
        let off = b * 32;

        let vw0 = _mm256_loadu_si256(wq0.as_ptr().add(off) as *const __m256i);
        let p0 = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, _mm256_xor_si256(vw0, x80), va));
        let s0 = *ws0.get_unchecked(b);
        a0 = _mm256_fmadd_ps(p0, _mm256_set1_ps(s0 * ascl), a0);
        c0 += s0 * ac;

        let vw1 = _mm256_loadu_si256(wq1.as_ptr().add(off) as *const __m256i);
        let p1 = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, _mm256_xor_si256(vw1, x80), va));
        let s1 = *ws1.get_unchecked(b);
        a1 = _mm256_fmadd_ps(p1, _mm256_set1_ps(s1 * ascl), a1);
        c1 += s1 * ac;

        let vw2 = _mm256_loadu_si256(wq2.as_ptr().add(off) as *const __m256i);
        let p2 = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, _mm256_xor_si256(vw2, x80), va));
        let s2 = *ws2.get_unchecked(b);
        a2 = _mm256_fmadd_ps(p2, _mm256_set1_ps(s2 * ascl), a2);
        c2 += s2 * ac;

        let vw3 = _mm256_loadu_si256(wq3.as_ptr().add(off) as *const __m256i);
        let p3 = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, _mm256_xor_si256(vw3, x80), va));
        let s3 = *ws3.get_unchecked(b);
        a3 = _mm256_fmadd_ps(p3, _mm256_set1_ps(s3 * ascl), a3);
        c3 += s3 * ac;
    }

    #[inline(always)]
    unsafe fn hsum(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s128);
        let sums = _mm_add_ps(s128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }
    [hsum(a0) - c0, hsum(a1) - c1, hsum(a2) - c2, hsum(a3) - c3]
}

/// 4-row x 4-token register-blocked 256-bit AVX-512 VL+VNNI GEMM micro-kernel.
/// Uses 16 YMM accumulators (out of 32 available under AVX-512VL) to cut weight loads by 4x!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vl", enable = "avx512vnni", enable = "avx2", enable = "fma")]
unsafe fn dot_q8_4rows_4toks_avx512_vnni(
    ws0: &[f32], wq0: &[i8],
    ws1: &[f32], wq1: &[i8],
    ws2: &[f32], wq2: &[i8],
    ws3: &[f32], wq3: &[i8],
    act0: &[Q8ActBlock],
    act1: &[Q8ActBlock],
    act2: &[Q8ActBlock],
    act3: &[Q8ActBlock],
) -> [[f32; 4]; 4] {
    use std::arch::x86_64::*;
    let x80 = _mm256_set1_epi8(-128i8);
    let zero = _mm256_setzero_si256();

    let mut a00 = _mm256_setzero_ps();
    let mut a01 = _mm256_setzero_ps();
    let mut a02 = _mm256_setzero_ps();
    let mut a03 = _mm256_setzero_ps();
    let mut a10 = _mm256_setzero_ps();
    let mut a11 = _mm256_setzero_ps();
    let mut a12 = _mm256_setzero_ps();
    let mut a13 = _mm256_setzero_ps();
    let mut a20 = _mm256_setzero_ps();
    let mut a21 = _mm256_setzero_ps();
    let mut a22 = _mm256_setzero_ps();
    let mut a23 = _mm256_setzero_ps();
    let mut a30 = _mm256_setzero_ps();
    let mut a31 = _mm256_setzero_ps();
    let mut a32 = _mm256_setzero_ps();
    let mut a33 = _mm256_setzero_ps();

    let mut c = [[0.0f32; 4]; 4];
    let nb = act0.len();

    for b in 0..nb {
        let ab0 = act0.get_unchecked(b);
        let ab1 = act1.get_unchecked(b);
        let ab2 = act2.get_unchecked(b);
        let ab3 = act3.get_unchecked(b);
        let va0 = _mm256_loadu_si256(ab0.qs.as_ptr() as *const __m256i);
        let va1 = _mm256_loadu_si256(ab1.qs.as_ptr() as *const __m256i);
        let va2 = _mm256_loadu_si256(ab2.qs.as_ptr() as *const __m256i);
        let va3 = _mm256_loadu_si256(ab3.qs.as_ptr() as *const __m256i);
        let off = b * 32;

        macro_rules! row_4toks {
            ($r:expr, $ws:expr, $wq:expr, $acc0:expr, $acc1:expr, $acc2:expr, $acc3:expr) => {{
                let vw = _mm256_xor_si256(_mm256_loadu_si256($wq.as_ptr().add(off) as *const __m256i), x80);
                let s = *$ws.get_unchecked(b);
                $acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, vw, va0)), _mm256_set1_ps(s * ab0.scale), $acc0);
                $acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, vw, va1)), _mm256_set1_ps(s * ab1.scale), $acc1);
                $acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, vw, va2)), _mm256_set1_ps(s * ab2.scale), $acc2);
                $acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, vw, va3)), _mm256_set1_ps(s * ab3.scale), $acc3);
                c[$r][0] += s * ab0.sum128_scaled;
                c[$r][1] += s * ab1.sum128_scaled;
                c[$r][2] += s * ab2.sum128_scaled;
                c[$r][3] += s * ab3.sum128_scaled;
            }};
        }

        row_4toks!(0, ws0, wq0, a00, a01, a02, a03);
        row_4toks!(1, ws1, wq1, a10, a11, a12, a13);
        row_4toks!(2, ws2, wq2, a20, a21, a22, a23);
        row_4toks!(3, ws3, wq3, a30, a31, a32, a33);
    }

    #[inline(always)]
    unsafe fn hsum(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s128);
        let sums = _mm_add_ps(s128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }

    [
        [hsum(a00) - c[0][0], hsum(a01) - c[0][1], hsum(a02) - c[0][2], hsum(a03) - c[0][3]],
        [hsum(a10) - c[1][0], hsum(a11) - c[1][1], hsum(a12) - c[1][2], hsum(a13) - c[1][3]],
        [hsum(a20) - c[2][0], hsum(a21) - c[2][1], hsum(a22) - c[2][2], hsum(a23) - c[2][3]],
        [hsum(a30) - c[3][0], hsum(a31) - c[3][1], hsum(a32) - c[3][2], hsum(a33) - c[3][3]],
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q8_row_avx2_fma(w_scales: &[f32], w_qs: &[i8], act: &[Q8ActBlock]) -> f32 {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let mut acc_f = _mm256_setzero_ps();

    for (b, ab) in act.iter().enumerate() {
        let vw = _mm256_loadu_si256(w_qs.as_ptr().add(b * 32) as *const __m256i);
        let va = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
        let aw = _mm256_sign_epi8(vw, vw);
        let sa = _mm256_sign_epi8(va, vw);
        let prod16 = _mm256_maddubs_epi16(aw, sa);
        let prod32 = _mm256_madd_epi16(prod16, ones16);
        let prodf = _mm256_cvtepi32_ps(prod32);
        let scale = _mm256_set1_ps(*w_scales.get_unchecked(b) * ab.scale);
        acc_f = _mm256_fmadd_ps(prodf, scale, acc_f);
    }

    let hi = _mm256_extractf128_ps(acc_f, 1);
    let lo = _mm256_castps256_ps128(acc_f);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[inline]
pub fn matvec_q8(w: &Q8Matrix, act: &[Q8ActBlock], out: &mut [f32]) {
    let bpr = w.blocks_per_row;
    let cols = w.cols;
    for r in 0..w.rows {
        out[r] = dot_q8_row(
            &w.scales[r * bpr..(r + 1) * bpr],
            &w.qs[r * cols..(r + 1) * cols],
            act,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q8_4rows_avx2_fma(
    ws0: &[f32], wq0: &[i8],
    ws1: &[f32], wq1: &[i8],
    ws2: &[f32], wq2: &[i8],
    ws3: &[f32], wq3: &[i8],
    act: &[Q8ActBlock],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();

    for (b, ab) in act.iter().enumerate() {
        let va = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
        let ascl = ab.scale;
        let off = b * 32;

        let vw0 = _mm256_loadu_si256(wq0.as_ptr().add(off) as *const __m256i);
        let p0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw0, vw0), _mm256_sign_epi8(va, vw0)), ones16));
        a0 = _mm256_fmadd_ps(p0, _mm256_set1_ps(*ws0.get_unchecked(b) * ascl), a0);

        let vw1 = _mm256_loadu_si256(wq1.as_ptr().add(off) as *const __m256i);
        let p1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw1, vw1), _mm256_sign_epi8(va, vw1)), ones16));
        a1 = _mm256_fmadd_ps(p1, _mm256_set1_ps(*ws1.get_unchecked(b) * ascl), a1);

        let vw2 = _mm256_loadu_si256(wq2.as_ptr().add(off) as *const __m256i);
        let p2 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw2, vw2), _mm256_sign_epi8(va, vw2)), ones16));
        a2 = _mm256_fmadd_ps(p2, _mm256_set1_ps(*ws2.get_unchecked(b) * ascl), a2);

        let vw3 = _mm256_loadu_si256(wq3.as_ptr().add(off) as *const __m256i);
        let p3 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw3, vw3), _mm256_sign_epi8(va, vw3)), ones16));
        a3 = _mm256_fmadd_ps(p3, _mm256_set1_ps(*ws3.get_unchecked(b) * ascl), a3);
    }

    #[inline(always)]
    unsafe fn hsum(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s128);
        let sums = _mm_add_ps(s128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }
    [hsum(a0), hsum(a1), hsum(a2), hsum(a3)]
}

/// Persistent SpinPool batched matmul with 4-row register blocking (~1us barrier, ZERO OS thread spawns!).
pub fn matmul_q8_pool(pool: &crate::pool::SpinPool, w: &Q8Matrix, acts: &[Vec<Q8ActBlock>], outs: &mut [Vec<f32>]) {
    let bsz = acts.len();
    if bsz == 0 {
        return;
    }
    let bpr = w.blocks_per_row;
    let cols = w.cols;
    let rows = w.rows;

    let out_ptrs: Vec<usize> = outs.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
    let out_ptrs_ref = &out_ptrs;
    #[cfg(target_arch = "x86_64")]
    let has_avx512_vnni = is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512vnni");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx512_vnni = false;
    #[cfg(target_arch = "x86_64")]
    let has_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2_fma = false;

    pool.run(|tid, n_threads| {
        let chunk = ((rows + n_threads - 1) / n_threads + 3) & !3; // multiple of 4
        let r_start = (tid * chunk).min(rows);
        let r_end = (r_start + chunk).min(rows);
        let mut r = r_start;
        #[cfg(target_arch = "x86_64")]
        if has_avx512_vnni {
            while r + 4 <= r_end {
                let ws0 = &w.scales[r * bpr..(r + 1) * bpr];
                let wq0 = &w.qs[r * cols..(r + 1) * cols];
                let ws1 = &w.scales[(r + 1) * bpr..(r + 2) * bpr];
                let wq1 = &w.qs[(r + 1) * cols..(r + 2) * cols];
                let ws2 = &w.scales[(r + 2) * bpr..(r + 3) * bpr];
                let wq2 = &w.qs[(r + 2) * cols..(r + 3) * cols];
                let ws3 = &w.scales[(r + 3) * bpr..(r + 4) * bpr];
                let wq3 = &w.qs[(r + 3) * cols..(r + 4) * cols];
                let mut b = 0usize;
                while b + 4 <= bsz {
                    let res = unsafe {
                        dot_q8_4rows_4toks_avx512_vnni(
                            ws0, wq0, ws1, wq1, ws2, wq2, ws3, wq3,
                            &acts[b], &acts[b + 1], &acts[b + 2], &acts[b + 3],
                        )
                    };
                    unsafe {
                        for t in 0..4 {
                            let p = (out_ptrs_ref[b + t] as *mut f32).add(r);
                            *p = res[0][t];
                            *p.add(1) = res[1][t];
                            *p.add(2) = res[2][t];
                            *p.add(3) = res[3][t];
                        }
                    }
                    b += 4;
                }
                while b < bsz {
                    let res = unsafe { dot_q8_4rows_avx512_vnni(ws0, wq0, ws1, wq1, ws2, wq2, ws3, wq3, &acts[b]) };
                    unsafe {
                        let p = (out_ptrs_ref[b] as *mut f32).add(r);
                        *p = res[0];
                        *p.add(1) = res[1];
                        *p.add(2) = res[2];
                        *p.add(3) = res[3];
                    }
                    b += 1;
                }
                r += 4;
            }
        } else if has_avx2_fma {
            while r + 4 <= r_end {
                let ws0 = &w.scales[r * bpr..(r + 1) * bpr];
                let wq0 = &w.qs[r * cols..(r + 1) * cols];
                let ws1 = &w.scales[(r + 1) * bpr..(r + 2) * bpr];
                let wq1 = &w.qs[(r + 1) * cols..(r + 2) * cols];
                let ws2 = &w.scales[(r + 2) * bpr..(r + 3) * bpr];
                let wq2 = &w.qs[(r + 2) * cols..(r + 3) * cols];
                let ws3 = &w.scales[(r + 3) * bpr..(r + 4) * bpr];
                let wq3 = &w.qs[(r + 3) * cols..(r + 4) * cols];
                for b in 0..bsz {
                    let res = unsafe { dot_q8_4rows_avx2_fma(ws0, wq0, ws1, wq1, ws2, wq2, ws3, wq3, &acts[b]) };
                    unsafe {
                        let p = (out_ptrs_ref[b] as *mut f32).add(r);
                        *p = res[0];
                        *p.add(1) = res[1];
                        *p.add(2) = res[2];
                        *p.add(3) = res[3];
                    }
                }
                r += 4;
            }
        }
        while r < r_end {
            let ws = &w.scales[r * bpr..(r + 1) * bpr];
            let wq = &w.qs[r * cols..(r + 1) * cols];
            for b in 0..bsz {
                let val = dot_q8_row(ws, wq, &acts[b]);
                unsafe {
                    *(out_ptrs_ref[b] as *mut f32).add(r) = val;
                }
            }
            r += 1;
        }
    });
}

/// 8-thread parallel batched matmul (reads each weight row from L3 ONCE for all B tokens!).
pub fn matmul_q8_parallel(w: &Q8Matrix, acts: &[Vec<Q8ActBlock>], outs: &mut [Vec<f32>]) {
    let bsz = acts.len();
    if bsz == 0 {
        return;
    }
    let bpr = w.blocks_per_row;
    let cols = w.cols;
    let rows = w.rows;
    let n_threads = 8usize;
    let chunk = (rows + n_threads - 1) / n_threads;

    let mut flat = vec![0.0f32; rows * bsz];
    std::thread::scope(|s| {
        for (t_idx, flat_chunk) in flat.chunks_mut(chunk * bsz).enumerate() {
            let r_start = t_idx * chunk;
            let r_cnt = flat_chunk.len() / bsz;
            s.spawn(move || {
                for i in 0..r_cnt {
                    let r = r_start + i;
                    let ws = &w.scales[r * bpr..(r + 1) * bpr];
                    let wq = &w.qs[r * cols..(r + 1) * cols];
                    for b in 0..bsz {
                        flat_chunk[i * bsz + b] = dot_q8_row(ws, wq, &acts[b]);
                    }
                }
            });
        }
    });
    for b in 0..bsz {
        for r in 0..rows {
            outs[b][r] = flat[r * bsz + b];
        }
    }
}

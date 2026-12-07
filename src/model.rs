//! `dashi.rs` Transformer runtime with Pre-Unpacked Q8_0, Shared-KV Ring Buffer & Sparse lm_head.

use crate::gguf::{GgufFile, GgufMeta};
use crate::pool::SpinPool;
use crate::quant::{dot_q8_row, matmul_q8_pool, matvec_q8, quantize_row_q8, Q8ActBlock, Q8Matrix};
use std::path::Path;

struct LayerWeights {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    wq: Q8Matrix,
    wk: Q8Matrix,
    wv: Q8Matrix,
    wo: Q8Matrix,
    w_gate: Q8Matrix,
    w_up: Q8Matrix,
    w_down: Q8Matrix,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ScoreOptions {
    /// Skip full-vocab lm_head & log_softmax on Trie root node (node 0, shared by all candidates).
    /// Candidate differences and rankings are 100% mathematically identical (zero accuracy loss).
    pub skip_root_lse: bool,
    /// Self-normalization mode (Devlin et al., ACL 2014): skip ALL full-vocab lm_head & log_softmax,
    /// evaluating ONLY sparse dot_q8_row for each candidate's actual target tokens.
    pub self_norm: bool,
    /// Constant shift C subtracted from each token logit in self_norm mode (e.g. ~9.0 for ln(8704)).
    pub self_norm_shift: f32,
    /// Optional loop count override (0 = use model.meta.n_loops).
    pub max_loops: usize,
    /// Problem-level early-exit margin on (top1 - top2) for looped models (0.0 = disabled).
    pub early_exit_margin: f32,
    /// Earliest 1-based loop allowed to trigger early exit (0 defaults to 2).
    pub early_exit_min_loop: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CandScoreDetail {
    pub total_lp: f32,
    pub surf_sum: f32,
    pub eos_lp: f32,
    pub min_tok_lp: f32,
}

#[derive(Clone)]
pub struct KvCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub len: usize,
    pub max_seq: usize,
    pub kv_dim: usize,
}

impl KvCache {
    pub fn new(meta: &GgufMeta) -> Self {
        let kv_dim = meta.n_kv_heads * (meta.d_model / meta.n_heads);
        let total = meta.n_eff_layers() * meta.max_seq_len * kv_dim;
        Self {
            k: vec![0.0; total],
            v: vec![0.0; total],
            len: 0,
            max_seq: meta.max_seq_len,
            kv_dim,
        }
    }

    pub fn with_max_seq(meta: &GgufMeta, max_seq: usize) -> Self {
        let hd = meta.d_model / meta.n_heads;
        let kv_dim = meta.n_kv_heads * hd;
        let total = meta.n_eff_layers() * max_seq * kv_dim;
        Self {
            k: vec![0.0; total],
            v: vec![0.0; total],
            len: 0,
            max_seq,
            kv_dim,
        }
    }

    pub fn ensure_capacity(&mut self, n_layers: usize, required_seq: usize) {
        if required_seq <= self.max_seq {
            return;
        }
        let new_max = required_seq.next_power_of_two();
        let mut new_k = vec![0.0f32; n_layers * new_max * self.kv_dim];
        let mut new_v = vec![0.0f32; n_layers * new_max * self.kv_dim];
        let copy_elems = self.len * self.kv_dim;
        if copy_elems > 0 {
            for l in 0..n_layers {
                let old_off = l * self.max_seq * self.kv_dim;
                let new_off = l * new_max * self.kv_dim;
                new_k[new_off..new_off + copy_elems]
                    .copy_from_slice(&self.k[old_off..old_off + copy_elems]);
                new_v[new_off..new_off + copy_elems]
                    .copy_from_slice(&self.v[old_off..old_off + copy_elems]);
            }
        }
        self.k = new_k;
        self.v = new_v;
        self.max_seq = new_max;
    }

    #[inline(always)]
    pub fn rewind(&mut self, n: usize) {
        self.len = self.len.saturating_sub(n);
    }

    #[inline(always)]
    pub fn set_len(&mut self, len: usize) {
        self.len = len.min(self.max_seq);
    }
}

pub struct BatchScratch {
    pub xs: Vec<Vec<f32>>,
    pub x0s: Vec<Vec<f32>>,
    pub xbs: Vec<Vec<f32>>,
    pub emb_buf: Vec<Vec<f32>>,
    pub qs: Vec<Vec<f32>>,
    pub ks: Vec<Vec<f32>>,
    pub vs: Vec<Vec<f32>>,
    pub att_out: Vec<Vec<f32>>,
    pub hbs: Vec<Vec<f32>>,
    pub hb2s: Vec<Vec<f32>>,
    pub acts_d: Vec<Vec<Q8ActBlock>>,
    pub acts_emb: Vec<Vec<Q8ActBlock>>,
    pub acts_ff: Vec<Vec<Q8ActBlock>>,
    pub logits: Vec<Vec<f32>>,
    pub lse: Vec<f32>,
}

impl BatchScratch {
    pub fn new(meta: &GgufMeta, init_cap: usize) -> Self {
        let mut s = Self {
            xs: Vec::new(),
            x0s: Vec::new(),
            xbs: Vec::new(),
            emb_buf: Vec::new(),
            qs: Vec::new(),
            ks: Vec::new(),
            vs: Vec::new(),
            att_out: Vec::new(),
            hbs: Vec::new(),
            hb2s: Vec::new(),
            acts_d: Vec::new(),
            acts_emb: Vec::new(),
            acts_ff: Vec::new(),
            logits: Vec::new(),
            lse: Vec::new(),
        };
        s.ensure_cap(meta, init_cap, false);
        s
    }

    pub fn ensure_cap(&mut self, meta: &GgufMeta, bsz: usize, need_logits: bool) {
        let d = meta.d_model;
        let ff = meta.d_ff;
        let lm_cols = if meta.d_emb_pad > 0 { meta.d_emb_pad } else { d };
        let kv_dim = meta.n_kv_heads * (d / meta.n_heads);
        let d_blocks = d / 32;
        let emb_blocks = lm_cols / 32;
        let ff_blocks = ff / 32;
        while self.xs.len() < bsz {
            self.xs.push(vec![0.0; d]);
            self.x0s.push(vec![0.0; d]);
            self.xbs.push(vec![0.0; d]);
            self.emb_buf.push(vec![0.0; lm_cols]);
            self.qs.push(vec![0.0; d]);
            self.ks.push(vec![0.0; kv_dim]);
            self.vs.push(vec![0.0; kv_dim]);
            self.att_out.push(vec![0.0; d]);
            self.hbs.push(vec![0.0; ff]);
            self.hb2s.push(vec![0.0; ff]);
            self.acts_d.push(vec![Q8ActBlock { scale: 0.0, sum128_scaled: 0.0, qs: [0; 32] }; d_blocks]);
            self.acts_emb.push(vec![Q8ActBlock { scale: 0.0, sum128_scaled: 0.0, qs: [0; 32] }; emb_blocks]);
            self.acts_ff.push(vec![Q8ActBlock { scale: 0.0, sum128_scaled: 0.0, qs: [0; 32] }; ff_blocks]);
        }
        if need_logits {
            while self.logits.len() < bsz {
                self.logits.push(vec![0.0; meta.vocab_size]);
            }
            if self.lse.len() < bsz {
                self.lse.resize(bsz, 0.0);
            }
        }
    }
}

pub struct Scratch {
    x: Vec<f32>,
    x0: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    emb_buf: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    act_d: Vec<Q8ActBlock>,
    act_emb: Vec<Q8ActBlock>,
    act_ff: Vec<Q8ActBlock>,
}

impl Scratch {
    pub fn new(meta: &GgufMeta) -> Self {
        let lm_cols = if meta.d_emb_pad > 0 { meta.d_emb_pad } else { meta.d_model };
        Self {
            x: vec![0.0; meta.d_model],
            x0: vec![0.0; meta.d_model],
            xb: vec![0.0; meta.d_model],
            xb2: vec![0.0; meta.d_model],
            emb_buf: vec![0.0; lm_cols],
            q: vec![0.0; meta.d_model],
            k: vec![0.0; meta.d_model],
            v: vec![0.0; meta.d_model],
            att: vec![0.0; meta.max_seq_len],
            hb: vec![0.0; meta.d_ff],
            hb2: vec![0.0; meta.d_ff],
            act_d: vec![Q8ActBlock { scale: 0.0, sum128_scaled: 0.0, qs: [0; 32] }; meta.d_model / 32],
            act_emb: vec![Q8ActBlock { scale: 0.0, sum128_scaled: 0.0, qs: [0; 32] }; lm_cols / 32],
            act_ff: vec![Q8ActBlock { scale: 0.0, sum128_scaled: 0.0, qs: [0; 32] }; meta.d_ff / 32],
        }
    }
}

pub struct DashiModel {
    pub meta: GgufMeta,
    tok_emb: Q8Matrix,
    emb_proj: Option<Vec<f32>>, // row-major [d_model, d_emb_pad] when factorized
    loop_emb: Option<Vec<f32>>, // row-major [n_loops, d_model] when looped
    output_norm: Vec<f32>,
    layers: Vec<LayerWeights>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

impl DashiModel {
    pub fn load_gguf(path: impl AsRef<Path>) -> Result<Self, String> {
        let gguf = GgufFile::load(path)?;
        let meta = gguf.meta.clone();
        let d = meta.d_model;
        let ff = meta.d_ff;
        let hd = d / meta.n_heads;
        let kv_dim = meta.n_kv_heads * hd;
        let lm_cols = if meta.d_emb_pad > 0 { meta.d_emb_pad } else { d };

        let tok_emb = Q8Matrix::from_gguf_q8_0(gguf.tensor_bytes("token_embd.weight"), meta.vocab_size, lm_cols);
        let emb_proj = if meta.d_emb_pad > 0 && gguf.has_tensor("emb_proj.weight") {
            Some(gguf.tensor_f32("emb_proj.weight", d * meta.d_emb_pad))
        } else {
            None
        };
        let loop_emb = if meta.n_loops > 1 && gguf.has_tensor("loop_emb.weight") {
            Some(gguf.tensor_f32("loop_emb.weight", meta.n_loops * d))
        } else {
            None
        };
        let output_norm = gguf.tensor_f32("output_norm.weight", d);

        let mut layers = Vec::with_capacity(meta.n_layers);
        for i in 0..meta.n_layers {
            let attn_norm = gguf.tensor_f32(&format!("blk.{i}.attn_norm.weight"), d);
            let ffn_norm = gguf.tensor_f32(&format!("blk.{i}.ffn_norm.weight"), d);
            let wq = Q8Matrix::from_gguf_q8_0(gguf.tensor_bytes(&format!("blk.{i}.attn_q.weight")), d, d);
            let wk = Q8Matrix::from_gguf_q8_0(gguf.tensor_bytes(&format!("blk.{i}.attn_k.weight")), kv_dim, d);
            let wv = Q8Matrix::from_gguf_q8_0(gguf.tensor_bytes(&format!("blk.{i}.attn_v.weight")), kv_dim, d);
            let wo = Q8Matrix::from_gguf_q8_0(gguf.tensor_bytes(&format!("blk.{i}.attn_output.weight")), d, d);
            let w_gate = Q8Matrix::from_gguf_q8_0(gguf.tensor_bytes(&format!("blk.{i}.ffn_gate.weight")), ff, d);
            let w_up = Q8Matrix::from_gguf_q8_0(gguf.tensor_bytes(&format!("blk.{i}.ffn_up.weight")), ff, d);
            let w_down = Q8Matrix::from_gguf_q8_0(gguf.tensor_bytes(&format!("blk.{i}.ffn_down.weight")), d, ff);
            layers.push(LayerWeights { attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down });
        }

        let half = hd / 2;
        let mut rope_cos = vec![0.0f32; meta.max_seq_len * half];
        let mut rope_sin = vec![0.0f32; meta.max_seq_len * half];
        for pos in 0..meta.max_seq_len {
            for j in 0..half {
                let freq = 1.0f32 / meta.rope_theta.powf((2 * j) as f32 / hd as f32);
                let ang = pos as f32 * freq;
                rope_cos[pos * half + j] = ang.cos();
                rope_sin[pos * half + j] = ang.sin();
            }
        }

        Ok(Self { meta, tok_emb, emb_proj, loop_emb, output_norm, layers, rope_cos, rope_sin })
    }

    #[inline]
    fn embed_token_into(&self, token_id: usize, out: &mut [f32], emb_tmp: &mut [f32]) {
        if let Some(proj) = &self.emb_proj {
            let dp = self.meta.d_emb_pad;
            let d = self.meta.d_model;
            self.tok_emb.dequant_row(token_id, &mut emb_tmp[..dp]);
            for r in 0..d {
                out[r] = dot_f32_simd(&proj[r * dp..(r + 1) * dp], &emb_tmp[..dp]);
            }
        } else {
            self.tok_emb.dequant_row(token_id, out);
        }
    }

    #[inline]
    fn project_to_lm_act(&self, h_norm: &[f32], emb_tmp: &mut [f32], act_out: &mut [Q8ActBlock]) {
        if let Some(proj) = &self.emb_proj {
            let dp = self.meta.d_emb_pad;
            let d = self.meta.d_model;
            emb_tmp[..dp].fill(0.0);
            for r in 0..d {
                axpy_f32_simd(&mut emb_tmp[..dp], &proj[r * dp..(r + 1) * dp], h_norm[r]);
            }
            quantize_row_q8(&emb_tmp[..dp], act_out);
        } else {
            quantize_row_q8(h_norm, act_out);
        }
    }

    pub fn forward_token(&self, token_id: usize, kv: &mut KvCache, s: &mut Scratch) {
        let d = self.meta.d_model;
        let ff = self.meta.d_ff;
        let n_heads = self.meta.n_heads;
        let n_phys = self.meta.n_layers;
        let n_loops = self.meta.n_loops.max(1);
        let hd = d / n_heads;
        let half = hd / 2;
        let pos = kv.len;

        self.embed_token_into(token_id, &mut s.x, &mut s.emb_buf);
        if n_loops > 1 {
            s.x0.copy_from_slice(&s.x);
        }

        let cos = &self.rope_cos[pos * half..(pos + 1) * half];
        let sin = &self.rope_sin[pos * half..(pos + 1) * half];
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();

        for lp in 0..n_loops {
            if lp > 0 {
                for i in 0..d {
                    s.x[i] += s.x0[i];
                }
            }
            if let Some(le) = &self.loop_emb {
                let off = lp * d;
                for i in 0..d {
                    s.x[i] += le[off + i];
                }
            }
            for (phys_l, layer) in self.layers.iter().enumerate() {
                let l_idx = lp * n_phys + phys_l;
                rmsnorm(&s.x, &layer.attn_norm, self.meta.rms_norm_eps, &mut s.xb);
                quantize_row_q8(&s.xb, &mut s.act_d);

                matvec_q8(&layer.wq, &s.act_d, &mut s.q);
                matvec_q8(&layer.wk, &s.act_d, &mut s.k[..kv.kv_dim]);
                matvec_q8(&layer.wv, &s.act_d, &mut s.v[..kv.kv_dim]);

                for h in 0..n_heads {
                    let base = h * hd;
                    for j in 0..half {
                        let q0 = s.q[base + 2 * j];
                        let q1 = s.q[base + 2 * j + 1];
                        s.q[base + 2 * j] = q0 * cos[j] - q1 * sin[j];
                        s.q[base + 2 * j + 1] = q1 * cos[j] + q0 * sin[j];
                    }
                }
                for h in 0..self.meta.n_kv_heads {
                    let base = h * hd;
                    for j in 0..half {
                        let k0 = s.k[base + 2 * j];
                        let k1 = s.k[base + 2 * j + 1];
                        s.k[base + 2 * j] = k0 * cos[j] - k1 * sin[j];
                        s.k[base + 2 * j + 1] = k1 * cos[j] + k0 * sin[j];
                    }
                }

                let layer_off = l_idx * kv.max_seq * kv.kv_dim;
                let dst_off = layer_off + pos * kv.kv_dim;
                kv.k[dst_off..dst_off + kv.kv_dim].copy_from_slice(&s.k[..kv.kv_dim]);
                kv.v[dst_off..dst_off + kv.kv_dim].copy_from_slice(&s.v[..kv.kv_dim]);

                let heads_per_kv = n_heads / self.meta.n_kv_heads;
                for h in 0..n_heads {
                    let qh = &s.q[h * hd..(h + 1) * hd];
                    let kvh = (h / heads_per_kv) * hd;
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..=pos {
                        let kh = &kv.k[layer_off + t * kv.kv_dim + kvh..layer_off + t * kv.kv_dim + kvh + hd];
                        let sc = dot_f32_simd(qh, kh) * inv_sqrt_hd;
                        s.att[t] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for t in 0..=pos {
                        let e = (s.att[t] - max_s).exp();
                        s.att[t] = e;
                        sum_e += e;
                    }
                    let inv_sum = 1.0f32 / sum_e;
                    let out_h = &mut s.xb2[h * hd..(h + 1) * hd];
                    out_h.fill(0.0);
                    for t in 0..=pos {
                        let w = s.att[t] * inv_sum;
                        let vh = &kv.v[layer_off + t * kv.kv_dim + kvh..layer_off + t * kv.kv_dim + kvh + hd];
                        axpy_f32_simd(out_h, vh, w);
                    }
                }

                quantize_row_q8(&s.xb2, &mut s.act_d);
                matvec_q8(&layer.wo, &s.act_d, &mut s.xb);
                for i in 0..d {
                    s.x[i] += s.xb[i];
                }

                rmsnorm(&s.x, &layer.ffn_norm, self.meta.rms_norm_eps, &mut s.xb);
                quantize_row_q8(&s.xb, &mut s.act_d);
                matvec_q8(&layer.w_gate, &s.act_d, &mut s.hb);
                matvec_q8(&layer.w_up, &s.act_d, &mut s.hb2);
                for i in 0..ff {
                    let g = s.hb[i];
                    s.hb[i] = (g / (1.0 + (-g).exp())) * s.hb2[i];
                }
                quantize_row_q8(&s.hb, &mut s.act_ff);
                matvec_q8(&layer.w_down, &s.act_ff, &mut s.xb);
                for i in 0..d {
                    s.x[i] += s.xb[i];
                }
            }
        }

        kv.len = pos + 1;
        rmsnorm(&s.x, &self.output_norm, self.meta.rms_norm_eps, &mut s.xb);
    }

    /// Persistent SpinPool batched forward for prefix prefill & diff-span scoring (ZERO OS thread spawns!).
    pub fn forward_batch(&self, pool: &SpinPool, tokens: &[usize], kv: &mut KvCache, out_hiddens: &mut [Vec<f32>]) {
        let mut bs = BatchScratch::new(&self.meta, 0);
        self.forward_batch_with_scratch(pool, tokens, kv, out_hiddens, &mut bs);
    }

    pub fn forward_batch_with_scratch(
        &self,
        pool: &SpinPool,
        tokens: &[usize],
        kv: &mut KvCache,
        out_hiddens: &mut [Vec<f32>],
        bs: &mut BatchScratch,
    ) {
        let bsz = tokens.len();
        if bsz == 0 {
            return;
        }
        let d = self.meta.d_model;
        let ff = self.meta.d_ff;
        let n_heads = self.meta.n_heads;
        let n_phys = self.meta.n_layers;
        let n_loops = self.meta.n_loops.max(1);
        let hd = d / n_heads;
        let half = hd / 2;
        let start_pos = kv.len;
        assert!(
            start_pos + bsz <= self.meta.max_seq_len,
            "dashi: sequence length {} exceeds model max_seq_len {}",
            start_pos + bsz,
            self.meta.max_seq_len
        );
        kv.ensure_capacity(self.meta.n_eff_layers(), start_pos + bsz);
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();

        let d_blocks = d / 32;
        let ff_blocks = ff / 32;
        bs.ensure_cap(&self.meta, bsz, false);
        let xs = &mut bs.xs[..bsz];
        let x0s = &mut bs.x0s[..bsz];
        let emb_buf = &mut bs.emb_buf[..bsz];
        for (b, &tid) in tokens.iter().enumerate() {
            self.embed_token_into(tid, &mut xs[b], &mut emb_buf[b]);
            if n_loops > 1 {
                x0s[b].copy_from_slice(&xs[b]);
            }
        }
        let xbs = &mut bs.xbs[..bsz];
        let qs = &mut bs.qs[..bsz];
        let ks = &mut bs.ks[..bsz];
        let vs = &mut bs.vs[..bsz];
        let att_out = &mut bs.att_out[..bsz];
        let hbs = &mut bs.hbs[..bsz];
        let hb2s = &mut bs.hb2s[..bsz];
        let acts_d = &mut bs.acts_d[..bsz];
        let acts_ff = &mut bs.acts_ff[..bsz];

        let xs_ptrs: Vec<usize> = xs.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let xbs_ptrs: Vec<usize> = xbs.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let att_out_ptrs: Vec<usize> = att_out.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let hbs_ptrs: Vec<usize> = hbs.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let acts_d_ptrs: Vec<usize> = acts_d.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let acts_ff_ptrs: Vec<usize> = acts_ff.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let eps = self.meta.rms_norm_eps;

        for lp in 0..n_loops {
            if lp > 0 {
                for b in 0..bsz {
                    let x = unsafe { std::slice::from_raw_parts_mut(xs_ptrs[b] as *mut f32, d) };
                    for i in 0..d {
                        x[i] += x0s[b][i];
                    }
                }
            }
            if let Some(le) = &self.loop_emb {
                let off = lp * d;
                for b in 0..bsz {
                    let x = unsafe { std::slice::from_raw_parts_mut(xs_ptrs[b] as *mut f32, d) };
                    for i in 0..d {
                        x[i] += le[off + i];
                    }
                }
            }
            for (phys_l, layer) in self.layers.iter().enumerate() {
                let l_idx = lp * n_phys + phys_l;
            let xs_p = &xs_ptrs;
            let xbs_p = &xbs_ptrs;
            let ad_p = &acts_d_ptrs;
            let attn_norm = &layer.attn_norm;
            pool.run(|tid, n_threads| {
                let mut b = tid;
                while b < bsz {
                    unsafe {
                        let x = std::slice::from_raw_parts(xs_p[b] as *const f32, d);
                        let xb = std::slice::from_raw_parts_mut(xbs_p[b] as *mut f32, d);
                        let ad = std::slice::from_raw_parts_mut(ad_p[b] as *mut Q8ActBlock, d_blocks);
                        rmsnorm(x, attn_norm, eps, xb);
                        quantize_row_q8(xb, ad);
                    }
                    b += n_threads;
                }
            });
            matmul_q8_pool(pool, &layer.wq, acts_d, qs);
            matmul_q8_pool(pool, &layer.wk, acts_d, ks);
            matmul_q8_pool(pool, &layer.wv, acts_d, vs);

            let layer_off = l_idx * kv.max_seq * kv.kv_dim;
            let heads_per_kv = n_heads / self.meta.n_kv_heads;

            // Pass A: RoPE + write KV cache
            for b in 0..bsz {
                let pos = start_pos + b;
                let cos = &self.rope_cos[pos * half..(pos + 1) * half];
                let sin = &self.rope_sin[pos * half..(pos + 1) * half];
                for h in 0..n_heads {
                    let base = h * hd;
                    for j in 0..half {
                        let q0 = qs[b][base + 2 * j];
                        let q1 = qs[b][base + 2 * j + 1];
                        qs[b][base + 2 * j] = q0 * cos[j] - q1 * sin[j];
                        qs[b][base + 2 * j + 1] = q1 * cos[j] + q0 * sin[j];
                    }
                }
                for h in 0..self.meta.n_kv_heads {
                    let base = h * hd;
                    for j in 0..half {
                        let k0 = ks[b][base + 2 * j];
                        let k1 = ks[b][base + 2 * j + 1];
                        ks[b][base + 2 * j] = k0 * cos[j] - k1 * sin[j];
                        ks[b][base + 2 * j + 1] = k1 * cos[j] + k0 * sin[j];
                    }
                }
                let dst_off = layer_off + pos * kv.kv_dim;
                kv.k[dst_off..dst_off + kv.kv_dim].copy_from_slice(&ks[b]);
                kv.v[dst_off..dst_off + kv.kv_dim].copy_from_slice(&vs[b]);
            }

            // Pass B: Parallel causal SIMD attention
            let qs_ref = &qs;
            let kv_k_ref = &kv.k;
            let kv_v_ref = &kv.v;
            let kv_dim = kv.kv_dim;
            let att_out_ptrs_ref = &att_out_ptrs;
            let acts_d_ptrs_ref = &acts_d_ptrs;

            pool.run(|tid, n_threads| {
                let mut att_buf = vec![0.0f32; start_pos + bsz];
                let mut b = tid;
                while b < bsz {
                    let pos = start_pos + b;
                    let out_slice = unsafe { std::slice::from_raw_parts_mut(att_out_ptrs_ref[b] as *mut f32, d) };
                    for h in 0..n_heads {
                        let qh = &qs_ref[b][h * hd..(h + 1) * hd];
                        let kvh = (h / heads_per_kv) * hd;
                        let mut max_s = f32::NEG_INFINITY;
                        for t in 0..=pos {
                            let kh = &kv_k_ref[layer_off + t * kv_dim + kvh..layer_off + t * kv_dim + kvh + hd];
                            let sc = dot_f32_simd(qh, kh) * inv_sqrt_hd;
                            att_buf[t] = sc;
                            if sc > max_s {
                                max_s = sc;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for t in 0..=pos {
                            let e = (att_buf[t] - max_s).exp();
                            att_buf[t] = e;
                            sum_e += e;
                        }
                        let inv_sum = 1.0f32 / sum_e;
                        let out_h = &mut out_slice[h * hd..(h + 1) * hd];
                        out_h.fill(0.0);
                        for t in 0..=pos {
                            let w = att_buf[t] * inv_sum;
                            let vh = &kv_v_ref[layer_off + t * kv_dim + kvh..layer_off + t * kv_dim + kvh + hd];
                            axpy_f32_simd(out_h, vh, w);
                        }
                    }
                    let act_slice = unsafe {
                        std::slice::from_raw_parts_mut(acts_d_ptrs_ref[b] as *mut Q8ActBlock, d_blocks)
                    };
                    quantize_row_q8(out_slice, act_slice);
                    b += n_threads;
                }
            });
            matmul_q8_pool(pool, &layer.wo, acts_d, xbs);
            let ffn_norm = &layer.ffn_norm;
            pool.run(|tid, n_threads| {
                let mut b = tid;
                while b < bsz {
                    unsafe {
                        let x = std::slice::from_raw_parts_mut(xs_p[b] as *mut f32, d);
                        let xb = std::slice::from_raw_parts_mut(xbs_p[b] as *mut f32, d);
                        let ad = std::slice::from_raw_parts_mut(ad_p[b] as *mut Q8ActBlock, d_blocks);
                        for i in 0..d {
                            x[i] += xb[i];
                        }
                        rmsnorm(x, ffn_norm, eps, xb);
                        quantize_row_q8(xb, ad);
                    }
                    b += n_threads;
                }
            });
            matmul_q8_pool(pool, &layer.w_gate, acts_d, hbs);
            matmul_q8_pool(pool, &layer.w_up, acts_d, hb2s);
            let hbs_p = &hbs_ptrs;
            let hb2s_ref = &hb2s;
            let aff_p = &acts_ff_ptrs;
            pool.run(|tid, n_threads| {
                let mut b = tid;
                while b < bsz {
                    unsafe {
                        let hb = std::slice::from_raw_parts_mut(hbs_p[b] as *mut f32, ff);
                        let hb2 = &hb2s_ref[b];
                        let af = std::slice::from_raw_parts_mut(aff_p[b] as *mut Q8ActBlock, ff_blocks);
                        for i in 0..ff {
                            let g = hb[i];
                            hb[i] = (g / (1.0 + (-g).exp())) * hb2[i];
                        }
                        quantize_row_q8(hb, af);
                    }
                    b += n_threads;
                }
            });
            matmul_q8_pool(pool, &layer.w_down, acts_ff, xbs);
            pool.run(|tid, n_threads| {
                let mut b = tid;
                while b < bsz {
                    unsafe {
                        let x = std::slice::from_raw_parts_mut(xs_p[b] as *mut f32, d);
                        let xb = std::slice::from_raw_parts(xbs_p[b] as *const f32, d);
                        for i in 0..d {
                            x[i] += xb[i];
                        }
                    }
                    b += n_threads;
                }
            });
            }
        }

        kv.len = start_pos + bsz;
        if !out_hiddens.is_empty() {
            for b in 0..bsz {
                rmsnorm(&xs[b], &self.output_norm, self.meta.rms_norm_eps, &mut out_hiddens[b]);
            }
        }
    }

    #[inline]
    pub fn sparse_logits(&self, s: &mut Scratch, token_ids: &[usize], out: &mut [f32]) {
        self.project_to_lm_act(&s.xb, &mut s.emb_buf, &mut s.act_emb);
        let bpr = self.tok_emb.blocks_per_row;
        let cols = self.tok_emb.cols;
        for (i, &tid) in token_ids.iter().enumerate() {
            out[i] = dot_q8_row(
                &self.tok_emb.scales[tid * bpr..(tid + 1) * bpr],
                &self.tok_emb.qs[tid * cols..(tid + 1) * cols],
                &s.act_emb,
            );
        }
    }

    pub fn full_logits(&self, s: &mut Scratch, out: &mut [f32]) {
        self.project_to_lm_act(&s.xb, &mut s.emb_buf, &mut s.act_emb);
        matvec_q8(&self.tok_emb, &s.act_emb, out);
    }

    pub fn logits_from_hidden(&self, hidden: &[f32], s: &mut Scratch, out: &mut [f32]) {
        self.project_to_lm_act(hidden, &mut s.emb_buf, &mut s.act_emb);
        matvec_q8(&self.tok_emb, &s.act_emb, out);
    }

    /// Exact candidate-isolated batched scoring with shared prefix KV, parallel attention,
    /// parallel `lm_head`, and exact `log_softmax`.
    ///
    /// - `prefix_tokens`: `[p_0, ..., p_{Lp-1}]` (must have len >= 2; `p_0..p_{Lp-2}` are prefilled into `kv`,
    ///   and `p_{Lp-1}` is the first input token of every candidate).
    /// - `candidates`: slice of target token sequences (each including trailing `eos_id`).
    /// Returns `(prefill_ms, score_ms, candidate_log_probs)`.
    pub fn score_candidates_pool(
        &self,
        pool: &SpinPool,
        prefix_tokens: &[usize],
        candidates: &[Vec<usize>],
        kv: &mut KvCache,
    ) -> Vec<f32> {
        let mut scratch = BatchScratch::new(&self.meta, 0);
        self.score_candidates_pool_with_scratch(pool, prefix_tokens, candidates, kv, &mut scratch)
    }

    /// Zero-allocation version of `score_candidates_pool` reusing `BatchScratch` across calls.
    pub fn score_candidates_pool_with_scratch(
        &self,
        pool: &SpinPool,
        prefix_tokens: &[usize],
        candidates: &[Vec<usize>],
        kv: &mut KvCache,
        bs: &mut BatchScratch,
    ) -> Vec<f32> {
        let (details, _) = self.score_candidates_detailed_with_opts(
            pool,
            prefix_tokens,
            candidates,
            kv,
            bs,
            ScoreOptions::default(),
        );
        details.into_iter().map(|d| d.total_lp).collect()
    }

    /// Full-featured candidate scorer supporting:
    /// - Native Looped Transformers (`n_loops`, `loop_emb`, input-injection residual `x = x + x0`)
    /// - Factorized `lm_head` (`d_emb_pad`)
    /// - Zero-loss Trie Root-Node normalization skip (`opts.skip_root_lse`)
    /// - Self-Normalization sparse-only mode (`opts.self_norm`)
    /// - Problem-level Early-Exit (`opts.early_exit_margin`, `opts.early_exit_min_loop`)
    /// Returns `(Vec<CandScoreDetail>, loops_executed)`.
    pub fn score_candidates_detailed_with_opts(
        &self,
        pool: &SpinPool,
        prefix_tokens: &[usize],
        candidates: &[Vec<usize>],
        kv: &mut KvCache,
        bs: &mut BatchScratch,
        opts: ScoreOptions,
    ) -> (Vec<CandScoreDetail>, usize) {
        if prefix_tokens.is_empty() || candidates.is_empty() {
            return (vec![CandScoreDetail::default(); candidates.len()], 0);
        }
        let prefix_len = prefix_tokens.len() - 1;
        let last_p = prefix_tokens[prefix_len];

        // 1. Prefill shared prefix [0..prefix_len] (skip final RMSNorm via empty out_hiddens)
        let _t0 = std::time::Instant::now();
        kv.set_len(0);
        if prefix_len > 0 {
            self.forward_batch_with_scratch(pool, &prefix_tokens[..prefix_len], kv, &mut [], bs);
        }
        let _t1 = std::time::Instant::now();

        // 2. Build Prefix-Trie over all candidates (root = last_p, shared by all K candidates!).
        struct TrieNode {
            token_id: usize,
            depth: usize,
            ancestors: Vec<usize>,
            children: Vec<(usize, usize)>,
        }
        let mut nodes: Vec<TrieNode> = Vec::with_capacity(64);
        nodes.push(TrieNode {
            token_id: last_p,
            depth: 0,
            ancestors: vec![0],
            children: Vec::new(),
        });

        let mut cand_steps: Vec<Vec<(usize, usize)>> = Vec::with_capacity(candidates.len());
        for c_ids in candidates {
            let mut steps = Vec::with_capacity(c_ids.len());
            let mut cur = 0usize;
            for (i, &tgt) in c_ids.iter().enumerate() {
                steps.push((cur, tgt));
                if i + 1 < c_ids.len() {
                    let next_inp = tgt;
                    if let Some(&(_, child_idx)) = nodes[cur].children.iter().find(|&&(tid, _)| tid == next_inp) {
                        cur = child_idx;
                    } else {
                        let child_idx = nodes.len();
                        let mut anc = nodes[cur].ancestors.clone();
                        anc.push(child_idx);
                        let depth = nodes[cur].depth + 1;
                        nodes[cur].children.push((next_inp, child_idx));
                        nodes.push(TrieNode {
                            token_id: next_inp,
                            depth,
                            ancestors: anc,
                            children: Vec::new(),
                        });
                        cur = child_idx;
                    }
                }
            }
            cand_steps.push(steps);
        }

        let bsz = nodes.len();
        if bsz == 0 {
            return (vec![CandScoreDetail::default(); candidates.len()], 0);
        }
        let max_depth = nodes.iter().map(|n| n.depth).max().unwrap_or(0);
        assert!(
            prefix_len + max_depth < self.meta.max_seq_len,
            "dashi: candidate position {} exceeds model max_seq_len {}",
            prefix_len + max_depth,
            self.meta.max_seq_len
        );
        kv.ensure_capacity(self.meta.n_eff_layers(), prefix_len + bsz);

        let d = self.meta.d_model;
        let ff = self.meta.d_ff;
        let n_heads = self.meta.n_heads;
        let n_phys = self.meta.n_layers;
        let active_loops = if opts.max_loops > 0 {
            opts.max_loops.min(self.meta.n_loops.max(1))
        } else {
            self.meta.n_loops.max(1)
        };
        let min_exit_lp = if opts.early_exit_min_loop > 0 { opts.early_exit_min_loop } else { 2 };
        let hd = d / n_heads;
        let half = hd / 2;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
        let heads_per_kv = n_heads / self.meta.n_kv_heads;
        let d_blocks = d / 32;
        let ff_blocks = ff / 32;

        bs.ensure_cap(&self.meta, bsz, !opts.self_norm);
        let xs = &mut bs.xs[..bsz];
        let x0s = &mut bs.x0s[..bsz];
        let emb_buf = &mut bs.emb_buf[..bsz];
        for (b, node) in nodes.iter().enumerate() {
            self.embed_token_into(node.token_id, &mut xs[b], &mut emb_buf[b]);
            if active_loops > 1 {
                x0s[b].copy_from_slice(&xs[b]);
            }
        }
        let xbs = &mut bs.xbs[..bsz];
        let qs = &mut bs.qs[..bsz];
        let ks = &mut bs.ks[..bsz];
        let vs = &mut bs.vs[..bsz];
        let att_out = &mut bs.att_out[..bsz];
        let hbs = &mut bs.hbs[..bsz];
        let hb2s = &mut bs.hb2s[..bsz];
        let acts_d = &mut bs.acts_d[..bsz];
        let acts_emb = &mut bs.acts_emb[..bsz];
        let acts_ff = &mut bs.acts_ff[..bsz];

        let xs_ptrs: Vec<usize> = xs.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let xbs_ptrs: Vec<usize> = xbs.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let att_out_ptrs: Vec<usize> = att_out.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let hbs_ptrs: Vec<usize> = hbs.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let acts_d_ptrs: Vec<usize> = acts_d.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let acts_ff_ptrs: Vec<usize> = acts_ff.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let eps = self.meta.rms_norm_eps;
        let bpr_lm = self.tok_emb.blocks_per_row;
        let cols_lm = self.tok_emb.cols;

        let mut final_details: Vec<CandScoreDetail> = Vec::new();
        let mut loops_done = active_loops;
        let mut _t2 = _t1;
        let mut _t3 = _t1;

        for lp in 0..active_loops {
            if lp > 0 {
                for b in 0..bsz {
                    let x = unsafe { std::slice::from_raw_parts_mut(xs_ptrs[b] as *mut f32, d) };
                    for i in 0..d {
                        x[i] += x0s[b][i];
                    }
                }
            }
            if let Some(le) = &self.loop_emb {
                let off = lp * d;
                for b in 0..bsz {
                    let x = unsafe { std::slice::from_raw_parts_mut(xs_ptrs[b] as *mut f32, d) };
                    for i in 0..d {
                        x[i] += le[off + i];
                    }
                }
            }

            for (phys_l, layer) in self.layers.iter().enumerate() {
                let l_idx = lp * n_phys + phys_l;
                let xs_p = &xs_ptrs;
                let xbs_p = &xbs_ptrs;
                let ad_p = &acts_d_ptrs;
                let attn_norm = &layer.attn_norm;
                pool.run(|tid, n_threads| {
                    let mut b = tid;
                    while b < bsz {
                        unsafe {
                            let x = std::slice::from_raw_parts(xs_p[b] as *const f32, d);
                            let xb = std::slice::from_raw_parts_mut(xbs_p[b] as *mut f32, d);
                            let ad = std::slice::from_raw_parts_mut(ad_p[b] as *mut Q8ActBlock, d_blocks);
                            rmsnorm(x, attn_norm, eps, xb);
                            quantize_row_q8(xb, ad);
                        }
                        b += n_threads;
                    }
                });
                matmul_q8_pool(pool, &layer.wq, acts_d, qs);
                matmul_q8_pool(pool, &layer.wk, acts_d, ks);
                matmul_q8_pool(pool, &layer.wv, acts_d, vs);

                let layer_off = l_idx * kv.max_seq * kv.kv_dim;

                for b in 0..bsz {
                    let rpos = prefix_len + nodes[b].depth;
                    let cos = &self.rope_cos[rpos * half..(rpos + 1) * half];
                    let sin = &self.rope_sin[rpos * half..(rpos + 1) * half];
                    for h in 0..n_heads {
                        let base = h * hd;
                        for j in 0..half {
                            let q0 = qs[b][base + 2 * j];
                            let q1 = qs[b][base + 2 * j + 1];
                            qs[b][base + 2 * j] = q0 * cos[j] - q1 * sin[j];
                            qs[b][base + 2 * j + 1] = q1 * cos[j] + q0 * sin[j];
                        }
                    }
                    for h in 0..self.meta.n_kv_heads {
                        let base = h * hd;
                        for j in 0..half {
                            let k0 = ks[b][base + 2 * j];
                            let k1 = ks[b][base + 2 * j + 1];
                            ks[b][base + 2 * j] = k0 * cos[j] - k1 * sin[j];
                            ks[b][base + 2 * j + 1] = k1 * cos[j] + k0 * sin[j];
                        }
                    }
                    let slot = prefix_len + b;
                    let dst_off = layer_off + slot * kv.kv_dim;
                    kv.k[dst_off..dst_off + kv.kv_dim].copy_from_slice(&ks[b]);
                    kv.v[dst_off..dst_off + kv.kv_dim].copy_from_slice(&vs[b]);
                }

                let qs_ref = &qs;
                let kv_k_ref = &kv.k;
                let kv_v_ref = &kv.v;
                let kv_dim = kv.kv_dim;
                let nodes_ref = &nodes;
                let att_out_ptrs_ref = &att_out_ptrs;
                let acts_d_ptrs_ref = &acts_d_ptrs;

                pool.run(|tid, n_threads| {
                    let mut att_buf = vec![0.0f32; prefix_len + bsz];
                    let mut b = tid;
                    while b < bsz {
                        let anc = &nodes_ref[b].ancestors;
                        let total_t = prefix_len + anc.len();
                        let out_slice = unsafe { std::slice::from_raw_parts_mut(att_out_ptrs_ref[b] as *mut f32, d) };

                        for h in 0..n_heads {
                            let qh = &qs_ref[b][h * hd..(h + 1) * hd];
                            let kvh = (h / heads_per_kv) * hd;
                            let mut max_s = f32::NEG_INFINITY;

                            for t in 0..prefix_len {
                                let kh = &kv_k_ref[layer_off + t * kv_dim + kvh..layer_off + t * kv_dim + kvh + hd];
                                let sc = dot_f32_simd(qh, kh) * inv_sqrt_hd;
                                att_buf[t] = sc;
                                if sc > max_s {
                                    max_s = sc;
                                }
                            }
                            for (idx, &a_node) in anc.iter().enumerate() {
                                let t = prefix_len + a_node;
                                let kh = &kv_k_ref[layer_off + t * kv_dim + kvh..layer_off + t * kv_dim + kvh + hd];
                                let sc = dot_f32_simd(qh, kh) * inv_sqrt_hd;
                                att_buf[prefix_len + idx] = sc;
                                if sc > max_s {
                                    max_s = sc;
                                }
                            }

                            let mut sum_e = 0.0f32;
                            for i in 0..total_t {
                                let e = (att_buf[i] - max_s).exp();
                                att_buf[i] = e;
                                sum_e += e;
                            }
                            let inv_sum = 1.0f32 / sum_e;
                            let out_h = &mut out_slice[h * hd..(h + 1) * hd];
                            out_h.fill(0.0);
                            for t in 0..prefix_len {
                                let w = att_buf[t] * inv_sum;
                                let vh = &kv_v_ref[layer_off + t * kv_dim + kvh..layer_off + t * kv_dim + kvh + hd];
                                axpy_f32_simd(out_h, vh, w);
                            }
                            for (idx, &a_node) in anc.iter().enumerate() {
                                let t = prefix_len + a_node;
                                let w = att_buf[prefix_len + idx] * inv_sum;
                                let vh = &kv_v_ref[layer_off + t * kv_dim + kvh..layer_off + t * kv_dim + kvh + hd];
                                axpy_f32_simd(out_h, vh, w);
                            }
                        }

                        let act_slice = unsafe {
                            std::slice::from_raw_parts_mut(acts_d_ptrs_ref[b] as *mut Q8ActBlock, d_blocks)
                        };
                        quantize_row_q8(out_slice, act_slice);
                        b += n_threads;
                    }
                });

                matmul_q8_pool(pool, &layer.wo, acts_d, xbs);
                let ffn_norm = &layer.ffn_norm;
                pool.run(|tid, n_threads| {
                    let mut b = tid;
                    while b < bsz {
                        unsafe {
                            let x = std::slice::from_raw_parts_mut(xs_p[b] as *mut f32, d);
                            let xb = std::slice::from_raw_parts_mut(xbs_p[b] as *mut f32, d);
                            let ad = std::slice::from_raw_parts_mut(ad_p[b] as *mut Q8ActBlock, d_blocks);
                            for i in 0..d {
                                x[i] += xb[i];
                            }
                            rmsnorm(x, ffn_norm, eps, xb);
                            quantize_row_q8(xb, ad);
                        }
                        b += n_threads;
                    }
                });
                matmul_q8_pool(pool, &layer.w_gate, acts_d, hbs);
                matmul_q8_pool(pool, &layer.w_up, acts_d, hb2s);
                let hbs_p = &hbs_ptrs;
                let hb2s_ref = &hb2s;
                let aff_p = &acts_ff_ptrs;
                pool.run(|tid, n_threads| {
                    let mut b = tid;
                    while b < bsz {
                        unsafe {
                            let hb = std::slice::from_raw_parts_mut(hbs_p[b] as *mut f32, ff);
                            let hb2 = &hb2s_ref[b];
                            let af = std::slice::from_raw_parts_mut(aff_p[b] as *mut Q8ActBlock, ff_blocks);
                            for i in 0..ff {
                                let g = hb[i];
                                hb[i] = (g / (1.0 + (-g).exp())) * hb2[i];
                            }
                            quantize_row_q8(hb, af);
                        }
                        b += n_threads;
                    }
                });
                matmul_q8_pool(pool, &layer.w_down, acts_ff, xbs);
                pool.run(|tid, n_threads| {
                    let mut b = tid;
                    while b < bsz {
                        unsafe {
                            let x = std::slice::from_raw_parts_mut(xs_p[b] as *mut f32, d);
                            let xb = std::slice::from_raw_parts(xbs_p[b] as *const f32, d);
                            for i in 0..d {
                                x[i] += xb[i];
                            }
                        }
                        b += n_threads;
                    }
                });
            }

            let is_last = lp + 1 == active_loops;
            let check_exit = !is_last && opts.early_exit_margin > 0.0 && (lp + 1) >= min_exit_lp;
            if is_last || check_exit {
                _t2 = std::time::Instant::now();
                for b in 0..bsz {
                    rmsnorm(&xs[b], &self.output_norm, self.meta.rms_norm_eps, &mut xbs[b]);
                    self.project_to_lm_act(&xbs[b], &mut emb_buf[b], &mut acts_emb[b]);
                }

                let mut details = Vec::with_capacity(candidates.len());
                if opts.self_norm {
                    _t3 = std::time::Instant::now();
                    for steps in &cand_steps {
                        let n_st = steps.len();
                        let mut surf_sum = 0.0f32;
                        let mut eos_lp = 0.0f32;
                        let mut min_tok = 0.0f32;
                        for (idx, &(node_idx, tgt)) in steps.iter().enumerate() {
                            let val = dot_q8_row(
                                &self.tok_emb.scales[tgt * bpr_lm..(tgt + 1) * bpr_lm],
                                &self.tok_emb.qs[tgt * cols_lm..(tgt + 1) * cols_lm],
                                &acts_emb[node_idx],
                            ) - opts.self_norm_shift;
                            if idx + 1 == n_st {
                                eos_lp = val;
                            } else {
                                surf_sum += val;
                                if val < min_tok {
                                    min_tok = val;
                                }
                            }
                        }
                        details.push(CandScoreDetail {
                            total_lp: surf_sum + eos_lp,
                            surf_sum,
                            eos_lp,
                            min_tok_lp: min_tok.max(-20.0),
                        });
                    }
                } else {
                    let start_b = if opts.skip_root_lse { 1usize.min(bsz) } else { 0usize };
                    let logits_batch = &mut bs.logits[..bsz];
                    if start_b < bsz {
                        matmul_q8_pool(pool, &self.tok_emb, &acts_emb[start_b..bsz], &mut logits_batch[start_b..bsz]);
                    }
                    _t3 = std::time::Instant::now();

                    let lse = &mut bs.lse[..bsz];
                    if start_b < bsz {
                        let logits_ref = &*logits_batch;
                        let lse_ptr = lse.as_mut_ptr() as usize;
                        pool.run(|tid, n_threads| {
                            let mut b = start_b + tid;
                            while b < bsz {
                                let row = &logits_ref[b];
                                let mut max_v = f32::NEG_INFINITY;
                                for &v in row {
                                    if v > max_v {
                                        max_v = v;
                                    }
                                }
                                let mut sum_e = 0.0f32;
                                for &v in row {
                                    sum_e += (v - max_v).exp();
                                }
                                unsafe {
                                    *(lse_ptr as *mut f32).add(b) = max_v + sum_e.ln();
                                }
                                b += n_threads;
                            }
                        });
                    }

                    for steps in &cand_steps {
                        let n_st = steps.len();
                        let mut surf_sum = 0.0f32;
                        let mut eos_lp = 0.0f32;
                        let mut min_tok = 0.0f32;
                        for (idx, &(node_idx, tgt)) in steps.iter().enumerate() {
                            let val = if opts.skip_root_lse && node_idx == 0 {
                                dot_q8_row(
                                    &self.tok_emb.scales[tgt * bpr_lm..(tgt + 1) * bpr_lm],
                                    &self.tok_emb.qs[tgt * cols_lm..(tgt + 1) * cols_lm],
                                    &acts_emb[0],
                                )
                            } else {
                                logits_batch[node_idx][tgt] - lse[node_idx]
                            };
                            if idx + 1 == n_st {
                                eos_lp = val;
                            } else {
                                surf_sum += val;
                                if val < min_tok {
                                    min_tok = val;
                                }
                            }
                        }
                        details.push(CandScoreDetail {
                            total_lp: surf_sum + eos_lp,
                            surf_sum,
                            eos_lp,
                            min_tok_lp: min_tok.max(-20.0),
                        });
                    }
                }

                if check_exit && details.len() >= 2 {
                    let mut top1 = f32::NEG_INFINITY;
                    let mut top2 = f32::NEG_INFINITY;
                    for d_sc in &details {
                        let v = d_sc.total_lp;
                        if v > top1 {
                            top2 = top1;
                            top1 = v;
                        } else if v > top2 {
                            top2 = v;
                        }
                    }
                    if top1 - top2 >= opts.early_exit_margin {
                        loops_done = lp + 1;
                        final_details = details;
                        break;
                    }
                }
                if is_last {
                    loops_done = active_loops;
                    final_details = details;
                }
            }
        }

        kv.set_len(prefix_len);
        let _t4 = std::time::Instant::now();
        if std::env::var_os("DASHI_PROFILE").is_some() {
            LAST_STAGE_US.with(|c| {
                c.set([
                    (_t1 - _t0).as_secs_f64() * 1000.0,
                    (_t2 - _t1).as_secs_f64() * 1000.0,
                    (_t3 - _t2).as_secs_f64() * 1000.0,
                    (_t4 - _t3).as_secs_f64() * 1000.0,
                ]);
            });
        }
        (final_details, loops_done)
    }
}

thread_local! {
    pub static LAST_STAGE_US: std::cell::Cell<[f64; 4]> = const { std::cell::Cell::new([0.0; 4]) };
}

#[inline(always)]
fn dot_f32_simd(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let sums = _mm_add_ps(s128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut res = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < n {
        res += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    res
}

#[inline(always)]
fn axpy_f32_simd(out: &mut [f32], v: &[f32], w: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { axpy_f32_avx2(out, v, w) };
            return;
        }
    }
    for i in 0..out.len() {
        out[i] += w * v[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn axpy_f32_avx2(out: &mut [f32], v: &[f32], w: f32) {
    use std::arch::x86_64::*;
    let n = out.len();
    let vw = _mm256_set1_ps(w);
    let mut i = 0usize;
    while i + 8 <= n {
        let vo = _mm256_loadu_ps(out.as_ptr().add(i));
        let vv = _mm256_loadu_ps(v.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_fmadd_ps(vv, vw, vo));
        i += 8;
    }
    while i < n {
        *out.get_unchecked_mut(i) += w * *v.get_unchecked(i);
        i += 1;
    }
}

#[inline]
fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

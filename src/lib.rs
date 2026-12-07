//! `dashi.rs` v1.1.0: Zero-dependency Pure-Rust SIMD inference engine for Combu IME models.

pub mod gguf;
pub mod model;
pub mod pool;
pub mod quant;

pub use gguf::GgufMeta;
pub use model::{BatchScratch, CandScoreDetail, DashiModel, KvCache, ScoreOptions, Scratch};
pub use pool::SpinPool;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{dot_q8_row, f16_to_f32, quantize_row_q8, Q8ActBlock};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn test_f16_to_f32_basic() {
        assert!((f16_to_f32(0x3c00) - 1.0).abs() < 1e-6);
        assert!((f16_to_f32(0xc000) - (-2.0)).abs() < 1e-6);
        assert_eq!(f16_to_f32(0x0000), 0.0);
    }

    #[test]
    fn test_q8_dot_accuracy() {
        let mut x = [0.0f32; 64];
        for i in 0..64 {
            x[i] = (i as f32 - 32.0) * 0.1;
        }
        let mut act = [Q8ActBlock { scale: 0.0, sum128_scaled: 0.0, qs: [0; 32] }; 2];
        quantize_row_q8(&x, &mut act);
        let scales = [act[0].scale, act[1].scale];
        let mut qs = [0i8; 64];
        qs[..32].copy_from_slice(&act[0].qs);
        qs[32..].copy_from_slice(&act[1].qs);
        let approx = dot_q8_row(&scales, &qs, &act);
        let exact: f32 = x.iter().map(|v| v * v).sum();
        assert!((approx - exact).abs() / exact < 0.02, "approx={approx} exact={exact}");
    }

    #[test]
    fn test_kv_cache_rewind() {
        let meta = GgufMeta {
            n_layers: 2,
            n_loops: 1,
            d_model: 64,
            d_emb_pad: 0,
            d_ff: 128,
            n_heads: 2,
            n_kv_heads: 2,
            vocab_size: 100,
            max_seq_len: 32,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
        };
        let mut kv = KvCache::new(&meta);
        kv.set_len(10);
        kv.rewind(3);
        assert_eq!(kv.len, 7);
        kv.rewind(20);
        assert_eq!(kv.len, 0);
    }

    #[test]
    fn test_spin_pool_parallel_sum() {
        let pool = SpinPool::new(4);
        let acc = AtomicUsize::new(0);
        pool.run(|tid, n| {
            assert_eq!(n, 4);
            acc.fetch_add(tid + 1, Ordering::Relaxed);
        });
        assert_eq!(acc.load(Ordering::Relaxed), 10);
    }

    #[test]
    fn test_spin_pool_concurrent_calls() {
        use std::sync::Arc;
        let pool = Arc::new(SpinPool::new(4));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let p = Arc::clone(&pool);
            handles.push(std::thread::spawn(move || {
                for _ in 0..50 {
                    let sum = AtomicUsize::new(0);
                    p.run(|tid, _| {
                        sum.fetch_add(tid + 1, Ordering::Relaxed);
                    });
                    assert_eq!(sum.load(Ordering::Relaxed), 10);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn test_spin_pool_worker_panic_does_not_hang() {
        let pool = SpinPool::new(4);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run(|tid, _| {
                if tid == 2 {
                    panic!("deliberate worker panic");
                }
            });
        }));
        assert!(res.is_err());
        let sum = AtomicUsize::new(0);
        pool.run(|tid, _| {
            sum.fetch_add(tid + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 10);
    }

    #[test]
    fn test_spin_pool_caller_panic_is_safe() {
        let pool = SpinPool::new(4);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let local_val = 42usize;
            pool.run(|tid, _| {
                if tid == 0 {
                    panic!("deliberate caller panic");
                }
                assert_eq!(local_val, 42);
            });
        }));
        assert!(res.is_err());
    }

    #[test]
    fn test_kv_cache_ensure_capacity_preserves_layers() {
        let meta = GgufMeta {
            n_layers: 2,
            n_loops: 1,
            d_model: 8,
            d_emb_pad: 0,
            d_ff: 16,
            n_heads: 2,
            n_kv_heads: 1,
            vocab_size: 16,
            max_seq_len: 16,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
        };
        let mut kv = KvCache::new(&meta);
        kv.k[0] = 1.5;
        kv.k[16 * 4] = 2.5;
        kv.len = 1;
        kv.ensure_capacity(2, 40);
        assert!(kv.max_seq >= 40);
        assert_eq!(kv.k[0], 1.5);
        assert_eq!(kv.k[kv.max_seq * 4], 2.5);
    }
}

use dashi::{DashiModel, KvCache, Scratch, SpinPool};
use std::time::Instant;

fn main() {
    let path = match std::env::args().nth(1) {
        Some(p) => p,
        None => {
            eprintln!("Usage: bench_dashi <model.gguf>");
            std::process::exit(1);
        }
    };

    let t_load = Instant::now();
    let model = DashiModel::load_gguf(&path).expect("failed to load GGUF");
    println!(
        "[dashi.rs] loaded {} in {:.2}ms (layers={}, d={}, ff={}, heads={}, vocab={})",
        path,
        t_load.elapsed().as_secs_f64() * 1000.0,
        model.meta.n_layers,
        model.meta.d_model,
        model.meta.d_ff,
        model.meta.n_heads,
        model.meta.vocab_size
    );

    let mut kv = KvCache::new(&model.meta);
    let mut scratch = Scratch::new(&model.meta);
    let prefix: Vec<usize> = (10..28).collect(); // Lp = 18
    let spans: Vec<Vec<usize>> = vec![
        vec![100, 200, 300, 400],
        vec![101, 201, 301, 401],
        vec![102, 202, 302, 402],
    ]; // K = 3, Ld = 4
    let mut sparse_out = [0.0f32; 1];

    // Warmup
    for _ in 0..5 {
        kv.set_len(0);
        for &tid in &prefix {
            model.forward_token(tid, &mut kv, &mut scratch);
        }
        let lp = kv.len;
        for sp in &spans {
            kv.set_len(lp);
            for &tid in sp {
                model.forward_token(tid, &mut kv, &mut scratch);
                model.sparse_logits(&mut scratch, &[tid], &mut sparse_out);
            }
        }
    }

    let iters = 60;
    let mut t_pref = Vec::with_capacity(iters);
    let mut t_score = Vec::with_capacity(iters);
    let mut t_tot = Vec::with_capacity(iters);

    let pool = SpinPool::new(8);
    let mut pref_h = vec![vec![0.0f32; model.meta.d_model]; prefix.len()];
    let joint_tokens: Vec<usize> = spans.iter().flat_map(|s| s.iter().copied()).collect(); // K=3 * Ld=4 = 12 tokens in ONE pass!
    let mut joint_h = vec![vec![0.0f32; model.meta.d_model]; joint_tokens.len()];

    for _ in 0..iters {
        kv.set_len(0);
        let t0 = Instant::now();
        model.forward_batch(&pool, &prefix, &mut kv, &mut pref_h);
        let t1 = Instant::now();
        let lp = kv.len;
        kv.set_len(lp);
        model.forward_batch(&pool, &joint_tokens, &mut kv, &mut joint_h);
        let t2 = Instant::now();
        t_pref.push((t1 - t0).as_secs_f64() * 1000.0);
        t_score.push((t2 - t1).as_secs_f64() * 1000.0);
        t_tot.push((t2 - t0).as_secs_f64() * 1000.0);
    }

    t_pref.sort_by(|a, b| a.total_cmp(b));
    t_score.sort_by(|a, b| a.total_cmp(b));
    t_tot.sort_by(|a, b| a.total_cmp(b));
    let p50 = iters / 2;
    let p95 = (iters * 95) / 100;
    println!(
        "[dashi.rs v0.4 8T SpinPool + 4-row RegBlock + 1-Pass JointBatch (Lp=18, K=3x4=12)] prefill p50={:.2}ms | score p50={:.2}ms | cold E2E p50={:.2}ms p95={:.2}ms",
        t_pref[p50], t_score[p50], t_tot[p50], t_tot[p95]
    );
}

use dashi::{BatchScratch, DashiModel, KvCache, ScoreOptions, SpinPool};
use std::env;
use std::fs;
use std::io::Write;
use std::time::Instant;

struct Item {
    dataset: String,
    prefix: Vec<usize>,
    candidates: Vec<Vec<usize>>,
}

fn parse_ids(s: &str) -> Vec<usize> {
    if s.trim().is_empty() {
        return Vec::new();
    }
    s.split(',')
        .filter(|x| !x.is_empty())
        .map(|x| x.parse::<usize>().expect("bad token id"))
        .collect()
}

fn load_items(path: &str) -> Vec<Item> {
    let text = fs::read_to_string(path).expect("failed to read items file");
    let mut items = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() < 3 {
            continue;
        }
        let dataset = parts[0].to_string();
        let prefix = parse_ids(parts[1]);
        let candidates = parts[2].split('|').map(parse_ids).collect();
        items.push(Item { dataset, prefix, candidates });
    }
    items
}

fn median(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn percentile_no_interp(sorted: &[f64], p: f64) -> f64 {
    let idx = ((p * (sorted.len() - 1) as f64) as usize).min(sorted.len() - 1);
    sorted[idx]
}

fn run_fixed_control(model: &DashiModel, pool: &SpinPool, kv: &mut KvCache, bs: &mut BatchScratch) -> (f64, f64) {
    let prefix: Vec<usize> = (100..118).collect();
    let cands: Vec<Vec<usize>> = vec![
        vec![201, 202, 203, 2],
        vec![301, 302, 303, 2],
        vec![401, 402, 403, 2],
    ];
    for _ in 0..5 {
        let _ = model.score_candidates_pool_with_scratch(pool, &prefix, &cands, kv, bs);
    }
    let mut times = Vec::with_capacity(60);
    for _ in 0..60 {
        let t0 = Instant::now();
        let _ = model.score_candidates_pool_with_scratch(pool, &prefix, &cands, kv, bs);
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (median(&mut times), percentile_no_interp(&times, 0.95))
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: real_bench_dashi <model.gguf> <items.tsv> <threads> [repeats]");
        std::process::exit(1);
    }
    let model_path = &args[1];
    let items_path = &args[2];
    let threads: usize = args[3].parse().expect("threads");
    let repeats: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(5);
    let mut opts = ScoreOptions::default();
    let mut dump_details_path: Option<String> = None;
    let mut ai = 5usize;
    while ai < args.len() {
        match args[ai].as_str() {
            "--skip-root-lse" => opts.skip_root_lse = true,
            "--self-norm" => opts.self_norm = true,
            "--self-norm-shift" => {
                ai += 1;
                opts.self_norm_shift = args[ai].parse().expect("self-norm-shift");
            }
            "--max-loops" => {
                ai += 1;
                opts.max_loops = args[ai].parse().expect("max-loops");
            }
            "--early-exit-margin" => {
                ai += 1;
                opts.early_exit_margin = args[ai].parse().expect("early-exit-margin");
            }
            "--early-exit-min-loop" => {
                ai += 1;
                opts.early_exit_min_loop = args[ai].parse().expect("early-exit-min-loop");
            }
            "--dump-details" => {
                ai += 1;
                dump_details_path = Some(args[ai].clone());
            }
            _ => {}
        }
        ai += 1;
    }

    let t_load = Instant::now();
    let model = DashiModel::load_gguf(model_path).expect("failed to load gguf");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let pool = SpinPool::new(threads);
    let mut kv = KvCache::with_max_seq(&model.meta, 1024);
    let mut bs = BatchScratch::new(&model.meta, 256);

    let items = load_items(items_path);

    // True first call (before any warm-up)
    let t_first = Instant::now();
    let (first_det, _) = model.score_candidates_detailed_with_opts(&pool, &items[0].prefix, &items[0].candidates, &mut kv, &mut bs, ScoreOptions::default());
    let first_scores: Vec<f32> = first_det.iter().map(|d| d.total_lp).collect();
    let first_call_ms = t_first.elapsed().as_secs_f64() * 1000.0;

    // Parity sanity check on item 0: compare score_candidates_pool vs independent forward_token + full_logits
    let mut scratch = dashi::Scratch::new(&model.meta);
    let mut kv_ref = KvCache::new(&model.meta);
    let mut ref_scores = Vec::new();
    let p_len = items[0].prefix.len() - 1;
    let last_p = items[0].prefix[p_len];
    for &tid in &items[0].prefix[..p_len] {
        model.forward_token(tid, &mut kv_ref, &mut scratch);
    }
    let mut logits = vec![0.0f32; model.meta.vocab_size];
    for c_ids in &items[0].candidates {
        kv_ref.set_len(p_len);
        let mut s = 0.0f32;
        for (i, &tgt) in c_ids.iter().enumerate() {
            let inp = if i == 0 { last_p } else { c_ids[i - 1] };
            model.forward_token(inp, &mut kv_ref, &mut scratch);
            model.full_logits(&mut scratch, &mut logits);
            let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_e: f32 = logits.iter().map(|&v| (v - max_v).exp()).sum();
            s += (logits[tgt] - max_v) - sum_e.ln();
        }
        ref_scores.push(s);
    }
    let max_diff = first_scores
        .iter()
        .zip(ref_scores.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    // Control before
    let (ctrl_before_p50, ctrl_before_p95) = run_fixed_control(&model, &pool, &mut kv, &mut bs);

    // Real 250-item benchmark (each item: median of `repeats` runs)
    let mut ajimee_ms = Vec::new();
    let mut lrec_ms = Vec::new();
    let mut aj_loops = Vec::new();
    let mut aj_st = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut lr_st = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut dump_file = dump_details_path.as_ref().map(|p| fs::File::create(p).expect("create dump"));
    let do_prof = std::env::var_os("DASHI_PROFILE").is_some();
    for it in &items {
        let mut runs = Vec::with_capacity(repeats);
        let mut last_st = [0.0f64; 4];
        let mut last_det = Vec::new();
        let mut last_lp = 0usize;
        for _ in 0..repeats {
            let t0 = Instant::now();
            let (det, lp_used) = model.score_candidates_detailed_with_opts(&pool, &it.prefix, &it.candidates, &mut kv, &mut bs, opts);
            runs.push(t0.elapsed().as_secs_f64() * 1000.0);
            last_det = det;
            last_lp = lp_used;
            if do_prof {
                last_st = dashi::model::LAST_STAGE_US.with(|c| c.get());
            }
        }
        if let Some(ref mut f) = dump_file {
            let parts: Vec<String> = last_det
                .iter()
                .map(|d| format!("{:.5},{:.5},{:.5}", d.surf_sum, d.eos_lp, d.min_tok_lp))
                .collect();
            writeln!(f, "{}\t{}\t{}", it.dataset, last_lp, parts.join("|")).unwrap();
        }
        let m = median(&mut runs);
        if it.dataset == "AJIMEE" {
            ajimee_ms.push(m);
            aj_loops.push(last_lp as f64);
            if do_prof { for k in 0..4 { aj_st[k].push(last_st[k]); } }
        } else {
            lrec_ms.push(m);
            if do_prof { for k in 0..4 { lr_st[k].push(last_st[k]); } }
        }
    }
    let avg_aj_loops = if aj_loops.is_empty() { 0.0 } else { aj_loops.iter().sum::<f64>() / aj_loops.len() as f64 };
    if do_prof {
        eprintln!(
            "[STAGE p50 ms] AJIMEE: prefill={:.2} trie={:.2} lm_head={:.2} log_softmax={:.2} | LREC: prefill={:.2} trie={:.2} lm_head={:.2} log_softmax={:.2}",
            median(&mut aj_st[0]), median(&mut aj_st[1]), median(&mut aj_st[2]), median(&mut aj_st[3]),
            median(&mut lr_st[0]), median(&mut lr_st[1]), median(&mut lr_st[2]), median(&mut lr_st[3]),
        );
    }

    // Control after
    let (ctrl_after_p50, ctrl_after_p95) = run_fixed_control(&model, &pool, &mut kv, &mut bs);

    ajimee_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    lrec_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let aj_p50 = median(&mut ajimee_ms.clone());
    let aj_mean: f64 = ajimee_ms.iter().sum::<f64>() / ajimee_ms.len() as f64;
    let aj_p95 = percentile_no_interp(&ajimee_ms, 0.95);

    let lr_p50 = median(&mut lrec_ms.clone());
    let lr_mean: f64 = lrec_ms.iter().sum::<f64>() / lrec_ms.len() as f64;
    let lr_p95 = percentile_no_interp(&lrec_ms, 0.95);

    println!(
        "{{\"model\":\"{}\",\"threads\":{},\"repeats\":{},\"n_loops\":{},\"d_emb_pad\":{},\"skip_root_lse\":{},\"self_norm\":{},\"early_exit_margin\":{:.2},\"avg_aj_loops\":{:.2},\"load_ms\":{:.2},\"first_call_ms\":{:.2},\"parity_max_diff\":{:.6},\"control_before_p50\":{:.2},\"control_before_p95\":{:.2},\"control_after_p50\":{:.2},\"control_after_p95\":{:.2},\"ajimee_n\":{},\"ajimee_p50\":{:.2},\"ajimee_mean\":{:.2},\"ajimee_p95\":{:.2},\"lrec_n\":{},\"lrec_p50\":{:.2},\"lrec_mean\":{:.2},\"lrec_p95\":{:.2}}}",
        model_path.replace('\\', "/"),
        threads,
        repeats,
        model.meta.n_loops,
        model.meta.d_emb_pad,
        opts.skip_root_lse,
        opts.self_norm,
        opts.early_exit_margin,
        avg_aj_loops,
        load_ms,
        first_call_ms,
        max_diff,
        ctrl_before_p50,
        ctrl_before_p95,
        ctrl_after_p50,
        ctrl_after_p95,
        ajimee_ms.len(),
        aj_p50,
        aj_mean,
        aj_p95,
        lrec_ms.len(),
        lr_p50,
        lr_mean,
        lr_p95
    );
}

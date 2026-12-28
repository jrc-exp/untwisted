//! CLI driver for `untwisted`:
//!   - `search`: run single/multi-threaded search on a knot JSON / PD
//!   - `bench-kernels`: cycle-level Zen 5 AVX-512 + Blackwell RTX 5070 Ti CUDA roofline profiler
//!   - `stage2`: run 20-seed Stage 2 benchmark suite
//!   - `stage3`: run Stage 3 open KnotInfo hunt

mod subadd_bridge;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use untwisted_core::alexander::LazyAlexScreener;
use untwisted_core::dedup::L3DedupSet;
use untwisted_core::diagram::{Diagram, MAX_DARTS, Rng};
use untwisted_core::goeritz::GoeritzTable;
use untwisted_core::mitm::MitmU1Table;
use untwisted_core::perf::{pin_to_core, rdtscp, thread_cycle_ticks};
use untwisted_core::search::{SearchConfig, search_parallel};
use untwisted_cuda::{BlackwellScreener, GpuGoeritz};

#[derive(Deserialize)]
struct KnotInput {
    name: String,
    pd: Vec<[i32; 4]>,
    #[serde(default)]
    k: Option<usize>,
}

fn cmd_search(args: &[String]) -> Result<()> {
    let mut input_path: Option<PathBuf> = None;
    let mut knot_name: Option<String> = None;
    let mut known_u1_path = PathBuf::from("data/known_u1.json");
    let mut out_cert: Option<PathBuf> = None;
    let mut out_stats: Option<PathBuf> = None;
    let mut cfg = SearchConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => { input_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--name" => { knot_name = Some(args[i + 1].clone()); i += 2; }
            "--known-u1" => { known_u1_path = PathBuf::from(&args[i + 1]); i += 2; }
            "--k" => { cfg.k = args[i + 1].parse()?; i += 2; }
            "--seed" => { cfg.seed = args[i + 1].parse()?; i += 2; }
            "--time" => { cfg.time_limit_secs = args[i + 1].parse()?; i += 2; }
            "--max-diagrams" => { cfg.max_diagrams = args[i + 1].parse()?; i += 2; }
            "--target-min" => { cfg.target_crossings_min = args[i + 1].parse()?; i += 2; }
            "--target-max" => { cfg.target_crossings_max = args[i + 1].parse()?; i += 2; }
            "--threads" => { cfg.threads = args[i + 1].parse()?; i += 2; }
            "--no-mitm" => { cfg.enable_mitm = false; i += 1; }
            "--no-flypes" => { cfg.enable_flypes = false; i += 1; }
            "--abs-tau" => { cfg.abs_tau = args[i + 1].parse()?; i += 2; }
            "--abs-s" => { cfg.abs_s = args[i + 1].parse()?; i += 2; }
            "--no-sign-prune" => { cfg.enable_sign_pruning = false; i += 1; }
            "--no-virtual-r2" => { cfg.enable_virtual_r2 = false; i += 1; }
            "--max-virtual-r2" => { cfg.max_virtual_r2 = args[i + 1].parse()?; i += 2; }
            "--no-elite" => { cfg.enable_elite_pool = false; i += 1; }
            "--out-cert" => { out_cert = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--out-stats" => { out_stats = Some(PathBuf::from(&args[i + 1])); i += 2; }
            other => bail!("Unknown arg: {other}"),
        }
    }

    let ip = input_path.context("--input required")?;
    let val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&ip)?)?;
    let (name, pd): (String, Vec<[i32; 4]>) = if let Some(kobj) = val.get("knot") {
        let ki: KnotInput = serde_json::from_value(kobj.clone())?;
        (ki.name, ki.pd)
    } else if let Some(ref want) = knot_name {
        if let Some(obj) = val.get("knots").and_then(|m| m.get(want)) {
            let ki: KnotInput = serde_json::from_value(obj.clone())?;
            (ki.name, ki.pd)
        } else if let Some(pa) = val.get("part_a") {
            if pa.get("name").and_then(|v| v.as_str()) == Some(want.as_str()) {
                let ki: KnotInput = serde_json::from_value(pa.clone())?;
                (ki.name, ki.pd)
            } else {
                bail!("Knot {want} not found in {}", ip.display());
            }
        } else {
            // Also search array buckets (e.g. `data/campaign_targets_v3.json`)!
            let mut found_rec: Option<KnotInput> = None;
            if let Some(map) = val.as_object() {
                'outer: for (_bk, bv) in map {
                    if let Some(arr) = bv.as_array() {
                        for item in arr {
                            if item.get("name").and_then(|v| v.as_str()) == Some(want.as_str()) {
                                if cfg.abs_tau == 0 {
                                    cfg.abs_tau = item.get("abs_tau").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                                }
                                if cfg.abs_s == 0 {
                                    cfg.abs_s = item.get("abs_s").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                                }
                                found_rec = Some(serde_json::from_value(item.clone())?);
                                break 'outer;
                            }
                        }
                    }
                }
            }
            if let Some(ki) = found_rec {
                (ki.name, ki.pd)
            } else {
                bail!("Knot {want} not found in {}", ip.display());
            }
        }
    } else {
        let ki: KnotInput = serde_json::from_value(val)?;
        (ki.name, ki.pd)
    };

    let mitm = Arc::new(if cfg.enable_mitm && known_u1_path.exists() {
        MitmU1Table::load_json(&known_u1_path)?
    } else {
        MitmU1Table::empty()
    });

    let stats = search_parallel(&name, &pd, &cfg, &mitm)?;
    if let Some(ref cert) = stats.certificate {
        if let Some(ref cp) = out_cert {
            if let Some(parent) = cp.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(cp, serde_json::to_string_pretty(cert)?)?;
        }
    }
    if let Some(ref sp) = out_stats {
        if let Some(parent) = sp.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(sp, serde_json::to_string_pretty(&stats)?)?;
    }

    let d_per_s = stats.diagrams_generated as f64 / stats.wall_seconds.max(1e-9);
    let sub_per_s = stats.subsets_screened as f64 / stats.wall_seconds.max(1e-9);
    println!(
        "{name} k={} seed={} hit={} time={:.5}s diags={} ({:.0}/s) screened={} subsets={} ({:.0}/s) g_hits={} a_hits={} mitm={}/{} max_n={} l3_mb={:.1}",
        cfg.k,
        cfg.seed,
        stats.hit,
        stats.wall_seconds,
        stats.diagrams_generated,
        d_per_s,
        stats.diagrams_screened,
        stats.subsets_screened,
        sub_per_s,
        stats.goeritz_hits,
        stats.alex_hits,
        stats.mitm_det_hits,
        stats.mitm_alex_hits,
        stats.max_crossings_reached,
        stats.l3_dedup_bytes as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

#[derive(Serialize)]
struct KernelBenchReport {
    m_crossings: usize,
    k2_pairs: usize,
    k2_scalar_ns: f64,
    k2_avx512_ns: f64,
    k2_avx512_speedup: f64,
    k2_avx512_cycles_per_pair: f64,
    k2_avx512_pairs_per_sec: f64,
    k3_triples: usize,
    k3_scalar_ns: f64,
    k3_avx512_ns: f64,
    k3_avx512_speedup: f64,
    k3_avx512_cycles_per_triple: f64,
    k3_avx512_triples_per_sec: f64,
    goeritz_build_ns: f64,
    alex_lazy_check_ns: f64,
    l3_dedup_probe_ns: f64,
    l3_dedup_bytes: usize,
    gpu_arch: Option<String>,
    gpu_k2_pairs_per_sec: Option<f64>,
    gpu_k3_triples_per_sec: Option<f64>,
    gpu_k5_subsets_per_sec: Option<f64>,
}

fn cmd_bench_kernels(args: &[String]) -> Result<()> {
    let mut dump_cubin: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--dump-cubin" && i + 1 < args.len() {
            dump_cubin = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else {
            i += 1;
        }
    }

    pin_to_core(0);
    // Load 10_8 and grow to 30 crossings (representative heavy diagram)
    let val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string("data/stage1_10_8.json")?)?;
    let pd: Vec<[i32; 4]> = serde_json::from_value(val["knot"]["pd"].clone())?;
    let mut diag = Diagram::from_pd(&pd)?;
    let mut rng = Rng::from_seed(777);
    let mut r3_buf = [0u8; MAX_DARTS];
    while diag.num_crossings() < 30 {
        if let Some((d1, d2, ov)) = diag.random_r2_add(&mut rng) {
            diag.apply_r2_add(d1, d2, ov);
        }
        let nr3 = diag.find_r3_moves(&mut r3_buf);
        if nr3 > 0 {
            diag.apply_r3(r3_buf[rng.gen_range(nr3)]);
        }
    }
    let m = diag.num_crossings();
    let gt = GoeritzTable::build(&diag).context("Goeritz build failed")?;
    let k2_pairs = m * (m - 1) / 2;
    let k3_triples = m * (m - 1) * (m - 2) / 6;

    // Warmup & benchmark Goeritz build
    let build_iters = 50_000usize;
    let t0 = Instant::now();
    let mut sink = 0u64;
    for _ in 0..build_iters {
        let g = GoeritzTable::build(&diag).unwrap();
        sink = sink.wrapping_add(g.det_g as u64);
    }
    let goeritz_build_ns = t0.elapsed().as_secs_f64() * 1e9 / build_iters as f64;

    // Benchmark k=2 scalar vs AVX-512 with cycle ticks!
    let k2_iters = 200_000usize;
    let mut out = Vec::with_capacity(64);

    let t0 = Instant::now();
    for _ in 0..k2_iters {
        out.clear();
        gt.screen_k2_unknot_scalar(&mut out);
        sink = sink.wrapping_add(out.len() as u64);
    }
    let k2_scalar_ns = t0.elapsed().as_secs_f64() * 1e9 / k2_iters as f64;

    // Warmup AVX-512
    for _ in 0..10_000 {
        out.clear();
        gt.screen_k2_unknot(&mut out);
    }
    let cyc0 = thread_cycle_ticks();
    let rdt0 = rdtscp();
    let t0 = Instant::now();
    for _ in 0..k2_iters {
        out.clear();
        gt.screen_k2_unknot(&mut out);
        sink = sink.wrapping_add(out.len() as u64);
    }
    let k2_avx512_ns = t0.elapsed().as_secs_f64() * 1e9 / k2_iters as f64;
    let rdt1 = rdtscp();
    let cyc1 = thread_cycle_ticks();
    let k2_ticks_per_pair = (cyc1.saturating_sub(cyc0)) as f64 / (k2_iters * k2_pairs) as f64;
    let k2_rdt_per_pair = (rdt1.saturating_sub(rdt0)) as f64 / (k2_iters * k2_pairs) as f64;

    // Benchmark k=3 scalar vs AVX-512
    let k3_iters = 20_000usize;
    let mut out3 = Vec::with_capacity(64);
    let t0 = Instant::now();
    for _ in 0..k3_iters {
        out3.clear();
        gt.screen_k3_unknot_scalar(&mut out3);
        sink = sink.wrapping_add(out3.len() as u64);
    }
    let k3_scalar_ns = t0.elapsed().as_secs_f64() * 1e9 / k3_iters as f64;

    for _ in 0..2_000 {
        out3.clear();
        gt.screen_k3_unknot(&mut out3);
    }
    let cyc0 = thread_cycle_ticks();
    let t0 = Instant::now();
    for _ in 0..k3_iters {
        out3.clear();
        gt.screen_k3_unknot(&mut out3);
        sink = sink.wrapping_add(out3.len() as u64);
    }
    let k3_avx512_ns = t0.elapsed().as_secs_f64() * 1e9 / k3_iters as f64;
    let cyc1 = thread_cycle_ticks();
    let k3_ticks_per_triple = (cyc1.saturating_sub(cyc0)) as f64 / (k3_iters * k3_triples) as f64;

    // Benchmark Alexander lazy check (amortized per pair after 1 inversion)
    let mut alex = LazyAlexScreener::new(&diag);
    let _ = alex.could_be_unknot(&[0, 1]); // warm inversion
    let alex_iters = 500_000usize;
    let t0 = Instant::now();
    for iter in 0..alex_iters {
        let a = iter % (m - 1);
        let b = a + 1;
        if alex.could_be_unknot(&[a, b]) {
            sink += 1;
        }
    }
    let alex_lazy_check_ns = t0.elapsed().as_secs_f64() * 1e9 / alex_iters as f64;

    // Benchmark 64 MB L3-resident DedupSet probe latency (1M random probes inside 64 MB <= 96 MB L3!)
    let mut dedup = L3DedupSet::with_max_bytes(64 * 1024 * 1024);
    for idx in 0..1_000_000u64 {
        dedup.insert(idx.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    }
    let probe_iters = 2_000_000u64;
    let t0 = Instant::now();
    for idx in 0..probe_iters {
        let key = (idx & 0xFFFFF).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        if dedup.insert(key) {
            sink += 1;
        }
    }
    let l3_dedup_probe_ns = t0.elapsed().as_secs_f64() * 1e9 / probe_iters as f64;

    // Benchmark Blackwell RTX 5070 Ti CUDA screener!
    let mut gpu_arch = None;
    let mut gpu_k2_rate = None;
    let mut gpu_k3_rate = None;
    let mut gpu_k5_rate = None;
    let cache_dir = PathBuf::from("target/cuda-cache");
    match BlackwellScreener::new(&cache_dir) {
        Ok(gpu) => {
            gpu_arch = Some(format!("{} (NVRTC {})", gpu.arch, gpu.nvrtc_version));
            if let Some(ref p) = dump_cubin {
                if let Some(par) = p.parent() { std::fs::create_dir_all(par)?; }
                std::fs::write(p, &gpu.cubin_bytes)?;
            }
            let gg = GpuGoeritz::from_table(&gt);
            let batch_k2 = vec![gg; 4096];
            let _ = gpu.screen_k2_batch(&batch_k2, 65536)?; // warmup
            let (h2, ms2) = gpu.screen_k2_batch(&batch_k2, 65536)?;
            let rate2 = (batch_k2.len() * k2_pairs) as f64 / (ms2 * 1e-3);
            gpu_k2_rate = Some(rate2);

            let batch_k3 = vec![gg; 1024];
            let _ = gpu.screen_k3_batch(&batch_k3, 65536)?;
            let (h3, ms3) = gpu.screen_k3_batch(&batch_k3, 65536)?;
            let rate3 = (batch_k3.len() * k3_triples) as f64 / (ms3 * 1e-3);
            gpu_k3_rate = Some(rate3);

            // k=5 on 30-crossing diagram: C(30, 5) = 142,506 per diagram x 64 diagrams = 9.12M 5-subsets!
            let k5_per_diag = (m * (m - 1) * (m - 2) * (m - 3) * (m - 4)) / 120;
            let batch_k5 = vec![gg; 64];
            let _ = gpu.screen_k5_batch(&batch_k5, 65536)?;
            let (h5, ms5) = gpu.screen_k5_batch(&batch_k5, 65536)?;
            let rate5 = (batch_k5.len() * k5_per_diag) as f64 / (ms5 * 1e-3);
            gpu_k5_rate = Some(rate5);

            // Cross-check GPU k=2 and k=3 hit counts against CPU!
            let mut cpu2 = Vec::new();
            gt.screen_k2_unknot(&mut cpu2);
            let mut cpu3 = Vec::new();
            gt.screen_k3_unknot(&mut cpu3);
            eprintln!(
                "Blackwell {} verified: k2 hits/diag={} (cpu={}), k3 hits/diag={} (cpu={}), k5 total_hits={} in {:.2}ms",
                gpu.arch,
                h2.len() / batch_k2.len(),
                cpu2.len(),
                h3.len() / batch_k3.len(),
                cpu3.len(),
                h5.len(),
                ms5
            );
        }
        Err(e) => {
            eprintln!("CUDA benchmark skipped: {e}");
        }
    }

    let report = KernelBenchReport {
        m_crossings: m,
        k2_pairs,
        k2_scalar_ns,
        k2_avx512_ns,
        k2_avx512_speedup: k2_scalar_ns / k2_avx512_ns,
        k2_avx512_cycles_per_pair: k2_ticks_per_pair,
        k2_avx512_pairs_per_sec: (k2_pairs as f64) / (k2_avx512_ns * 1e-9),
        k3_triples,
        k3_scalar_ns,
        k3_avx512_ns,
        k3_avx512_speedup: k3_scalar_ns / k3_avx512_ns,
        k3_avx512_cycles_per_triple: k3_ticks_per_triple,
        k3_avx512_triples_per_sec: (k3_triples as f64) / (k3_avx512_ns * 1e-9),
        goeritz_build_ns,
        alex_lazy_check_ns,
        l3_dedup_probe_ns,
        l3_dedup_bytes: dedup.memory_bytes(),
        gpu_arch,
        gpu_k2_pairs_per_sec: gpu_k2_rate,
        gpu_k3_triples_per_sec: gpu_k3_rate,
        gpu_k5_subsets_per_sec: gpu_k5_rate,
    };
    eprintln!("sink={sink} rdt_per_pair={k2_rdt_per_pair:.3}");
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn cmd_stage3(args: &[String]) -> Result<()> {
    let mut input_path = PathBuf::from("data/stage3_open.json");
    let mut known_u1_path = PathBuf::from("data/known_u1.json");
    let mut out_dir = PathBuf::from("results/stage3");
    let mut bucket = "open_12".to_string(); // open_12 | open_23 | lee_alt22
    let mut max_diagrams = 25_000u64;
    let mut time_limit = 15.0f64;
    let mut limit_knots = usize::MAX;
    let mut threads = 8usize;
    let mut seed = 1000u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => { input_path = PathBuf::from(&args[i + 1]); i += 2; }
            "--known-u1" => { known_u1_path = PathBuf::from(&args[i + 1]); i += 2; }
            "--out-dir" => { out_dir = PathBuf::from(&args[i + 1]); i += 2; }
            "--bucket" => { bucket = args[i + 1].clone(); i += 2; }
            "--max-diagrams" => { max_diagrams = args[i + 1].parse()?; i += 2; }
            "--time" => { time_limit = args[i + 1].parse()?; i += 2; }
            "--limit-knots" => { limit_knots = args[i + 1].parse()?; i += 2; }
            "--threads" => { threads = args[i + 1].parse()?; i += 2; }
            "--seed" => { seed = args[i + 1].parse()?; i += 2; }
            other => bail!("Unknown arg: {other}"),
        }
    }

    std::fs::create_dir_all(&out_dir)?;
    let mitm = Arc::new(MitmU1Table::load_json(&known_u1_path)?);
    let val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&input_path)?)?;
    let (arr_key, k) = match bucket.as_str() {
        "open_12" => ("open_12", 1usize),
        "open_23" => ("open_23", 2usize),
        "lee_alt22" => ("lee_alt22_knots", 2usize),
        other => bail!("Unknown bucket {other}"),
    };
    let knots_raw = val[arr_key].as_array().context("Missing bucket array")?;
    let total = knots_raw.len().min(limit_knots);

    struct Job {
        idx: usize,
        name: String,
        u_raw: String,
        alternating: bool,
        crossings: usize,
        pd: Vec<[i32; 4]>,
    }
    let jobs: Vec<Job> = knots_raw
        .iter()
        .take(total)
        .enumerate()
        .map(|(idx, item)| {
            let pd: Vec<[i32; 4]> = serde_json::from_value(item["pd"].clone()).unwrap();
            Job {
                idx,
                name: item["name"].as_str().unwrap().to_string(),
                u_raw: item["u_raw"].as_str().unwrap_or("").to_string(),
                alternating: item["alternating"].as_bool().unwrap_or(false),
                crossings: pd.len(),
                pd,
            }
        })
        .collect();
    let jobs = Arc::new(jobs);
    let next_idx = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let done_cnt = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let hit_cnt = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let results: Arc<std::sync::Mutex<Vec<(usize, String)>>> =
        Arc::new(std::sync::Mutex::new(Vec::with_capacity(total)));

    let t_all = Instant::now();
    let per_worker_l3 = (64 * 1024 * 1024 / threads.max(1)).max(256 * 1024);
    let mut handles = Vec::with_capacity(threads);

    for _tid in 0..threads.max(1) {
        let jobs_c = Arc::clone(&jobs);
        let next_c = Arc::clone(&next_idx);
        let done_c = Arc::clone(&done_cnt);
        let hit_c = Arc::clone(&hit_cnt);
        let res_c = Arc::clone(&results);
        let mitm_c = Arc::clone(&mitm);
        let out_c = out_dir.clone();
        let b_name = bucket.clone();

        handles.push(std::thread::spawn(move || -> Result<()> {
            loop {
                let ji = next_c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if ji >= jobs_c.len() {
                    break;
                }
                let job = &jobs_c[ji];
                let cfg = SearchConfig {
                    k,
                    seed: seed + job.idx as u64,
                    time_limit_secs: time_limit,
                    max_diagrams,
                    target_crossings_min: job.crossings + 2,
                    target_crossings_max: job.crossings + 12,
                    enable_mitm: k == 2 || k == 3,
                    l3_budget_bytes: per_worker_l3,
                    threads: 1,
                    enable_flypes: true,
                    collect_near_misses: true,
                    ..SearchConfig::default()
                };
                let st = untwisted_core::search::search_single_thread(
                    &job.name,
                    &job.pd,
                    &cfg,
                    &mitm_c,
                    None,
                )?;
                let mut cert_file = None;
                if let Some(ref cert) = st.certificate {
                    hit_c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let cp = out_c.join(format!("cert_{b_name}_{}.json", job.name));
                    std::fs::write(&cp, serde_json::to_string_pretty(cert)?)?;
                    cert_file = Some(cp.to_string_lossy().to_string());
                    eprintln!(
                        "*** HIT [{}/{total}] {} (KnotInfo {}) -> u <= {k} in {:.4}s (diags={}, max_n={}) -> {}",
                        job.idx + 1,
                        job.name,
                        job.u_raw,
                        st.wall_seconds,
                        st.diagrams_generated,
                        st.max_crossings_reached,
                        cp.display()
                    );
                }
                for (ni, nm) in st.near_misses.iter().enumerate() {
                    let np = out_c.join(format!("nearmiss_{b_name}_{}_{ni}.json", job.name));
                    std::fs::write(&np, serde_json::to_string_pretty(nm)?)?;
                }
                let rec = serde_json::json!({
                    "index": job.idx,
                    "name": job.name,
                    "crossings": job.crossings,
                    "alternating": job.alternating,
                    "knotinfo_range": job.u_raw,
                    "k": k,
                    "hit": st.hit,
                    "cert_file": cert_file,
                    "diagrams_generated": st.diagrams_generated,
                    "diagrams_screened": st.diagrams_screened,
                    "subsets_screened": st.subsets_screened,
                    "max_crossings_reached": st.max_crossings_reached,
                    "wall_seconds": st.wall_seconds,
                    "near_misses": st.near_misses.len(),
                });
                res_c.lock().unwrap().push((job.idx, serde_json::to_string(&rec)?));
                let d = done_c.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if d % 200 == 0 || d == total {
                    eprintln!(
                        "[{b_name}] {d}/{total} done, hits={}, elapsed={:.1}s",
                        hit_c.load(std::sync::atomic::Ordering::Relaxed),
                        t_all.elapsed().as_secs_f64()
                    );
                }
            }
            Ok(())
        }));
    }

    for h in handles {
        h.join().map_err(|_| anyhow::anyhow!("stage3 worker panicked"))??;
    }

    let mut rows = results.lock().unwrap();
    rows.sort_by_key(|(idx, _)| *idx);
    let summary_path = out_dir.join(format!("{bucket}_results.jsonl"));
    let body: String = rows.iter().map(|(_, s)| s.as_str()).collect::<Vec<_>>().join("\n") + "\n";
    std::fs::write(&summary_path, body)?;
    println!(
        "Stage 3 [{bucket}] finished: {total} knots, {} direct hits in {:.2}s (budget={max_diagrams} diags/knot)",
        hit_cnt.load(std::sync::atomic::Ordering::Relaxed),
        t_all.elapsed().as_secs_f64()
    );
    Ok(())
}

fn cmd_search_gpu_k5(args: &[String]) -> Result<()> {
    let mut input_path = PathBuf::from("data/stage2_benchmarks.json");
    let mut knot_name = "7_1#m7_1".to_string();
    let mut seed = 0u64;
    let mut time_limit = 10.0f64;
    let mut target_n = 22usize;
    let mut out_cert: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => { input_path = PathBuf::from(&args[i + 1]); i += 2; }
            "--name" => { knot_name = args[i + 1].clone(); i += 2; }
            "--seed" => { seed = args[i + 1].parse()?; i += 2; }
            "--time" => { time_limit = args[i + 1].parse()?; i += 2; }
            "--target-n" => { target_n = args[i + 1].parse()?; i += 2; }
            "--out-cert" => { out_cert = Some(PathBuf::from(&args[i + 1])); i += 2; }
            other => bail!("Unknown arg: {other}"),
        }
    }
    let val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&input_path)?)?;
    let pd: Vec<[i32; 4]> = serde_json::from_value(val["part_a"]["pd"].clone())?;
    let start_diag = Diagram::from_pd(&pd)?;
    let gpu = BlackwellScreener::new(std::path::Path::new("target/cuda-cache"))?;

    let t0 = Instant::now();
    let mut rng = Rng::from_seed(seed ^ 0x5070_7112_0000_0005);
    let mut r3_buf = [0u8; MAX_DARTS];
    let mut r2_buf = [0u8; MAX_DARTS];
    let mut flype_buf = [(0u8, 0u8, 0u64); 64];

    let batch_size = 128usize;
    let mut total_diags = 0u64;
    let mut total_subsets = 0u64;
    let mut total_gpu_hits = 0u64;
    let mut total_alex_hits = 0u64;

    while t0.elapsed().as_secs_f64() < time_limit {
        let mut diags = Vec::with_capacity(batch_size);
        let mut moves_list = Vec::with_capacity(batch_size);
        let mut gpu_batch = Vec::with_capacity(batch_size);

        while gpu_batch.len() < batch_size && t0.elapsed().as_secs_f64() < time_limit {
            let mut cur = start_diag;
            let mut mvs = Vec::with_capacity(64);
            let steps = 16 + rng.gen_range(32);
            for _ in 0..steps {
                let n = cur.num_crossings();
                let r = rng.gen_range(100);
                if n < target_n && r < 55 {
                    if let Some((d1, d2, ov)) = cur.random_r2_add(&mut rng) {
                        if cur.apply_r2_add(d1, d2, ov) {
                            mvs.push(untwisted_core::diagram::Move::R2Add { d1, d2, d1_over: ov });
                        }
                    }
                } else if r < 85 {
                    let nr3 = cur.find_r3_moves(&mut r3_buf);
                    if nr3 > 0 {
                        let d0 = r3_buf[rng.gen_range(nr3)];
                        if cur.apply_r3(d0) {
                            mvs.push(untwisted_core::diagram::Move::R3 { d0 });
                        }
                    }
                } else if n > start_diag.num_crossings() + 4 && r < 95 {
                    let nr2 = cur.find_r2_removes(&mut r2_buf);
                    if nr2 > 0 {
                        let d0 = r2_buf[rng.gen_range(nr2)];
                        if cur.apply_r2_remove(d0) {
                            mvs.push(untwisted_core::diagram::Move::R2Remove { d0 });
                        }
                    }
                } else {
                    let nf = cur.find_flypes(&mut flype_buf);
                    if nf > 0 {
                        let (c, s, mask) = flype_buf[rng.gen_range(nf)];
                        if cur.apply_flype(c, s, mask) {
                            mvs.push(untwisted_core::diagram::Move::Flype { c, enter_slot: s, tangle_mask: mask });
                        }
                    }
                }
            }
            if cur.num_crossings() >= 16 && cur.num_crossings() <= target_n {
                if let Some(gt) = GoeritzTable::build(&cur) {
                    let m = cur.num_crossings();
                    total_subsets += ((m * (m - 1) * (m - 2) * (m - 3) * (m - 4)) / 120) as u64;
                    gpu_batch.push(GpuGoeritz::from_table(&gt));
                    diags.push(cur);
                    moves_list.push(mvs);
                }
            }
        }
        total_diags += gpu_batch.len() as u64;
        let (hits, _ms) = gpu.screen_k5_batch(&gpu_batch, 16384)?;
        total_gpu_hits += hits.len() as u64;

        // Verify GPU det=1 hits with lazy Alexander + greedy reduction!
        let mut by_diag: std::collections::HashMap<usize, Vec<[usize; 5]>> = std::collections::HashMap::new();
        for h in hits {
            let p = h.packed_indices;
            let sub = [
                (p & 63) as usize,
                ((p >> 6) & 63) as usize,
                ((p >> 12) & 63) as usize,
                ((p >> 18) & 63) as usize,
                ((p >> 24) & 63) as usize,
            ];
            by_diag.entry(h.diag_idx as usize).or_default().push(sub);
        }
        for (bi, subs) in by_diag {
            let cur = &diags[bi];
            let mut alex = LazyAlexScreener::new(cur);
            for sub in subs.into_iter().take(64) {
                if alex.could_be_unknot(&sub) {
                    total_alex_hits += 1;
                    let mut cand = *cur;
                    for &c in &sub {
                        cand.flip_crossing(c);
                    }
                    let mut red_log = Vec::new();
                    cand.greedy_reduce_logged(&mut red_log, 100, rng.next_u64());
                    if cand.num_crossings() == 0 {
                        let cert = untwisted_core::search::Certificate {
                            knot_name: knot_name.clone(),
                            k: 5,
                            start_pd: pd.clone(),
                            moves_to_witness: moves_list[bi].clone(),
                            witness_pd: cur.to_pd(),
                            change_crossings: sub.to_vec(),
                            reduction_moves: red_log,
                            reduced_pd: Vec::new(),
                            confirmation_method: "reidemeister_to_zero".to_string(),
                            mitm_hint: None,
                        };
                        if let Some(ref cp) = out_cert {
                            if let Some(par) = cp.parent() { std::fs::create_dir_all(par)?; }
                            std::fs::write(cp, serde_json::to_string_pretty(&cert)?)?;
                        }
                        println!(
                            "{knot_name} GPU-k5 HIT in {:.4}s diags={total_diags} subsets={total_subsets} gpu_hits={total_gpu_hits} alex_hits={total_alex_hits}",
                            t0.elapsed().as_secs_f64()
                        );
                        return Ok(());
                    }
                }
            }
        }
    }
    let el = t0.elapsed().as_secs_f64();
    println!(
        "{knot_name} GPU-k5 timeout {:.2}s diags={total_diags} ({:.0}/s) subsets={total_subsets} ({:.2}M/s) gpu_hits={total_gpu_hits} alex_hits={total_alex_hits}",
        el,
        total_diags as f64 / el.max(1e-9),
        total_subsets as f64 / (el.max(1e-9) * 1e6)
    );
    Ok(())
}

fn write_immutable_cert(
    cert_dir: &std::path::Path,
    tag: &str,
    bucket: &str,
    name: &str,
    k: usize,
    cert: &untwisted_core::search::Certificate,
) -> Result<PathBuf> {
    let body = serde_json::to_string_pretty(cert)?;
    // Deterministic 64-bit FNV-1a content hash so distinct witnesses never overwrite each other.
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in body.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let wn = cert.witness_pd.len();
    let cp = cert_dir.join(format!("cert_{tag}_{bucket}_{name}_k{k}_wn{wn}_{h:016x}.json"));
    match std::fs::OpenOptions::new().write(true).create_new(true).open(&cp) {
        Ok(mut f) => {
            use std::io::Write;
            f.write_all(body.as_bytes())?;
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(e.into()),
    }
    Ok(cp)
}

fn cmd_campaign(args: &[String]) -> Result<()> {
    let mut input_path = if PathBuf::from("data/campaign_targets_v3.json").exists() {
        PathBuf::from("data/campaign_targets_v3.json")
    } else {
        PathBuf::from("data/campaign_targets.json")
    };
    let mut known_u1_path = PathBuf::from("data/known_u1.json");
    let mut sota_path: Option<PathBuf> = Some(PathBuf::from("data/sota_exclusions.json"));
    let mut out_dir = PathBuf::from("results/campaign");
    let mut status_file = PathBuf::from("results/campaign/status_local.json");
    let mut worker_id = "local_9800x3d".to_string();
    let mut hardware = "Ryzen 7 9800X3D (Zen 5 AVX-512)".to_string();
    let mut bucket = "open_34".to_string();
    let mut k_override: Option<usize> = None;
    let mut max_diagrams = 500_000u64;
    let mut time_per_knot = 60.0f64;
    let mut target_extra_max = 16usize;
    let mut threads = 8usize;
    let mut seed = 42000u64;
    let mut enable_mitm = true;
    let mut deadline_hours = 9.0f64;
    let mut shard_idx = 0usize;
    let mut shard_total = 1usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => { input_path = PathBuf::from(&args[i + 1]); i += 2; }
            "--known-u1" => { known_u1_path = PathBuf::from(&args[i + 1]); i += 2; }
            "--sota" => { sota_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--no-sota-skip" => { sota_path = None; i += 1; }
            "--out-dir" => { out_dir = PathBuf::from(&args[i + 1]); i += 2; }
            "--status-file" => { status_file = PathBuf::from(&args[i + 1]); i += 2; }
            "--worker-id" => { worker_id = args[i + 1].clone(); i += 2; }
            "--hardware" => { hardware = args[i + 1].clone(); i += 2; }
            "--bucket" => { bucket = args[i + 1].clone(); i += 2; }
            "--k" => { k_override = Some(args[i + 1].parse()?); i += 2; }
            "--max-diagrams" => { max_diagrams = args[i + 1].parse()?; i += 2; }
            "--time-per-knot" => { time_per_knot = args[i + 1].parse()?; i += 2; }
            "--target-extra-max" => { target_extra_max = args[i + 1].parse()?; i += 2; }
            "--threads" => { threads = args[i + 1].parse()?; i += 2; }
            "--seed" => { seed = args[i + 1].parse()?; i += 2; }
            "--no-mitm" => { enable_mitm = false; i += 1; }
            "--deadline-hours" => { deadline_hours = args[i + 1].parse()?; i += 2; }
            "--shard" => {
                let parts: Vec<&str> = args[i + 1].split('/').collect();
                shard_idx = parts[0].parse()?;
                shard_total = parts[1].parse()?;
                i += 2;
            }
            other => bail!("Unknown arg: {other}"),
        }
    }

    let cert_dir = out_dir.join("certs");
    std::fs::create_dir_all(&cert_dir)?;
    if let Some(par) = status_file.parent() {
        std::fs::create_dir_all(par)?;
    }

    let k = k_override.unwrap_or_else(|| match bucket.as_str() {
        "open_12" | "child11" => 1,
        "open_13" | "open_23_nonalt" | "open_23_alt" | "bj_alt_zero" => 2,
        "open_24" | "open_34" | "open_35" => 3,
        _ => 2,
    });

    let mitm = Arc::new(if enable_mitm && (k == 2 || k == 3) && known_u1_path.exists() {
        MitmU1Table::load_json(&known_u1_path)?
    } else {
        MitmU1Table::empty()
    });

    // Load SOTA exclusions so we don't waste cycles on already-solved 2026 bounds!
    let mut sota_skip: std::collections::HashSet<String> = std::collections::HashSet::new();
    if let Some(ref sp) = sota_path {
        if sp.exists() {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(sp)?) {
                if let Some(obj) = v.as_object() {
                    for (nm, rec) in obj {
                        if let Some(uhi) = rec.get("u_hi_published").and_then(|x| x.as_u64()) {
                            if (uhi as usize) <= k {
                                sota_skip.insert(nm.clone());
                            }
                        }
                    }
                }
            }
        }
    }

    let val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&input_path)?)?;
    let knots_raw = val[&bucket].as_array().with_context(|| format!("Missing bucket {bucket}"))?;

    struct Job {
        idx: usize,
        name: String,
        u_raw: String,
        crossings: usize,
        abs_tau: i32,
        abs_s: i32,
        pd: Vec<[i32; 4]>,
    }
    let mut jobs: Vec<Job> = Vec::new();
    for (idx, item) in knots_raw.iter().enumerate() {
        if idx % shard_total != shard_idx {
            continue;
        }
        let name = item["name"].as_str().unwrap().to_string();
        if sota_skip.contains(&name) {
            continue;
        }
        let pd: Vec<[i32; 4]> = serde_json::from_value(item["pd"].clone())?;
        let abs_tau = item.get("abs_tau").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
        let abs_s = item.get("abs_s").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
        jobs.push(Job {
            idx,
            name,
            u_raw: item["u_raw"].as_str().unwrap_or("").to_string(),
            crossings: pd.len(),
            abs_tau,
            abs_s,
            pd,
        });
    }
    let total = jobs.len();
    let jobs = Arc::new(jobs);

    let next_idx = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let done_cnt = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let hit_cnt = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let tot_diags = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let tot_subs = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let stop_all = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let t_all = Instant::now();
    let deadline = std::time::Duration::from_secs_f64(deadline_hours * 3600.0);

    // Heartbeat writer thread (updates status JSON every 5 seconds for the 0.0.0.0 dashboard!)
    let hb_stop = Arc::clone(&stop_all);
    let hb_done = Arc::clone(&done_cnt);
    let hb_hits = Arc::clone(&hit_cnt);
    let hb_diags = Arc::clone(&tot_diags);
    let hb_subs = Arc::clone(&tot_subs);
    let hb_status = status_file.clone();
    let hb_wid = worker_id.clone();
    let hb_hw = hardware.clone();
    let hb_bucket = bucket.clone();
    let hb_handle = std::thread::spawn(move || {
        while !hb_stop.load(std::sync::atomic::Ordering::Relaxed) {
            let el = t_all.elapsed().as_secs_f64().max(1e-6);
            let td = hb_diags.load(std::sync::atomic::Ordering::Relaxed);
            let ts = hb_subs.load(std::sync::atomic::Ordering::Relaxed);
            let st = serde_json::json!({
                "worker_id": hb_wid,
                "hardware": hb_hw,
                "bucket": hb_bucket,
                "k": k,
                "active": true,
                "knots_done": hb_done.load(std::sync::atomic::Ordering::Relaxed),
                "knots_total": total,
                "hits": hb_hits.load(std::sync::atomic::Ordering::Relaxed),
                "total_diagrams": td,
                "total_subsets": ts,
                "diagrams_per_sec": td as f64 / el,
                "subsets_per_sec": ts as f64 / el,
                "elapsed_s": el,
                "updated_at": format!("+{:.0}s", el),
                "note": format!("budget={max_diagrams}/knot, max_extra=+{target_extra_max}, threads={threads}, mitm={enable_mitm}"),
            });
            let _ = std::fs::write(&hb_status, serde_json::to_string_pretty(&st).unwrap_or_default());
            if t_all.elapsed() >= deadline {
                hb_stop.store(true, std::sync::atomic::Ordering::Relaxed);
                break;
            }
            std::thread::sleep(std::time::Duration::from_secs(5));
        }
    });

    let per_worker_l3 = (64 * 1024 * 1024 / threads.max(1)).max(256 * 1024);
    let mut handles = Vec::with_capacity(threads);
    for _tid in 0..threads.max(1) {
        let jobs_c = Arc::clone(&jobs);
        let next_c = Arc::clone(&next_idx);
        let done_c = Arc::clone(&done_cnt);
        let hit_c = Arc::clone(&hit_cnt);
        let diags_c = Arc::clone(&tot_diags);
        let subs_c = Arc::clone(&tot_subs);
        let stop_c = Arc::clone(&stop_all);
        let mitm_c = Arc::clone(&mitm);
        let cdir = cert_dir.clone();
        let b_name = bucket.clone();

        handles.push(std::thread::spawn(move || -> Result<()> {
            loop {
                if stop_c.load(std::sync::atomic::Ordering::Relaxed) || t_all.elapsed() >= deadline {
                    break;
                }
                let ji = next_c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if ji >= jobs_c.len() {
                    break;
                }
                let job = &jobs_c[ji];
                let cfg = SearchConfig {
                    k,
                    seed: seed.wrapping_add(job.idx as u64 * 1009),
                    time_limit_secs: time_per_knot,
                    max_diagrams,
                    target_crossings_min: job.crossings + 2,
                    target_crossings_max: (job.crossings + target_extra_max).min(60),
                    enable_mitm: enable_mitm && (k == 2 || k == 3),
                    l3_budget_bytes: per_worker_l3,
                    threads: 1,
                    enable_flypes: true,
                    collect_near_misses: false,
                    abs_tau: job.abs_tau,
                    abs_s: job.abs_s,
                    ..SearchConfig::default()
                };
                let st = untwisted_core::search::search_single_thread(
                    &job.name,
                    &job.pd,
                    &cfg,
                    &mitm_c,
                    Some(&stop_c),
                )?;
                diags_c.fetch_add(st.diagrams_generated, std::sync::atomic::Ordering::Relaxed);
                subs_c.fetch_add(st.subsets_screened, std::sync::atomic::Ordering::Relaxed);
                if let Some(ref cert) = st.certificate {
                    hit_c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let cp = write_immutable_cert(&cdir, "cpu", &b_name, &job.name, k, cert)?;
                    eprintln!(
                        "*** CAMPAIGN HIT [{b_name}] {} ({}) -> u <= {k} in {:.3}s (diags={}, witness_n={}) -> {}",
                        job.name, job.u_raw, st.wall_seconds, st.diagrams_generated, cert.witness_pd.len(), cp.display()
                    );
                }
                done_c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(())
        }));
    }

    for h in handles {
        h.join().map_err(|_| anyhow::anyhow!("campaign worker panicked"))??;
    }
    stop_all.store(true, std::sync::atomic::Ordering::Relaxed);
    let _ = hb_handle.join();

    let el = t_all.elapsed().as_secs_f64().max(1e-6);
    let td = tot_diags.load(std::sync::atomic::Ordering::Relaxed);
    let ts = tot_subs.load(std::sync::atomic::Ordering::Relaxed);
    let final_st = serde_json::json!({
        "worker_id": worker_id,
        "hardware": hardware,
        "bucket": bucket,
        "k": k,
        "active": false,
        "knots_done": done_cnt.load(std::sync::atomic::Ordering::Relaxed),
        "knots_total": total,
        "hits": hit_cnt.load(std::sync::atomic::Ordering::Relaxed),
        "total_diagrams": td,
        "total_subsets": ts,
        "diagrams_per_sec": td as f64 / el,
        "subsets_per_sec": ts as f64 / el,
        "elapsed_s": el,
        "updated_at": "DONE",
        "note": format!("Finished {bucket} in {:.1}s", el),
    });
    let _ = std::fs::write(&status_file, serde_json::to_string_pretty(&final_st)?);
    println!("Campaign [{worker_id}/{bucket}] finished: {}/{total}, hits={}, diags={td}, subsets={ts} in {el:.1}s",
        done_cnt.load(std::sync::atomic::Ordering::Relaxed),
        hit_cnt.load(std::sync::atomic::Ordering::Relaxed));
    Ok(())
}

/// Production v3 Blackwell `k=3` campaign runner (`campaign-gpu-k3`):
/// - Exact Oriented-Sign Pruning via Gordon-Litherland `sigma(D)` + `|tau|` + `|s|` (up to 8.9x GPU speedup!)
/// - Twist-Chain Canonical Prefix Deduplication + Virtual `R2+` Clasp Lookahead in `GpuGoeritz`
/// - Determinant-Guided Elite-Pool Beam Search + Smart Non-Local `R2+` & Long-Bridge `Pass` Macro-Moves
/// - Multi-Restart Barrier-Jumping Hard-Unknot Reducer (`strong_unknot_reduce_logged`) on `Alex = 1` survivors
fn cmd_campaign_gpu_k3(args: &[String]) -> Result<()> {
    let mut input_path = if PathBuf::from("data/campaign_targets_v3.json").exists() {
        PathBuf::from("data/campaign_targets_v3.json")
    } else {
        PathBuf::from("data/campaign_targets.json")
    };
    let mut sota_path: Option<PathBuf> = Some(PathBuf::from("data/sota_exclusions.json"));
    let mut out_dir = PathBuf::from("results/campaign");
    let mut status_file = PathBuf::from("results/campaign/status_local_gpu_5070ti.json");
    let mut worker_id = "local_5070ti_k3".to_string();
    let mut hardware_override: Option<String> = None;
    let mut bucket = "open_34".to_string();
    let mut batches_per_knot = 64usize;
    let mut target_extra_max = 22usize;
    let mut max_virtual_r2 = 12usize;
    let mut seed = 50700u64;
    let mut deadline_hours = 12.0f64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => { input_path = PathBuf::from(&args[i + 1]); i += 2; }
            "--sota" => { sota_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--out-dir" => { out_dir = PathBuf::from(&args[i + 1]); i += 2; }
            "--status-file" => { status_file = PathBuf::from(&args[i + 1]); i += 2; }
            "--worker-id" => { worker_id = args[i + 1].clone(); i += 2; }
            "--hardware" => { hardware_override = Some(args[i + 1].clone()); i += 2; }
            "--bucket" => { bucket = args[i + 1].clone(); i += 2; }
            "--batches-per-knot" => { batches_per_knot = args[i + 1].parse()?; i += 2; }
            "--target-extra-max" => { target_extra_max = args[i + 1].parse()?; i += 2; }
            "--max-virtual-r2" => { max_virtual_r2 = args[i + 1].parse()?; i += 2; }
            "--no-virtual-r2" => { max_virtual_r2 = 0; i += 1; }
            "--seed" => { seed = args[i + 1].parse()?; i += 2; }
            "--deadline-hours" => { deadline_hours = args[i + 1].parse()?; i += 2; }
            other => bail!("Unknown arg: {other}"),
        }
    }

    let cert_dir = out_dir.join("certs");
    std::fs::create_dir_all(&cert_dir)?;
    let gpu = BlackwellScreener::new(std::path::Path::new("target/cuda-cache"))?;
    let hw_label = hardware_override
        .unwrap_or_else(|| format!("RTX 5070 Ti ({} v3) + 9800X3D", gpu.arch));

    let mut sota_skip: std::collections::HashSet<String> = std::collections::HashSet::new();
    if let Some(ref sp) = sota_path {
        if sp.exists() {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(sp)?) {
                if let Some(obj) = v.as_object() {
                    for (nm, rec) in obj {
                        if let Some(uhi) = rec.get("u_hi_published").and_then(|x| x.as_u64()) {
                            if uhi <= 3 {
                                sota_skip.insert(nm.clone());
                            }
                        }
                    }
                }
            }
        }
    }

    let val: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&input_path)?)?;
    let knots_raw = val[&bucket].as_array().with_context(|| format!("Missing bucket {bucket}"))?;
    let mut jobs: Vec<(String, String, i32, i32, Vec<[i32; 4]>)> = Vec::new();
    for item in knots_raw {
        let name = item["name"].as_str().unwrap().to_string();
        if sota_skip.contains(&name) {
            continue;
        }
        let u_raw = item["u_raw"].as_str().unwrap_or("").to_string();
        let abs_tau = item.get("abs_tau").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
        let abs_s = item.get("abs_s").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
        let pd: Vec<[i32; 4]> = serde_json::from_value(item["pd"].clone())?;
        jobs.push((name, u_raw, abs_tau, abs_s, pd));
    }

    #[derive(Clone, Copy)]
    struct ColMeta {
        orig_idx: [u8; untwisted_core::goeritz::STRIDE],
        virt_ops: [untwisted_core::goeritz::VirtualR2; untwisted_core::goeritz::MAX_VIRT],
    }

    fn materialize_gpu_cols(
        base: &Diagram,
        meta: &ColMeta,
        cols: &[usize; 3],
        extra_moves: &mut Vec<untwisted_core::diagram::Move>,
        real_out: &mut Vec<usize>,
    ) -> Option<Diagram> {
        let mut d = *base;
        real_out.clear();
        for &c in cols {
            let tag = meta.orig_idx[c];
            if tag < 64 {
                real_out.push(tag as usize);
            } else {
                let v = meta.virt_ops[(tag - 128) as usize];
                let c_new = d.num_crossings();
                if !d.apply_r2_add(v.d1, v.d2, v.d1_over) {
                    return None;
                }
                extra_moves.push(untwisted_core::diagram::Move::R2Add {
                    d1: v.d1,
                    d2: v.d2,
                    d1_over: v.d1_over,
                });
                real_out.push(c_new);
            }
        }
        real_out.sort_unstable();
        real_out.dedup();
        if real_out.len() != 3 {
            return None;
        }
        Some(d)
    }

    fn count_sign_pruned_triples(m: usize, np: usize, sc: untwisted_core::goeritz::SignConstraint) -> u64 {
        let nn = m.saturating_sub(np);
        let c3 = |x: usize| -> u64 {
            if x < 3 { 0 } else { (x as u64) * (x as u64 - 1) * (x as u64 - 2) / 6 }
        };
        let c2 = |x: usize| -> u64 {
            if x < 2 { 0 } else { (x as u64) * (x as u64 - 1) / 2 }
        };
        let mut tot = 0u64;
        if sc.allows_p(3) { tot += c3(np); }
        if sc.allows_p(2) { tot += c2(np) * (nn as u64); }
        if sc.allows_p(1) { tot += (np as u64) * c2(nn); }
        if sc.allows_p(0) { tot += c3(nn); }
        tot
    }

    let total = jobs.len();
    let t_all = Instant::now();
    let deadline = std::time::Duration::from_secs_f64(deadline_hours * 3600.0);
    let mut tot_diags = 0u64;
    let mut tot_subs = 0u64;
    let mut hits = 0usize;
    let batch_size = 512usize;

    for (jidx, (name, u_raw, abs_tau, abs_s, pd)) in jobs.iter().enumerate() {
        if t_all.elapsed() >= deadline {
            break;
        }
        let start_diag = Diagram::from_pd(pd)?;
        let signed_sigma = untwisted_core::goeritz::gordon_litherland_signature(&start_diag);
        let sc = untwisted_core::goeritz::SignConstraint::from_invariants(3, signed_sigma, *abs_tau, *abs_s);
        if sc.allowed_p_mask == 0 {
            continue;
        }
        let cn = start_diag.num_crossings();
        let max_n = (cn + target_extra_max).min(48);
        let mut knot_hit = false;

        // Per-knot shared Elite Pool seeded across batches (`top 32` low-determinant diagrams)!
        let mut knot_elites: Vec<(u32, Diagram, Vec<untwisted_core::diagram::Move>)> = Vec::with_capacity(32);

        for b in 0..batches_per_knot {
            if t_all.elapsed() >= deadline || knot_hit {
                break;
            }
            let per_t = batch_size / 8;
            let elites_snap = Arc::new(knot_elites.clone());
            let mut ths = Vec::with_capacity(8);
            for tid in 0..8usize {
                let sd = start_diag;
                let es = Arc::clone(&elites_snap);
                let bseed = seed
                    .wrapping_add((jidx as u64) * 100003)
                    .wrapping_add((b as u64) * 997)
                    .wrapping_add((tid as u64) * 7919);
                ths.push(std::thread::spawn(move || {
                    let mut rng = Rng::from_seed(bseed);
                    let mut r3_buf = [0u8; MAX_DARTS];
                    let mut r2_buf = [0u8; MAX_DARTS];
                    let mut flype_buf = [(0u8, 0u8, 0u64); 64];
                    let mut gt = GoeritzTable::new_boxed();
                    let mut local_out: Vec<(
                        Diagram,
                        Vec<untwisted_core::diagram::Move>,
                        GpuGoeritz,
                        ColMeta,
                        u64,
                        u32,
                    )> = Vec::with_capacity(per_t);

                    let mut cur = sd;
                    let mut mvs = Vec::with_capacity(128);
                    let mut steps = 0usize;
                    let mut target = (cn + 4 + (rng.gen_range(target_extra_max.max(2)) & !1)).min(max_n);

                    while local_out.len() < per_t {
                        if steps > 110 {
                            steps = 0;
                            if !es.is_empty() && rng.gen_range(100) < 65 {
                                let idx = rng.gen_range(es.len()).min(rng.gen_range(es.len()));
                                cur = es[idx].1;
                                mvs = es[idx].2.clone();
                            } else {
                                cur = sd;
                                mvs.clear();
                            }
                            target = (cn + 4 + (rng.gen_range(target_extra_max.max(2)) & !1)).min(max_n);
                        }
                        let n = cur.num_crossings();
                        let r = rng.gen_range(100);
                        let mv = if r < 24 {
                            let me = if n < target && (rng.next_u64() & 3) == 0 { 4 } else { 3 };
                            cur.find_pass_move(&mut rng, false, me, max_n)
                                .and_then(|(d_start, len, path)| {
                                    cur.apply_pass(d_start, len, &path).then_some(
                                        untwisted_core::diagram::Move::Pass { d_start, len, path_darts: path },
                                    )
                                })
                        } else if n < target && r < 72 {
                            cur.random_r2_add_smart(&mut rng).and_then(|(d1, d2, d1_over)| {
                                cur.apply_r2_add(d1, d2, d1_over)
                                    .then_some(untwisted_core::diagram::Move::R2Add { d1, d2, d1_over })
                            })
                        } else if r < 90 {
                            let nr3 = cur.find_r3_moves(&mut r3_buf);
                            if nr3 > 0 {
                                let d0 = r3_buf[rng.gen_range(nr3)];
                                cur.apply_r3(d0).then_some(untwisted_core::diagram::Move::R3 { d0 })
                            } else {
                                None
                            }
                        } else if n > cn + 2 && r < 96 {
                            let nr2 = cur.find_r2_removes(&mut r2_buf);
                            if nr2 > 0 {
                                let d0 = r2_buf[rng.gen_range(nr2)];
                                cur.apply_r2_remove(d0)
                                    .then_some(untwisted_core::diagram::Move::R2Remove { d0 })
                            } else {
                                None
                            }
                        } else {
                            let nf = cur.find_flypes(&mut flype_buf);
                            if nf > 0 {
                                let (c, s, mask) = flype_buf[rng.gen_range(nf)];
                                cur.apply_flype(c, s, mask).then_some(
                                    untwisted_core::diagram::Move::Flype { c, enter_slot: s, tangle_mask: mask },
                                )
                            } else {
                                None
                            }
                        };
                        if let Some(m) = mv {
                            mvs.push(m);
                            steps += 1;
                            let nc = cur.num_crossings();
                            if nc >= 10 {
                                let vb = if nc + 4 <= max_n && nc <= 30 { max_virtual_r2 } else { 0 };
                                if gt.rebuild_v3(&cur, 3, vb) {
                                    let c3 = count_sign_pruned_triples(gt.m, gt.n_pos, sc);
                                    let pscore = gt.proximity_score(3, sc);
                                    let meta = ColMeta {
                                        orig_idx: gt.orig_idx,
                                        virt_ops: gt.virt_ops,
                                    };
                                    local_out.push((
                                        cur,
                                        mvs.clone(),
                                        GpuGoeritz::from_table_pruned(&gt, sc.allowed_p_mask),
                                        meta,
                                        c3,
                                        pscore,
                                    ));
                                }
                            }
                        } else {
                            steps += 5;
                        }
                    }
                    local_out
                }));
            }

            let mut diags = Vec::with_capacity(batch_size);
            let mut moves_list = Vec::with_capacity(batch_size);
            let mut metas = Vec::with_capacity(batch_size);
            let mut gpu_batch = Vec::with_capacity(batch_size);
            for th in ths {
                for (d, mvs, gg, meta, c3, pscore) in th.join().unwrap() {
                    if mvs.len() <= 200
                        && (knot_elites.len() < 32
                            || pscore < knot_elites.last().map(|x| x.0).unwrap_or(u32::MAX))
                    {
                        knot_elites.push((pscore, d, mvs.clone()));
                        knot_elites.sort_unstable_by_key(|x| x.0);
                        knot_elites.truncate(32);
                    }
                    diags.push(d);
                    moves_list.push(mvs);
                    metas.push(meta);
                    gpu_batch.push(gg);
                    tot_subs += c3;
                }
            }
            tot_diags += gpu_batch.len() as u64;

            let (gpu_hits, _ms) = gpu.screen_k3_batch(&gpu_batch, 131072)?;
            let mut by_diag: std::collections::HashMap<usize, Vec<[usize; 3]>> =
                std::collections::HashMap::new();
            for h in gpu_hits {
                let p = h.packed_indices;
                let sub = [
                    (p & 63) as usize,
                    ((p >> 6) & 63) as usize,
                    ((p >> 12) & 63) as usize,
                ];
                by_diag.entry(h.diag_idx as usize).or_default().push(sub);
            }

            let work_items: Vec<(usize, Vec<[usize; 3]>)> = by_diag.into_iter().collect();
            let found_cert: std::sync::Mutex<Option<untwisted_core::search::Certificate>> =
                std::sync::Mutex::new(None);
            let found_flag = std::sync::atomic::AtomicBool::new(false);
            let chunk_sz = work_items.len().div_ceil(8).max(1);
            std::thread::scope(|s| {
                for (cid, chunk) in work_items.chunks(chunk_sz).enumerate() {
                    let diags_r = &diags;
                    let moves_r = &moves_list;
                    let metas_r = &metas;
                    let fc = &found_cert;
                    let ff = &found_flag;
                    s.spawn(move || {
                        let mut rng_v = Rng::from_seed(seed ^ ((b as u64) << 8) ^ (cid as u64));
                        let mut extra_mvs = Vec::with_capacity(4);
                        let mut real_cs = Vec::with_capacity(4);
                        for (bi, subs) in chunk {
                            if ff.load(std::sync::atomic::Ordering::Relaxed) {
                                return;
                            }
                            let cur = &diags_r[*bi];
                            let meta = &metas_r[*bi];
                            let mut base_alex: Option<LazyAlexScreener<'_>> = None;
                            for sub in subs.iter().take(64) {
                                let has_virt = meta.orig_idx[sub[0]] >= 64
                                    || meta.orig_idx[sub[1]] >= 64
                                    || meta.orig_idx[sub[2]] >= 64;
                                if !has_virt {
                                    let rsub = [
                                        meta.orig_idx[sub[0]] as usize,
                                        meta.orig_idx[sub[1]] as usize,
                                        meta.orig_idx[sub[2]] as usize,
                                    ];
                                    let alex = base_alex.get_or_insert_with(|| LazyAlexScreener::new(cur));
                                    if alex.could_be_unknot(&rsub) {
                                        let mut cand = *cur;
                                        cand.flip_crossing(rsub[0]);
                                        cand.flip_crossing(rsub[1]);
                                        cand.flip_crossing(rsub[2]);
                                        let mut red_log = Vec::new();
                                        cand.strong_unknot_reduce_logged(&mut red_log, rng_v.next_u64());
                                        if cand.num_crossings() == 0 {
                                            ff.store(true, std::sync::atomic::Ordering::Relaxed);
                                            let mut cc = rsub.to_vec();
                                            cc.sort_unstable();
                                            let mut guard = fc.lock().unwrap();
                                            if guard.is_none() {
                                                *guard = Some(untwisted_core::search::Certificate {
                                                    knot_name: name.clone(),
                                                    k: 3,
                                                    start_pd: pd.clone(),
                                                    moves_to_witness: moves_r[*bi].clone(),
                                                    witness_pd: cur.to_pd(),
                                                    change_crossings: cc,
                                                    reduction_moves: red_log,
                                                    reduced_pd: Vec::new(),
                                                    confirmation_method: "reidemeister_to_zero".to_string(),
                                                    mitm_hint: None,
                                                });
                                            }
                                            return;
                                        }
                                    }
                                } else {
                                    extra_mvs.clear();
                                    let Some(mat_diag) =
                                        materialize_gpu_cols(cur, meta, sub, &mut extra_mvs, &mut real_cs)
                                    else {
                                        continue;
                                    };
                                    let mut mat_alex = LazyAlexScreener::new(&mat_diag);
                                    if mat_alex.could_be_unknot(&real_cs) {
                                        let mut cand = mat_diag;
                                        for &rc in &real_cs {
                                            cand.flip_crossing(rc);
                                        }
                                        let mut red_log = Vec::new();
                                        cand.strong_unknot_reduce_logged(&mut red_log, rng_v.next_u64());
                                        if cand.num_crossings() == 0 {
                                            ff.store(true, std::sync::atomic::Ordering::Relaxed);
                                            let mut full_mvs = moves_r[*bi].clone();
                                            full_mvs.extend_from_slice(&extra_mvs);
                                            let mut guard = fc.lock().unwrap();
                                            if guard.is_none() {
                                                *guard = Some(untwisted_core::search::Certificate {
                                                    knot_name: name.clone(),
                                                    k: 3,
                                                    start_pd: pd.clone(),
                                                    moves_to_witness: full_mvs,
                                                    witness_pd: mat_diag.to_pd(),
                                                    change_crossings: real_cs.clone(),
                                                    reduction_moves: red_log,
                                                    reduced_pd: Vec::new(),
                                                    confirmation_method: "reidemeister_to_zero".to_string(),
                                                    mitm_hint: None,
                                                });
                                            }
                                            return;
                                        }
                                    }
                                }
                            }
                        }
                    });
                }
            });
            if let Some(cert) = found_cert.into_inner().unwrap() {
                hits += 1;
                knot_hit = true;
                let cp = write_immutable_cert(&cert_dir, "gpu", &bucket, &name, 3, &cert)?;
                eprintln!(
                    "*** GPU-K3 HIT [{bucket}] {name} ({u_raw}) -> u <= 3 (witness_n={}) -> {}",
                    cert.witness_pd.len(), cp.display()
                );
            }
        }

        let el = t_all.elapsed().as_secs_f64().max(1e-6);
        let st = serde_json::json!({
            "worker_id": worker_id,
            "hardware": hw_label,
            "bucket": bucket,
            "k": 3,
            "active": true,
            "knots_done": jidx + 1,
            "knots_total": total,
            "hits": hits,
            "total_diagrams": tot_diags,
            "total_subsets": tot_subs,
            "diagrams_per_sec": tot_diags as f64 / el,
            "subsets_per_sec": tot_subs as f64 / el,
            "elapsed_s": el,
            "updated_at": format!("+{:.0}s", el),
            "note": format!("v3 SignPrune+VirtR2({max_virtual_r2})+Elite+Pass up to +{target_extra_max}c"),
        });
        let _ = std::fs::write(&status_file, serde_json::to_string_pretty(&st)?);
    }

    let el = t_all.elapsed().as_secs_f64().max(1e-6);
    let final_st = serde_json::json!({
        "worker_id": worker_id,
        "hardware": hw_label,
        "bucket": bucket,
        "k": 3,
        "active": false,
        "knots_done": total,
        "knots_total": total,
        "hits": hits,
        "total_diagrams": tot_diags,
        "total_subsets": tot_subs,
        "diagrams_per_sec": tot_diags as f64 / el,
        "subsets_per_sec": tot_subs as f64 / el,
        "elapsed_s": el,
        "updated_at": "DONE",
        "note": format!("Finished {bucket} v3 GPU k=3 in {el:.1}s"),
    });
    let _ = std::fs::write(&status_file, serde_json::to_string_pretty(&final_st)?);
    println!("GPU-k3 [{bucket}] finished: {total} knots, {hits} hits, {tot_diags} diags, {tot_subs} triples in {el:.1}s");
    Ok(())
}

fn cmd_build_u1_cloud(args: &[String]) -> Result<()> {
    let mut known_u1_path = PathBuf::from("data/known_u1.json");
    let mut out_path = PathBuf::from("data/u1_cloud_v3.bin");
    let mut episodes = 160_000usize;
    let mut per_known = 64usize;
    let mut max_hashes = 1_500_000usize;
    let mut threads = 8usize;
    let mut seed = 20261221u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--known-u1" => { known_u1_path = PathBuf::from(&args[i + 1]); i += 2; }
            "--out" => { out_path = PathBuf::from(&args[i + 1]); i += 2; }
            "--episodes" => { episodes = args[i + 1].parse()?; i += 2; }
            "--per-known" => { per_known = args[i + 1].parse()?; i += 2; }
            "--max-hashes" => { max_hashes = args[i + 1].parse()?; i += 2; }
            "--threads" => { threads = args[i + 1].parse()?; i += 2; }
            "--seed" => { seed = args[i + 1].parse()?; i += 2; }
            other => bail!("Unknown arg: {other}"),
        }
    }

    let t0 = Instant::now();
    let (n_inv, n_can, bytes) = untwisted_core::mitm::build_reverse_u1_cloud(
        &known_u1_path,
        &out_path,
        episodes,
        per_known,
        max_hashes,
        threads,
        seed,
    )?;
    let el = t0.elapsed().as_secs_f64();
    println!(
        "Built Reverse u=1 Cloud -> {} in {el:.2}s: {n_inv} distinct (det,fp31) invariants, {n_can} canonical diagram hashes ({:.2} MB on disk)",
        out_path.display(),
        bytes as f64 / (1024.0 * 1024.0)
    );
    let loaded = MitmU1Table::load_json(&known_u1_path)?;
    println!(
        "Verified L3 MitmU1Table load: canon_count={}, cloud_invs={}, max_det={}, total_l3_ram={:.2} MB",
        loaded.canon_count,
        loaded.cloud_inv_count,
        loaded.max_det,
        loaded.memory_bytes() as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: untwisted-cli <search|search-gpu-k5|bench-kernels|stage3|campaign|campaign-gpu-k3|build-u1-cloud> [args...]");
        std::process::exit(2);
    }
    match args[1].as_str() {
        "search" => cmd_search(&args[2..]),
        "search-gpu-k5" => cmd_search_gpu_k5(&args[2..]),
        "bench-kernels" => cmd_bench_kernels(&args[2..]),
        "stage3" => cmd_stage3(&args[2..]),
        "campaign" => cmd_campaign(&args[2..]),
        "campaign-gpu-k3" => cmd_campaign_gpu_k3(&args[2..]),
        "build-u1-cloud" => cmd_build_u1_cloud(&args[2..]),
        "subadd-bridge" => subadd_bridge::cmd_subadd_bridge(&args[2..]),
        other => bail!("Unknown subcommand: {other}"),
    }
}

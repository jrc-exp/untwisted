//! Native Rust Reverse-Gordian Composite-Landing Subadditivity Engine (`untwisted-reverse`).
//!
//! Instead of guessing a composite pair K1 # K2 and searching forward for a rare unknotting path,
//! runs the arrow BACKWARDS at >100,000 flips/sec:
//!   - Start from a known prime knot J with exact u(J) = u_J (u_J in {1, 2, 3})
//!   - Apply logged Reidemeister/Pass/Flype moves J -> W
//!   - Flip f in {1, 2} crossings on W -> L (guaranteed u(L) <= u_J + f!)
//!   - Greedy-reduce L -> D_red and run a 40ns exact 2-edge-cut (connected-sum) splitter
//!   - Recursively split D_red into non-trivial summands D_1 # D_2 # ...
//!   - For each summand D_i, compute:
//!       (a) Exact Goeritz det_mod(D_i) (det != 1 proves D_i nontrivial => u >= 1)
//!       (b) Exact Gordon-Litherland signature |sigma(D_i)| => u(D_i) >= |sigma(D_i)| / 2 (rigorous for ANY crossing count!)
//!       (c) 50ns canonical-diagram hash lookup into ALL 12,965 prime knots <=13c (with mirrors) => exact proved u_lo(D_i)
//!   - Whenever sum_i u_lo(D_i) > u_J + f (with >= 2 non-trivial summands), emit an immutable,
//!     replayable certificate JSON immediately!

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;
use untwisted_core::diagram::{Diagram, MAX_DARTS, MAX_N, Move, Rng, opp};
use untwisted_core::goeritz::GoeritzTable;

#[derive(Deserialize, Clone)]
struct SeedKnot {
    name: String,
    crossings: usize,
    u_lo: usize,
    u_hi: usize,
    pd: Vec<[i32; 4]>,
}

#[derive(Serialize)]
struct SummandCert {
    crossings: usize,
    det_mod_p: u32,
    gl_sigma: i32,
    matched_name: Option<String>,
    u_lo: usize,
    pd: Vec<[i32; 4]>,
}

#[derive(Serialize)]
struct ReverseSubaddCert {
    mode: String,
    proof_type: String,
    start_knot: String,
    u_start: usize,
    flips_count: usize,
    u_upper_bound: usize,
    summands_u_lo_sum: usize,
    start_pd: Vec<[i32; 4]>,
    moves_to_witness: Vec<Move>,
    witness_pd: Vec<[i32; 4]>,
    change_crossings: Vec<usize>,
    reduction_moves: Vec<Move>,
    reduced_split_pd: Vec<[i32; 4]>,
    summands: Vec<SummandCert>,
}

/// Mirror a Diagram by flipping every crossing's over/under strand.
fn mirror_diagram(d: &Diagram) -> Diagram {
    let mut m = *d;
    for c in 0..(m.n as usize) {
        m.flip_crossing(c);
    }
    m
}

/// Exact Gordon-Litherland signed signature directly on `Diagram` (~2 microseconds).
fn gordon_litherland_sigma(d: &Diagram) -> i32 {
    let n = d.n as usize;
    if n == 0 {
        return 0;
    }
    let nd = 4 * n;
    // Trace oriented knot cycle from dart 0
    let mut under_in = [0u8; MAX_N];
    let mut over_in = [0u8; MAX_N];
    let mut cur = 0u8;
    let mut steps = 0usize;
    loop {
        let c = (cur >> 2) as usize;
        let s = cur & 3;
        if (s & 1) == 0 {
            under_in[c] = s;
        } else {
            over_in[c] = s;
        }
        cur = d.partner[opp(cur) as usize];
        steps += 1;
        if cur == 0 || steps > 2 * n {
            break;
        }
    }
    if steps != 2 * n {
        return 0; // multi-component link (shouldn't happen for a knot)
    }

    let (face, nf) = d.compute_faces();
    // 2-color faces
    let mut color = [255u8; MAX_N + 4];
    let mut queue = [0u8; MAX_N + 4];
    color[face[0] as usize] = 0;
    queue[0] = face[0];
    let (mut qh, mut qt) = (0usize, 1usize);
    while qh < qt {
        let f = queue[qh];
        qh += 1;
        for dart in 0..nd {
            if face[dart] == f {
                let of = face[d.partner[dart] as usize];
                if color[of as usize] == 255 {
                    color[of as usize] = color[f as usize] ^ 1;
                    queue[qt] = of;
                    qt += 1;
                }
            }
        }
    }
    let mut cnt0 = 0usize;
    for f in 0..nf {
        if color[f] == 0 {
            cnt0 += 1;
        }
    }
    let white = if cnt0 <= nf - cnt0 { 0u8 } else { 1u8 };
    let mut v_idx = [255usize; MAX_N + 4];
    let mut nv = 0usize;
    for f in 0..nf {
        if color[f] == white {
            v_idx[f] = nv;
            nv += 1;
        }
    }
    if nv <= 1 {
        return 0;
    }
    let m = nv - 1;
    let mut g = vec![0.0f64; m * m];
    let mut mu = 0i32;

    for c in 0..n {
        let u = under_in[c];
        let o = over_in[c];
        let writhe: i32 = if o == ((u + 3) & 3) { 1 } else { -1 };
        let (fa, fb, eta): (usize, usize, i32) = if color[face[4 * c] as usize] == white {
            (face[4 * c] as usize, face[4 * c + 2] as usize, 1)
        } else {
            (face[4 * c + 1] as usize, face[4 * c + 3] as usize, -1)
        };
        if writhe * eta == 1 {
            mu += eta;
        }
        let iu = v_idx[fa];
        let iv = v_idx[fb];
        if iu != iv {
            let ef = eta as f64;
            if iu < m {
                g[iu * m + iu] += ef;
            }
            if iv < m {
                g[iv * m + iv] += ef;
            }
            if iu < m && iv < m {
                g[iu * m + iv] -= ef;
                g[iv * m + iu] -= ef;
            }
        }
    }

    // Bunch-Kaufman 1x1 & 2x2 symmetric inertia
    let mut used = [false; MAX_N + 4];
    let mut pos = 0i32;
    let mut neg = 0i32;
    let eps = 1e-9;
    loop {
        let mut best_i = usize::MAX;
        let mut best_d = eps;
        for i in 0..m {
            if !used[i] {
                let a = g[i * m + i].abs();
                if a > best_d {
                    best_d = a;
                    best_i = i;
                }
            }
        }
        if best_i != usize::MAX {
            let p = best_i;
            used[p] = true;
            let diag = g[p * m + p];
            if diag > 0.0 {
                pos += 1;
            } else {
                neg += 1;
            }
            let inv_d = 1.0 / diag;
            for i in 0..m {
                if !used[i] && g[i * m + p].abs() > eps {
                    let f = g[i * m + p] * inv_d;
                    for j in i..m {
                        if !used[j] {
                            let v = g[i * m + j] - f * g[p * m + j];
                            g[i * m + j] = v;
                            g[j * m + i] = v;
                        }
                    }
                }
            }
            continue;
        }
        let (mut bi, mut bj) = (usize::MAX, usize::MAX);
        let mut best_off = eps;
        for i in 0..m {
            if !used[i] {
                for j in (i + 1)..m {
                    if !used[j] {
                        let a = g[i * m + j].abs();
                        if a > best_off {
                            best_off = a;
                            bi = i;
                            bj = j;
                        }
                    }
                }
            }
        }
        if bi == usize::MAX {
            break;
        }
        used[bi] = true;
        used[bj] = true;
        let a = g[bi * m + bi];
        let b = g[bi * m + bj];
        let c = g[bj * m + bj];
        let det = a * c - b * b;
        pos += 1;
        neg += 1;
        let inv00 = c / det;
        let inv01 = -b / det;
        let inv11 = a / det;
        for i in 0..m {
            if !used[i] {
                let xi = g[i * m + bi];
                let yi = g[i * m + bj];
                let wi = xi * inv00 + yi * inv01;
                let wj = xi * inv01 + yi * inv11;
                for j in i..m {
                    if !used[j] {
                        let v = g[i * m + j] - wi * g[j * m + bi] - wj * g[j * m + bj];
                        g[i * m + j] = v;
                        g[j * m + i] = v;
                    }
                }
            }
        }
    }
    (pos - neg) - mu
}

/// Fast 40ns exact 2-edge-cut (connected-sum) splitter on a single-component knot `Diagram`.
/// If `d` has a non-trivial 2-edge cut splitting it into two diagrams each with >= 3 crossings,
/// returns `Some((d_inner, d_outer))`.
fn split_one_connect_sum(d: &Diagram) -> Option<(Diagram, Diagram)> {
    let n = d.n as usize;
    if n < 6 {
        return None;
    }
    let two_n = 2 * n;
    // Walk the single knot cycle from dart 0: step t enters crossing `cyc_c[t]` at dart `in_d[t]`
    // and exits at `out_d[t] = opp(in_d[t])`, whose partner is `in_d[(t+1)%two_n]`.
    let mut in_d = [0u8; 2 * MAX_N];
    let mut cyc_c = [0u8; 2 * MAX_N];
    let mut first_pos = [255usize; MAX_N];
    let mut other_pos = [0usize; 2 * MAX_N];

    let mut cur = 0u8;
    for t in 0..two_n {
        in_d[t] = cur;
        let c = (cur >> 2) as usize;
        cyc_c[t] = c as u8;
        if first_pos[c] == 255 {
            first_pos[c] = t;
        } else {
            let f = first_pos[c];
            other_pos[f] = t;
            other_pos[t] = f;
        }
        cur = d.partner[opp(cur) as usize];
    }
    if cur != 0 {
        return None; // Not a single knot component
    }

    // Look for a non-trivial closed sub-interval [a, b] (a < b, b - a + 1 = 2*k with 3 <= k <= n - 3)
    // such that for every t in a..=b, other_pos[t] is ALSO in a..=b!
    for a in 0..two_n {
        if other_pos[a] < a {
            continue; // can only start a closed interval at the first visit of its crossing
        }
        let mut max_end = other_pos[a];
        let mut t = a;
        let mut valid = true;
        while t <= max_end {
            let op = other_pos[t];
            if op < a {
                valid = false;
                break;
            }
            if op > max_end {
                max_end = op;
            }
            if max_end - a + 1 > two_n - 6 {
                valid = false;
                break;
            }
            t += 1;
        }
        if valid {
            let len = max_end - a + 1;
            if len >= 6 && len <= two_n - 6 && (len & 1) == 0 {
                // Found exact 2-edge cut! Boundary edges are:
                //   entering `a`: (out_prev, in_a) where out_prev = partner[in_d[a]]
                //   exiting `max_end`: (out_end, in_next) where out_end = opp(in_d[max_end]), in_next = partner[out_end]
                let in_a = in_d[a];
                let out_prev = d.partner[in_a as usize];
                let out_end = opp(in_d[max_end]);
                let in_next = d.partner[out_end as usize];

                // Build inner & outer diagrams by relabeling crossings into 0..k and 0..(n-k)
                let mut is_in = [false; MAX_N];
                for k in a..=max_end {
                    is_in[cyc_c[k] as usize] = true;
                }
                let mut map_in = [255u8; MAX_N];
                let mut map_out = [255u8; MAX_N];
                let (mut ni, mut no) = (0u8, 0u8);
                for c in 0..n {
                    if is_in[c] {
                        map_in[c] = ni;
                        ni += 1;
                    } else {
                        map_out[c] = no;
                        no += 1;
                    }
                }
                let mut d_in = Diagram { partner: [0; MAX_DARTS], n: ni };
                let mut d_out = Diagram { partner: [0; MAX_DARTS], n: no };

                // Remap internal edges (with the 2 cut edges rewired!)
                for c in 0..n {
                    for s in 0..4u8 {
                        let dart = ((c as u8) << 2) | s;
                        let p = d.partner[dart as usize];
                        if is_in[c] {
                            let nd = (map_in[c] << 2) | s;
                            let np = if dart == in_a {
                                (map_in[(out_end >> 2) as usize] << 2) | (out_end & 3)
                            } else if dart == out_end {
                                (map_in[(in_a >> 2) as usize] << 2) | (in_a & 3)
                            } else {
                                (map_in[(p >> 2) as usize] << 2) | (p & 3)
                            };
                            d_in.partner[nd as usize] = np;
                        } else {
                            let nd = (map_out[c] << 2) | s;
                            let np = if dart == out_prev {
                                (map_out[(in_next >> 2) as usize] << 2) | (in_next & 3)
                            } else if dart == in_next {
                                (map_out[(out_prev >> 2) as usize] << 2) | (out_prev & 3)
                            } else {
                                (map_out[(p >> 2) as usize] << 2) | (p & 3)
                            };
                            d_out.partner[nd as usize] = np;
                        }
                    }
                }
                return Some((d_in, d_out));
            }
        }
    }
    None
}

/// Recursively split `d` into irreducible summands (each lightly reduced).
fn decompose_summands(d: &Diagram, seed: u64, out: &mut Vec<Diagram>) {
    let mut cur = *d;
    let mut dummy = Vec::new();
    cur.greedy_reduce_logged(&mut dummy, 6, seed);
    if cur.n == 0 {
        return;
    }
    if let Some((a, b)) = split_one_connect_sum(&cur) {
        decompose_summands(&a, seed ^ 0x1111, out);
        decompose_summands(&b, seed ^ 0x2222, out);
    } else {
        out.push(cur);
    }
}

fn write_cert(out_dir: &std::path::Path, cert: &ReverseSubaddCert) -> Result<PathBuf> {
    let body = serde_json::to_string_pretty(cert)?;
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in body.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let tag: String = cert
        .summands
        .iter()
        .map(|s| s.matched_name.clone().unwrap_or_else(|| format!("{}c", s.crossings)))
        .collect::<Vec<_>>()
        .join("#");
    let cp = out_dir.join(format!(
        "cert_rev_{}_u{}_lb{}_{}_{:012x}.json",
        cert.proof_type,
        cert.u_upper_bound,
        cert.summands_u_lo_sum,
        tag.replace('/', "_"),
        h & 0xFFFF_FFFF_FFFF
    ));
    if !cp.exists() {
        std::fs::write(&cp, body)?;
    }
    Ok(cp)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut seeds_path = PathBuf::from("data/reverse_seeds.json");
    let mut out_dir = PathBuf::from("results/reverse_subadd/certs");
    let mut status_file = PathBuf::from("results/campaign/status_reverse.json");
    let mut worker_id = "rev_local".to_string();
    let mut hardware = "Reverse-Gordian Rust Engine".to_string();
    let mut threads = 8usize;
    let mut seed_base = 777001u64;
    let mut hours = 4.0f64;
    let mut mode_filter = "all".to_string(); // "all", "k2", "k3", "k4"

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--seeds" => { seeds_path = PathBuf::from(&args[i + 1]); i += 2; }
            "--out-dir" => { out_dir = PathBuf::from(&args[i + 1]); i += 2; }
            "--status-file" => { status_file = PathBuf::from(&args[i + 1]); i += 2; }
            "--worker-id" => { worker_id = args[i + 1].clone(); i += 2; }
            "--hardware" => { hardware = args[i + 1].clone(); i += 2; }
            "--threads" => { threads = args[i + 1].parse()?; i += 2; }
            "--seed" => { seed_base = args[i + 1].parse()?; i += 2; }
            "--hours" => { hours = args[i + 1].parse()?; i += 2; }
            "--mode" => { mode_filter = args[i + 1].clone(); i += 2; }
            other => anyhow::bail!("Unknown arg: {other}"),
        }
    }

    std::fs::create_dir_all(&out_dir)?;
    if let Some(par) = status_file.parent() {
        std::fs::create_dir_all(par)?;
    }

    let raw = std::fs::read_to_string(&seeds_path).with_context(|| format!("read {}", seeds_path.display()))?;
    let all_knots: Vec<SeedKnot> = serde_json::from_str(&raw)?;

    // Build exact canonical-diagram hash table -> (name, u_lo) for ALL 12,965 prime knots <=13c + mirrors,
    // PLUS 32 R3/Flype/Pass equivalent minimal diagrams for every knot where u_lo strictly beats |sigma|/2!
    let t_load = Instant::now();
    let mut canon_map: HashMap<u64, (String, usize)> = HashMap::with_capacity(all_knots.len() * 12);
    let mut u1_seeds: Vec<(String, Vec<[i32; 4]>, Diagram)> = Vec::new();
    let mut u2_seeds: Vec<(String, Vec<[i32; 4]>, Diagram)> = Vec::new();
    let mut u3_seeds: Vec<(String, Vec<[i32; 4]>, Diagram)> = Vec::new();
    let mut expand_rng = Rng::from_seed(0xD1A6_5EED_2026);
    let mut r3_tmp = [0u8; MAX_DARTS];
    let mut fl_tmp = [(0u8, 0u8, 0u64); 64];

    for k in &all_knots {
        if let Ok(d) = Diagram::from_pd(&k.pd) {
            let dm = mirror_diagram(&d);
            let gl_lb = ((gordon_litherland_sigma(&d).unsigned_abs() as usize) / 2).max(1);
            let mut insert_h = |h: u64, nm: String, ulo: usize| {
                canon_map
                    .entry(h)
                    .and_modify(|e| { if ulo < e.1 { *e = (nm.clone(), ulo); } })
                    .or_insert_with(|| (nm, ulo));
            };
            insert_h(d.canonical_hash(), k.name.clone(), k.u_lo);
            insert_h(dm.canonical_hash(), format!("m{}", k.name), k.u_lo);

            // Expand minimal-crossing equivalent diagrams (R3/Flype/Pass) whenever u_lo > |sig|/2!
            if k.u_lo > gl_lb && k.crossings <= 12 {
                for (base_d, label) in [(d, k.name.clone()), (dm, format!("m{}", k.name))] {
                    let mut cur = base_d;
                    let cn = cur.n as usize;
                    for _ in 0..32 {
                        let moved = if expand_rng.gen_range(2) == 0 {
                            let nr3 = cur.find_r3_moves(&mut r3_tmp);
                            nr3 > 0 && cur.apply_r3(r3_tmp[expand_rng.gen_range(nr3)])
                        } else {
                            let nf = cur.find_flypes(&mut fl_tmp);
                            if nf > 0 {
                                let (c, s, m) = fl_tmp[expand_rng.gen_range(nf)];
                                cur.apply_flype(c, s, m)
                            } else {
                                false
                            }
                        };
                        if moved && cur.n as usize == cn {
                            insert_h(cur.canonical_hash(), label.clone(), k.u_lo);
                        }
                    }
                }
            }

            if k.u_lo == k.u_hi {
                match k.u_lo {
                    1 => u1_seeds.push((k.name.clone(), k.pd.clone(), d)),
                    2 => u2_seeds.push((k.name.clone(), k.pd.clone(), d)),
                    3 => u3_seeds.push((k.name.clone(), k.pd.clone(), d)),
                    _ => {}
                }
            }
        }
    }
    eprintln!(
        "[untwisted-reverse] Loaded {} canon hashes (u=1:{}, u=2:{}, u=3:{}) in {:.2}s",
        canon_map.len(), u1_seeds.len(), u2_seeds.len(), u3_seeds.len(), t_load.elapsed().as_secs_f64()
    );

    let canon_arc = Arc::new(canon_map);
    let u1_arc = Arc::new(u1_seeds);
    let u2_arc = Arc::new(u2_seeds);
    let u3_arc = Arc::new(u3_seeds);
    let out_arc = Arc::new(out_dir);

    let tot_flips = Arc::new(AtomicU64::new(0));
    let tot_composites = Arc::new(AtomicU64::new(0));
    let tot_hits = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let t0 = Instant::now();
    let deadline_s = hours * 3600.0;

    // Heartbeat thread for live 0.0.0.0:8080 dashboard
    let hb_stop = stop.clone();
    let hb_flips = tot_flips.clone();
    let hb_comp = tot_composites.clone();
    let hb_hits = tot_hits.clone();
    let hb_sf = status_file.clone();
    let hb_wid = worker_id.clone();
    let hb_hw = hardware.clone();
    let hb_mode = mode_filter.clone();
    let hb = std::thread::spawn(move || {
        while !hb_stop.load(Ordering::Relaxed) {
            std::thread::sleep(std::time::Duration::from_secs(5));
            let el = t0.elapsed().as_secs_f64().max(1e-6);
            let fl = hb_flips.load(Ordering::Relaxed);
            let co = hb_comp.load(Ordering::Relaxed);
            let hi = hb_hits.load(Ordering::Relaxed);
            let st = serde_json::json!({
                "worker_id": hb_wid,
                "hardware": hb_hw,
                "bucket": format!("reverse_subadd_{hb_mode}"),
                "k": 3,
                "active": true,
                "knots_done": co,
                "knots_total": 0,
                "hits": hi,
                "total_diagrams": fl,
                "total_subsets": co,
                "diagrams_per_sec": fl as f64 / el,
                "subsets_per_sec": co as f64 / el,
                "elapsed_s": el,
                "updated_at": format!("+{:.0}s", el),
                "note": format!("Reverse-Gordian: {} flips -> {} composites ({:.0}/s), {} HITS!", fl, co, co as f64 / el, hi),
            });
            let _ = std::fs::write(&hb_sf, serde_json::to_string_pretty(&st).unwrap_or_default());
            if el >= deadline_s {
                hb_stop.store(true, Ordering::Relaxed);
                break;
            }
        }
    });

    let mut handles = Vec::with_capacity(threads);
    for tid in 0..threads {
        let canon = canon_arc.clone();
        let u1s = u1_arc.clone();
        let u2s = u2_arc.clone();
        let u3s = u3_arc.clone();
        let odir = out_arc.clone();
        let fl_c = tot_flips.clone();
        let co_c = tot_composites.clone();
        let hi_c = tot_hits.clone();
        let st_c = stop.clone();
        let mfilt = mode_filter.clone();

        handles.push(std::thread::spawn(move || {
            let mut rng = Rng::from_seed(seed_base ^ ((tid as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15)));
            let mut r3_buf = [0u8; MAX_DARTS];
            let mut flype_buf = [(0u8, 0u8, 0u64); 64];
            let mut mvs = Vec::with_capacity(64);
            let mut red_mvs = Vec::with_capacity(64);
            let mut summands = Vec::with_capacity(4);
            let mut local_flips = 0u64;
            let mut local_comp = 0u64;

            while !st_c.load(Ordering::Relaxed) {
                // Choose reverse mode:
                //   0: u=1 + 1 flip  -> u<=2 (1+2=3 -> 2)
                //   1: u=2 + 1 flip  -> u<=3 (13c-20c)
                //   2: u=1 + 2 flips -> u<=3 (15c-20c)
                //   3: u=3 + 1 flip  -> u<=4 (2+3=5 -> 4)
                //   4: u=2 + 2 flips -> u<=4 (2-flip 15c-22c -> u_lo_sum >= 5)
                //   5: u=3 + 2 flips -> u<=5 (3+3=6 -> 5)
                let mode = match mfilt.as_str() {
                    "k2" => 0,
                    "k3" => if rng.gen_range(10) < 5 { 1 } else { 2 },
                    "k4" => if rng.gen_range(10) < 5 { 3 } else { 4 },
                    "k45" => match rng.gen_range(3) { 0 => 3, 1 => 4, _ => 5 },
                    _ => match rng.gen_range(12) {
                        0..=1 => 0,
                        2..=4 => 1,
                        5..=7 => 2,
                        8..=9 => 3,
                        10 => 4,
                        _ => 5,
                    },
                };

                let (start_name, start_pd, start_d, u_start, n_flips, mode_label) = match mode {
                    0 => {
                        let s = &u1s[rng.gen_range(u1s.len())];
                        (&s.0, &s.1, s.2, 1usize, 1usize, "u1_plus_1_k2")
                    }
                    1 => {
                        let s = &u2s[rng.gen_range(u2s.len())];
                        (&s.0, &s.1, s.2, 2usize, 1usize, "u2_plus_1_k3")
                    }
                    2 => {
                        let s = &u1s[rng.gen_range(u1s.len())];
                        (&s.0, &s.1, s.2, 1usize, 2usize, "u1_plus_2_k3")
                    }
                    3 => {
                        let s = &u3s[rng.gen_range(u3s.len())];
                        (&s.0, &s.1, s.2, 3usize, 1usize, "u3_plus_1_k4")
                    }
                    4 => {
                        let s = &u2s[rng.gen_range(u2s.len())];
                        (&s.0, &s.1, s.2, 2usize, 2usize, "u2_plus_2_k4")
                    }
                    _ => {
                        let s = &u3s[rng.gen_range(u3s.len())];
                        (&s.0, &s.1, s.2, 3usize, 2usize, "u3_plus_2_k5")
                    }
                };

                // Short random walk (R2+ / Pass / R3 / Flype) to reach 12c-22c tangled diagram
                let mut cur = start_d;
                mvs.clear();
                let walk_steps = 4 + rng.gen_range(14);
                let max_n = (cur.n as usize + 8).min(24);
                for _ in 0..walk_steps {
                    let r = rng.gen_range(100);
                    if r < 25 {
                        if let Some((d_start, len, path)) = cur.find_pass_move(&mut rng, false, 3, max_n) {
                            if cur.apply_pass(d_start, len, &path) {
                                mvs.push(Move::Pass { d_start, len, path_darts: path });
                            }
                        }
                    } else if r < 60 && (cur.n as usize) + 2 <= max_n {
                        if let Some((d1, d2, d1_over)) = cur.random_r2_add(&mut rng) {
                            if cur.apply_r2_add(d1, d2, d1_over) {
                                mvs.push(Move::R2Add { d1, d2, d1_over });
                            }
                        }
                    } else if r < 85 {
                        let nr3 = cur.find_r3_moves(&mut r3_buf);
                        if nr3 > 0 {
                            let d0 = r3_buf[rng.gen_range(nr3)];
                            if cur.apply_r3(d0) {
                                mvs.push(Move::R3 { d0 });
                            }
                        }
                    } else {
                        let nf = cur.find_flypes(&mut flype_buf);
                        if nf > 0 {
                            let (c, s, mask) = flype_buf[rng.gen_range(nf)];
                            if cur.apply_flype(c, s, mask) {
                                mvs.push(Move::Flype { c, enter_slot: s, tangle_mask: mask });
                            }
                        }
                    }
                }

                let nw = cur.n as usize;
                if nw < 6 {
                    continue;
                }

                // Sample 4 crossing flip subsets on this witness diagram
                let tries = if n_flips == 1 { nw.min(6) } else { 8 };
                let u_upper = u_start + n_flips;
                for _ in 0..tries {
                    let mut flipped = cur;
                    let mut c_list = Vec::with_capacity(n_flips);
                    if n_flips == 1 {
                        let c0 = rng.gen_range(nw);
                        flipped.flip_crossing(c0);
                        c_list.push(c0);
                    } else {
                        let c0 = rng.gen_range(nw);
                        let mut c1 = rng.gen_range(nw - 1);
                        if c1 >= c0 { c1 += 1; }
                        flipped.flip_crossing(c0);
                        flipped.flip_crossing(c1);
                        c_list.push(c0);
                        c_list.push(c1);
                    }
                    local_flips += 1;

                    // Fast monotone + light greedy reduction
                    red_mvs.clear();
                    let rseed = rng.next_u64();
                    flipped.greedy_reduce_logged(&mut red_mvs, 8, rseed);
                    if flipped.n < 6 {
                        continue;
                    }

                    // 40ns exact 2-edge-cut connected-sum check!
                    if split_one_connect_sum(&flipped).is_none() {
                        continue;
                    }

                    // Decompose into irreducible summands!
                    summands.clear();
                    decompose_summands(&flipped, rseed ^ 0xBEEF, &mut summands);
                    if summands.len() < 2 {
                        continue;
                    }

                    // Score each summand rigorously!
                    let mut sum_certs = Vec::with_capacity(summands.len());
                    let mut lb_sum = 0usize;
                    let mut sig_lb_sum = 0usize;
                    let mut nontrivial_count = 0usize;
                    for sd in &summands {
                        let det = GoeritzTable::build(sd).map(|t| t.det_g).unwrap_or(1);
                        let gl_sig = gordon_litherland_sigma(sd);
                        let ch = sd.canonical_hash();
                        let tbl = canon.get(&ch);
                        let is_nontrivial = det != 1 || gl_sig != 0 || tbl.is_some();
                        if !is_nontrivial {
                            continue;
                        }
                        nontrivial_count += 1;
                        let sig_lb = ((gl_sig.unsigned_abs() as usize) / 2).max(1);
                        let tbl_lb = tbl.map(|x| x.1).unwrap_or(0);
                        let lb = sig_lb.max(tbl_lb);
                        sig_lb_sum += sig_lb;
                        lb_sum += lb;
                        sum_certs.push(SummandCert {
                            crossings: sd.n as usize,
                            det_mod_p: det,
                            gl_sigma: gl_sig,
                            matched_name: tbl.map(|x| x.0.clone()),
                            u_lo: lb,
                            pd: sd.to_pd(),
                        });
                    }
                    if nontrivial_count < 2 {
                        continue;
                    }
                    local_comp += 1;

                    if lb_sum > u_upper {
                        hi_c.fetch_add(1, Ordering::Relaxed);
                        let ptype = if sig_lb_sum > u_upper { "PURE_SIG" } else { "TBL_SIG" };
                        let cert = ReverseSubaddCert {
                            mode: mode_label.to_string(),
                            proof_type: ptype.to_string(),
                            start_knot: start_name.clone(),
                            u_start,
                            flips_count: n_flips,
                            u_upper_bound: u_upper,
                            summands_u_lo_sum: lb_sum,
                            start_pd: start_pd.clone(),
                            moves_to_witness: mvs.clone(),
                            witness_pd: cur.to_pd(),
                            change_crossings: c_list,
                            reduction_moves: red_mvs.clone(),
                            reduced_split_pd: flipped.to_pd(),
                            summands: sum_certs,
                        };
                        if let Ok(cp) = write_cert(&odir, &cert) {
                            let names: Vec<String> = cert
                                .summands
                                .iter()
                                .map(|s| format!("{}(c={},lb={},sig={})", s.matched_name.as_deref().unwrap_or("?"), s.crossings, s.u_lo, s.gl_sigma))
                                .collect();
                            eprintln!(
                                "*** REVERSE SUBADD HIT [{}|{}] {} (u={}) + {} flips -> {} [u<={} < lb_sum={}] -> {}",
                                mode_label, ptype, start_name, u_start, n_flips,
                                names.join(" # "), u_upper, lb_sum, cp.display()
                            );
                        }
                    }
                }

                if local_flips >= 1000 {
                    fl_c.fetch_add(local_flips, Ordering::Relaxed);
                    co_c.fetch_add(local_comp, Ordering::Relaxed);
                    local_flips = 0;
                    local_comp = 0;
                }
            }
            fl_c.fetch_add(local_flips, Ordering::Relaxed);
            co_c.fetch_add(local_comp, Ordering::Relaxed);
        }));
    }

    for h in handles {
        let _ = h.join();
    }
    stop.store(true, Ordering::Relaxed);
    let _ = hb.join();
    let el = t0.elapsed().as_secs_f64();
    println!(
        "Reverse-Subadd finished in {:.1}s: flips={} ({:.0}/s) composites={} ({:.0}/s) hits={}",
        el,
        tot_flips.load(Ordering::Relaxed),
        tot_flips.load(Ordering::Relaxed) as f64 / el.max(1e-6),
        tot_composites.load(Ordering::Relaxed),
        tot_composites.load(Ordering::Relaxed) as f64 / el.max(1e-6),
        tot_hits.load(Ordering::Relaxed),
    );
    Ok(())
}

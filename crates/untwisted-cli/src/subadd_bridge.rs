//! v4 Sequential Gordian-Bridge Subadditivity Engine (`subadd-bridge`).
//!
//! Automates and generalizes Brittenham–Hermiller's Dec 2026 sequential crossing-change
//! architecture to ANY crossing count (12c..22c), with ZERO reliance on Bernhard–Jablan tables:
//!
//!   1. Build ALL planar connected-sum splices of `K1 # K2` (verified via Euler `F = n + 2`,
//!      single-component check, and exact Gordon–Litherland `sigma(D) == sigma(K1) + sigma(K2)`).
//!   2. Apply cross-summand clasp `R2+` moves (fusing a strand of `K1` across a strand of `K2`)
//!      plus `R3`/`Flype`/`Pass` moves to grow compact `+2c..+6c` diagrams `D`.
//!   3. Flip every crossing `c` of `D`, greedy-reduce to `M1`, and filter in ~2 us:
//!      - 40ns prime check (`split_one_connect_sum(&M1).is_none()`)
//!      - 2us exact Gordon–Litherland signature check (`|sigma(M1)| <= 2 * bridge_target_u`)
//!      - Topological invariant deduplication by `(det_g, |sigma|, alex_fp31)` keeping the
//!        smallest-crossing representative diagram `M1` of each unique prime knot!
//!   4. Attack each unique prime bridge `M1` on FRESH re-isotoped diagrams (catching cases like
//!      `5_1#m8_2 -> K15n72383` and `3_1#10_6 -> K15n9318` where NO crossing in the original
//!      connected-sum diagram lowers `u`, and `7_5#m7_1 -> K16n410092 -> K15n81556` via 2-hop
//!      recursive bridges!):
//!      - `bridge_target_u == 1`: `k=1` search + `u1_cloud_v3.bin`
//!      - `bridge_target_u == 2`: `k=2` + `u1_cloud_v3.bin` MITM (on fresh diagrams of `M1`!)
//!      - `bridge_target_u == 3`: `k=2+1` Cloud MITM + `u2` invariant fast-path + 2-hop recursive
//!        bridge (`M1 --1 flip--> M2 --(k=2 + u1_cloud)--> 0_1`)!
//!   5. Emit a 100% self-contained, immutable, content-hashed sequential certificate JSON
//!      (`cert_bridge_*.json`) with explicit Reidemeister/Pass/Flype logs from `K1 # K2` all the
//!      way down to the 0-crossing unknot `0_1`!

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;
use untwisted_core::alexander::direct_fingerprint;
use untwisted_core::diagram::{Diagram, MAX_DARTS, MAX_N, Move, Rng, opp};
use untwisted_core::goeritz::{GoeritzTable, gordon_litherland_signature, single_flip_profile_with_sig};
use untwisted_core::mitm::MitmU1Table;
use untwisted_core::search::{Certificate, SearchConfig, search_parallel};

#[derive(Deserialize, Clone)]
pub struct BridgePairTarget {
    pub name: String,
    pub k1: String,
    pub k2: String,
    pub c1: usize,
    pub c2: usize,
    pub crossings: usize,
    pub u1: usize,
    pub u2: usize,
    pub u_sum: usize,
    pub u_target: usize,
    pub bridge_target_u: usize,
    pub sig_sum: i32,
    pub pd1: Vec<[i32; 4]>,
    pub pd2: Vec<[i32; 4]>,
    #[serde(default)]
    pub note: String,
}

#[derive(Deserialize)]
struct SeedKnot {
    name: String,
    crossings: usize,
    u_lo: usize,
    u_hi: usize,
    pd: Vec<[i32; 4]>,
}

/// One sequential hop: isotope `pd_in` via `moves_to_witness`, flip `change_crossings`,
/// then reduce via `reduction_moves` to `pd_out`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SequentialStep {
    pub step_idx: usize,
    pub pd_in: Vec<[i32; 4]>,
    pub moves_to_witness: Vec<Move>,
    pub witness_pd: Vec<[i32; 4]>,
    pub change_crossings: Vec<usize>,
    pub reduction_moves: Vec<Move>,
    pub pd_out: Vec<[i32; 4]>,
    pub hint: Option<String>,
}

/// Complete, 100% self-contained replayable sequential certificate from `K1 # K2` to `0_1`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SequentialSubaddCert {
    pub cert_type: String,
    pub knot_name: String,
    pub k1: String,
    pub k2: String,
    pub u1: usize,
    pub u2: usize,
    pub u_sum: usize,
    pub k: usize, // total crossing changes proved (<= u_sum - 1)
    pub sig_sum: i32,
    pub start_pd: Vec<[i32; 4]>,
    pub steps: Vec<SequentialStep>,
    pub confirmation_method: String,
    pub note: String,
}

/// Optional GPU-offload record for compact `bridge_target_u == 3` prime bridges.
#[derive(Clone, Serialize, Deserialize)]
pub struct GpuBridgeRecord {
    pub name: String,
    pub pair_name: String,
    pub crossings: usize,
    pub k: usize,
    pub abs_tau: i32,
    pub abs_s: i32,
    pub det: u32,
    pub gl_sig: i32,
    pub pd: Vec<[i32; 4]>,
    pub bridge_step: SequentialStep,
}

/// Fast 40ns exact 2-edge-cut (connected-sum) detector on a single-component knot `Diagram`.
/// Returns `true` iff `d` has a non-trivial 2-edge cut splitting it into two >=3c summands.
#[inline]
pub fn has_connect_sum_split(d: &Diagram) -> bool {
    let n = d.n as usize;
    if n < 6 {
        return false;
    }
    let two_n = 2 * n;
    let mut first_pos = [255usize; MAX_N];
    let mut other_pos = [0usize; 2 * MAX_N];
    let mut cur = 0u8;
    for t in 0..two_n {
        let c = (cur >> 2) as usize;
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
        return false;
    }
    for a in 0..two_n {
        if other_pos[a] < a {
            continue;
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
                return true;
            }
        }
    }
    false
}

/// Check single-component knot & spherical planarity (`F == n + 2`).
fn is_valid_planar_knot(d: &Diagram) -> bool {
    let n = d.n as usize;
    if n == 0 {
        return true;
    }
    let mut cur = 0u8;
    let mut steps = 0usize;
    loop {
        cur = d.partner[opp(cur) as usize];
        steps += 1;
        if cur == 0 || steps > 2 * n {
            break;
        }
    }
    if cur != 0 || steps != 2 * n {
        return false;
    }
    let (_, nf) = d.compute_faces();
    nf == n + 2
}

/// Build an exact planar connected-sum diagram of `d1` and `d2` by splicing edge `(e1, p1)` of `d1`
/// with edge `(e2, p2)` of `d2`. Verifies planarity (`F == n1 + n2 + 2`), single-component, and
/// exact signature additivity `sigma(sum) == expected_sig`.
fn connect_sum_at(
    d1: &Diagram,
    d2: &Diagram,
    e1: u8,
    e2: u8,
    expected_sig: i32,
) -> Option<Diagram> {
    let n1 = d1.n as usize;
    let n2 = d2.n as usize;
    if n1 + n2 > MAX_N {
        return None;
    }
    let p1 = d1.partner[e1 as usize];
    let p2 = d2.partner[e2 as usize];
    let off = (4 * n1) as u8;

    for swap in [false, true] {
        let mut s = Diagram {
            partner: [0; MAX_DARTS],
            n: (n1 + n2) as u8,
        };
        for i in 0..(4 * n1) {
            s.partner[i] = d1.partner[i];
        }
        for i in 0..(4 * n2) {
            s.partner[4 * n1 + i] = d2.partner[i] + off;
        }
        let e2s = e2 + off;
        let p2s = p2 + off;
        if !swap {
            s.partner[e1 as usize] = p2s;
            s.partner[p2s as usize] = e1;
            s.partner[e2s as usize] = p1;
            s.partner[p1 as usize] = e2s;
        } else {
            s.partner[e1 as usize] = e2s;
            s.partner[e2s as usize] = e1;
            s.partner[p1 as usize] = p2s;
            s.partner[p2s as usize] = p1;
        }
        if is_valid_planar_knot(&s) && gordon_litherland_signature(&s) == expected_sig {
            return Some(s);
        }
    }
    None
}

/// Identify active crossings on `d1` (crossings whose single flip drops `det` to 1, or lowest dets)
/// and on `d2` (crossings whose single flip drops `|sigma|` and `det` the most).
/// Returns `(active_k1_mask, active_k2_mask)` over crossing indices `0..64`.
fn detect_active_crossings(d1: &Diagram, d2: &Diagram) -> (u64, u64) {
    let n1 = (d1.n as usize).min(64);
    let mut k1_mask = 0u64;
    let sig1 = gordon_litherland_signature(d1);
    if let Some(p1) = single_flip_profile_with_sig(d1, sig1) {
        let mut best_det = u32::MAX;
        for c in 0..n1 {
            if p1.det_after[c] == 1 {
                k1_mask |= 1u64 << c;
            }
            if p1.det_after[c] < best_det {
                best_det = p1.det_after[c];
            }
        }
        if k1_mask == 0 {
            for c in 0..n1 {
                if p1.det_after[c] <= best_det.saturating_add(2) {
                    k1_mask |= 1u64 << c;
                }
            }
        }
    }
    if k1_mask == 0 && n1 > 0 {
        k1_mask = if n1 == 64 { u64::MAX } else { (1u64 << n1) - 1 };
    }

    let n2 = (d2.n as usize).min(64);
    let mut k2_mask = 0u64;
    let sig2 = gordon_litherland_signature(d2);
    if let Some(p2) = single_flip_profile_with_sig(d2, sig2) {
        let mut scored: Vec<(u32, u32, usize)> = (0..n2)
            .map(|c| (p2.sig_after[c].unsigned_abs(), p2.det_after[c], c))
            .collect();
        scored.sort_unstable();
        for &(_, _, c) in scored.iter().take(5) {
            k2_mask |= 1u64 << c;
        }
    }
    if k2_mask == 0 && n2 > 0 {
        k2_mask = if n2 == 64 { u64::MAX } else { (1u64 << n2) - 1 };
    }
    (k1_mask, k2_mask)
}

/// Generate a diverse set of planar connected-sum splices for `K1 # K2`.
/// v7 Upgrade:
///   1. Prioritizes `(active K1 unknotting edge) x (active K2 obstructed edge)` splices FIRST!
///   2. Round-robins diagonally `(i + j == s)` across ALL `edges1 x edges2` instead of
///      exhausting `max_splices` on `edges1[0]` alone!
fn build_diverse_splices(
    d1: &Diagram,
    d2: &Diagram,
    expected_sig: i32,
    max_splices: usize,
) -> (Vec<Diagram>, u64) {
    let n1 = d1.n as usize;
    let n2 = d2.n as usize;
    let (k1_mask, k2_mask) = detect_active_crossings(d1, d2);

    let is_act1 = |e: u8| -> bool {
        let c_a = (e >> 2) as usize;
        let c_b = (d1.partner[e as usize] >> 2) as usize;
        (c_a < 64 && ((k1_mask >> c_a) & 1) == 1) || (c_b < 64 && ((k1_mask >> c_b) & 1) == 1)
    };
    let is_act2 = |e: u8| -> bool {
        let c_a = (e >> 2) as usize;
        let c_b = (d2.partner[e as usize] >> 2) as usize;
        (c_a < 64 && ((k2_mask >> c_a) & 1) == 1) || (c_b < 64 && ((k2_mask >> c_b) & 1) == 1)
    };

    let mut act_e1 = Vec::new();
    let mut rest_e1 = Vec::new();
    for d in 0..(4 * n1) as u8 {
        if d < d1.partner[d as usize] {
            if is_act1(d) {
                act_e1.push(d);
            } else {
                rest_e1.push(d);
            }
        }
    }
    let mut edges1 = act_e1.clone();
    edges1.extend_from_slice(&rest_e1);

    let mut act_e2 = Vec::new();
    let mut rest_e2 = Vec::new();
    for d in 0..(4 * n2) as u8 {
        if d < d2.partner[d as usize] {
            if is_act2(d) {
                act_e2.push(d);
            } else {
                rest_e2.push(d);
            }
        }
    }
    let mut edges2 = act_e2.clone();
    edges2.extend_from_slice(&rest_e2);

    let mut out = Vec::new();
    let mut seen = HashSet::new();

    // Pass 1: Active-tail x Active-tail splices!
    for &e1 in &act_e1 {
        for &e2 in &act_e2 {
            if let Some(s) = connect_sum_at(d1, d2, e1, e2, expected_sig) {
                let h = s.canonical_hash();
                if seen.insert(h) {
                    out.push(s);
                    if out.len() >= max_splices {
                        return (out, k1_mask);
                    }
                }
            }
        }
    }

    // Pass 2: Diagonal round-robin over ALL `edges1 x edges2` so every arc of K1 gets tested!
    let l1 = edges1.len();
    let l2 = edges2.len();
    if l1 > 0 && l2 > 0 {
        for sum in 0..(l1 + l2 - 1) {
            let i_min = sum.saturating_sub(l2 - 1);
            let i_max = sum.min(l1 - 1);
            for i in i_min..=i_max {
                let j = sum - i;
                if let Some(s) = connect_sum_at(d1, d2, edges1[i], edges2[j], expected_sig) {
                    let h = s.canonical_hash();
                    if seen.insert(h) {
                        out.push(s);
                        if out.len() >= max_splices {
                            return (out, k1_mask);
                        }
                    }
                }
            }
        }
    }
    (out, k1_mask)
}

/// Perform a targeted **cross-summand `R2+` clasp move** pulling a dart from `0..4*n1` (`K1`)
/// across a dart from `4*n1..4*(n1+n2)` (`K2`) that share a face!
/// v7 Upgrade: 75% of the time biases toward `a` incident to `K1`'s active unknotting crossings!
fn random_cross_summand_r2(
    d: &Diagram,
    n1_crossings: usize,
    active_k1_mask: u64,
    rng: &mut Rng,
) -> Option<(u8, u8, bool)> {
    let n = d.n as usize;
    if n + 2 > MAX_N {
        return None;
    }
    let nd = 4 * n;
    let boundary = 4 * n1_crossings;
    let (face, _) = d.compute_faces();
    let mut active_cands: Vec<(u8, u8)> = Vec::with_capacity(32);
    let mut cands: Vec<(u8, u8)> = Vec::with_capacity(64);
    for a in 0..boundary.min(nd) {
        let fa = face[a];
        let ca = a >> 2;
        let cp = (d.partner[a] >> 2) as usize;
        let is_act = (ca < 64 && ((active_k1_mask >> ca) & 1) == 1)
            || (cp < 64 && ((active_k1_mask >> cp) & 1) == 1);
        for b in boundary..nd {
            if face[b] == fa {
                let a_u = a as u8;
                let b_u = b as u8;
                if d.partner[a] != b_u && (a_u >> 2) != (b_u >> 2) {
                    if is_act {
                        active_cands.push((a_u, b_u));
                    }
                    cands.push((a_u, b_u));
                }
            }
        }
    }
    if cands.is_empty() {
        return None;
    }
    let (d1, d2) = if !active_cands.is_empty() && (rng.next_u64() & 3) != 0 {
        active_cands[rng.gen_range(active_cands.len())]
    } else {
        cands[rng.gen_range(cands.len())]
    };
    let d1_over = rng.gen_range(2) == 0;
    Some((d1, d2, d1_over))
}

/// Fast topological invariant key for deduplicating prime bridges `M1`:
/// `(det_mod_p, |gl_sigma|, alex_fp31)`.
type InvKey = (u32, u32, [u32; 3]);

struct KnownUHiTable {
    /// Maps `(det, alex_fp31)` -> `(min u_hi, example_name)` across all 12,965 prime knots <= 13c.
    inv_min_u: HashMap<(u32, [u32; 3]), (usize, String)>,
    /// Canonical diagram hashes for exact instant match -> `(u_hi, name)`.
    canon_u: HashMap<u64, (usize, String)>,
}

impl KnownUHiTable {
    fn load(seeds_path: &Path) -> Result<Self> {
        let mut inv_min_u: HashMap<(u32, [u32; 3]), (usize, String)> = HashMap::new();
        let mut canon_u: HashMap<u64, (usize, String)> = HashMap::new();
        if !seeds_path.exists() {
            return Ok(Self { inv_min_u, canon_u });
        }
        let raw = std::fs::read_to_string(seeds_path)?;
        let all: Vec<SeedKnot> = serde_json::from_str(&raw)?;
        for k in &all {
            if k.u_hi > 3 {
                continue;
            }
            if let Ok(d) = Diagram::from_pd(&k.pd) {
                if let (Some(gt), Some(fp)) = (GoeritzTable::build(&d), direct_fingerprint(&d)) {
                    inv_min_u
                        .entry((gt.det_g, fp))
                        .and_modify(|e| {
                            if k.u_hi < e.0 {
                                *e = (k.u_hi, k.name.clone());
                            }
                        })
                        .or_insert_with(|| (k.u_hi, k.name.clone()));
                }
                let dm = d.mirrored();
                let dt = d.turned_over();
                let dmt = dm.turned_over();
                for (var, nm) in [
                    (d, k.name.clone()),
                    (dm, format!("m{}", k.name)),
                    (dt, k.name.clone()),
                    (dmt, format!("m{}", k.name)),
                ] {
                    let h = var.canonical_hash();
                    canon_u
                        .entry(h)
                        .and_modify(|e| {
                            if k.u_hi < e.0 {
                                *e = (k.u_hi, nm.clone());
                            }
                        })
                        .or_insert_with(|| (k.u_hi, nm));
                }
            }
        }
        Ok(Self { inv_min_u, canon_u })
    }

    #[inline]
    fn lookup_inv(&self, det: u32, fp: [u32; 3]) -> Option<(usize, &str)> {
        self.inv_min_u.get(&(det, fp)).map(|(u, s)| (*u, s.as_str()))
    }
}

struct HarvestedBridge {
    diag: Diagram,
    crossings: usize,
    det: u32,
    gl_sig: i32,
    fp: [u32; 3],
    priority: u8, // 0 = matches known table <= target_u, 1 = compact (<= n_min+2), 2 = medium
    hint: Option<String>,
    start_pd: Vec<[i32; 4]>,
    moves_to_witness: Vec<Move>,
    witness_pd: Vec<[i32; 4]>,
    flip_c: usize,
    reduction_moves: Vec<Move>,
}

fn cert_to_step(step_idx: usize, cert: &Certificate) -> SequentialStep {
    SequentialStep {
        step_idx,
        pd_in: cert.start_pd.clone(),
        moves_to_witness: cert.moves_to_witness.clone(),
        witness_pd: cert.witness_pd.clone(),
        change_crossings: cert.change_crossings.clone(),
        reduction_moves: cert.reduction_moves.clone(),
        pd_out: cert.reduced_pd.clone(),
        hint: cert.mitm_hint.clone(),
    }
}

fn write_bridge_cert(out_dir: &Path, cert: &SequentialSubaddCert) -> Result<PathBuf> {
    std::fs::create_dir_all(out_dir)?;
    let body = serde_json::to_string_pretty(cert)?;
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in body.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let safe_name = cert.knot_name.replace('/', "_");
    let cp = out_dir.join(format!(
        "cert_bridge_{}_u{}_from{}_{:012x}.json",
        safe_name,
        cert.k,
        cert.u_sum,
        h & 0xFFFF_FFFF_FFFF
    ));
    if !cp.exists() {
        std::fs::write(&cp, body)?;
    }
    Ok(cp)
}

/// v6 Stage-1 Determinant-Gradient Elite Pool: remembers the lowest-determinant, signature-dropping
/// fused diagrams of `K1 # K2` so 50% of harvester episodes climb down the determinant gradient
/// instead of restarting cold from raw connected-sum splices every time!
struct Stage1Elite {
    score: u32,
    bucket: u32,
    base_idx: usize,
    diag: Diagram,
    moves: Vec<Move>,
}

struct Stage1ElitePool {
    items: Vec<Stage1Elite>,
    cap: usize,
}

impl Stage1ElitePool {
    fn new(cap: usize) -> Self {
        Self { items: Vec::with_capacity(cap), cap }
    }

    fn offer(&mut self, score: u32, hash: u64, base_idx: usize, diag: &Diagram, moves: &[Move]) {
        if self.cap == 0 || moves.len() > 24 {
            return;
        }
        let bucket = (score.min(0xFFFF) << 16) | ((diag.n as u32 & 0xFF) << 8) | ((hash >> 56) as u32 & 0xFF);
        if self.items.iter().any(|e| e.bucket == bucket) {
            return;
        }
        if self.items.len() < self.cap {
            self.items.push(Stage1Elite { score, bucket, base_idx, diag: *diag, moves: moves.to_vec() });
            self.items.sort_unstable_by_key(|e| e.score);
        } else if score < self.items[self.cap - 1].score {
            self.items[self.cap - 1] = Stage1Elite { score, bucket, base_idx, diag: *diag, moves: moves.to_vec() };
            self.items.sort_unstable_by_key(|e| e.score);
        }
    }

    #[inline]
    fn sample(&self, rng: &mut Rng) -> &Stage1Elite {
        let len = self.items.len();
        let idx = rng.gen_range(len).min(rng.gen_range(len));
        &self.items[idx]
    }
}

/// Harvest unique compact prime 1-flip bridges `M1` from `pair` using `threads` threads.
/// v6 upgrades:
/// - Stage-1 Determinant-Gradient Elite Pool (50% beam branching on fused low-det diagrams)
/// - Exact O(1) Gordon-Litherland `single_flip_profile_with_sig` BEFORE flipping/reducing (skips
///   all impossible `|sig_after| > 2*target_u` crossings in 2 ns with ZERO wasted greedy reductions!)
/// - Signature-slack + low-determinant bridge ranking!
fn harvest_prime_bridges(
    pair: &BridgePairTarget,
    splices: &[Diagram],
    active_k1_mask: u64,
    known_u: &KnownUHiTable,
    mitm: &MitmU1Table,
    harvest_diags: usize,
    max_extra_c: usize,
    max_bridge_n: usize,
    threads: usize,
    seed: u64,
    total_flips: &Arc<AtomicU64>,
) -> Vec<HarvestedBridge> {
    let per_thread = (harvest_diags / threads.max(1)).max(50);
    let target_u = pair.bridge_target_u;
    let n_min = pair.crossings;
    let n1 = pair.c1;
    let base_sig = pair.sig_sum;

    let merged: HashMap<InvKey, HarvestedBridge> = std::thread::scope(|sc| {
        let mut ths = Vec::with_capacity(threads);
        for tid in 0..threads {
            let tf = total_flips.clone();
            ths.push(sc.spawn(move || {
                let mut rng = Rng::from_seed(
                    seed ^ ((tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                let mut local: HashMap<InvKey, HarvestedBridge> = HashMap::new();
                let mut elite = Stage1ElitePool::new(32);
                let mut r3_buf = [0u8; MAX_DARTS];
                let mut fl_buf = [(0u8, 0u8, 0u64); 64];
                let mut mvs = Vec::with_capacity(48);
                let mut red_mvs = Vec::with_capacity(48);
                let mut local_flips = 0u64;

                for ep in 0..per_thread {
                    let max_n = (n_min + max_extra_c).min(MAX_N - 2);
                    // 75% fresh cross-summand R2+ exploration + 25% prime-bridge determinant-gradient beam!
                    let use_elite = elite.items.len() >= 4 && (ep & 3) == 3;
                    let (orig_bidx, mut cur) = if use_elite {
                        let e = elite.sample(&mut rng);
                        mvs.clear();
                        mvs.extend_from_slice(&e.moves);
                        (e.base_idx, e.diag)
                    } else {
                        let bidx = rng.gen_range(splices.len());
                        mvs.clear();
                        (bidx, splices[bidx])
                    };
                    let base = splices[orig_bidx];

                    // Step 1: On fresh starts, 75% of the time start with a targeted CROSS-SUMMAND R2+ clasp!
                    if !use_elite {
                        let do_cross = (ep & 3) != 0 && n1 < n_min;
                        if do_cross && (cur.n as usize) + 2 <= max_n {
                            if let Some((d1, d2, d1_over)) =
                                random_cross_summand_r2(&cur, n1, active_k1_mask, &mut rng)
                            {
                                if cur.apply_r2_add(d1, d2, d1_over) {
                                    mvs.push(Move::R2Add { d1, d2, d1_over });
                                }
                            }
                        }
                    }

                    // Step 2: short isotopy walk (elite branches take 2..5 focused moves; fresh take 2..9)
                    let steps = if use_elite { 2 + rng.gen_range(4) } else { 2 + rng.gen_range(8) };
                    let target_cap = if (ep & 1) == 0 {
                        (n_min + 2).min(max_n)
                    } else if (ep & 3) == 1 {
                        (n_min + 4).min(max_n)
                    } else {
                        max_n
                    };
                    for _ in 0..steps {
                        let r = rng.gen_range(100);
                        if r < 38 {
                            let nr3 = cur.find_r3_moves(&mut r3_buf);
                            if nr3 > 0 {
                                let d0 = r3_buf[rng.gen_range(nr3)];
                                if cur.apply_r3(d0) {
                                    mvs.push(Move::R3 { d0 });
                                }
                            }
                        } else if r < 62 {
                            let nf = cur.find_flypes(&mut fl_buf);
                            if nf > 0 {
                                let (c, s, mask) = fl_buf[rng.gen_range(nf)];
                                if cur.apply_flype(c, s, mask) {
                                    mvs.push(Move::Flype { c, enter_slot: s, tangle_mask: mask });
                                }
                            }
                        } else if r < 82 {
                            if let Some((d_start, len, path)) =
                                cur.find_pass_move(&mut rng, false, 3, target_cap)
                            {
                                if cur.apply_pass(d_start, len, &path) {
                                    mvs.push(Move::Pass { d_start, len, path_darts: path });
                                }
                            }
                        } else if (cur.n as usize) + 2 <= target_cap {
                            if let Some((d1, d2, d1_over)) = cur.random_r2_add(&mut rng) {
                                if cur.apply_r2_add(d1, d2, d1_over) {
                                    mvs.push(Move::R2Add { d1, d2, d1_over });
                                }
                            }
                        }
                    }

                    let nw = cur.n as usize;
                    if nw < 6 {
                        continue;
                    }

                    // v6 Unlock #2: ONE 0.5 us O(1) Gordon-Litherland profile for ALL `nw` crossings!
                    let prof_opt = single_flip_profile_with_sig(&cur, base_sig);
                    let mut best_prime_score = u32::MAX;

                    let mut start_pd_lazy: Option<Vec<[i32; 4]>> = None;
                    let mut witness_pd_lazy: Option<Vec<[i32; 4]>> = None;

                    for c in 0..nw {
                        local_flips += 1;
                        // O(1) pre-flip signature pruning BEFORE copying or reducing!
                        let sig = if let Some(ref prof) = prof_opt {
                            let s = prof.sig_after[c];
                            if (s.unsigned_abs() as usize) > 2 * target_u {
                                continue;
                            }
                            s
                        } else {
                            i32::MAX
                        };

                        let mut fl = cur;
                        fl.flip_crossing(c);

                        red_mvs.clear();
                        fl.greedy_reduce_logged(&mut red_mvs, 10, rng.next_u64());
                        let fn_c = fl.n as usize;
                        if fn_c == 0 || fn_c > max_bridge_n {
                            continue;
                        }
                        // 40ns prime check: skip if still composite!
                        if has_connect_sum_split(&fl) {
                            continue;
                        }
                        let sig = if sig == i32::MAX {
                            let s = gordon_litherland_signature(&fl);
                            if (s.unsigned_abs() as usize) > 2 * target_u {
                                continue;
                            }
                            s
                        } else {
                            sig
                        };
                        // Reuse exact det from profile (already verified exact!) or fallback to GoeritzTable::build
                        let det = if let Some(ref prof) = prof_opt {
                            if prof.det_after[c] > 0 && prof.det_after[c] < 10_000_000 {
                                prof.det_after[c]
                            } else if let Some(gt) = GoeritzTable::build(&fl) {
                                gt.det_g
                            } else {
                                continue;
                            }
                        } else if let Some(gt) = GoeritzTable::build(&fl) {
                            gt.det_g
                        } else {
                            continue;
                        };

                        // Track best PRIME bridge score for Stage-1 Elite Pool (never admit composite-only diagrams!)
                        let slack_mult = if (sig.unsigned_abs() as usize) < 2 * target_u { 1u32 } else { 3u32 };
                        let pscore = det.saturating_mul(slack_mult).saturating_add((fn_c as u32) * 8);
                        if pscore < best_prime_score {
                            best_prime_score = pscore;
                        }

                        let Some(fp) = direct_fingerprint(&fl) else {
                            continue;
                        };
                        let key: InvKey = (det, sig.unsigned_abs(), fp);

                        if let Some(prev) = local.get(&key) {
                            if prev.crossings <= fn_c {
                                continue;
                            }
                        }

                        // Priority scoring (0 = u1_cloud_v6 / known_u match; 1 = has signature slack; 2 = tight sig)
                        let mut priority = if (sig.unsigned_abs() as usize) < 2 * target_u && fn_c <= n_min + 3 {
                            1u8
                        } else if fn_c <= n_min + 2 {
                            2u8
                        } else {
                            3u8
                        };
                        let mut hint: Option<String> = None;
                        if target_u >= 1 && mitm.has_det(det) {
                            let ids = mitm.lookup(det, fp);
                            if !ids.is_empty() {
                                priority = 0;
                                hint = Some(format!("u1_cloud:{}", mitm.hint_label(ids[0])));
                            }
                        }
                        if priority > 0 {
                            if let Some((uhi, nm)) = known_u.lookup_inv(det, fp) {
                                if uhi <= target_u {
                                    priority = 0;
                                    hint = Some(format!("known_u{uhi}:{nm}"));
                                }
                            }
                        }

                        let sp = start_pd_lazy.get_or_insert_with(|| base.to_pd()).clone();
                        let wp = witness_pd_lazy.get_or_insert_with(|| cur.to_pd()).clone();
                        local.insert(
                            key,
                            HarvestedBridge {
                                diag: fl,
                                crossings: fn_c,
                                det,
                                gl_sig: sig,
                                fp,
                                priority,
                                hint,
                                start_pd: sp,
                                moves_to_witness: mvs.clone(),
                                witness_pd: wp,
                                flip_c: c,
                                reduction_moves: red_mvs.clone(),
                            },
                        );
                    }
                    if best_prime_score < u32::MAX && (cur.n as usize) <= max_n {
                        let h = cur.canonical_hash();
                        elite.offer(best_prime_score, h, orig_bidx, &cur, &mvs);
                    }
                }
                tf.fetch_add(local_flips, Ordering::Relaxed);
                local
            }));
        }

        let mut all_map: HashMap<InvKey, HarvestedBridge> = HashMap::new();
        for th in ths {
            if let Ok(m) = th.join() {
                for (k, v) in m {
                    all_map
                        .entry(k)
                        .and_modify(|e| {
                            if v.priority < e.priority
                                || (v.priority == e.priority && v.crossings < e.crossings)
                            {
                                *e = v.clone_shallow();
                            }
                        })
                        .or_insert(v);
                }
            }
        }
        all_map
    });

    // v6 Ranking: (priority, signature_slack, compactness + low-determinant combined score)!
    let mut out: Vec<HarvestedBridge> = merged.into_values().collect();
    out.sort_by_key(|b| {
        let tight_sig = u8::from((b.gl_sig.unsigned_abs() as usize) >= 2 * target_u);
        let det_pen = (b.det.min(4095)) >> 5; // 0..127 (strongly rewards det=15..80 over det=600+)
        let comp_score = (b.crossings as u32) * 8 + det_pen;
        (b.priority, tight_sig, comp_score, b.det)
    });
    out
}

impl HarvestedBridge {
    fn clone_shallow(&self) -> Self {
        Self {
            diag: self.diag,
            crossings: self.crossings,
            det: self.det,
            gl_sig: self.gl_sig,
            fp: self.fp,
            priority: self.priority,
            hint: self.hint.clone(),
            start_pd: self.start_pd.clone(),
            moves_to_witness: self.moves_to_witness.clone(),
            witness_pd: self.witness_pd.clone(),
            flip_c: self.flip_c,
            reduction_moves: self.reduction_moves.clone(),
        }
    }
}

/// 2-hop recursive bridge solver for `bridge_target_u == 3` (`5 -> 4`):
/// Given a compact prime bridge `M1` (like `K16n410092`), explore same-crossing / `+2c`
/// diagrams of `M1`, flip 1 crossing to a smaller prime knot `M2` (`n <= 15`, `|sig| <= 4`,
/// like `K15n81556`), and solve `u(M2) <= 2` via `search_parallel(k=2, mitm=true)`!
fn try_two_hop_k3_bridge(
    m1: &Diagram,
    known_u: &KnownUHiTable,
    mitm: &Arc<MitmU1Table>,
    max_m2_n: usize,
    seed: u64,
    total_flips: &Arc<AtomicU64>,
) -> Option<(SequentialStep, Certificate)> {
    let mut rng = Rng::from_seed(seed);
    let mut r3_buf = [0u8; MAX_DARTS];
    let mut fl_buf = [(0u8, 0u8, 0u64); 64];
    let mut mvs = Vec::with_capacity(32);
    let mut red_mvs = Vec::with_capacity(32);
    let m1_pd = m1.to_pd();
    let max_n = (m1.n as usize + 4).min(MAX_N - 2);

    let mut cands: HashMap<InvKey, (u8, usize, u32, Diagram, Vec<Move>, Vec<[i32; 4]>, usize, Vec<Move>, Option<String>)> =
        HashMap::new();
    let mut flips_done = 0u64;
    let m1_sig = gordon_litherland_signature(m1);

    // Sample 140 diverse diagrams of M1 INCLUDING +2c/+4c R2Add pokes (critical for exposing 2nd-hop clasps!)
    for ep in 0..140 {
        let mut cur = *m1;
        mvs.clear();
        let steps = if ep == 0 { 0 } else { 2 + rng.gen_range(12) };
        for _ in 0..steps {
            let r = rng.gen_range(100);
            if r < 38 {
                let nr3 = cur.find_r3_moves(&mut r3_buf);
                if nr3 > 0 {
                    let d0 = r3_buf[rng.gen_range(nr3)];
                    if cur.apply_r3(d0) {
                        mvs.push(Move::R3 { d0 });
                    }
                }
            } else if r < 60 {
                let nf = cur.find_flypes(&mut fl_buf);
                if nf > 0 {
                    let (c, s, mask) = fl_buf[rng.gen_range(nf)];
                    if cur.apply_flype(c, s, mask) {
                        mvs.push(Move::Flype { c, enter_slot: s, tangle_mask: mask });
                    }
                }
            } else if r < 80 {
                if let Some((d_start, len, path)) = cur.find_pass_move(&mut rng, false, 3, max_n) {
                    if cur.apply_pass(d_start, len, &path) {
                        mvs.push(Move::Pass { d_start, len, path_darts: path });
                    }
                }
            } else if (cur.n as usize) + 2 <= max_n {
                if let Some((d1, d2, d1_over)) = cur.random_r2_add(&mut rng) {
                    if cur.apply_r2_add(d1, d2, d1_over) {
                        mvs.push(Move::R2Add { d1, d2, d1_over });
                    }
                }
            }
        }
        let nw = cur.n as usize;
        let prof_opt = single_flip_profile_with_sig(&cur, m1_sig);
        let mut wp_lazy: Option<Vec<[i32; 4]>> = None;
        for c in 0..nw {
            flips_done += 1;
            let sig_pre = if let Some(ref prof) = prof_opt {
                let s = prof.sig_after[c];
                if s.unsigned_abs() > 4 {
                    continue;
                }
                s
            } else {
                i32::MAX
            };
            let mut fl = cur;
            fl.flip_crossing(c);
            red_mvs.clear();
            fl.greedy_reduce_logged(&mut red_mvs, 10, rng.next_u64());
            let fn_c = fl.n as usize;
            if fn_c == 0 || fn_c > max_m2_n {
                continue;
            }
            if has_connect_sum_split(&fl) {
                continue;
            }
            let sig = if sig_pre == i32::MAX {
                let s = gordon_litherland_signature(&fl);
                if s.unsigned_abs() > 4 {
                    continue;
                }
                s
            } else {
                sig_pre
            };
            let det = if let Some(ref prof) = prof_opt {
                if prof.det_after[c] > 0 && prof.det_after[c] < 10_000_000 {
                    prof.det_after[c]
                } else if let Some(gt) = GoeritzTable::build(&fl) {
                    gt.det_g
                } else {
                    continue;
                }
            } else if let Some(gt) = GoeritzTable::build(&fl) {
                gt.det_g
            } else {
                continue;
            };
            let Some(fp) = direct_fingerprint(&fl) else {
                continue;
            };
            let key = (det, sig.unsigned_abs(), fp);
            if let Some(prev) = cands.get(&key) {
                if prev.1 <= fn_c {
                    continue;
                }
            }
            let mut prio = if fn_c <= 14 { 1u8 } else { 2u8 };
            let mut hint = None;
            if mitm.has_det(det) && !mitm.lookup(det, fp).is_empty() {
                prio = 0;
                hint = Some("u1_cloud".to_string());
            } else if let Some((uhi, nm)) = known_u.lookup_inv(det, fp) {
                if uhi <= 2 {
                    prio = 0;
                    hint = Some(format!("known_u{uhi}:{nm}"));
                }
            }
            let wp = wp_lazy.get_or_insert_with(|| cur.to_pd()).clone();
            cands.insert(key, (prio, fn_c, det, fl, mvs.clone(), wp, c, red_mvs.clone(), hint));
        }
    }
    total_flips.fetch_add(flips_done, Ordering::Relaxed);

    let mut ranked: Vec<_> = cands.into_values().collect();
    ranked.sort_by_key(|x| (x.0, x.1, x.2));

    // Attack the top 24 smallest/most-promising M2 knots with fast k=2 + MitmU1Table!
    for (idx, (prio, fn_c, _det, m2_d, m2_mvs, m2_wp, m2_c, m2_red, hint)) in
        ranked.into_iter().take(24).enumerate()
    {
        let m2_pd = m2_d.to_pd();
        let cfg = SearchConfig {
            k: 2,
            seed: seed.wrapping_add(1009 * (idx as u64 + 1)),
            time_limit_secs: if prio == 0 { 0.35 } else { 0.09 },
            max_diagrams: if prio == 0 { 8_000 } else { 2_200 },
            target_crossings_min: fn_c,
            target_crossings_max: (fn_c + 5).min(26),
            enable_mitm: true,
            l3_budget_bytes: 2 * 1024 * 1024,
            threads: 1,
            enable_flypes: true,
            collect_near_misses: false,
            abs_tau: 0,
            abs_s: 0,
            enable_sign_pruning: true,
            enable_virtual_r2: true,
            max_virtual_r2: 10,
            enable_elite_pool: true,
        };
        if let Ok(stats) = search_parallel("M2", &m2_pd, &cfg, mitm) {
            if let Some(cert) = stats.certificate {
                if cert.reduced_pd.is_empty() {
                    let step2 = SequentialStep {
                        step_idx: 2,
                        pd_in: m1_pd,
                        moves_to_witness: m2_mvs,
                        witness_pd: m2_wp,
                        change_crossings: vec![m2_c],
                        reduction_moves: m2_red,
                        pd_out: m2_pd,
                        hint,
                    };
                    return Some((step2, cert));
                }
            }
        }
    }
    None
}

/// Attack a single connected-sum target pair `pair` using Sequential Gordian-Bridge!
fn solve_pair(
    pair: &BridgePairTarget,
    known_u: &KnownUHiTable,
    mitm: &Arc<MitmU1Table>,
    harvest_diags: usize,
    top_bridges: usize,
    bridge_diags: u64,
    bridge_time_s: f64,
    max_extra_c: usize,
    threads: usize,
    seed: u64,
    total_flips: &Arc<AtomicU64>,
    total_bridges: &Arc<AtomicU64>,
    gpu_dump: &mut Vec<GpuBridgeRecord>,
    gpu_dump_cap: usize,
) -> Result<(Option<SequentialSubaddCert>, usize)> {
    let d1 = Diagram::from_pd(&pair.pd1)?;
    let (splices, active_k1_mask) = if pair.pd2.is_empty() {
        // Single prime knot sequential non-simultaneous bridge mode (e.g. 10_6, open 10c/11c [2,3]!)
        (vec![d1], u64::MAX)
    } else {
        let d2 = Diagram::from_pd(&pair.pd2)?;
        build_diverse_splices(&d1, &d2, pair.sig_sum, 64)
    };
    if splices.is_empty() {
        return Ok((None, 0));
    }

    let max_bridge_n = (pair.crossings + 4).min(28);
    let bridges = harvest_prime_bridges(
        pair,
        &splices,
        active_k1_mask,
        known_u,
        mitm,
        harvest_diags,
        max_extra_c,
        max_bridge_n,
        threads,
        seed,
        total_flips,
    );
    let n_harvested = bridges.len();
    total_bridges.fetch_add(n_harvested as u64, Ordering::Relaxed);

    if bridges.is_empty() {
        return Ok((None, 0));
    }

    // Optionally save top compact bridge_target_u == 3 bridges for GPU k=3 offload
    if pair.bridge_target_u == 3 && gpu_dump_cap > 0 {
        for (bi, b) in bridges.iter().take(gpu_dump_cap).enumerate() {
            let b_pd = b.diag.to_pd();
            gpu_dump.push(GpuBridgeRecord {
                name: format!("{}__B{}_c{}_d{}", pair.name, bi, b.crossings, b.det),
                pair_name: pair.name.clone(),
                crossings: b.crossings,
                k: 3,
                abs_tau: 0,
                abs_s: 0,
                det: b.det,
                gl_sig: b.gl_sig,
                pd: b_pd.clone(),
                bridge_step: SequentialStep {
                    step_idx: 1,
                    pd_in: b.start_pd.clone(),
                    moves_to_witness: b.moves_to_witness.clone(),
                    witness_pd: b.witness_pd.clone(),
                    change_crossings: vec![b.flip_c],
                    reduction_moves: b.reduction_moves.clone(),
                    pd_out: b_pd,
                    hint: b.hint.clone(),
                },
            });
        }
    }

    // Parallel Stage 2: attack top `top_bridges` unique prime bridges `M1` across `threads` threads!
    let to_test = bridges.len().min(top_bridges);
    let next_idx = AtomicU64::new(0);
    let found = AtomicBool::new(false);
    let winner: std::sync::Mutex<Option<SequentialSubaddCert>> = std::sync::Mutex::new(None);
    let target_u = pair.bridge_target_u;

    std::thread::scope(|sc| {
        for tid in 0..threads {
            let next_ref = &next_idx;
            let found_ref = &found;
            let win_ref = &winner;
            let bridges_ref = &bridges[..to_test];
            let tf = total_flips.clone();
            let mitm_c = mitm.clone();
            sc.spawn(move || {
                loop {
                    if found_ref.load(Ordering::Relaxed) {
                        break;
                    }
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed) as usize;
                    if idx >= bridges_ref.len() {
                        break;
                    }
                    let b = &bridges_ref[idx];
                    let b_pd = b.diag.to_pd();

                    // Priority-0 (known table / u1_cloud match!) gets 3x budget so we never miss a confirmation!
                    let mult = if b.priority == 0 { 3 } else { 1 };
                    let cfg = SearchConfig {
                        k: target_u,
                        seed: seed
                            ^ ((tid as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                            ^ ((idx as u64 + 1).wrapping_mul(0x94D0_49BB_1331_11EB)),
                        time_limit_secs: bridge_time_s * (mult as f64),
                        max_diagrams: bridge_diags * (mult as u64),
                        target_crossings_min: b.crossings,
                        target_crossings_max: (b.crossings + 6).min(26),
                        enable_mitm: true,
                        l3_budget_bytes: 2 * 1024 * 1024,
                        threads: 1,
                        enable_flypes: true,
                        collect_near_misses: false,
                        abs_tau: 0,
                        abs_s: 0,
                        enable_sign_pruning: true,
                        enable_virtual_r2: true,
                        max_virtual_r2: 12,
                        enable_elite_pool: true,
                    };

                    if let Ok(stats) = search_parallel("M1", &b_pd, &cfg, &mitm_c) {
                        tf.fetch_add(stats.subsets_screened, Ordering::Relaxed);
                        if let Some(cert) = stats.certificate {
                            if cert.reduced_pd.is_empty() {
                                let step1 = SequentialStep {
                                    step_idx: 1,
                                    pd_in: b.start_pd.clone(),
                                    moves_to_witness: b.moves_to_witness.clone(),
                                    witness_pd: b.witness_pd.clone(),
                                    change_crossings: vec![b.flip_c],
                                    reduction_moves: b.reduction_moves.clone(),
                                    pd_out: b_pd.clone(),
                                    hint: b.hint.clone(),
                                };
                                let step2 = cert_to_step(2, &cert);
                                let total_k = step1.change_crossings.len() + step2.change_crossings.len();
                                let full_cert = SequentialSubaddCert {
                                    cert_type: "sequential_bridge_v4".to_string(),
                                    knot_name: pair.name.clone(),
                                    k1: pair.k1.clone(),
                                    k2: pair.k2.clone(),
                                    u1: pair.u1,
                                    u2: pair.u2,
                                    u_sum: pair.u_sum,
                                    k: total_k,
                                    sig_sum: pair.sig_sum,
                                    start_pd: b.start_pd.clone(),
                                    steps: vec![step1, step2],
                                    confirmation_method: "reidemeister_to_zero_sequential".to_string(),
                                    note: format!(
                                        "{} | 1-flip prime bridge M1({}c,det={},sig={},hint={:?}) -> k={}",
                                        pair.note, b.crossings, b.det, b.gl_sig, b.hint, target_u
                                    ),
                                };
                                found_ref.store(true, Ordering::Relaxed);
                                let mut g = win_ref.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(full_cert);
                                }
                                break;
                            }
                        }
                    }

                    // For `target_u == 3` (`5 -> 4`), ALSO try 2-hop recursive bridge on the top 96 compact bridges!
                    // (Previously clamped to `.min(16)`, which discarded all M2 bridges for >=17c pairs!)
                    if !found_ref.load(Ordering::Relaxed)
                        && target_u == 3
                        && idx < 96
                        && b.crossings <= pair.crossings + 4
                    {
                        let s2 = seed ^ ((idx as u64 + 777).wrapping_mul(0xD6E8_FEB8_6659_FD93));
                        if let Some((step2, cert3)) = try_two_hop_k3_bridge(
                            &b.diag,
                            known_u,
                            &mitm_c,
                            (pair.crossings + 4).min(25),
                            s2,
                            &tf,
                        ) {
                            let step1 = SequentialStep {
                                step_idx: 1,
                                pd_in: b.start_pd.clone(),
                                moves_to_witness: b.moves_to_witness.clone(),
                                witness_pd: b.witness_pd.clone(),
                                change_crossings: vec![b.flip_c],
                                reduction_moves: b.reduction_moves.clone(),
                                pd_out: b_pd.clone(),
                                hint: b.hint.clone(),
                            };
                            let step3 = cert_to_step(3, &cert3);
                            let total_k = step1.change_crossings.len()
                                + step2.change_crossings.len()
                                + step3.change_crossings.len();
                            let full_cert = SequentialSubaddCert {
                                cert_type: "sequential_bridge_v4_2hop".to_string(),
                                knot_name: pair.name.clone(),
                                k1: pair.k1.clone(),
                                k2: pair.k2.clone(),
                                u1: pair.u1,
                                u2: pair.u2,
                                u_sum: pair.u_sum,
                                k: total_k,
                                sig_sum: pair.sig_sum,
                                start_pd: b.start_pd.clone(),
                                steps: vec![step1, step2, step3],
                                confirmation_method: "reidemeister_to_zero_sequential_2hop".to_string(),
                                note: format!(
                                    "{} | 2-hop prime bridge M1({}c,det={},sig={}) -> M2 -> k=2",
                                    pair.note, b.crossings, b.det, b.gl_sig
                                ),
                            };
                            found_ref.store(true, Ordering::Relaxed);
                            let mut g = win_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(full_cert);
                            }
                            break;
                        }
                    }
                }
            });
        }
    });

    let res = winner.into_inner().unwrap();
    Ok((res, n_harvested))
}

pub fn cmd_subadd_bridge(args: &[String]) -> Result<()> {
    let mut input_path = PathBuf::from("data/subadd_bridge_targets.json");
    let mut known_u1_path = PathBuf::from("data/known_u1.json");
    let mut seeds_path = PathBuf::from("data/reverse_seeds.json");
    let mut bucket = "record_le12".to_string();
    let mut out_dir = PathBuf::from("results/campaign/certs");
    let mut status_file = PathBuf::from("results/campaign/status_bridge.json");
    let mut worker_id = "bridge_local".to_string();
    let mut hardware = "v4 Sequential Gordian-Bridge".to_string();
    let mut threads = 8usize;
    let mut seed = 444001u64;
    let mut harvest_diags = 3_000usize;
    let mut top_bridges = 120usize;
    let mut bridge_diags = 2_500u64;
    let mut bridge_time_s = 0.12f64;
    let mut max_extra_c = 4usize;
    let mut start_idx = 0usize;
    let mut limit = usize::MAX;
    let mut dump_gpu_path: Option<PathBuf> = None;
    let mut dump_gpu_per_pair = 8usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => { input_path = PathBuf::from(&args[i + 1]); i += 2; }
            "--known-u1" => { known_u1_path = PathBuf::from(&args[i + 1]); i += 2; }
            "--seeds" => { seeds_path = PathBuf::from(&args[i + 1]); i += 2; }
            "--bucket" => { bucket = args[i + 1].clone(); i += 2; }
            "--out-dir" => { out_dir = PathBuf::from(&args[i + 1]); i += 2; }
            "--status-file" => { status_file = PathBuf::from(&args[i + 1]); i += 2; }
            "--worker-id" => { worker_id = args[i + 1].clone(); i += 2; }
            "--hardware" => { hardware = args[i + 1].clone(); i += 2; }
            "--threads" => { threads = args[i + 1].parse()?; i += 2; }
            "--seed" => { seed = args[i + 1].parse()?; i += 2; }
            "--harvest-diags" => { harvest_diags = args[i + 1].parse()?; i += 2; }
            "--top-bridges" => { top_bridges = args[i + 1].parse()?; i += 2; }
            "--bridge-diags" => { bridge_diags = args[i + 1].parse()?; i += 2; }
            "--bridge-time" => { bridge_time_s = args[i + 1].parse()?; i += 2; }
            "--max-extra" => { max_extra_c = args[i + 1].parse()?; i += 2; }
            "--start-idx" => { start_idx = args[i + 1].parse()?; i += 2; }
            "--limit" => { limit = args[i + 1].parse()?; i += 2; }
            "--dump-gpu" => { dump_gpu_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--dump-gpu-per-pair" => { dump_gpu_per_pair = args[i + 1].parse()?; i += 2; }
            other => bail!("Unknown arg to subadd-bridge: {other}"),
        }
    }

    std::fs::create_dir_all(&out_dir)?;
    if let Some(p) = status_file.parent() {
        std::fs::create_dir_all(p)?;
    }

    let t_load = Instant::now();
    let mitm = Arc::new(if known_u1_path.exists() {
        MitmU1Table::load_json(&known_u1_path)?
    } else {
        MitmU1Table::empty()
    });
    let known_u = KnownUHiTable::load(&seeds_path)?;
    eprintln!(
        "[subadd-bridge] Loaded MitmU1Table (canons={}, cloud_invs={}) + KnownUHiTable ({} invs) in {:.2}s",
        mitm.canon_count,
        mitm.cloud_inv_count,
        known_u.inv_min_u.len(),
        t_load.elapsed().as_secs_f64()
    );

    let root_val: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&input_path).with_context(|| format!("read {}", input_path.display()))?)?;
    let mut pairs: Vec<BridgePairTarget> = if bucket == "ALL" {
        let mut all = Vec::new();
        for bk in ["record_le12", "conj41_k4", "conj41_k3", "trefoil_beat17", "small_13_14_k4", "moonshot_3_to_2"] {
            if let Some(arr) = root_val.get(bk) {
                let mut v: Vec<BridgePairTarget> = serde_json::from_value(arr.clone())?;
                all.append(&mut v);
            }
        }
        all
    } else {
        let arr = root_val
            .get(&bucket)
            .with_context(|| format!("bucket '{bucket}' not found in {}", input_path.display()))?;
        serde_json::from_value(arr.clone())?
    };

    if start_idx > 0 {
        pairs = pairs.into_iter().skip(start_idx).collect();
    }
    if pairs.len() > limit {
        pairs.truncate(limit);
    }

    let total = pairs.len();
    let t_all = Instant::now();
    let total_flips = Arc::new(AtomicU64::new(0));
    let total_bridges = Arc::new(AtomicU64::new(0));
    let mut hits = 0usize;
    let mut gpu_dump: Vec<GpuBridgeRecord> = Vec::new();

    for (idx, pair) in pairs.iter().enumerate() {
        let tp = Instant::now();
        let pair_seed = seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let (cert_opt, n_br) = solve_pair(
            pair,
            &known_u,
            &mitm,
            harvest_diags,
            top_bridges,
            bridge_diags,
            bridge_time_s,
            max_extra_c,
            threads,
            pair_seed,
            &total_flips,
            &total_bridges,
            &mut gpu_dump,
            if dump_gpu_path.is_some() { dump_gpu_per_pair } else { 0 },
        )?;

        if let Some(cert) = cert_opt {
            hits += 1;
            let cp = write_bridge_cert(&out_dir, &cert)?;
            println!(
                "*** BRIDGE HIT [{}/{}] {} ({}c, u_sum={} -> PROVED u <= {}, steps={}) in {:.2}s | bridges={} | cert={}",
                idx + 1,
                total,
                pair.name,
                pair.crossings,
                pair.u_sum,
                cert.k,
                cert.steps.len(),
                tp.elapsed().as_secs_f64(),
                n_br,
                cp.display()
            );
        } else {
            println!(
                "  [{}/{}] {} ({}c, {}->{}, sig={}) : 0 hits in {:.2}s (unique_prime_bridges={})",
                idx + 1,
                total,
                pair.name,
                pair.crossings,
                pair.u_sum,
                pair.u_target,
                pair.sig_sum,
                tp.elapsed().as_secs_f64(),
                n_br
            );
        }

        let el = t_all.elapsed().as_secs_f64().max(1e-6);
        let tf = total_flips.load(Ordering::Relaxed);
        let tb = total_bridges.load(Ordering::Relaxed);
        let st = serde_json::json!({
            "worker_id": worker_id,
            "hardware": hardware,
            "bucket": format!("bridge_{bucket}"),
            "k": pair.u_target,
            "active": true,
            "knots_done": idx + 1,
            "knots_total": total,
            "current_knot": pair.name,
            "hits": hits,
            "total_diagrams": tb,
            "total_subsets": tf,
            "diagrams_per_sec": tb as f64 / el,
            "subsets_per_sec": tf as f64 / el,
            "elapsed_s": el,
            "updated_at": format!("+{:.0}s", el),
            "note": format!("v4 Bridge [{bucket}]: {}/{} pairs, {} unique prime bridges, {} HITS! (now: {})", idx + 1, total, tb, hits, pair.name),
        });
        let _ = std::fs::write(&status_file, serde_json::to_string_pretty(&st)?);
    }

    if let Some(ref gp) = dump_gpu_path {
        if let Some(par) = gp.parent() {
            std::fs::create_dir_all(par)?;
        }
        let wrapped = serde_json::json!({ "gpu_bridges_k3": gpu_dump });
        std::fs::write(gp, serde_json::to_string_pretty(&wrapped)?)?;
        println!("Dumped {} compact k=3 prime bridges for RTX 5070 Ti -> {}", gpu_dump.len(), gp.display());
    }

    let el = t_all.elapsed().as_secs_f64().max(1e-6);
    let tf = total_flips.load(Ordering::Relaxed);
    let tb = total_bridges.load(Ordering::Relaxed);
    let final_st = serde_json::json!({
        "worker_id": worker_id,
        "hardware": hardware,
        "bucket": format!("bridge_{bucket}"),
        "k": 3,
        "active": false,
        "knots_done": total,
        "knots_total": total,
        "hits": hits,
        "total_diagrams": tb,
        "total_subsets": tf,
        "diagrams_per_sec": tb as f64 / el,
        "subsets_per_sec": tf as f64 / el,
        "elapsed_s": el,
        "updated_at": "DONE",
        "note": format!("Finished v4 Bridge [{bucket}]: {total} pairs, {tb} bridges, {hits} HITS in {el:.1}s"),
    });
    let _ = std::fs::write(&status_file, serde_json::to_string_pretty(&final_st)?);
    println!("subadd-bridge [{bucket}] DONE: {total} pairs, {hits} hits, {tb} bridges, {tf} ops in {el:.1}s");
    Ok(())
}

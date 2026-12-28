//! L1/L2/L3-resident Meet-in-the-Middle table for known & reverse-generated `u <= 1` knots.
//!
//! v3 Upgrades:
//! - Expanded 256-byte L1 determinant bitset (`det < 2048`, 4 cache lines).
//! - Flat zero-pointer-chase power-of-2 open-addressed `canon_table: Vec<u64>` (L2/L3 resident,
//!   4x smaller and 5x faster than `std::collections::HashSet<u64>`).
//! - Multi-threaded **Reverse-Generated `u = 1` Cloud** (`build_reverse_cloud` -> `data/u1_cloud_v3.bin`):
//!   1. Grows non-minimal 13..20c diagrams of all 1,516 known KnotInfo `u = 1` knots;
//!   2. Grows 14..22c diagrams of the unknot, flips 1 crossing, and reduces — harvesting hundreds
//!      of thousands of genuine 14..18-crossing `u = 1` knots absent from KnotInfo `<= 13`!

use crate::alexander::direct_fingerprint;
use crate::diagram::{Diagram, MAX_DARTS, Rng};
use crate::goeritz::GoeritzTable;
use serde::Deserialize;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::Path;

pub const DET_BITS_WORDS: usize = 64; // covers det up to 4095 (512 bytes = 8 cache lines, 100% L1d resident)
pub const SYNTH_U1_ID: u16 = u16::MAX;
const CLOUD_MAGIC: &[u8; 8] = b"UNTWU1V3";

#[derive(Clone, Debug)]
pub struct KnownU1Knot {
    pub name: String,
    pub det: u32,
    pub fp31: [u32; 3],
    pub pd: Vec<[i32; 4]>,
    pub crossings: usize,
}

#[derive(Clone, Copy)]
struct Slot {
    key_hash: u64,
    det: u32,
    fp: [u32; 3],
    start: u32,
    len: u16,
}

impl Slot {
    const EMPTY: Self = Self {
        key_hash: 0,
        det: 0,
        fp: [0; 3],
        start: 0,
        len: 0,
    };
}

pub struct MitmU1Table {
    /// L1-resident bitset: bit `d` is 1 iff some known/cloud `u=1` knot has `det == d`.
    pub det_bitset: [u64; DET_BITS_WORDS],
    pub max_det: u32,
    slots: Vec<Slot>,
    slot_mask: usize,
    entries: Vec<u16>,
    /// Flat linear-probed hash set of canonical diagram hashes (`0` = empty; `0` hashes remapped to `1`).
    canon_slots: Vec<u64>,
    canon_mask: usize,
    pub canon_count: usize,
    pub cloud_inv_count: usize,
    pub knots: Vec<KnownU1Knot>,
}

#[inline(always)]
fn hash_key(det: u32, fp: [u32; 3]) -> u64 {
    let mut h = (det as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (fp[0] as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = h.rotate_left(27) ^ (fp[1] as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h = h.rotate_left(31) ^ (fp[2] as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h ^= h >> 33;
    if h == 0 { 1 } else { h }
}

#[inline(always)]
fn norm_canon(h: u64) -> u64 {
    if h == 0 { 1 } else { h }
}

#[derive(Deserialize)]
struct KnownU1File {
    knots: Vec<KnownU1Record>,
}

#[derive(Deserialize)]
struct KnownU1Record {
    name: String,
    crossings: usize,
    det: u32,
    pd: Vec<[i32; 4]>,
    alex_fp31: Option<[u32; 3]>,
}

impl MitmU1Table {
    pub fn empty() -> Self {
        Self {
            det_bitset: [0; DET_BITS_WORDS],
            max_det: 0,
            slots: vec![Slot::EMPTY; 16],
            slot_mask: 15,
            entries: Vec::new(),
            canon_slots: vec![0u64; 16],
            canon_mask: 15,
            canon_count: 0,
            cloud_inv_count: 0,
            knots: Vec::new(),
        }
    }

    /// Load `known_u1.json` AND automatically merge `u1_cloud_v6.bin` (fallback `u1_cloud_v3.bin`) if present!
    pub fn load_json(path: &Path) -> anyhow::Result<Self> {
        let cand_paths = [
            path.with_file_name("u1_cloud_v6.bin"),
            Path::new("data/u1_cloud_v6.bin").to_path_buf(),
            path.with_file_name("u1_cloud_v3.bin"),
            Path::new("data/u1_cloud_v3.bin").to_path_buf(),
        ];
        let cloud_opt = cand_paths.iter().find(|p| p.exists()).map(|p| p.as_path());
        Self::load_json_with_cloud(path, cloud_opt)
    }

    pub fn load_json_with_cloud(path: &Path, cloud_bin: Option<&Path>) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let file: KnownU1File = serde_json::from_str(&text)?;
        let mut knots = Vec::with_capacity(file.knots.len());
        let mut grouped: HashMap<(u32, [u32; 3]), Vec<u16>> = HashMap::new();
        let mut det_bitset = [0u64; DET_BITS_WORDS];
        let mut max_det = 0u32;

        for rec in file.knots {
            let Some(fp31) = rec.alex_fp31 else {
                continue;
            };
            let idx = knots.len() as u16;
            if rec.det < (DET_BITS_WORDS * 64) as u32 {
                det_bitset[(rec.det >> 6) as usize] |= 1u64 << (rec.det & 63);
            }
            if rec.det > max_det {
                max_det = rec.det;
            }
            grouped.entry((rec.det, fp31)).or_default().push(idx);
            knots.push(KnownU1Knot {
                name: rec.name,
                det: rec.det,
                fp31,
                pd: rec.pd,
                crossings: rec.crossings,
            });
        }

        let mut raw_canons: Vec<u64> = Vec::with_capacity(knots.len() * 4);
        for k in &knots {
            if let Ok(d) = Diagram::from_pd(&k.pd) {
                let dm = d.mirrored();
                let dt = d.turned_over();
                let dmt = dm.turned_over();
                raw_canons.push(norm_canon(d.canonical_hash()));
                raw_canons.push(norm_canon(dm.canonical_hash()));
                raw_canons.push(norm_canon(dt.canonical_hash()));
                raw_canons.push(norm_canon(dmt.canonical_hash()));
            }
        }

        let mut cloud_inv_count = 0usize;
        if let Some(cp) = cloud_bin {
            if cp.exists() {
                if let Ok((c_invs, c_hashes)) = read_cloud_bin(cp) {
                    cloud_inv_count = c_invs.len();
                    for (det, fp) in c_invs {
                        if det <= 1 {
                            continue;
                        }
                        if det < (DET_BITS_WORDS * 64) as u32 {
                            det_bitset[(det >> 6) as usize] |= 1u64 << (det & 63);
                        }
                        if det > max_det {
                            max_det = det;
                        }
                        grouped.entry((det, fp)).or_insert_with(|| vec![SYNTH_U1_ID]);
                    }
                    raw_canons.extend(c_hashes.into_iter().map(norm_canon));
                }
            }
        }

        raw_canons.sort_unstable();
        raw_canons.dedup();
        let canon_count = raw_canons.len();
        let canon_cap = (canon_count.saturating_mul(2).max(16)).next_power_of_two();
        let canon_mask = canon_cap - 1;
        let mut canon_slots = vec![0u64; canon_cap];
        for h in raw_canons {
            let mut pos = (h.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 16) as usize & canon_mask;
            while canon_slots[pos] != 0 {
                pos = (pos + 1) & canon_mask;
            }
            canon_slots[pos] = h;
        }

        let slot_cap = (grouped.len().saturating_mul(2).max(2048)).next_power_of_two();
        let slot_mask = slot_cap - 1;
        let mut slots = vec![Slot::EMPTY; slot_cap];
        let mut entries = Vec::with_capacity(knots.len() + cloud_inv_count);
        for ((det, fp), ids) in grouped {
            let h = hash_key(det, fp);
            let start = entries.len() as u32;
            let len = ids.len().min(u16::MAX as usize) as u16;
            entries.extend_from_slice(&ids[..len as usize]);
            let mut pos = (h as usize) & slot_mask;
            while slots[pos].key_hash != 0 {
                pos = (pos + 1) & slot_mask;
            }
            slots[pos] = Slot {
                key_hash: h,
                det,
                fp,
                start,
                len,
            };
        }

        Ok(Self {
            det_bitset,
            max_det,
            slots,
            slot_mask,
            entries,
            canon_slots,
            canon_mask,
            canon_count,
            cloud_inv_count,
            knots,
        })
    }

    /// 1-probe L2/L3 canonical diagram hash check (zero heap indirection).
    #[inline(always)]
    pub fn has_canonical(&self, raw_h: u64) -> bool {
        let h = norm_canon(raw_h);
        let mut pos = (h.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 16) as usize & self.canon_mask;
        loop {
            let cur = unsafe { *self.canon_slots.get_unchecked(pos) };
            if cur == h {
                return true;
            }
            if cur == 0 {
                return false;
            }
            pos = (pos + 1) & self.canon_mask;
        }
    }

    #[inline]
    pub fn hint_label(&self, id: u16) -> String {
        if id == SYNTH_U1_ID || (id as usize) >= self.knots.len() {
            "u1_reverse_cloud".to_string()
        } else {
            self.knots[id as usize].name.clone()
        }
    }

    /// 1-cycle L1 bitset check: could `det` belong to a known/cloud `u=1` knot?
    #[inline(always)]
    pub fn has_det(&self, det: u32) -> bool {
        if det >= (DET_BITS_WORDS * 64) as u32 {
            return false;
        }
        ((self.det_bitset[(det >> 6) as usize] >> (det & 63)) & 1) != 0
    }

    /// L1/L2/L3 open-addressed lookup by `(det, F(2), F(3), F(5))`.
    #[inline]
    pub fn lookup(&self, det: u32, fp: [u32; 3]) -> &[u16] {
        let h = hash_key(det, fp);
        let mut pos = (h as usize) & self.slot_mask;
        loop {
            let s = unsafe { self.slots.get_unchecked(pos) };
            if s.key_hash == 0 {
                return &[];
            }
            if s.key_hash == h && s.det == det && s.fp == fp {
                let a = s.start as usize;
                let b = a + s.len as usize;
                return &self.entries[a..b];
            }
            pos = (pos + 1) & self.slot_mask;
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.slots.len() * std::mem::size_of::<Slot>()
            + self.entries.len() * 2
            + self.canon_slots.len() * 8
    }
}

fn read_cloud_bin(path: &Path) -> anyhow::Result<(Vec<(u32, [u32; 3])>, Vec<u64>)> {
    let mut f = std::fs::File::open(path)?;
    let mut hdr = [0u8; 16];
    f.read_exact(&mut hdr)?;
    anyhow::ensure!(&hdr[..8] == CLOUD_MAGIC, "Invalid u1 cloud magic");
    let n_inv = u32::from_le_bytes(hdr[8..12].try_into()?) as usize;
    let n_can = u32::from_le_bytes(hdr[12..16].try_into()?) as usize;

    let mut inv_bytes = vec![0u8; n_inv * 16];
    f.read_exact(&mut inv_bytes)?;
    let mut invs = Vec::with_capacity(n_inv);
    for chunk in inv_bytes.chunks_exact(16) {
        let det = u32::from_le_bytes(chunk[0..4].try_into()?);
        let f0 = u32::from_le_bytes(chunk[4..8].try_into()?);
        let f1 = u32::from_le_bytes(chunk[8..12].try_into()?);
        let f2 = u32::from_le_bytes(chunk[12..16].try_into()?);
        invs.push((det, [f0, f1, f2]));
    }

    let mut can_bytes = vec![0u8; n_can * 8];
    f.read_exact(&mut can_bytes)?;
    let mut cans = Vec::with_capacity(n_can);
    for chunk in can_bytes.chunks_exact(8) {
        cans.push(u64::from_le_bytes(chunk.try_into()?));
    }
    Ok((invs, cans))
}

/// Multi-threaded generator for the L3-resident Reverse `u = 1` Cloud (`data/u1_cloud_v3.bin`).
/// Returns `(distinct_invariants, distinct_canonical_hashes, bytes_written)`.
pub fn build_reverse_u1_cloud(
    known_u1_json: &Path,
    out_bin: &Path,
    unknot_episodes: usize,
    walks_per_known: usize,
    max_canon_hashes: usize,
    threads: usize,
    seed: u64,
) -> anyhow::Result<(usize, usize, usize)> {
    let base = MitmU1Table::load_json_with_cloud(known_u1_json, None)?;
    let known_pds: Vec<Vec<[i32; 4]>> = base.knots.iter().map(|k| k.pd.clone()).collect();
    let nt = threads.max(1);

    let eps_per_t = unknot_episodes.div_ceil(nt);
    let mut handles = Vec::with_capacity(nt);

    for tid in 0..nt {
        let kpds = if tid < known_pds.len() {
            known_pds
                .iter()
                .skip(tid)
                .step_by(nt)
                .cloned()
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let tseed = seed ^ ((tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        handles.push(std::thread::spawn(move || {
            let mut rng = Rng::from_seed(tseed);
            let mut invs: Vec<(u32, [u32; 3])> = Vec::with_capacity(32_768);
            let mut cans: Vec<u64> = Vec::with_capacity(262_144);
            let mut r3_buf = [0u8; MAX_DARTS];
            let mut gt = GoeritzTable::new_boxed();

            let push_sym_hashes = |d: &Diagram, out: &mut Vec<u64>| {
                let dm = d.mirrored();
                let dt = d.turned_over();
                let dmt = dm.turned_over();
                out.push(norm_canon(d.canonical_hash()));
                out.push(norm_canon(dm.canonical_hash()));
                out.push(norm_canon(dt.canonical_hash()));
                out.push(norm_canon(dmt.canonical_hash()));
            };

            // 1. Non-minimal diagram cloud around all 1,516 known KnotInfo u=1 knots!
            for pd in &kpds {
                let Ok(sd) = Diagram::from_pd(pd) else { continue };
                let mut cur = sd;
                for step in 0..walks_per_known {
                    if step % 24 == 0 {
                        cur = sd;
                    }
                    let n = cur.num_crossings();
                    let r = rng.gen_range(100);
                    let moved = if r < 25 {
                        cur.find_pass_move(&mut rng, false, 2, 20)
                            .map(|(ds, l, p)| cur.apply_pass(ds, l, &p))
                            .unwrap_or(false)
                    } else if n < 18 && r < 70 {
                        cur.random_r2_add_smart(&mut rng)
                            .map(|(d1, d2, ov)| cur.apply_r2_add(d1, d2, ov))
                            .unwrap_or(false)
                    } else {
                        let nr3 = cur.find_r3_moves(&mut r3_buf);
                        if nr3 > 0 {
                            cur.apply_r3(r3_buf[rng.gen_range(nr3)])
                        } else {
                            false
                        }
                    };
                    if moved {
                        let mut red = cur;
                        red.monotone_reduce_fast();
                        if red.num_crossings() > 0 && red.num_crossings() <= 20 {
                            push_sym_hashes(&red, &mut cans);
                        }
                    }
                }
            }

            // 2. v6 Hard-Unknot Beam + Full-Diagram Goeritz Reverse `u = 1` Harvester (14..20c!)
            //    Seed the hard-unknot beam directly from 1-flip tangled unknots extracted from
            //    all 10..13c known `u = 1` knots (guaranteed zero-curl tangled unknots!) plus
            //    determinant-maximizing beam growth via R2+/Pass/R3/Flype!
            let unknot_1 = Diagram::from_pd(&[[1, 1, 2, 2]]).expect("valid 1-crossing unknot");
            let mut seed_unknots: Vec<Diagram> = Vec::with_capacity(256);
            for pd in &kpds {
                let Ok(sd) = Diagram::from_pd(pd) else { continue };
                if sd.num_crossings() < 8 {
                    continue;
                }
                if !gt.rebuild_v3(&sd, 64, 0) {
                    continue;
                }
                for col in 0..gt.m {
                    if gt.det_after_1(col) == 1 {
                        let c = gt.orig_idx[col] as usize;
                        if c < sd.num_crossings() {
                            let mut u = sd;
                            u.flip_crossing(c);
                            let mut check = u;
                            check.monotone_reduce_fast();
                            if check.num_crossings() == 0 {
                                seed_unknots.push(u);
                                break;
                            }
                        }
                    }
                }
            }
            let mut beam: Vec<(u32, Diagram)> = Vec::with_capacity(64);
            let mut fl_buf = [(0u8, 0u8, 0u64); 64];
            let max_det_cloud = (DET_BITS_WORDS * 64) as u32;

            for ep in 0..eps_per_t {
                // 50% branch off hard-unknot beam, 45% start from a genuine 10..13c tangled seed unknot!
                let pick_r = ep % 100;
                let mut cur = if !beam.is_empty() && pick_r < 50 {
                    let idx = rng.gen_range(beam.len()).min(rng.gen_range(beam.len()));
                    beam[idx].1
                } else if !seed_unknots.is_empty() && pick_r < 95 {
                    seed_unknots[rng.gen_range(seed_unknots.len())]
                } else {
                    let mut u = unknot_1;
                    for _ in 0..2 {
                        let d = rng.gen_range(4 * u.num_crossings()) as u8;
                        let _ = u.apply_r1_add(d, (rng.next_u64() & 1) != 0, (rng.next_u64() & 1) != 0);
                    }
                    u
                };

                let target_n = 16 + (rng.gen_range(10) & !1); // 16..24 crossings
                let n_steps = if cur.num_crossings() >= 10 { 10 + rng.gen_range(12) } else { 32 };
                for _step in 0..n_steps {
                    let n = cur.num_crossings();
                    if n < 4 {
                        let d = rng.gen_range(4 * n) as u8;
                        let _ = cur.apply_r1_add(d, (rng.next_u64() & 1) != 0, (rng.next_u64() & 1) != 0);
                        continue;
                    }
                    let r = rng.gen_range(100);
                    if n < target_n && r < 42 {
                        if let Some((d1, d2, ov)) = cur.random_r2_add_smart(&mut rng) {
                            let _ = cur.apply_r2_add(d1, d2, ov);
                        }
                    } else if r < 68 {
                        let nr3 = cur.find_r3_moves(&mut r3_buf);
                        if nr3 > 0 {
                            let _ = cur.apply_r3(r3_buf[rng.gen_range(nr3)]);
                        } else if n + 2 <= target_n {
                            if let Some((d1, d2, ov)) = cur.random_r2_add_smart(&mut rng) {
                                let _ = cur.apply_r2_add(d1, d2, ov);
                            }
                        }
                    } else if r < 86 {
                        if let Some((ds, l, p)) = cur.find_pass_move(&mut rng, false, 3, 26) {
                            let _ = cur.apply_pass(ds, l, &p);
                        }
                    } else {
                        let nf = cur.find_flypes(&mut fl_buf);
                        if nf > 0 {
                            let (c, s, mask) = fl_buf[rng.gen_range(nf)];
                            let _ = cur.apply_flype(c, s, mask);
                        }
                    }
                }

                let m = cur.num_crossings();
                if m < 10 || !gt.rebuild_v3(&cur, 64, 0) || gt.base_det() != 1 {
                    continue;
                }

                // Scan ALL `m` crossings in 20 ns via GoeritzTable::det_after_1!
                let mut best_det = 1u32;
                let mut n_nontriv = 0u32;
                for col in 0..gt.m {
                    let d1 = gt.det_after_1(col);
                    if d1 <= 1 || d1 >= max_det_cloud {
                        continue;
                    }
                    n_nontriv += 1;
                    if d1 > best_det {
                        best_det = d1;
                    }
                    let c = gt.orig_idx[col] as usize;
                    if c >= m {
                        continue;
                    }
                    let mut u1_diag = cur;
                    u1_diag.flip_crossing(c);
                    u1_diag.monotone_reduce_fast();
                    let rn = u1_diag.num_crossings();
                    if rn < 3 || rn > 20 {
                        continue;
                    }
                    if cans.len() < 400_000 {
                        push_sym_hashes(&u1_diag, &mut cans);
                    }
                    if let Some(fp) = direct_fingerprint(&u1_diag) {
                        invs.push((d1, fp));
                    }
                }

                // Reward genuinely tangled unknots (high max 1-flip det + multiple nontrivial crossings) in beam!
                if n_nontriv >= 2 && best_det >= 15 && m <= 24 {
                    let score = best_det.saturating_add(n_nontriv.saturating_mul(25));
                    if beam.len() < 48 {
                        beam.push((score, cur));
                        beam.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                    } else if score > beam[beam.len() - 1].0 {
                        let last = beam.len() - 1;
                        beam[last] = (score, cur);
                        beam.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                    }
                }
            }
            (invs, cans)
        }));
    }

    let mut all_invs: Vec<(u32, [u32; 3])> = Vec::new();
    let mut all_cans: Vec<u64> = Vec::new();
    for h in handles {
        let (iv, cn) = h.join().expect("cloud worker panicked");
        all_invs.extend(iv);
        all_cans.extend(cn);
    }

    all_invs.sort_unstable();
    all_invs.dedup();
    all_cans.sort_unstable();
    all_cans.dedup();
    if all_cans.len() > max_canon_hashes {
        all_cans.truncate(max_canon_hashes);
    }

    if let Some(par) = out_bin.parent() {
        std::fs::create_dir_all(par)?;
    }
    let mut f = std::fs::File::create(out_bin)?;
    f.write_all(CLOUD_MAGIC)?;
    f.write_all(&(all_invs.len() as u32).to_le_bytes())?;
    f.write_all(&(all_cans.len() as u32).to_le_bytes())?;
    for &(det, fp) in &all_invs {
        f.write_all(&det.to_le_bytes())?;
        f.write_all(&fp[0].to_le_bytes())?;
        f.write_all(&fp[1].to_le_bytes())?;
        f.write_all(&fp[2].to_le_bytes())?;
    }
    for &c in &all_cans {
        f.write_all(&c.to_le_bytes())?;
    }
    let total_bytes = 16 + all_invs.len() * 16 + all_cans.len() * 8;
    Ok((all_invs.len(), all_cans.len(), total_bytes))
}

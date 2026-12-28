//! Zero-allocation planar diagram engine (dart / half-edge representation).
//!
//! A diagram with `n <= MAX_N` (64) crossings uses `4 * n <= 256` darts (`u8`).
//! Crossing `c` owns darts `4*c + 0..=3` in CCW order around the crossing:
//! - slots `0` and `2` are the UNDER strand;
//! - slots `1` and `3` are the OVER strand.
//! The entire combinatorial embedding is a single 256-byte involution `partner`.

use serde::{Deserialize, Serialize};

pub const MAX_N: usize = 64;
pub const MAX_DARTS: usize = 4 * MAX_N;

/// Replayable elementary diagram isotopy move.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op")]
pub enum Move {
    /// Remove a kink at dart `d` where `partner[d] == ccw(d)` (crossing `d >> 2` is removed and
    /// swapped with last crossing `n - 1`).
    R1Remove { d: u8 },
    /// Insert a kink on the edge `(d, partner[d])`.
    /// `over_loop`: whether the loop dart is on slot 1/3 (`true`) or 0/2 (`false`), `left`: side.
    R1Add { d: u8, over_loop: bool, left: bool },
    /// Remove an R2 bigon whose left-boundary begins at dart `d0` (`c1 != c2`, `(d0&1)==(partner[d0]&1)`).
    /// Crossings `c1` and `c2` are removed (higher index swap-removed first, then lower).
    R2Remove { d0: u8 },
    /// Push strand of edge `d1` across the face on its left over (`d1_over=true`) or under
    /// (`d1_over=false`) edge `d2` on the same face. Adds crossings `n` and `n+1`.
    R2Add { d1: u8, d2: u8, d1_over: bool },
    /// Perform an R3 move on the valid triangle whose left-boundary begins at dart `d0`.
    R3 { d0: u8 },
    /// Perform a flype moving crossing `c` across the 2-tangle specified by `tangle_mask`
    /// (bitmask of crossing indices inside the tangle, not including `c`), where `enter_slot`
    /// (`0..4`) is one of the two darts of `c` entering the tangle (the other is `(enter_slot+1)&3`).
    Flype {
        c: u8,
        enter_slot: u8,
        tangle_mask: u64,
    },
    /// Over- or under-bridge pass move: starting at dart `d_start` (whose parity sets over/under),
    /// lift `len` consecutive crossings along that all-over/all-under bridge and re-route it across
    /// the sequence of remaining-diagram darts `path_darts` (each dart crossed from its left face
    /// to its right face, keeping the same over/under parity).
    Pass {
        d_start: u8,
        len: u8,
        path_darts: Vec<u8>,
    },
}

/// Fixed-capacity cache-aligned planar diagram (320 bytes = 5 cache lines, `Copy`).
#[repr(C, align(64))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Diagram {
    pub partner: [u8; MAX_DARTS],
    pub n: u8,
}

#[inline(always)]
pub const fn ccw(d: u8) -> u8 {
    (d & !3) | ((d + 1) & 3)
}

#[inline(always)]
pub const fn cw(d: u8) -> u8 {
    (d & !3) | ((d + 3) & 3)
}

#[inline(always)]
pub const fn opp(d: u8) -> u8 {
    d ^ 2
}

#[inline(always)]
pub const fn crossing_of(d: u8) -> usize {
    (d >> 2) as usize
}

/// Fast deterministic SplitMix64 / Xoshiro256++ PRNG (no external crate overhead).
#[derive(Clone, Copy, Debug)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn from_seed(mut seed: u64) -> Self {
        let mut next = || {
            seed = seed.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        };
        Self {
            s: [next(), next(), next(), next()],
        }
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let res = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        res
    }

    #[inline(always)]
    pub fn gen_range(&mut self, bound: usize) -> usize {
        // Lemire's fast nearly-divisionless range
        ((self.next_u64() as u128 * bound as u128) >> 64) as usize
    }
}

impl Diagram {
    pub const fn empty() -> Self {
        Self {
            partner: [0; MAX_DARTS],
            n: 0,
        }
    }

    #[inline(always)]
    pub const fn num_crossings(&self) -> usize {
        self.n as usize
    }

    #[inline(always)]
    pub const fn num_darts(&self) -> usize {
        (self.n as usize) * 4
    }

    /// Parse a PD code `[[a,b,c,d], ...]` (arbitrary integer arc labels, each occurring twice).
    pub fn from_pd(pd: &[[i32; 4]]) -> anyhow::Result<Self> {
        let n = pd.len();
        anyhow::ensure!(n <= MAX_N, "PD has {n} crossings, exceeds MAX_N={MAX_N}");
        let mut diag = Self::empty();
        diag.n = n as u8;
        if n == 0 {
            return Ok(diag);
        }
        // Map each label to its two darts without HashMap allocation when labels are small
        let mut pairs: Vec<(i32, u8)> = Vec::with_capacity(4 * n);
        for (c, q) in pd.iter().enumerate() {
            for (s, &lbl) in q.iter().enumerate() {
                pairs.push((lbl, (4 * c + s) as u8));
            }
        }
        pairs.sort_unstable_by_key(|&(lbl, _)| lbl);
        for chunk in pairs.chunks_exact(2) {
            anyhow::ensure!(
                chunk[0].0 == chunk[1].0,
                "Arc label {} does not occur twice",
                chunk[0].0
            );
            let a = chunk[0].1;
            let b = chunk[1].1;
            diag.partner[a as usize] = b;
            diag.partner[b as usize] = a;
        }
        anyhow::ensure!(diag.is_valid_knot(), "PD does not form a valid spherical knot");
        Ok(diag)
    }

    /// Export to standard oriented PD code `[[a,b,c,d], ...]` where crossing `c` is row `c`,
    /// arc labels are `1..=2n`, under-strand enters at slot `0` and leaves at slot `2`.
    pub fn to_pd(&self) -> Vec<[i32; 4]> {
        let n = self.n as usize;
        if n == 0 {
            return Vec::new();
        }
        // Trace the single knot component, numbering edges 1..=2n
        let mut edge_lbl = [0i32; MAX_DARTS];
        let mut under_in = [0u8; MAX_N];
        let mut d: u8 = 0;
        for step in 0..(2 * n) {
            let lbl = (step + 1) as i32;
            let c = (d >> 2) as usize;
            let s = d & 3;
            if (s & 1) == 0 {
                under_in[c] = s;
            }
            let p = self.partner[d as usize];
            edge_lbl[d as usize] = lbl;
            edge_lbl[p as usize] = lbl;
            d = self.partner[opp(d) as usize];
            // Wait: we enter at `d`, cross to `opp(d)`, leave along `opp(d)` to `partner[opp(d)]`.
            // Actually label edge `(d, partner[d])` as the incoming edge!
            let _ = p;
        }
        // Re-trace cleanly: start at dart 0 as the incoming edge of crossing 0.
        // Incoming dart `d` arrives from `partner[d]`; exit dart is `opp(d)` leading to `partner[opp(d)]`.
        edge_lbl.fill(0);
        let mut cur: u8 = 0;
        for step in 0..(2 * n) {
            let lbl = (step + 1) as i32;
            let prev = self.partner[cur as usize];
            edge_lbl[cur as usize] = lbl;
            edge_lbl[prev as usize] = lbl;
            let c = (cur >> 2) as usize;
            let s = cur & 3;
            if (s & 1) == 0 {
                under_in[c] = s;
            }
            cur = self.partner[opp(cur) as usize];
        }
        let mut out = Vec::with_capacity(n);
        for c in 0..n {
            let base = 4 * c;
            let u = under_in[c] as usize; // 0 or 2
            out.push([
                edge_lbl[base + u],
                edge_lbl[base + ((u + 1) & 3)],
                edge_lbl[base + ((u + 2) & 3)],
                edge_lbl[base + ((u + 3) & 3)],
            ]);
        }
        out
    }

    /// Check that `partner` is a fixed-point-free involution forming a single spherical component
    /// (Euler characteristic V - E + F = 2 and 1 knot component).
    pub fn is_valid_knot(&self) -> bool {
        let n = self.n as usize;
        if n == 0 {
            return true;
        }
        let nd = 4 * n;
        for d in 0..nd {
            let p = self.partner[d] as usize;
            if p >= nd || p == d || self.partner[p] as usize != d {
                return false;
            }
        }
        // Check single component (2n edges visited)
        let mut cur = 0u8;
        let mut steps = 0usize;
        loop {
            cur = self.partner[opp(cur) as usize];
            steps += 1;
            if cur == 0 || steps > 2 * n {
                break;
            }
        }
        if steps != 2 * n {
            return false;
        }
        // Check Euler characteristic: F must equal n + 2 (for connected 4-valent graph on S^2)
        let (_, nf) = self.compute_faces();
        nf == n + 2
    }

    /// Compute face ID for every corner dart `d` (face on the left of outgoing dart `d`,
    /// i.e., corner between `d` and `ccw(d)`). Returns `(corner_face, num_faces)`.
    #[inline]
    pub fn compute_faces(&self) -> ([u8; MAX_DARTS], usize) {
        let nd = self.num_darts();
        let mut face = [u8::MAX; MAX_DARTS];
        let mut nf = 0usize;
        for start in 0..nd {
            if face[start] != u8::MAX {
                continue;
            }
            let mut cur = start as u8;
            while face[cur as usize] == u8::MAX {
                face[cur as usize] = nf as u8;
                cur = cw(self.partner[cur as usize]);
            }
            nf += 1;
        }
        (face, nf)
    }

    /// Trace strand orientation: returns `(under_in, over_in)` where `under_in[c] in {0, 2}`,
    /// `over_in[c] in {1, 3}`.
    #[inline]
    pub fn trace_orientation(&self) -> ([u8; MAX_N], [u8; MAX_N]) {
        let n = self.n as usize;
        let mut under_in = [0u8; MAX_N];
        let mut over_in = [0u8; MAX_N];
        let mut cur = 0u8;
        for _ in 0..(2 * n) {
            let c = (cur >> 2) as usize;
            let s = cur & 3;
            if (s & 1) == 0 {
                under_in[c] = s;
            } else {
                over_in[c] = s;
            }
            cur = self.partner[opp(cur) as usize];
        }
        (under_in, over_in)
    }

    /// Flip crossing `c` in place (swaps over <-> under while preserving CCW planar order).
    /// Takes ~3 nanoseconds, zero allocations!
    #[inline]
    pub fn flip_crossing(&mut self, c: usize) {
        debug_assert!(c < self.n as usize);
        let base = 4 * c;
        let d0 = base as u8;
        let d1 = (base + 1) as u8;
        let d2 = (base + 2) as u8;
        let d3 = (base + 3) as u8;
        // Rotate darts CCW: old slot s moves to slot (s + 1) & 3 (or old slot (s+1)&3 moves to s).
        // Specifically: new_partner[base + ((s+1)&3)] = remap(old_partner[base + s]).
        let old = [
            self.partner[base],
            self.partner[base + 1],
            self.partner[base + 2],
            self.partner[base + 3],
        ];
        let remap = |x: u8| -> u8 {
            if (x >> 2) as usize == c {
                (base as u8) | ((x + 1) & 3)
            } else {
                x
            }
        };
        let new_p = [remap(old[3]), remap(old[0]), remap(old[1]), remap(old[2])];
        for s in 0..4 {
            let d = (base + s) as u8;
            let p = new_p[s];
            self.partner[d as usize] = p;
            if (p >> 2) as usize != c {
                self.partner[p as usize] = d;
            }
        }
        let _ = (d0, d1, d2, d3);
    }

    /// Internal helper: swap-remove crossing `c` (moves crossing `n-1` into slot `c`, decrements `n`).
    /// Caller must have already disconnected all 4 darts of `c` from external darts!
    #[inline]
    fn swap_remove_crossing(&mut self, c: usize) {
        let last = (self.n as usize) - 1;
        if c != last {
            let src = 4 * last;
            let dst = 4 * c;
            for s in 0..4 {
                let p = self.partner[src + s];
                let new_p = if (p >> 2) as usize == last {
                    (dst as u8) | (p & 3)
                } else {
                    p
                };
                self.partner[dst + s] = new_p;
                if (new_p >> 2) as usize != c {
                    self.partner[new_p as usize] = (dst + s) as u8;
                }
            }
        }
        self.n -= 1;
    }

    // =========================================================================
    // Reidemeister I
    // =========================================================================

    /// Find first kink dart `d` where `partner[d] == ccw(d)` (degree-1 face on left of `d`).
    #[inline]
    pub fn find_r1_remove(&self) -> Option<u8> {
        let nd = self.num_darts();
        for d in 0..nd {
            let d8 = d as u8;
            if self.partner[d] == ccw(d8) {
                return Some(d8);
            }
        }
        None
    }

    /// Apply R1 removal at dart `d` (where `partner[d] == ccw(d)`).
    pub fn apply_r1_remove(&mut self, d: u8) -> bool {
        if (d as usize) >= self.num_darts() {
            return false;
        }
        let d_loop = ccw(d);
        if self.partner[d as usize] != d_loop {
            return false;
        }
        let c = crossing_of(d);
        if self.n == 1 {
            // Single-crossing kink unknot -> 0 crossings!
            self.n = 0;
            return true;
        }
        let e1 = opp(d);
        let e2 = opp(d_loop);
        let p1 = self.partner[e1 as usize];
        let p2 = self.partner[e2 as usize];
        // Note: p1 and p2 cannot be on c unless n == 1 (already handled above).
        self.partner[p1 as usize] = p2;
        self.partner[p2 as usize] = p1;
        self.swap_remove_crossing(c);
        true
    }

    /// Apply R1 addition on edge `(d, partner[d])`.
    pub fn apply_r1_add(&mut self, d: u8, over_loop: bool, left: bool) -> bool {
        let n = self.n as usize;
        if n >= MAX_N || (d as usize) >= self.num_darts() {
            return false;
        }
        let p = self.partner[d as usize];
        let c = n;
        let base = (4 * c) as u8;
        // Loop uses adjacent darts `(s, (s+1)&3)`.
        // If `left`, the loop is on the left side when going `d -> p`.
        // One of `{s, (s+1)&3}` is over and one is under.
        let s: u8 = match (over_loop, left) {
            (false, true) => 0,
            (true, true) => 1,
            (false, false) => 2,
            (true, false) => 3,
        };
        let s1 = (s + 1) & 3;
        let e1 = (s + 2) & 3;
        let e2 = (s + 3) & 3;
        self.partner[(base + s) as usize] = base + s1;
        self.partner[(base + s1) as usize] = base + s;
        self.partner[(base + e1) as usize] = d;
        self.partner[d as usize] = base + e1;
        self.partner[(base + e2) as usize] = p;
        self.partner[p as usize] = base + e2;
        self.n += 1;
        true
    }

    // =========================================================================
    // Reidemeister II
    // =========================================================================

    /// Test if dart `d0` begins an R2-removable bigon (face of degree 2 on left of `d0`).
    #[inline(always)]
    pub fn is_r2_removable(&self, d0: u8) -> bool {
        let p0 = self.partner[d0 as usize];
        let c1 = d0 >> 2;
        let c2 = p0 >> 2;
        if c1 == c2 {
            return false;
        }
        if (d0 & 1) != (p0 & 1) {
            return false;
        }
        let d1 = cw(p0);
        let p1 = self.partner[d1 as usize];
        p1 == ccw(d0)
    }

    /// Find all R2-removable bigon darts (one canonical dart per bigon: smaller crossing id).
    pub fn find_r2_removes(&self, out: &mut [u8; MAX_DARTS]) -> usize {
        let nd = self.num_darts();
        let mut count = 0;
        for d in 0..nd {
            let d0 = d as u8;
            let p0 = self.partner[d];
            if (d0 >> 2) < (p0 >> 2) && self.is_r2_removable(d0) {
                out[count] = d0;
                count += 1;
            }
        }
        count
    }

    /// Find first R2-removable bigon dart.
    #[inline]
    pub fn find_r2_remove_first(&self) -> Option<u8> {
        let nd = self.num_darts();
        for d in 0..nd {
            let d0 = d as u8;
            if self.is_r2_removable(d0) {
                return Some(d0);
            }
        }
        None
    }

    /// Apply R2 removal on bigon starting at `d0`.
    pub fn apply_r2_remove(&mut self, d0: u8) -> bool {
        if (d0 as usize) >= self.num_darts() || !self.is_r2_removable(d0) {
            return false;
        }
        let p0 = self.partner[d0 as usize];
        let d1 = cw(p0);
        let p1 = ccw(d0); // == partner[d1]
        let c1 = (d0 >> 2) as usize;
        let c2 = (p0 >> 2) as usize;
        if self.n == 2 {
            // 2-crossing unknot -> 0 crossings!
            self.n = 0;
            return true;
        }
        // The 4 external darts are:
        // Strand A: opp(d0) (at c1) and opp(p0) (at c2)
        // Strand B: opp(p1) (at c1) and opp(d1) (at c2)
        let a1 = opp(d0);
        let a2 = opp(p0);
        let b1 = opp(p1);
        let b2 = opp(d1);

        let pa1 = self.partner[a1 as usize];
        let pa2 = self.partner[a2 as usize];
        let pb1 = self.partner[b1 as usize];
        let pb2 = self.partner[b2 as usize];

        // Handle self-connections among the 4 external darts carefully!
        // Note: if pa1 == a2, strand A would become a closed unlinked component (impossible for a knot).
        // Possible valid connections among {a1,a2,b1,b2}:
        //   (a1, b1) -> splice (a2, b2) together;
        //   (a1, b2) -> splice (a2, b1) together; etc.
        // General union-like splice of pairs:
        // Replace pair (a1, a2) and (b1, b2) by contracting them!
        let mut ext = [pa1, pa2, pb1, pb2];
        // Map internal endpoints {a1,a2,b1,b2} -> partner across contracted strand:
        // a1 <-> a2, b1 <-> b2.
        let follow = |mut x: u8| -> u8 {
            for _ in 0..4 {
                if x == a1 {
                    x = self.partner[a2 as usize];
                } else if x == a2 {
                    x = self.partner[a1 as usize];
                } else if x == b1 {
                    x = self.partner[b2 as usize];
                } else if x == b2 {
                    x = self.partner[b1 as usize];
                } else {
                    return x;
                }
            }
            x
        };
        let ea1 = follow(pa1);
        let ea2 = follow(pa2);
        let eb1 = follow(pb1);
        let eb2 = follow(pb2);
        let _ = &mut ext;

        // Connect ea1 <-> ea2 if outside {c1, c2}
        let outside = |x: u8| {
            let cx = (x >> 2) as usize;
            cx != c1 && cx != c2
        };
        if outside(ea1) && outside(ea2) && ea1 != ea2 {
            self.partner[ea1 as usize] = ea2;
            self.partner[ea2 as usize] = ea1;
        }
        if outside(eb1) && outside(eb2) && eb1 != eb2 {
            self.partner[eb1 as usize] = eb2;
            self.partner[eb2 as usize] = eb1;
        }

        // Remove higher crossing index first so the lower index doesn't shift!
        let (hi, lo) = if c1 > c2 { (c1, c2) } else { (c2, c1) };
        self.swap_remove_crossing(hi);
        self.swap_remove_crossing(lo);
        true
    }

    /// Apply R2 addition: push edge `d1` across the face on its left over (`d1_over`) or under
    /// edge `d2` on the same face. Requires `n + 2 <= MAX_N`, `d1 != d2`, `partner[d1] != d2`,
    /// and `d1, d2` on the same left-face.
    pub fn apply_r2_add(&mut self, d1: u8, d2: u8, d1_over: bool) -> bool {
        let n = self.n as usize;
        if n + 2 > MAX_N || (d1 as usize) >= 4 * n || (d2 as usize) >= 4 * n {
            return false;
        }
        if d1 == d2 || self.partner[d1 as usize] == d2 {
            return false;
        }
        // Verify d2 is on the same face (left of d1)
        let mut cur = cw(self.partner[d1 as usize]);
        let mut found = false;
        for _ in 0..(4 * n) {
            if cur == d2 {
                found = true;
                break;
            }
            if cur == d1 {
                break;
            }
            cur = cw(self.partner[cur as usize]);
        }
        if !found {
            return false;
        }

        let a1 = d1;
        let b1 = self.partner[d1 as usize];
        let a2 = d2;
        let b2 = self.partner[d2 as usize];

        let ca = (4 * n) as u8;
        let cb = (4 * (n + 1)) as u8;
        // If d1_over == false: strand 1 is UNDER (slots 0,2), strand 2 is OVER (slots 1,3).
        // If d1_over == true:  strand 1 is OVER  (slots 1,3), strand 2 is UNDER (slots 0,2) -> shift +1 CCW.
        let sh: u8 = if d1_over { 1 } else { 0 };
        let sa = |s: u8| ca + ((s + sh) & 3);
        let sb = |s: u8| cb + ((s + sh) & 3);

        // Crossing cA: s=0 -> a1, s=1 -> cb(3), s=2 -> cb(2), s=3 -> b2
        // Crossing cB: s=0 -> b1, s=1 -> a2,    s=2 -> ca(2), s=3 -> ca(1)
        let link = |p: &mut [u8; MAX_DARTS], x: u8, y: u8| {
            p[x as usize] = y;
            p[y as usize] = x;
        };
        link(&mut self.partner, sa(0), a1);
        link(&mut self.partner, sa(3), b2);
        link(&mut self.partner, sb(0), b1);
        link(&mut self.partner, sb(1), a2);
        link(&mut self.partner, sa(1), sb(3));
        link(&mut self.partner, sa(2), sb(2));

        self.n += 2;
        true
    }

    // =========================================================================
    // Reidemeister III
    // =========================================================================

    /// Test if dart `d0` begins a valid R3 triangle (face of degree 3 on left of `d0`).
    #[inline]
    pub fn is_r3_valid(&self, d0: u8) -> bool {
        let p0 = self.partner[d0 as usize];
        let d1 = cw(p0);
        let p1 = self.partner[d1 as usize];
        let d2 = cw(p1);
        let p2 = self.partner[d2 as usize];
        if cw(p2) != d0 {
            return false;
        }
        let c0 = d0 >> 2;
        let c1 = p0 >> 2;
        let c2 = p1 >> 2;
        if c0 == c1 || c1 == c2 || c0 == c2 {
            return false;
        }
        // Valid R3 iff NOT alternating: at least one (hence exactly 2) edge has same parity at both ends.
        let s0 = (d0 & 1) == (p0 & 1);
        let s1 = (d1 & 1) == (p1 & 1);
        let s2 = (d2 & 1) == (p2 & 1);
        s0 || s1 || s2
    }

    /// Find all valid R3 triangle starts (one canonical dart per triangle: minimum crossing id).
    pub fn find_r3_moves(&self, out: &mut [u8; MAX_DARTS]) -> usize {
        let nd = self.num_darts();
        let mut count = 0;
        for d in 0..nd {
            let d0 = d as u8;
            let p0 = self.partner[d];
            let d1 = cw(p0);
            let p1 = self.partner[d1 as usize];
            let c0 = d0 >> 2;
            let c1 = p0 >> 2;
            let c2 = p1 >> 2;
            if c0 < c1 && c0 < c2 && self.is_r3_valid(d0) {
                out[count] = d0;
                count += 1;
            }
        }
        count
    }

    /// Apply R3 move on triangle beginning at `d0`. Preserves all crossing indices!
    pub fn apply_r3(&mut self, d0: u8) -> bool {
        if (d0 as usize) >= self.num_darts() || !self.is_r3_valid(d0) {
            return false;
        }
        let p0 = self.partner[d0 as usize];
        let d1 = cw(p0);
        let p1 = self.partner[d1 as usize];
        let d2 = cw(p1);
        let p2 = self.partner[d2 as usize];

        // Old external darts -> new slot destinations
        let old_ext = [opp(d0), opp(p0), opp(d1), opp(p1), opp(d2), opp(p2)];
        let new_ext = [p0, d0, p1, d1, p2, d2];

        // Snapshot external partners before mutating
        let mut ext_partner = [0u8; 6];
        for i in 0..6 {
            ext_partner[i] = self.partner[old_ext[i] as usize];
        }

        // Reconnect external edges, remapping any self-connections among the 6 external darts
        for i in 0..6 {
            let ep = ext_partner[i];
            let mut mapped = ep;
            for j in 0..6 {
                if ep == old_ext[j] {
                    mapped = new_ext[j];
                    break;
                }
            }
            let src = new_ext[i];
            self.partner[src as usize] = mapped;
            if mapped == ep {
                // Partner is outside the 6 external darts
                self.partner[ep as usize] = src;
            }
        }

        // New internal triangle edges: opp(d0)<->opp(p0), opp(d1)<->opp(p1), opp(d2)<->opp(p2)
        let link = |p: &mut [u8; MAX_DARTS], x: u8, y: u8| {
            p[x as usize] = y;
            p[y as usize] = x;
        };
        link(&mut self.partner, opp(d0), opp(p0));
        link(&mut self.partner, opp(d1), opp(p1));
        link(&mut self.partner, opp(d2), opp(p2));
        true
    }

    // =========================================================================
    // Flypes
    // =========================================================================

    /// Find flypes: crossing `c` with two adjacent darts `(s, (s+1)&3)` entering a proper 2-tangle
    /// `T` (subset of crossings not containing `c`, `1 <= |T| <= n - 2`, having exactly 4 boundary
    /// edges: 2 entering `c`, and 2 exiting to the outside).
    ///
    /// We detect 2-tangles quickly by checking pairs of faces bordering the same two regions
    /// adjacent to crossing `c`: any two external edges separating `T` from the rest of the diagram
    /// must lie on the two opposite faces flanking `c`'s tangle side!
    pub fn find_flypes(&self, out: &mut [(u8, u8, u64); 64]) -> usize {
        let n = self.n as usize;
        if n < 3 {
            return 0;
        }
        let (face, _) = self.compute_faces();
        let mut count = 0usize;

        for c in 0..n {
            for s in 0..4u8 {
                let d_a = (4 * c) as u8 + s; // top-entry dart into tangle
                let d_b = (4 * c) as u8 + ((s + 1) & 3); // bottom-entry dart into tangle
                // Face between d_a and d_b is inside the entry; the two flanking faces are:
                //   f_top = face on right of d_a = face[cw(d_a)]
                //   f_bot = face on left of d_b  = face[d_b]
                let f_top = face[cw(d_a) as usize];
                let f_bot = face[d_b as usize];
                if f_top == f_bot {
                    continue;
                }
                // Walk along the boundary of f_top starting from partner[d_a] and look for edges
                // whose opposite side is f_bot? No — a 2-tangle exit consists of TWO edges e_top, e_bot
                // bounding f_top and f_bot respectively, which share an intermediate face f_mid!
                // Even cleaner: BFS from `partner[d_a] >> 2` and `partner[d_b] >> 2`? No, a 2-tangle
                // has a unique 2-edge cut `(e_top, e_bot)` where `e_top` borders `f_top` and `f_mid`,
                // and `e_bot` borders `f_mid` and `f_bot`!
                // Enumerate all edges bordering `f_top` (not incident to `c`): record their opposite face `f_mid`.
                let mut top_edges: [(u8, u8); 64] = [(0, 0); 64]; // (dart with f_top on left, other_face)
                let mut n_top = 0usize;
                let mut cur = cw(d_a); // corner with face f_top on left
                for _ in 0..(4 * n) {
                    let p = self.partner[cur as usize];
                    if (cur >> 2) as usize != c && (p >> 2) as usize != c {
                        let opp_f = face[p as usize];
                        if opp_f != f_top && opp_f != f_bot && n_top < 64 {
                            top_edges[n_top] = (cur, opp_f);
                            n_top += 1;
                        }
                    }
                    cur = cw(p);
                    if cur == cw(d_a) {
                        break;
                    }
                }
                if n_top == 0 {
                    continue;
                }
                // Walk f_bot boundary for edges whose opposite face matches some `opp_f` in top_edges!
                cur = d_b;
                for _ in 0..(4 * n) {
                    let p = self.partner[cur as usize];
                    if (cur >> 2) as usize != c && (p >> 2) as usize != c {
                        let opp_f = face[p as usize];
                        for &(te, tf) in &top_edges[..n_top] {
                            if tf == opp_f {
                                // Candidate 4-edge cut: {d_a, d_b, te, cur}!
                                // Flood-fill from partner[d_a] without crossing {d_a, d_b, te, cur}
                                // to verify we get a proper connected 2-tangle!
                                if let Some(mask) = self.extract_flype_tangle(c as u8, d_a, d_b, te, cur) {
                                    // Deduplicate (c, mask)
                                    let dup = out[..count]
                                        .iter()
                                        .any(|&(oc, _, om)| oc == c as u8 && om == mask);
                                    if !dup && count < out.len() {
                                        out[count] = (c as u8, s, mask);
                                        count += 1;
                                    }
                                }
                            }
                        }
                    }
                    cur = cw(p);
                    if cur == d_b {
                        break;
                    }
                }
            }
        }
        count
    }

    /// Verify 4-edge cut `{d_a, d_b, e_top, e_bot}` isolates a proper connected 2-tangle `T`
    /// containing `partner[d_a] >> 2` and `partner[d_b] >> 2`, and not containing `c`.
    fn extract_flype_tangle(&self, c: u8, d_a: u8, d_b: u8, e_top: u8, e_bot: u8) -> Option<u64> {
        let p_a = self.partner[d_a as usize];
        let p_b = self.partner[d_b as usize];
        let c_start = p_a >> 2;
        if c_start == c || (p_b >> 2) == c {
            return None;
        }
        // Cut darts (both ends of each of the 4 cut edges)
        let cut = [
            d_a,
            p_a,
            d_b,
            p_b,
            e_top,
            self.partner[e_top as usize],
            e_bot,
            self.partner[e_bot as usize],
        ];
        let is_cut = |d: u8| cut.contains(&d);

        let mut mask = 1u64 << c_start;
        let mut stack = [0u8; MAX_N];
        let mut sp = 1usize;
        stack[0] = c_start;

        while sp > 0 {
            sp -= 1;
            let u = stack[sp];
            for s in 0..4u8 {
                let d = (u << 2) | s;
                if is_cut(d) {
                    continue;
                }
                let v = self.partner[d as usize] >> 2;
                if v == c {
                    return None; // leaked back to c!
                }
                if (mask & (1u64 << v)) == 0 {
                    mask |= 1u64 << v;
                    stack[sp] = v;
                    sp += 1;
                }
            }
        }
        let t_size = mask.count_ones() as usize;
        if t_size < 1 || t_size > (self.n as usize).saturating_sub(2) {
            return None;
        }
        if (mask & (1u64 << (p_b >> 2))) == 0 {
            return None;
        }
        // Verify exact boundary of `mask` is 4 darts: {p_a, p_b, one end of e_top, one end of e_bot}
        let mut bnd = 0usize;
        for u in 0..(self.n as usize) {
            if (mask & (1u64 << u)) == 0 {
                continue;
            }
            for s in 0..4u8 {
                let d = ((u as u8) << 2) | s;
                let v = self.partner[d as usize] >> 2;
                if (mask & (1u64 << v)) == 0 {
                    bnd += 1;
                }
            }
        }
        if bnd != 4 {
            return None;
        }
        Some(mask)
    }

    /// Apply a flype of crossing `c` (with adjacent tangle-entry darts `enter_slot` and
    /// `(enter_slot+1)&3`) across the 2-tangle `tangle_mask`.
    ///
    /// Geometrically:
    /// 1. Every crossing inside `tangle_mask` is rotated 180 degrees around the horizontal axis
    ///    (top <-> bottom reflection in the plane = reversing cyclic order CCW -> CW AND flipping
    ///    over <-> under? WAIT: a 3D half-turn around the horizontal axis reverses the cyclic
    ///    orientation in the plane (CCW -> CW) AND preserves which strand is OVER and which is UNDER!).
    ///    YES! Think about a physical tangle in 3D rotated by 180 degrees around the horizontal axis:
    ///    - The top strand goes to the bottom, the bottom strand goes to the top.
    ///    - An over-strand (closer to viewer, +z) goes to -z (FURTHER from viewer -> BECOMES UNDER!!).
    ///    WAIT A SECOND!! CHECK THAT IN 3D!!
    ///    Hold your hands in front of you: right hand ABOVE left hand (crossing).
    ///    Rotate your whole tangle 180 degrees around the horizontal x-axis:
    ///    - $(x, y, z) \mapsto (x, -y, -z)$!
    ///    - $y \mapsto -y$ reverses planar orientation (CCW <-> CW)!
    ///    - $z \mapsto -z$ swaps OVER (+z) <-> UNDER (-z)!
    ///    Let's check PD slots `[0, 1, 2, 3]` (CCW, `{0,2}`=under, `{1,3}`=over) under $(x, y, z) \mapsto (x, -y, -z)$:
    ///    - Reversing cyclic order maps CCW `(0, 1, 2, 3)` to CW `(0, 3, 2, 1)` (preserving parity `{0,2}` vs `{1,3}`!).
    ///    - Swapping over <-> under shifts by 1: `(0, 3, 2, 1)` -> **`(1, 0, 3, 2)`** (i.e. `slot -> slot ^ 1`)!!
    ///    CHECK THAT!
    ///    `0 -> 1` (under -> over), `1 -> 0` (over -> under), `2 -> 3` (under -> over), `3 -> 2` (over -> under)!
    ///    Check cyclic order of `[1, 0, 3, 2]`: going `0->1->2->3` in old CCW goes `1->0->3->2` which is **CW**!
    ///    AND check crossing sign (writhe): reversing planar orientation negates writhe, swapping over/under negates writhe AGAIN -> **WRITHE IS PRESERVED!!** (As it MUST be, since a 3D rotation is orientation-preserving in $\mathbb{R}^3$!)
    ///    OH!! `slot -> slot ^ 1` FOR EVERY CROSSING IN `tangle_mask`!!
    /// 2. Crossing `c` moves from the left of `T` to the right of `T`, detaching from `(p_a, p_b)` and
    ///    attaching to the two outside exit stubs `(o_top, o_bot)`, while `c`'s former outside stubs
    ///    `(ext_a, ext_b)` attach to the rotated tangle entries `(p_a^1, p_b^1)` (swapping top/bottom)!
    pub fn apply_flype(&mut self, c: u8, enter_slot: u8, tangle_mask: u64) -> bool {
        let n = self.n as usize;
        if (c as usize) >= n || enter_slot >= 4 || (tangle_mask & (1u64 << c)) != 0 {
            return false;
        }
        let d_a = (c << 2) | enter_slot;
        let d_b = (c << 2) | ((enter_slot + 1) & 3);
        let p_a = self.partner[d_a as usize];
        let p_b = self.partner[d_b as usize];
        if (tangle_mask & (1u64 << (p_a >> 2))) == 0 || (tangle_mask & (1u64 << (p_b >> 2))) == 0 {
            return false;
        }
        // Find the exact 2 other boundary darts of `tangle_mask` (exiting to outside != c).
        let mut exit_in = [0u8; 2];
        let mut exit_out = [0u8; 2];
        let mut ne = 0usize;
        for u in 0..n {
            if (tangle_mask & (1u64 << u)) == 0 {
                continue;
            }
            for s in 0..4u8 {
                let d = ((u as u8) << 2) | s;
                if d == p_a || d == p_b {
                    continue;
                }
                let p = self.partner[d as usize];
                if (tangle_mask & (1u64 << (p >> 2))) == 0 {
                    if ne >= 2 {
                        return false;
                    }
                    exit_in[ne] = d;
                    exit_out[ne] = p;
                    ne += 1;
                }
            }
        }
        if ne != 2 {
            return false;
        }

        // Determine which exit edge is on the `f_top` side (same face as cw(d_a)) and which is on `f_bot` (same face as d_b)!
        let (face, _) = self.compute_faces();
        let f_top = face[cw(d_a) as usize];
        let f_bot = face[d_b as usize];
        // For an exit dart `x` (leaving tangle to `y = partner[x]`):
        // The two faces bordering edge `(x, y)` are `face[x]` and `face[y]`.
        let borders = |x: u8, y: u8, f: u8| face[x as usize] == f || face[y as usize] == f;
        let (q_top, _out_top, q_bot, _out_bot) =
            if borders(exit_in[0], exit_out[0], f_top) && borders(exit_in[1], exit_out[1], f_bot) {
                (exit_in[0], exit_out[0], exit_in[1], exit_out[1])
            } else if borders(exit_in[1], exit_out[1], f_top)
                && borders(exit_in[0], exit_out[0], f_bot)
            {
                (exit_in[1], exit_out[1], exit_in[0], exit_out[0])
            } else {
                return false;
            };

        // Snapshot crossing c's outside darts:
        // Around c CCW: d_a (NE into T), d_b (SE into T? wait: d_b = ccw(d_a)!
        // Wait: draw c on the LEFT of T!
        // Looking at c: T is to the RIGHT of c.
        // The two darts of c entering T are SE (bottom-right) and NE (top-right).
        // Going CCW around c: SE -> NE -> NW -> SW!
        // So `d_a` = SE (bottom-right), `d_b = ccw(d_a)` = NE (top-right)!
        // Let's double-check faces!
        //   - Face on right of d_a = `face[cw(d_a)]` = South (BOTTOM) face!
        //   - Face on left of d_b = `face[d_b]` = North (TOP) face!
        // So `f_top` (face[cw(d_a)]) is actually the `d_a` flank, and `f_bot` (face[d_b]) is the `d_b` flank!
        // The two outside darts of c are:
        //   - `ext_a = opp(d_b)` (on the `d_a` flank: SW!) -> opposite of `d_b`!
        //   - `ext_b = opp(d_a)` (on the `d_b` flank: NW!) -> opposite of `d_a`!
        // WAIT: verify! CCW order around c is: d_a (SE), d_b (NE), opp(d_a) (NW), opp(d_b) (SW)!
        //   - Between d_b (NE) and opp(d_a) (NW) is `face[d_b]` = `f_bot` (North)!
        //   - Between opp(d_b) (SW) and d_a (SE) is `face[cw(d_a)]` = `f_top` (South)!
        // YES!!
        //   - `d_a` and `opp(d_b)` are on the `f_top` flank (South)!
        //   - `d_b` and `opp(d_a)` are on the `f_bot` flank (North)!
        //
        // Now perform the 3D flype:
        // 1. Inside T, every crossing's darts map `d -> d ^ 1` (180-deg flip around horizontal axis:
        //    swaps South flank <-> North flank inside T!).
        //    So `p_a^1` is now on the NORTH (`f_bot`) flank, and `p_b^1` is on the SOUTH (`f_top`) flank!
        //    And `q_top^1` is now on the NORTH (`f_bot`) flank, and `q_bot^1` is on the SOUTH (`f_top`) flank!
        // 2. Left side of T (no longer has crossing c!):
        //    - Former North outside stub `partner[opp(d_a)]` connects straight to `p_a^1` (North)!
        //    - Former South outside stub `partner[opp(d_b)]` connects straight to `p_b^1` (South)!
        //    (Notice the two strands entering T crossed at c before, and now the flip of T untwisted
        //    the left side so `opp(d_a)` connects to `p_a^1` and `opp(d_b)` connects to `p_b^1` —
        //    Wait: before, `opp(d_a)` went straight across c to `d_a -> p_a`, and `opp(d_b)` went
        //    straight across c to `d_b -> p_b`! After moving c to the right, `opp(d_a)` STILL
        //    connects to `p_a` (now at `p_a^1` on North!), and `opp(d_b)` STILL connects to `p_b`
        //    (now at `p_b^1` on South!) — ZERO crossing on the left!)
        // 3. Right side of T (NOW has crossing c!):
        //    Crossing c slides around to the right of T (no rotation of c needed — wait: check!).
        //    At c on the right of T:
        //    - `opp(d_a)` (NW) connects to `q_top^1` (North exit of flipped T)!
        //    - `opp(d_b)` (SW) connects to `q_bot^1` (South exit of flipped T)!
        //    - `d_a` (SE) connects to `out_top` (South outside exit on `f_top` flank)!
        //    - `d_b` (NE) connects to `out_bot` (North outside exit on `f_bot` flank)!
        //    WAIT A SECOND! Check strand continuity + over/under at c!
        //    In the diagram before flype:
        //      - `d_a` (SE) was on the SAME strand as `opp(d_a)` (NW).
        //      - `d_b` (NE) was on the SAME strand as `opp(d_b)` (SW).
        //    After flype, crossing c is on the right:
        //      - `q_top^1` (North exit of flipped T) enters c at NW (`opp(d_a)`), crosses straight to SE (`d_a`) -> `out_top` (South outside)!
        //      - `q_bot^1` (South exit of flipped T) enters c at SW (`opp(d_b)`), crosses straight to NE (`d_b`) -> `out_bot` (North outside)!
        //    Check over/under! Before: strand from NW (`opp(d_a)`) to SE (`d_a`) had parity `d_a & 1`.
        //    After: strand from NW (`q_top^1`) to SE (`out_top`) STILL has parity `d_a & 1`!
        //    CHECK! Suppose T is a single positive twist crossing: flyping c across T preserves the knot!

        // Save snapshot before mutating (safe if outside stubs connect to each other!)
        let old = self.partner;

        // 1. Flip all internal edges of T: for every u in T, new_partner[d ^ 1] = old[d] ^ 1 (for internal edges)
        for u in 0..n {
            if (tangle_mask & (1u64 << u)) == 0 {
                continue;
            }
            for s in 0..4u8 {
                let d = ((u as u8) << 2) | s;
                let p = old[d as usize];
                if (tangle_mask & (1u64 << (p >> 2))) != 0 {
                    self.partner[(d ^ 1) as usize] = p ^ 1;
                }
            }
        }

        // 2. Rewire the 4 boundary connections (handling outside self-connections among
        //    `old_ext = [opp(d_a), opp(d_b), out_top, out_bot]`? Wait: `out_top` and `out_bot`
        //    are ALREADY external darts pointing INTO T (`old[out_top] == q_top`, `old[out_bot] == q_bot`).
        //    What if `old[opp(d_a)] == out_bot` (an outside edge directly from c to the exit of T)?!)
        let ext_n = opp(d_a); // old NW of c
        let ext_s = opp(d_b); // old SW of c
        // The 4 outside-facing ports before flype were:
        //   ext_n (connected to old[ext_n])  -> after flype, that outside wire connects to p_a ^ 1
        //   ext_s (connected to old[ext_s])  -> after flype, that outside wire connects to p_b ^ 1
        //   q_top (connected to out_top)     -> after flype, that outside wire connects to d_a
        //   q_bot (connected to out_bot)     -> after flype, that outside wire connects to d_b
        let old_port = [ext_n, ext_s, q_top, q_bot];
        let new_port = [p_a ^ 1, p_b ^ 1, d_a, d_b];

        for i in 0..4 {
            let wire = old[old_port[i] as usize];
            let mut target = wire;
            for j in 0..4 {
                if wire == old_port[j] {
                    target = new_port[j];
                    break;
                }
            }
            let src = new_port[i];
            self.partner[src as usize] = target;
            if target == wire {
                self.partner[wire as usize] = src;
            }
        }

        // 3. Connect crossing c's NW/SW (`opp(d_a)`, `opp(d_b)`) to flipped T's exits (`q_top^1`, `q_bot^1`)!
        self.partner[opp(d_a) as usize] = q_top ^ 1;
        self.partner[(q_top ^ 1) as usize] = opp(d_a);
        self.partner[opp(d_b) as usize] = q_bot ^ 1;
        self.partner[(q_bot ^ 1) as usize] = opp(d_b);

        true
    }

    // =========================================================================
    // Canonical 64-bit Diagram Hash (orientation & relabeling invariant)
    // =========================================================================

    /// Compute a fast, relabeling-invariant 64-bit canonical hash of the planar diagram.
    /// Traces the planar map via BFS from the lexicographically minimal starting dart
    /// (Wait: for speed we compute a deterministic 64-bit hash from EACH of the `4n` starting
    /// darts — or even faster, only the `2n` under-in darts — and take the minimum hash!).
    /// Taking `min` over all `4n` root darts is 100% invariant to crossing relabeling AND
    /// preserves planar orientation & over/under!
    /// Even better: on `n <= 40`, we can compute a 2-round Weisfeiler-Leman / local-signature
    /// filter to pick only the tied-minimum starting darts (typically 1–2 darts!) and run the
    /// exact canonical BFS code on just those 1–2 darts -> ~300 ns instead of 10 us!
    pub fn canonical_hash(&self) -> u64 {
        let n = self.n as usize;
        if n == 0 {
            return 0x517CC1B727220A95;
        }
        let nd = 4 * n;
        let (face, _) = self.compute_faces();
        // Compute face degree for each face
        let mut fdeg = [0u8; MAX_N + 4];
        for d in 0..nd {
            fdeg[face[d] as usize] += 1;
        }
        // Score each dart by local invariant: (parity, fdeg[d], fdeg[ccw], fdeg[opp], fdeg[cw], partner_parity, fdeg[partner])
        let mut best_score = u64::MAX;
        let mut cands = [0u8; MAX_DARTS];
        let mut nc = 0usize;
        for d in 0..nd {
            let d8 = d as u8;
            let p = self.partner[d];
            let s: u64 = ((d8 & 1) as u64) << 56
                | ((p & 1) as u64) << 55
                | (fdeg[face[d] as usize] as u64) << 40
                | (fdeg[face[ccw(d8) as usize] as usize] as u64) << 32
                | (fdeg[face[opp(d8) as usize] as usize] as u64) << 24
                | (fdeg[face[cw(d8) as usize] as usize] as u64) << 16
                | (fdeg[face[p as usize] as usize] as u64) << 8
                | (fdeg[face[cw(p) as usize] as usize] as u64);
            if s < best_score {
                best_score = s;
                cands[0] = d8;
                nc = 1;
            } else if s == best_score {
                cands[nc] = d8;
                nc += 1;
            }
        }

        let mut best_hash = u64::MAX;
        for &start in &cands[..nc] {
            let h = self.bfs_hash_from(start);
            if h < best_hash {
                best_hash = h;
            }
        }
        best_hash
    }

    #[inline]
    fn bfs_hash_from(&self, start: u8) -> u64 {
        let n = self.n as usize;
        let mut v_id = [u8::MAX; MAX_N];
        let mut v_rot = [0u8; MAX_N];
        let mut order = [0u8; MAX_N];
        let mut head = 0usize;
        let c0 = start >> 2;
        v_id[c0 as usize] = 0;
        v_rot[c0 as usize] = start & 3;
        order[0] = c0;
        let mut tail = 1usize;

        let mut h: u64 = 0x9E3779B97F4A7C15 ^ (n as u64) ^ (((start & 1) as u64) << 63);
        while head < tail {
            let u = order[head];
            head += 1;
            let rot = v_rot[u as usize];
            for k in 0..4u8 {
                let d = (u << 2) | ((rot + k) & 3);
                let p = self.partner[d as usize];
                let v = p >> 2;
                let ps = p & 3;
                if v_id[v as usize] == u8::MAX {
                    v_id[v as usize] = tail as u8;
                    v_rot[v as usize] = ps;
                    order[tail] = v;
                    tail += 1;
                }
                let rel_slot = (ps.wrapping_sub(v_rot[v as usize])) & 3;
                let token = ((v_id[v as usize] as u64) << 4)
                    | ((rel_slot as u64) << 2)
                    | (((d & 1) as u64) << 1)
                    | ((p & 1) as u64);
                h = h.wrapping_mul(0xBF58476D1CE4E5B9).wrapping_add(token ^ 0x94D049BB133111EB);
                h ^= h >> 29;
            }
        }
        h ^ (h >> 33)
    }

    // =========================================================================
    // Greedy Reduction & R3-Unlocking Reduction (with full move logging!)
    // =========================================================================

    /// Fast monotone R1- and R2- reduction (no logging, for ultra-fast screening triage).
    #[inline]
    pub fn monotone_reduce_fast(&mut self) {
        loop {
            if let Some(d) = self.find_r1_remove() {
                self.apply_r1_remove(d);
                continue;
            }
            if let Some(d) = self.find_r2_remove_first() {
                self.apply_r2_remove(d);
                continue;
            }
            break;
        }
    }

    /// Monotone R1- and R2- reduction with full move log.
    pub fn monotone_reduce_logged(&mut self, log: &mut Vec<Move>) {
        loop {
            if let Some(d) = self.find_r1_remove() {
                self.apply_r1_remove(d);
                log.push(Move::R1Remove { d });
                continue;
            }
            if let Some(d) = self.find_r2_remove_first() {
                self.apply_r2_remove(d);
                log.push(Move::R2Remove { d0: d });
                continue;
            }
            break;
        }
    }

    /// Strong greedy reduction: R1-/R2- plus R3 moves (and 2-step R3 lookahead + random R3/flype
    /// plateau walks) to untangle hard unknots and reduce to minimal crossings!
    pub fn greedy_reduce_logged(&mut self, log: &mut Vec<Move>, max_plateau: usize, seed: u64) {
        self.monotone_reduce_logged(log);
        if self.n == 0 {
            return;
        }
        let mut r3s = [0u8; MAX_DARTS];
        let mut rng = Rng::from_seed(seed ^ 0xCAFEBABE);
        let mut plateau = 0usize;

        while self.n > 0 && plateau < max_plateau {
            // Try a strictly shrinking Pass Move FIRST (can break R1/R2/R3-stuck hard unknots!)
            if let Some((d_start, len, path)) = self.find_pass_move(&mut rng, true, 0, self.n as usize) {
                if self.apply_pass(d_start, len, &path) {
                    log.push(Move::Pass { d_start, len, path_darts: path });
                    self.monotone_reduce_logged(log);
                    plateau = 0;
                    continue;
                }
            }
            let nr3 = self.find_r3_moves(&mut r3s);
            if nr3 == 0 {
                // Try a flype to break symmetry / expose R3 or R2
                let mut flypes = [(0u8, 0u8, 0u64); 64];
                let nf = self.find_flypes(&mut flypes);
                if nf == 0 {
                    break;
                }
                let (c, s, mask) = flypes[rng.gen_range(nf)];
                if self.apply_flype(c, s, mask) {
                    log.push(Move::Flype {
                        c,
                        enter_slot: s,
                        tangle_mask: mask,
                    });
                    let before = self.n;
                    self.monotone_reduce_logged(log);
                    if self.n < before {
                        plateau = 0;
                    } else {
                        plateau += 1;
                    }
                } else {
                    break;
                }
                continue;
            }
            // Check if any single R3 immediately unlocks an R1 or R2!
            let mut best_d: Option<u8> = None;
            for &d0 in &r3s[..nr3] {
                let mut probe = *self;
                probe.apply_r3(d0);
                if probe.find_r1_remove().is_some() || probe.find_r2_remove_first().is_some() {
                    best_d = Some(d0);
                    break;
                }
            }
            if let Some(d0) = best_d {
                self.apply_r3(d0);
                log.push(Move::R3 { d0 });
                self.monotone_reduce_logged(log);
                plateau = 0;
            } else {
                // Random R3 step on the plateau
                let d0 = r3s[rng.gen_range(nr3)];
                self.apply_r3(d0);
                log.push(Move::R3 { d0 });
                let before = self.n;
                self.monotone_reduce_logged(log);
                if self.n < before {
                    plateau = 0;
                } else {
                    plateau += 1;
                }
            }
        }
    }

    /// Pick a random R2 addition move (two distinct edges on the same face) without allocating.
    pub fn random_r2_add(&self, rng: &mut Rng) -> Option<(u8, u8, bool)> {
        let n = self.n as usize;
        if n + 2 > MAX_N || n == 0 {
            return None;
        }
        let nd = 4 * n;
        for _ in 0..12 {
            let d1 = rng.gen_range(nd) as u8;
            // Walk the face on the left of d1 and collect its darts
            let mut face_darts = [0u8; MAX_DARTS];
            let mut len = 0usize;
            let mut cur = d1;
            let p1 = self.partner[d1 as usize];
            loop {
                if cur != d1 && cur != p1 {
                    face_darts[len] = cur;
                    len += 1;
                }
                cur = cw(self.partner[cur as usize]);
                if cur == d1 || len >= nd {
                    break;
                }
            }
            if len > 0 {
                let d2 = face_darts[rng.gen_range(len)];
                let d1_over = (rng.next_u64() & 1) != 0;
                return Some((d1, d2, d1_over));
            }
        }
        None
    }

    // =========================================================================
    // Over/Under Bridge Pass Moves (Barrier-Jumping & Strong Reduction!)
    // =========================================================================

    /// Apply a general Over- or Under-bridge Pass Move:
    /// 1. Starting at dart `d_start` (parity `bp = d_start & 1`), trace `len` distinct crossings
    ///    all having parity `bp` along the strand.
    /// 2. Temporarily erase those `len` crossings (splicing transverse strands straight through,
    ///    and marking the bridge endpoints `ext_start`, `ext_end` with sentinels 254/255).
    /// 3. Verify `path_darts` is a valid simple face-to-face dual path from `face(ext_start)` to
    ///    `face(ext_end)` crossing distinct surviving edges (indices refer to the post-erasure
    ///    crossing indices after removing the bridge crossings in descending order!).
    /// 4. Re-insert `path_darts.len()` new crossings with the bridge maintaining parity `bp`!
    pub fn apply_pass(&mut self, d_start: u8, len: u8, path_darts: &[u8]) -> bool {
        let n = self.n as usize;
        let len_u = len as usize;
        if len_u == 0 || len_u > n || (d_start as usize) >= 4 * n {
            return false;
        }
        let new_n = n - len_u + path_darts.len();
        if new_n > MAX_N {
            return false;
        }
        let bp = d_start & 1;

        // 1. Collect the `len` consecutive bridge crossings & verify no self-intersection
        let mut bridge_cs = [0u8; MAX_N];
        let mut bridge_in_dart = [0u8; MAX_N];
        let mut bridge_mask = 0u64;
        let mut cur = d_start;
        for i in 0..len_u {
            if (cur & 1) != bp {
                return false;
            }
            let c = cur >> 2;
            if (bridge_mask & (1u64 << c)) != 0 {
                return false; // self-intersecting bridge
            }
            bridge_mask |= 1u64 << c;
            bridge_cs[i] = c;
            bridge_in_dart[i] = cur;
            cur = self.partner[opp(cur) as usize];
        }
        let ext_start = self.partner[d_start as usize];
        let ext_end = cur;
        if (bridge_mask & (1u64 << (ext_start >> 2))) != 0
            || (bridge_mask & (1u64 << (ext_end >> 2))) != 0
        {
            // Entire knot is just this bridge (unknot!), handle only if len == n -> 0 crossings
            if len_u == n && path_darts.is_empty() {
                self.n = 0;
                return true;
            }
            return false;
        }

        // Work on a scratch copy so failure leaves `self` untouched!
        let mut tmp = *self;

        // 2. Splice transverse strands through each bridge crossing, and mark endpoints with 254/255
        tmp.partner[ext_start as usize] = 254;
        tmp.partner[ext_end as usize] = 255;

        // Build transverse-splice map cleanly (handling chains of bridge crossings if transverse
        // strands jump from one bridge crossing directly to another!)
        for i in 0..len_u {
            let d_in = bridge_in_dart[i];
            let t1 = ccw(d_in);
            let t2 = cw(d_in);
            let p1 = tmp.partner[t1 as usize];
            let p2 = tmp.partner[t2 as usize];
            if p1 == t2 {
                // Transverse loop directly on this crossing: erasing bridge leaves an unlinked component!
                return false;
            }
            if p1 < 254 {
                tmp.partner[p1 as usize] = p2;
            }
            if p2 < 254 {
                tmp.partner[p2 as usize] = p1;
            }
        }

        // Remove bridge crossings in DESCENDING index order so indices stay deterministic!
        let mut sorted_cs = [0u8; MAX_N];
        sorted_cs[..len_u].copy_from_slice(&bridge_cs[..len_u]);
        sorted_cs[..len_u].sort_unstable_by(|a, b| b.cmp(a));

        let mut cur_ext_start = ext_start;
        let mut cur_ext_end = ext_end;
        for &rc in &sorted_cs[..len_u] {
            let last = (tmp.n as usize) - 1;
            let c = rc as usize;
            if c != last {
                let src = 4 * last;
                let dst = 4 * c;
                for s in 0..4 {
                    let p = tmp.partner[src + s];
                    let new_p = if p < 254 && (p >> 2) as usize == last {
                        (dst as u8) | (p & 3)
                    } else {
                        p
                    };
                    tmp.partner[dst + s] = new_p;
                    if new_p < 254 && (new_p >> 2) as usize != c {
                        tmp.partner[new_p as usize] = (dst + s) as u8;
                    }
                }
                if (cur_ext_start >> 2) as usize == last {
                    cur_ext_start = (dst as u8) | (cur_ext_start & 3);
                }
                if (cur_ext_end >> 2) as usize == last {
                    cur_ext_end = (dst as u8) | (cur_ext_end & 3);
                }
            }
            tmp.n -= 1;
        }

        // 3. Compute faces of `tmp` (with sentinels 254/255 at cur_ext_start / cur_ext_end)
        let rem_nd = (tmp.n as usize) * 4;
        let mut face = [u8::MAX; MAX_DARTS];
        let mut nf = 0usize;
        for start in 0..rem_nd {
            if face[start] != u8::MAX {
                continue;
            }
            let mut d = start as u8;
            while face[d as usize] == u8::MAX {
                face[d as usize] = nf as u8;
                let p = tmp.partner[d as usize];
                d = if p >= 254 { cw(d) } else { cw(p) };
            }
            nf += 1;
        }

        // Note: face at sentinel dart `x` is the face containing corner `x` (left of `x` = between `x` and `ccw(x)`)
        // AND corner `cw(x)` (which merged with corner `x` when the bridge edge was erased!).
        let f_start = face[cur_ext_start as usize];
        let f_end = face[cur_ext_end as usize];

        // Verify `path_darts` walks face-to-face from `f_start` to `f_end` without repeating edges or faces!
        let mut cur_f = f_start;
        let mut visited_f = [false; MAX_N + 8];
        if (cur_f as usize) < visited_f.len() {
            visited_f[cur_f as usize] = true;
        }
        for &ed in path_darts {
            if (ed as usize) >= rem_nd {
                return false;
            }
            let ep = tmp.partner[ed as usize];
            if ep >= 254 {
                return false;
            }
            if face[ed as usize] != cur_f {
                return false;
            }
            let next_f = face[ep as usize];
            if (next_f as usize) >= visited_f.len() || visited_f[next_f as usize] {
                return false;
            }
            visited_f[next_f as usize] = true;
            cur_f = next_f;
        }
        if cur_f != f_end {
            return false;
        }

        // 4. Re-insert `path_darts.len()` new crossings along the dual path!
        // Walking across `(ed -> ep)` from its LEFT face to its RIGHT face:
        //   CCW around new crossing starting at North (bridge incoming):
        //     0: North (bridge incoming), 1: West (ed), 2: South (bridge outgoing), 3: East (ep)
        //   Shift by `bp` so bridge has parity `bp` (`0` = under, `1` = over)!
        let mut prev_dart = cur_ext_start;
        for &ed in path_darts {
            let ep = tmp.partner[ed as usize];
            let nc = tmp.n;
            tmp.n += 1;
            let base = nc << 2;
            let slot_in = base + bp;
            let slot_ed = base + ((1 + bp) & 3);
            let slot_out = base + ((2 + bp) & 3);
            let slot_ep = base + ((3 + bp) & 3);

            tmp.partner[prev_dart as usize] = slot_in;
            tmp.partner[slot_in as usize] = prev_dart;

            tmp.partner[ed as usize] = slot_ed;
            tmp.partner[slot_ed as usize] = ed;

            tmp.partner[ep as usize] = slot_ep;
            tmp.partner[slot_ep as usize] = ep;

            prev_dart = slot_out;
        }
        tmp.partner[prev_dart as usize] = cur_ext_end;
        tmp.partner[cur_ext_end as usize] = prev_dart;

        if !tmp.is_valid_knot() {
            return false;
        }
        *self = tmp;
        true
    }

    /// Mirror image of diagram (flips every crossing over <-> under while keeping planar embedding).
    pub fn mirrored(&self) -> Self {
        let mut out = *self;
        for c in 0..(self.n as usize) {
            out.flip_crossing(c);
        }
        out
    }

    /// Turn-over (reflect in plane: reverses cyclic order around every crossing AND flips over/under
    /// -> slot `s -> s ^ 1`, preserving the 3D knot type!).
    pub fn turned_over(&self) -> Self {
        let mut out = *self;
        let nd = self.num_darts();
        for d in 0..nd {
            out.partner[d ^ 1] = self.partner[d] ^ 1;
        }
        out
    }

    /// Find a pass move on `self` (either strictly shrinking if `only_shrink == true`,
    /// or a barrier-jumping random simple dual-path rerouting with `new_len <= old_len + max_extra`
    /// and `new_n <= max_n`).
    pub fn find_pass_move(
        &self,
        rng: &mut Rng,
        only_shrink: bool,
        max_extra: usize,
        max_n: usize,
    ) -> Option<(u8, u8, Vec<u8>)> {
        let n = self.n as usize;
        if n < 3 {
            return None;
        }
        // Collect all maximal over/under bridges of length >= 2 (or >= 1 when exploring!)
        let min_len = if only_shrink { 2 } else { 2 };
        let mut bridges: [(u8, u8); 64] = [(0, 0); 64];
        let mut nb = 0usize;
        let nd = 4 * n;
        for d in 0..nd {
            let d8 = d as u8;
            let bp = d8 & 1;
            // Start of a maximal bridge iff previous crossing on this strand had OPPOSITE parity!
            let prev = self.partner[d];
            if (prev & 1) == bp {
                continue;
            }
            let mut cur = d8;
            let mut mask = 0u64;
            let mut len = 0usize;
            while (cur & 1) == bp {
                let c = cur >> 2;
                if (mask & (1u64 << c)) != 0 {
                    break;
                }
                mask |= 1u64 << c;
                len += 1;
                cur = self.partner[opp(cur) as usize];
            }
            if len >= min_len && len < n && nb < 64 {
                bridges[nb] = (d8, len as u8);
                nb += 1;
            }
        }
        if nb == 0 {
            return None;
        }

        // Order bridges: try all if `only_shrink`, or try 3 random bridges if exploring
        let tries = if only_shrink { nb } else { nb.min(4) };
        let start_off = rng.gen_range(nb);
        for t in 0..tries {
            let (d_start, len) = bridges[(start_off + t) % nb];
            let len_u = len as usize;
            let bp = d_start & 1;

            // Build erased diagram `tmp` to run fast BFS in its face-dual graph!
            let mut tmp = *self;
            let mut bridge_cs = [0u8; MAX_N];
            let mut bridge_in_dart = [0u8; MAX_N];
            let mut bridge_mask = 0u64;
            let mut cur = d_start;
            let mut ok = true;
            for i in 0..len_u {
                let c = cur >> 2;
                if (cur & 1) != bp || (bridge_mask & (1u64 << c)) != 0 {
                    ok = false;
                    break;
                }
                bridge_mask |= 1u64 << c;
                bridge_cs[i] = c;
                bridge_in_dart[i] = cur;
                cur = tmp.partner[opp(cur) as usize];
            }
            if !ok {
                continue;
            }
            let ext_start = tmp.partner[d_start as usize];
            let ext_end = cur;
            if (bridge_mask & (1u64 << (ext_start >> 2))) != 0
                || (bridge_mask & (1u64 << (ext_end >> 2))) != 0
            {
                continue;
            }
            tmp.partner[ext_start as usize] = 254;
            tmp.partner[ext_end as usize] = 255;
            for i in 0..len_u {
                let d_in = bridge_in_dart[i];
                let t1 = ccw(d_in);
                let t2 = cw(d_in);
                let p1 = tmp.partner[t1 as usize];
                let p2 = tmp.partner[t2 as usize];
                if p1 == t2 {
                    ok = false;
                    break;
                }
                if p1 < 254 { tmp.partner[p1 as usize] = p2; }
                if p2 < 254 { tmp.partner[p2 as usize] = p1; }
            }
            if !ok {
                continue;
            }
            bridge_cs[..len_u].sort_unstable_by(|a, b| b.cmp(a));
            let mut cur_ext_start = ext_start;
            let mut cur_ext_end = ext_end;
            for &rc in &bridge_cs[..len_u] {
                let last = (tmp.n as usize) - 1;
                let c = rc as usize;
                if c != last {
                    let src = 4 * last;
                    let dst = 4 * c;
                    for s in 0..4 {
                        let p = tmp.partner[src + s];
                        let new_p = if p < 254 && (p >> 2) as usize == last {
                            (dst as u8) | (p & 3)
                        } else {
                            p
                        };
                        tmp.partner[dst + s] = new_p;
                        if new_p < 254 && (new_p >> 2) as usize != c {
                            tmp.partner[new_p as usize] = (dst + s) as u8;
                        }
                    }
                    if (cur_ext_start >> 2) as usize == last {
                        cur_ext_start = (dst as u8) | (cur_ext_start & 3);
                    }
                    if (cur_ext_end >> 2) as usize == last {
                        cur_ext_end = (dst as u8) | (cur_ext_end & 3);
                    }
                }
                tmp.n -= 1;
            }

            let rem_nd = (tmp.n as usize) * 4;
            let mut face = [u8::MAX; MAX_DARTS];
            let mut nf = 0usize;
            for s in 0..rem_nd {
                if face[s] != u8::MAX { continue; }
                let mut d = s as u8;
                while face[d as usize] == u8::MAX {
                    face[d as usize] = nf as u8;
                    let p = tmp.partner[d as usize];
                    d = if p >= 254 { cw(d) } else { cw(p) };
                }
                nf += 1;
            }
            let f_start = face[cur_ext_start as usize];
            let f_end = face[cur_ext_end as usize];
            if f_start == f_end {
                // Direct 0-crossing reroute -> shrinks by `len`!
                return Some((d_start, len, Vec::new()));
            }

            // Build face-dart lists for BFS in dual graph
            let mut f_head = [u8::MAX; MAX_N + 8];
            let mut f_next = [u8::MAX; MAX_DARTS];
            for d in 0..rem_nd {
                if tmp.partner[d] >= 254 { continue; }
                let f = face[d] as usize;
                f_next[d] = f_head[f];
                f_head[f] = d as u8;
            }

            if only_shrink {
                // Shortest-path BFS strictly shorter than `len_u`
                let max_len_allowed = len_u - 1;
                if max_len_allowed == 0 {
                    continue;
                }
                let mut dist = [u8::MAX; MAX_N + 8];
                let mut par_f = [u8::MAX; MAX_N + 8];
                let mut par_d = [u8::MAX; MAX_N + 8];
                let mut q = [0u8; MAX_N + 8];
                let mut qh = 0usize;
                let mut qt = 1usize;
                dist[f_start as usize] = 0;
                q[0] = f_start;

                let mut found = false;
                while qh < qt {
                    let u = q[qh];
                    qh += 1;
                    let du = dist[u as usize] as usize;
                    if du >= max_len_allowed {
                        continue;
                    }
                    let mut d = f_head[u as usize];
                    while d != u8::MAX {
                        let p = tmp.partner[d as usize];
                        let v = face[p as usize];
                        if dist[v as usize] == u8::MAX {
                            dist[v as usize] = (du + 1) as u8;
                            par_f[v as usize] = u;
                            par_d[v as usize] = d;
                            if v == f_end {
                                found = true;
                                break;
                            }
                            q[qt] = v;
                            qt += 1;
                        }
                        d = f_next[d as usize];
                    }
                    if found {
                        break;
                    }
                }
                if found {
                    let mut path = Vec::with_capacity(dist[f_end as usize] as usize);
                    let mut cf = f_end;
                    while cf != f_start {
                        path.push(par_d[cf as usize]);
                        cf = par_f[cf as usize];
                    }
                    path.reverse();
                    return Some((d_start, len, path));
                }
            } else {
                // Barrier-jumping randomized simple dual walk up to `max_len_allowed`!
                let max_len_allowed = (len_u + max_extra).min(max_n.saturating_sub(n - len_u));
                if max_len_allowed == 0 {
                    continue;
                }
                // Try up to 4 randomized simple walks from f_start toward f_end
                for _attempt in 0..4 {
                    let mut vis = [false; MAX_N + 8];
                    let mut path = Vec::with_capacity(max_len_allowed);
                    let mut cf = f_start;
                    vis[cf as usize] = true;
                    let mut reached = false;
                    for _step in 0..max_len_allowed {
                        let mut nbrs: [(u8, u8); 32] = [(0, 0); 32];
                        let mut nn = 0usize;
                        let mut direct_hit: Option<u8> = None;
                        let mut d = f_head[cf as usize];
                        while d != u8::MAX {
                            let p = tmp.partner[d as usize];
                            let v = face[p as usize];
                            if v == f_end {
                                direct_hit = Some(d);
                            }
                            if !vis[v as usize] && nn < 32 {
                                nbrs[nn] = (d, v);
                                nn += 1;
                            }
                            d = f_next[d as usize];
                        }
                        // Take direct hit if we've wandered at least 1 step (or randomly)
                        if let Some(dh) = direct_hit {
                            if !path.is_empty() || rng.gen_range(100) < 40 {
                                path.push(dh);
                                reached = true;
                                break;
                            }
                        }
                        if nn == 0 {
                            break;
                        }
                        let (chosen_d, next_f) = nbrs[rng.gen_range(nn)];
                        path.push(chosen_d);
                        vis[next_f as usize] = true;
                        cf = next_f;
                        if cf == f_end {
                            reached = true;
                            break;
                        }
                    }
                    if reached {
                        let mut probe = *self;
                        if probe.apply_pass(d_start, len, &path)
                            && probe.canonical_hash() != self.canonical_hash()
                        {
                            return Some((d_start, len, path));
                        }
                    }
                }
            }
        }
        None
    }

    /// Apply any `Move` enum (used by both walk and replay).
    pub fn apply_move(&mut self, mv: &Move) -> bool {
        match mv {
            Move::R1Remove { d } => self.apply_r1_remove(*d),
            Move::R1Add { d, over_loop, left } => self.apply_r1_add(*d, *over_loop, *left),
            Move::R2Remove { d0 } => self.apply_r2_remove(*d0),
            Move::R2Add { d1, d2, d1_over } => self.apply_r2_add(*d1, *d2, *d1_over),
            Move::R3 { d0 } => self.apply_r3(*d0),
            Move::Flype {
                c,
                enter_slot,
                tangle_mask,
            } => self.apply_flype(*c, *enter_slot, *tangle_mask),
            Move::Pass {
                d_start,
                len,
                path_darts,
            } => self.apply_pass(*d_start, *len, path_darts),
        }
    }

    // =========================================================================
    // v3 Algebraic & Geometric Accelerators
    // =========================================================================

    /// Compute oriented crossing writhe (`+1` or `-1` for `c < n`) AND `is_in_dart[d]`
    /// (true iff dart `d` is one of the 2 incoming darts at crossing `d >> 2` along the knot orientation)
    /// in a single O(n) pass.
    #[inline]
    pub fn crossing_writhes_and_in_darts(&self) -> ([i8; MAX_N], [bool; MAX_DARTS]) {
        let n = self.n as usize;
        let mut under_in = [0u8; MAX_N];
        let mut over_in = [0u8; MAX_N];
        let mut is_in = [false; MAX_DARTS];
        let mut cur = 0u8;
        for _ in 0..(2 * n) {
            is_in[cur as usize] = true;
            let c = (cur >> 2) as usize;
            let s = cur & 3;
            if (s & 1) == 0 {
                under_in[c] = s;
            } else {
                over_in[c] = s;
            }
            cur = self.partner[opp(cur) as usize];
        }
        let mut writhe = [0i8; MAX_N];
        for c in 0..n {
            writhe[c] = if over_in[c] == ((under_in[c] + 3) & 3) { 1 } else { -1 };
        }
        (writhe, is_in)
    }

    /// Detect alternating 2-twist bigon chains (clasps / integer tangles) and return a 64-bit mask
    /// keeping at most `max_per_chain` (`= k`) canonical representatives from each twist chain.
    ///
    /// Why 100% isotopy-exact: in an alternating degree-2 face (`cw(p1) == d0`, `(d0&1) != (p0&1)`
    /// and `(d1&1) != (p1&1)`), flipping either crossing converts `[+-2]` to `[0]` after R2-, producing
    /// planar-isotopic diagrams; thus any subset of size `j <= k` from a twist chain of length `r`
    /// is isotopic to choosing from the first `min(r, k)` crossings of that chain!
    pub fn twist_chain_keep_mask(&self, max_per_chain: usize) -> u64 {
        let n = self.n as usize;
        if n == 0 {
            return 0;
        }
        let full = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        if max_per_chain >= n || n <= 3 {
            return full;
        }
        let mut parent = [0u8; MAX_N];
        for i in 0..n {
            parent[i] = i as u8;
        }
        let find = |par: &mut [u8; MAX_N], mut x: u8| -> u8 {
            while par[x as usize] != x {
                let p = par[x as usize];
                par[x as usize] = par[p as usize];
                x = p;
            }
            x
        };
        let nd = 4 * n;
        let mut any_bigon = false;
        for d in 0..nd {
            let d0 = d as u8;
            let p0 = self.partner[d];
            let c0 = d0 >> 2;
            let c1 = p0 >> 2;
            if c0 >= c1 {
                continue;
            }
            let d1 = cw(p0);
            let p1 = self.partner[d1 as usize];
            if cw(p1) == d0 && (d0 & 1) != (p0 & 1) && (d1 & 1) != (p1 & 1) {
                let r0 = find(&mut parent, c0);
                let r1 = find(&mut parent, c1);
                if r0 != r1 {
                    let (lo, hi) = if r0 < r1 { (r0, r1) } else { (r1, r0) };
                    parent[hi as usize] = lo;
                    any_bigon = true;
                }
            }
        }
        if !any_bigon {
            return full;
        }
        let mut counts = [0u8; MAX_N];
        let mut keep = 0u64;
        let cap = max_per_chain.min(64) as u8;
        for c in 0..n {
            let root = find(&mut parent, c as u8) as usize;
            if counts[root] < cap {
                counts[root] += 1;
                keep |= 1u64 << c;
            }
        }
        keep
    }

    /// Smart non-local R2 addition: 75% of the time biases toward faces with >= 3 candidate edges
    /// and picks an edge across the opposite side of the face (building global tangle interactions
    /// instead of local bigons that R2- immediately undoes).
    pub fn random_r2_add_smart(&self, rng: &mut Rng) -> Option<(u8, u8, bool)> {
        let n = self.n as usize;
        if n + 2 > MAX_N || n == 0 {
            return None;
        }
        if (rng.next_u64() & 3) == 0 {
            return self.random_r2_add(rng);
        }
        let nd = 4 * n;
        let mut best_d1 = 0u8;
        let mut best_d2 = 0u8;
        let mut best_len = 0usize;
        for _ in 0..6 {
            let d1 = rng.gen_range(nd) as u8;
            let mut face_darts = [0u8; MAX_DARTS];
            let mut len = 0usize;
            let mut cur = d1;
            let p1 = self.partner[d1 as usize];
            loop {
                if cur != d1 && cur != p1 {
                    face_darts[len] = cur;
                    len += 1;
                }
                cur = cw(self.partner[cur as usize]);
                if cur == d1 || len >= nd {
                    break;
                }
            }
            if len > best_len {
                best_len = len;
                best_d1 = d1;
                best_d2 = if len >= 3 {
                    let mid_start = len / 3;
                    let mid_span = (len - 2 * mid_start).max(1);
                    face_darts[mid_start + rng.gen_range(mid_span)]
                } else {
                    face_darts[rng.gen_range(len)]
                };
                if best_len >= 4 {
                    break;
                }
            }
        }
        if best_len > 0 {
            Some((best_d1, best_d2, (rng.next_u64() & 1) != 0))
        } else {
            self.random_r2_add(rng)
        }
    }

    /// Find a Pass move whose bridge is completely disjoint from `prot_mask`, so it commutes 100%
    /// with flipping all crossings in `prot_mask`.
    pub fn find_pass_move_avoiding(
        &self,
        rng: &mut Rng,
        prot_mask: u64,
        only_shrink: bool,
        max_extra: usize,
        max_n: usize,
    ) -> Option<(u8, u8, Vec<u8>)> {
        let n = self.n as usize;
        if n < 3 {
            return None;
        }
        let mut bridges: [(u8, u8); 64] = [(0, 0); 64];
        let mut nb = 0usize;
        let nd = 4 * n;
        for d in 0..nd {
            let d8 = d as u8;
            let bp = d8 & 1;
            if (self.partner[d] & 1) == bp {
                continue;
            }
            let mut cur = d8;
            let mut mask = 0u64;
            let mut len = 0usize;
            while (cur & 1) == bp {
                let c = cur >> 2;
                if (mask & (1u64 << c)) != 0 {
                    break;
                }
                mask |= 1u64 << c;
                len += 1;
                cur = self.partner[opp(cur) as usize];
            }
            if len >= 2 && len < n && (mask & prot_mask) == 0 && nb < 64 {
                bridges[nb] = (d8, len as u8);
                nb += 1;
            }
        }
        if nb == 0 {
            return None;
        }
        // Temporarily try candidate via `find_pass_move` logic on selected disjoint bridge
        let start_off = rng.gen_range(nb);
        let tries = nb.min(4);
        for t in 0..tries {
            let (d_start, len) = bridges[(start_off + t) % nb];
            let len_u = len as usize;
            let bp = d_start & 1;
            let mut tmp = *self;
            let mut bridge_cs = [0u8; MAX_N];
            let mut bridge_in_dart = [0u8; MAX_N];
            let mut bridge_mask = 0u64;
            let mut cur = d_start;
            let mut ok = true;
            for i in 0..len_u {
                let c = cur >> 2;
                if (cur & 1) != bp || (bridge_mask & (1u64 << c)) != 0 {
                    ok = false;
                    break;
                }
                bridge_mask |= 1u64 << c;
                bridge_cs[i] = c;
                bridge_in_dart[i] = cur;
                cur = tmp.partner[opp(cur) as usize];
            }
            if !ok || (bridge_mask & prot_mask) != 0 {
                continue;
            }
            let ext_start = tmp.partner[d_start as usize];
            let ext_end = cur;
            if (bridge_mask & (1u64 << (ext_start >> 2))) != 0
                || (bridge_mask & (1u64 << (ext_end >> 2))) != 0
            {
                continue;
            }
            tmp.partner[ext_start as usize] = 254;
            tmp.partner[ext_end as usize] = 255;
            for i in 0..len_u {
                let d_in = bridge_in_dart[i];
                let p1 = tmp.partner[ccw(d_in) as usize];
                let p2 = tmp.partner[cw(d_in) as usize];
                if p1 == cw(d_in) {
                    ok = false;
                    break;
                }
                if p1 < 254 { tmp.partner[p1 as usize] = p2; }
                if p2 < 254 { tmp.partner[p2 as usize] = p1; }
            }
            if !ok {
                continue;
            }
            bridge_cs[..len_u].sort_unstable_by(|a, b| b.cmp(a));
            let mut cur_ext_start = ext_start;
            let mut cur_ext_end = ext_end;
            for &rc in &bridge_cs[..len_u] {
                let last = (tmp.n as usize) - 1;
                let c = rc as usize;
                if c != last {
                    let src = 4 * last;
                    let dst = 4 * c;
                    for s in 0..4 {
                        let p = tmp.partner[src + s];
                        let new_p = if p < 254 && (p >> 2) as usize == last {
                            (dst as u8) | (p & 3)
                        } else {
                            p
                        };
                        tmp.partner[dst + s] = new_p;
                        if new_p < 254 && (new_p >> 2) as usize != c {
                            tmp.partner[new_p as usize] = (dst + s) as u8;
                        }
                    }
                    if (cur_ext_start >> 2) as usize == last {
                        cur_ext_start = (dst as u8) | (cur_ext_start & 3);
                    }
                    if (cur_ext_end >> 2) as usize == last {
                        cur_ext_end = (dst as u8) | (cur_ext_end & 3);
                    }
                }
                tmp.n -= 1;
            }
            let rem_nd = (tmp.n as usize) * 4;
            let mut face = [u8::MAX; MAX_DARTS];
            let mut nf = 0usize;
            for s in 0..rem_nd {
                if face[s] != u8::MAX { continue; }
                let mut d = s as u8;
                while face[d as usize] == u8::MAX {
                    face[d as usize] = nf as u8;
                    let p = tmp.partner[d as usize];
                    d = if p >= 254 { cw(d) } else { cw(p) };
                }
                nf += 1;
            }
            let f_start = face[cur_ext_start as usize];
            let f_end = face[cur_ext_end as usize];
            if f_start == f_end {
                return Some((d_start, len, Vec::new()));
            }
            let mut f_head = [u8::MAX; MAX_N + 8];
            let mut f_next = [u8::MAX; MAX_DARTS];
            for d in 0..rem_nd {
                if tmp.partner[d] >= 254 { continue; }
                let f = face[d] as usize;
                f_next[d] = f_head[f];
                f_head[f] = d as u8;
            }
            let max_len_allowed = if only_shrink {
                len_u.saturating_sub(1)
            } else {
                (len_u + max_extra).min(max_n.saturating_sub(n - len_u))
            };
            if max_len_allowed == 0 {
                continue;
            }
            for _attempt in 0..3 {
                let mut vis = [false; MAX_N + 8];
                let mut path = Vec::with_capacity(max_len_allowed);
                let mut cf = f_start;
                vis[cf as usize] = true;
                let mut reached = false;
                for _step in 0..max_len_allowed {
                    let mut nbrs: [(u8, u8); 32] = [(0, 0); 32];
                    let mut nn = 0usize;
                    let mut direct_hit: Option<u8> = None;
                    let mut d = f_head[cf as usize];
                    while d != u8::MAX {
                        let p = tmp.partner[d as usize];
                        let v = face[p as usize];
                        if v == f_end {
                            direct_hit = Some(d);
                        }
                        if !vis[v as usize] && nn < 32 {
                            nbrs[nn] = (d, v);
                            nn += 1;
                        }
                        d = f_next[d as usize];
                    }
                    if let Some(dh) = direct_hit {
                        if only_shrink || !path.is_empty() || rng.gen_range(100) < 50 {
                            path.push(dh);
                            reached = true;
                            break;
                        }
                    }
                    if nn == 0 { break; }
                    let (chosen_d, next_f) = nbrs[rng.gen_range(nn)];
                    path.push(chosen_d);
                    vis[next_f as usize] = true;
                    cf = next_f;
                    if cf == f_end {
                        reached = true;
                        break;
                    }
                }
                if reached {
                    let mut probe = *self;
                    if probe.apply_pass_remap_mask(d_start, len, &path, prot_mask).is_some() {
                        return Some((d_start, len, path));
                    }
                }
            }
        }
        None
    }

    /// Apply a Pass move while verifying `(bridge_mask & prot_mask) == 0` and returning the exact
    /// remapped `prot_mask` after descending swap-removals of the bridge crossings!
    pub fn apply_pass_remap_mask(
        &mut self,
        d_start: u8,
        len: u8,
        path_darts: &[u8],
        mut prot_mask: u64,
    ) -> Option<u64> {
        let n = self.n as usize;
        let len_u = len as usize;
        if len_u == 0 || len_u > n || (d_start as usize) >= 4 * n {
            return None;
        }
        let bp = d_start & 1;
        let mut bridge_cs = [0u8; MAX_N];
        let mut bridge_mask = 0u64;
        let mut cur = d_start;
        for i in 0..len_u {
            if (cur & 1) != bp {
                return None;
            }
            let c = cur >> 2;
            if (bridge_mask & (1u64 << c)) != 0 {
                return None;
            }
            bridge_mask |= 1u64 << c;
            bridge_cs[i] = c;
            cur = self.partner[opp(cur) as usize];
        }
        if (bridge_mask & prot_mask) != 0 {
            return None;
        }
        if !self.apply_pass(d_start, len, path_darts) {
            return None;
        }
        // Replay exact index swaps on `prot_mask`: descending removals of `bridge_cs[..len_u]`
        bridge_cs[..len_u].sort_unstable_by(|a, b| b.cmp(a));
        let mut cur_n = n;
        for &rc in &bridge_cs[..len_u] {
            let last = cur_n - 1;
            let c = rc as usize;
            if c != last {
                let last_bit = (prot_mask >> last) & 1;
                prot_mask &= !(1u64 << last);
                prot_mask &= !(1u64 << c);
                prot_mask |= last_bit << c;
            } else {
                prot_mask &= !(1u64 << last);
            }
            cur_n -= 1;
        }
        Some(prot_mask)
    }

    /// Multi-restart barrier-jumping unknot reducer for `det = 1, Alex = 1` survivors!
    /// Zero overhead in main search (called ONLY on rare `Alex = 1` survivors); cracks Culprit,
    /// Goeritz, and RL-style hard unknots that have zero strictly-shrinking moves without first
    /// stepping +1/+2 crossings over a local barrier!
    pub fn strong_unknot_reduce_logged(&mut self, log: &mut Vec<Move>, seed: u64) {
        self.greedy_reduce_logged(log, 80, seed);
        if self.n == 0 || self.n > 26 {
            return;
        }
        let base_diag = *self;
        let base_log_len = log.len();
        let mut rng = Rng::from_seed(seed ^ 0xD1B5_4A32_D192_ED03);
        let mut r3_buf = [0u8; MAX_DARTS];

        for attempt in 0..4u64 {
            let mut trial = base_diag;
            let mut trial_moves: Vec<Move> = Vec::with_capacity(48);
            let max_climb = (trial.n as usize + 3).min(MAX_N - 2);
            let kicks = 1 + (attempt as usize % 3);
            for _ in 0..kicks {
                if trial.n == 0 {
                    break;
                }
                let r = rng.gen_range(100);
                if r < 55 {
                    if let Some((ds, l, p)) = trial.find_pass_move(&mut rng, false, 2, max_climb) {
                        if trial.apply_pass(ds, l, &p) {
                            trial_moves.push(Move::Pass {
                                d_start: ds,
                                len: l,
                                path_darts: p,
                            });
                            continue;
                        }
                    }
                }
                if r < 80 && (trial.n as usize) + 2 <= max_climb {
                    if let Some((d1, d2, ov)) = trial.random_r2_add_smart(&mut rng) {
                        if trial.apply_r2_add(d1, d2, ov) {
                            trial_moves.push(Move::R2Add { d1, d2, d1_over: ov });
                            let nr3 = trial.find_r3_moves(&mut r3_buf);
                            if nr3 > 0 {
                                let d0 = r3_buf[rng.gen_range(nr3)];
                                if trial.apply_r3(d0) {
                                    trial_moves.push(Move::R3 { d0 });
                                }
                            }
                            continue;
                        }
                    }
                }
                let nr3 = trial.find_r3_moves(&mut r3_buf);
                if nr3 > 0 {
                    let d0 = r3_buf[rng.gen_range(nr3)];
                    if trial.apply_r3(d0) {
                        trial_moves.push(Move::R3 { d0 });
                    }
                }
            }
            trial.greedy_reduce_logged(&mut trial_moves, 90, rng.next_u64());
            if trial.n == 0 {
                *self = trial;
                log.truncate(base_log_len);
                log.extend(trial_moves);
                return;
            }
        }
    }
}

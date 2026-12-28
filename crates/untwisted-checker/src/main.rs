//! COMPLETELY INDEPENDENT Certificate Verifier (`untwisted-checker`).
//!
//! Shares ZERO code with `untwisted-core`! Replays every certificate from scratch using an
//! independent PD-list / explicit-edge-table implementation, validating:
//!   1. `start_pd` is a valid single-component spherical planar knot diagram.
//!   2. Every move in `moves_to_witness` is locally legal and topologically valid (checks R1, R2, R3, Flype
//!      preconditions and Euler characteristic / single-component invariant at EVERY step!).
//!   3. The resulting diagram after `moves_to_witness` matches `witness_pd` (exact PD isomorphism
//!      preserving crossing indices and over/under!).
//!   4. `change_crossings` has `k` distinct valid indices in `0..n_witness`, and flips each crossing once.
//!   5. Every move in `reduction_moves` is locally legal and topologically valid.
//!   6. Either the final diagram has 0 crossings (`confirmation_method == "reidemeister_to_zero"`),
//!      OR (`confirmation_method == "hfk_genus_0"`) invokes an external Python `knot_floer_homology`
//!      check confirming `seifert_genus == 0` and `total_rank == 1` on the exact final PD!

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::process::Command;

#[derive(Deserialize, Debug)]
#[serde(tag = "op")]
enum CertMove {
    R1Remove { d: u8 },
    R1Add { d: u8, over_loop: bool, left: bool },
    R2Remove { d0: u8 },
    R2Add { d1: u8, d2: u8, d1_over: bool },
    R3 { d0: u8 },
    Flype { c: u8, enter_slot: u8, tangle_mask: u64 },
    Pass { d_start: u8, len: u8, path_darts: Vec<u8> },
}

#[derive(Deserialize, Debug)]
struct Cert {
    knot_name: String,
    k: usize,
    start_pd: Vec<[i32; 4]>,
    moves_to_witness: Vec<CertMove>,
    witness_pd: Vec<[i32; 4]>,
    change_crossings: Vec<usize>,
    reduction_moves: Vec<CertMove>,
    #[serde(default)]
    reduced_pd: Vec<[i32; 4]>,
    confirmation_method: String,
}

/// Independent planar map representation using Vec<(usize, u8)> pairings.
#[derive(Clone, Debug)]
struct IndMap {
    /// For each crossing `c` and slot `s in 0..4` (CCW, `{0,2}`=under, `{1,3}`=over),
    /// stores `(other_crossing, other_slot)`.
    adj: Vec<[(usize, u8); 4]>,
}

impl IndMap {
    fn from_pd(pd: &[[i32; 4]]) -> Result<Self> {
        let n = pd.len();
        let mut occ: HashMap<i32, Vec<(usize, u8)>> = HashMap::new();
        for (c, row) in pd.iter().enumerate() {
            for (s, &lbl) in row.iter().enumerate() {
                occ.entry(lbl).or_default().push((c, s as u8));
            }
        }
        let mut adj = vec![[(0usize, 0u8); 4]; n];
        for (lbl, ends) in occ {
            ensure!(ends.len() == 2, "PD label {lbl} appears {} times (expected 2)", ends.len());
            let (c1, s1) = ends[0];
            let (c2, s2) = ends[1];
            ensure!((c1, s1) != (c2, s2), "Self-paired dart at label {lbl}");
            adj[c1][s1 as usize] = (c2, s2);
            adj[c2][s2 as usize] = (c1, s1);
        }
        let map = Self { adj };
        map.verify_spherical_knot()?;
        Ok(map)
    }

    fn n(&self) -> usize {
        self.adj.len()
    }

    fn get(&self, d: u8) -> Result<(usize, u8)> {
        let c = (d >> 2) as usize;
        let s = d & 3;
        ensure!(c < self.n(), "Dart {d} out of range (n={})", self.n());
        Ok(self.adj[c][s as usize])
    }

    fn set_edge(&mut self, a: (usize, u8), b: (usize, u8)) {
        self.adj[a.0][a.1 as usize] = b;
        self.adj[b.0][b.1 as usize] = a;
    }

    fn dart_to_cs(d: u8) -> (usize, u8) {
        ((d >> 2) as usize, d & 3)
    }

    fn cs_to_dart(cs: (usize, u8)) -> u8 {
        ((cs.0 as u8) << 2) | (cs.1 & 3)
    }

    /// Independently compute all faces and check Euler characteristic V - E + F = 2 and single knot component!
    fn faces(&self) -> HashMap<(usize, u8), usize> {
        let mut fmap = HashMap::new();
        let mut fid = 0usize;
        for c in 0..self.n() {
            for s in 0..4u8 {
                if fmap.contains_key(&(c, s)) {
                    continue;
                }
                let mut cur = (c, s);
                while !fmap.contains_key(&cur) {
                    fmap.insert(cur, fid);
                    let (nc, ns) = self.adj[cur.0][cur.1 as usize];
                    cur = (nc, (ns + 3) & 3);
                }
                fid += 1;
            }
        }
        fmap
    }

    fn verify_spherical_knot(&self) -> Result<()> {
        let n = self.n();
        if n == 0 {
            return Ok(());
        }
        // 1. Involution check
        for c in 0..n {
            for s in 0..4u8 {
                let (nc, ns) = self.adj[c][s as usize];
                ensure!(nc < n && ns < 4, "Invalid neighbor ({nc},{ns})");
                ensure!((nc, ns) != (c, s), "Fixed point at ({c},{s})");
                ensure!(self.adj[nc][ns as usize] == (c, s), "Broken involution at ({c},{s})");
            }
        }
        // 2. Single component check
        let mut visited_edges = 0usize;
        let mut cur = (0usize, 0u8);
        loop {
            let exit = (cur.0, cur.1 ^ 2);
            cur = self.adj[exit.0][exit.1 as usize];
            visited_edges += 1;
            if cur == (0, 0) || visited_edges > 2 * n {
                break;
            }
        }
        ensure!(
            visited_edges == 2 * n && cur == (0, 0),
            "Not a single-component knot (visited {visited_edges} of {} edges)",
            2 * n
        );
        // 3. Euler characteristic V - E + F = n - 2n + F = 2 => F == n + 2
        let fmap = self.faces();
        let nf = fmap.values().copied().collect::<HashSet<_>>().len();
        ensure!(nf == n + 2, "Non-spherical diagram: F={nf} != n+2={}", n + 2);
        Ok(())
    }

    fn swap_remove(&mut self, c: usize) {
        let last = self.n() - 1;
        if c != last {
            let row = self.adj[last];
            for s in 0..4u8 {
                let (nc, ns) = row[s as usize];
                let mapped = if nc == last { (c, ns) } else { (nc, ns) };
                self.adj[c][s as usize] = mapped;
                if mapped.0 != c {
                    self.adj[mapped.0][mapped.1 as usize] = (c, s);
                }
            }
        }
        self.adj.pop();
    }

    fn flip_crossing(&mut self, c: usize) -> Result<()> {
        ensure!(c < self.n(), "Crossing {c} out of range");
        let old = self.adj[c];
        let remap = |(nc, ns): (usize, u8)| if nc == c { (c, (ns + 1) & 3) } else { (nc, ns) };
        let new_row = [remap(old[3]), remap(old[0]), remap(old[1]), remap(old[2])];
        for s in 0..4u8 {
            let dst = new_row[s as usize];
            self.adj[c][s as usize] = dst;
            if dst.0 != c {
                self.adj[dst.0][dst.1 as usize] = (c, s);
            }
        }
        self.verify_spherical_knot()
    }

    fn apply_move(&mut self, mv: &CertMove) -> Result<()> {
        match *mv {
            CertMove::R1Remove { d } => {
                let (c, s) = Self::dart_to_cs(d);
                ensure!(c < self.n(), "R1Remove crossing out of range");
                let s_next = (s + 1) & 3;
                ensure!(self.adj[c][s as usize] == (c, s_next), "R1Remove: not a kink at dart {d}");
                if self.n() == 1 {
                    self.adj.clear();
                    return Ok(());
                }
                let p1 = self.adj[c][(s ^ 2) as usize];
                let p2 = self.adj[c][(s_next ^ 2) as usize];
                self.set_edge(p1, p2);
                self.swap_remove(c);
            }
            CertMove::R1Add { d, over_loop, left } => {
                let (c0, s0) = Self::dart_to_cs(d);
                ensure!(c0 < self.n(), "R1Add dart out of range");
                let p = self.adj[c0][s0 as usize];
                let nc = self.n();
                self.adj.push([(0, 0); 4]);
                let s: u8 = match (over_loop, left) {
                    (false, true) => 0,
                    (true, true) => 1,
                    (false, false) => 2,
                    (true, false) => 3,
                };
                self.set_edge((nc, s), (nc, (s + 1) & 3));
                self.set_edge((nc, (s + 2) & 3), (c0, s0));
                self.set_edge((nc, (s + 3) & 3), p);
            }
            CertMove::R2Remove { d0 } => {
                let (c1, s1) = Self::dart_to_cs(d0);
                ensure!(c1 < self.n(), "R2Remove dart out of range");
                let (c2, s2) = self.adj[c1][s1 as usize];
                ensure!(c1 != c2, "R2Remove requires distinct crossings");
                ensure!((s1 & 1) == (s2 & 1), "R2Remove requires same over/under parity");
                let d1 = (c2, (s2 + 3) & 3);
                let p1 = self.adj[d1.0][d1.1 as usize];
                ensure!(p1 == (c1, (s1 + 1) & 3), "R2Remove: not a valid bigon");
                if self.n() == 2 {
                    self.adj.clear();
                    return Ok(());
                }
                let a1 = (c1, s1 ^ 2);
                let a2 = (c2, s2 ^ 2);
                let b1 = (c1, p1.1 ^ 2);
                let b2 = (c2, d1.1 ^ 2);
                let follow = |mut x: (usize, u8)| {
                    for _ in 0..4 {
                        if x == a1 { x = self.adj[a2.0][a2.1 as usize]; }
                        else if x == a2 { x = self.adj[a1.0][a1.1 as usize]; }
                        else if x == b1 { x = self.adj[b2.0][b2.1 as usize]; }
                        else if x == b2 { x = self.adj[b1.0][b1.1 as usize]; }
                        else { break; }
                    }
                    x
                };
                let ea1 = follow(self.adj[a1.0][a1.1 as usize]);
                let ea2 = follow(self.adj[a2.0][a2.1 as usize]);
                let eb1 = follow(self.adj[b1.0][b1.1 as usize]);
                let eb2 = follow(self.adj[b2.0][b2.1 as usize]);
                if ea1.0 != c1 && ea1.0 != c2 && ea2.0 != c1 && ea2.0 != c2 && ea1 != ea2 {
                    self.set_edge(ea1, ea2);
                }
                if eb1.0 != c1 && eb1.0 != c2 && eb2.0 != c1 && eb2.0 != c2 && eb1 != eb2 {
                    self.set_edge(eb1, eb2);
                }
                let (hi, lo) = if c1 > c2 { (c1, c2) } else { (c2, c1) };
                self.swap_remove(hi);
                self.swap_remove(lo);
            }
            CertMove::R2Add { d1, d2, d1_over } => {
                let a1 = Self::dart_to_cs(d1);
                let a2 = Self::dart_to_cs(d2);
                ensure!(a1.0 < self.n() && a2.0 < self.n(), "R2Add dart out of range");
                let b1 = self.adj[a1.0][a1.1 as usize];
                let b2 = self.adj[a2.0][a2.1 as usize];
                ensure!(a1 != a2 && b1 != a2, "R2Add edges must be distinct");
                let fmap = self.faces();
                ensure!(fmap[&a1] == fmap[&a2], "R2Add: darts {d1} and {d2} are not on the same face!");
                let ca = self.n();
                let cb = ca + 1;
                self.adj.push([(0, 0); 4]);
                self.adj.push([(0, 0); 4]);
                let sh = if d1_over { 1u8 } else { 0u8 };
                let sa = |s: u8| (ca, (s + sh) & 3);
                let sb = |s: u8| (cb, (s + sh) & 3);
                self.set_edge(sa(0), a1);
                self.set_edge(sa(3), b2);
                self.set_edge(sb(0), b1);
                self.set_edge(sb(1), a2);
                self.set_edge(sa(1), sb(3));
                self.set_edge(sa(2), sb(2));
            }
            CertMove::R3 { d0 } => {
                let x0 = Self::dart_to_cs(d0);
                ensure!(x0.0 < self.n(), "R3 dart out of range");
                let p0 = self.adj[x0.0][x0.1 as usize];
                let x1 = (p0.0, (p0.1 + 3) & 3);
                let p1 = self.adj[x1.0][x1.1 as usize];
                let x2 = (p1.0, (p1.1 + 3) & 3);
                let p2 = self.adj[x2.0][x2.1 as usize];
                ensure!((p2.0, (p2.1 + 3) & 3) == x0, "R3: not a triangle face");
                ensure!(x0.0 != p0.0 && p0.0 != p1.0 && x0.0 != p1.0, "R3: non-distinct crossings");
                let same = ((x0.1 & 1) == (p0.1 & 1))
                    || ((x1.1 & 1) == (p1.1 & 1))
                    || ((x2.1 & 1) == (p2.1 & 1));
                ensure!(same, "R3: triangle is alternating (illegal R3!)");

                let old_ext = [
                    (x0.0, x0.1 ^ 2), (p0.0, p0.1 ^ 2),
                    (x1.0, x1.1 ^ 2), (p1.0, p1.1 ^ 2),
                    (x2.0, x2.1 ^ 2), (p2.0, p2.1 ^ 2),
                ];
                let new_ext = [p0, x0, p1, x1, p2, x2];
                let snap: Vec<(usize, u8)> = old_ext.iter().map(|&(c, s)| self.adj[c][s as usize]).collect();
                for i in 0..6 {
                    let ep = snap[i];
                    let mapped = old_ext.iter().position(|&q| q == ep).map_or(ep, |j| new_ext[j]);
                    self.adj[new_ext[i].0][new_ext[i].1 as usize] = mapped;
                    if mapped == ep {
                        self.adj[ep.0][ep.1 as usize] = new_ext[i];
                    }
                }
                self.set_edge(old_ext[0], old_ext[1]);
                self.set_edge(old_ext[2], old_ext[3]);
                self.set_edge(old_ext[4], old_ext[5]);
            }
            CertMove::Flype { c, enter_slot, tangle_mask } => {
                let cu = c as usize;
                ensure!(cu < self.n() && enter_slot < 4, "Flype invalid crossing/slot");
                ensure!((tangle_mask & (1u64 << cu)) == 0, "Flype tangle contains crossing c");
                let d_a = (cu, enter_slot);
                let d_b = (cu, (enter_slot + 1) & 3);
                let p_a = self.adj[d_a.0][d_a.1 as usize];
                let p_b = self.adj[d_b.0][d_b.1 as usize];
                ensure!(
                    (tangle_mask & (1u64 << p_a.0)) != 0 && (tangle_mask & (1u64 << p_b.0)) != 0,
                    "Flype entry darts do not enter tangle"
                );
                // Verify tangle boundary has EXACTLY 4 darts (p_a, p_b, and 2 exits)
                let mut exits = Vec::new();
                for u in 0..self.n() {
                    if (tangle_mask & (1u64 << u)) == 0 { continue; }
                    for s in 0..4u8 {
                        let d = (u, s);
                        if d == p_a || d == p_b { continue; }
                        let p = self.adj[u][s as usize];
                        if (tangle_mask & (1u64 << p.0)) == 0 {
                            exits.push((d, p));
                        }
                    }
                }
                ensure!(exits.len() == 2, "Flype tangle does not have exactly 4 boundary darts");
                let fmap = self.faces();
                let f_top = fmap[&(cu, (enter_slot + 3) & 3)];
                let f_bot = fmap[&d_b];
                let borders = |a: (usize, u8), b: (usize, u8), f: usize| fmap[&a] == f || fmap[&b] == f;
                let (q_top, q_bot) = if borders(exits[0].0, exits[0].1, f_top) && borders(exits[1].0, exits[1].1, f_bot) {
                    (exits[0].0, exits[1].0)
                } else if borders(exits[1].0, exits[1].1, f_top) && borders(exits[0].0, exits[0].1, f_bot) {
                    (exits[1].0, exits[0].0)
                } else {
                    bail!("Flype exits do not match flanking faces");
                };
                let old = self.adj.clone();
                for u in 0..self.n() {
                    if (tangle_mask & (1u64 << u)) == 0 { continue; }
                    for s in 0..4u8 {
                        let p = old[u][s as usize];
                        if (tangle_mask & (1u64 << p.0)) != 0 {
                            self.adj[u][(s ^ 1) as usize] = (p.0, p.1 ^ 1);
                        }
                    }
                }
                let flip1 = |(u, s): (usize, u8)| (u, s ^ 1);
                let old_port = [(cu, d_a.1 ^ 2), (cu, d_b.1 ^ 2), q_top, q_bot];
                let new_port = [flip1(p_a), flip1(p_b), d_a, d_b];
                for i in 0..4 {
                    let wire = old[old_port[i].0][old_port[i].1 as usize];
                    let target = old_port.iter().position(|&q| q == wire).map_or(wire, |j| new_port[j]);
                    self.adj[new_port[i].0][new_port[i].1 as usize] = target;
                    if target == wire {
                        self.adj[wire.0][wire.1 as usize] = new_port[i];
                    }
                }
                self.set_edge((cu, d_a.1 ^ 2), flip1(q_top));
                self.set_edge((cu, d_b.1 ^ 2), flip1(q_bot));
            }
            CertMove::Pass { d_start, len, ref path_darts } => {
                let len_u = len as usize;
                ensure!(len_u > 0 && len_u <= self.n(), "Pass len out of range");
                let start_cs = Self::dart_to_cs(d_start);
                ensure!(start_cs.0 < self.n(), "Pass d_start out of range");
                let bp = start_cs.1 & 1;

                let mut bridge_cs = Vec::with_capacity(len_u);
                let mut bridge_in = Vec::with_capacity(len_u);
                let mut seen = HashSet::new();
                let mut cur = start_cs;
                for _ in 0..len_u {
                    ensure!((cur.1 & 1) == bp, "Pass bridge crossing has wrong over/under parity!");
                    ensure!(seen.insert(cur.0), "Pass bridge self-intersects!");
                    bridge_cs.push(cur.0);
                    bridge_in.push(cur);
                    cur = self.adj[cur.0][(cur.1 ^ 2) as usize];
                }
                let ext_start = self.adj[start_cs.0][start_cs.1 as usize];
                let ext_end = cur;
                if seen.contains(&ext_start.0) || seen.contains(&ext_end.0) {
                    ensure!(len_u == self.n() && path_darts.is_empty(), "Pass closed bridge must be entire unknot");
                    self.adj.clear();
                    return Ok(());
                }

                // Mark sentinels with usize::MAX (start) and usize::MAX - 1 (end)
                let sent_start = (usize::MAX, 0u8);
                let sent_end = (usize::MAX - 1, 0u8);
                self.adj[ext_start.0][ext_start.1 as usize] = sent_start;
                self.adj[ext_end.0][ext_end.1 as usize] = sent_end;

                for &d_in in &bridge_in {
                    let t1 = (d_in.0, (d_in.1 + 1) & 3);
                    let t2 = (d_in.0, (d_in.1 + 3) & 3);
                    let p1 = self.adj[t1.0][t1.1 as usize];
                    let p2 = self.adj[t2.0][t2.1 as usize];
                    ensure!(p1 != t2, "Pass transverse self-loop");
                    if p1.0 < usize::MAX - 1 {
                        self.adj[p1.0][p1.1 as usize] = p2;
                    }
                    if p2.0 < usize::MAX - 1 {
                        self.adj[p2.0][p2.1 as usize] = p1;
                    }
                }

                // Remove bridge crossings in descending order
                let mut sorted_cs = bridge_cs.clone();
                sorted_cs.sort_unstable_by(|a, b| b.cmp(a));
                let mut cur_s = ext_start;
                let mut cur_e = ext_end;
                for rc in sorted_cs {
                    let last = self.n() - 1;
                    if rc != last {
                        let row = self.adj[last];
                        for s in 0..4u8 {
                            let (nc, ns) = row[s as usize];
                            let mapped = if nc == last { (rc, ns) } else { (nc, ns) };
                            self.adj[rc][s as usize] = mapped;
                            if mapped.0 < usize::MAX - 1 && mapped.0 != rc {
                                self.adj[mapped.0][mapped.1 as usize] = (rc, s);
                            }
                        }
                        if cur_s.0 == last { cur_s.0 = rc; }
                        if cur_e.0 == last { cur_e.0 = rc; }
                    }
                    self.adj.pop();
                }

                // Compute faces with sentinels
                let mut fmap: HashMap<(usize, u8), usize> = HashMap::new();
                let mut fid = 0usize;
                for c in 0..self.n() {
                    for s in 0..4u8 {
                        if fmap.contains_key(&(c, s)) { continue; }
                        let mut x = (c, s);
                        while !fmap.contains_key(&x) {
                            fmap.insert(x, fid);
                            let p = self.adj[x.0][x.1 as usize];
                            x = if p.0 >= usize::MAX - 1 { (x.0, (x.1 + 3) & 3) } else { (p.0, (p.1 + 3) & 3) };
                        }
                        fid += 1;
                    }
                }
                let f_start = fmap[&cur_s];
                let f_end = fmap[&cur_e];
                let mut cur_f = f_start;
                let mut vis = HashSet::new();
                vis.insert(cur_f);
                for &ed_b in path_darts {
                    let ed = Self::dart_to_cs(ed_b);
                    ensure!(ed.0 < self.n(), "Pass path dart out of range");
                    let ep = self.adj[ed.0][ed.1 as usize];
                    ensure!(ep.0 < usize::MAX - 1, "Pass path hits sentinel");
                    ensure!(fmap[&ed] == cur_f, "Pass path disconnected in dual graph");
                    let nf = fmap[&ep];
                    ensure!(vis.insert(nf), "Pass path repeats a face");
                    cur_f = nf;
                }
                ensure!(cur_f == f_end, "Pass path does not reach end face");

                let mut prev = cur_s;
                for &ed_b in path_darts {
                    let ed = Self::dart_to_cs(ed_b);
                    let ep = self.adj[ed.0][ed.1 as usize];
                    let nc = self.n();
                    self.adj.push([(0, 0); 4]);
                    let s_in = (nc, bp);
                    let s_ed = (nc, (1 + bp) & 3);
                    let s_out = (nc, (2 + bp) & 3);
                    let s_ep = (nc, (3 + bp) & 3);
                    self.set_edge(prev, s_in);
                    self.set_edge(ed, s_ed);
                    self.set_edge(ep, s_ep);
                    prev = s_out;
                }
                self.set_edge(prev, cur_e);
            }
        }
        self.verify_spherical_knot()?;
        Ok(())
    }

    /// Check that `self` matches `other` identically up to 180-degree rotation of each crossing
    /// (since PD `[a,b,c,d]` and `[c,d,a,b]` represent the exact same unoriented crossing!).
    fn matches_witness_pd(&self, witness_pd: &[[i32; 4]]) -> Result<()> {
        let other = Self::from_pd(witness_pd)?;
        ensure!(self.n() == other.n(), "Witness crossing count mismatch: {} vs {}", self.n(), other.n());
        // For each crossing c, either rotation 0 or rotation 2 maps self -> other
        let mut rot = vec![0u8; self.n()];
        for c in 0..self.n() {
            // Check which of rot in {0, 2} aligns crossing c's neighbor crossing IDs
            let mut ok0 = true;
            for s in 0..4u8 {
                if self.adj[c][s as usize].0 != other.adj[c][s as usize].0 {
                    ok0 = false;
                    break;
                }
            }
            if ok0 {
                rot[c] = 0;
            } else {
                rot[c] = 2;
            }
        }
        // Full exact edge check under `rot` (and if ambiguous due to multi-edges, check exact map via DFS!)
        let mut exact = true;
        for c in 0..self.n() {
            for s in 0..4u8 {
                let (nc, ns) = self.adj[c][s as usize];
                let mapped_src = (s + rot[c]) & 3;
                let mapped_dst = (nc, (ns + rot[nc]) & 3);
                if other.adj[c][mapped_src as usize] != mapped_dst {
                    exact = false;
                    break;
                }
            }
        }
        if !exact {
            // Fallback: check exact canonical edge sequence starting from dart 0 or dart 2 at crossing 0
            let mut matched = false;
            for r0 in [0u8, 2u8] {
                let mut cur_a = (0usize, 0u8);
                let mut cur_b = (0usize, r0);
                let mut ok = true;
                let mut seen_rot: HashMap<usize, u8> = HashMap::new();
                for _ in 0..(2 * self.n()) {
                    if cur_a.0 != cur_b.0 || (cur_a.1 & 1) != (cur_b.1 & 1) {
                        ok = false;
                        break;
                    }
                    let r = (cur_b.1.wrapping_sub(cur_a.1)) & 3;
                    if let Some(&prev_r) = seen_rot.get(&cur_a.0) {
                        if prev_r != r {
                            ok = false;
                            break;
                        }
                    } else {
                        seen_rot.insert(cur_a.0, r);
                    }
                    cur_a = self.adj[cur_a.0][(cur_a.1 ^ 2) as usize];
                    cur_b = other.adj[cur_b.0][(cur_b.1 ^ 2) as usize];
                }
                if ok {
                    matched = true;
                    break;
                }
            }
            ensure!(matched, "Replayed witness diagram does NOT match recorded witness_pd!");
        }
        Ok(())
    }

    fn to_pd(&self) -> Vec<[i32; 4]> {
        let n = self.n();
        if n == 0 { return Vec::new(); }
        let mut lbl = vec![[0i32; 4]; n];
        let mut u_in = vec![0u8; n];
        let mut cur = (0usize, 0u8);
        for step in 0..(2 * n) {
            let e = (step + 1) as i32;
            let prev = self.adj[cur.0][cur.1 as usize];
            lbl[cur.0][cur.1 as usize] = e;
            lbl[prev.0][prev.1 as usize] = e;
            if (cur.1 & 1) == 0 {
                u_in[cur.0] = cur.1;
            }
            cur = self.adj[cur.0][(cur.1 ^ 2) as usize];
        }
        (0..n).map(|c| {
            let u = u_in[c] as usize;
            [lbl[c][u], lbl[c][(u + 1) & 3], lbl[c][(u + 2) & 3], lbl[c][(u + 3) & 3]]
        }).collect()
    }
}

fn verify_hfk_unknot(pd: &[[i32; 4]], python_exe: &str) -> Result<()> {
    let pd_json = serde_json::to_string(pd)?;
    let script = format!(
        "import json, knot_floer_homology as kfh; pd=json.loads('''{pd_json}'''); h=kfh.pd_to_hfk(pd); assert h['seifert_genus']==0 and h['total_rank']==1, f'Not unknot: {{h}}'; print('HFK_OK')"
    );
    let out = Command::new(python_exe).args(["-c", &script]).output()
        .with_context(|| format!("Failed to invoke {python_exe} for HFK check"))?;
    ensure!(
        out.status.success() && String::from_utf8_lossy(&out.stdout).contains("HFK_OK"),
        "HFK genus-0 check FAILED: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(())
}

fn verify_cert_file(path: &PathBuf, python_exe: &str) -> Result<()> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("Reading {}", path.display()))?;
    let cert: Cert = serde_json::from_str(&text)
        .with_context(|| format!("Parsing {}", path.display()))?;

    // 1. Parse and validate start_pd
    let mut map = IndMap::from_pd(&cert.start_pd)
        .context("Invalid start_pd")?;

    // 2. Replay moves_to_witness
    for (i, mv) in cert.moves_to_witness.iter().enumerate() {
        map.apply_move(mv)
            .with_context(|| format!("Illegal move #{i} in moves_to_witness: {mv:?}"))?;
    }

    // 3. Verify exact match with witness_pd
    map.matches_witness_pd(&cert.witness_pd)
        .context("Witness PD mismatch")?;

    // 4. Verify k distinct crossing changes and apply them
    ensure!(
        cert.change_crossings.len() == cert.k,
        "Expected k={} crossing changes, got {}",
        cert.k,
        cert.change_crossings.len()
    );
    let uniq: HashSet<usize> = cert.change_crossings.iter().copied().collect();
    ensure!(uniq.len() == cert.k, "Duplicate crossing indices in change_crossings!");
    for &c in &cert.change_crossings {
        map.flip_crossing(c)
            .with_context(|| format!("Failed crossing change at {c}"))?;
    }

    // 5. Replay reduction_moves
    for (i, mv) in cert.reduction_moves.iter().enumerate() {
        map.apply_move(mv)
            .with_context(|| format!("Illegal move #{i} in reduction_moves: {mv:?}"))?;
    }

    // 6. Confirm unknot!
    match cert.confirmation_method.as_str() {
        "reidemeister_to_zero" => {
            ensure!(
                map.n() == 0,
                "Certificate claimed reidemeister_to_zero but {} crossings remain!",
                map.n()
            );
        }
        "hfk_genus_0" => {
            if map.n() > 0 {
                let final_pd = map.to_pd();
                verify_hfk_unknot(&final_pd, python_exe)?;
            }
        }
        other => bail!("Unknown confirmation_method: {other}"),
    }

    println!(
        "ACCEPTED {} (k={}, witness_n={}, moves_in={}, moves_red={}, method={})",
        cert.knot_name,
        cert.k,
        cert.witness_pd.len(),
        cert.moves_to_witness.len(),
        cert.reduction_moves.len(),
        cert.confirmation_method
    );
    let _ = &cert.reduced_pd;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: untwisted-checker [--python PATH] <cert1.json> [cert2.json ...]");
        std::process::exit(2);
    }
    let mut python_exe = ".venv\\Scripts\\python.exe".to_string();
    let mut files = Vec::new();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--python" && i + 1 < args.len() {
            python_exe = args[i + 1].clone();
            i += 2;
        } else {
            files.push(PathBuf::from(&args[i]));
            i += 1;
        }
    }
    for f in &files {
        verify_cert_file(f, &python_exe)?;
    }
    Ok(())
}

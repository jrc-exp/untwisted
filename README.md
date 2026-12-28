# `untwisted`

**High-throughput Rust, AVX-512, and CUDA unknotting-number search and independent verification engine.**

`untwisted` is a systems-engineered toolkit for discovering and certifying small unknotting sequences for prime knots and connected sums. It combines zero-allocation planar diagram rewriting, roofline Zen 5 AVX-512 and Blackwell CUDA algebraic screening kernels, L3-resident deduplication, Meet-in-the-Middle lookup, and a strictly isolated zero-shared-code certificate verifier.

- **Engine & Verifier:** [`crates/`](crates/) (standalone Rust + AVX-512 + CUDA workspace; `cargo test --workspace`).
- **Accompanying Manuscript & Proofs:** [`paper/main.pdf`](paper/main.pdf) (see [Mathematical Results & Manuscript](#mathematical-results--manuscript) below).

---

## Measured Performance

### 1. Kernel Micro-Benchmarks (*m* = 30 crossings)

Pinned single-core cycle measurements on AMD Ryzen 7 9800X3D (Zen 5 AVX-512, 96 MB L3) and device timings on NVIDIA RTX 5070 Ti (`sm_120`):

| Kernel (*m* = 30) | Scalar Rust (1T) | Zen 5 AVX-512 (1T) | RTX 5070 Ti CUDA |
|---|---:|---:|---:|
| **Goeritz FlipDet (*k* = 2)**<br><sub>435 pairs / diagram</sub> | 400M pairs/s<br><sub>1,088 ns</sub> | **3.42B pairs/s**<br><sub>127.2 ns · 1.34 cyc/pair · 8.6×</sub> | **28.42B pairs/s** |
| **Factored Goeritz (*k* = 3)**<br><sub>4,060 triples / diagram</sub> | 142M triples/s<br><sub>28.65 µs</sub> | **1.08B triples/s**<br><sub>3.76 µs · 4.19 cyc/triple · 7.6×</sub> | **42.64B triples/s** |
| **Schur-Complement (*k* = 5)**<br><sub>142,506 5-subsets / diagram</sub> | — | CPU fallback | **11.07B 5-subsets/s**<br><sub>9.12M in 0.82 ms</sub> |
| **Alexander Rank-2 Update**<br><sub>lazy check at *t* = 2, 3, 5</sub> | — | **18.2 ns / pair** | — |
| **L3 8-Way AVX-512 Dedup**<br><sub>64 MB L3-resident table</sub> | — | **5.47 ns / probe**<br><sub>~24 cycles</sub> | — |

### 2. End-to-End Search Benchmarks

21 benchmark 12–13 crossing prime knots × 20 random seeds each (420 runs, 5.0 s cap per run):

| Implementation | Solved (420 runs) | Median Time | Diagrams/s | Subsets/s | Speedup vs. Python |
|---|---:|---:|---:|---:|---:|
| Direct SnapPy (1T) | 9.5% (40) | > 5.00 s | 1.2 | 165 | — |
| Python Tait-Graph (1T) | 52.4% (220) | 2.243 s | 46.8 | 15.1K | 1.0× |
| **`untwisted` (1T, AVX-512)** | **96.9% (407)** | **16.9 ms** | **2,998** | **2.77M** | **133×** time · **183×** sub/s |
| **`untwisted` (8T, AVX-512)** | **100.0% (420)** | **37.4 ms** | **18,698** | **15.52M** | **1,025×** sub/s |

- **Correctness gate (`10_8`, *k* = 2, 20 seeds):** single-core `untwisted` achieved a **1.67 ms** median solve time (**37×** faster than the Python Tait-graph baseline and **823×** faster than direct SnapPy search).
- **Full open-knot sweep:** in **2.43 CPU-hours** on one desktop, `untwisted` screened **4,205** open KnotInfo knots (≤ 13 crossings) across **104.2 million** diagrams and **21.17 billion** crossing subsets, with 100% of certified hits independently replayed to 0 crossings by `untwisted-checker`.

---

## Architecture & Key Techniques

1. **Zero-Allocation 320-Byte `Copy` Planar Diagram (`crates/untwisted-core/src/diagram.rs`)**  
   Diagrams up to 64 crossings are stored as a fixed-size stack `Copy` struct (`partner: [u8; 256]` dart involution). Reidemeister moves (R1±, R2±, R3), flypes, pass moves, targeted cross-summand clasp pokes, and crossing changes (~3 ns) run with zero heap allocations and complete move logging.
2. **Roofline AVX-512 & CUDA Goeritz `FlipDet` (`crates/untwisted-core/src/goeritz.rs`, `crates/untwisted-cuda/kernels/flipdet.cu`)**  
   Selecting the smaller checkerboard class (dim *G* ≤ ⌊*m*/2⌋), the engine computes *G*<sup>−1</sup> and the flip-update matrix *M* (mod 2<sup>31</sup> − 1) once per diagram via vectorized Gauss–Jordan elimination, then screens all C(*m*, *k*) crossing *k*-subsets in *O*(1) arithmetic per subset using AVX-512 masked operations (`vpaddq {%k1}` with lazy Mersenne folding) on CPU and batched `k = 2, 3` and Schur-complement `k = 5` kernels on GPU.
3. **2-Nonzero Alexander Region-Matrix Update (`crates/untwisted-core/src/alexander.rs`)**  
   Flipping a single crossing *c* modifies only row *c* of the *n* × *n* Dehn/Alexander region matrix *A*(*t*) by a pure 2-entry vector (1 − *t*)(*e*<sub>*R*<sub>1</sub></sub> − *e*<sub>*R*<sub>3</sub></sub>) (up to row negation). For any Goeritz survivor, the orientation- and mirror-invariant fingerprint *F*(*t*) = Δ(*t*)Δ(*t*<sup>−1</sup>) (mod 2<sup>31</sup> − 1) at *t* ∈ {2, 3, 5} is evaluated lazily via a *k* × *k* determinant in **18.2 ns/pair**, filtering nearly all false positives before any Reidemeister reduction runs.
4. ***O*(1) Incremental Gordon–Litherland Signature Profiling (`crates/untwisted-core/src/goeritz.rs`)**  
   Computes the exact signature change for every single crossing flip across a diagram in a single pass, pruning signature-obstructed flips before copying or reducing diagrams.
5. **L3-Resident 8-Way AVX-512 Deduplication & Meet-in-the-Middle (`dedup.rs`, `mitm.rs`)**  
   64-byte cache-line hash buckets probed in one `_mm512_cmpeq_epi64_mask` instruction (**5.47 ns/probe** across a 64 MB table sized for L3 cache), combined with an L1/L2 Meet-in-the-Middle table over known *u* = 1 knots (`MitmU1Table`) and protected-crossing lifting so every hit yields a self-contained unknot certificate requiring no trusted tables.
6. **Sequential Gordian-Bridge Connected-Sum Search (`crates/untwisted-cli/src/subadd_bridge.rs`)**  
   Targets connected sums *K*<sub>1</sub> # *K*<sub>2</sub> by harvesting prime 1-flip intermediate bridge knots *M*<sub>1</sub> via active-tail splicing and a 40 ns connect-sum split detector, then running (*k* − 1)-change simultaneous and 2-hop searches on the highest-priority compact bridges.
7. **Strictly Isolated Certificate Verifier (`crates/untwisted-checker/`)**  
   A standalone binary with **zero shared code or crate dependencies** on `untwisted-core` or `untwisted-cuda`. It independently replays every logged planar move from the starting PD code through crossing changes to 0 crossings, verifying single-component topology and spherical Euler characteristic at every step.

---

## Building & Testing

Requires Rust (2024 edition). Run the mathematical-invariant test suite (verifying exact agreement between incremental Goeritz, Alexander rank-*k*, Gordon–Litherland signature profiling, virtual-R2 Sherman–Morrison updates, and direct recomputation):

```bash
cargo test --workspace
```

Build optimized binaries (`untwisted-cli`, `untwisted-checker`, `untwisted-reverse`):

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --profile perf --workspace
```

*(CUDA kernels in `untwisted-cuda` compile dynamically via NVRTC at runtime when a CUDA driver is available; CPU-only search and certificate verification require no GPU.)*

### Repository Layout

```text
├── crates/
│   ├── untwisted-core/         # Planar diagram, AVX-512 Goeritz FlipDet, Alexander rank-k, L3 dedup, MITM
│   ├── untwisted-cuda/         # CUDA FlipDet (k=2, k=3, k=5 Schur-complement) kernels
│   ├── untwisted-cli/          # Single-knot search & Sequential Gordian-Bridge CLI
│   ├── untwisted-checker/      # Strictly isolated zero-shared-code certificate verifier
│   └── untwisted-reverse/      # Reverse-Gordian connected-sum explorer
├── scripts/
│   └── verify_bridge_cert.py   # Independent Spherogram/SnapPy sequential certificate verifier
├── paper/
│   ├── main.pdf                # Compiled manuscript
│   ├── main.tex                # LaTeX source (+ counts.tex, sheets.tex)
│   ├── check_figures.py        # Audits all 211 drawn figures against anc/moves_*.json
│   ├── figs/                   # Vector PDF diagrams & TikZ sources
│   └── anc/                    # Move sequences (moves_*.json) and verification scripts
├── certificates/               # Verified 13-crossing KnotInfo diagrams & SnapPy checker
├── Cargo.toml
├── Cargo.lock
└── LICENSE                     # MIT
```

---

## Mathematical Results & Manuscript

Using the `untwisted` engine to find initial connected-sum witnesses—then lifting them to infinite families via cross-summand Osoinach annulus twists and proving matching four-dimensional lower bounds by hand via Nagel–Owens and Donaldson's theorem—we wrote up the accompanying manuscript:

> **Unknotting number is not additive for infinitely many knots of unknotting number one**  
> [`paper/main.pdf`](paper/main.pdf) (full proofs, tables, and move-by-move diagrams; LaTeX source in [`paper/main.tex`](paper/main.tex)).

### Summary of Main Theorems

Two knots *K* and *J* are *symbionts* if *u*(*K* # *J*) < *u*(*K*) + *u*(*J*). Previously, symbionts were known for only two knots of unknotting number one (4<sub>1</sub> and 3<sub>1</sub>). In Conway's notation *C*(*a*<sub>1</sub>, …, *a*<sub>*n*</sub>):

| Theorem | Summands (*K*, *J*) | *u*(*K*), *u*(*J*) | *u*(*K* # *J*) | First Examples |
|---|---|---:|---:|---|
| **1.1** | *A*<sub>*n*</sub> = *C*(*n*, 1, 1, 1, 2), *B*<sub>*m*</sub> = *C*(3, 2*m*, 1, 3)<br><sub>*m* ≥ 1, *n* ∈ {2*m*, 2*m* + 1}</sub> | 1, 3 | **3** (*c*\* = 3) | 7<sub>7</sub> # 9<sub>13</sub>, 8<sub>13</sub> # 9<sub>13</sub>, 9<sub>14</sub> # 11a<sub>341</sub> |
| **1.2(1)** | *A*'<sub>*n*</sub> = *C*(*n*, 2, 1, 2), *B*'<sub>*m*</sub> = *C*(4, 2*m*, 1, 1, 2)<br><sub>*m* ≥ 2, *n* ∈ {2*m*, 2*m* + 1}</sub> | 1, 3 | 2 or 3 | 9<sub>12</sub> # 12a<sub>254</sub>, 10<sub>7</sub> # 12a<sub>254</sub> |
| **1.2(2)** | *A*'<sub>2*m*−1</sub> = *C*(2*m* − 1, 2, 1, 2), *B*''<sub>*m*</sub> = *C*(5, 2*m* − 1, 1, 1, 1, 2)<br><sub>*m* ≥ 2</sub> | 1, 3 | 2 or 3 | 8<sub>11</sub> # 13a<sub>2761</sub> |
| **1.3** | 6<sub>2</sub> with *C*(4, 3, 2, 2*j*) (*j* ≠ 2)<br>7<sub>6</sub> with *C*(2*j* + 1, 4, 1, 1, 1, 1, 2)<br>3<sub>1</sub> with *C*(2*j* + 1, 1, 1, 1, 1, 1, 3, 4) | 1, 3 | 2 or 3 | 6<sub>2</sub> # 11a<sub>144</sub><br>7<sub>6</sub> # 13a<sub>2697</sub> |
| **1.4** | *E*<sub>*n*</sub> = *C*(4, *n*) (*n* ≥ 3), *F*<sub>*r*</sub> = *C*(3, *r*, 2, 1, 2)<br><sub>(*n*, *r*) = (2*m* + 1, 2*m*) or (2*m*, *r*) with *r* ∈ {2*m* − 1, 2*m*}</sub> | 2, 2 | **3**<sup>*</sup> (*c*\* = 3) | 7<sub>3</sub> # 10<sub>25</sub>, 8<sub>3</sub> # 11a<sub>224</sub>,<br>8<sub>3</sub> # 12a<sub>740</sub>, 9<sub>4</sub> # 12a<sub>740</sub> |

<sup>*</sup>*For even n = 2m in Theorem 1.4, u(E<sub>2m</sub> # F<sub>r</sub>) = c\*(E<sub>2m</sub> # F<sub>r</sub>) = 3 whenever m is not of the form 3x² + 2y² − y (in particular, for all m ≡ 2 (mod 3), including 8<sub>3</sub> # 11a<sub>224</sub> and 8<sub>3</sub> # 12a<sub>740</sub>); otherwise u ∈ {2, 3}.*

- **Infinitely many *u* = 1 symbionts:** Every *A*'<sub>*n*</sub> (*n* ≥ 0) and every *A*<sub>*n*</sub> (*n* ≥ 0, *n* ≠ 1) has a symbiont—covering all *u* = 1 two-bridge knots with double branched cover ±*L*(*p*, 8) except at most 6<sub>3</sub>.
- **Through 10 crossings (`145 / 249`):** Together with Brittenham–Hermiller's 92 knots, at least **145 of the 249** nontrivial prime knots through 10 crossings have a symbiont, including 9<sub>3</sub>, 10<sub>49</sub>, and 10<sub>142</sub>—closing **100%** of prime knots through 10 crossings whose unknotting number is known to be at least 3.

### Verifying the Manuscript & Figures

```bash
# 1. Pure Python (standard library only, ~10 s total)
cd paper/anc
python check_moves.py      # Replays all Reidemeister moves & crossing changes to 0 crossings (6 s)
python check_lattice.py    # Checks continued fractions, signatures, plumbings, and small embeddings (4 s)

# 2. SnapPy / Spherogram checks (pip install snappy database_knotinfo)
python check_family.py     # Verifies twisted diagrams match the Conway families for all parameters (10 s)
python check_signs.py      # Verifies mirror-image / signature conventions across families (~100 s)
python check_adjacency.py  # Reproduces the 145 / 249 prime-knot count through 10 crossings (~50 s)

# 3. Verify all 211 drawn figures in main.pdf against anc/moves_*.json
cd ..
python check_figures.py
```

### 13-Crossing KnotInfo Diagram Certificates

In addition to the connected-sum theorems above, [`certificates/`](certificates/) provides explicit, independently verifiable unknotting diagrams for five 13-crossing non-alternating knots whose ranges in KnotInfo (`database_knotinfo 2026.12.16`) can be narrowed:

| Knot | KnotInfo (`2026.12.16`) | Verified Upper Bound | Combined Range | Witness Crossings | Prior Upper-Bound Record |
|---|---:|---:|---:|---:|---|
| `13n_1669` | `[2, 4]` | *u* ≤ 3 | `[2, 3]` | 18 (3 changes) | Brittenham–Hermiller (`arXiv:2506.24088`) |
| `13n_780` | `[1, 3]` | *u* ≤ 2 | `[1, 2]` | 18 (2 changes) | Brittenham (`initialdata170515.txt`, `Kun12`) |
| `13n_2594` | `[1, 3]` | *u* ≤ 2 | **2** | 14 (2 changes) | Brittenham (`Kun12`); *u* ≥ 2 from DKT / Lee |
| `13n_2930` | `[1, 3]` | *u* ≤ 2 | **2** | 18 (2 changes) | Brittenham (`Kun12`); *u* ≥ 2 from DKT |
| `13n_2977` | `[1, 3]` | *u* ≤ 2 | **2** | 17 (2 changes) | Brittenham (`Kun12`); *u* ≥ 2 from DKT |

*Note: We do not claim priority on these five upper bounds; they are included with explicit planar diagrams and a one-command verifier to make KnotInfo updates straightforward to check:*

```bash
cd certificates
python check_knotinfo.py   # Verifies knot complement isometry & simplification to 0 crossings (< 30 s)
```

---

## AI Usage Disclosure

As declared in [`paper/main.pdf`](paper/main.pdf), large language models were used extensively in developing the search software, identifying infinite families, drafting proofs and verification scripts, and preparing the exposition. Every mathematical claim in the manuscript is backed by complete hand-written proofs and independently runnable verification scripts, and every computational upper bound is checked from raw planar diagrams by isolated verifiers.

## License

Code and ancillary scripts are released under the [MIT License](LICENSE).

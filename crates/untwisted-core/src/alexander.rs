//! Exact Alexander Region Matrix A(t) with our 2-nonzero Rank-1/2/3/k Matrix Determinant Lemma.
//!
//! v3 Upgrades:
//! - Zero-heap-allocation stack buffers (`MaybeUninit`) for both `A(t)` elimination and `A(t)^{-1}` storage
//! - Zen 5 AVX-512 vectorized Gauss-Jordan row scaling and elimination mod `P31 = 2^31 - 1`
//!
//! At every crossing `c`, flipping `c` (swapping over <-> under while keeping strand orientations)
//! modifies ONLY row `c` of the `n x n` Alexander Region Matrix `A(t)` by:
//!   - positive crossing: `(1 - t) * (e_{corner(u+1)} - e_{corner(u+3)})`  (negating row c)
//!   - negative crossing: `(t - 1) * (e_{corner(u+0)} - e_{corner(u+2)})`  (negating row c)
//!
//! Therefore `u_{a,b} = Delta_r_a^T * (A(t)^{-1})_{:, b}` costs ONLY ONE subtraction and ONE multiply!

use crate::diagram::{Diagram, MAX_N};
use crate::field::{P31, add_mod, inv_mod, mul_mod, neg_mod, sub_mod};

pub const ALEX_POINTS: [u32; 3] = [2, 3, 5];

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn row_elim_avx512(dst: *mut u32, src: *const u32, len: usize, factor: u32) {
    use crate::field::avx512::*;
    use std::arch::x86_64::*;
    unsafe {
        let vp = vp31();
        let vf = _mm512_set1_epi64(factor as i64);
        let mut j = 0usize;
        while j + 8 <= len {
            let vd = load_u32_x8(dst.add(j));
            let vs = load_u32_x8(src.add(j));
            let prod = mul_mod_x8(vf, vs, vp);
            let res = sub_mod_x8(vd, prod, vp);
            let packed = _mm512_cvtepi64_epi32(res);
            _mm256_storeu_si256(dst.add(j).cast(), packed);
            j += 8;
        }
        while j < len {
            let p = mul_mod(factor, *src.add(j));
            *dst.add(j) = sub_mod(*dst.add(j), p);
            j += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn row_scale_avx512(dst: *mut u32, len: usize, scale: u32) {
    use crate::field::avx512::*;
    use std::arch::x86_64::*;
    unsafe {
        let vp = vp31();
        let vs = _mm512_set1_epi64(scale as i64);
        let mut j = 0usize;
        while j + 8 <= len {
            let vd = load_u32_x8(dst.add(j));
            let res = mul_mod_x8(vd, vs, vp);
            let packed = _mm512_cvtepi64_epi32(res);
            _mm256_storeu_si256(dst.add(j).cast(), packed);
            j += 8;
        }
        while j < len {
            *dst.add(j) = mul_mod(*dst.add(j), scale);
            j += 1;
        }
    }
}

/// Single-point inverted Alexander Region Matrix `A(t)^{-1} mod P31` (zero heap allocation).
pub struct AlexPoint {
    pub n: usize,
    pub stride: usize,
    pub t: u32,
    pub det_a: u32,
    pub one_minus_t: u32,
    pub t_minus_1: u32,
    pub col_pos: [u8; MAX_N],
    pub col_neg: [u8; MAX_N],
    pub is_pos: [bool; MAX_N],
    /// `inv[row * stride + col]` = `A(t)^{-1}[row, col]` for `row, col < n`.
    pub inv: [u32; MAX_N * MAX_N],
}

impl AlexPoint {
    /// Build and invert `A(t) mod P31` for `diag` completely on stack with AVX-512.
    pub fn build(diag: &Diagram, t: u32) -> Option<Self> {
        let n = diag.num_crossings();
        if n == 0 || n > MAX_N {
            return None;
        }
        let (under_in, over_in) = diag.trace_orientation();
        let (corner_face, nf) = diag.compute_faces();
        debug_assert_eq!(nf, n + 2);
        let mut drop1 = corner_face[0];
        let mut drop2 = corner_face[3];
        if drop1 == drop2 {
            for c in 1..n {
                if corner_face[4 * c] != corner_face[4 * c + 3] {
                    drop1 = corner_face[4 * c];
                    drop2 = corner_face[4 * c + 3];
                    break;
                }
            }
        }
        if drop1 == drop2 {
            return None;
        }
        let mut col_of = [u8::MAX; MAX_N + 4];
        let mut ci = 0u8;
        for f in 0..nf {
            if f as u8 != drop1 && f as u8 != drop2 {
                col_of[f] = ci;
                ci += 1;
            }
        }
        debug_assert_eq!(ci as usize, n);

        let ns = ((n + 7) & !7).max(8).min(MAX_N);
        let aug_stride = 2 * ns;
        let mut aug_uninit = std::mem::MaybeUninit::<[u32; MAX_N * 128]>::uninit();
        let aug: &mut [u32] = unsafe {
            let ptr = aug_uninit.as_mut_ptr() as *mut u32;
            std::ptr::write_bytes(ptr, 0, n * aug_stride);
            std::slice::from_raw_parts_mut(ptr, n * aug_stride)
        };

        let neg_t = neg_mod(t);
        let neg_1 = P31 - 1;
        let mut col_pos = [u8::MAX; MAX_N];
        let mut col_neg = [u8::MAX; MAX_N];
        let mut is_pos = [false; MAX_N];

        for c in 0..n {
            let u = under_in[c] as usize;
            let o = over_in[c] as usize;
            let pos = o == ((u + 3) & 3);
            is_pos[c] = pos;
            let mut w = [0u32; 4];
            if pos {
                w[u] = t;
                w[(u + 1) & 3] = neg_1;
                w[(u + 2) & 3] = 1;
                w[(u + 3) & 3] = neg_t;
                col_pos[c] = col_of[corner_face[4 * c + ((u + 1) & 3)] as usize];
                col_neg[c] = col_of[corner_face[4 * c + ((u + 3) & 3)] as usize];
            } else {
                w[u] = 1;
                w[(u + 1) & 3] = neg_t;
                w[(u + 2) & 3] = t;
                w[(u + 3) & 3] = neg_1;
                col_pos[c] = col_of[corner_face[4 * c + u] as usize];
                col_neg[c] = col_of[corner_face[4 * c + ((u + 2) & 3)] as usize];
            }
            let r_off = c * aug_stride;
            for q in 0..4 {
                let col = col_of[corner_face[4 * c + q] as usize];
                if col != u8::MAX {
                    let idx = r_off + col as usize;
                    aug[idx] = add_mod(aug[idx], w[q]);
                }
            }
            aug[r_off + ns + c] = 1;
        }

        #[cfg(target_arch = "x86_64")]
        let use_avx512 = is_x86_feature_detected!("avx512f");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx512 = false;

        let mut det = 1u32;
        for col in 0..n {
            let mut piv = col;
            while piv < n && aug[piv * aug_stride + col] == 0 {
                piv += 1;
            }
            if piv == n {
                return None;
            }
            if piv != col {
                let (lo, hi) = (col * aug_stride, piv * aug_stride);
                for j in col..aug_stride {
                    aug.swap(lo + j, hi + j);
                }
                det = neg_mod(det);
            }
            let piv_off = col * aug_stride;
            let d = aug[piv_off + col];
            det = mul_mod(det, d);
            let dinv = inv_mod(d);
            if use_avx512 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    row_scale_avx512(aug.as_mut_ptr().add(piv_off + col), n - col, dinv);
                    row_scale_avx512(aug.as_mut_ptr().add(piv_off + ns), n, dinv);
                }
            } else {
                for j in col..n {
                    aug[piv_off + j] = mul_mod(aug[piv_off + j], dinv);
                }
                for j in 0..n {
                    aug[piv_off + ns + j] = mul_mod(aug[piv_off + ns + j], dinv);
                }
            }

            for r in 0..n {
                if r == col {
                    continue;
                }
                let r_off = r * aug_stride;
                let f = aug[r_off + col];
                if f == 0 {
                    continue;
                }
                aug[r_off + col] = 0;
                if use_avx512 {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        let base = aug.as_mut_ptr();
                        row_elim_avx512(
                            base.add(r_off + col + 1),
                            base.add(piv_off + col + 1),
                            n - col - 1,
                            f,
                        );
                        row_elim_avx512(base.add(r_off + ns), base.add(piv_off + ns), n, f);
                    }
                } else {
                    for j in (col + 1)..n {
                        aug[r_off + j] = sub_mod(aug[r_off + j], mul_mod(f, aug[piv_off + j]));
                    }
                    for j in 0..n {
                        aug[r_off + ns + j] =
                            sub_mod(aug[r_off + ns + j], mul_mod(f, aug[piv_off + ns + j]));
                    }
                }
            }
        }

        let mut out_uninit = std::mem::MaybeUninit::<Self>::uninit();
        let out = unsafe {
            let p = out_uninit.as_mut_ptr();
            (*p).n = n;
            (*p).stride = ns;
            (*p).t = t;
            (*p).det_a = det;
            (*p).one_minus_t = sub_mod(1, t);
            (*p).t_minus_1 = sub_mod(t, 1);
            (*p).col_pos = col_pos;
            (*p).col_neg = col_neg;
            (*p).is_pos = is_pos;
            for r in 0..n {
                let dst = (*p).inv.as_mut_ptr().add(r * ns);
                let src = aug.as_ptr().add(r * aug_stride + ns);
                std::ptr::copy_nonoverlapping(src, dst, n);
            }
            out_uninit.assume_init()
        };
        Some(out)
    }

    /// Compute `U_{a, b} = Delta_r_a^T * (A^{-1})_{:, b} mod P31` in 1 subtraction + 1 multiply!
    #[inline(always)]
    pub fn u_entry(&self, a: usize, b: usize) -> u32 {
        let cp = self.col_pos[a];
        let cn = self.col_neg[a];
        let vp = if cp != u8::MAX {
            self.inv[cp as usize * self.stride + b]
        } else {
            0
        };
        let vn = if cn != u8::MAX {
            self.inv[cn as usize * self.stride + b]
        } else {
            0
        };
        let diff = sub_mod(vp, vn);
        let scale = if self.is_pos[a] {
            self.one_minus_t
        } else {
            self.t_minus_1
        };
        mul_mod(scale, diff)
    }

    #[inline(always)]
    pub fn det_after_1(&self, a: usize) -> u32 {
        let f = add_mod(1, self.u_entry(a, a));
        neg_mod(mul_mod(self.det_a, f))
    }

    #[inline(always)]
    pub fn det_after_2(&self, a: usize, b: usize) -> u32 {
        let u00 = add_mod(1, self.u_entry(a, a));
        let u01 = self.u_entry(a, b);
        let u10 = self.u_entry(b, a);
        let u11 = add_mod(1, self.u_entry(b, b));
        let f = sub_mod(mul_mod(u00, u11), mul_mod(u01, u10));
        mul_mod(self.det_a, f)
    }

    pub fn det_after_k(&self, subset: &[usize]) -> u32 {
        let k = subset.len();
        let mut mat = [[0u32; 8]; 8];
        for i in 0..k {
            for j in 0..k {
                let u = self.u_entry(subset[i], subset[j]);
                mat[i][j] = if i == j { add_mod(1, u) } else { u };
            }
        }
        let mut det = 1u32;
        for col in 0..k {
            let mut piv = col;
            while piv < k && mat[piv][col] == 0 {
                piv += 1;
            }
            if piv == k {
                return 0;
            }
            if piv != col {
                mat.swap(col, piv);
                det = neg_mod(det);
            }
            let d = mat[col][col];
            det = mul_mod(det, d);
            let dinv = inv_mod(d);
            for r in (col + 1)..k {
                let f = mul_mod(mat[r][col], dinv);
                if f == 0 {
                    continue;
                }
                for j in (col + 1)..k {
                    mat[r][j] = sub_mod(mat[r][j], mul_mod(f, mat[col][j]));
                }
            }
        }
        let res = mul_mod(self.det_a, det);
        if (k & 1) == 1 { neg_mod(res) } else { res }
    }
}

/// Pair `(A(t)^{-1}, A(t^{-1})^{-1})` for evaluating exact invariant `F(t) = Delta(t)*Delta(1/t) mod P31`.
pub struct AlexPair {
    pub pos: AlexPoint,
    pub inv: AlexPoint,
}

impl AlexPair {
    pub fn build(diag: &Diagram, t: u32) -> Option<Self> {
        let tinv = inv_mod(t);
        let pos = AlexPoint::build(diag, t)?;
        let inv = AlexPoint::build(diag, tinv)?;
        Some(Self { pos, inv })
    }

    #[inline(always)]
    pub fn base_f(&self) -> u32 {
        mul_mod(self.pos.det_a, self.inv.det_a)
    }

    #[inline(always)]
    pub fn f_after_1(&self, a: usize) -> u32 {
        mul_mod(self.pos.det_after_1(a), self.inv.det_after_1(a))
    }

    #[inline(always)]
    pub fn f_after_2(&self, a: usize, b: usize) -> u32 {
        mul_mod(self.pos.det_after_2(a, b), self.inv.det_after_2(a, b))
    }

    #[inline]
    pub fn f_after_k(&self, subset: &[usize]) -> u32 {
        mul_mod(self.pos.det_after_k(subset), self.inv.det_after_k(subset))
    }
}

/// Lazy multi-point Alexander screener `(t = 2, 3, 5)`.
pub struct LazyAlexScreener<'a> {
    diag: &'a Diagram,
    pairs: [Option<Option<Box<AlexPair>>>; 3],
}

impl<'a> LazyAlexScreener<'a> {
    #[inline]
    pub fn new(diag: &'a Diagram) -> Self {
        Self {
            diag,
            pairs: [None, None, None],
        }
    }

    #[inline]
    fn get_pair(&mut self, idx: usize) -> Option<&AlexPair> {
        if self.pairs[idx].is_none() {
            self.pairs[idx] = Some(AlexPair::build(self.diag, ALEX_POINTS[idx]).map(Box::new));
        }
        self.pairs[idx].as_ref().unwrap().as_deref()
    }

    #[inline]
    pub fn could_be_unknot(&mut self, subset: &[usize]) -> bool {
        for idx in 0..3 {
            if let Some(pair) = self.get_pair(idx) {
                let f = match subset.len() {
                    1 => pair.f_after_1(subset[0]),
                    2 => pair.f_after_2(subset[0], subset[1]),
                    _ => pair.f_after_k(subset),
                };
                if f != 1 {
                    return false;
                }
            }
        }
        true
    }

    pub fn fingerprint_after(&mut self, subset: &[usize]) -> Option<[u32; 3]> {
        let mut out = [0u32; 3];
        for idx in 0..3 {
            let pair = self.get_pair(idx)?;
            out[idx] = match subset.len() {
                1 => pair.f_after_1(subset[0]),
                2 => pair.f_after_2(subset[0], subset[1]),
                _ => pair.f_after_k(subset),
            };
        }
        Some(out)
    }
}

pub fn direct_fingerprint(diag: &Diagram) -> Option<[u32; 3]> {
    if diag.num_crossings() == 0 {
        return Some([1, 1, 1]);
    }
    let mut out = [0u32; 3];
    for (idx, &t) in ALEX_POINTS.iter().enumerate() {
        let pair = AlexPair::build(diag, t)?;
        out[idx] = pair.base_f();
    }
    Some(out)
}

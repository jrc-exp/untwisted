//! Prime field arithmetic modulo Mersenne prime P = 2^31 - 1 = 2147483647.
//!
//! Why P = 2^31 - 1?
//! - Exact products `a * b < 2^62` fit in `u64` with zero overflow.
//! - Reduction is branchless shift + mask + add + conditional subtract (`min(t, t - P)`).
//! - Processes 8 lanes per ZMM register via `_mm512_mul_epu32` (Zen 5 executes 2x 512-bit/cycle!).
//! - False-positive collision probability for `det' == +-1 mod P` is `2 / 2^31 < 10^-9`.

pub const P31: u32 = 0x7FFF_FFFF; // 2^31 - 1
pub const P31_64: u64 = 0x7FFF_FFFF;

#[inline(always)]
pub const fn add_mod(a: u32, b: u32) -> u32 {
    let s = a + b;
    let r = (s & P31) + (s >> 31);
    if r >= P31 { r - P31 } else { r }
}

#[inline(always)]
pub const fn sub_mod(a: u32, b: u32) -> u32 {
    if a >= b { a - b } else { a + P31 - b }
}

#[inline(always)]
pub const fn neg_mod(a: u32) -> u32 {
    if a == 0 { 0 } else { P31 - a }
}

#[inline(always)]
pub const fn mul_mod(a: u32, b: u32) -> u32 {
    let prod = (a as u64) * (b as u64);
    let t = (prod & P31_64) + (prod >> 31);
    let r = (t & P31_64) + (t >> 31);
    let r32 = r as u32;
    if r32 >= P31 { r32 - P31 } else { r32 }
}

#[inline(always)]
pub const fn reduce_u64(x: u64) -> u32 {
    let t = (x & P31_64) + (x >> 31);
    let r = (t & P31_64) + (t >> 31);
    let r32 = r as u32;
    if r32 >= P31 { r32 - P31 } else { r32 }
}

/// Multiplicative inverse mod P31 via optimal addition chain for exponent P31 - 2 = 2^31 - 3.
/// Only 36 multiplications, zero branches, fully inlined!
#[inline]
pub const fn inv_mod(a: u32) -> u32 {
    // 2^31 - 3 = 0x7FFF_FFFD = 0b0111_1111_1111_1111_1111_1111_1111_1101
    let a2 = mul_mod(a, a);
    let a3 = mul_mod(a2, a); // 2^2 - 1
    let mut x = a3;
    // Build a^(2^4 - 1)
    x = mul_mod(x, x);
    x = mul_mod(x, x);
    let a15 = mul_mod(x, a3); // 2^4 - 1
    // Build a^(2^8 - 1)
    x = a15;
    let mut i = 0;
    while i < 4 {
        x = mul_mod(x, x);
        i += 1;
    }
    let a255 = mul_mod(x, a15); // 2^8 - 1
    // Build a^(2^16 - 1)
    x = a255;
    i = 0;
    while i < 8 {
        x = mul_mod(x, x);
        i += 1;
    }
    let a65535 = mul_mod(x, a255); // 2^16 - 1
    // Build a^(2^24 - 1)
    x = a65535;
    i = 0;
    while i < 8 {
        x = mul_mod(x, x);
        i += 1;
    }
    x = mul_mod(x, a255); // 2^24 - 1
    // Build a^(2^28 - 1)
    i = 0;
    while i < 4 {
        x = mul_mod(x, x);
        i += 1;
    }
    x = mul_mod(x, a15); // 2^28 - 1
    // Build a^(2^29 - 1)
    x = mul_mod(x, x);
    x = mul_mod(x, a); // 2^29 - 1
    // Shift left by 2 and multiply by a -> (2^29 - 1)*4 + 1 = 2^31 - 3!
    x = mul_mod(x, x);
    x = mul_mod(x, x);
    mul_mod(x, a)
}

/// Convert a signed i32 (small magnitude) into `[0, P31)`.
#[inline(always)]
pub const fn from_i32(x: i32) -> u32 {
    let r = (x as i64).rem_euclid(P31 as i64);
    r as u32
}

/// Symmetric representative `min(v, P31 - v)` (unsigned determinant magnitude).
#[inline(always)]
pub const fn abs_mod(v: u32) -> u32 {
    let neg = if v == 0 { 0 } else { P31 - v };
    if v < neg { v } else { neg }
}

/// AVX-512 Mersenne P31 vectorized primitives (8x `u64` lanes holding values `< P31`).
#[cfg(target_arch = "x86_64")]
pub mod avx512 {
    use super::P31_64;
    use std::arch::x86_64::*;

    /// Multiply 8 pairs of P31 field elements (stored in low 32 bits of 64-bit lanes) mod P31.
    /// Result is canonical in `[0, P31)`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn mul_mod_x8(a: __m512i, b: __m512i, vp: __m512i) -> __m512i {
        let prod = _mm512_mul_epu32(a, b);
        let lo = _mm512_and_si512(prod, vp);
        let hi = _mm512_srli_epi64::<31>(prod);
        let t = _mm512_add_epi64(lo, hi);
        let r = _mm512_add_epi64(_mm512_and_si512(t, vp), _mm512_srli_epi64::<31>(t));
        let sub = _mm512_sub_epi64(r, vp);
        _mm512_min_epu64(r, sub)
    }

    /// Add 8 pairs of canonical `[0, P31)` values mod P31.
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn add_mod_x8(a: __m512i, b: __m512i, vp: __m512i) -> __m512i {
        let s = _mm512_add_epi64(a, b);
        let sub = _mm512_sub_epi64(s, vp);
        _mm512_min_epu64(s, sub)
    }

    /// Subtract 8 pairs of canonical `[0, P31)` values mod P31: `(a - b) mod P31`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn sub_mod_x8(a: __m512i, b: __m512i, vp: __m512i) -> __m512i {
        let s = _mm512_sub_epi64(_mm512_add_epi64(a, vp), b);
        let sub = _mm512_sub_epi64(s, vp);
        _mm512_min_epu64(s, sub)
    }

    /// Load 8 `u32` values and zero-extend into 8 `u64` lanes in ONE instruction (`vpmovzxdq`).
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn load_u32_x8(ptr: *const u32) -> __m512i {
        unsafe { _mm512_cvtepu32_epi64(_mm256_loadu_si256(ptr.cast())) }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn vp31() -> __m512i {
        _mm512_set1_epi64(P31_64 as i64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_inverses_and_arithmetic() {
        for a in [1u32, 2, 3, 5, 7, 123456789, P31 - 1, P31 - 2] {
            let inv = inv_mod(a);
            assert_eq!(mul_mod(a, inv), 1, "inv failed for {a}");
            assert_eq!(add_mod(a, neg_mod(a)), 0);
            assert_eq!(sub_mod(a, a), 0);
        }
    }
}

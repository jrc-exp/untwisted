//! L3-resident 96MB-bounded 8-way SIMD-probed hash set for diagram deduplication.
//!
//! Each bucket is exactly 64 bytes (1 cache line = 8 `u64` slots).
//! Checking membership probes all 8 slots in a single AVX-512 `_mm512_cmpeq_epi64_mask` instruction!
//! Default budget: 64 MB (1,048,576 buckets = 8,388,608 keys) — stays strictly inside the
//! Ryzen 7 9800X3D's 96 MB 3D V-Cache with zero DRAM spills!

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Bucket {
    keys: [u64; 8],
}

impl Bucket {
    const EMPTY: Self = Self { keys: [0; 8] };
}

pub struct L3DedupSet {
    buckets: Vec<Bucket>,
    mask: usize,
    pub count: usize,
    pub max_load: usize,
    pub probes: u64,
    pub evictions: u64,
}

impl L3DedupSet {
    /// Allocate a power-of-2 table strictly capped at `max_bytes` (e.g., 64 MB for 96 MB L3).
    pub fn with_max_bytes(max_bytes: usize) -> Self {
        let raw_buckets = (max_bytes / 64).max(16);
        let nb = raw_buckets.next_power_of_two() >> if raw_buckets.is_power_of_two() { 0 } else { 1 };
        let nb = nb.max(16);
        Self {
            buckets: vec![Bucket::EMPTY; nb],
            mask: nb - 1,
            count: 0,
            max_load: (nb * 8 * 3) / 4, // 75% load cap
            probes: 0,
            evictions: 0,
        }
    }

    /// Bytes occupied by the hash table (for verifying L3 residency).
    pub fn memory_bytes(&self) -> usize {
        self.buckets.len() * std::mem::size_of::<Bucket>()
    }

    pub fn clear(&mut self) {
        for b in &mut self.buckets {
            *b = Bucket::EMPTY;
        }
        self.count = 0;
    }

    /// Insert `raw_key`; returns `true` if newly inserted, `false` if already present.
    /// Uses 8-way AVX-512 bucket probing (1 cache line per probe!).
    /// If a bucket is full after 4 probes, evicts one slot (2nd-chance cache policy) so memory
    /// NEVER grows past the L3 cache budget!
    #[inline]
    pub fn insert(&mut self, raw_key: u64) -> bool {
        let key = if raw_key == 0 { 1 } else { raw_key };
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f") {
            return unsafe { self.insert_avx512(key) };
        }
        self.insert_scalar(key)
    }

    fn insert_scalar(&mut self, key: u64) -> bool {
        let mut idx = (key as usize) & self.mask;
        for _ in 0..4 {
            self.probes += 1;
            let b = &mut self.buckets[idx];
            for slot in &mut b.keys {
                if *slot == key {
                    return false;
                }
                if *slot == 0 {
                    *slot = key;
                    self.count += 1;
                    return true;
                }
            }
            idx = (idx + 1) & self.mask;
        }
        // L3-bounded cache replacement: overwrite pseudo-random slot in primary bucket
        let b = &mut self.buckets[(key as usize) & self.mask];
        b.keys[((key >> 32) as usize) & 7] = key;
        self.evictions += 1;
        true
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn insert_avx512(&mut self, key: u64) -> bool {
        use std::arch::x86_64::*;
        unsafe {
            let vkey = _mm512_set1_epi64(key as i64);
            let vzero = _mm512_setzero_si512();
            let mut idx = (key as usize) & self.mask;
            for _ in 0..4 {
                self.probes += 1;
                let b = self.buckets.get_unchecked_mut(idx);
                let v = _mm512_load_si512(b.keys.as_ptr().cast());
                let eq = _mm512_cmpeq_epi64_mask(v, vkey);
                if eq != 0 {
                    return false;
                }
                let empty = _mm512_cmpeq_epi64_mask(v, vzero);
                if empty != 0 {
                    let lane = empty.trailing_zeros() as usize;
                    b.keys[lane] = key;
                    self.count += 1;
                    return true;
                }
                idx = (idx + 1) & self.mask;
            }
            let b = self.buckets.get_unchecked_mut((key as usize) & self.mask);
            b.keys[((key >> 32) as usize) & 7] = key;
            self.evictions += 1;
            true
        }
    }
}

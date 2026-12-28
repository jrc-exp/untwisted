// Blackwell sm_120 CUDA kernels for batched Goeritz FlipDet (k=2, k=3, k=5) modulo P = 2^31 - 1.
//
// Each diagram in a batch occupies a compact slot in device memory (or shared memory per CTA!):
//   m        : u32 (<= 64)
//   inv_det  : u32 (det(G)^{-1} mod P)
//   x[64]    : u32
//   eta[64]  : i32 (+1 or -1)
//   M[64*64] : u32 (symmetric Goeritz quadratic form)
//
// Note: 64*64*4 = 16 KB per diagram -> fits ENTIRELY inside Blackwell's 228 KB shared memory!
// Every thread in a CTA reads `M`, `x`, `eta` from zero-bank-conflict L1/SMEM!

#define P31 2147483647u

__device__ __forceinline__ unsigned int add_mod(unsigned int a, unsigned int b) {
    unsigned int s = a + b;
    unsigned int r = (s & P31) + (s >> 31);
    return (r >= P31) ? (r - P31) : r;
}

__device__ __forceinline__ unsigned int sub_mod(unsigned int a, unsigned int b) {
    return (a >= b) ? (a - b) : (a + P31 - b);
}

__device__ __forceinline__ unsigned int neg_mod(unsigned int a) {
    return (a == 0u) ? 0u : (P31 - a);
}

__device__ __forceinline__ unsigned int mul_mod(unsigned int a, unsigned int b) {
    unsigned long long prod = (unsigned long long)a * (unsigned long long)b;
    unsigned long long t = (prod & (unsigned long long)P31) + (prod >> 31);
    unsigned long long r = (t & (unsigned long long)P31) + (t >> 31);
    unsigned int r32 = (unsigned int)r;
    return (r32 >= P31) ? (r32 - P31) : r32;
}

__device__ __forceinline__ unsigned int inv_mod(unsigned int a) {
    // Optimal addition chain for a^(2^31 - 3) mod P31
    unsigned int a2 = mul_mod(a, a);
    unsigned int a3 = mul_mod(a2, a);
    unsigned int x = mul_mod(mul_mod(a3, a3), a3);
    x = mul_mod(a3, a3); x = mul_mod(x, x);
    unsigned int a15 = mul_mod(x, a3);
    x = a15;
    #pragma unroll
    for (int i = 0; i < 4; ++i) x = mul_mod(x, x);
    unsigned int a255 = mul_mod(x, a15);
    x = a255;
    #pragma unroll
    for (int i = 0; i < 8; ++i) x = mul_mod(x, x);
    unsigned int a65535 = mul_mod(x, a255);
    x = a65535;
    #pragma unroll
    for (int i = 0; i < 8; ++i) x = mul_mod(x, x);
    x = mul_mod(x, a255);
    #pragma unroll
    for (int i = 0; i < 4; ++i) x = mul_mod(x, x);
    x = mul_mod(x, a15);
    x = mul_mod(mul_mod(x, x), a);
    x = mul_mod(x, x);
    x = mul_mod(x, x);
    return mul_mod(x, a);
}

struct GpuGoeritz {
    unsigned int m;
    unsigned int n_pos;
    unsigned int allowed_p_mask;
    unsigned int inv_det;
    unsigned int x[64];
    int eta[64];
    unsigned int M[64 * 64];
};

struct GpuHit {
    unsigned int diag_idx;
    unsigned int packed_indices; // up to 5 x 6-bit indices = 30 bits!
};

// Batched k=2 unknot screener: 1 CTA (256 threads) per diagram!
// Loads x[64], eta[64], M[m*64] into shared memory, tests all C(m,2) pairs in parallel!
extern "C" __global__ void screen_k2_batch(
    const GpuGoeritz* __restrict__ batch,
    unsigned int batch_len,
    GpuHit* __restrict__ hits,
    unsigned int* __restrict__ hit_count,
    unsigned int max_hits
) {
    unsigned int bid = blockIdx.x;
    if (bid >= batch_len) return;

    __shared__ unsigned int s_x[64];
    __shared__ int s_eta[64];
    __shared__ unsigned int s_M[64 * 64];

    const GpuGoeritz* g = &batch[bid];
    unsigned int m = g->m;
    unsigned int n_pos = g->n_pos;
    unsigned int pmask = g->allowed_p_mask;
    unsigned int tpos = g->inv_det;
    unsigned int tneg = neg_mod(tpos);

    for (unsigned int i = threadIdx.x; i < m; i += blockDim.x) {
        s_x[i] = g->x[i];
        s_eta[i] = g->eta[i];
    }
    unsigned int total_m = m * 64u;
    for (unsigned int i = threadIdx.x; i < total_m; i += blockDim.x) {
        s_M[i] = g->M[i];
    }
    __syncthreads();

    unsigned int total_pairs = (m * (m - 1u)) >> 1;
    // Map flat index -> (a, b) with 0 <= a < b < m
    for (unsigned int idx = threadIdx.x; idx < total_pairs; idx += blockDim.x) {
        // Closed-form triangular inversion
        unsigned int a = 0;
        unsigned int rem = idx;
        // Since m <= 64, fast loop or sqrt
        while (rem >= (m - 1u - a)) {
            rem -= (m - 1u - a);
            a++;
        }
        unsigned int b = a + 1u + rem;
        unsigned int p_ab = ((a < n_pos) ? 1u : 0u) + ((b < n_pos) ? 1u : 0u);
        if (((pmask >> p_ab) & 1u) == 0u) continue;
        unsigned int mab = s_M[a * 64u + b];
        unsigned int mab2 = mul_mod(mab, mab);
        unsigned int s = (s_eta[a] == s_eta[b]) ? 4u : (P31 - 4u);
        unsigned int f = sub_mod(mul_mod(s_x[a], s_x[b]), mul_mod(s, mab2));
        if (f == tpos || f == tneg) {
            unsigned int pos = atomicAdd(hit_count, 1u);
            if (pos < max_hits) {
                hits[pos].diag_idx = bid;
                hits[pos].packed_indices = (a & 63u) | ((b & 63u) << 6);
            }
        }
    }
}

// Batched k=3 unknot screener: 1 CTA (256 threads) per diagram!
// Uses our algebraic factorization for fixed (a, b) across all c!
extern "C" __global__ void screen_k3_batch(
    const GpuGoeritz* __restrict__ batch,
    unsigned int batch_len,
    GpuHit* __restrict__ hits,
    unsigned int* __restrict__ hit_count,
    unsigned int max_hits
) {
    unsigned int bid = blockIdx.x;
    if (bid >= batch_len) return;

    __shared__ unsigned int s_x[64];
    __shared__ int s_eta[64];
    __shared__ unsigned int s_M[64 * 64];

    const GpuGoeritz* g = &batch[bid];
    unsigned int m = g->m;
    unsigned int n_pos = g->n_pos;
    unsigned int pmask = g->allowed_p_mask;
    unsigned int tpos = g->inv_det;
    unsigned int tneg = neg_mod(tpos);

    for (unsigned int i = threadIdx.x; i < m; i += blockDim.x) {
        s_x[i] = g->x[i];
        s_eta[i] = g->eta[i];
    }
    for (unsigned int i = threadIdx.x; i < m * 64u; i += blockDim.x) {
        s_M[i] = g->M[i];
    }
    __syncthreads();

    unsigned int total_pairs = (m * (m - 1u)) >> 1;
    for (unsigned int idx = threadIdx.x; idx < total_pairs; idx += blockDim.x) {
        unsigned int a = 0;
        unsigned int rem = idx;
        while (rem >= (m - 1u - a)) {
            rem -= (m - 1u - a);
            a++;
        }
        unsigned int b = a + 1u + rem;
        if (b + 1u >= m) continue;

        unsigned int p_ab = ((a < n_pos) ? 1u : 0u) + ((b < n_pos) ? 1u : 0u);
        bool allow_c_pos = ((pmask >> (p_ab + 1u)) & 1u) != 0u;
        bool allow_c_neg = ((pmask >> p_ab) & 1u) != 0u;
        unsigned int c_pos_lo = b + 1u;
        unsigned int c_pos_hi = (n_pos < m) ? n_pos : m;
        unsigned int c_neg_lo = (b + 1u > n_pos) ? (b + 1u) : n_pos;
        unsigned int c_neg_hi = m;
        bool has_pos = allow_c_pos && (c_pos_lo < c_pos_hi);
        bool has_neg = allow_c_neg && (c_neg_lo < c_neg_hi);
        if (!has_pos && !has_neg) continue;

        unsigned int xa = s_x[a], xb = s_x[b];
        int ea = s_eta[a], eb = s_eta[b];
        unsigned int mab = s_M[a * 64u + b];
        unsigned int s_ab = (ea == eb) ? 4u : (P31 - 4u);
        unsigned int d_ab = sub_mod(mul_mod(xa, xb), mul_mod(s_ab, mul_mod(mab, mab)));
        unsigned int a_ab = mul_mod((ea > 0) ? 4u : (P31 - 4u), xb);
        unsigned int b_ab = mul_mod((eb > 0) ? 4u : (P31 - 4u), xa);
        unsigned int c_ab = mul_mod((ea == eb) ? 16u : (P31 - 16u), mab);

        if (has_pos) {
            for (unsigned int c = c_pos_lo; c < c_pos_hi; ++c) {
                unsigned int mac = s_M[a * 64u + c];
                unsigned int mbc = s_M[b * 64u + c];
                unsigned int inner = add_mod(
                    mul_mod(mac, add_mod(mul_mod(a_ab, mac), mul_mod(c_ab, mbc))),
                    mul_mod(b_ab, mul_mod(mbc, mbc))
                );
                unsigned int f = (s_eta[c] > 0)
                    ? sub_mod(mul_mod(d_ab, s_x[c]), inner)
                    : add_mod(mul_mod(d_ab, s_x[c]), inner);
                if (f == tpos || f == tneg) {
                    unsigned int pos = atomicAdd(hit_count, 1u);
                    if (pos < max_hits) {
                        hits[pos].diag_idx = bid;
                        hits[pos].packed_indices = (a & 63u) | ((b & 63u) << 6) | ((c & 63u) << 12);
                    }
                }
            }
        }
        if (has_neg) {
            for (unsigned int c = c_neg_lo; c < c_neg_hi; ++c) {
                unsigned int mac = s_M[a * 64u + c];
                unsigned int mbc = s_M[b * 64u + c];
                unsigned int inner = add_mod(
                    mul_mod(mac, add_mod(mul_mod(a_ab, mac), mul_mod(c_ab, mbc))),
                    mul_mod(b_ab, mul_mod(mbc, mbc))
                );
                unsigned int f = (s_eta[c] > 0)
                    ? sub_mod(mul_mod(d_ab, s_x[c]), inner)
                    : add_mod(mul_mod(d_ab, s_x[c]), inner);
                if (f == tpos || f == tneg) {
                    unsigned int pos = atomicAdd(hit_count, 1u);
                    if (pos < max_hits) {
                        hits[pos].diag_idx = bid;
                        hits[pos].packed_indices = (a & 63u) | ((b & 63u) << 6) | ((c & 63u) << 12);
                    }
                }
            }
        }
    }
}

// High-throughput k=5 Schur-complement screener for ONE diagram (or batch of diagrams) on Blackwell!
// Grid = (num_triples_blocks, batch_len): each thread owns one triple (a,b,c), inverts 3x3 block A3,
// and sweeps ALL pairs (d, e) with c < d < e < m in shared-memory K[m][m]!
extern "C" __global__ void screen_k5_schur(
    const GpuGoeritz* __restrict__ batch,
    unsigned int batch_len,
    GpuHit* __restrict__ hits,
    unsigned int* __restrict__ hit_count,
    unsigned int max_hits
) {
    unsigned int bid = blockIdx.y;
    if (bid >= batch_len) return;

    __shared__ unsigned int s_K[64 * 64]; // K[i][j] = (-2*eta[j]*M[i][j]) mod P31, K[i][i] = x[i]

    const GpuGoeritz* g = &batch[bid];
    unsigned int m = g->m;
    unsigned int tpos = g->inv_det;
    unsigned int tneg = neg_mod(tpos);

    for (unsigned int idx = threadIdx.x; idx < m * m; idx += blockDim.x) {
        unsigned int i = idx / m;
        unsigned int j = idx % m;
        if (i == j) {
            s_K[i * 64u + j] = g->x[i];
        } else {
            unsigned int mv = g->M[i * 64u + j];
            unsigned int two_m = add_mod(mv, mv);
            s_K[i * 64u + j] = (g->eta[j] > 0) ? neg_mod(two_m) : two_m;
        }
    }
    __syncthreads();

    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total_triples = (m * (m - 1u) * (m - 2u)) / 6u;
    if (tid >= total_triples) return;

    // Decode tid -> (a, b, c) with 0 <= a < b < c < m
    unsigned int a = 0, rem = tid;
    while (true) {
        unsigned int rem_n = m - 1u - a;
        unsigned int cnt = (rem_n * (rem_n - 1u)) >> 1;
        if (rem < cnt) break;
        rem -= cnt;
        a++;
    }
    unsigned int b = a + 1u;
    while (true) {
        unsigned int cnt = m - 1u - b;
        if (rem < cnt) break;
        rem -= cnt;
        b++;
    }
    unsigned int c = b + 1u + rem;
    if (c + 2u >= m) return;

    unsigned int d00 = s_K[a * 64u + a], d01 = s_K[a * 64u + b], d02 = s_K[a * 64u + c];
    unsigned int d10 = s_K[b * 64u + a], d11 = s_K[b * 64u + b], d12 = s_K[b * 64u + c];
    unsigned int d20 = s_K[c * 64u + a], d21 = s_K[c * 64u + b], d22 = s_K[c * 64u + c];

    unsigned int c00 = sub_mod(mul_mod(d11, d22), mul_mod(d12, d21));
    unsigned int c01 = sub_mod(mul_mod(d12, d20), mul_mod(d10, d22));
    unsigned int c02 = sub_mod(mul_mod(d10, d21), mul_mod(d11, d20));
    unsigned int det3 = add_mod(add_mod(mul_mod(d00, c00), mul_mod(d01, c01)), mul_mod(d02, c02));
    if (det3 == 0u) return;

    unsigned int inv_det3 = inv_mod(det3);
    unsigned int c10 = sub_mod(mul_mod(d02, d21), mul_mod(d01, d22));
    unsigned int c11 = sub_mod(mul_mod(d00, d22), mul_mod(d02, d20));
    unsigned int c12 = sub_mod(mul_mod(d01, d20), mul_mod(d00, d21));
    unsigned int c20 = sub_mod(mul_mod(d01, d12), mul_mod(d02, d11));
    unsigned int c21 = sub_mod(mul_mod(d02, d10), mul_mod(d00, d12));
    unsigned int c22 = sub_mod(mul_mod(d00, d11), mul_mod(d01, d10));

    unsigned int i00 = mul_mod(c00, inv_det3), i01 = mul_mod(c10, inv_det3), i02 = mul_mod(c20, inv_det3);
    unsigned int i10 = mul_mod(c01, inv_det3), i11 = mul_mod(c11, inv_det3), i12 = mul_mod(c21, inv_det3);
    unsigned int i20 = mul_mod(c02, inv_det3), i21 = mul_mod(c12, inv_det3), i22 = mul_mod(c22, inv_det3);

    unsigned int st_pos = mul_mod(tpos, inv_det3);
    unsigned int st_neg = mul_mod(tneg, inv_det3);

    // Precompute u[d] = A3^{-1} * [K[a][d], K[b][d], K[c][d]]^T and S[d][d] in registers/local!
    unsigned int u0[64], u1[64], u2[64], sd[64];
    for (unsigned int d = c + 1u; d < m; ++d) {
        unsigned int r0 = s_K[a * 64u + d];
        unsigned int r1 = s_K[b * 64u + d];
        unsigned int r2 = s_K[c * 64u + d];
        unsigned int w0 = add_mod(add_mod(mul_mod(i00, r0), mul_mod(i01, r1)), mul_mod(i02, r2));
        unsigned int w1 = add_mod(add_mod(mul_mod(i10, r0), mul_mod(i11, r1)), mul_mod(i12, r2));
        unsigned int w2 = add_mod(add_mod(mul_mod(i20, r0), mul_mod(i21, r1)), mul_mod(i22, r2));
        u0[d] = w0; u1[d] = w1; u2[d] = w2;
        unsigned int dot = add_mod(
            add_mod(mul_mod(s_K[d * 64u + a], w0), mul_mod(s_K[d * 64u + b], w1)),
            mul_mod(s_K[d * 64u + c], w2)
        );
        sd[d] = sub_mod(s_K[d * 64u + d], dot);
    }

    for (unsigned int d = c + 1u; d < m; ++d) {
        unsigned int sdd = sd[d];
        unsigned int v0 = s_K[d * 64u + a];
        unsigned int v1 = s_K[d * 64u + b];
        unsigned int v2 = s_K[d * 64u + c];
        unsigned int ud0 = u0[d], ud1 = u1[d], ud2 = u2[d];
        for (unsigned int e = d + 1u; e < m; ++e) {
            unsigned int dot_de = add_mod(
                add_mod(mul_mod(v0, u0[e]), mul_mod(v1, u1[e])),
                mul_mod(v2, u2[e])
            );
            unsigned int s_de = sub_mod(s_K[d * 64u + e], dot_de);
            unsigned int dot_ed = add_mod(
                add_mod(mul_mod(s_K[e * 64u + a], ud0), mul_mod(s_K[e * 64u + b], ud1)),
                mul_mod(s_K[e * 64u + c], ud2)
            );
            unsigned int s_ed = sub_mod(s_K[e * 64u + d], dot_ed);
            unsigned int f2 = sub_mod(mul_mod(sdd, sd[e]), mul_mod(s_de, s_ed));
            if (f2 == st_pos || f2 == st_neg) {
                unsigned int pos = atomicAdd(hit_count, 1u);
                if (pos < max_hits) {
                    hits[pos].diag_idx = bid;
                    hits[pos].packed_indices = (a & 63u)
                        | ((b & 63u) << 6)
                        | ((c & 63u) << 12)
                        | ((d & 63u) << 18)
                        | ((e & 63u) << 24);
                }
            }
        }
    }
}

// GPU Aleo PoSW witness + Merkle + target-compare kernel (RTX 4090 / sm_89 first version).
//
// Layout conventions:
//  - Field element: 8 little-endian uint32 limbs (= 32 bytes, matches Rust [u64;4]).
//  - All leaf values and LC coefficients are kept in Montgomery form (x*R mod p).
//  - Leaves are leaf-major: leaves[(size_t)leaf * n + witness].
//  - Merkle tree digests are node-major: tree[((size_t)node * n + witness) * 4 + limb64].

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vector>
#include <array>
#include <map>
#include <chrono>

#define NL 8
#define ONE_MONT_INIT {0xfffffff3u, 0x7d1c7fffu, 0x6ffffff2u, 0x7257f50fu, \
                       0x512c0feeu, 0x16d81575u, 0x2bbb9a9du, 0x0d4bda32u}

struct alignas(16) Fe { uint32_t w[NL]; };
__device__ __forceinline__ uint32_t field_idx(uint32_t leaf, uint32_t n, uint32_t w) {
    return leaf * n + w;
}
struct GpuTerm { uint32_t leaf; uint32_t kind; uint64_t c[4]; };
struct GpuLc { uint32_t start; uint32_t len; };
struct GpuBitOut { uint32_t out_leaf; uint32_t bit; };
struct GpuOp {
    uint32_t kind;
    uint32_t out_leaf;
    uint32_t imm;
    uint32_t a_lc;
    uint32_t b_lc;
    uint32_t c_lc;
    uint32_t out_start;
    uint32_t out_count;
};
struct GpuHit { uint32_t generation; uint32_t _pad; uint64_t counter; uint64_t proof_target; };

#define BOOL_FLAG 0x80000000u
#define DIRECT_BOOL_FLAG 0x40000000u
#define CACHE_STORE_FLAG 0x20000000u
#define CACHE_LOAD_FLAG 0x10000000u
#define LC_ID_MASK 0x0fffffffu
#define INDEX_MASK 0x3fffffffu
// Repeated modular doubling is cheaper than full Montgomery CIOS only for
// small exponents; larger pow2 coefficients use the precomputed Montgomery c.
#define POW2_DOUBLE_MAX 24u

__device__ __constant__ uint32_t MODV[NL] = {
    0x00000001u, 0x0a118000u, 0xd0000001u, 0x59aa76feu,
    0x5c37b001u, 0x60b44d1eu, 0x9a2ca556u, 0x12ab655eu
};

__device__ __forceinline__ Fe fe_zero() { Fe r; for (int i=0;i<NL;i++) r.w[i]=0; return r; }
__device__ __forceinline__ Fe fe_one_normal() { Fe r = fe_zero(); r.w[0]=1; return r; }
__device__ __forceinline__ Fe fe_one_mont() { Fe r = ONE_MONT_INIT; return r; }

__device__ __forceinline__ bool fe_is_zero(const Fe& a) {
    uint32_t x = 0;
    for (int i=0;i<NL;i++) x |= a.w[i];
    return x == 0;
}
__device__ __forceinline__ bool fe_eq(const Fe& a, const Fe& b) {
    uint32_t x = 0;
    for (int i=0;i<NL;i++) x |= (a.w[i] ^ b.w[i]);
    return x == 0;
}
__device__ __forceinline__ bool fe_ge_p(const Fe& a) {
    for (int i=NL-1;i>=0;i--) {
        if (a.w[i] != MODV[i]) return a.w[i] > MODV[i];
    }
    return true;
}
__device__ __forceinline__ Fe fe_sub_p(const Fe& a) {
    Fe r; int64_t borrow = 0;
    for (int i=0;i<NL;i++) {
        int64_t d = (int64_t)a.w[i] - (int64_t)MODV[i] - borrow;
        if (d < 0) { d += ((int64_t)1 << 32); borrow = 1; } else borrow = 0;
        r.w[i] = (uint32_t)d;
    }
    return r;
}
__device__ __forceinline__ Fe fe_add(const Fe& a, const Fe& b) {
    Fe r; uint64_t carry = 0;
    for (int i=0;i<NL;i++) {
        uint64_t s = (uint64_t)a.w[i] + (uint64_t)b.w[i] + carry;
        r.w[i] = (uint32_t)s; carry = s >> 32;
    }
    if (carry || fe_ge_p(r)) r = fe_sub_p(r);
    return r;
}

// Exact doubling mod p for canonical Fe inputs (< p). Since p < 2^253, 2*a
// fits in 256 bits and never overflows the 8-limb representation.
__device__ __forceinline__ Fe fe_double(const Fe& a) {
    Fe r; uint32_t carry = 0;
    #pragma unroll
    for (int i=0;i<NL;i++) {
        uint32_t next = a.w[i] >> 31;
        r.w[i] = (a.w[i] << 1) | carry;
        carry = next;
    }
    if (fe_ge_p(r)) r = fe_sub_p(r);
    return r;
}

// Multiply by 2^k mod p in the Montgomery domain: multiplying a Montgomery
// value by a normal coefficient 2^k is exactly k modular doublings.
__device__ __forceinline__ Fe mul_pow2_double(Fe a, uint32_t k) {
    for (uint32_t i=0;i<k;i++) a = fe_double(a);
    return a;
}
__device__ __forceinline__ Fe fe_sub(const Fe& a, const Fe& b) {
    Fe r; int64_t borrow = 0;
    for (int i=0;i<NL;i++) {
        int64_t d = (int64_t)a.w[i] - (int64_t)b.w[i] - borrow;
        if (d < 0) { d += ((int64_t)1 << 32); borrow = 1; } else borrow = 0;
        r.w[i] = (uint32_t)d;
    }
    if (borrow) {
        uint64_t carry = 0;
        for (int i=0;i<NL;i++) {
            uint64_t s = (uint64_t)r.w[i] + (uint64_t)MODV[i] + carry;
            r.w[i] = (uint32_t)s; carry = s >> 32;
        }
    }
    return r;
}
// CIOS Montgomery multiplication: returns a*b*R^-1 mod p.
__device__ __forceinline__ Fe mont_mul(const Fe& a, const Fe& b) {
    uint32_t t[10];
    #pragma unroll
    for (int i=0;i<10;i++) t[i]=0;
    #pragma unroll
    for (int i=0;i<NL;i++) {
        uint64_t carry = 0;
        uint32_t bi = b.w[i];
        #pragma unroll
        for (int j=0;j<NL;j++) {
            uint64_t uv = (uint64_t)t[j] + (uint64_t)a.w[j] * bi + carry;
            t[j] = (uint32_t)uv;
            carry = uv >> 32;
        }
        uint64_t uv8 = (uint64_t)t[8] + carry;
        t[8] = (uint32_t)uv8;
        t[9] = (uint32_t)(uv8 >> 32);

        uint32_t m = t[0] * 0xffffffffu; // -p^{-1} mod 2^32, p0 == 1
        uint64_t uv = (uint64_t)t[0] + (uint64_t)m * MODV[0];
        carry = uv >> 32;
        #pragma unroll
        for (int j=1;j<NL;j++) {
            uv = (uint64_t)t[j] + (uint64_t)m * MODV[j] + carry;
            t[j-1] = (uint32_t)uv;
            carry = uv >> 32;
        }
        uv = (uint64_t)t[8] + carry;
        t[7] = (uint32_t)uv;
        t[8] = t[9] + (uint32_t)(uv >> 32);
        t[9] = 0;
    }
    Fe r;
    #pragma unroll
    for (int i=0;i<NL;i++) r.w[i]=t[i];
    if (t[8] || fe_ge_p(r)) {
        // subtract p from 9-limb result (t[8] is 0 or 1)
        int64_t borrow = 0;
        for (int i=0;i<NL;i++) {
            int64_t d = (int64_t)t[i] - (int64_t)MODV[i] - borrow;
            if (d < 0) { d += ((int64_t)1 << 32); borrow = 1; } else borrow = 0;
            r.w[i] = (uint32_t)d;
        }
    }
    return r;
}

// Specialized Montgomery reduction by R^-1 (multiplication by normal 1 skips
// the 8x8 product phase and only runs the CIOS reduction loop).
__device__ __forceinline__ Fe from_mont(const Fe& a) {
    uint32_t t[9];
    #pragma unroll
    for (int i=0;i<NL;i++) t[i] = a.w[i];
    t[8] = 0;
    #pragma unroll
    for (int i=0;i<NL;i++) {
        uint32_t m = t[0] * 0xffffffffu;
        uint64_t uv = (uint64_t)t[0] + (uint64_t)m * MODV[0];
        uint64_t carry = uv >> 32;
        #pragma unroll
        for (int j=1;j<NL;j++) {
            uv = (uint64_t)t[j] + (uint64_t)m * MODV[j] + carry;
            t[j-1] = (uint32_t)uv;
            carry = uv >> 32;
        }
        uv = (uint64_t)t[8] + carry;
        t[7] = (uint32_t)uv;
        t[8] = (uint32_t)(uv >> 32);
    }
    Fe r;
    #pragma unroll
    for (int i=0;i<NL;i++) r.w[i] = t[i];
    if (t[8] || fe_ge_p(r)) {
        int64_t borrow = 0;
        for (int i=0;i<NL;i++) {
            int64_t d = (int64_t)t[i] - (int64_t)MODV[i] - borrow;
            if (d < 0) { d += ((int64_t)1 << 32); borrow = 1; } else borrow = 0;
            r.w[i] = (uint32_t)d;
        }
    }
    return r;
}

// Fermat inversion in Montgomery domain: a^(p-2) (caller ensures a != 0).
__device__ __noinline__ Fe fe_inv_mont(const Fe& a) {
    Fe res = fe_one_mont();
    Fe base = a;
    uint32_t exp[NL];
    for (int i=0;i<NL;i++) exp[i]=MODV[i];
    exp[0] = 0xffffffffu; // p0-2 = -1 -> 0xffffffff with borrow from limb1
    exp[1] = 0x0a117fffu;
    #pragma unroll 1
    for (int bit=252; bit>=0; bit--) {
        res = mont_mul(res, res);
        if ((exp[bit >> 5] >> (bit & 31)) & 1u) {
            res = mont_mul(res, base);
        }
    }
    return res;
}

__device__ __forceinline__ Fe shfl_idx_fe(Fe v, int src) {
    Fe r;
    #pragma unroll
    for (int i=0;i<NL;i++) r.w[i] = __shfl_sync(0xffffffffu, v.w[i], src, 32);
    return r;
}
__device__ __forceinline__ Fe shfl_up_fe(Fe v, int delta) {
    Fe r;
    #pragma unroll
    for (int i=0;i<NL;i++) r.w[i] = __shfl_up_sync(0xffffffffu, v.w[i], delta, 32);
    return r;
}
__device__ __forceinline__ Fe shfl_down_fe(Fe v, int delta) {
    Fe r;
    #pragma unroll
    for (int i=0;i<NL;i++) r.w[i] = __shfl_down_sync(0xffffffffu, v.w[i], delta, 32);
    return r;
}

// Warp-cooperative batch inversion: all 32 lanes invert their inputs together
// using one Fermat inversion per warp + prefix/suffix products. Zero inputs are
// substituted with one (returns one for those lanes). Partial warps (verify
// mode with tiny batches) fall back to per-lane inversion.
__device__ __forceinline__ Fe warp_batch_inv(Fe b, uint32_t active_mask) {
    uint32_t lane = threadIdx.x & 31u;
    if (active_mask != 0xffffffffu) {
        if (fe_is_zero(b)) return fe_one_mont();
        return fe_inv_mont(b);
    }
    if (fe_is_zero(b)) b = fe_one_mont();
    Fe pref = b;
    #pragma unroll
    for (int d=1; d<32; d<<=1) {
        Fe prev = shfl_up_fe(pref, d);
        if ((int)lane >= d) pref = mont_mul(pref, prev);
    }
    Fe total = shfl_idx_fe(pref, 31);
    Fe inv_total = (lane == 0) ? fe_inv_mont(total) : fe_zero();
    inv_total = shfl_idx_fe(inv_total, 0);
    Fe suf = b;
    #pragma unroll
    for (int d=1; d<32; d<<=1) {
        Fe nxt = shfl_down_fe(suf, d);
        if ((int)lane + d < 32) suf = mont_mul(suf, nxt);
    }
    Fe pref_prev = shfl_up_fe(pref, 1);
    Fe suf_next = shfl_down_fe(suf, 1);
    Fe left = (lane == 0) ? fe_one_mont() : pref_prev;
    Fe right = (lane == 31) ? fe_one_mont() : suf_next;
    return mont_mul(mont_mul(left, right), inv_total);
}

// ---------------------------------------------------------------------------
// Keccak-f[1600] / SHA3-256
// ---------------------------------------------------------------------------
__device__ __constant__ uint64_t KECCAK_RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};
__device__ __constant__ int RHO[25] = {
    0, 1, 62, 28, 27,
    36, 44, 6, 55, 20,
    3, 10, 43, 25, 39,
    41, 45, 15, 21, 8,
    18, 2, 61, 56, 14
};

__device__ __forceinline__ uint64_t rotl64(uint64_t v, int n) {
    return n == 0 ? v : ((v << n) | (v >> (64 - n)));
}

// Keccak-f[1600] with fixed rotations folded into the source (no RHO table
// lookups or variable shifts) and an in-place rho/pi cycle to avoid the 25-lane
// temporary array. This keeps the permutation compact and register-friendly.
__device__ __forceinline__ void keccak_f(uint64_t st[25]) {
    #pragma unroll 4
    for (int rnd=0; rnd<24; rnd++) {
        uint64_t c0 = st[0] ^ st[5] ^ st[10] ^ st[15] ^ st[20];
        uint64_t c1 = st[1] ^ st[6] ^ st[11] ^ st[16] ^ st[21];
        uint64_t c2 = st[2] ^ st[7] ^ st[12] ^ st[17] ^ st[22];
        uint64_t c3 = st[3] ^ st[8] ^ st[13] ^ st[18] ^ st[23];
        uint64_t c4 = st[4] ^ st[9] ^ st[14] ^ st[19] ^ st[24];
        uint64_t d0 = c4 ^ rotl64(c1, 1);
        uint64_t d1 = c0 ^ rotl64(c2, 1);
        uint64_t d2 = c1 ^ rotl64(c3, 1);
        uint64_t d3 = c2 ^ rotl64(c4, 1);
        uint64_t d4 = c3 ^ rotl64(c0, 1);
        st[0] ^= d0; st[5] ^= d0; st[10] ^= d0; st[15] ^= d0; st[20] ^= d0;
        st[1] ^= d1; st[6] ^= d1; st[11] ^= d1; st[16] ^= d1; st[21] ^= d1;
        st[2] ^= d2; st[7] ^= d2; st[12] ^= d2; st[17] ^= d2; st[22] ^= d2;
        st[3] ^= d3; st[8] ^= d3; st[13] ^= d3; st[18] ^= d3; st[23] ^= d3;
        st[4] ^= d4; st[9] ^= d4; st[14] ^= d4; st[19] ^= d4; st[24] ^= d4;

        // Rho + Pi: cycle [1,10,7,11,17,18,3,5,16,8,21,24,4,15,23,19,13,12,2,20,14,22,9,6]
        uint64_t tmp = st[1], tnext;
        tnext = st[10]; st[10] = rotl64(tmp, 1);  tmp = tnext;
        tnext = st[7];  st[7]  = rotl64(tmp, 3);  tmp = tnext;
        tnext = st[11]; st[11] = rotl64(tmp, 6);  tmp = tnext;
        tnext = st[17]; st[17] = rotl64(tmp, 10); tmp = tnext;
        tnext = st[18]; st[18] = rotl64(tmp, 15); tmp = tnext;
        tnext = st[3];  st[3]  = rotl64(tmp, 21); tmp = tnext;
        tnext = st[5];  st[5]  = rotl64(tmp, 28); tmp = tnext;
        tnext = st[16]; st[16] = rotl64(tmp, 36); tmp = tnext;
        tnext = st[8];  st[8]  = rotl64(tmp, 45); tmp = tnext;
        tnext = st[21]; st[21] = rotl64(tmp, 55); tmp = tnext;
        tnext = st[24]; st[24] = rotl64(tmp, 2);  tmp = tnext;
        tnext = st[4];  st[4]  = rotl64(tmp, 14); tmp = tnext;
        tnext = st[15]; st[15] = rotl64(tmp, 27); tmp = tnext;
        tnext = st[23]; st[23] = rotl64(tmp, 41); tmp = tnext;
        tnext = st[19]; st[19] = rotl64(tmp, 56); tmp = tnext;
        tnext = st[13]; st[13] = rotl64(tmp, 8);  tmp = tnext;
        tnext = st[12]; st[12] = rotl64(tmp, 25); tmp = tnext;
        tnext = st[2];  st[2]  = rotl64(tmp, 43); tmp = tnext;
        tnext = st[20]; st[20] = rotl64(tmp, 62); tmp = tnext;
        tnext = st[14]; st[14] = rotl64(tmp, 18); tmp = tnext;
        tnext = st[22]; st[22] = rotl64(tmp, 39); tmp = tnext;
        tnext = st[9];  st[9]  = rotl64(tmp, 61); tmp = tnext;
        tnext = st[6];  st[6]  = rotl64(tmp, 20); tmp = tnext;
        st[1] = rotl64(tmp, 44);

        #pragma unroll
        for (int y=0; y<5; y++) {
            int b = 5*y;
            uint64_t a0 = st[b+0], a1 = st[b+1], a2 = st[b+2], a3 = st[b+3], a4 = st[b+4];
            st[b+0] = a0 ^ ((~a1) & a2);
            st[b+1] = a1 ^ ((~a2) & a3);
            st[b+2] = a2 ^ ((~a3) & a4);
            st[b+3] = a3 ^ ((~a4) & a0);
            st[b+4] = a4 ^ ((~a0) & a1);
        }
        st[0] ^= KECCAK_RC[rnd];
    }
}

// SHA3-256 of the 32-byte leaf preimage = bit-shift-left-by-1 of the
// normal-domain field element (little-endian 256-bit integer).
__device__ __forceinline__ void sha3_leaf_normal(const Fe& normal, uint64_t out[4]) {
    uint64_t st[25];
    #pragma unroll
    for (int i=0;i<25;i++) st[i]=0;
    uint64_t x0 = (uint64_t)normal.w[0] | ((uint64_t)normal.w[1] << 32);
    uint64_t x1 = (uint64_t)normal.w[2] | ((uint64_t)normal.w[3] << 32);
    uint64_t x2 = (uint64_t)normal.w[4] | ((uint64_t)normal.w[5] << 32);
    uint64_t x3 = (uint64_t)normal.w[6] | ((uint64_t)normal.w[7] << 32);
    st[0] = x0 << 1;
    st[1] = (x1 << 1) | (x0 >> 63);
    st[2] = (x2 << 1) | (x1 >> 63);
    st[3] = (x3 << 1) | (x2 >> 63);
    st[4] = 0x0000000000000006ULL;   // 0x06 padding at byte 32
    st[16] = 0x8000000000000000ULL;  // final 0x80 padding bit at byte 135
    keccak_f(st);
    out[0] = st[0]; out[1] = st[1]; out[2] = st[2]; out[3] = st[3];
}

// SHA3-256 of the 257-byte parent preimage:
//   preimage = ((concat(child[0..7]) << 1) | 1)
// absorbed as block0 = bytes 0..135 (17 lanes) and block1 = bytes 136..256
// (15 full lanes + 1 byte) with SHA3 padding at byte offset 121 / 135.
__device__ __forceinline__ void sha3_parent_words(const uint64_t w[32], uint64_t out[4]) {
    uint64_t st[25];
    #pragma unroll
    for (int i=0;i<17;i++) {
        uint64_t wi = w[i];
        uint64_t prev = (i == 0) ? 0ULL : w[i-1];
        st[i] = (wi << 1) | ((i == 0) ? 1ULL : (prev >> 63));
    }
    #pragma unroll
    for (int i=17;i<25;i++) st[i]=0;
    keccak_f(st);

    uint64_t prev = w[16];
    #pragma unroll
    for (int j=0;j<15;j++) {
        uint64_t wi = w[17+j];
        st[j] ^= (wi << 1) | (prev >> 63);
        prev = wi;
    }
    st[15] ^= (prev >> 63) | (0x06ULL << 8);
    st[16] ^= 0x8000000000000000ULL;
    keccak_f(st);
    out[0] = st[0]; out[1] = st[1]; out[2] = st[2]; out[3] = st[3];
}

// Streaming parent hashing: absorb the 32 child digest words directly into the
// Keccak state without keeping a 32-word (64-register) preimage array.
// `load(i)` must return the i-th 64-bit word of concat(child[0..7]) (i=0..31).
template <typename Loader>
__device__ __forceinline__ void sha3_parent_stream(Loader&& load, uint64_t out[4]) {
    uint64_t st[25];
    uint64_t carry = 1;
    #pragma unroll
    for (int i=0;i<17;i++) {
        uint64_t wi = load(i);
        st[i] = (wi << 1) | carry;
        carry = wi >> 63;
    }
    #pragma unroll
    for (int i=17;i<25;i++) st[i]=0;
    keccak_f(st);

    #pragma unroll
    for (int j=0;j<15;j++) {
        uint64_t wi = load(17+j);
        st[j] ^= (wi << 1) | carry;
        carry = wi >> 63;
    }
    st[15] ^= carry | (0x06ULL << 8);
    st[16] ^= 0x8000000000000000ULL;
    keccak_f(st);
    out[0] = st[0]; out[1] = st[1]; out[2] = st[2]; out[3] = st[3];
}

__device__ __forceinline__ uint32_t arr_get_bit(const uint32_t a[4], int i) {
    return (a[i >> 5] >> (i & 31)) & 1u;
}
__device__ __forceinline__ void arr_shl1_5(uint32_t a[5]) {
    for (int i=4;i>0;i--) a[i] = (a[i] << 1) | (a[i-1] >> 31);
    a[0] <<= 1;
}
__device__ __forceinline__ bool arr_ge_5_4(const uint32_t r[5], const uint32_t b[4]) {
    if (r[4] != 0) return true;
    for (int i=3;i>=0;i--) {
        if (r[i] != b[i]) return r[i] > b[i];
    }
    return true;
}
__device__ __forceinline__ void arr_sub_5_4(uint32_t r[5], const uint32_t b[4]) {
    int64_t borrow = 0;
    for (int i=0;i<4;i++) {
        int64_t d = (int64_t)r[i] - (int64_t)b[i] - borrow;
        if (d < 0) { d += ((int64_t)1 << 32); borrow = 1; } else borrow = 0;
        r[i] = (uint32_t)d;
    }
    if (borrow) r[4] -= 1u;
}

// Word-major packed bool layout: row `w >> 5` holds all bool slots for that
// 32-witness word. `bool_nwords` is the number of bool slots (stride per row).
__device__ __forceinline__ uint8_t load_bool_packed(const uint32_t* __restrict__ bools,
                                                    uint32_t slot, uint32_t bool_nwords, uint32_t w) {
    uint32_t word = bools[(w >> 5) * bool_nwords + slot];
    return (uint8_t)((word >> (w & 31)) & 1u);
}

// All active lanes in a warp have the same slot/word and their own witness bit;
// ballot builds the full 32-witness word and lane 0 stores it.
__device__ __forceinline__ void store_bool_packed(uint32_t* __restrict__ bools,
                                                  uint32_t slot, uint32_t bool_nwords,
                                                  uint32_t w, bool val, uint32_t active_mask) {
    uint32_t word = __ballot_sync(active_mask, val);
    if ((w & 31u) == 0u) {
        bools[(w >> 5) * bool_nwords + slot] = word;
    }
}

__device__ __forceinline__ Fe accum_term(Fe acc, const GpuTerm& t, const Fe& v, uint8_t b) {
    uint32_t ckind = t.kind & 3u;
    if (t.kind & BOOL_FLAG) {
        if (!b) return acc;
        if (ckind == 0) {
            return fe_add(acc, fe_one_mont());
        } else if (ckind == 1) {
            return fe_sub(acc, fe_one_mont());
        } else {
            // one_mont * coeff_mont * R^-1 == coeff_mont; no multiply needed.
            Fe coeff;
            memcpy(&coeff, t.c, sizeof(coeff));
            return fe_add(acc, coeff);
        }
    }
    if (ckind == 0) {
        return fe_add(acc, v);
    } else if (ckind == 1) {
        return fe_sub(acc, v);
    } else if (ckind == 3) {
        uint32_t k = (t.kind >> 2) & 0xffu;
        Fe prod;
        if (k <= POW2_DOUBLE_MAX) {
            prod = mul_pow2_double(v, k);
        } else {
            Fe coeff;
            memcpy(&coeff, t.c, sizeof(coeff));
            prod = mont_mul(v, coeff);
        }
        return fe_add(acc, prod);
    } else {
        Fe coeff;
        memcpy(&coeff, t.c, sizeof(coeff));
        return fe_add(acc, mont_mul(v, coeff));
    }
}

__device__ __noinline__ Fe lc_eval(const GpuTerm* __restrict__ terms,
                                      const GpuLc* __restrict__ lcs,
                                      Fe* __restrict__ lc_cache, uint32_t lc_ref,
                                      const Fe* __restrict__ fields,
                                      const uint32_t* __restrict__ bools,
                                      uint32_t n, uint32_t bool_nwords, uint32_t w) {
    if (lc_ref == 0xffffffffu) return fe_zero();
    uint32_t lc_id = lc_ref & LC_ID_MASK;
    if (lc_ref & CACHE_LOAD_FLAG) {
        return lc_cache[lc_id * n + w];
    }
    GpuLc lc = lcs[lc_id];
    Fe acc = fe_zero();
    uint32_t i = 0;
    // Process two terms at a time so both leaf loads are issued before either
    // result is consumed, overlapping their latency with computation.
    for (; i + 1u < lc.len; i += 2u) {
        GpuTerm t0 = terms[lc.start + i];
        GpuTerm t1 = terms[lc.start + i + 1u];
        Fe v0 = fe_zero(), v1 = fe_zero();
        uint8_t b0 = 0, b1 = 0;
        if (t0.kind & BOOL_FLAG) {
            b0 = load_bool_packed(bools, t0.leaf, bool_nwords, w);
        } else {
            v0 = fields[field_idx(t0.leaf, n, w)];
        }
        if (t1.kind & BOOL_FLAG) {
            b1 = load_bool_packed(bools, t1.leaf, bool_nwords, w);
        } else {
            v1 = fields[field_idx(t1.leaf, n, w)];
        }
        acc = accum_term(acc, t0, v0, b0);
        acc = accum_term(acc, t1, v1, b1);
    }
    if (i < lc.len) {
        GpuTerm t = terms[lc.start + i];
        Fe v = fe_zero();
        uint8_t b = 0;
        if (t.kind & BOOL_FLAG) {
            b = load_bool_packed(bools, t.leaf, bool_nwords, w);
        } else {
            v = fields[field_idx(t.leaf, n, w)];
        }
        acc = accum_term(acc, t, v, b);
    }
    if (lc_ref & CACHE_STORE_FLAG) {
        lc_cache[lc_id * n + w] = acc;
    }
    return acc;
}

__device__ __forceinline__ bool eval_bool_operand(const GpuTerm* __restrict__ terms,
                                                   const GpuLc* __restrict__ lcs,
                                                   Fe* __restrict__ lc_cache, uint32_t id,
                                                   const Fe* __restrict__ fields,
                                                   const uint32_t* __restrict__ bools,
                                                   uint32_t n, uint32_t bool_nwords, uint32_t w) {
    if (id == 0xffffffffu) return false;
    if (id & DIRECT_BOOL_FLAG) {
        uint32_t slot = id & INDEX_MASK;
        return load_bool_packed(bools, slot, bool_nwords, w) != 0;
    }
    Fe a = lc_eval(terms, lcs, lc_cache, id, fields, bools, n, bool_nwords, w);
    return !fe_is_zero(a);
}

template <bool WITH_INV>
__global__ void witness_kernel(const GpuOp* __restrict__ ops, uint32_t nops,
                               const GpuTerm* __restrict__ terms,
                               const GpuLc* __restrict__ lcs,
                               const GpuBitOut* __restrict__ bit_outs,
                               Fe* __restrict__ lc_cache,
                               Fe* __restrict__ fields,
                               uint32_t* __restrict__ bools,
                               uint32_t n, uint32_t bool_nwords) {
    uint32_t w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= n) return;
    uint32_t lane_mask = __activemask();
    for (uint32_t i=0;i<nops;i++) {
        GpuOp op = ops[i];
        if (op.kind == 13) { // grouped field_to_bit
            Fe a = lc_eval(terms, lcs, lc_cache, op.a_lc, fields, bools, n, bool_nwords, w);
            Fe normal = from_mont(a);
            for (uint32_t k=0;k<op.out_count;k++) {
                GpuBitOut bo = bit_outs[op.out_start + k];
                bool bit = ((normal.w[bo.bit >> 5] >> (bo.bit & 31)) & 1u) != 0;
                store_bool_packed(bools, bo.out_leaf, bool_nwords, w, bit, lane_mask);
            }
            continue;
        }
        if (op.kind == 17) { // grouped mul_to_bit: bits of field product a*b
            Fe a = lc_eval(terms, lcs, lc_cache, op.a_lc, fields, bools, n, bool_nwords, w);
            Fe b = lc_eval(terms, lcs, lc_cache, op.b_lc, fields, bools, n, bool_nwords, w);
            Fe normal = from_mont(mont_mul(a, b));
            for (uint32_t k=0;k<op.out_count;k++) {
                GpuBitOut bo = bit_outs[op.out_start + k];
                bool bit = ((normal.w[bo.bit >> 5] >> (bo.bit & 31)) & 1u) != 0;
                store_bool_packed(bools, bo.out_leaf, bool_nwords, w, bit, lane_mask);
            }
            continue;
        }
        if (op.kind == 0) { // mul (field output)
            Fe a = lc_eval(terms, lcs, lc_cache, op.a_lc, fields, bools, n, bool_nwords, w);
            Fe b = lc_eval(terms, lcs, lc_cache, op.b_lc, fields, bools, n, bool_nwords, w);
            fields[field_idx(op.out_leaf, n, w)] = mont_mul(a, b);
        } else if (WITH_INV && op.kind == 1) { // field_inv_or_one (warp-batched)
            Fe a = lc_eval(terms, lcs, lc_cache, op.a_lc, fields, bools, n, bool_nwords, w);
            Fe out = warp_batch_inv(a, lane_mask);
            fields[field_idx(op.out_leaf, n, w)] = out;
        } else if (WITH_INV && op.kind == 11) { // inv: inverse of zero is zero (warp-batched)
            Fe a = lc_eval(terms, lcs, lc_cache, op.a_lc, fields, bools, n, bool_nwords, w);
            bool azero = fe_is_zero(a);
            Fe inv = warp_batch_inv(a, lane_mask);
            Fe out = azero ? fe_zero() : inv;
            fields[field_idx(op.out_leaf, n, w)] = out;
        } else if (WITH_INV && op.kind == 12) { // div: a / b, with b==0 treated as 1 (warp-batched)
            Fe a = lc_eval(terms, lcs, lc_cache, op.a_lc, fields, bools, n, bool_nwords, w);
            Fe b = lc_eval(terms, lcs, lc_cache, op.b_lc, fields, bools, n, bool_nwords, w);
            bool bzero = fe_is_zero(b);
            Fe binv = warp_batch_inv(b, lane_mask);
            Fe out = bzero ? a : mont_mul(a, binv);
            fields[field_idx(op.out_leaf, n, w)] = out;
        } else if (op.kind == 2) { // field ternary
            Fe a = lc_eval(terms, lcs, lc_cache, op.a_lc, fields, bools, n, bool_nwords, w);
            Fe b = lc_eval(terms, lcs, lc_cache, op.b_lc, fields, bools, n, bool_nwords, w);
            Fe c = lc_eval(terms, lcs, lc_cache, op.c_lc, fields, bools, n, bool_nwords, w);
            fields[field_idx(op.out_leaf, n, w)] = fe_is_zero(a) ? c : b;
        } else if (op.kind == 15) { // mac: a*b + c (BHP affine witness gadgets)
            Fe a = lc_eval(terms, lcs, lc_cache, op.a_lc, fields, bools, n, bool_nwords, w);
            Fe b = lc_eval(terms, lcs, lc_cache, op.b_lc, fields, bools, n, bool_nwords, w);
            Fe c = lc_eval(terms, lcs, lc_cache, op.c_lc, fields, bools, n, bool_nwords, w);
            fields[field_idx(op.out_leaf, n, w)] = fe_add(mont_mul(a, b), c);
        } else if (op.kind == 14) { // bool_ternary: a ? b : c
            bool ba = eval_bool_operand(terms, lcs, lc_cache, op.a_lc, fields, bools, n, bool_nwords, w);
            bool bb = eval_bool_operand(terms, lcs, lc_cache, op.b_lc, fields, bools, n, bool_nwords, w);
            bool bc = eval_bool_operand(terms, lcs, lc_cache, op.c_lc, fields, bools, n, bool_nwords, w);
            store_bool_packed(bools, op.out_leaf, bool_nwords, w, ba ? bb : bc, lane_mask);
        } else if (op.kind == 3 || op.kind == 4 || op.kind == 5 || op.kind == 8 || op.kind == 9) {
            bool ba = eval_bool_operand(terms, lcs, lc_cache, op.a_lc, fields, bools, n, bool_nwords, w);
            bool bb = eval_bool_operand(terms, lcs, lc_cache, op.b_lc, fields, bools, n, bool_nwords, w);
            bool res;
            if (op.kind == 3) res = ba && bb;
            else if (op.kind == 4) res = ba || bb;
            else if (op.kind == 5) res = ba != bb;
            else if (op.kind == 8) res = !(ba && bb);
            else res = !(ba || bb);
            store_bool_packed(bools, op.out_leaf, bool_nwords, w, res, lane_mask);
        } else if (op.kind == 6) { // field_neq -> bool output
            Fe a = lc_eval(terms, lcs, lc_cache, op.a_lc, fields, bools, n, bool_nwords, w);
            Fe b = lc_eval(terms, lcs, lc_cache, op.b_lc, fields, bools, n, bool_nwords, w);
            store_bool_packed(bools, op.out_leaf, bool_nwords, w, !fe_eq(a, b), lane_mask);
        } else if (op.kind == 19) { // grouped udivbit (quotient + remainder bits)
            Fe a = lc_eval(terms, lcs, lc_cache, op.a_lc, fields, bools, n, bool_nwords, w);
            Fe b = lc_eval(terms, lcs, lc_cache, op.b_lc, fields, bools, n, bool_nwords, w);
            Fe na = from_mont(a);
            Fe nb = from_mont(b);
            uint32_t A[4] = {na.w[0], na.w[1], na.w[2], na.w[3]};
            uint32_t B[4] = {nb.w[0], nb.w[1], nb.w[2], nb.w[3]};
            uint32_t width_code = op.imm;
            int width = (width_code == 0) ? 8 : (width_code == 1) ? 16 : (width_code == 2) ? 32 : (width_code == 3) ? 64 : 128;
            if ((B[0] | B[1] | B[2] | B[3]) == 0) B[0] = 1;
            uint32_t rem[5] = {0,0,0,0,0};
            uint32_t q[4] = {0,0,0,0};
            for (int i=width-1; i>=0; i--) {
                arr_shl1_5(rem);
                rem[0] |= arr_get_bit(A, i);
                if (arr_ge_5_4(rem, B)) {
                    arr_sub_5_4(rem, B);
                    q[i >> 5] |= (1u << (i & 31));
                }
            }
            for (uint32_t k=0; k<op.out_count; k++) {
                GpuBitOut bo = bit_outs[op.out_start + k];
                uint32_t code = bo.bit;
                bool is_rem = ((code >> 8) & 1u) != 0;
                int kbit = (int)(code & 0xFFu);
                bool bit = (is_rem ? ((rem[kbit >> 5] >> (kbit & 31)) & 1u)
                                   : ((q[kbit >> 5] >> (kbit & 31)) & 1u)) != 0;
                store_bool_packed(bools, bo.out_leaf, bool_nwords, w, bit, lane_mask);
            }
        } else {
            fields[field_idx(op.out_leaf, n, w)] = fe_zero();
        }
    }
}

// Deferred field inversions (kind 18): all independent inverse operands of one
// witness are multiplied together, inverted with a single Fermat exponentiation,
// then recovered by a backward pass (one inversion stream per warp instead of
// one per inverse op). Zero inputs yield one, matching field_inv_or_one.
__global__ void deferred_inv_kernel(const GpuOp* __restrict__ inv_ops, uint32_t ninv,
                                    const GpuTerm* __restrict__ terms,
                                    const GpuLc* __restrict__ lcs,
                                    Fe* __restrict__ lc_cache,
                                    Fe* __restrict__ fields,
                                    const uint32_t* __restrict__ bools,
                                    uint32_t n, uint32_t bool_nwords,
                                    uint32_t scratch_off) {
    uint32_t w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= n || ninv == 0) return;
    Fe* scratch = lc_cache + (size_t)scratch_off * n;
    Fe acc = fe_one_mont();
    for (uint32_t j = 0; j < ninv; j++) {
        GpuOp op = inv_ops[j];
        Fe a = lc_eval(terms, lcs, lc_cache, op.a_lc, fields, bools, n, bool_nwords, w);
        fields[field_idx(op.out_leaf, n, w)] = a;
        scratch[(size_t)j * n + w] = acc;
        Fe aprime = fe_is_zero(a) ? fe_one_mont() : a;
        acc = mont_mul(acc, aprime);
    }
    Fe inv_acc = fe_inv_mont(acc);
    for (int j = (int)ninv - 1; j >= 0; j--) {
        GpuOp op = inv_ops[j];
        size_t off = field_idx(op.out_leaf, n, w);
        Fe a = fields[off];
        Fe pref = scratch[(size_t)j * n + w];
        Fe invj = mont_mul(inv_acc, pref);
        Fe aprime = fe_is_zero(a) ? fe_one_mont() : a;
        fields[off] = invj;
        inv_acc = mont_mul(inv_acc, aprime);
    }
}

__global__ void materialize_kernel(const Fe* fields, const uint32_t* bools,
                                   const uint32_t* leaf_desc, Fe* out,
                                   uint32_t raw_leaves, uint32_t bool_nwords, uint32_t n,
                                   uint32_t out_n, uint32_t out_w0) {
    // Reconstruct the original leaf-major Montgomery Fe layout for verify mode.
    // `out` has row stride `out_n` and sub-batch witness offset `out_w0`.
    size_t total = (size_t)raw_leaves * (size_t)n;
    for (size_t task = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         task < total;
         task += (size_t)gridDim.x * blockDim.x) {
        uint32_t leaf = (uint32_t)(task / n);
        uint32_t w = (uint32_t)(task % n);
        uint32_t desc = leaf_desc[leaf];
        Fe v;
        if (desc & BOOL_FLAG) {
            uint32_t slot = desc & INDEX_MASK;
            uint8_t b = load_bool_packed(bools, slot, bool_nwords, w);
            v = b ? fe_one_mont() : fe_zero();
        } else {
            v = fields[(size_t)desc * n + w];
        }
        out[(size_t)leaf * out_n + out_w0 + w] = v;
    }
}

__global__ void pow2_selftest_kernel(const Fe* vals, uint32_t nvals,
                                     const Fe* coeffs, uint32_t ncoeffs,
                                     uint32_t* mismatches) {
    size_t total = (size_t)nvals * (size_t)ncoeffs;
    for (size_t task = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         task < total;
         task += (size_t)gridDim.x * blockDim.x) {
        uint32_t vi = (uint32_t)(task / ncoeffs);
        uint32_t ki = (uint32_t)(task % ncoeffs) + 1u;
        Fe v = vals[vi];
        Fe got = mul_pow2_double(v, ki);
        Fe exp = mont_mul(v, coeffs[ki - 1u]);
        uint32_t diff = 0;
        #pragma unroll
        for (int i=0;i<NL;i++) diff |= got.w[i] ^ exp.w[i];
        if (diff) atomicAdd(mismatches, 1u);
    }
}

__constant__ uint64_t ZERO_SUBTREE[10][4];
__constant__ uint64_t ONE_LEAF_HASH[4];

// Hash every field leaf once; overwrite the 32-byte field slot with its leaf
// digest in place (zero extra VRAM). 2D grid (witness blocks x field slot)
// avoids per-element 64-bit division.
__global__ void field_leaf_hash_kernel(Fe* __restrict__ fields, uint32_t field_count, uint32_t n) {
    uint32_t leaf = blockIdx.y;
    if (leaf >= field_count) return;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t w = blockIdx.x * blockDim.x + threadIdx.x; w < n; w += stride) {
        uint32_t task = field_idx(leaf, n, w);
        Fe v = fields[task];
        uint64_t dig[4];
        if (fe_is_zero(v)) {
            dig[0] = ZERO_SUBTREE[0][0]; dig[1] = ZERO_SUBTREE[0][1];
            dig[2] = ZERO_SUBTREE[0][2]; dig[3] = ZERO_SUBTREE[0][3];
        } else if (fe_eq(v, fe_one_mont())) {
            dig[0] = ONE_LEAF_HASH[0]; dig[1] = ONE_LEAF_HASH[1];
            dig[2] = ONE_LEAF_HASH[2]; dig[3] = ONE_LEAF_HASH[3];
        } else {
            Fe normal = from_mont(v);
            sha3_leaf_normal(normal, dig);
        }
        uint64_t* out = (uint64_t*)fields + (size_t)(task << 2);
        out[0] = dig[0]; out[1] = dig[1]; out[2] = dig[2]; out[3] = dig[3];
    }
}

// Bottom parents whose 8 children are all boolean leaves (or padding) have only
// 256 possible hashes: build the 8-bit child code and load the precomputed digest.
__global__ void bool_parent_lut_kernel(const uint32_t* __restrict__ parent_list,
                                       uint32_t list_count,
                                       const uint32_t* __restrict__ bools,
                                       const uint32_t* __restrict__ leaf_desc,
                                       const uint64_t* __restrict__ bool_parent_hash,
                                       uint64_t* __restrict__ tree, uint32_t n,
                                       uint32_t bool_nwords, uint32_t raw_leaves,
                                       uint32_t out_off) {
    size_t total = (size_t)list_count * (size_t)n;
    for (size_t task = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         task < total;
         task += (size_t)gridDim.x * blockDim.x) {
        uint32_t idx = (uint32_t)(task / n);
        uint32_t w = (uint32_t)(task % n);
        uint32_t p = parent_list[idx];
        uint32_t base = p * 8u;
        uint32_t code = 0;
        #pragma unroll
        for (int j=0;j<8;j++) {
            uint32_t leaf = base + (uint32_t)j;
            if (leaf < raw_leaves) {
                uint32_t desc = leaf_desc[leaf];
                uint32_t slot = desc & INDEX_MASK;
                uint8_t b = load_bool_packed(bools, slot, bool_nwords, w);
                code |= ((uint32_t)b & 1u) << j;
            }
        }
        const uint64_t* h = bool_parent_hash + (size_t)code * 4;
        uint64_t* out = tree + ((size_t)(out_off + p) * n + w) * 4;
        out[0] = h[0]; out[1] = h[1]; out[2] = h[2]; out[3] = h[3];
    }
}

struct FieldParentLoader {
    const uint64_t* field_words;
    const uint32_t* bools;
    const uint32_t* leaf_desc;
    uint32_t n, bool_nwords, w, p, raw_leaves;
    mutable uint32_t cached_child;
    mutable uint64_t cw[4];
    __device__ __forceinline__ FieldParentLoader(const Fe* fields,
                                                 const uint32_t* bools_,
                                                 const uint32_t* leaf_desc_,
                                                 uint32_t n_, uint32_t bool_nwords_,
                                                 uint32_t w_, uint32_t p_,
                                                 uint32_t raw_leaves_)
        : field_words((const uint64_t*)fields), bools(bools_), leaf_desc(leaf_desc_),
          n(n_), bool_nwords(bool_nwords_), w(w_), p(p_), raw_leaves(raw_leaves_),
          cached_child(0xffffffffu) {}
    __device__ __forceinline__ uint64_t operator()(int i) const {
        uint32_t child = (uint32_t)(i >> 2);
        if (child != cached_child) {
            cached_child = child;
            uint32_t leaf = p * 8u + child;
            if (leaf >= raw_leaves) {
                cw[0] = ZERO_SUBTREE[0][0]; cw[1] = ZERO_SUBTREE[0][1];
                cw[2] = ZERO_SUBTREE[0][2]; cw[3] = ZERO_SUBTREE[0][3];
            } else {
                uint32_t desc = leaf_desc[leaf];
                if (desc & BOOL_FLAG) {
                    uint32_t slot = desc & INDEX_MASK;
                    uint8_t b = load_bool_packed(bools, slot, bool_nwords, w);
                    if (b) {
                        cw[0] = ONE_LEAF_HASH[0]; cw[1] = ONE_LEAF_HASH[1];
                        cw[2] = ONE_LEAF_HASH[2]; cw[3] = ONE_LEAF_HASH[3];
                    } else {
                        cw[0] = ZERO_SUBTREE[0][0]; cw[1] = ZERO_SUBTREE[0][1];
                        cw[2] = ZERO_SUBTREE[0][2]; cw[3] = ZERO_SUBTREE[0][3];
                    }
                } else {
                    uint32_t di = desc * n + w;
                    const uint64_t* dg = field_words + (size_t)(di << 2);
                    cw[0] = dg[0]; cw[1] = dg[1]; cw[2] = dg[2]; cw[3] = dg[3];
                }
            }
        }
        return cw[i & 3];
    }
};

__global__ void field_parent_hash_kernel(const Fe* __restrict__ fields,
                                         const uint32_t* __restrict__ bools,
                                         const uint32_t* __restrict__ leaf_desc,
                                         const uint32_t* __restrict__ parent_list,
                                         uint32_t list_count,
                                         uint64_t* __restrict__ tree, uint32_t n,
                                         uint32_t bool_nwords, uint32_t raw_leaves,
                                         uint32_t out_off) {
    uint32_t idx = blockIdx.y;
    if (idx >= list_count) return;
    uint32_t p = parent_list[idx];
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t w = blockIdx.x * blockDim.x + threadIdx.x; w < n; w += stride) {
        FieldParentLoader loader(fields, bools, leaf_desc, n, bool_nwords, w, p, raw_leaves);
        uint64_t dig[4];
        sha3_parent_stream(loader, dig);
        uint32_t cell = (out_off + idx) * n + w;
        uint64_t* out = tree + (size_t)(cell << 2);
        out[0] = dig[0]; out[1] = dig[1]; out[2] = dig[2]; out[3] = dig[3];
    }
}

struct Level2Loader {
    const uint64_t* tree;
    const uint32_t* bools;
    const uint32_t* leaf_desc;
    const uint64_t* bool_parent_hash;
    const uint8_t* bottom_is_bool;
    const uint32_t* bottom_tree_slot;
    uint32_t n, bool_nwords, w, p, bottom_off, bottom_count, raw_leaves;
    mutable uint32_t cached_child;
    mutable uint64_t cw[4];
    __device__ __forceinline__ Level2Loader(const uint64_t* tree_,
                                            const uint32_t* bools_,
                                            const uint32_t* leaf_desc_,
                                            const uint64_t* bool_parent_hash_,
                                            const uint8_t* bottom_is_bool_,
                                            const uint32_t* bottom_tree_slot_,
                                            uint32_t n_, uint32_t bool_nwords_,
                                            uint32_t w_, uint32_t p_,
                                            uint32_t bottom_off_, uint32_t bottom_count_,
                                            uint32_t raw_leaves_)
        : tree(tree_), bools(bools_), leaf_desc(leaf_desc_),
          bool_parent_hash(bool_parent_hash_), bottom_is_bool(bottom_is_bool_),
          bottom_tree_slot(bottom_tree_slot_),
          n(n_), bool_nwords(bool_nwords_), w(w_), p(p_), bottom_off(bottom_off_),
          bottom_count(bottom_count_), raw_leaves(raw_leaves_), cached_child(0xffffffffu) {}
    __device__ __forceinline__ uint64_t operator()(int i) const {
        uint32_t child = (uint32_t)(i >> 2);
        if (child != cached_child) {
            cached_child = child;
            uint32_t bottom_idx = p * 8u + child;
            if (bottom_idx >= bottom_count) {
                cw[0] = ZERO_SUBTREE[1][0]; cw[1] = ZERO_SUBTREE[1][1];
                cw[2] = ZERO_SUBTREE[1][2]; cw[3] = ZERO_SUBTREE[1][3];
            } else if (bottom_is_bool[bottom_idx]) {
                uint32_t code = 0;
                uint32_t base = bottom_idx * 8u;
                #pragma unroll
                for (int j=0;j<8;j++) {
                    uint32_t leaf = base + (uint32_t)j;
                    if (leaf < raw_leaves) {
                        uint32_t desc = leaf_desc[leaf];
                        uint32_t slot = desc & INDEX_MASK;
                        uint8_t b = load_bool_packed(bools, slot, bool_nwords, w);
                        code |= ((uint32_t)b & 1u) << j;
                    }
                }
                const uint64_t* h = bool_parent_hash + (size_t)code * 4;
                cw[0] = h[0]; cw[1] = h[1]; cw[2] = h[2]; cw[3] = h[3];
            } else {
                uint32_t slot = bottom_tree_slot[bottom_idx];
                uint32_t cell = (bottom_off + slot) * n + w;
                const uint64_t* dg = tree + (size_t)(cell << 2);
                cw[0] = dg[0]; cw[1] = dg[1]; cw[2] = dg[2]; cw[3] = dg[3];
            }
        }
        return cw[i & 3];
    }
};

__global__ void level2_hash_kernel(uint64_t* __restrict__ tree,
                                   const uint32_t* __restrict__ bools,
                                   const uint32_t* __restrict__ leaf_desc,
                                   const uint64_t* __restrict__ bool_parent_hash,
                                   const uint8_t* __restrict__ bottom_is_bool,
                                   const uint32_t* __restrict__ bottom_tree_slot,
                                   uint32_t n, uint32_t bool_nwords, uint32_t raw_leaves,
                                   uint32_t bottom_off, uint32_t bottom_count,
                                   uint32_t out_off,
                                   const uint32_t* __restrict__ node_list,
                                   uint32_t list_count) {
    uint32_t idx = blockIdx.y;
    if (idx >= list_count) return;
    uint32_t p = node_list[idx];
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t w = blockIdx.x * blockDim.x + threadIdx.x; w < n; w += stride) {
        Level2Loader loader(tree, bools, leaf_desc, bool_parent_hash, bottom_is_bool,
                            bottom_tree_slot, n, bool_nwords, w, p, bottom_off,
                            bottom_count, raw_leaves);
        uint64_t dig[4];
        sha3_parent_stream(loader, dig);
        uint32_t cell = (out_off + idx) * n + w;
        uint64_t* out = tree + (size_t)(cell << 2);
        out[0] = dig[0]; out[1] = dig[1]; out[2] = dig[2]; out[3] = dig[3];
    }
}

struct ParentTreeLoader {
    const uint64_t* tree;
    const uint32_t* in_slot_map;
    uint32_t n, w, p, in_off, in_count, zero_level;
    mutable uint32_t cached_child;
    mutable uint64_t cw[4];
    __device__ __forceinline__ ParentTreeLoader(const uint64_t* tree_, const uint32_t* in_slot_map_,
                                                uint32_t n_, uint32_t w_, uint32_t p_,
                                                uint32_t in_off_, uint32_t in_count_,
                                                uint32_t zero_level_)
        : tree(tree_), in_slot_map(in_slot_map_), n(n_), w(w_), p(p_), in_off(in_off_),
          in_count(in_count_), zero_level(zero_level_), cached_child(0xffffffffu) {}
    __device__ __forceinline__ uint64_t operator()(int i) const {
        uint32_t child = (uint32_t)(i >> 2);
        if (child != cached_child) {
            cached_child = child;
            uint32_t child_idx = p * 8u + child;
            if (child_idx < in_count) {
                uint32_t slot = in_slot_map[child_idx];
                uint32_t cell = (in_off + slot) * n + w;
                const uint64_t* dg = tree + (size_t)(cell << 2);
                cw[0] = dg[0]; cw[1] = dg[1]; cw[2] = dg[2]; cw[3] = dg[3];
            } else {
                uint32_t zl = zero_level;
                cw[0] = ZERO_SUBTREE[zl][0]; cw[1] = ZERO_SUBTREE[zl][1];
                cw[2] = ZERO_SUBTREE[zl][2]; cw[3] = ZERO_SUBTREE[zl][3];
            }
        }
        return cw[i & 3];
    }
};

__global__ void parent_hash_kernel(uint64_t* __restrict__ tree, uint32_t n,
                                   const uint32_t* __restrict__ node_list,
                                   uint32_t list_count,
                                   const uint32_t* __restrict__ in_slot_map,
                                   uint32_t out_off, uint32_t in_off,
                                   uint32_t in_count, uint32_t zero_level) {
    uint32_t idx = blockIdx.y;
    if (idx >= list_count) return;
    uint32_t p = node_list[idx];
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t w = blockIdx.x * blockDim.x + threadIdx.x; w < n; w += stride) {
        ParentTreeLoader loader(tree, in_slot_map, n, w, p, in_off, in_count, zero_level);
        uint64_t dig[4];
        sha3_parent_stream(loader, dig);
        uint32_t cell = (out_off + idx) * n + w;
        uint64_t* out = tree + (size_t)(cell << 2);
        out[0] = dig[0]; out[1] = dig[1]; out[2] = dig[2]; out[3] = dig[3];
    }
}

__constant__ uint64_t EMPTY_HASH[4];

__global__ void finalize_kernel(uint64_t* tree, const uint64_t* counters, uint32_t n,
                                uint64_t target, uint32_t generation,
                                uint64_t* out_proof_targets, uint32_t* hit_count,
                                GpuHit* hits, uint32_t padding_depth, uint32_t root_slot) {
    uint32_t w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= n) return;
    uint64_t root_words[4];
    memcpy(root_words, tree + ((size_t)root_slot * n + w) * 4, 32);
    for (uint32_t d=0; d<padding_depth; d++) {
        uint64_t wds[32];
        #pragma unroll
        for (int j=0;j<8;j++) {
            if (j==0) memcpy(&wds[0], root_words, 32);
            else memcpy(&wds[j*4], EMPTY_HASH, 32);
        }
        uint64_t dig[4];
        sha3_parent_words(wds, dig);
        memcpy(root_words, dig, 32);
    }
    const uint8_t* rb = (const uint8_t*)root_words;
    uint64_t value = 0;
    for (int i=0;i<64;i++) {
        uint64_t bit = (rb[i / 8] >> (i % 8)) & 1u;
        value = (value << 1) | bit;
    }
    uint64_t proof = (value == 0) ? 0xffffffffffffffffULL : (0xffffffffffffffffULL / value);
    if (out_proof_targets) out_proof_targets[w] = proof;
    if (proof >= target) {
        uint32_t idx = atomicAdd(hit_count, 1u);
        if (idx < 64u) {
            hits[idx].generation = generation;
            hits[idx]._pad = 0;
            hits[idx].counter = counters[w];
            hits[idx].proof_target = proof;
        }
    }
}

// ---------------------------------------------------------------------------
// Host-side C API
// ---------------------------------------------------------------------------
struct GpuWorkerC {
    GpuOp* d_ops;
    GpuOp* d_inv_ops;
    uint32_t ninv_ops;
    uint32_t scratch_off;
    bool has_inline_inv;
    GpuTerm* d_terms;
    GpuLc* d_lcs;
    GpuBitOut* d_bitouts;
    uint32_t* d_leaf_desc;
    Fe* d_fields;
    uint32_t* d_bools;
    uint64_t* d_tree;
    uint64_t* d_counters;
    uint32_t* d_hit_count;
    GpuHit* d_hits;
    uint64_t* d_proof_targets;
    uint64_t* d_bool_parent_hash;
    uint32_t* d_bool_parent_list;
    uint32_t* d_field_parent_list;
    uint8_t* d_bottom_is_bool;
    uint32_t* d_bottom_tree_slot;
    uint32_t bool_parent_count, field_parent_count;
    uint32_t* d_level_reps[10];
    uint32_t* d_level_slot_map[10];
    uint32_t level_rep_count[10];
    uint32_t nops, nterms, nlcs, nbitouts;
    uint32_t field_count, bool_count, raw_leaves;
    uint32_t public_len, public_bool_count, public_field_count;
    uint32_t padded_leaves, batch;
    uint32_t max_leaves, num_nodes, tree_size, padding_depth;
    uint32_t tree_slots;
    cudaStream_t stream_w, stream_h;
    cudaEvent_t ev_w[8];
    cudaEvent_t ev_pipe[3];
    uint32_t tree_levels;
    uint32_t level_off[10];
    uint32_t level_count[10];
    uint32_t total_tree_nodes;
    uint32_t root_slot;
};

static char g_last_error[512] = "ok";
static void set_err(const char* msg, cudaError_t err) {
    snprintf(g_last_error, sizeof(g_last_error), "%s: %s", msg, cudaGetErrorString(err));
}
extern "C" const char* gpu_last_error() { return g_last_error; }

static uint8_t floor_log8(uint32_t v) {
    uint64_t cap = 1; uint8_t d = 0;
    while (cap * 8ull <= v) { cap *= 8ull; d++; }
    return d;
}

extern "C" void* gpu_worker_create(const GpuOp* ops, uint32_t nops,
                                   const GpuTerm* terms, uint32_t nterms,
                                   const GpuLc* lcs, uint32_t nlcs,
                                   const GpuBitOut* bitouts, uint32_t nbitouts,
                                   const uint32_t* leaf_desc, uint32_t raw_leaves,
                                   uint32_t field_count, uint32_t bool_count,
                                   uint32_t public_len, uint32_t public_bool_count,
                                   uint32_t public_field_count, uint32_t padded_leaves,
                                   uint32_t batch,
                                   const uint32_t* empty_hash,
                                   const uint32_t* zero_subtrees,
                                   const uint32_t* one_leaf_hash,
                                   const uint32_t* bool_parent_hash,
                                   const uint32_t* leaf_class) {
    GpuWorkerC* w = new GpuWorkerC();
    memset(w, 0, sizeof(*w));
    std::vector<GpuOp> main_ops;
    std::vector<GpuOp> inv_ops;
    main_ops.reserve(nops);
    for (uint32_t i = 0; i < nops; i++) {
        if (ops[i].kind == 18u) inv_ops.push_back(ops[i]);
        else main_ops.push_back(ops[i]);
    }
    w->nops = (uint32_t)main_ops.size();
    w->ninv_ops = (uint32_t)inv_ops.size();
    w->has_inline_inv = false;
    for (const auto& op : main_ops) {
        if (op.kind == 1u || op.kind == 11u || op.kind == 12u) { w->has_inline_inv = true; break; }
    }
    w->nterms = nterms; w->nlcs = nlcs; w->nbitouts = nbitouts;
    w->field_count = field_count; w->bool_count = bool_count;
    w->raw_leaves = raw_leaves; w->public_len = public_len;
    w->public_bool_count = public_bool_count; w->public_field_count = public_field_count;
    w->padded_leaves = padded_leaves; w->batch = batch;
    // padded_leaves is expected to be next_power_of_8 built by the caller.
    w->max_leaves = padded_leaves;
    w->num_nodes = (w->max_leaves - 1u) / 7u;
    w->tree_size = w->max_leaves + w->num_nodes;
    uint8_t depth = floor_log8(w->tree_size);
    if (depth > 9) { snprintf(g_last_error, sizeof(g_last_error), "tree depth %u > 9", depth); delete w; return nullptr; }
    w->padding_depth = 9u - depth;
    // Sparse compact tree: level l (1..tree_levels) stores only the ceil(raw/8^l)
    // nodes that actually cover real leaves; padding-only subtrees are represented
    // by ZERO_SUBTREE[l] constants.
    w->tree_levels = floor_log8(w->max_leaves);
    w->tree_levels = w->tree_levels > 9u ? 9u : w->tree_levels;
    uint64_t total_nodes = 0;
    uint64_t div = 8;
    for (uint32_t l = 1; l <= w->tree_levels; l++) {
        uint64_t cnt = ((uint64_t)raw_leaves + div - 1) / div;
        if (cnt == 0) cnt = 1;
        w->level_off[l] = (uint32_t)total_nodes;
        w->level_count[l] = (uint32_t)cnt;
        total_nodes += cnt;
        div *= 8;
    }
    w->total_tree_nodes = (uint32_t)total_nodes;
    w->root_slot = w->tree_levels ? (w->level_off[w->tree_levels] + w->level_count[w->tree_levels] - 1u) : 0u;
    cudaError_t e;
    e = cudaMalloc(&w->d_ops, (size_t)w->nops * sizeof(GpuOp));
    if (e != cudaSuccess) { set_err("cudaMalloc ops", e); delete w; return nullptr; }
    e = cudaMemcpy(w->d_ops, main_ops.data(), (size_t)w->nops * sizeof(GpuOp), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { set_err("copy ops", e); delete w; return nullptr; }
    if (w->ninv_ops > 0) {
        e = cudaMalloc(&w->d_inv_ops, (size_t)w->ninv_ops * sizeof(GpuOp));
        if (e != cudaSuccess) { set_err("cudaMalloc inv ops", e); delete w; return nullptr; }
        e = cudaMemcpy(w->d_inv_ops, inv_ops.data(), (size_t)w->ninv_ops * sizeof(GpuOp), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { set_err("copy inv ops", e); delete w; return nullptr; }
    }
    e = cudaMalloc(&w->d_terms, (size_t)nterms * sizeof(GpuTerm));
    if (e != cudaSuccess) { set_err("cudaMalloc terms", e); delete w; return nullptr; }
    e = cudaMemcpy(w->d_terms, terms, (size_t)nterms * sizeof(GpuTerm), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { set_err("copy terms", e); delete w; return nullptr; }
    e = cudaMalloc(&w->d_lcs, (size_t)(nlcs + 1) * sizeof(GpuLc));
    if (e != cudaSuccess) { set_err("cudaMalloc lcs", e); delete w; return nullptr; }
    e = cudaMemcpy(w->d_lcs, lcs, (size_t)nlcs * sizeof(GpuLc), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { set_err("copy lcs", e); delete w; return nullptr; }
    e = cudaMalloc(&w->d_bitouts, (size_t)(nbitouts + 1) * sizeof(GpuBitOut));
    if (e != cudaSuccess) { set_err("cudaMalloc bitouts", e); delete w; return nullptr; }
    e = cudaMemcpy(w->d_bitouts, bitouts, (size_t)nbitouts * sizeof(GpuBitOut), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { set_err("copy bitouts", e); delete w; return nullptr; }
    e = cudaMalloc(&w->d_leaf_desc, (size_t)raw_leaves * sizeof(uint32_t));
    if (e != cudaSuccess) { set_err("cudaMalloc leaf_desc", e); delete w; return nullptr; }
    e = cudaMemcpy(w->d_leaf_desc, leaf_desc, (size_t)raw_leaves * sizeof(uint32_t), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { set_err("copy leaf_desc", e); delete w; return nullptr; }
    size_t field_bytes = (size_t)field_count * (size_t)batch * sizeof(Fe);
    e = cudaMalloc(&w->d_fields, field_bytes ? field_bytes : 1);
    if (e != cudaSuccess) { set_err("cudaMalloc fields", e); delete w; return nullptr; }
    size_t bool_words_max = ((size_t)batch + 31u) / 32u;
    size_t bool_bytes = (size_t)bool_count * bool_words_max * sizeof(uint32_t);
    e = cudaMalloc(&w->d_bools, bool_bytes ? bool_bytes : 1);
    if (e != cudaSuccess) { set_err("cudaMalloc bools", e); delete w; return nullptr; }
    e = cudaMalloc(&w->d_counters, (size_t)batch * sizeof(uint64_t));
    if (e != cudaSuccess) { set_err("cudaMalloc counters", e); delete w; return nullptr; }
    e = cudaMalloc(&w->d_hit_count, sizeof(uint32_t));
    if (e != cudaSuccess) { set_err("cudaMalloc hit_count", e); delete w; return nullptr; }
    e = cudaMalloc(&w->d_hits, 64 * sizeof(GpuHit));
    if (e != cudaSuccess) { set_err("cudaMalloc hits", e); delete w; return nullptr; }
    e = cudaMalloc(&w->d_proof_targets, (size_t)batch * sizeof(uint64_t));
    if (e != cudaSuccess) { set_err("cudaMalloc proof_targets", e); delete w; return nullptr; }
    e = cudaMemcpyToSymbol(EMPTY_HASH, empty_hash, 8 * sizeof(uint32_t));
    if (e != cudaSuccess) { set_err("copy empty hash", e); delete w; return nullptr; }
    e = cudaMemcpyToSymbol(ZERO_SUBTREE, zero_subtrees, 10 * 4 * sizeof(uint64_t));
    if (e != cudaSuccess) { set_err("copy zero subtrees", e); delete w; return nullptr; }
    e = cudaMemcpyToSymbol(ONE_LEAF_HASH, one_leaf_hash, 8 * sizeof(uint32_t));
    if (e != cudaSuccess) { set_err("copy one leaf hash", e); delete w; return nullptr; }
    e = cudaMalloc(&w->d_bool_parent_hash, 256u * 4u * sizeof(uint64_t));
    if (e != cudaSuccess) { set_err("cudaMalloc bool parent hash", e); delete w; return nullptr; }
    e = cudaMemcpy(w->d_bool_parent_hash, bool_parent_hash, 256u * 8u * sizeof(uint32_t), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { set_err("copy bool parent hash", e); delete w; return nullptr; }
    // Pre-split bottom parents into all-boolean (LUT) vs field-bearing (SHA3),
    // and group structurally equivalent nodes at every tree level so each
    // unique subtree hash is computed once and copied to equivalent positions.
    {
        auto upload = [&](const std::vector<uint32_t>& v, uint32_t** dst,
                          const char* what) -> bool {
            if (v.empty()) { *dst = nullptr; return true; }
            cudaError_t e2 = cudaMalloc(dst, v.size() * sizeof(uint32_t));
            if (e2 != cudaSuccess) { set_err(what, e2); return false; }
            e2 = cudaMemcpy(*dst, v.data(), v.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
            if (e2 != cudaSuccess) { set_err(what, e2); return false; }
            return true;
        };
        const uint32_t PAD = 0xffffffffu;
        uint32_t bottom_count = w->tree_levels ? w->level_count[1] : 1u;
        std::vector<uint32_t> bool_list;
        std::vector<uint32_t> field_all;
        std::vector<uint8_t> has_field(bottom_count, 0);
        bool_list.reserve(bottom_count);
        field_all.reserve(bottom_count);
        for (uint32_t p = 0; p < bottom_count; p++) {
            bool hf = false;
            for (uint32_t j = 0; j < 8; j++) {
                uint32_t leaf = p * 8u + j;
                if (leaf < raw_leaves && (leaf_desc[leaf] & BOOL_FLAG) == 0) {
                    hf = true;
                    break;
                }
            }
            has_field[p] = hf ? 1 : 0;
            if (hf) field_all.push_back(p);
            else bool_list.push_back(p);
        }
        w->bool_parent_count = (uint32_t)bool_list.size();
        std::vector<uint8_t> is_bool(bottom_count, 0);
        for (uint32_t p : bool_list) is_bool[p] = 1;
        if (bottom_count > 0) {
            e = cudaMalloc(&w->d_bottom_is_bool, (size_t)bottom_count * sizeof(uint8_t));
            if (e != cudaSuccess) { set_err("cudaMalloc bottom_is_bool", e); delete w; return nullptr; }
            e = cudaMemcpy(w->d_bottom_is_bool, is_bool.data(), (size_t)bottom_count * sizeof(uint8_t), cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { set_err("copy bottom_is_bool", e); delete w; return nullptr; }
        }
        if (!bool_list.empty()) {
            e = cudaMalloc(&w->d_bool_parent_list, bool_list.size() * sizeof(uint32_t));
            if (e != cudaSuccess) { set_err("cudaMalloc bool parent list", e); delete w; return nullptr; }
            e = cudaMemcpy(w->d_bool_parent_list, bool_list.data(), bool_list.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { set_err("copy bool parent list", e); delete w; return nullptr; }
        }
        // Level-1 structural classes from leaf structural classes.
        std::vector<uint32_t> cls1(bottom_count);
        std::map<std::array<uint32_t, 8>, uint32_t> cmap1;
        for (uint32_t p = 0; p < bottom_count; p++) {
            std::array<uint32_t, 8> key;
            for (uint32_t j = 0; j < 8; j++) {
                uint32_t leaf = p * 8u + j;
                key[j] = (leaf < raw_leaves) ? leaf_class[leaf] : PAD;
            }
            auto it = cmap1.find(key);
            if (it == cmap1.end()) {
                uint32_t c = (uint32_t)cmap1.size();
                cmap1.emplace(key, c);
                cls1[p] = c;
            } else {
                cls1[p] = it->second;
            }
        }
        // Unique field-bearing bottom parents (representatives). Every field
        // bottom sparse index maps to its class representative's stored slot;
        // duplicate nodes are never materialized in global memory.
        std::vector<uint32_t> field_reps;
        std::vector<uint32_t> bottom_slot_map(bottom_count, 0);
        std::vector<uint32_t> slot_for_class1(cmap1.size(), 0);
        std::vector<uint8_t> seen_class1(cmap1.size(), 0);
        for (uint32_t p : field_all) {
            uint32_t c = cls1[p];
            if (!seen_class1[c]) {
                seen_class1[c] = 1;
                slot_for_class1[c] = (uint32_t)field_reps.size();
                field_reps.push_back(p);
            }
            bottom_slot_map[p] = slot_for_class1[c];
        }
        w->field_parent_count = (uint32_t)field_reps.size();
        if (!upload(field_reps, &w->d_field_parent_list, "upload field parent list")) return nullptr;
        if (!upload(bottom_slot_map, &w->d_bottom_tree_slot, "upload bottom slot map")) return nullptr;

        std::vector<uint32_t> prev_cls = std::move(cls1);
        uint32_t prev_cnt = bottom_count;
        std::vector<uint32_t> last_slot_map;
        for (uint32_t l = 2; l <= w->tree_levels; l++) {
            uint32_t cnt = w->level_count[l];
            std::vector<uint32_t> cur(cnt);
            std::vector<uint32_t> reps;
            std::vector<uint32_t> slot_map(cnt, 0);
            std::vector<uint32_t> slot_for_class;
            std::map<std::array<uint32_t, 8>, uint32_t> cmap;
            for (uint32_t p = 0; p < cnt; p++) {
                std::array<uint32_t, 8> key;
                for (uint32_t j = 0; j < 8; j++) {
                    uint32_t child = p * 8u + j;
                    key[j] = (child < prev_cnt) ? prev_cls[child] : PAD;
                }
                auto it = cmap.find(key);
                uint32_t c;
                if (it == cmap.end()) {
                    c = (uint32_t)cmap.size();
                    cmap.emplace(key, c);
                    slot_for_class.push_back((uint32_t)reps.size());
                    reps.push_back(p);
                } else {
                    c = it->second;
                }
                cur[p] = c;
                slot_map[p] = slot_for_class[c];
            }
            w->level_rep_count[l] = (uint32_t)reps.size();
            if (!upload(reps, &w->d_level_reps[l], "upload level reps")) return nullptr;
            if (!upload(slot_map, &w->d_level_slot_map[l], "upload level slot map")) return nullptr;
            if (l == w->tree_levels) last_slot_map = std::move(slot_map);
            prev_cls = std::move(cur);
            prev_cnt = cnt;
        }

        // Assign compact tree offsets: only stored representatives occupy space.
        uint32_t compact_total = 0;
        for (uint32_t l = 1; l <= w->tree_levels; l++) {
            w->level_off[l] = compact_total;
            uint32_t stored = (l == 1) ? w->field_parent_count : w->level_rep_count[l];
            compact_total += stored;
        }
        w->total_tree_nodes = compact_total;
        if (w->tree_levels == 1) {
            w->root_slot = w->level_off[1] + (bottom_count > 0 ? bottom_slot_map[0] : 0u);
            if (w->field_parent_count == 0) w->root_slot = w->level_off[1];
        } else if (w->tree_levels >= 2) {
            uint32_t top = w->tree_levels;
            uint32_t p_root = w->level_count[top] - 1u;
            uint32_t root_local = (p_root < last_slot_map.size()) ? last_slot_map[p_root] : 0u;
            w->root_slot = w->level_off[top] + root_local;
        } else {
            w->root_slot = 0;
        }
        uint32_t base_slots = compact_total > nlcs ? compact_total : nlcs;
        w->scratch_off = base_slots;
        uint32_t tree_slots = base_slots + (w->ninv_ops > 0 ? w->ninv_ops : 0u);
        if (tree_slots == 0) tree_slots = 1;
        w->tree_slots = tree_slots;
        e = cudaMalloc(&w->d_tree, (size_t)tree_slots * batch * 32);
        if (e != cudaSuccess) { set_err("cudaMalloc tree", e); delete w; return nullptr; }
    }
    if (getenv("ALEO_TREE_DEBUG")) {
        fprintf(stderr, "TREE DEBUG levels=%u bool_parents=%u field_parents=%u total_tree_nodes=%u tree_slots=%u root_slot=%u\n",
                w->tree_levels, w->bool_parent_count, w->field_parent_count, w->total_tree_nodes, w->tree_slots, w->root_slot);
        for (uint32_t l = 2; l <= w->tree_levels; l++) {
            fprintf(stderr, "  L%u sparse=%u reps=%u\n", l, w->level_count[l], w->level_rep_count[l]);
        }
    }
    e = cudaStreamCreateWithFlags(&w->stream_w, cudaStreamNonBlocking);
    if (e != cudaSuccess) { set_err("cudaStreamCreate w", e); delete w; return nullptr; }
    e = cudaStreamCreateWithFlags(&w->stream_h, cudaStreamNonBlocking);
    if (e != cudaSuccess) { set_err("cudaStreamCreate h", e); delete w; return nullptr; }
    for (int i = 0; i < 8; i++) {
        e = cudaEventCreate(&w->ev_w[i]);
        if (e != cudaSuccess) { set_err("cudaEventCreate ev_w", e); delete w; return nullptr; }
    }
    for (int i = 0; i < 3; i++) {
        e = cudaEventCreate(&w->ev_pipe[i]);
        if (e != cudaSuccess) { set_err("cudaEventCreate ev_pipe", e); delete w; return nullptr; }
    }
    return w;
}

extern "C" void gpu_worker_destroy(void* p) {
    if (!p) return;
    GpuWorkerC* w = (GpuWorkerC*)p;
    cudaFree(w->d_ops); if (w->d_inv_ops) cudaFree(w->d_inv_ops);
    cudaFree(w->d_terms); cudaFree(w->d_lcs); cudaFree(w->d_bitouts);
    cudaFree(w->d_leaf_desc); cudaFree(w->d_fields); cudaFree(w->d_bools);
    cudaFree(w->d_tree); cudaFree(w->d_counters); cudaFree(w->d_hit_count);
    cudaFree(w->d_hits); cudaFree(w->d_proof_targets);
    if (w->d_bool_parent_hash) cudaFree(w->d_bool_parent_hash);
    if (w->d_bool_parent_list) cudaFree(w->d_bool_parent_list);
    if (w->d_field_parent_list) cudaFree(w->d_field_parent_list);
    if (w->d_bottom_is_bool) cudaFree(w->d_bottom_is_bool);
    if (w->d_bottom_tree_slot) cudaFree(w->d_bottom_tree_slot);
    for (int l = 0; l < 10; l++) {
        if (w->d_level_reps[l]) cudaFree(w->d_level_reps[l]);
        if (w->d_level_slot_map[l]) cudaFree(w->d_level_slot_map[l]);
    }
    if (w->stream_w) cudaStreamDestroy(w->stream_w);
    if (w->stream_h) cudaStreamDestroy(w->stream_h);
    for (int i = 0; i < 8; i++) cudaEventDestroy(w->ev_w[i]);
    for (int i = 0; i < 3; i++) cudaEventDestroy(w->ev_pipe[i]);
    delete w;
}

// 4-stage software pipeline: witness sub-batches run sequentially on stream_w
// while hash stages of completed sub-batches run on stream_h, overlapping the
// memory/field-heavy witness with the INT32-bound Keccak tree hashing.
static int gpu_worker_run_pipeline(GpuWorkerC* w, const uint32_t* pub_bools,
                                   const uint64_t* pub_fields, const uint64_t* counters,
                                   uint32_t n, uint64_t target, uint32_t generation,
                                   int verify_mode, uint64_t* out_proof_targets,
                                   uint64_t* out_leaves_mont,
                                   uint32_t* out_hit_count, GpuHit* out_hits,
                                   uint64_t* out_profile_ns) {
    uint32_t K = 4;
    if (const char* ek = getenv("ALEO_PIPE_K")) {
        int kv = atoi(ek);
        if (kv >= 2 && kv <= 8) K = (uint32_t)kv;
    }
    while (K > 2 && (n % K != 0 || (n / K) % 32u != 0)) K--;
    const uint32_t sub_n = n / K;
    const uint32_t nwords_sub = sub_n / 32u;
    const uint32_t nwords_full = n / 32u;
    const bool prof = out_profile_ns != nullptr;
    auto t0 = std::chrono::steady_clock::now();
    cudaError_t e;
    Fe* fld[8];
    uint32_t* bl[8];
    uint64_t* tr[8];
    uint64_t* cnt[8];
    for (uint32_t k = 0; k < K; k++) {
        fld[k] = w->d_fields + (size_t)k * w->field_count * sub_n;
        bl[k] = w->d_bools + (size_t)k * w->bool_count * nwords_sub;
        tr[k] = w->d_tree + (size_t)k * w->tree_slots * sub_n * 4;
        cnt[k] = w->d_counters + (size_t)k * sub_n;
        uint32_t w0 = k * sub_n;
        if (w->public_bool_count > 0) {
            e = cudaMemcpy2D(bl[k], (size_t)w->bool_count * 4,
                             pub_bools + (size_t)(w0 / 32u) * w->public_bool_count,
                             (size_t)w->public_bool_count * 4,
                             (size_t)w->public_bool_count * 4, (size_t)nwords_sub,
                             cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { set_err("pipe copy pub bools", e); return 30; }
        }
        for (uint32_t s = 0; s < w->public_field_count; s++) {
            e = cudaMemcpy(fld[k] + (size_t)s * sub_n,
                           pub_fields + ((size_t)s * n + w0) * 4,
                           (size_t)sub_n * sizeof(Fe), cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { set_err("pipe copy pub fields", e); return 31; }
        }
        e = cudaMemcpy(cnt[k], counters + w0, (size_t)sub_n * sizeof(uint64_t),
                       cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { set_err("pipe copy counters", e); return 32; }
    }
    e = cudaMemset(w->d_hit_count, 0, sizeof(uint32_t));
    if (e != cudaSuccess) { set_err("pipe memset hit_count", e); return 33; }
    Fe* d_verify = nullptr;
    if (verify_mode && out_leaves_mont) {
        size_t vbytes = (size_t)w->raw_leaves * (size_t)n * sizeof(Fe);
        e = cudaMalloc(&d_verify, vbytes);
        if (e != cudaSuccess) { set_err("pipe malloc verify", e); return 48; }
    }
    auto t1 = std::chrono::steady_clock::now();

    uint32_t bottom_off = w->tree_levels ? w->level_off[1] : 0u;
    uint32_t bottom_count = w->tree_levels ? w->level_count[1] : 1u;
    if (prof) cudaEventRecord(w->ev_pipe[0], w->stream_w);
    for (uint32_t k = 0; k < K; k++) {
        uint32_t blocks = (sub_n + 63u) / 64u;
        if (w->has_inline_inv) {
            witness_kernel<true><<<blocks, 64, 0, w->stream_w>>>(
                w->d_ops, w->nops, w->d_terms, w->d_lcs, w->d_bitouts,
                (Fe*)tr[k], fld[k], bl[k], sub_n, w->bool_count);
        } else {
            witness_kernel<false><<<blocks, 64, 0, w->stream_w>>>(
                w->d_ops, w->nops, w->d_terms, w->d_lcs, w->d_bitouts,
                (Fe*)tr[k], fld[k], bl[k], sub_n, w->bool_count);
        }
        e = cudaGetLastError(); if (e != cudaSuccess) { set_err("pipe witness_kernel", e); return 34; }
        if (w->ninv_ops > 0) {
            deferred_inv_kernel<<<blocks, 64, 0, w->stream_w>>>(
                w->d_inv_ops, w->ninv_ops, w->d_terms, w->d_lcs,
                (Fe*)tr[k], fld[k], bl[k], sub_n, w->bool_count, w->scratch_off);
            e = cudaGetLastError(); if (e != cudaSuccess) { set_err("pipe deferred_inv", e); return 52; }
        }
        if (d_verify) {
            size_t total = (size_t)w->raw_leaves * (size_t)sub_n;
            size_t mblocks_sz = (total + 255u) / 256u;
            uint32_t mblocks = mblocks_sz > 65535u ? 65535u : (uint32_t)mblocks_sz;
            if (mblocks == 0) mblocks = 1;
            materialize_kernel<<<mblocks, 256, 0, w->stream_w>>>(
                fld[k], bl[k], w->d_leaf_desc, d_verify, w->raw_leaves,
                w->bool_count, sub_n, n, k * sub_n);
            e = cudaGetLastError(); if (e != cudaSuccess) { set_err("pipe materialize", e); return 49; }
        }
        e = cudaEventRecord(w->ev_w[k], w->stream_w);
        if (e != cudaSuccess) { set_err("pipe record ev_w", e); return 35; }
        e = cudaStreamWaitEvent(w->stream_h, w->ev_w[k], 0);
        if (e != cudaSuccess) { set_err("pipe wait ev_w", e); return 36; }

        size_t leaf_tasks = (size_t)w->field_count * (size_t)sub_n;
        uint32_t hash_gx = (sub_n + 255u) / 256u;
        if (hash_gx == 0) hash_gx = 1;
        if (leaf_tasks > 0) {
            field_leaf_hash_kernel<<<dim3(hash_gx, w->field_count), 64, 0, w->stream_h>>>(
                fld[k], w->field_count, sub_n);
            e = cudaGetLastError(); if (e != cudaSuccess) { set_err("pipe field_leaf_hash", e); return 37; }
        }
        if (w->tree_levels < 2 && w->bool_parent_count > 0) {
            size_t bool_tasks = (size_t)w->bool_parent_count * sub_n;
            uint32_t lblocks = (uint32_t)((bool_tasks + 127u) / 128u);
            if (lblocks == 0) lblocks = 1;
            if (lblocks > 65535u) lblocks = 65535u;
            bool_parent_lut_kernel<<<lblocks, 128, 0, w->stream_h>>>(
                w->d_bool_parent_list, w->bool_parent_count, bl[k], w->d_leaf_desc,
                w->d_bool_parent_hash, tr[k], sub_n, w->bool_count, w->raw_leaves, bottom_off);
            e = cudaGetLastError(); if (e != cudaSuccess) { set_err("pipe bool_parent_lut", e); return 38; }
        }
        if (w->field_parent_count > 0) {
            field_parent_hash_kernel<<<dim3(hash_gx, w->field_parent_count), 64, 0, w->stream_h>>>(
                fld[k], bl[k], w->d_leaf_desc, w->d_field_parent_list, w->field_parent_count,
                tr[k], sub_n, w->bool_count, w->raw_leaves, bottom_off);
            e = cudaGetLastError(); if (e != cudaSuccess) { set_err("pipe field_parent_hash", e); return 39; }
        }
        if (w->tree_levels >= 2) {
            uint32_t out_off = w->level_off[2];
            uint32_t rep_count = w->level_rep_count[2];
            level2_hash_kernel<<<dim3(hash_gx, rep_count), 64, 0, w->stream_h>>>(
                tr[k], bl[k], w->d_leaf_desc, w->d_bool_parent_hash, w->d_bottom_is_bool,
                w->d_bottom_tree_slot,
                sub_n, w->bool_count, w->raw_leaves, bottom_off, bottom_count, out_off,
                w->d_level_reps[2], rep_count);
            e = cudaGetLastError(); if (e != cudaSuccess) { set_err("pipe level2_hash", e); return 41; }
        }
        for (uint32_t l = 3; l <= w->tree_levels; l++) {
            uint32_t out_off = w->level_off[l];
            uint32_t rep_count = w->level_rep_count[l];
            parent_hash_kernel<<<dim3(hash_gx, rep_count), 64, 0, w->stream_h>>>(
                tr[k], sub_n, w->d_level_reps[l], rep_count,
                w->d_level_slot_map[l-1], out_off,
                w->level_off[l-1], w->level_count[l-1], l-1);
            e = cudaGetLastError(); if (e != cudaSuccess) { set_err("pipe parent_hash", e); return 42; }
        }
        uint32_t fblocks = (sub_n + 63u) / 64u;
        finalize_kernel<<<fblocks, 64, 0, w->stream_h>>>(
            tr[k], cnt[k], sub_n, target, generation,
            out_proof_targets ? (w->d_proof_targets + (size_t)k * sub_n) : nullptr,
            w->d_hit_count, w->d_hits, w->padding_depth, w->root_slot);
        e = cudaGetLastError(); if (e != cudaSuccess) { set_err("pipe finalize", e); return 43; }
    }
    if (prof) cudaEventRecord(w->ev_pipe[1], w->stream_w);
    if (prof) cudaEventRecord(w->ev_pipe[2], w->stream_h);
    e = cudaStreamSynchronize(w->stream_w);
    if (e != cudaSuccess) { set_err("pipe sync w", e); return 44; }
    e = cudaStreamSynchronize(w->stream_h);
    if (e != cudaSuccess) { set_err("pipe sync h", e); return 45; }
    auto t2 = std::chrono::steady_clock::now();
    if (d_verify) {
        size_t vbytes = (size_t)w->raw_leaves * (size_t)n * sizeof(Fe);
        e = cudaMemcpy(out_leaves_mont, d_verify, vbytes, cudaMemcpyDeviceToHost);
        cudaFree(d_verify);
        if (e != cudaSuccess) { set_err("pipe copy leaves back", e); return 50; }
    }
    if (verify_mode && out_proof_targets) {
        e = cudaMemcpy(out_proof_targets, w->d_proof_targets,
                       (size_t)n * sizeof(uint64_t), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) { set_err("pipe copy proof_targets", e); return 51; }
    }
    if (out_hit_count) {
        e = cudaMemcpy(out_hit_count, w->d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) { set_err("pipe copy hit_count", e); return 46; }
    }
    if (out_hits) {
        e = cudaMemcpy(out_hits, w->d_hits, 64 * sizeof(GpuHit), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) { set_err("pipe copy hits", e); return 47; }
    }
    if (prof) {
        for (int i = 0; i < 7; i++) out_profile_ns[i] = 0;
        float wms = 0.0f;
        cudaEventElapsedTime(&wms, w->ev_pipe[0], w->ev_pipe[1]);
        out_profile_ns[0] = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        out_profile_ns[1] = (uint64_t)(wms * 1e6f);
        out_profile_ns[6] = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t0).count();
    }
    return 0;
}

static int gpu_worker_run_impl(void* p, const uint32_t* pub_bools, const uint64_t* pub_fields,
                               const uint64_t* counters, uint32_t n, uint64_t target,
                               uint32_t generation, int verify_mode,
                               uint64_t* out_proof_targets, uint64_t* out_leaves_mont,
                               uint32_t* out_hit_count, GpuHit* out_hits,
                               uint64_t* out_profile_ns) {
    GpuWorkerC* w = (GpuWorkerC*)p;
    if (n == 0 || n > w->batch) { snprintf(g_last_error, sizeof(g_last_error), "invalid batch"); return 1; }
    if (!getenv("ALEO_NO_PIPE") && n >= 4096u && (n % 64u) == 0u) {
        return gpu_worker_run_pipeline(w, pub_bools, pub_fields, counters, n, target,
                                       generation, verify_mode, out_proof_targets,
                                       out_leaves_mont, out_hit_count, out_hits,
                                       out_profile_ns);
    }
    cudaError_t e;
    int prof = out_profile_ns != nullptr;
    cudaEvent_t ev[7];
    if (prof) {
        for (int i=0;i<7;i++) {
            e = cudaEventCreate(&ev[i]);
            if (e != cudaSuccess) { set_err("profile event create", e); return 1; }
        }
        cudaEventRecord(ev[0]);
    }
    uint32_t bool_nwords = (n + 31u) / 32u;
    size_t pub_bool_bytes = (size_t)w->public_bool_count * (size_t)bool_nwords * sizeof(uint32_t);
    if (pub_bool_bytes > 0) {
        e = cudaMemcpy2D(w->d_bools, (size_t)w->bool_count * 4,
                         pub_bools, (size_t)w->public_bool_count * 4,
                         (size_t)w->public_bool_count * 4, (size_t)bool_nwords,
                         cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { set_err("copy pub bools", e); return 2; }
    }
    size_t pub_field_bytes = (size_t)w->public_field_count * (size_t)n * sizeof(Fe);
    if (pub_field_bytes > 0) {
        e = cudaMemcpy(w->d_fields, pub_fields, pub_field_bytes, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { set_err("copy pub fields", e); return 3; }
    }
    e = cudaMemcpy(w->d_counters, counters, (size_t)n * sizeof(uint64_t), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { set_err("copy counters", e); return 4; }
    e = cudaMemset(w->d_hit_count, 0, sizeof(uint32_t));
    if (e != cudaSuccess) { set_err("memset hit_count", e); return 5; }
    if (prof) cudaEventRecord(ev[1]);

    uint32_t blocks = (n + 63u) / 64u;
    Fe* lc_cache = (Fe*)w->d_tree;
    if (w->has_inline_inv) {
        witness_kernel<true><<<blocks, 64>>>(w->d_ops, w->nops, w->d_terms, w->d_lcs,
                                             w->d_bitouts, lc_cache, w->d_fields, w->d_bools,
                                             n, w->bool_count);
    } else {
        witness_kernel<false><<<blocks, 64>>>(w->d_ops, w->nops, w->d_terms, w->d_lcs,
                                              w->d_bitouts, lc_cache, w->d_fields, w->d_bools,
                                              n, w->bool_count);
    }
    e = cudaGetLastError(); if (e != cudaSuccess) { set_err("witness_kernel", e); return 6; }
    if (w->ninv_ops > 0) {
        deferred_inv_kernel<<<blocks, 64>>>(w->d_inv_ops, w->ninv_ops,
                                            w->d_terms, w->d_lcs, lc_cache,
                                            w->d_fields, w->d_bools, n,
                                            w->bool_count, w->scratch_off);
        e = cudaGetLastError(); if (e != cudaSuccess) { set_err("deferred_inv_kernel", e); return 21; }
    }
    if (prof) cudaEventRecord(ev[2]);

    if (verify_mode && out_leaves_mont) {
        size_t vbytes = (size_t)w->raw_leaves * (size_t)n * sizeof(Fe);
        Fe* d_verify = nullptr;
        e = cudaMalloc(&d_verify, vbytes);
        if (e != cudaSuccess) { set_err("cudaMalloc verify", e); return 7; }
        size_t total = (size_t)w->raw_leaves * (size_t)n;
        size_t mblocks_sz = (total + 255u) / 256u;
        uint32_t mblocks = mblocks_sz > 65535u ? 65535u : (uint32_t)mblocks_sz;
        if (mblocks == 0) mblocks = 1;
        materialize_kernel<<<mblocks, 256>>>(w->d_fields, w->d_bools, w->d_leaf_desc,
                                             d_verify, w->raw_leaves, w->bool_count, n, n, 0);
        e = cudaGetLastError();
        if (e != cudaSuccess) { set_err("materialize_kernel", e); cudaFree(d_verify); return 8; }
        e = cudaMemcpy(out_leaves_mont, d_verify, vbytes, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) { set_err("copy leaves back", e); cudaFree(d_verify); return 9; }
        cudaFree(d_verify);
    }
    // Hash all field leaves in place (fields slot becomes the 32B leaf digest).
    uint32_t hash_gx = (n + 255u) / 256u;
    if (hash_gx == 0) hash_gx = 1;
    {
        size_t leaf_tasks = (size_t)w->field_count * (size_t)n;
        if (leaf_tasks > 0) {
            field_leaf_hash_kernel<<<dim3(hash_gx, w->field_count), 64>>>(
                w->d_fields, w->field_count, n);
            e = cudaGetLastError(); if (e != cudaSuccess) { set_err("field_leaf_hash_kernel", e); return 17; }
        }
    }
    if (prof) cudaEventRecord(ev[3]);

    // Sparse compact bottom level: all-boolean parents are resolved by the
    // 256-entry LUT lazily inside the level-2 parent loader (no global writes);
    // field-bearing parents hash their 8 children; padding-only parents omitted.
    uint32_t bottom_off = w->tree_levels ? w->level_off[1] : 0u;
    uint32_t bottom_count = w->tree_levels ? w->level_count[1] : 1u;
    if (w->tree_levels < 2 && w->bool_parent_count > 0) {
        // Small degenerate tree: root is the bottom level, materialize bool parents.
        size_t bool_tasks = (size_t)w->bool_parent_count * n;
        uint32_t lblocks = (uint32_t)((bool_tasks + 127u) / 128u);
        if (lblocks == 0) lblocks = 1;
        if (lblocks > 65535u) lblocks = 65535u;
        bool_parent_lut_kernel<<<lblocks, 128>>>(w->d_bool_parent_list, w->bool_parent_count,
                                                 w->d_bools, w->d_leaf_desc,
                                                 w->d_bool_parent_hash, w->d_tree, n,
                                                 w->bool_count, w->raw_leaves, bottom_off);
        e = cudaGetLastError(); if (e != cudaSuccess) { set_err("bool_parent_lut_kernel", e); return 10; }
    }
    if (w->field_parent_count > 0) {
        field_parent_hash_kernel<<<dim3(hash_gx, w->field_parent_count), 64>>>(
            w->d_fields, w->d_bools, w->d_leaf_desc,
            w->d_field_parent_list, w->field_parent_count,
            w->d_tree, n, w->bool_count, w->raw_leaves, bottom_off);
        e = cudaGetLastError(); if (e != cudaSuccess) { set_err("field_parent_hash_kernel", e); return 18; }
    }
    if (prof) cudaEventRecord(ev[4]);

    if (w->tree_levels >= 2) {
        uint32_t out_off = w->level_off[2];
        uint32_t rep_count = w->level_rep_count[2];
        level2_hash_kernel<<<dim3(hash_gx, rep_count), 64>>>(
            w->d_tree, w->d_bools, w->d_leaf_desc,
            w->d_bool_parent_hash, w->d_bottom_is_bool, w->d_bottom_tree_slot,
            n, w->bool_count, w->raw_leaves, bottom_off, bottom_count, out_off,
            w->d_level_reps[2], rep_count);
        e = cudaGetLastError(); if (e != cudaSuccess) { set_err("level2_hash_kernel", e); return 19; }
    }
    for (uint32_t l = 3; l <= w->tree_levels; l++) {
        uint32_t out_off = w->level_off[l];
        uint32_t rep_count = w->level_rep_count[l];
        parent_hash_kernel<<<dim3(hash_gx, rep_count), 64>>>(
            w->d_tree, n, w->d_level_reps[l], rep_count,
            w->d_level_slot_map[l-1], out_off,
            w->level_off[l-1], w->level_count[l-1], l-1);
        e = cudaGetLastError(); if (e != cudaSuccess) { set_err("parent_hash_kernel", e); return 11; }
    }
    if (prof) cudaEventRecord(ev[5]);

    uint32_t fblocks = (n + 63u) / 64u;
    finalize_kernel<<<fblocks, 64>>>(w->d_tree, w->d_counters, n, target, generation,
                                     verify_mode ? w->d_proof_targets : nullptr,
                                     w->d_hit_count, w->d_hits, w->padding_depth,
                                     w->root_slot);
    e = cudaGetLastError(); if (e != cudaSuccess) { set_err("finalize_kernel", e); return 12; }
    if (prof) cudaEventRecord(ev[6]);
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { set_err("cudaDeviceSynchronize", e); return 13; }

    if (verify_mode && out_proof_targets) {
        e = cudaMemcpy(out_proof_targets, w->d_proof_targets, (size_t)n * sizeof(uint64_t), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) { set_err("copy proof_targets", e); return 14; }
    }
    if (out_hit_count) {
        e = cudaMemcpy(out_hit_count, w->d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) { set_err("copy hit_count", e); return 15; }
    }
    if (out_hits) {
        e = cudaMemcpy(out_hits, w->d_hits, 64 * sizeof(GpuHit), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) { set_err("copy hits", e); return 16; }
    }
    if (prof) {
        int pairs[7][2] = {{0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{0,6}};
        for (int i=0;i<7;i++) {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev[pairs[i][0]], ev[pairs[i][1]]);
            out_profile_ns[i] = (uint64_t)(ms * 1e6f);
        }
        for (int i=0;i<7;i++) cudaEventDestroy(ev[i]);
    }
    return 0;
}

extern "C" int gpu_worker_run(void* p, const uint32_t* pub_bools, const uint64_t* pub_fields,
                              const uint64_t* counters, uint32_t n, uint64_t target,
                              uint32_t generation, int verify_mode,
                              uint64_t* out_proof_targets, uint64_t* out_leaves_mont,
                              uint32_t* out_hit_count, GpuHit* out_hits) {
    return gpu_worker_run_impl(p, pub_bools, pub_fields, counters, n, target, generation,
                               verify_mode, out_proof_targets, out_leaves_mont,
                               out_hit_count, out_hits, nullptr);
}

extern "C" int gpu_worker_run_profiled(void* p, const uint32_t* pub_bools, const uint64_t* pub_fields,
                                       const uint64_t* counters, uint32_t n, uint64_t target,
                                       uint32_t generation, int verify_mode,
                                       uint64_t* out_proof_targets, uint64_t* out_leaves_mont,
                                       uint32_t* out_hit_count, GpuHit* out_hits,
                                       uint64_t* out_profile_ns) {
    return gpu_worker_run_impl(p, pub_bools, pub_fields, counters, n, target, generation,
                               verify_mode, out_proof_targets, out_leaves_mont,
                               out_hit_count, out_hits, out_profile_ns);
}

extern "C" int gpu_selftest_pow2(const uint64_t* vals, uint32_t nvals,
                                 const uint64_t* coeffs, uint32_t ncoeffs,
                                 uint32_t* out_tested, uint32_t* out_mismatches) {
    if (!vals || !coeffs || nvals == 0 || ncoeffs == 0 || ncoeffs > 256u) {
        snprintf(g_last_error, sizeof(g_last_error), "invalid pow2 selftest args");
        return 1;
    }
    size_t vbytes = (size_t)nvals * sizeof(Fe);
    size_t cbytes = (size_t)ncoeffs * sizeof(Fe);
    Fe* d_vals = nullptr;
    Fe* d_coeffs = nullptr;
    uint32_t* d_mismatches = nullptr;
    cudaError_t e;
    e = cudaMalloc(&d_vals, vbytes);
    if (e != cudaSuccess) { set_err("selftest malloc vals", e); return 2; }
    e = cudaMalloc(&d_coeffs, cbytes);
    if (e != cudaSuccess) { set_err("selftest malloc coeffs", e); cudaFree(d_vals); return 2; }
    e = cudaMalloc(&d_mismatches, sizeof(uint32_t));
    if (e != cudaSuccess) {
        set_err("selftest malloc mismatches", e);
        cudaFree(d_vals); cudaFree(d_coeffs); return 2;
    }
    e = cudaMemcpy(d_vals, vals, vbytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        set_err("selftest copy vals", e);
        cudaFree(d_vals); cudaFree(d_coeffs); cudaFree(d_mismatches); return 3;
    }
    e = cudaMemcpy(d_coeffs, coeffs, cbytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        set_err("selftest copy coeffs", e);
        cudaFree(d_vals); cudaFree(d_coeffs); cudaFree(d_mismatches); return 3;
    }
    e = cudaMemset(d_mismatches, 0, sizeof(uint32_t));
    if (e != cudaSuccess) {
        set_err("selftest memset mismatches", e);
        cudaFree(d_vals); cudaFree(d_coeffs); cudaFree(d_mismatches); return 3;
    }
    size_t total = (size_t)nvals * (size_t)ncoeffs;
    size_t blocks_sz = (total + 255u) / 256u;
    uint32_t blocks = blocks_sz > 65535u ? 65535u : (uint32_t)blocks_sz;
    if (blocks == 0) blocks = 1;
    pow2_selftest_kernel<<<blocks, 256>>>(d_vals, nvals, d_coeffs, ncoeffs, d_mismatches);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        set_err("pow2_selftest_kernel", e);
        cudaFree(d_vals); cudaFree(d_coeffs); cudaFree(d_mismatches); return 4;
    }
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        set_err("selftest sync", e);
        cudaFree(d_vals); cudaFree(d_coeffs); cudaFree(d_mismatches); return 5;
    }
    uint32_t mismatches = 0;
    e = cudaMemcpy(&mismatches, d_mismatches, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
        set_err("selftest copy result", e);
        cudaFree(d_vals); cudaFree(d_coeffs); cudaFree(d_mismatches); return 6;
    }
    cudaFree(d_vals); cudaFree(d_coeffs); cudaFree(d_mismatches);
    if (out_tested) *out_tested = (uint32_t)total;
    if (out_mismatches) *out_mismatches = mismatches;
    return 0;
}

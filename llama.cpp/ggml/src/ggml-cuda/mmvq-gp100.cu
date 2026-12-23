// GP100 (sm_60) fp16 matrix-vector path at batch size 1 (Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0, IQ4_NL).
//
// sm_60 has no __dp4a: the generic MMVQ emulates every int8 dot with four scalar multiplies and is
// instruction-issue bound at ~45% of HBM2 bandwidth. GP100 does have full-rate half2 FMA, so here:
//   - activations are converted once to fp16, pre-scaled per 32-block by a power of two so that
//     max|y| < 2^15 (no overflow possible), with the exact fp32 block sum kept for the min term;
//   - weights are unpacked with byte permutes straight into SUBNORMAL half bit patterns, i.e. the
//     value q * 2^-24, which is exact and needs no magic-number subtraction; HFMA2 on sm_60 handles
//     subnormal operands at full rate;
//   - products accumulate in fp16 over one sub-block (16 terms per lane, bounded below 1.0), then
//     are flushed to fp32 with the sub-block scale.
// The result is ~10x closer to an fp64 reference than the q8_1 path it replaces (activation
// quantization to 8 bits dominates that path's error).
//
// Device code is compiled for sm_60 only, so every other architecture's SASS is unchanged.

#include "mmvq-gp100.cuh"
#include "mmid.cuh"
#include "unary.cuh"

#include <algorithm>
#include <cstdio>
#include <vector>


// Raw PRMT, default mode: selector bit 3 means sign-replicate. __byte_perm promises to ignore that bit,
// so the compiler masks every selector with 0x7777; the IQ4_XS lookup below never needs the mask.
static __device__ __forceinline__ uint32_t gp100_prmt(const uint32_t a, const uint32_t b, const uint32_t c) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

static __device__ __forceinline__ float gp100_byte_f(const uint32_t w, const int sel) {
    // byte `sel` of w -> float, exact: place it in the mantissa of 2^23 and subtract 2^23
    return __int_as_float(__byte_perm(w, 0x4B000000u, 0x7650 | sel)) - 8388608.f;
}

// x (f32, K) -> y (f16, K) with y = x * 2^k per 32-block, max|y| < 2^15;
// ys[b] = {2^(24-k), sum of the block's x}: 2^24 undoes the subnormal weight encoding;
// s16[2b + h] = sum of the block's 16-element half h (Q6_K sub-blocks are 16 wide).
static __global__ void gp100_prep_act(const float * __restrict__ x, half * __restrict__ y, float2 * __restrict__ ys,
                                      float * __restrict__ s16, const int nblocks, const int nb32 = 1 << 30, const int64_t stride_col = 0) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    const int b = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    const int l = threadIdx.x % WARP_SIZE;
    if (b >= nblocks) {
        return;
    }
    // column b / nb32 of src1 (stride_col floats apart), written contiguously: y is [ncols][K]
    const float v = x[(int64_t) (b / nb32) * stride_col + (b % nb32) * 32 + l];
    float a = fabsf(v);
    float s = v;
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, o));
        s += __shfl_xor_sync(0xFFFFFFFF, s, o);
    }
    if (l % 16 == 0) {
        s16[2 * b + l / 16] = s;
    }
    a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, 16));
    s += __shfl_xor_sync(0xFFFFFFFF, s, 16);
    int e = 0;
    if (a > 0.0f) {
        frexpf(a, &e); // a in [2^(e-1), 2^e)
    }
    const int k = 15 - e;
    y[b * 32 + l] = __float2half_rn(ldexpf(v, k));
    if (l == 0) {
        ys[b] = make_float2(ldexpf(1.0f, 24 - k), s);
    }
#else
    GGML_UNUSED_VARS(x, y, ys, s16, nblocks, nb32, stride_col);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Warp-reduce the RT row sums and store. With GLU the kernel ran rows [0,R) of ffn_up and [R,2R) of ffn_gate
// for the same outputs, and stores swiglu = silu(gate) * up (same formula as the unfused GLU op).
template <int R, bool GLU>
static __device__ __forceinline__ void gp100_store(float * sum, float * __restrict__ dst, const int row0, const int nrows, const int lane) {
    constexpr int RT = GLU ? 2*R : R;
#pragma unroll
    for (int r = 0; r < RT; r++) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum[r] += __shfl_xor_sync(0xFFFFFFFF, sum[r], o);
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        if (lane == 0 && row0 + r < nrows) {
            dst[row0 + r] = GLU ? ggml_cuda_op_silu_single(sum[R + r]) * sum[r] : sum[r];
        }
    }
}

// Same, but the block's four warps each summed a different slice of K, so their sums are combined through
// shared memory before the store. For short matrices one warp per row over the whole K is a latency chain:
// a 24-row ssm_alpha at K=5120 walks 160 weight blocks serially, and the generic kernel beat us there.
template <int R, bool GLU>
static __device__ __forceinline__ void gp100_store_ksplit(float * sum, float * __restrict__ dst, const int row0,
                                                          const int nrows, const int lane, const int warp) {
    constexpr int RT = GLU ? 2*R : R;
    __shared__ float red[4][RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum[r] += __shfl_xor_sync(0xFFFFFFFF, sum[r], o);
        }
        if (lane == 0) {
            red[warp][r] = sum[r];
        }
    }
    __syncthreads();
    if (warp != 0) {
        return;
    }
#pragma unroll
    for (int r = 0; r < RT; r++) {
        sum[r] = red[0][r] + red[1][r] + red[2][r] + red[3][r];
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        if (lane == 0 && row0 + r < nrows) {
            dst[row0 + r] = GLU ? ggml_cuda_op_silu_single(sum[R + r]) * sum[r] : sum[r];
        }
    }
}

// One warp computes R rows. Within a warp, 4 groups of 8 threads each take one super-block per
// iteration; thread t of a group owns sub-blocks 2*(t/2) and 2*(t/2)+1, positions 16*(t%2)..+15.
// Q4_K and Q5_K share the super-block header (d, dmin, 12 bytes of 6-bit scales/mins) and the low-nibble
// layout; Q5_K adds 32 bytes of high bits between the header and the nibbles.
template <ggml_type type> struct gp100_kq;
template <> struct gp100_kq<GGML_TYPE_Q4_K> { typedef block_q4_K block; static constexpr int qs_u4 = 1; static constexpr bool has_qh = false; };
template <> struct gp100_kq<GGML_TYPE_Q5_K> { typedef block_q5_K block; static constexpr int qs_u4 = 3; static constexpr bool has_qh = true;  };

template <ggml_type type, int R, bool GLU>
static __global__ void __launch_bounds__(128) gp100_mmvq_kq(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int RT = GLU ? 2*R : R; // with GLU: R rows of ffn_up, then the same R rows of ffn_gate
    GGML_UNUSED(s16);
    typedef typename gp100_kq<type>::block block;
    constexpr int U4_PER_BLOCK = sizeof(block) / sizeof(uint4); // q4_K 9, q5_K 11
    static_assert(sizeof(block) % sizeof(uint4) == 0, "block must be a whole number of uint4");

    const int lane = threadIdx.x % WARP_SIZE;
    const int row0 = (blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE) * R;
    const int g  = lane / 8;
    const int t  = lane % 8;
    const int jj = t / 2;
    const int hf = t % 2;

    const uint4 * base[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        const block * W = (const block *) ((GLU && r >= R) ? vG : vW);
        const int row = min(row0 + r % R, nrows - 1); // clamp: out-of-range rows are computed but not stored
        base[r] = (const uint4 *) (W + (int64_t) row * stride_row + g);
    }

    // per-thread 6-bit scale decode: sub-blocks j<4: sc = A&63, m = B&63;
    // j>=4: sc = (C&0xF)|((A>>6)<<4), m = (C>>4)|((B>>6)<<4)   (A,B,C = scales[0..3], [4..7], [8..11])
    const bool     hi_sc = jj >= 2;
    const uint32_t mA = hi_sc ? 0u : 0x3F3F3F3Fu;
    const uint32_t mC = hi_sc ? 0x0F0F0F0Fu : 0u;
    const uint32_t mS = hi_sc ? 0x30303030u : 0u;
    const uint32_t mH = hf ? 0u : ~0u; // the two halves of a sub-block share its min: add it once
    const int      bsel = 2 * (jj & 1);

    float sum[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        sum[r] = 0.0f;
    }

    for (int sb = g; sb < nsb; sb += 4) {
        uint4 hd[RT], qh[RT], qs[RT];
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint4 * p = base[r] + (sb - g) * U4_PER_BLOCK;
            hd[r] = __ldg(p);                                  // d, dmin, scales[12]
            qh[r] = gp100_kq<type>::has_qh ? __ldg(p + 1 + hf) : make_uint4(0, 0, 0, 0); // q5_K high bits, positions 16*hf..
            qs[r] = __ldg(p + gp100_kq<type>::qs_u4 + t);      // low nibbles of sub-blocks 2jj (lo) and 2jj+1 (hi)
        }
        const uint4 * yp = (const uint4 *) (y + sb * 256 + 64 * jj + 16 * hf);
        const uint4 yv[4] = {__ldg(yp), __ldg(yp + 1), __ldg(yp + 4), __ldg(yp + 5)};
        const float4 sc4 = __ldg((const float4 *) (ys + sb * 8 + 2 * jj)); // {rescale_lo, sum_lo, rescale_hi, sum_hi}
        const half2 * YL = (const half2 *) &yv[0];
        const half2 * YH = (const half2 *) &yv[2];

#pragma unroll
        for (int r = 0; r < RT; r++) {
            half2 al = __float2half2_rn(0.0f);
            half2 ah = al;
            const uint32_t qsw[4] = {qs[r].x, qs[r].y, qs[r].z, qs[r].w};
            const uint32_t qhw[4] = {qh[r].x, qh[r].y, qh[r].z, qh[r].w};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint32_t w   = qsw[k];
                const uint32_t q   = qhw[k] >> (2 * jj);
                uint32_t vlo = w & 0x0F0F0F0Fu;          // one value per byte
                uint32_t vhi = (w >> 4) & 0x0F0F0F0Fu;
                if constexpr (gp100_kq<type>::has_qh) {  // q5_K: 5th bit
                    vlo |= (q & 0x01010101u) << 4;
                    vhi |= (q & 0x02020202u) << 3;
                }
                const uint32_t l0 = __byte_perm(vlo, 0, 0x4140); // bytes 0,1 -> two subnormal halves
                const uint32_t l1 = __byte_perm(vlo, 0, 0x4342); // bytes 2,3
                const uint32_t h0 = __byte_perm(vhi, 0, 0x4140);
                const uint32_t h1 = __byte_perm(vhi, 0, 0x4342);
                al = __hfma2(*(const half2 *) &l0, YL[2*k + 0], al);
                al = __hfma2(*(const half2 *) &l1, YL[2*k + 1], al);
                ah = __hfma2(*(const half2 *) &h0, YH[2*k + 0], ah);
                ah = __hfma2(*(const half2 *) &h1, YH[2*k + 1], ah);
            }
            const uint32_t A = hd[r].y;
            const uint32_t B = hd[r].z;
            const uint32_t C = hd[r].w;
            const uint32_t scw = (A & mA) | ( C       & mC) | ((A >> 2) & mS);
            const uint32_t mw  = ((B & mA) | ((C >> 4) & mC) | ((B >> 2) & mS)) & mH;
            const float2   dm  = __half22float2(*(const half2 *) &hd[r].x);
            const float    sl  = __half2float(__hadd(__low2half(al), __high2half(al)));
            const float    sh  = __half2float(__hadd(__low2half(ah), __high2half(ah)));
            sum[r] += dm.x * fmaf(gp100_byte_f(scw, bsel) * sc4.x, sl, gp100_byte_f(scw, bsel + 1) * sc4.z * sh)
                    - dm.y * fmaf(gp100_byte_f(mw,  bsel),  sc4.y,     gp100_byte_f(mw,  bsel + 1) * sc4.w);
        }
    }

    gp100_store<R, GLU>(sum, dst, row0, nrows, lane);
#else
    GGML_UNUSED_VARS(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Q4_K/Q5_K with 2..8 columns (speculative-decoding verification, small batches). Same weight path as the
// single-column kernel; each unpacked half2 of weights is FMA'd against every column, so the unpack cost -
// the expensive part on GP100 - is paid once per weight, not once per column. Kept separate from gp100_mmvq_kq
// on purpose: that one's load schedule is tuned in situ (see the note there).
template <ggml_type type, int R, int NC>
static __global__ void __launch_bounds__(128) gp100_mmvq_kq_nc(
        const void * __restrict__ vW, const half * __restrict__ y, const float2 * __restrict__ ys,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row, const int stride_dst) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    // v2: R rows stay in flight like the single-column kernel; each row's 32 weights per thread are unpacked
    // ONCE into 16 half2 registers, then every column is FMA'd against them. Column activations are re-read
    // per row through the read-only cache (all rows and warps of a block read the same addresses), so the
    // register cost of a column is 16, not 16 x R.
    typedef typename gp100_kq<type>::block block;
    constexpr int U4 = sizeof(block) / sizeof(uint4);
    const int K = nsb * QK_K;

    const int lane = threadIdx.x % WARP_SIZE;
    const int row0 = (blockIdx.x * 4 + threadIdx.x / WARP_SIZE) * R;
    const int g = lane / 8, t = lane % 8, jj = t / 2, hf = t % 2;

    const uint4 * base[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        base[r] = (const uint4 *) ((const block *) vW + (int64_t) min(row0 + r, nrows - 1) * stride_row + g);
    }
    const bool     hiS = jj >= 2;
    const uint32_t mA = hiS ? 0u : 0x3F3F3F3Fu, mC = hiS ? 0x0F0F0F0Fu : 0u, mS = hiS ? 0x30303030u : 0u;
    const int      bsel = 2 * (jj & 1);
    const uint32_t mH = hf ? 0u : ~0u;

    float sum[R][NC];
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            sum[r][c] = 0.0f;
        }
    }

    for (int sb = g; sb < nsb; sb += 4) {
        uint4 hd[R], qh[R], qs[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint4 * p = base[r] + (sb - g) * U4;
            hd[r] = __ldg(p);
            qh[r] = gp100_kq<type>::has_qh ? __ldg(p + 1 + hf) : make_uint4(0, 0, 0, 0);
            qs[r] = __ldg(p + gp100_kq<type>::qs_u4 + t);
        }
        const int yoff = sb * 256 + 64 * jj + 16 * hf;
        const int soff = sb * 8 + 2 * jj;
#pragma unroll
        for (int r = 0; r < R; r++) {
            uint32_t wl[8], wh[8]; // this row's 32 weights as subnormal half2: lo sub-block, hi sub-block
            const uint32_t qsw[4] = {qs[r].x, qs[r].y, qs[r].z, qs[r].w};
            const uint32_t qhw[4] = {qh[r].x, qh[r].y, qh[r].z, qh[r].w};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint32_t w = qsw[k], q = qhw[k] >> (2 * jj);
                uint32_t vlo = w & 0x0F0F0F0Fu, vhi = (w >> 4) & 0x0F0F0F0Fu;
                if constexpr (gp100_kq<type>::has_qh) {
                    vlo |= (q & 0x01010101u) << 4;
                    vhi |= (q & 0x02020202u) << 3;
                }
                wl[2*k] = __byte_perm(vlo, 0, 0x4140); wl[2*k + 1] = __byte_perm(vlo, 0, 0x4342);
                wh[2*k] = __byte_perm(vhi, 0, 0x4140); wh[2*k + 1] = __byte_perm(vhi, 0, 0x4342);
            }
            const uint32_t A = hd[r].y, B = hd[r].z, C = hd[r].w;
            const uint32_t scw = (A & mA) | (C & mC) | ((A >> 2) & mS);
            const uint32_t mw  = ((B & mA) | ((C >> 4) & mC) | ((B >> 2) & mS)) & mH;
            const float2 dm  = __half22float2(*(const half2 *) &hd[r].x);
            const float  sc0 = dm.x * gp100_byte_f(scw, bsel), sc1 = dm.x * gp100_byte_f(scw, bsel + 1);
            const float  m0  = dm.y * gp100_byte_f(mw,  bsel), m1  = dm.y * gp100_byte_f(mw,  bsel + 1);
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const uint4 * yp = (const uint4 *) (y + (int64_t) c * K + yoff);
                const uint4 y0 = __ldg(yp), y1 = __ldg(yp + 1), y2 = __ldg(yp + 4), y3 = __ldg(yp + 5);
                const float4 s4 = __ldg((const float4 *) (ys + (int64_t) c * (K / 32) + soff));
                const half2 * YL0 = (const half2 *) &y0; const half2 * YL1 = (const half2 *) &y1;
                const half2 * YH0 = (const half2 *) &y2; const half2 * YH1 = (const half2 *) &y3;
                half2 al = __float2half2_rn(0.0f), ah = al;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    al = __hfma2(*(const half2 *) &wl[k],     YL0[k], al);
                    al = __hfma2(*(const half2 *) &wl[4 + k], YL1[k], al);
                    ah = __hfma2(*(const half2 *) &wh[k],     YH0[k], ah);
                    ah = __hfma2(*(const half2 *) &wh[4 + k], YH1[k], ah);
                }
                const float sl = __half2float(__hadd(__low2half(al), __high2half(al)));
                const float sh = __half2float(__hadd(__low2half(ah), __high2half(ah)));
                float acc = sum[r][c];
                acc = fmaf(sc0, sl * s4.x, acc);
                acc = fmaf(sc1, sh * s4.z, acc);
                acc = fmaf(-m0, s4.y, acc);
                sum[r][c] = fmaf(-m1, s4.w, acc);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            float v = sum[r][c];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFF, v, o);
            }
            if (lane == 0 && row0 + r < nrows) {
                dst[(int64_t) c * stride_dst + row0 + r] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, y, ys, dst, nrows, nsb, stride_row, stride_dst);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// IQ4_XS: 8 sub-blocks of 32 with 6-bit scales, values from the 16-entry non-linear kvalues_iq4nl table.
// Thread t of a group owns sub-block t: qs[16t..16t+15], low nibbles = weights 0..15, high = 16..31.
// The table is stored +128 (all entries 1..241, so they fit an unsigned byte and a subnormal half);
// the 128 * sum(x) it adds is removed exactly in fp32 with the prep kernel's block sum.
// A 136-byte block is only 8-byte aligned, so it is loaded as uint2.
template <int R, bool GLU>
static __global__ void __launch_bounds__(128) gp100_mmvq_iq4_xs(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int RT = GLU ? 2*R : R; // with GLU: R rows of ffn_up, then the same R rows of ffn_gate
    GGML_UNUSED(s16);
    constexpr int U2_PER_BLOCK = sizeof(block_iq4_xs) / sizeof(uint2); // 17
    static_assert(sizeof(block_iq4_xs) % sizeof(uint2) == 0, "iq4_xs block must be a whole number of uint2");
    // kvalues_iq4nl + 128, little-endian bytes
    constexpr uint32_t T0 = 0x3F2D1801u, T1 = 0x766A5D4Fu, T2 = 0xA6998D81u, T3 = 0xF1D9C5B5u;

    const int lane = threadIdx.x % WARP_SIZE;
    const int row0 = (blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE) * R;
    const int g = lane / 8;
    const int t = lane % 8;

    const uint2 * base[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        const int row = min(row0 + r % R, nrows - 1);
        base[r] = (const uint2 *) ((const block_iq4_xs *) ((GLU && r >= R) ? vG : vW) + (int64_t) row * stride_row + g);
    }

    float sum[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        sum[r] = 0.0f;
    }

    for (int sb = g; sb < nsb; sb += 4) {
        uint2 hd[RT], q0[RT], q1[RT];
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint2 * p = base[r] + (sb - g) * U2_PER_BLOCK;
            hd[r] = __ldg(p);             // d | scales_h << 16, scales_l[4]
            q0[r] = __ldg(p + 1 + 2 * t); // qs[16t .. 16t+7]
            q1[r] = __ldg(p + 2 + 2 * t); // qs[16t+8 .. 16t+15]
        }
        const uint4 * yp = (const uint4 *) (y + sb * 256 + 32 * t);
        const uint4 yv[4] = {__ldg(yp), __ldg(yp + 1), __ldg(yp + 2), __ldg(yp + 3)};
        const float2 sc = __ldg(ys + sb * 8 + t); // {rescale, sum}
        const half2 * YL = (const half2 *) &yv[0]; // weights 0..15 of the sub-block
        const half2 * YH = (const half2 *) &yv[2]; // weights 16..31

#pragma unroll
        for (int r = 0; r < RT; r++) {
            half2 acc = __float2half2_rn(0.0f);
            const uint32_t qw[4] = {q0[r].x, q0[r].y, q1[r].x, q1[r].y};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                // nibbles of qw: [w(4k) lo, w(16+4k) hi, w(4k+1), w(17+4k), w(4k+2), w(18+4k), w(4k+3), w(19+4k)]
                const uint32_t q  = qw[k];
                // low-table lookups use q as is (indices >= 8 come out sign-replicated and are discarded by
                // the select); high-table lookups use q ^ 0x88888888, so bit 3 is clear exactly where needed
                const uint32_t qx = q ^ 0x88888888u;
                const uint32_t S  = ((q >> 1) & 0x44444444u) | 0x32103210u; // pick upper table half where bit 3 is set
                const uint32_t v0 = gp100_prmt(gp100_prmt(T0, T1, q),       gp100_prmt(T2, T3, qx),       S);
                const uint32_t v1 = gp100_prmt(gp100_prmt(T0, T1, q >> 16), gp100_prmt(T2, T3, qx >> 16), S >> 16);
                const uint32_t a = __byte_perm(v0, 0, 0x4240); // w(4k),    w(4k+1)
                const uint32_t b = __byte_perm(v1, 0, 0x4240); // w(4k+2),  w(4k+3)
                const uint32_t c = __byte_perm(v0, 0, 0x4341); // w(16+4k), w(17+4k)
                const uint32_t d = __byte_perm(v1, 0, 0x4341); // w(18+4k), w(19+4k)
                acc = __hfma2(*(const half2 *) &a, YL[2*k + 0], acc);
                acc = __hfma2(*(const half2 *) &b, YL[2*k + 1], acc);
                acc = __hfma2(*(const half2 *) &c, YH[2*k + 0], acc);
                acc = __hfma2(*(const half2 *) &d, YH[2*k + 1], acc);
            }
            const int   ls = ((hd[r].y >> (4 * t)) & 0xF) | (((hd[r].x >> (16 + 2 * t)) & 3) << 4);
            const float dl = __half2float(__ushort_as_half((unsigned short) (hd[r].x & 0xFFFF))) * (float) (ls - 32);
            const float s  = __half2float(__hadd(__low2half(acc), __high2half(acc)));
            sum[r] += dl * fmaf(s, sc.x, -128.0f * sc.y);
        }
    }

    gp100_store<R, GLU>(sum, dst, row0, nrows, lane);
#else
    GGML_UNUSED_VARS(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// IQ4_XS with 2..8 columns: the table lookup is done once per weight word and FMA'd against every column.
template <int R, int NC>
static __global__ void __launch_bounds__(128) gp100_mmvq_iq4_xs_nc(
        const void * __restrict__ vW, const half * __restrict__ y, const float2 * __restrict__ ys,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row, const int stride_dst) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int U2 = sizeof(block_iq4_xs) / sizeof(uint2); // 17
    constexpr uint32_t T0 = 0x3F2D1801u, T1 = 0x766A5D4Fu, T2 = 0xA6998D81u, T3 = 0xF1D9C5B5u;
    const int K = nsb * QK_K;

    const int lane = threadIdx.x % WARP_SIZE;
    const int row0 = (blockIdx.x * 4 + threadIdx.x / WARP_SIZE) * R;
    const int g = lane / 8;
    const int t = lane % 8;

    const uint2 * base[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        base[r] = (const uint2 *) ((const block_iq4_xs *) vW + (int64_t) min(row0 + r, nrows - 1) * stride_row + g);
    }
    float sum[R][NC];
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            sum[r][c] = 0.0f;
        }
    }

    for (int sb = g; sb < nsb; sb += 4) {
        uint2 hd[R], q0[R], q1[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint2 * p = base[r] + (sb - g) * U2;
            hd[r] = __ldg(p);
            q0[r] = __ldg(p + 1 + 2 * t);
            q1[r] = __ldg(p + 2 + 2 * t);
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
            uint32_t wv[16]; // this row's 32 weights (table value + 128) as subnormal half2, in y order
            const uint32_t qw[4] = {q0[r].x, q0[r].y, q1[r].x, q1[r].y};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint32_t q  = qw[k];
                const uint32_t qx = q ^ 0x88888888u;
                const uint32_t S  = ((q >> 1) & 0x44444444u) | 0x32103210u;
                const uint32_t v0 = gp100_prmt(gp100_prmt(T0, T1, q),       gp100_prmt(T2, T3, qx),       S);
                const uint32_t v1 = gp100_prmt(gp100_prmt(T0, T1, q >> 16), gp100_prmt(T2, T3, qx >> 16), S >> 16);
                wv[2*k]         = __byte_perm(v0, 0, 0x4240); // w(4k),    w(4k+1)
                wv[2*k + 1]     = __byte_perm(v1, 0, 0x4240); // w(4k+2),  w(4k+3)
                wv[8 + 2*k]     = __byte_perm(v0, 0, 0x4341); // w(16+4k), w(17+4k)
                wv[8 + 2*k + 1] = __byte_perm(v1, 0, 0x4341);
            }
            const int   ls = ((hd[r].y >> (4 * t)) & 0xF) | (((hd[r].x >> (16 + 2 * t)) & 3) << 4);
            const float dl = __half2float(__ushort_as_half((unsigned short) (hd[r].x & 0xFFFF))) * (float) (ls - 32);
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const uint4 * yp = (const uint4 *) (y + (int64_t) c * K + sb * 256 + 32 * t);
                const uint4 yv[4] = {__ldg(yp), __ldg(yp + 1), __ldg(yp + 2), __ldg(yp + 3)};
                const float2 sc = __ldg(ys + (int64_t) c * (K / 32) + sb * 8 + t);
                const half2 * Y = (const half2 *) yv;
                half2 acc = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; i++) {
                    acc = __hfma2(*(const half2 *) &wv[i], Y[i], acc);
                }
                const float sv = __half2float(__hadd(__low2half(acc), __high2half(acc)));
                sum[r][c] += dl * fmaf(sv, sc.x, -128.0f * sc.y);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            float v = sum[r][c];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFF, v, o);
            }
            if (lane == 0 && row0 + r < nrows) {
                dst[(int64_t) c * stride_dst + row0 + r] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, y, ys, dst, nrows, nsb, stride_row, stride_dst);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// int8 byte `sel` of w -> float, exact and full rate (no I2F): 2^23 + (b ^ 0x80) - (2^23 + 128)
static __device__ __forceinline__ float gp100_s8_f(const uint32_t w, const int sel) {
    return __int_as_float(__byte_perm(w ^ 0x80808080u, 0x4B000000u, 0x7650 | sel)) - 8388736.f;
}

// Q6_K: 210-byte blocks are only 2-byte aligned, so 32-bit loads straight from global memory are both
// scattered and many (13 per thread per block: 329 GB/s). Instead, a warp's 4 consecutive blocks of a row
// (840 contiguous bytes) are staged with coalesced 16-byte loads into a per-warp shared buffer, and each
// thread reads its 8-byte chunks from there with a funnel shift (8704x5120: 380 GB/s vs 246 generic).
// Thread t of a group owns half n = t/4 and positions l = 8*(t%4)..+7 of all four 32-runs of that half,
// i.e. 8 weights of each of 4 sixteen-wide sub-blocks. q (0..63) is used as a subnormal half; the -32
// offset is removed in fp32 with the per-16 sums, once per sub-block by the even thread of each pair.
template <int R, bool GLU>
static __global__ void __launch_bounds__(128) gp100_mmvq_q6_K(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int RT = GLU ? 2*R : R; // with GLU: R rows of ffn_up, then the same R rows of ffn_gate
    constexpr int STAGE_U4 = 56; // >= (15 + 4*210 + 15) / 16
    __shared__ uint4 stage[4][RT][STAGE_U4];

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int g = lane / 8;
    const int t = lane % 8;
    const int n = t / 4;
    const int c = t % 4;
    const int i0 = c / 2;
    const float offm = (c & 1) ? 0.0f : -32.0f;

    const uint4 * gp[RT];
    int mis[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        const uintptr_t a = (uintptr_t) ((const block_q6_K *) ((GLU && r >= R) ? vG : vW) + (int64_t) min(row0 + r % R, nrows - 1) * stride_row);
        gp[r]  = (const uint4 *) (a & ~(uintptr_t) 15);
        mis[r] = a & 15;
    }

    float sum[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        sum[r] = 0.0f;
    }

    const int nit = (nsb + 3) / 4;
    for (int it = 0; it < nit; it++) {
        const int  sb   = 4 * it + g;
        const bool act  = sb < nsb;
        const int  nblk = min(nsb - 4 * it, 4);

        int m[RT];
        uint4 v0[RT], v1[RT];
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const int off = mis[r] + 840 * it;
            const uint4 * src = gp[r] + (off >> 4);
            m[r] = off & 15;
            const int nu4 = (m[r] + 210 * nblk + 15) >> 4; // only the 16-byte chunks that hold these blocks
            v0[r] = lane      < nu4 ? __ldg(src + lane)      : make_uint4(0, 0, 0, 0);
            v1[r] = lane + 32 < nu4 ? __ldg(src + lane + 32) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < RT; r++) {
            stage[warp][r][lane] = v0[r];
            if (lane + 32 < STAGE_U4) {
                stage[warp][r][lane + 32] = v1[r];
            }
        }
        __syncwarp();

        const uint4 zero4 = make_uint4(0, 0, 0, 0);
        const uint4 * yp = (const uint4 *) (y + sb * 256 + 128 * n + 8 * c);
        const uint4 yv[4] = {act ? __ldg(yp) : zero4, act ? __ldg(yp + 4) : zero4, act ? __ldg(yp + 8) : zero4, act ? __ldg(yp + 12) : zero4};
        const float4 rs01 = act ? __ldg((const float4 *) (ys + sb * 8 + 4 * n))     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 rs23 = act ? __ldg((const float4 *) (ys + sb * 8 + 4 * n + 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float  rs[4] = {rs01.x, rs01.z, rs23.x, rs23.z};
        const float * sp = s16 + sb * 16 + 8 * n + i0;
        const float  so[4] = {act ? __ldg(sp + 0) * offm : 0.0f, act ? __ldg(sp + 2) * offm : 0.0f,
                              act ? __ldg(sp + 4) * offm : 0.0f, act ? __ldg(sp + 6) * offm : 0.0f};

#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint8_t  * bb  = (const uint8_t *) &stage[warp][r][0] + m[r] + 210 * g; // this group's block
            const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
            const uint32_t   shf = ((uintptr_t) bb & 3) * 8;
            auto ld8 = [&](const int byteoff) {
                const uint32_t * q = w + byteoff / 4;
                return make_uint2(__funnelshift_r(q[0], q[1], shf), __funnelshift_r(q[1], q[2], shf));
            };
            const uint2    L0 = ld8(64 * n + 8 * c);
            const uint2    L1 = ld8(64 * n + 32 + 8 * c);
            const uint2    QH = ld8(128 + 32 * n + 8 * c);
            const uint2    SC = ld8(192 + 8 * n);
            const uint32_t DW = __funnelshift_r(w[52], w[53], shf); // d at byte 208

            half2 acc[4];
#pragma unroll
            for (int mm = 0; mm < 4; mm++) {
                acc[mm] = __float2half2_rn(0.0f);
            }
            const uint32_t l0w[2] = {L0.x, L0.y};
            const uint32_t l1w[2] = {L1.x, L1.y};
            const uint32_t hw[2]  = {QH.x, QH.y};
#pragma unroll
            for (int k = 0; k < 2; k++) { // 4 bytes = positions 8c+4k .. +3
                const uint32_t a = l0w[k], b = l1w[k], h = hw[k];
                const uint32_t v[4] = {
                    ( a       & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4),
                    ( b       & 0x0F0F0F0Fu) | ((h & 0x0C0C0C0Cu) << 2),
                    ((a >> 4) & 0x0F0F0F0Fu) | ( h & 0x30303030u),
                    ((b >> 4) & 0x0F0F0F0Fu) | ((h >> 2) & 0x30303030u)};
#pragma unroll
                for (int mm = 0; mm < 4; mm++) {
                    const half2 * Y = (const half2 *) &yv[mm];
                    const uint32_t p0 = __byte_perm(v[mm], 0, 0x4140);
                    const uint32_t p1 = __byte_perm(v[mm], 0, 0x4342);
                    acc[mm] = __hfma2(*(const half2 *) &p0, Y[2*k + 0], acc[mm]);
                    acc[mm] = __hfma2(*(const half2 *) &p1, Y[2*k + 1], acc[mm]);
                }
            }
            // scales 8n + c/2 + {0,2,4,6}: bytes c/2 and c/2+2 of each 4-byte word
            const float sc[4] = {gp100_s8_f(SC.x, i0), gp100_s8_f(SC.x, i0 + 2), gp100_s8_f(SC.y, i0), gp100_s8_f(SC.y, i0 + 2)};
            float s = 0.0f;
#pragma unroll
            for (int mm = 0; mm < 4; mm++) {
                s = fmaf(sc[mm], fmaf(__half2float(__hadd(__low2half(acc[mm]), __high2half(acc[mm]))), rs[mm], so[mm]), s);
            }
            if (act) {
                sum[r] = fmaf(__half2float(__ushort_as_half((unsigned short) (DW & 0xFFFF))), s, sum[r]);
            }
        }
    }

    gp100_store<R, GLU>(sum, dst, row0, nrows, lane);
#else
    GGML_UNUSED_VARS(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Q6_K with 2..8 columns: same staging and unpack as gp100_mmvq_q6_K, one accumulator set per column.
template <int R, int NC>
static __global__ void __launch_bounds__(128) gp100_mmvq_q6_K_nc(
        const void * __restrict__ vW, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row, const int stride_dst) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int RT = R;
    const int K = nsb * QK_K;
    constexpr int STAGE_U4 = 56; // >= (15 + 4*210 + 15) / 16
    __shared__ uint4 stage[4][RT][STAGE_U4];

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int g = lane / 8;
    const int t = lane % 8;
    const int n = t / 4;
    const int c4 = t % 4;
    const int i0 = c4 / 2;
    const float offm = (c4 & 1) ? 0.0f : -32.0f;

    const uint4 * gp[RT];
    int mis[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        const uintptr_t a = (uintptr_t) ((const block_q6_K *) vW + (int64_t) min(row0 + r % R, nrows - 1) * stride_row);
        gp[r]  = (const uint4 *) (a & ~(uintptr_t) 15);
        mis[r] = a & 15;
    }

    float sum[RT][NC];
#pragma unroll
    for (int r = 0; r < RT; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            sum[r][c] = 0.0f;
        }
    }

    const int nit = (nsb + 3) / 4;
    for (int it = 0; it < nit; it++) {
        const int  sb   = 4 * it + g;
        const bool act  = sb < nsb;
        // activation reads use a clamped super-block so they are unconditional (identical for every row, so the
        // compiler loads them once per column rather than once per row); act gates only the accumulation
        const int  sbc  = act ? sb : nsb - 1;
        const int  nblk = min(nsb - 4 * it, 4);

        int m[RT];
        uint4 v0[RT], v1[RT];
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const int off = mis[r] + 840 * it;
            const uint4 * src = gp[r] + (off >> 4);
            m[r] = off & 15;
            const int nu4 = (m[r] + 210 * nblk + 15) >> 4; // only the 16-byte chunks that hold these blocks
            v0[r] = lane      < nu4 ? __ldg(src + lane)      : make_uint4(0, 0, 0, 0);
            v1[r] = lane + 32 < nu4 ? __ldg(src + lane + 32) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < RT; r++) {
            stage[warp][r][lane] = v0[r];
            if (lane + 32 < STAGE_U4) {
                stage[warp][r][lane + 32] = v1[r];
            }
        }
        __syncwarp();

        // per-column scales and -32 offsets do not depend on the row: load them once per iteration
        float rsc[NC][4], soc[NC][4];
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const float2 * ysc = ys + (int64_t) c * (K / 32);
            const float4 rs01 = __ldg((const float4 *) (ysc + sbc * 8 + 4 * n));
            const float4 rs23 = __ldg((const float4 *) (ysc + sbc * 8 + 4 * n + 2));
            rsc[c][0] = rs01.x; rsc[c][1] = rs01.z; rsc[c][2] = rs23.x; rsc[c][3] = rs23.z;
            const float * sp = s16 + (int64_t) c * (K / 16) + sbc * 16 + 8 * n + i0;
#pragma unroll
            for (int mm = 0; mm < 4; mm++) {
                soc[c][mm] = __ldg(sp + 2 * mm) * offm;
            }
        }
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint8_t  * bb  = (const uint8_t *) &stage[warp][r][0] + m[r] + 210 * g; // this group's block
            const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
            const uint32_t   shf = ((uintptr_t) bb & 3) * 8;
            auto ld8 = [&](const int byteoff) {
                const uint32_t * q = w + byteoff / 4;
                return make_uint2(__funnelshift_r(q[0], q[1], shf), __funnelshift_r(q[1], q[2], shf));
            };
            const uint2    L0 = ld8(64 * n + 8 * c4);
            const uint2    L1 = ld8(64 * n + 32 + 8 * c4);
            const uint2    QH = ld8(128 + 32 * n + 8 * c4);
            const uint2    SC = ld8(192 + 8 * n);
            const uint32_t DW = __funnelshift_r(w[52], w[53], shf);

            uint32_t wv[4][4]; // [run mm][2k + half]: this row's 32 weights as subnormal half2
            const uint32_t l0w[2] = {L0.x, L0.y};
            const uint32_t l1w[2] = {L1.x, L1.y};
            const uint32_t hw[2]  = {QH.x, QH.y};
#pragma unroll
            for (int k = 0; k < 2; k++) {
                const uint32_t a = l0w[k], b = l1w[k], h = hw[k];
                const uint32_t v[4] = {
                    ( a       & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4),
                    ( b       & 0x0F0F0F0Fu) | ((h & 0x0C0C0C0Cu) << 2),
                    ((a >> 4) & 0x0F0F0F0Fu) | ( h & 0x30303030u),
                    ((b >> 4) & 0x0F0F0F0Fu) | ((h >> 2) & 0x30303030u)};
#pragma unroll
                for (int mm = 0; mm < 4; mm++) {
                    wv[mm][2*k]     = __byte_perm(v[mm], 0, 0x4140);
                    wv[mm][2*k + 1] = __byte_perm(v[mm], 0, 0x4342);
                }
            }
            const float sc[4] = {gp100_s8_f(SC.x, i0), gp100_s8_f(SC.x, i0 + 2), gp100_s8_f(SC.y, i0), gp100_s8_f(SC.y, i0 + 2)};
            const float dd = __half2float(__ushort_as_half((unsigned short) (DW & 0xFFFF)));
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const uint4 * yp = (const uint4 *) (y + (int64_t) c * K + sbc * 256 + 128 * n + 8 * c4);
                const uint4 yv[4] = {__ldg(yp), __ldg(yp + 4), __ldg(yp + 8), __ldg(yp + 12)};
                float sacc = 0.0f;
#pragma unroll
                for (int mm = 0; mm < 4; mm++) {
                    const half2 * Y = (const half2 *) &yv[mm];
                    half2 acc = __float2half2_rn(0.0f);
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        acc = __hfma2(*(const half2 *) &wv[mm][i], Y[i], acc);
                    }
                    sacc = fmaf(sc[mm], fmaf(__half2float(__hadd(__low2half(acc), __high2half(acc))), rsc[c][mm], soc[c][mm]), sacc);
                }
                if (act) {
                    sum[r][c] = fmaf(dd, sacc, sum[r][c]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            float v = sum[r][c];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFF, v, o);
            }
            if (lane == 0 && row0 + r < nrows) {
                dst[(int64_t) c * stride_dst + row0 + r] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Q3_K: 110-byte blocks (hmask[32], qs[64], scales[12], d), 16 sub-blocks of 16 with signed 6-bit scales.
// Weight 128n + 32j + l = ((qs[32n+l] >> 2j) & 3) + 4 * (hmask[l] >> (4n+j) & 1) - 4. Staged like Q6_K
// (a warp's 4 consecutive blocks = 440 contiguous bytes, one 16-byte load per lane); thread t of a group owns
// half n = t/4 and positions l = 8*(t%4)..+7 of the four 32-runs of that half. q + 4 (0..7) is used as a
// subnormal half; the -4 is removed in fp32 with the per-16 sums, once per sub-block (even thread of a pair).
template <int R, bool GLU>
static __global__ void __launch_bounds__(128) gp100_mmvq_q3_K(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int RT = GLU ? 2*R : R;
    constexpr int BS = sizeof(block_q3_K); // 110
    constexpr int STAGE_U4 = (15 + 4*BS + 15) / 16 + 1; // + 1: funnel-shifted reads may touch one word past the end
    __shared__ uint4 stage[4][RT][STAGE_U4];

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int g = lane / 8;
    const int t = lane % 8;
    const int n = t / 4;
    const int c = t % 4;
    const int i0 = c / 2;
    const float offm = (c & 1) ? 0.0f : -4.0f;
    // scale words for this half: n=0 -> sub-blocks 0..3 and 4..7, n=1 -> 8..11 and 12..15
    const int sA  = 4 * n;     // low nibble source: A (n=0) or A >> 4 (n=1); same for B
    const int sC0 = 4 * n;     // high 2 bits of sub-blocks 0..3 / 8..11 from C >> (0 / 4)
    const int sC1 = 2 + 4 * n; // high 2 bits of sub-blocks 4..7 / 12..15 from C >> (2 / 6)

    const uint4 * gp[RT];
    int mis[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        const uintptr_t a = (uintptr_t) ((const block_q3_K *) ((GLU && r >= R) ? vG : vW) + (int64_t) min(row0 + r % R, nrows - 1) * stride_row);
        gp[r]  = (const uint4 *) (a & ~(uintptr_t) 15);
        mis[r] = a & 15;
    }

    float sum[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        sum[r] = 0.0f;
    }

    const int nit = (nsb + 3) / 4;
    for (int it = 0; it < nit; it++) {
        const int  sb   = 4 * it + g;
        const bool act  = sb < nsb;
        const int  nblk = min(nsb - 4 * it, 4);

        int m[RT];
        uint4 v0[RT];
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const int off = mis[r] + 4 * BS * it;
            m[r] = off & 15;
            const int nu4 = (m[r] + BS * nblk + 15) >> 4;
            v0[r] = lane < nu4 ? __ldg(gp[r] + (off >> 4) + lane) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < RT; r++) {
            if (lane < STAGE_U4) {
                stage[warp][r][lane] = v0[r];
            }
        }
        __syncwarp();

        const uint4 zero4 = make_uint4(0, 0, 0, 0);
        const uint4 * yp = (const uint4 *) (y + sb * 256 + 128 * n + 8 * c);
        const uint4 yv[4] = {act ? __ldg(yp) : zero4, act ? __ldg(yp + 4) : zero4, act ? __ldg(yp + 8) : zero4, act ? __ldg(yp + 12) : zero4};
        const float4 rs01 = act ? __ldg((const float4 *) (ys + sb * 8 + 4 * n))     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 rs23 = act ? __ldg((const float4 *) (ys + sb * 8 + 4 * n + 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float  rs[4] = {rs01.x, rs01.z, rs23.x, rs23.z};
        const float * sp = s16 + sb * 16 + 8 * n + i0;
        const float  so[4] = {act ? __ldg(sp + 0) * offm : 0.0f, act ? __ldg(sp + 2) * offm : 0.0f,
                              act ? __ldg(sp + 4) * offm : 0.0f, act ? __ldg(sp + 6) * offm : 0.0f};

#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint8_t  * bb  = (const uint8_t *) &stage[warp][r][0] + m[r] + BS * g; // this group's block
            const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
            const uint32_t   shf = ((uintptr_t) bb & 3) * 8;
            auto ld4 = [&](const int byteoff) { // 4 bytes at a 2-aligned offset
                const uint32_t * q = w + byteoff / 4;
                return __funnelshift_r(q[0], q[1], shf);
            };
            const uint32_t QS[2] = {ld4(32 + 32 * n + 8 * c), ld4(32 + 32 * n + 8 * c + 4)};
            const uint32_t HM[2] = {ld4(8 * c), ld4(8 * c + 4)};
            const uint32_t A = ld4(96), B = ld4(100), C = ld4(104);
            const uint32_t DW = ld4(108);
            const uint32_t W0 = ((A >> sA) & 0x0F0F0F0Fu) | (((C >> sC0) & 0x03030303u) << 4); // sub-blocks 8n + 0..3
            const uint32_t W1 = ((B >> sA) & 0x0F0F0F0Fu) | (((C >> sC1) & 0x03030303u) << 4); // sub-blocks 8n + 4..7

            half2 acc[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                acc[j] = __float2half2_rn(0.0f);
            }
#pragma unroll
            for (int k = 0; k < 2; k++) { // 4 bytes = positions 8c+4k .. +3
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const uint32_t v  = ((QS[k] >> (2 * j)) & 0x03030303u) | (((HM[k] >> (4 * n + j)) & 0x01010101u) << 2);
                    const half2 * Y   = (const half2 *) &yv[j];
                    const uint32_t p0 = __byte_perm(v, 0, 0x4140);
                    const uint32_t p1 = __byte_perm(v, 0, 0x4342);
                    acc[j] = __hfma2(*(const half2 *) &p0, Y[2*k + 0], acc[j]);
                    acc[j] = __hfma2(*(const half2 *) &p1, Y[2*k + 1], acc[j]);
                }
            }
            // sub-block 8n + 2j + c/2: j=0,1 -> bytes i0, i0+2 of W0; j=2,3 -> bytes i0, i0+2 of W1
            const float sc[4] = {gp100_byte_f(W0, i0) - 32.0f, gp100_byte_f(W0, i0 + 2) - 32.0f,
                                 gp100_byte_f(W1, i0) - 32.0f, gp100_byte_f(W1, i0 + 2) - 32.0f};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                s = fmaf(sc[j], fmaf(__half2float(__hadd(__low2half(acc[j]), __high2half(acc[j]))), rs[j], so[j]), s);
            }
            if (act) {
                sum[r] = fmaf(__half2float(__ushort_as_half((unsigned short) (DW & 0xFFFF))), s, sum[r]);
            }
        }
    }

    gp100_store<R, GLU>(sum, dst, row0, nrows, lane);
#else
    GGML_UNUSED_VARS(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Blocks of 32 weights with one fp16 scale: Q8_0 (34 bytes) and IQ4_NL (18 bytes). For K % 256 == 0 a row
// is 16-byte aligned and so is every run of 32 blocks (1088 / 576 bytes), so a warp stages 32 blocks of a
// row with aligned 16-byte loads and each lane takes one block from shared memory (2-byte aligned there,
// read with funnel shifts). Values are used +128 as unsigned subnormal halves (Q8_0: q ^ 0x80; IQ4_NL: the
// kvalues_iq4nl table stored +128, looked up like IQ4_XS); the 128 * sum(x) this adds is removed in fp32.
template <ggml_type type> struct gp100_b32;
template <> struct gp100_b32<GGML_TYPE_Q8_0>   { typedef block_q8_0   block; };
template <> struct gp100_b32<GGML_TYPE_IQ4_NL> { typedef block_iq4_nl block; };

// KS: how many of the block's four warps cooperate on one row group, each taking every KS-th chunk of K.
// KS = 1 is one warp per R rows over the whole K; KS = 4 shortens that chain fourfold for short matrices.
template <ggml_type type, int R, bool GLU, int KS>
static __global__ void __launch_bounds__(128) gp100_mmvq_b32(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int RT = GLU ? 2*R : R;
    typedef typename gp100_b32<type>::block block;
    constexpr int BS       = sizeof(block);
    constexpr int STAGE_U4 = (15 + 32 * BS + 15) / 16 + 1; // Q8_0: 70, IQ4_NL: 38 (+1 for funnel-shift tail)
    constexpr uint32_t T0 = 0x3F2D1801u, T1 = 0x766A5D4Fu, T2 = 0xA6998D81u, T3 = 0xF1D9C5B5u; // kvalues_iq4nl + 128
    __shared__ uint4 stage[4][RT][STAGE_U4];
    GGML_UNUSED(s16);

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row0 = (blockIdx.x * (4 / KS) + warp / KS) * R;
    const int nb   = nsb; // passed as K / 32 blocks per row

    const uint4 * gp[RT];
    int mis[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        const uintptr_t a = (uintptr_t) ((const block *) ((GLU && r >= R) ? vG : vW) + (int64_t) min(row0 + r % R, nrows - 1) * stride_row);
        gp[r]  = (const uint4 *) (a & ~(uintptr_t) 15);
        mis[r] = (int) (a & 15);
    }

    float sum[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        sum[r] = 0.0f;
    }

    for (int c0 = warp % KS; c0 * 32 < nb; c0 += KS) {
        const int b0   = c0 * 32;
        const int nblk = min(nb - b0, 32);
        int m[RT];
        uint4 v0[RT], v1[RT], v2[RT];
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const int off = mis[r] + b0 * BS;
            m[r] = off & 15;
            const int nu4 = (m[r] + nblk * BS + 15) >> 4;
            const uint4 * src = gp[r] + (off >> 4);
            v0[r] = lane      < nu4 ? __ldg(src + lane)      : make_uint4(0, 0, 0, 0);
            v1[r] = lane + 32 < nu4 ? __ldg(src + lane + 32) : make_uint4(0, 0, 0, 0);
            v2[r] = STAGE_U4 > 64 && lane + 64 < nu4 ? __ldg(src + lane + 64) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < RT; r++) {
            stage[warp][r][lane] = v0[r];
            if (lane + 32 < STAGE_U4) {
                stage[warp][r][lane + 32] = v1[r];
            }
            if (STAGE_U4 > 64 && lane + 64 < STAGE_U4) {
                stage[warp][r][lane + 64] = v2[r];
            }
        }
        __syncwarp();

        const int  b   = b0 + lane;
        const bool act = lane < nblk;
        const uint4 zero4 = make_uint4(0, 0, 0, 0);
        const uint4 * yp = (const uint4 *) (y + 32 * b);
        const uint4 yv[4] = {act ? __ldg(yp) : zero4, act ? __ldg(yp + 1) : zero4, act ? __ldg(yp + 2) : zero4, act ? __ldg(yp + 3) : zero4};
        const float2 sc = act ? __ldg(ys + b) : make_float2(0.0f, 0.0f); // {rescale, sum}
        const half2 * Y = (const half2 *) yv;

#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint8_t  * bb  = (const uint8_t *) &stage[warp][r][0] + m[r] + BS * lane; // this lane's block
            const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
            const uint32_t   shf = ((uintptr_t) bb & 3) * 8;          // 0 or 16
            const half       d   = __ushort_as_half((unsigned short) (__funnelshift_r(w[0], w[1], shf) & 0xFFFF));
            // qs start 2 bytes after d: word offset (shf+16)/32, shift (shf+16)%32
            const int      qo  = (shf + 16) / 32;
            const uint32_t qsh = (shf + 16) % 32;
            half2 acc = __float2half2_rn(0.0f);
            if constexpr (type == GGML_TYPE_Q8_0) {
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const uint32_t q  = __funnelshift_r(w[qo + k], w[qo + k + 1], qsh) ^ 0x80808080u; // q + 128, per byte
                    const uint32_t p0 = __byte_perm(q, 0, 0x4140);
                    const uint32_t p1 = __byte_perm(q, 0, 0x4342);
                    acc = __hfma2(*(const half2 *) &p0, Y[2*k + 0], acc);
                    acc = __hfma2(*(const half2 *) &p1, Y[2*k + 1], acc);
                }
            } else { // IQ4_NL: qs[j] low nibble = weight j, high = weight j+16 (same as an IQ4_XS sub-block)
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const uint32_t q  = __funnelshift_r(w[qo + k], w[qo + k + 1], qsh);
                    const uint32_t qx = q ^ 0x88888888u;
                    const uint32_t S  = ((q >> 1) & 0x44444444u) | 0x32103210u;
                    const uint32_t v0 = gp100_prmt(gp100_prmt(T0, T1, q),       gp100_prmt(T2, T3, qx),       S);
                    const uint32_t v1 = gp100_prmt(gp100_prmt(T0, T1, q >> 16), gp100_prmt(T2, T3, qx >> 16), S >> 16);
                    const uint32_t pa = __byte_perm(v0, 0, 0x4240); // w(4k),    w(4k+1)
                    const uint32_t pb = __byte_perm(v1, 0, 0x4240); // w(4k+2),  w(4k+3)
                    const uint32_t pc = __byte_perm(v0, 0, 0x4341); // w(16+4k), w(17+4k)
                    const uint32_t pd = __byte_perm(v1, 0, 0x4341); // w(18+4k), w(19+4k)
                    acc = __hfma2(*(const half2 *) &pa, Y[2*k + 0],     acc);
                    acc = __hfma2(*(const half2 *) &pb, Y[2*k + 1],     acc);
                    acc = __hfma2(*(const half2 *) &pc, Y[8 + 2*k + 0], acc);
                    acc = __hfma2(*(const half2 *) &pd, Y[8 + 2*k + 1], acc);
                }
            }
            const float s = __half2float(__hadd(__low2half(acc), __high2half(acc)));
            if (act) {
                sum[r] = fmaf(__half2float(d), fmaf(s, sc.x, -128.0f * sc.y), sum[r]);
            }
        }
    }

    if constexpr (KS == 1) {
        gp100_store<R, GLU>(sum, dst, row0, nrows, lane);
    } else {
        gp100_store_ksplit<R, GLU>(sum, dst, row0, nrows, lane, warp);
    }
#else
    GGML_UNUSED_VARS(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Q8_0 (and IQ4_NL, not dispatched: slower than the generic kernel) with 2..8 columns: gp100_mmvq_b32's staging, each lane's block unpacked ONCE into 16 half2 registers,
// then every column FMA'd against them. Activation reads use a clamped block index so they are unconditional (and
// identical for every row, so they are loaded once per column; see gp100_mmvq_q6_K_nc); `act` gates only the sum.
template <ggml_type type, int R, int KS, int NC>
static __global__ void __launch_bounds__(128) gp100_mmvq_b32_nc(
        const void * __restrict__ vW, const half * __restrict__ y, const float2 * __restrict__ ys,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row, const int stride_dst) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    typedef typename gp100_b32<type>::block block;
    constexpr int BS       = sizeof(block);
    constexpr int STAGE_U4 = (15 + 32 * BS + 15) / 16 + 1;
    constexpr uint32_t T0 = 0x3F2D1801u, T1 = 0x766A5D4Fu, T2 = 0xA6998D81u, T3 = 0xF1D9C5B5u; // kvalues_iq4nl + 128
    __shared__ uint4 stage[4][R][STAGE_U4];

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row0 = (blockIdx.x * (4 / KS) + warp / KS) * R;
    const int nb   = nsb; // passed as K / 32 blocks per row
    const int K    = nb * QK8_0;

    const uint4 * gp[R];
    int mis[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        const uintptr_t a = (uintptr_t) ((const block *) vW + (int64_t) min(row0 + r, nrows - 1) * stride_row);
        gp[r]  = (const uint4 *) (a & ~(uintptr_t) 15);
        mis[r] = (int) (a & 15);
    }

    float sum[NC * R]; // [c][r]: the store helpers see NC*R rows, and dst row c*R + r is mapped below
#pragma unroll
    for (int i = 0; i < NC * R; i++) {
        sum[i] = 0.0f;
    }

    for (int c0 = warp % KS; c0 * 32 < nb; c0 += KS) {
        const int b0   = c0 * 32;
        const int nblk = min(nb - b0, 32);
        int m[R];
        uint4 v0[R], v1[R], v2[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const int off = mis[r] + b0 * BS;
            m[r] = off & 15;
            const int nu4 = (m[r] + nblk * BS + 15) >> 4;
            const uint4 * src = gp[r] + (off >> 4);
            v0[r] = lane      < nu4 ? __ldg(src + lane)      : make_uint4(0, 0, 0, 0);
            v1[r] = lane + 32 < nu4 ? __ldg(src + lane + 32) : make_uint4(0, 0, 0, 0);
            v2[r] = STAGE_U4 > 64 && lane + 64 < nu4 ? __ldg(src + lane + 64) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < R; r++) {
            stage[warp][r][lane] = v0[r];
            if (lane + 32 < STAGE_U4) {
                stage[warp][r][lane + 32] = v1[r];
            }
            if (STAGE_U4 > 64 && lane + 64 < STAGE_U4) {
                stage[warp][r][lane + 64] = v2[r];
            }
        }
        __syncwarp();

        const bool act = lane < nblk;
        const int  bc  = act ? b0 + lane : nb - 1;

#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint8_t  * bb  = (const uint8_t *) &stage[warp][r][0] + m[r] + BS * lane;
            const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
            const uint32_t   shf = ((uintptr_t) bb & 3) * 8;
            const half       d   = __ushort_as_half((unsigned short) (__funnelshift_r(w[0], w[1], shf) & 0xFFFF));
            const int      qo  = (shf + 16) / 32;
            const uint32_t qsh = (shf + 16) % 32;
            uint32_t wv[16]; // this lane's 32 weights (+128) as subnormal half2, in y order
            if constexpr (type == GGML_TYPE_Q8_0) {
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const uint32_t q = __funnelshift_r(w[qo + k], w[qo + k + 1], qsh) ^ 0x80808080u;
                    wv[2*k + 0] = __byte_perm(q, 0, 0x4140);
                    wv[2*k + 1] = __byte_perm(q, 0, 0x4342);
                }
            } else {
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const uint32_t q  = __funnelshift_r(w[qo + k], w[qo + k + 1], qsh);
                    const uint32_t qx = q ^ 0x88888888u;
                    const uint32_t S  = ((q >> 1) & 0x44444444u) | 0x32103210u;
                    const uint32_t v0 = gp100_prmt(gp100_prmt(T0, T1, q),       gp100_prmt(T2, T3, qx),       S);
                    const uint32_t v1 = gp100_prmt(gp100_prmt(T0, T1, q >> 16), gp100_prmt(T2, T3, qx >> 16), S >> 16);
                    wv[2*k + 0]     = __byte_perm(v0, 0, 0x4240);
                    wv[2*k + 1]     = __byte_perm(v1, 0, 0x4240);
                    wv[8 + 2*k + 0] = __byte_perm(v0, 0, 0x4341);
                    wv[8 + 2*k + 1] = __byte_perm(v1, 0, 0x4341);
                }
            }
            const float df = __half2float(d);
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const uint4 * yp = (const uint4 *) (y + (int64_t) c * K + 32 * bc);
                const uint4 yv[4] = {__ldg(yp), __ldg(yp + 1), __ldg(yp + 2), __ldg(yp + 3)};
                const float2 sc = __ldg(ys + (int64_t) c * nb + bc);
                const half2 * Y = (const half2 *) yv;
                half2 acc = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; i++) {
                    acc = __hfma2(*(const half2 *) &wv[i], Y[i], acc);
                }
                const float sv = __half2float(__hadd(__low2half(acc), __high2half(acc)));
                if (act) {
                    sum[c * R + r] = fmaf(df, fmaf(sv, sc.x, -128.0f * sc.y), sum[c * R + r]);
                }
            }
        }
    }

    // reduce like gp100_store / gp100_store_ksplit, then write column c of row r to dst[c * stride_dst + row0 + r]
#pragma unroll
    for (int i = 0; i < NC * R; i++) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum[i] += __shfl_xor_sync(0xFFFFFFFF, sum[i], o);
        }
    }
    if constexpr (KS > 1) {
        __shared__ float red[4][NC * R];
        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < NC * R; i++) {
                red[warp][i] = sum[i];
            }
        }
        __syncthreads();
        if (warp != 0) {
            return;
        }
#pragma unroll
        for (int i = 0; i < NC * R; i++) {
            sum[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
#pragma unroll
            for (int r = 0; r < R; r++) {
                if (row0 + r < nrows) {
                    dst[(int64_t) c * stride_dst + row0 + r] = sum[c * R + r];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, y, ys, dst, nrows, nsb, stride_row, stride_dst);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Q3_K with 2..8 columns: gp100_mmvq_q3_K's staging and unpack, each row's 32 weights per thread unpacked once,
// then every column FMA'd against them. Activation reads use a clamped super-block (unconditional, shared across
// rows); `act` gates only the accumulation.
template <int R, int NC>
static __global__ void __launch_bounds__(128) gp100_mmvq_q3_K_nc(
        const void * __restrict__ vW, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row, const int stride_dst) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int BS = sizeof(block_q3_K); // 110
    constexpr int STAGE_U4 = (15 + 4*BS + 15) / 16 + 1;
    __shared__ uint4 stage[4][R][STAGE_U4];
    const int K = nsb * QK_K;

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int g = lane / 8;
    const int t = lane % 8;
    const int n = t / 4;
    const int c = t % 4;
    const int i0 = c / 2;
    const float offm = (c & 1) ? 0.0f : -4.0f;
    const int sA  = 4 * n;
    const int sC0 = 4 * n;
    const int sC1 = 2 + 4 * n;

    const uint4 * gp[R];
    int mis[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        const uintptr_t a = (uintptr_t) ((const block_q3_K *) vW + (int64_t) min(row0 + r, nrows - 1) * stride_row);
        gp[r]  = (const uint4 *) (a & ~(uintptr_t) 15);
        mis[r] = a & 15;
    }

    float sum[R][NC];
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int cc = 0; cc < NC; cc++) {
            sum[r][cc] = 0.0f;
        }
    }

    const int nit = (nsb + 3) / 4;
    for (int it = 0; it < nit; it++) {
        const int  sb   = 4 * it + g;
        const bool act  = sb < nsb;
        const int  sbc  = act ? sb : nsb - 1;
        const int  nblk = min(nsb - 4 * it, 4);

        int m[R];
        uint4 v0[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const int off = mis[r] + 4 * BS * it;
            m[r] = off & 15;
            const int nu4 = (m[r] + BS * nblk + 15) >> 4;
            v0[r] = lane < nu4 ? __ldg(gp[r] + (off >> 4) + lane) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (lane < STAGE_U4) {
                stage[warp][r][lane] = v0[r];
            }
        }
        __syncwarp();

        // per-column activation scales and -4 offsets, independent of the row
        float rs[NC][4], so[NC][4];
#pragma unroll
        for (int cc = 0; cc < NC; cc++) {
            const float2 * ysc = ys + (int64_t) cc * (K / 32);
            const float4 rs01 = __ldg((const float4 *) (ysc + sbc * 8 + 4 * n));
            const float4 rs23 = __ldg((const float4 *) (ysc + sbc * 8 + 4 * n + 2));
            rs[cc][0] = rs01.x; rs[cc][1] = rs01.z; rs[cc][2] = rs23.x; rs[cc][3] = rs23.z;
            const float * sp = s16 + (int64_t) cc * (K / 16) + sbc * 16 + 8 * n + i0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                so[cc][j] = __ldg(sp + 2 * j) * offm;
            }
        }

#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint8_t  * bb  = (const uint8_t *) &stage[warp][r][0] + m[r] + BS * g;
            const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
            const uint32_t   shf = ((uintptr_t) bb & 3) * 8;
            auto ld4 = [&](const int byteoff) {
                const uint32_t * q = w + byteoff / 4;
                return __funnelshift_r(q[0], q[1], shf);
            };
            const uint32_t QS[2] = {ld4(32 + 32 * n + 8 * c), ld4(32 + 32 * n + 8 * c + 4)};
            const uint32_t HM[2] = {ld4(8 * c), ld4(8 * c + 4)};
            const uint32_t A = ld4(96), B = ld4(100), C = ld4(104);
            const uint32_t DW = ld4(108);
            const uint32_t W0 = ((A >> sA) & 0x0F0F0F0Fu) | (((C >> sC0) & 0x03030303u) << 4);
            const uint32_t W1 = ((B >> sA) & 0x0F0F0F0Fu) | (((C >> sC1) & 0x03030303u) << 4);

            uint32_t wv[4][4]; // [run j][2k + half]
#pragma unroll
            for (int k = 0; k < 2; k++) {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const uint32_t v = ((QS[k] >> (2 * j)) & 0x03030303u) | (((HM[k] >> (4 * n + j)) & 0x01010101u) << 2);
                    wv[j][2*k + 0] = __byte_perm(v, 0, 0x4140);
                    wv[j][2*k + 1] = __byte_perm(v, 0, 0x4342);
                }
            }
            const float sc[4] = {gp100_byte_f(W0, i0) - 32.0f, gp100_byte_f(W0, i0 + 2) - 32.0f,
                                 gp100_byte_f(W1, i0) - 32.0f, gp100_byte_f(W1, i0 + 2) - 32.0f};
            const float dd = __half2float(__ushort_as_half((unsigned short) (DW & 0xFFFF)));
#pragma unroll
            for (int cc = 0; cc < NC; cc++) {
                const uint4 * yp = (const uint4 *) (y + (int64_t) cc * K + sbc * 256 + 128 * n + 8 * c);
                const uint4 yv[4] = {__ldg(yp), __ldg(yp + 4), __ldg(yp + 8), __ldg(yp + 12)};
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const half2 * Y = (const half2 *) &yv[j];
                    half2 acc = __float2half2_rn(0.0f);
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        acc = __hfma2(*(const half2 *) &wv[j][i], Y[i], acc);
                    }
                    s = fmaf(sc[j], fmaf(__half2float(__hadd(__low2half(acc), __high2half(acc))), rs[cc][j], so[cc][j]), s);
                }
                if (act) {
                    sum[r][cc] = fmaf(dd, s, sum[r][cc]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int cc = 0; cc < NC; cc++) {
            float v = sum[r][cc];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFF, v, o);
            }
            if (lane == 0 && row0 + r < nrows) {
                dst[(int64_t) cc * stride_dst + row0 + r] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// MXFP4 (32 weights, 1-byte E8M0 scale + 16-byte packed E2M1 nibbles, 17 bytes/block) for sm_60.
// Supports both dense MUL_MAT (ids == nullptr) and MoE MUL_MAT_ID (ids != nullptr, grid.y = active expert,
// grid.z = token). Unpacks nibbles into signed subnormal half2 via two __byte_perm LUT lookups (8 magnitudes)
// plus bit-15 sign insertion, eliminating both the +128 offset subtraction and the 3x PRMT chain.
static __global__ void gp100_prep_act_2d(const float * __restrict__ x, half * __restrict__ y, float2 * __restrict__ ys,
                                         const int nblocks, const int nb32, const int nchannels_y,
                                         const int64_t stride_chan_y, const int64_t stride_tok_y) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    const int b = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    const int l = threadIdx.x % WARP_SIZE;
    if (b >= nblocks) {
        return;
    }
    const int vec_idx = b / nb32;
    const int blk_idx = b % nb32;
    const int tok_idx = vec_idx / nchannels_y;
    const int ch_idx  = vec_idx % nchannels_y;
    const float v = x[(int64_t) tok_idx * stride_tok_y + (int64_t) ch_idx * stride_chan_y + blk_idx * 32 + l];
    float a = fabsf(v);
    float s = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, o));
        s += __shfl_xor_sync(0xFFFFFFFF, s, o);
    }
    int e = 0;
    if (a > 0.0f) {
        frexpf(a, &e);
    }
    const int k = 15 - e;
    y[b * 32 + l] = __float2half_rn(ldexpf(v, k));
    if (l == 0) {
        ys[b] = make_float2(ldexpf(1.0f, 24 - k), s);
    }
#else
    GGML_UNUSED_VARS(x, y, ys, nblocks, nb32, nchannels_y, stride_chan_y, stride_tok_y);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

template <int R, int KS, bool GLU, bool HAS_BIAS>
static __global__ void __launch_bounds__(128) gp100_mmvq_mxfp4(
        const char * __restrict__ vW, const char * __restrict__ vG,
        const half * __restrict__ y_base, const float2 * __restrict__ ys_base,
        const int32_t * __restrict__ ids,
        const float * __restrict__ x_bias_base, const float * __restrict__ gate_bias_base,
        float * __restrict__ dst_base,
        const int nrows, const int nb, const int64_t stride_row_bytes, const int64_t stride_exp_bytes,
        const int nchannels_y, const int64_t stride_exp_dst, const int64_t stride_tok_dst, const int64_t ids_stride,
        const int64_t stride_bias_exp, const int64_t stride_gbias_exp, const int glu_op) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int RT       = GLU ? 2 * R : R;
    constexpr int BS       = sizeof(block_mxfp4); // 17
    constexpr int STAGE_U4 = (15 + 32 * BS + 15) / 16 + 1; // 36 uint4s (576 B)
    // kvalues_mxfp4 + 12 = {12,13,14,15, 16,18,20,24, 12,11,10,9, 8,6,4,0}
    constexpr uint32_t T0  = 0x0F0E0D0Cu;
    constexpr uint32_t T1  = 0x18141210u;
    constexpr uint32_t T2  = 0x090A0B0Cu;
    constexpr uint32_t T3  = 0x00040608u;
    __shared__ uint4 stage[4][RT][STAGE_U4];

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row0 = (blockIdx.x * (4 / KS) + warp / KS) * R;
    const int ch_dst  = blockIdx.y;
    const int tok_idx = blockIdx.z;

    const int expert = ids ? ids[ch_dst + tok_idx * ids_stride] : 0;
    const int vec_y  = ids ? (tok_idx * nchannels_y + (ch_dst % nchannels_y)) : tok_idx;
    const char * expert_W = vW + (int64_t) expert * stride_exp_bytes;
    const char * expert_G = GLU ? (vG + (int64_t) expert * stride_exp_bytes) : nullptr;
    const half * y    = y_base  + (int64_t) vec_y * (nb * 32);
    const float2 * ys = ys_base + (int64_t) vec_y * nb;
    float * dst       = dst_base + (int64_t) tok_idx * stride_tok_dst + (int64_t) ch_dst * stride_exp_dst;

    const uint4 * gp[RT];
    int mis[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        const char * base_mat = (GLU && r >= R) ? expert_G : expert_W;
        const int    row_idx  = min(row0 + (r % R), nrows - 1);
        const uintptr_t a = (uintptr_t) (base_mat + (int64_t) row_idx * stride_row_bytes);
        gp[r]  = (const uint4 *) (a & ~(uintptr_t) 15);
        mis[r] = (int) (a & 15);
    }

    float sum[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        sum[r] = 0.0f;
    }

    for (int c0 = warp % KS; c0 * 32 < nb; c0 += KS) {
        const int b0   = c0 * 32;
        const int nblk = min(nb - b0, 32);
        int m[RT];
        uint4 v0[RT], v1[RT];
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const int off = mis[r] + b0 * BS;
            m[r] = off & 15;
            const int nu4 = (m[r] + nblk * BS + 15) >> 4;
            const uint4 * src = gp[r] + (off >> 4);
            v0[r] = lane      < nu4 ? __ldg(src + lane)      : make_uint4(0, 0, 0, 0);
            v1[r] = lane + 32 < nu4 ? __ldg(src + lane + 32) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < RT; r++) {
            stage[warp][r][lane] = v0[r];
            if (lane + 32 < STAGE_U4) {
                stage[warp][r][lane + 32] = v1[r];
            }
        }
        __syncwarp();

        const int  b   = b0 + lane;
        const bool act = lane < nblk;
        const uint4 zero4 = make_uint4(0, 0, 0, 0);
        const uint4 * yp = (const uint4 *) (y + 32 * b);
        const uint4 yv[4] = {act ? __ldg(yp) : zero4, act ? __ldg(yp + 1) : zero4, act ? __ldg(yp + 2) : zero4, act ? __ldg(yp + 3) : zero4};
        const float2 sc = act ? __ldg(ys + b) : make_float2(0.0f, 0.0f);
        const half2 * Y = (const half2 *) yv;

#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint8_t  * bb  = (const uint8_t *) &stage[warp][r][0] + m[r] + BS * lane;
            const uint8_t    e   = bb[0];
            const uint8_t  * qs  = bb + 1;
            const uint32_t * w   = (const uint32_t *) ((uintptr_t) qs & ~(uintptr_t) 3);
            const uint32_t   shf = (uint32_t) (((uintptr_t) qs & 3) * 8);
            half2 acc = __float2half2_rn(0.0f);
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint32_t q  = __funnelshift_r(w[k], w[k + 1], shf);
                const uint32_t qx = q ^ 0x88888888u;
                const uint32_t S  = ((q >> 1) & 0x44444444u) | 0x32103210u;
                const uint32_t v0 = gp100_prmt(gp100_prmt(T0, T1, q),       gp100_prmt(T2, T3, qx),       S);
                const uint32_t v1 = gp100_prmt(gp100_prmt(T0, T1, q >> 16), gp100_prmt(T2, T3, qx >> 16), S >> 16);
                const uint32_t pa = __byte_perm(v0, 0, 0x4240);
                const uint32_t pb = __byte_perm(v1, 0, 0x4240);
                const uint32_t pc = __byte_perm(v0, 0, 0x4341);
                const uint32_t pd = __byte_perm(v1, 0, 0x4341);
                acc = __hfma2(*(const half2 *) &pa, Y[2 * k + 0],     acc);
                acc = __hfma2(*(const half2 *) &pb, Y[2 * k + 1],     acc);
                acc = __hfma2(*(const half2 *) &pc, Y[8 + 2 * k + 0], acc);
                acc = __hfma2(*(const half2 *) &pd, Y[8 + 2 * k + 1], acc);
            }
            const float d = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
            const float s = __half2float(__hadd(__low2half(acc), __high2half(acc)));
            if (act) {
                sum[r] = fmaf(d, fmaf(s, sc.x, -12.0f * sc.y), sum[r]);
            }
        }
    }

    auto apply_and_store = [&](const int r, float up, float gate) {
        if constexpr (HAS_BIAS) {
            if (x_bias_base) {
                up += x_bias_base[(int64_t) expert * stride_bias_exp + row0 + r];
            }
            if constexpr (GLU) {
                if (gate_bias_base) {
                    gate += gate_bias_base[(int64_t) expert * stride_gbias_exp + row0 + r];
                }
            }
        }
        if constexpr (GLU) {
            float res;
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    res = up * ggml_cuda_op_silu_single(gate);
                    break;
                case GGML_GLU_OP_GEGLU:
                    res = up * ggml_cuda_op_gelu_single(gate);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    res = ggml_cuda_op_swiglu_oai_single(gate, up);
                    break;
                default:
                    res = up * gate;
                    break;
            }
            dst[row0 + r] = res;
        } else {
            dst[row0 + r] = up;
        }
    };

    if constexpr (KS == 1) {
#pragma unroll
        for (int r = 0; r < RT; r++) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sum[r] += __shfl_xor_sync(0xFFFFFFFF, sum[r], o);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < R; r++) {
                if (row0 + r < nrows) {
                    apply_and_store(r, sum[r], GLU ? sum[R + r] : 0.0f);
                }
            }
        }
    } else {
        __shared__ float red[4][RT];
#pragma unroll
        for (int r = 0; r < RT; r++) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sum[r] += __shfl_xor_sync(0xFFFFFFFF, sum[r], o);
            }
            if (lane == 0) {
                red[warp][r] = sum[r];
            }
        }
        __syncthreads();
        if (warp == 0 && lane == 0) {
#pragma unroll
            for (int r = 0; r < R; r++) {
                if (row0 + r < nrows) {
                    const float up   = red[0][r] + red[1][r] + red[2][r] + red[3][r];
                    const float gate = GLU ? (red[0][R + r] + red[1][R + r] + red[2][R + r] + red[3][R + r]) : 0.0f;
                    apply_and_store(r, up, gate);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, vG, y_base, ys_base, ids, x_bias_base, gate_bias_base, dst_base, nrows, nb, stride_row_bytes, stride_exp_bytes, nchannels_y, stride_exp_dst, stride_tok_dst, ids_stride, stride_bias_exp, stride_gbias_exp, glu_op);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Columns of a matmul operand: its rows, or its ne[2] when it is [K, 1, n] (one token per sequence), else 0.
static int64_t gp100_ncols(const ggml_tensor * t) {
    return t->ne[2] == 1 ? t->ne[1] : (t->ne[1] == 1 ? t->ne[2] : 0);
}
static int64_t gp100_col_stride(const ggml_tensor * t) {
    return (t->ne[2] == 1 ? t->nb[1] : t->nb[2]) / sizeof(float);
}

bool ggml_cuda_gp100_mmvq_supported(const int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                                    const ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    if (cc != GGML_CUDA_CC_PASCAL || GGML_CUDA_CC_IS_AMD(cc) || GGML_CUDA_CC_IS_MTHREADS(cc)) {
        return false;
    }
    static const bool disabled = getenv("GGML_CUDA_GP100_MMVQ_DISABLE") != nullptr;
    if (disabled) {
        return false;
    }
    if (src0->type == GGML_TYPE_MXFP4) {
        if (fusion != nullptr) {
            if (fusion->x_scale || fusion->gate_scale) {
                return false;
            }
            if (fusion->gate) {
                if (fusion->gate->type != GGML_TYPE_MXFP4 || fusion->gate->nb[1] != src0->nb[1] ||
                    fusion->gate->nb[2] != src0->nb[2] ||
                    (fusion->glu_op != GGML_GLU_OP_SWIGLU && fusion->glu_op != GGML_GLU_OP_GEGLU &&
                     fusion->glu_op != GGML_GLU_OP_SWIGLU_OAI)) {
                    return false;
                }
            }
            if (fusion->x_bias && (fusion->x_bias->type != GGML_TYPE_F32 || fusion->x_bias->nb[0] != sizeof(float))) {
                return false;
            }
            if (fusion->gate_bias && (fusion->gate_bias->type != GGML_TYPE_F32 || fusion->gate_bias->nb[0] != sizeof(float))) {
                return false;
            }
        }
        if (src0->ne[0] % QK_MXFP4 != 0 || src0->ne[3] != 1 || src1->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
            return false;
        }
        if (ids != nullptr) {
            return ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) &&
                   ids->ne[0] == dst->ne[1] && ids->ne[1] == dst->ne[2] &&
                   src1->ne[2] == dst->ne[2] && dst->ne[2] >= 1 && dst->ne[2] <= 8;
        }
        const int64_t ncols = gp100_ncols(src1);
        return src0->ne[2] == 1 && ncols >= 1 && ncols <= 8 && gp100_ncols(dst) == ncols && src1->ne[1] == dst->ne[1];
    }
    if (ids) {
        return false;
    }
    if (fusion) { // only the plain gate/up/SWIGLU fusion: no biases, no scales
        if (!fusion->gate || fusion->x_bias || fusion->gate_bias || fusion->x_scale || fusion->gate_scale ||
            fusion->glu_op != GGML_GLU_OP_SWIGLU || fusion->gate->type != src0->type ||
            fusion->gate->nb[1] != src0->nb[1] || (uintptr_t) fusion->gate->data % 16 != 0) {
            return false;
        }
    }
    switch (src0->type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q3_K:
            break;
        default:
            return false;
    }
    // 1 column (all types above), or 2..8 columns (Q4_K/Q5_K/IQ4_XS, no fusion). The columns are either src1's
    // rows (ne[1]) or, for one-token-per-sequence batches shaped [K, 1, n_seqs] (qwen35's ssm_out), its ne[2].
    const int64_t ncols = gp100_ncols(src1);
    if (ncols < 1 || ncols > 8 || gp100_ncols(dst) != ncols || src1->ne[1] != dst->ne[1] ||
        (ncols > 1 && (fusion || (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K &&
                                  src0->type != GGML_TYPE_IQ4_XS &&
                                  src0->type != GGML_TYPE_Q3_K && !(src0->type == GGML_TYPE_Q8_0 && src0->ne[1] >= 2048) &&
                                  !(src0->type == GGML_TYPE_Q6_K && ncols <= 4))))) {
        // Multi-column Q8_0 takes large matrices only: at 4 columns it wins there (0.178 -> 0.085 ms) but the
        // 24-row alpha/beta projections run only 24 blocks and lose (8 -> 10 us each). IQ4_NL stays generic: its
        // multi-column kernel measured 0.96 vs 0.85 ms at 4 columns with 1, 2 or 4 rows per warp.
        // Q6_K's multi-column kernel (gp100_mmvq_q6_K_nc) loses to the generic int8 path at 5 columns in situ
        // (7.68 vs 6.18 ms per MTP verify batch) but wins at 4 concurrent sequences (batched decode 73.1 -> 74.2
        // tok/s aggregate), so it takes 2..4 columns only
        return false;
    }
    const bool is_b32 = src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_IQ4_NL;
    return src1->ne[3] == 1 && dst->nb[0] == sizeof(float) &&
           src0->ne[2] == 1 && src0->ne[3] == 1 && src1->nb[0] == sizeof(float) &&
           (is_b32 ? (src0->ne[0] % QK8_0 == 0) : (src0->ne[0] % QK_K == 0)) &&
           src0->nb[1] % 2 == 0 && (uintptr_t) src0->data % 16 == 0 &&
           (is_b32 || src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q3_K || src0->nb[1] % 16 == 0); // staged types handle arbitrary row alignment
           // Tiny Q8_0 matrices (ssm_alpha/beta, 24 rows/card) used to go back to the generic kernel, which won
           // 5.7 vs 10.1 us in situ because one warp per row walks all 160 weight blocks of K serially. The
           // K-split kernel splits that walk over the block's four warps, so they are admitted again.
}

typedef void (*gp100_mmvq_kernel_t)(const void *, const void *, const half *, const float2 *, const float *, float *, int, int, int);

template <gp100_mmvq_kernel_t kernel, int R, int KS = 1>
static void gp100_launch(const void * W, const void * G, const half * y, const float2 * ys, const float * s16, float * dst,
                         const int nrows, const int nsb, const int stride_row, cudaStream_t stream) {
    constexpr int RPB    = (4 / KS) * R;           // rows per block: 4 warps, KS of them sharing a row group
    const int     nblocks = (nrows + RPB - 1) / RPB;
    kernel<<<nblocks, 128, 0, stream>>>(W, G, y, ys, s16, dst, nrows, nsb, stride_row);
}

// rows per warp: 8 keeps the most loads in flight, but small matrices need more warps than that gives
// (Q5_K 512 rows: R=2 11.7 us, R=8 19.8 us); Q6_K is best at 4 (380 vs 370 at 2, 8704x5120).
// With GLU each warp row does two matrices, so R is halved to keep the same register budget.
// Rows per warp. Defaults: 8 keeps the most loads in flight on big matrices, small ones need more warps
// (Q5_K 512 rows: R=2 11.7 us, R=8 19.8 us); Q6_K is best at 4. With GLU each warp row does two matrices,
// so R is halved. GP100_RMAP="nrows:R,..." overrides R for matrices with exactly nrows rows (Q6_K: R <= 4),
// so shapes can be tuned in situ without rebuilding.
static int gp100_rows_override(const int nrows, const bool glu) {
    static std::vector<std::pair<int, int>> rmap = [] {
        std::vector<std::pair<int, int>> m;
        if (const char * e = getenv("GP100_RMAP")) {
            int n, r, used;
            while (sscanf(e, "%d:%d%n", &n, &r, &used) == 2) {
                m.emplace_back(n, r);
                e += used;
                if (*e != ',') break;
                e++;
            }
        }
        return m;
    }();
    for (const auto & [n, r] : rmap) {
        if (n == nrows) {
            return glu ? std::max(1, r / 2) : r;
        }
    }
    return 0;
}

template <bool GLU, int R>
static void gp100_dispatch_r(const ggml_type type, const void * W, const void * G, const half * y, const float2 * ys,
                             const float * s16, float * dst, const int nrows, const int nsb, const int stride_row, cudaStream_t stream) {
#define GP100_LAUNCH(K) gp100_launch<K, R>(W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream)
// Short matrices take the K-split kernel: four warps share a row group instead of taking a row each, which
// quarters the serial walk over K. 2048 is the same row count at which R already drops to 1.
#define GP100_LAUNCH_B32(T)                                                                                   \
    do {                                                                                                      \
        if (nrows < 2048) {                                                                                   \
            gp100_launch<(gp100_mmvq_b32<T, R, GLU, 4>), R, 4>(W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream); \
        } else {                                                                                              \
            gp100_launch<(gp100_mmvq_b32<T, R, GLU, 1>), R>(W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream);    \
        }                                                                                                     \
    } while (0)
    switch (type) {
        case GGML_TYPE_Q4_K:   GP100_LAUNCH((gp100_mmvq_kq<GGML_TYPE_Q4_K, R, GLU>)); break;
        case GGML_TYPE_Q5_K:   GP100_LAUNCH((gp100_mmvq_kq<GGML_TYPE_Q5_K, R, GLU>)); break;
        case GGML_TYPE_IQ4_XS: GP100_LAUNCH((gp100_mmvq_iq4_xs<R, GLU>));             break;
        case GGML_TYPE_Q8_0:
            if constexpr (R <= 4) {
                GP100_LAUNCH_B32(GGML_TYPE_Q8_0);
                break;
            }
            GGML_ABORT("Q8_0 supports at most 4 rows per warp");
        case GGML_TYPE_Q3_K:
            if constexpr (R <= 8) {
                GP100_LAUNCH((gp100_mmvq_q3_K<R, GLU>));
                break;
            }
            GGML_ABORT("Q3_K supports at most 8 rows per warp");
        case GGML_TYPE_IQ4_NL:
            if constexpr (R <= 4) {
                GP100_LAUNCH_B32(GGML_TYPE_IQ4_NL);
                break;
            }
            GGML_ABORT("IQ4_NL supports at most 4 rows per warp");
        case GGML_TYPE_Q6_K:
            // Must match the clamp in gp100_dispatch: only the non-GLU output head takes 8 rows. With GLU
            // the staging doubles, and <8, true> would need 4 x 16 x 896 = 57344 B of static shared memory,
            // over sm_60's 48 KB. CUDA 12.4's ptxas emits it anyway (it is never launched); 12.8 rejects it.
            if constexpr (R <= (GLU ? 2 : 8)) {
                GP100_LAUNCH((gp100_mmvq_q6_K<R, GLU>));
                break;
            }
            GGML_ABORT("Q6_K supports at most 8 rows per warp, 2 with GLU");
        default: GGML_ABORT("unsupported type for the GP100 MMVQ path");
    }
#undef GP100_LAUNCH
#undef GP100_LAUNCH_B32
}

template <bool GLU>
static void gp100_dispatch(const ggml_type type, const void * W, const void * G, const half * y, const float2 * ys,
                           const float * s16, float * dst, const int nrows, const int nsb, const int stride_row, cudaStream_t stream) {
    int R = gp100_rows_override(nrows, GLU);
    // The output head is the one Q6_K shape that wants 8 rows per warp rather than 4. It is 124160 rows,
    // and -sm tensor halves its K to 2560, so each row is only 10 super-blocks: the per-row setup and
    // epilogue dominate a very short inner loop, and it measures ~237 GB/s against ~466 for every other
    // Q6_K tensor. Eight rows amortise that. 4 warps x 8 rows x 896 B = 28672 B of staging still fits two
    // blocks per SM on GP100's 64 KB. Body tensors keep 4: they have long rows and want the occupancy.
    // Q3_K takes the same rule: the MTP draft head's output projection is Q3_K at 124160 rows x K 2560 and ran
    // ~136 GB/s at 4 rows per warp (staging is 480 B/row, so 8 rows fit in 15 KB).
    const bool q6k_wide = (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q3_K) && !GLU && nrows >= 32768;
    if (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q3_K) {
        R = std::min(R, q6k_wide ? 8 : (GLU ? 2 : 4)); // shared staging: 4 warps x RT rows x 896 (Q6_K) or 1088 (Q8_0) bytes
    }
    if (R == 0) {
        if (q6k_wide) {
            R = 8;
        } else if (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q3_K) {
            R = GLU ? 2 : 4;
        } else if (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL) {
            R = nrows < 2048 ? 1 : (GLU ? 2 : 4);
        } else {
            R = nrows < 2048 ? (GLU ? 1 : 2) : (GLU ? 4 : 8);
        }
    }
    switch (R) {
        case 1:  gp100_dispatch_r<GLU, 1>(type, W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream); break;
        case 2:  gp100_dispatch_r<GLU, 2>(type, W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream); break;
        case 4:  gp100_dispatch_r<GLU, 4>(type, W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream); break;
        default: gp100_dispatch_r<GLU, 8>(type, W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream); break;
    }
}

// 2..8 columns: 4 rows per warp, R x NC accumulators per thread. In situ at 4 columns (batched decode, tok/s
// aggregate): R=1 42.8, R=2 62.3, R=4 74.3, R=8 66.9.
template <ggml_type type, int NC>
static void gp100_launch_nc(const void * W, const half * y, const float2 * ys, const float * s16, float * dst, const int nrows, const int nsb,
                            const int stride_row, const int stride_dst, cudaStream_t stream) {
    constexpr int R = 4;
    const int nblocks = (nrows + 4*R - 1) / (4*R);
    if constexpr (type == GGML_TYPE_Q6_K) {
        gp100_mmvq_q6_K_nc<R, NC><<<nblocks, 128, 0, stream>>>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst);
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        gp100_mmvq_q3_K_nc<R, NC><<<nblocks, 128, 0, stream>>>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst);
    } else if constexpr (type == GGML_TYPE_Q8_0) {
        // short matrices split K over the block's 4 warps (as gp100_mmvq_b32 does), long ones take 2 rows per warp
        // large matrices only (the support gate keeps short ones on the generic kernel); 4 rows per warp
        // (in situ at 4 columns: R=1 0.133, R=2 0.122, R=4 0.085 ms)
        gp100_mmvq_b32_nc<type, 4, 1, NC><<<(nrows + 15) / 16, 128, 0, stream>>>(W, y, ys, dst, nrows, nsb, stride_row, stride_dst);
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        gp100_mmvq_iq4_xs_nc<R, NC><<<nblocks, 128, 0, stream>>>(W, y, ys, dst, nrows, nsb, stride_row, stride_dst);
    } else {
        gp100_mmvq_kq_nc<type, R, NC><<<nblocks, 128, 0, stream>>>(W, y, ys, dst, nrows, nsb, stride_row, stride_dst);
    }
}

template <ggml_type type>
static void gp100_dispatch_nc_t(const void * W, const half * y, const float2 * ys, const float * s16, float * dst, const int nrows, const int nsb,
                                const int stride_row, const int ncols, const int stride_dst, cudaStream_t stream) {
    switch (ncols) {
        case 2: gp100_launch_nc<type, 2>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        case 3: gp100_launch_nc<type, 3>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        case 4: gp100_launch_nc<type, 4>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        case 5: gp100_launch_nc<type, 5>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        case 6: gp100_launch_nc<type, 6>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        case 7: gp100_launch_nc<type, 7>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        case 8: gp100_launch_nc<type, 8>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        default: GGML_ABORT("GP100 multi-column MMVQ supports 2..8 columns");
    }
}

static void gp100_dispatch_nc(const ggml_type type, const void * W, const half * y, const float2 * ys, const float * s16, float * dst, const int nrows,
                              const int nsb, const int stride_row, const int ncols, const int stride_dst, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q4_K: gp100_dispatch_nc_t<GGML_TYPE_Q4_K>(W, y, ys, s16, dst, nrows, nsb, stride_row, ncols, stride_dst, stream); break;
        case GGML_TYPE_Q5_K: gp100_dispatch_nc_t<GGML_TYPE_Q5_K>(W, y, ys, s16, dst, nrows, nsb, stride_row, ncols, stride_dst, stream); break;
        case GGML_TYPE_IQ4_XS: gp100_dispatch_nc_t<GGML_TYPE_IQ4_XS>(W, y, ys, s16, dst, nrows, nsb, stride_row, ncols, stride_dst, stream); break;
        case GGML_TYPE_Q6_K: gp100_dispatch_nc_t<GGML_TYPE_Q6_K>(W, y, ys, s16, dst, nrows, nsb, stride_row, ncols, stride_dst, stream); break;
        case GGML_TYPE_Q3_K: gp100_dispatch_nc_t<GGML_TYPE_Q3_K>(W, y, ys, s16, dst, nrows, nsb, stride_row, ncols, stride_dst, stream); break;
        case GGML_TYPE_Q8_0: gp100_dispatch_nc_t<GGML_TYPE_Q8_0>(W, y, ys, s16, dst, nrows, nsb, stride_row, ncols, stride_dst, stream); break;
        default: GGML_ABORT("no GP100 multi-column kernel for this type");
    }
}

// Several matmuls in a row often read the same activations (qkv, ssm_alpha and ssm_beta; the four attention
// projections; ffn gate and up when they are not fused). The converted activations are kept in a persistent
// per-(device, stream) buffer and reused when the next matmul has the same src1 tensor, data pointer and K
// within the same graph evaluation: between a tensor's producer and its last consumer its data cannot change.
struct gp100_act_cache {
    char *                buf   = nullptr;
    const ggml_tensor *   src1  = nullptr;
    const void *          data  = nullptr;
    int64_t               K     = 0;
    int64_t               ncols = 0;
    uint64_t              epoch = 0;
};
static constexpr int64_t GP100_ACT_CACHE_MAX_K = 8 * 17408; // up to 8 columns of the widest K in this model
static constexpr size_t  GP100_OFF_YS  = GGML_PAD(GP100_ACT_CACHE_MAX_K * sizeof(half), 256);
static constexpr size_t  GP100_OFF_S16 = GP100_OFF_YS + GGML_PAD(GP100_ACT_CACHE_MAX_K / 32 * sizeof(float2), 256);
static constexpr size_t  GP100_ACT_BYTES = GP100_OFF_S16 + GP100_ACT_CACHE_MAX_K / 16 * sizeof(float);

static gp100_act_cache & gp100_cache(ggml_backend_cuda_context & ctx) {
    static gp100_act_cache caches[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];
    gp100_act_cache & c = caches[ctx.device][ctx.curr_stream_no];
    if (c.buf == nullptr) {
        CUDA_CHECK(cudaMalloc(&c.buf, GP100_ACT_BYTES));
    }
    return c;
}

static bool gp100_cache_enabled() {
    static const bool no_cache = getenv("GGML_CUDA_GP100_NO_ACT_CACHE") != nullptr;
    return !no_cache;
}

void ggml_cuda_gp100_mmvq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                          ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    cudaStream_t stream = ctx.stream();
    const int64_t K     = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    const int     nb32  = K / 32;

    if (src0->type == GGML_TYPE_MXFP4) {
        const int n_tokens       = ids ? (int) dst->ne[2] : (int) gp100_ncols(src1);
        const int n_expert_used  = ids ? (int) dst->ne[1] : 1;
        const int nchannels_y    = ids ? (int) src1->ne[1] : 1;
        const int nvecs_y        = n_tokens * nchannels_y;
        const int64_t stride_ch_y  = ids ? (src1->nb[1] / sizeof(float)) : 0;
        const int64_t stride_tok_y = ids ? (src1->nb[2] / sizeof(float)) : gp100_col_stride(src1);

        ggml_cuda_pool_alloc<char> tmp(ctx.pool());
        char * base = nullptr;
        size_t off_ys = GP100_OFF_YS;
        bool   hit    = false;
        if (nvecs_y == 1 && gp100_cache_enabled() && K <= GP100_ACT_CACHE_MAX_K) {
            gp100_act_cache & c = gp100_cache(ctx);
            if (c.src1 == src1 && c.data == src1->data && c.K == K && c.ncols == 1 && c.epoch == ctx.graph_epoch) {
                hit  = true;
                base = c.buf;
            }
        }
        if (!hit) {
            const int64_t n = std::max<int64_t>(K * nvecs_y, GP100_ACT_CACHE_MAX_K);
            off_ys = GGML_PAD(n * sizeof(half), 256);
            base   = tmp.alloc(off_ys + n / 32 * sizeof(float2));
        }
        half   * y  = (half   *) base;
        float2 * ys = (float2 *) (base + off_ys);

        if (!hit) {
            const int nblk = nb32 * nvecs_y;
            gp100_prep_act_2d<<<(nblk + 3) / 4, 128, 0, stream>>>(
                (const float *) src1->data, y, ys, nblk, nb32, nchannels_y, stride_ch_y, stride_tok_y);
        }

        const int32_t * ids_d = ids ? (const int32_t *) ids->data : nullptr;
        const int64_t ids_stride       = ids ? (ids->nb[1] / sizeof(int32_t)) : 0;
        const int64_t stride_exp_dst   = ids ? (dst->nb[1] / sizeof(float)) : 0;
        const int64_t stride_tok_dst   = ids ? (dst->nb[2] / sizeof(float)) : gp100_col_stride(dst);
        const char  * gate_d           = (fusion && fusion->gate) ? (const char *) fusion->gate->data : nullptr;
        const float * x_bias_d         = (fusion && fusion->x_bias) ? (const float *) fusion->x_bias->data : nullptr;
        const float * gate_bias_d      = (fusion && fusion->gate_bias) ? (const float *) fusion->gate_bias->data : nullptr;
        const int64_t stride_bias_exp  = (x_bias_d && ids) ? (fusion->x_bias->nb[1] / sizeof(float)) : 0;
        const int64_t stride_gbias_exp = (gate_bias_d && ids) ? (fusion->gate_bias->nb[1] / sizeof(float)) : 0;
        const int     glu_op           = fusion ? (int) fusion->glu_op : 0;
        const bool    has_glu          = gate_d != nullptr;
        const bool    has_bias         = x_bias_d != nullptr || gate_bias_d != nullptr;

#define LAUNCH_MXFP4(R_, KS_, GLU_, BIAS_)                                                                 \
    do {                                                                                                   \
        const dim3 grid((nrows + (4 / (KS_)) * (R_) - 1) / ((4 / (KS_)) * (R_)), n_expert_used, n_tokens); \
        gp100_mmvq_mxfp4<R_, KS_, GLU_, BIAS_><<<grid, 128, 0, stream>>>(                                  \
            (const char *) src0->data, gate_d, y, ys, ids_d, x_bias_d, gate_bias_d, (float *) dst->data,   \
            nrows, nb32, src0->nb[1], src0->nb[2], nchannels_y, stride_exp_dst, stride_tok_dst,            \
            ids_stride, stride_bias_exp, stride_gbias_exp, glu_op);                                        \
    } while (0)

        if (has_glu) {
            if (nrows < 256) {
                if (has_bias) { LAUNCH_MXFP4(1, 4, true,  true ); }
                else          { LAUNCH_MXFP4(1, 4, true,  false); }
            } else {
                if (has_bias) { LAUNCH_MXFP4(2, 1, true,  true ); }
                else          { LAUNCH_MXFP4(2, 1, true,  false); }
            }
        } else {
            if (nrows < 256) {
                if (has_bias) { LAUNCH_MXFP4(1, 4, false, true ); }
                else          { LAUNCH_MXFP4(1, 4, false, false); }
            } else {
                if (has_bias) { LAUNCH_MXFP4(4, 1, false, true ); }
                else          { LAUNCH_MXFP4(4, 1, false, false); }
            }
        }
#undef LAUNCH_MXFP4
        return;
    }

    const int     ncols = gp100_ncols(src1);

    ggml_cuda_pool_alloc<char> tmp(ctx.pool());
    char * base;
    size_t off_ys  = GP100_OFF_YS;
    size_t off_s16 = GP100_OFF_S16;
    bool   hit = false;
    if (gp100_cache_enabled() && K * ncols <= GP100_ACT_CACHE_MAX_K) {
        gp100_act_cache & c = gp100_cache(ctx);
        hit = c.src1 == src1 && c.data == src1->data && c.K == K && c.ncols == ncols && c.epoch == ctx.graph_epoch;
        c.src1 = src1; c.data = src1->data; c.K = K; c.ncols = ncols; c.epoch = ctx.graph_epoch;
        base = c.buf;
    } else {
        // sized for THIS matmul: a fixed GP100_ACT_BYTES overflows once K * ncols > GP100_ACT_CACHE_MAX_K
        // (e.g. a DFlash drafter's fc, K = 25600, at 6+ columns)
        const int64_t n = std::max<int64_t>(K * ncols, GP100_ACT_CACHE_MAX_K);
        off_ys  = GGML_PAD(n * sizeof(half), 256);
        off_s16 = off_ys + GGML_PAD(n / 32 * sizeof(float2), 256);
        base = tmp.alloc(off_s16 + n / 16 * sizeof(float));
    }
    half   * y   = (half   *) base;
    float2 * ys  = (float2 *) (base + off_ys);
    float  * s16 = (float  *) (base + off_s16);
    if (!hit) {
        const int nblk = nb32 * ncols;
        gp100_prep_act<<<(nblk + 3) / 4, 128, 0, stream>>>((const float *) src1->data, y, ys, s16, nblk, nb32, gp100_col_stride(src1));
    }

    const bool is_b32    = src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_IQ4_NL;
    const int nsb        = is_b32 ? nb32 : (int) (K / QK_K);
    const int stride_row = src0->nb[1] / ggml_type_size(src0->type);
    if (ncols > 1) {
        gp100_dispatch_nc(src0->type, src0->data, y, ys, s16, (float *) dst->data, nrows, nsb, stride_row, ncols, gp100_col_stride(dst), stream);
    } else if (fusion) {
        gp100_dispatch<true >(src0->type, src0->data, fusion->gate->data, y, ys, s16, (float *) dst->data, nrows, nsb, stride_row, stream);
    } else {
        gp100_dispatch<false>(src0->type, src0->data, nullptr,            y, ys, s16, (float *) dst->data, nrows, nsb, stride_row, stream);
    }
}

// Fused RMS_NORM * weight for one row, which also produces the fp16 activations for the matmuls that consume
// it. The stock kernel runs the whole 5120-float row in ONE block (latency bound, ~9.4 us in situ); here every
// block recomputes sum(x^2) for the full row from L2 (20 KB) and then handles its own 32-element chunks.
// Writes the fp32 result the graph expects AND y/ys/s16 into the activation cache, keyed to the MUL node, so
// the following matmuls skip their own conversion.
static __global__ void gp100_rms_norm_mul_prep(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out,
                                               half * __restrict__ y, float2 * __restrict__ ys, float * __restrict__ s16,
                                               const int K, const float eps, const int64_t x_stride) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    __shared__ float red[4];
    // row blockIdx.y (one per sequence in a batched decode): its own input row, output column and cache column
    x   += blockIdx.y * x_stride;
    out += blockIdx.y * K;
    y   += blockIdx.y * K;
    ys  += blockIdx.y * (K / 32);
    s16 += blockIdx.y * (K / 16);
    const float4 * x4 = (const float4 *) x;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < K / 4; i += blockDim.x) {
        const float4 v = __ldg(x4 + i);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFF, ss, o);
    }
    if (threadIdx.x % WARP_SIZE == 0) {
        red[threadIdx.x / WARP_SIZE] = ss;
    }
    __syncthreads();
    ss = red[0] + red[1] + red[2] + red[3];
    const float scale = rsqrtf(ss / K + eps);

    const int b = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE; // 32-block
    const int l = threadIdx.x % WARP_SIZE;
    if (b >= K / 32) {
        return;
    }
    const float v = scale * x[b * 32 + l] * w[b * 32 + l];
    out[b * 32 + l] = v;

    float a = fabsf(v);
    float s = v;
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, o));
        s += __shfl_xor_sync(0xFFFFFFFF, s, o);
    }
    if (l % 16 == 0) {
        s16[2 * b + l / 16] = s;
    }
    a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, 16));
    s += __shfl_xor_sync(0xFFFFFFFF, s, 16);
    int e = 0;
    if (a > 0.0f) {
        frexpf(a, &e);
    }
    const int k = 15 - e;
    y[b * 32 + l] = __float2half_rn(ldexpf(v, k));
    if (l == 0) {
        ys[b] = make_float2(ldexpf(1.0f, 24 - k), s);
    }
#else
    GGML_UNUSED_VARS(x, w, out, y, ys, s16, K, eps, x_stride);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

bool ggml_cuda_gp100_rms_norm_mul(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, const bool multi_row) {
    static const bool disabled = getenv("GGML_CUDA_GP100_NO_NORM_FUSION") != nullptr;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (disabled || cc != GGML_CUDA_CC_PASCAL || !gp100_cache_enabled()) {
        return false;
    }
    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    const int64_t K = x->ne[0];
    // one row, or (multi_row: the caller found a matmul reading the result) one row per sequence of a batched
    // decode, up to the 8 columns the matmuls take
    const int64_t nrows = ggml_nrows(x);
    if ((nrows > 1 && !multi_row) || x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
        nrows < 1 || nrows > 8 || ggml_nrows(w) != 1 || w->ne[0] != K || ggml_nrows(mul) != nrows || mul->ne[0] != K ||
        !ggml_is_contiguous_rows(x) || x->ne[3] != 1 || gp100_ncols(x) != nrows || !ggml_is_contiguous(w) || !ggml_is_contiguous(mul) ||
        gp100_ncols(mul) != nrows || K % 32 != 0 || K * nrows > GP100_ACT_CACHE_MAX_K ||
        (uintptr_t) x->data % 16 != 0 || gp100_col_stride(x) % 4 != 0) {
        return false;
    }
    float eps;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    gp100_act_cache & c = gp100_cache(ctx);
    const int nb32 = K / 32;
    gp100_rms_norm_mul_prep<<<dim3((nb32 + 3) / 4, nrows), 128, 0, ctx.stream()>>>((const float *) x->data, (const float *) w->data, (float *) mul->data,
        (half *) c.buf, (float2 *) (c.buf + GP100_OFF_YS), (float *) (c.buf + GP100_OFF_S16), K, eps, gp100_col_stride(x));
    c.src1 = mul; c.data = mul->data; c.K = K; c.ncols = nrows; c.epoch = ctx.graph_epoch;
    return true;
}

// Gated RMS norm per head, silu(z) * (rms_norm(x) * w), for rows of D = blockDim.x (64/128/256) floats, which
// also fills the activation cache for the matmul that consumes it. One block per row, one warp per 32-block.
// Replaces rms_norm_f32<256, true> + unary_gated(silu, mul) + gp100_prep_act. The row sum is reduced exactly as
// block_reduce does it in the stock 256-thread kernel (per-warp xor butterfly, then a butterfly over the warp
// partials padded with zeros -- the stock kernel's extra warps contribute exact zeros), and every product is
// formed in the stock order, so the f32 output is bit-identical.
static __global__ void gp100_gated_norm_prep(const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ z,
                                             float * __restrict__ out, half * __restrict__ y, float2 * __restrict__ ys,
                                             float * __restrict__ s16, const float eps) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    __shared__ float red[WARP_SIZE];
    const int D   = blockDim.x;
    const int col = threadIdx.x;
    const int i   = blockIdx.x * D + col;
    const int l   = col % WARP_SIZE;

    const float xi = x[i];
    float tmp = warp_reduce_sum(xi * xi);
    if (l == 0) {
        red[col / WARP_SIZE] = tmp;
    }
    __syncthreads();
    tmp = l < D / WARP_SIZE ? red[l] : 0.0f;
    tmp = warp_reduce_sum(tmp);
    const float scale = rsqrtf(tmp / D + eps);

    const float v = ggml_cuda_op_silu_single(z[i]) * (scale * xi * w[col]);
    out[i] = v;

    const int b = i / 32;
    float a = fabsf(v);
    float s = v;
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, o));
        s += __shfl_xor_sync(0xFFFFFFFF, s, o);
    }
    if (l % 16 == 0) {
        s16[2 * b + l / 16] = s;
    }
    a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, 16));
    s += __shfl_xor_sync(0xFFFFFFFF, s, 16);
    int e = 0;
    if (a > 0.0f) {
        frexpf(a, &e);
    }
    const int k = 15 - e;
    y[i] = __float2half_rn(ldexpf(v, k));
    if (l == 0) {
        ys[b] = make_float2(ldexpf(1.0f, 24 - k), s);
    }
#else
    GGML_UNUSED_VARS(x, w, z, out, y, ys, s16, eps);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

bool ggml_cuda_gp100_gated_norm_supported(const int64_t D, const int64_t K) {
    return gp100_cache_enabled() && (D == 64 || D == 128 || D == 256) && K % QK_K == 0 && K <= GP100_ACT_CACHE_MAX_K;
}

void ggml_cuda_gp100_gated_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * z,
                                ggml_tensor * out, const ggml_tensor * key, const float eps) {
    const int64_t D = x->ne[0];
    const int64_t K = ggml_nelements(out);
    GGML_ASSERT(ggml_cuda_gp100_gated_norm_supported(D, K));
    gp100_act_cache & c = gp100_cache(ctx);
    gp100_gated_norm_prep<<<K / D, D, 0, ctx.stream()>>>((const float *) x->data, (const float *) w->data, (const float *) z->data,
        (float *) out->data, (half *) c.buf, (float2 *) (c.buf + GP100_OFF_YS), (float *) (c.buf + GP100_OFF_S16), eps);
    c.src1 = key; c.data = key->data; c.K = K; c.epoch = ctx.graph_epoch;
}

// ----------------------------------------------------------------------------------------------------
// GP100 (sm_60) fp16 HFMA2 tiled GEMM for MoE MXFP4 MUL_MAT_ID prefill (replaces dp4a-emulated MMQ).
// Uses ggml_cuda_launch_mm_ids_helper on GPU (zero host sync), gathers compacted activations to fp16,
// then runs a 128 x BN x 32 shared-memory tiled HFMA2 GEMM with FP32 cross-tile accumulation.
// ----------------------------------------------------------------------------------------------------

// Gather compacted activations to row-normalized FP16 (max |B_f16| in [0.125, 0.25)) + exact power-of-2 B_scale[row].
// Keeping |B_f16| <= 0.25 guarantees HFMA2 accumulation cannot overflow FP16 across K (even for K=32768)
// and prevents FP16 underflow for small activations, with zero precision loss from power-of-2 scaling.
static __global__ void __launch_bounds__(256) gp100_mmq_gather_f16(
        const float * __restrict__ src1, const int32_t * __restrict__ ids_src1,
        half * __restrict__ B_f16, float * __restrict__ B_scale,
        const int K, const int ne_get_rows, const int64_t s11) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    const int row = blockIdx.x;
    if (row >= ne_get_rows) {
        return;
    }
    const int tid  = threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int src_row = ids_src1[row];
    const float * src_ptr = src1 + (int64_t) src_row * s11;
    half * dst_ptr = B_f16 + (int64_t) row * K;
    const int k4_end = K >> 2;

    // Fast path: K <= 4096 (<= 4 float4s/thread) keeps all values in registers (single global read)
    float4 regs[4];
    float amax = 0.0f;
    if (k4_end <= 1024) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int idx = tid + i * 256;
            if (idx < k4_end) {
                const float4 v = __ldg((const float4 *) src_ptr + idx);
                regs[i] = v;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
    } else {
        for (int idx = tid; idx < k4_end; idx += 256) {
            const float4 v = __ldg((const float4 *) src_ptr + idx);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, o));
    }
    __shared__ float s_amax[8];
    if (lane == 0) {
        s_amax[warp] = amax;
    }
    __syncthreads();
    if (warp == 0) {
        float m = lane < 8 ? s_amax[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFF, m, o));
        }
        if (lane == 0) {
            float sc = 0.0f, inv_sc = 0.0f;
            if (m > 0.0f) {
                int e = 0;
                frexpf(m, &e);
                sc     = ldexpf(1.0f, -e - 2); // max |v * sc| in [0.125, 0.25)
                inv_sc = ldexpf(1.0f,  e + 2);
            }
            s_amax[0]    = sc;
            B_scale[row] = inv_sc;
        }
    }
    __syncthreads();
    const float sc = s_amax[0];

    if (k4_end <= 1024) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int idx = tid + i * 256;
            if (idx < k4_end) {
                const float4 v = regs[i];
                half2 h[2];
                h[0] = __floats2half2_rn(v.x * sc, v.y * sc);
                h[1] = __floats2half2_rn(v.z * sc, v.w * sc);
                *((uint2 *) dst_ptr + idx) = *(const uint2 *) h;
            }
        }
    } else {
        for (int idx = tid; idx < k4_end; idx += 256) {
            const float4 v = __ldg((const float4 *) src_ptr + idx);
            half2 h[2];
            h[0] = __floats2half2_rn(v.x * sc, v.y * sc);
            h[1] = __floats2half2_rn(v.z * sc, v.w * sc);
            *((uint2 *) dst_ptr + idx) = *(const uint2 *) h;
        }
    }
#else
    GGML_UNUSED_VARS(src1, ids_src1, B_f16, B_scale, K, ne_get_rows, s11);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

template <int BN, bool TAIL_ONLY = false, bool GLU = false, bool HAS_BIAS = false>
static __global__ void __launch_bounds__(128, 4) gp100_mmq_mxfp4_id(
        const char * __restrict__ vW, const char * __restrict__ vG,
        const half * __restrict__ B_f16, const float * __restrict__ B_scale,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const float * __restrict__ x_bias_base, const float * __restrict__ gate_bias_base,
        float * __restrict__ dst,
        const int nrows, const int K, const int64_t stride_row_bytes, const int64_t stride_exp_bytes,
        const int n_expert_used, const int64_t stride_exp_dst, const int64_t stride_tok_dst,
        const int64_t stride_bias_exp, const int64_t stride_gbias_exp,
        const int glu_op, const float glu_alpha, const float glu_limit) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int BM       = 128;
    constexpr int BK       = 32;
    constexpr int BK_SH    = 16;
    constexpr int TM       = 8;
    constexpr int TN       = BN / 8;  // 8 for BN=64, 4 for BN=32
    constexpr int A_STRIDE = BM + 32; // 160 halfs (320 B -> 80 words -> %32==16, zero STS.32 bank conflicts)
    constexpr int B_STRIDE = BN + 32; // 96 (BN=64) or 64 (BN=32) halfs -> %32==16 for BN=64
    constexpr int BS       = sizeof(block_mxfp4); // 17

    // Positive & negative IEEE-754 FP16 high bytes for kvalues_mxfp4 {0,0.5,1,1.5,2,3,4,6} (all low bytes are 0x00)
    constexpr uint32_t H0 = 0x3E3C3800u;
    constexpr uint32_t H1 = 0x46444240u;
    constexpr uint32_t H2 = 0xBEBCB880u;
    constexpr uint32_t H3 = 0xC6C4C2C0u;

    const int expert   = blockIdx.z;
    const int col_low  = expert_bounds[expert];
    const int col_high = expert_bounds[expert + 1];
    const int col_diff = col_high - col_low;
    int n0;
    if constexpr (TAIL_ONLY) {
        // Handle only the 1..32-token tail after the last full 64-token chunk
        n0 = col_diff & ~63;
        const int rem = col_diff - n0;
        if (rem <= 0 || rem > 32) {
            return;
        }
    } else {
        n0 = blockIdx.y * BN;
        if constexpr (BN == 64) {
            // Defer 1..32-token tail chunks to the faster BN=32 tail kernel
            if (col_diff - n0 <= 32) {
                return;
            }
        } else {
            if (n0 >= col_diff) {
                return;
            }
        }
    }

    // 10,240 + 6,144 = 16,384 B (16.0 KB for BN=64 -> 4 blocks/SM = 512 threads/SM)
    __shared__ half A_sh[2][BK_SH][A_STRIDE];
    __shared__ half B_sh[2][BK_SH][B_STRIDE];

    const int tid  = threadIdx.x; // 0..127
    const int lane = tid & 31;
    const int tx   = tid & 15; // 0..15 along M (when GLU: 0..7 = up, 8..15 = gate)
    const int ty   = tid >> 4; // 0..7  along N
    // When GLU: each block computes 64 rows of up (tid 0..63, tx 0..7) + same 64 rows of gate (tid 64..127, tx 8..15),
    // sharing B_sh once across both matrices and combining via warp shuffle (lane ^ 8) at the epilogue.
    const int m0       = blockIdx.x * (GLU ? 64 : BM);
    const int gm_a     = GLU ? (m0 + (tid & 63)) : (m0 + tid);
    const bool a_valid = gm_a < nrows;
    const char * mat_base   = (GLU && (tid >= 64)) ? vG : vW;
    const char * expert_mat = mat_base + (int64_t) expert * stride_exp_bytes;
    const char * a_row_base = a_valid ? (expert_mat + (int64_t) gm_a * stride_row_bytes) : nullptr;
    const int nb = K / BK;

    const int b_col_local = (BN == 64) ? ((tid & 31) + ((tid >> 6) * 32)) : (tid & 31);
    const int b_k_off     = (BN == 64) ? (((tid >> 5) & 1) * 8)           : ((tid >> 5) * 8);
    const bool b_active   = (BN == 64) ? true : (tid < 64);
    const bool b_valid    = b_active && ((n0 + b_col_local) < col_diff);
    const half * b_row_ptr = b_valid ? (B_f16 + (int64_t) (col_low + n0 + b_col_local) * K + b_k_off) : nullptr;

    half2 acc[TM / 2][TN];
#pragma unroll
    for (int im = 0; im < TM / 2; im++) {
#pragma unroll
        for (int in = 0; in < TN; in++) {
            acc[im][in] = __float2half2_rn(0.0f);
        }
    }

    auto load_a_raw = [&](const int kb, uint8_t & e_out, uint32_t q_out[4]) {
        if (a_valid) {
            const uint8_t * bb = (const uint8_t *) (a_row_base + (int64_t) kb * BS);
            e_out = __ldg(bb);
            const uintptr_t qa  = (uintptr_t) (bb + 1);
            const uint32_t * qp = (const uint32_t *) (qa & ~(uintptr_t) 3);
            const uint32_t  sh  = (uint32_t) ((qa & 3) * 8);
            const uint32_t  w0  = __ldg(qp + 0);
            const uint32_t  w1  = __ldg(qp + 1);
            const uint32_t  w2  = __ldg(qp + 2);
            const uint32_t  w3  = __ldg(qp + 3);
            const uint32_t  w4  = sh ? __ldg(qp + 4) : 0u;
            q_out[0] = __funnelshift_r(w0, w1, sh);
            q_out[1] = __funnelshift_r(w1, w2, sh);
            q_out[2] = __funnelshift_r(w2, w3, sh);
            q_out[3] = __funnelshift_r(w3, w4, sh);
        } else {
            e_out = 0;
            q_out[0] = 0; q_out[1] = 0; q_out[2] = 0; q_out[3] = 0;
        }
    };

    // Decode all 32 nibbles into 8 byte-packed FP16 high-byte words ONCE per K=32 block
    auto decode_a_hb = [&](const uint32_t q_in[4], uint32_t hb0_out[4], uint32_t hb1_out[4]) {
#pragma unroll
        for (int wi = 0; wi < 4; wi++) {
            const uint32_t q  = q_in[wi];
            const uint32_t qx = q ^ 0x88888888u;
            const uint32_t S  = ((q >> 1) & 0x44444444u) | 0x32103210u;
            hb0_out[wi] = gp100_prmt(gp100_prmt(H0, H1, q),       gp100_prmt(H2, H3, qx),       S);
            hb1_out[wi] = gp100_prmt(gp100_prmt(H0, H1, q >> 16), gp100_prmt(H2, H3, qx >> 16), S >> 16);
        }
    };

    // Hoist fast_e check outside wi=0..3 loop to eliminate branch bloat and keep code compact in I-cache.
    auto store_a_half = [&](const int st, const int hi_half, const uint8_t e,
                            const uint32_t hb0_in[4], const uint32_t hb1_in[4]) {
        const int row_pair = tid & ~1;
        const int odd      = lane & 1;
        const uint32_t sel = hi_half ? 0x7050u : 0x6040u;

        uint32_t p0[4] = {0u, 0u, 0u, 0u};
        uint32_t p1[4] = {0u, 0u, 0u, 0u};
        if (a_valid) {
            if (e >= 113 && e <= 140) {
                const uint16_t d16 = (uint16_t) ((e - 112) << 10);
                const uint32_t d32 = (uint32_t) d16 | ((uint32_t) d16 << 16);
                const half2 d_h2   = *(const half2 *) &d32;
#pragma unroll
                for (int wi = 0; wi < 4; wi++) {
                    const uint32_t h01_u = __byte_perm(0u, hb0_in[wi], sel);
                    const uint32_t h23_u = __byte_perm(0u, hb1_in[wi], sel);
                    const half2 r01 = __hmul2(d_h2, *(const half2 *) &h01_u);
                    const half2 r23 = __hmul2(d_h2, *(const half2 *) &h23_u);
                    p0[wi] = *(const uint32_t *) &r01;
                    p1[wi] = *(const uint32_t *) &r23;
                }
            } else {
                const float d_f32 = ggml_cuda_e8m0_to_fp32(e);
#pragma unroll
                for (int wi = 0; wi < 4; wi++) {
                    const uint32_t h01_u = __byte_perm(0u, hb0_in[wi], sel);
                    const uint32_t h23_u = __byte_perm(0u, hb1_in[wi], sel);
                    const float2 f01 = __half22float2(*(const half2 *) &h01_u);
                    const float2 f23 = __half22float2(*(const half2 *) &h23_u);
                    const half2 r01 = __floats2half2_rn(d_f32 * f01.x, d_f32 * f01.y);
                    const half2 r23 = __floats2half2_rn(d_f32 * f23.x, d_f32 * f23.y);
                    p0[wi] = *(const uint32_t *) &r01;
                    p1[wi] = *(const uint32_t *) &r23;
                }
            }
        }
#pragma unroll
        for (int wi = 0; wi < 4; wi++) {
            const uint32_t peer0 = __shfl_xor_sync(0xFFFFFFFF, p0[wi], 1);
            const uint32_t peer1 = __shfl_xor_sync(0xFFFFFFFF, p1[wi], 1);
            const uint32_t out0  = odd ? __byte_perm(peer0, p0[wi], 0x7632) : __byte_perm(p0[wi], peer0, 0x5410);
            const uint32_t out1  = odd ? __byte_perm(peer1, p1[wi], 0x7632) : __byte_perm(p1[wi], peer1, 0x5410);
            *(uint32_t *) &A_sh[st][wi * 4 + 0 + odd][row_pair] = out0;
            *(uint32_t *) &A_sh[st][wi * 4 + 2 + odd][row_pair] = out1;
        }
    };

    auto store_b_half = [&](const int st, const uint4 v) {
        if (b_active) {
            const int col_pair = b_col_local & ~1;
            const int odd      = lane & 1;
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint32_t u    = words[j];
                const uint32_t peer = __shfl_xor_sync(0xFFFFFFFF, u, 1);
                const uint32_t out  = odd ? __byte_perm(peer, u, 0x7632) : __byte_perm(u, peer, 0x5410);
                *(uint32_t *) &B_sh[st][b_k_off + j * 2 + odd][col_pair] = out;
            }
        }
    };

    auto mma_stage = [&](const int st) {
#pragma unroll
        for (int k = 0; k < BK_SH; k++) {
            const uint4 a_u4 = *(const uint4 *) &A_sh[st][k][tx * TM];
            const half2 * a2 = (const half2 *) &a_u4;
            if constexpr (TN == 8) {
                const uint4 b_u4 = *(const uint4 *) &B_sh[st][k][ty * 8];
                const half * b1  = (const half *) &b_u4;
                const half2 b2[8] = {
                    __half2half2(b1[0]), __half2half2(b1[1]),
                    __half2half2(b1[2]), __half2half2(b1[3]),
                    __half2half2(b1[4]), __half2half2(b1[5]),
                    __half2half2(b1[6]), __half2half2(b1[7])
                };
#pragma unroll
                for (int im = 0; im < 4; im++) {
#pragma unroll
                    for (int in = 0; in < 8; in++) {
                        acc[im][in] = __hfma2(a2[im], b2[in], acc[im][in]);
                    }
                }
            } else {
                const uint2 b_u2 = *(const uint2 *) &B_sh[st][k][ty * 4];
                const half * b1  = (const half *) &b_u2;
                const half2 b2[4] = {
                    __half2half2(b1[0]), __half2half2(b1[1]),
                    __half2half2(b1[2]), __half2half2(b1[3])
                };
#pragma unroll
                for (int im = 0; im < 4; im++) {
#pragma unroll
                    for (int in = 0; in < 4; in++) {
                        acc[im][in] = __hfma2(a2[im], b2[in], acc[im][in]);
                    }
                }
            }
        }
    };

    // Prologue: load block 0
    uint8_t  e_cur;
    uint32_t q_tmp[4], hb0_cur[4], hb1_cur[4];
    load_a_raw(0, e_cur, q_tmp);
    uint4 b_pref = b_valid ? __ldg((const uint4 *) b_row_ptr) : make_uint4(0, 0, 0, 0);
    decode_a_hb(q_tmp, hb0_cur, hb1_cur);
    store_a_half(0, 0, e_cur, hb0_cur, hb1_cur);
    store_b_half(0, b_pref);
    __syncthreads();

    for (int kb = 0; kb < nb; kb++) {
        // Sub-step 0: k = 0..15 from stage 0; prefetch B hi & A(kb+1)
        b_pref = b_valid ? __ldg((const uint4 *) (b_row_ptr + kb * BK + BK_SH)) : make_uint4(0, 0, 0, 0);
        uint8_t  e_nxt = 0;
        uint32_t q_nxt[4] = {0, 0, 0, 0};
        if (kb + 1 < nb) {
            load_a_raw(kb + 1, e_nxt, q_nxt);
        }

        mma_stage(0);

        store_a_half(1, 1, e_cur, hb0_cur, hb1_cur);
        store_b_half(1, b_pref);
        __syncthreads();

        // Sub-step 1: k = 16..31 from stage 1; prefetch B(kb+1) lo
        if (kb + 1 < nb) {
            b_pref = b_valid ? __ldg((const uint4 *) (b_row_ptr + (kb + 1) * BK)) : make_uint4(0, 0, 0, 0);
        }

        mma_stage(1);

        if (kb + 1 < nb) {
            e_cur = e_nxt;
            decode_a_hb(q_nxt, hb0_cur, hb1_cur);
            store_a_half(0, 0, e_cur, hb0_cur, hb1_cur);
            store_b_half(0, b_pref);
            __syncthreads();
        }
    }

    // Epilogue: unscale by exact power-of-2 B_scale[col], optionally add bias & apply GLU, store via ids_dst.
    const float * xb_exp = (HAS_BIAS && x_bias_base) ? (x_bias_base + (int64_t) expert * stride_bias_exp) : nullptr;
    const float * gb_exp = (HAS_BIAS && GLU && gate_bias_base) ? (gate_bias_base + (int64_t) expert * stride_gbias_exp) : nullptr;

    auto apply_glu = [&](float up, float gate, const int gm) -> float {
        if constexpr (HAS_BIAS) {
            if (xb_exp) {
                up += __ldg(xb_exp + gm);
            }
            if (gb_exp) {
                gate += __ldg(gb_exp + gm);
            }
        }
        switch (glu_op) {
            case GGML_GLU_OP_SWIGLU:
                return up * ggml_cuda_op_silu_single(gate);
            case GGML_GLU_OP_GEGLU:
                return up * ggml_cuda_op_gelu_single(gate);
            case GGML_GLU_OP_SWIGLU_OAI:
                return ggml_cuda_op_swiglu_oai_single(gate, up, glu_alpha, glu_limit);
            default:
                return up * gate;
        }
    };

#pragma unroll
    for (int in = 0; in < TN; in++) {
        const int cn      = n0 + ty * TN + in;
        const bool c_ok   = cn < col_diff;
        const int col_idx = col_low + cn;
        const float inv_s = c_ok ? B_scale[col_idx] : 0.0f;
        float * dst_col   = nullptr;
        if (c_ok) {
            const int id_d     = ids_dst[col_idx];
            const int tok      = id_d / n_expert_used;
            const int exp_slot = id_d % n_expert_used;
            dst_col = dst + (int64_t) tok * stride_tok_dst + (int64_t) exp_slot * stride_exp_dst;
        }
#pragma unroll
        for (int im = 0; im < TM / 2; im++) {
            const float2 f2 = __half22float2(acc[im][in]);
            float v0 = f2.x * inv_s;
            float v1 = f2.y * inv_s;
            if constexpr (GLU) {
                // Warp-convergent shuffle: tx (0..7 = up) exchanges with tx+8 (8..15 = gate) at same ty
                const float g0 = __shfl_xor_sync(0xFFFFFFFF, v0, 8);
                const float g1 = __shfl_xor_sync(0xFFFFFFFF, v1, 8);
                if (c_ok && tx < 8) {
                    const int gm0 = m0 + tx * TM + 2 * im;
                    if (gm0 < nrows) {
                        dst_col[gm0] = apply_glu(v0, g0, gm0);
                    }
                    if (gm0 + 1 < nrows) {
                        dst_col[gm0 + 1] = apply_glu(v1, g1, gm0 + 1);
                    }
                }
            } else {
                if (c_ok) {
                    const int gm0 = m0 + tx * TM + 2 * im;
                    if (gm0 < nrows) {
                        if constexpr (HAS_BIAS) {
                            if (xb_exp) {
                                v0 += __ldg(xb_exp + gm0);
                            }
                        }
                        dst_col[gm0] = v0;
                    }
                    if (gm0 + 1 < nrows) {
                        if constexpr (HAS_BIAS) {
                            if (xb_exp) {
                                v1 += __ldg(xb_exp + gm0 + 1);
                            }
                        }
                        dst_col[gm0 + 1] = v1;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, vG, B_f16, B_scale, ids_dst, expert_bounds, x_bias_base, gate_bias_base, dst, nrows, K, stride_row_bytes, stride_exp_bytes, n_expert_used, stride_exp_dst, stride_tok_dst, stride_bias_exp, stride_gbias_exp, glu_op, glu_alpha, glu_limit);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

bool ggml_cuda_gp100_mmq_mxfp4_supported(const int cc, const ggml_tensor * src0, const ggml_tensor * src1,
                                         const ggml_tensor * ids, const ggml_tensor * dst,
                                         const ggml_cuda_mm_fusion_args_host * fusion) {
    if (cc != GGML_CUDA_CC_PASCAL || GGML_CUDA_CC_IS_AMD(cc) || GGML_CUDA_CC_IS_MTHREADS(cc)) {
        return false;
    }
    static const bool disabled = getenv("GGML_CUDA_GP100_MMQ_DISABLE") != nullptr ||
                                 getenv("GGML_CUDA_GP100_MMVQ_DISABLE") != nullptr;
    if (disabled || !ids || src0->type != GGML_TYPE_MXFP4) {
        return false;
    }
    if (fusion != nullptr) {
        if (fusion->x_scale || fusion->gate_scale) {
            return false;
        }
        if (fusion->gate) {
            if (fusion->gate->type != GGML_TYPE_MXFP4 ||
                fusion->gate->ne[0] != src0->ne[0] || fusion->gate->ne[1] != src0->ne[1] ||
                fusion->gate->ne[2] != src0->ne[2] ||
                fusion->gate->nb[1] != src0->nb[1] || fusion->gate->nb[2] != src0->nb[2] ||
                (fusion->glu_op != GGML_GLU_OP_SWIGLU && fusion->glu_op != GGML_GLU_OP_GEGLU &&
                 fusion->glu_op != GGML_GLU_OP_SWIGLU_OAI)) {
                return false;
            }
        }
        if (fusion->x_bias && (fusion->x_bias->type != GGML_TYPE_F32 || fusion->x_bias->nb[0] != sizeof(float))) {
            return false;
        }
        if (fusion->gate_bias && (fusion->gate_bias->type != GGML_TYPE_F32 || fusion->gate_bias->nb[0] != sizeof(float))) {
            return false;
        }
    }
    return src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) &&
           src0->ne[3] == 1 && src1->ne[3] == 1 &&
           src0->ne[0] % QK_MXFP4 == 0 && src0->ne[0] % 4 == 0 &&
           src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
           src1->nb[2] % src1->nb[1] == 0 && dst->nb[2] % dst->nb[1] == 0 &&
           (uintptr_t) src1->data % 16 == 0 && (src1->nb[1] % 16 == 0);
}

void ggml_cuda_gp100_mmq_mxfp4(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                               const ggml_tensor * ids, ggml_tensor * dst,
                               const ggml_cuda_mm_fusion_args_host * fusion) {
    cudaStream_t stream = ctx.stream();
    const int64_t K             = src0->ne[0];
    const int64_t nrows         = src0->ne[1];
    const int64_t n_experts     = src0->ne[2];
    const int64_t n_tokens      = src1->ne[2];
    const int64_t nchannels_y   = src1->ne[1];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows   = n_tokens * n_expert_used;

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), n_experts + 1);

    const int si1  = ids->nb[1] / sizeof(int32_t);
    const int sis1 = src1->nb[2] / src1->nb[1];
    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), expert_bounds.get(),
        (int) n_experts, (int) n_tokens, (int) n_expert_used, (int) nchannels_y, si1, sis1, /*write_inverse =*/ false, stream);

    ggml_cuda_pool_alloc<half>  B_f16(ctx.pool(), ne_get_rows * K);
    ggml_cuda_pool_alloc<float> B_scale(ctx.pool(), ne_get_rows);
    const int64_t s11 = src1->nb[1] / sizeof(float);
    gp100_mmq_gather_f16<<<(int) ne_get_rows, 256, 0, stream>>>(
        (const float *) src1->data, ids_src1.get(), B_f16.get(), B_scale.get(), (int) K, (int) ne_get_rows, s11);

    const char  * gate_d           = (fusion && fusion->gate) ? (const char *) fusion->gate->data : nullptr;
    const float * x_bias_d         = (fusion && fusion->x_bias) ? (const float *) fusion->x_bias->data : nullptr;
    const float * gate_bias_d      = (fusion && fusion->gate_bias) ? (const float *) fusion->gate_bias->data : nullptr;
    const int64_t stride_bias_exp  = x_bias_d ? (fusion->x_bias->nb[1] / sizeof(float)) : 0;
    const int64_t stride_gbias_exp = gate_bias_d ? (fusion->gate_bias->nb[1] / sizeof(float)) : 0;
    const int     glu_op           = fusion ? (int) fusion->glu_op : 0;
    const float   glu_alpha        = (gate_d && glu_op == GGML_GLU_OP_SWIGLU_OAI) ? ggml_get_op_params_f32(dst, 2) : 1.702f;
    const float   glu_limit        = (gate_d && glu_op == GGML_GLU_OP_SWIGLU_OAI) ? ggml_get_op_params_f32(dst, 3) : 7.0f;
    const bool    has_glu          = gate_d != nullptr;
    const bool    has_bias         = x_bias_d != nullptr || gate_bias_d != nullptr;

    const int64_t stride_exp_dst = dst->nb[1] / sizeof(float);
    const int64_t stride_tok_dst = dst->nb[2] / sizeof(float);
    const int     n_m_tiles      = (int) ((nrows + (has_glu ? 63 : 127)) / (has_glu ? 64 : 128));
    const int64_t avg_toks_exp   = (ne_get_rows + n_experts - 1) / n_experts;

#define LAUNCH_MMQ_MXFP4(GLU_, BIAS_)                                                                                   \
    do {                                                                                                                \
        if (avg_toks_exp > 32) {                                                                                        \
            const int max_n_tiles = (int) ((n_tokens + 63) / 64);                                                       \
            const dim3 grid64(n_m_tiles, max_n_tiles, (int) n_experts);                                                 \
            gp100_mmq_mxfp4_id<64, false, GLU_, BIAS_><<<grid64, 128, 0, stream>>>(                                     \
                (const char *) src0->data, gate_d, B_f16.get(), B_scale.get(), ids_dst.get(), expert_bounds.get(),      \
                x_bias_d, gate_bias_d, (float *) dst->data,                                                             \
                (int) nrows, (int) K, src0->nb[1], src0->nb[2], (int) n_expert_used, stride_exp_dst, stride_tok_dst,    \
                stride_bias_exp, stride_gbias_exp, glu_op, glu_alpha, glu_limit);                                       \
            const dim3 grid32_tail(n_m_tiles, 1, (int) n_experts);                                                      \
            gp100_mmq_mxfp4_id<32, true, GLU_, BIAS_><<<grid32_tail, 128, 0, stream>>>(                                 \
                (const char *) src0->data, gate_d, B_f16.get(), B_scale.get(), ids_dst.get(), expert_bounds.get(),      \
                x_bias_d, gate_bias_d, (float *) dst->data,                                                             \
                (int) nrows, (int) K, src0->nb[1], src0->nb[2], (int) n_expert_used, stride_exp_dst, stride_tok_dst,    \
                stride_bias_exp, stride_gbias_exp, glu_op, glu_alpha, glu_limit);                                       \
        } else {                                                                                                        \
            const int max_n_tiles = (int) ((n_tokens + 31) / 32);                                                       \
            const dim3 grid(n_m_tiles, max_n_tiles, (int) n_experts);                                                   \
            gp100_mmq_mxfp4_id<32, false, GLU_, BIAS_><<<grid, 128, 0, stream>>>(                                       \
                (const char *) src0->data, gate_d, B_f16.get(), B_scale.get(), ids_dst.get(), expert_bounds.get(),      \
                x_bias_d, gate_bias_d, (float *) dst->data,                                                             \
                (int) nrows, (int) K, src0->nb[1], src0->nb[2], (int) n_expert_used, stride_exp_dst, stride_tok_dst,    \
                stride_bias_exp, stride_gbias_exp, glu_op, glu_alpha, glu_limit);                                       \
        }                                                                                                               \
    } while (0)

    if (has_glu) {
        if (has_bias) { LAUNCH_MMQ_MXFP4(true,  true ); }
        else          { LAUNCH_MMQ_MXFP4(true,  false); }
    } else {
        if (has_bias) { LAUNCH_MMQ_MXFP4(false, true ); }
        else          { LAUNCH_MMQ_MXFP4(false, false); }
    }
#undef LAUNCH_MMQ_MXFP4
}

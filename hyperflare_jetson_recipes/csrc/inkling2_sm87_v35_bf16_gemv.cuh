// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// SM87 (ga10b) v3.5 Production BF16 Ctrl GEMV Kernels (Rank 6A KEEP winners only, 0 spills):
//   - ctrl_fg (4608x64): nobar_k64_3x_cs (w<=2) / tc_k64_3x_cs (w>=4) / nobar_1x (w=1) / tc_1x (w=8)
//   - ctrl_down (64x4608): rowcta_3x_cs (w<=2) / tc_sk_w8_3x_cs (w>=4)
//   - wr_sink (408x2304): tc_sk_w8_cs (w=2) / tc_sk_w4_cs (w=4,8)
//   - sconv_proj (32x2304): rowcta_2x_ldg (w=1,2,4,8)

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace inkling2_sm87_v35_bf16 {

// ---------------------------------------------------------------------------
// Low-level SM87 PTX helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint4 ld_cs_u4(const uint4 * ptr) {
    uint4 out;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr)
    );
    return out;
}

template <bool USE_CS>
__device__ __forceinline__ uint4 ld_w_u4(const uint4 * ptr) {
    if constexpr (USE_CS) {
        return ld_cs_u4(ptr);
    } else {
        return __ldg(ptr);
    }
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ void ldmatrix_m8n8x4(uint32_t R[4], const void * smem_ptr) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3])
        : "r"(saddr)
    );
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// ===========================================================================
// RANK 6A-1: W-as-A mma.sync.m16n8k16 BF16 GEMV for K == 64 (ctrl_fg)
//   Y[M, N] = X[M, 64] @ W[N, 64]^T,  1 <= M <= 8,  N % 16 == 0.
//   ZERO __syncthreads()! Each warp owns 16 output rows, pins ALL of X[M, 64]
//   in 8 registers (bx0[4], bx1[4]), stages W[16, 64] in warp-private XOR-swizzled
//   SMEM with 2-step register prefetch, and runs 4 mma.sync.m16n8k16 ops.
//   Grid: (grid_x, num_streams), Block: 128 (4 warps = 64 rows/CTA).
// ===========================================================================
template <int M, bool USE_CS, int STREAMS>
__launch_bounds__(128, 8)
__global__ void bf16_tc_gemv_k64_kernel(
    const uint4 * __restrict__ x0,
    const uint4 * __restrict__ x1,
    const uint4 * __restrict__ x2,
    const uint4 * __restrict__ w0,
    const uint4 * __restrict__ w1,
    const uint4 * __restrict__ w2,
    __nv_bfloat16 * __restrict__ y0,
    __nv_bfloat16 * __restrict__ y1,
    __nv_bfloat16 * __restrict__ y2,
    const int N
) {
    constexpr int WARPS = 4;
    __shared__ uint4 sm_w[WARPS][16][8];

    const int s = (STREAMS == 1) ? 0 : (int)blockIdx.y;
    const uint4 * x4 = (s == 0) ? x0 : ((s == 1) ? x1 : x2);
    const uint4 * w4 = (s == 0) ? w0 : ((s == 1) ? w1 : w2);
    __nv_bfloat16 * out = (s == 0) ? y0 : ((s == 1) ? y1 : y2);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;   // 0..7
    const int tid = lane & 3;    // 0..3
    const int r_sub = lane >> 3; // 0..3
    const int k_u4  = lane & 7;  // 0..7 (128B full row of K=64)

    uint32_t bx0[4], bx1[4];
    const uint32_t * x32 = reinterpret_cast<const uint32_t *>(x4);
    if (gid < M) {
        const uint32_t * xr = x32 + (int64_t)gid * 32;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            bx0[ks] = __ldg(xr + ks * 8 + tid);
            bx1[ks] = __ldg(xr + ks * 8 + 4 + tid);
        }
    } else {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            bx0[ks] = 0u;
            bx1[ks] = 0u;
        }
    }

    const int stride_rows = gridDim.x * (WARPS * 16);
    int row0 = (blockIdx.x * WARPS + warp) * 16;
    if (row0 >= N) return;

    uint4 r0 = (row0 +  0 + r_sub < N) ? ld_w_u4<USE_CS>(w4 + (int64_t)(row0 +  0 + r_sub) * 8 + k_u4) : make_uint4(0,0,0,0);
    uint4 r1 = (row0 +  4 + r_sub < N) ? ld_w_u4<USE_CS>(w4 + (int64_t)(row0 +  4 + r_sub) * 8 + k_u4) : make_uint4(0,0,0,0);
    uint4 r2 = (row0 +  8 + r_sub < N) ? ld_w_u4<USE_CS>(w4 + (int64_t)(row0 +  8 + r_sub) * 8 + k_u4) : make_uint4(0,0,0,0);
    uint4 r3 = (row0 + 12 + r_sub < N) ? ld_w_u4<USE_CS>(w4 + (int64_t)(row0 + 12 + r_sub) * 8 + k_u4) : make_uint4(0,0,0,0);

    const int ldm_row = lane & 15;
    const int ldm_half = lane >> 4;

    for (; row0 < N; row0 += stride_rows) {
        sm_w[warp][ 0 + r_sub][k_u4 ^ (( 0 + r_sub) & 7)] = r0;
        sm_w[warp][ 4 + r_sub][k_u4 ^ (( 4 + r_sub) & 7)] = r1;
        sm_w[warp][ 8 + r_sub][k_u4 ^ (( 8 + r_sub) & 7)] = r2;
        sm_w[warp][12 + r_sub][k_u4 ^ ((12 + r_sub) & 7)] = r3;
        __syncwarp();

        const int row_nxt = row0 + stride_rows;
        if (row_nxt < N) {
            r0 = (row_nxt +  0 + r_sub < N) ? ld_w_u4<USE_CS>(w4 + (int64_t)(row_nxt +  0 + r_sub) * 8 + k_u4) : make_uint4(0,0,0,0);
            r1 = (row_nxt +  4 + r_sub < N) ? ld_w_u4<USE_CS>(w4 + (int64_t)(row_nxt +  4 + r_sub) * 8 + k_u4) : make_uint4(0,0,0,0);
            r2 = (row_nxt +  8 + r_sub < N) ? ld_w_u4<USE_CS>(w4 + (int64_t)(row_nxt +  8 + r_sub) * 8 + k_u4) : make_uint4(0,0,0,0);
            r3 = (row_nxt + 12 + r_sub < N) ? ld_w_u4<USE_CS>(w4 + (int64_t)(row_nxt + 12 + r_sub) * 8 + k_u4) : make_uint4(0,0,0,0);
        }

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int col_u4 = (ks * 2 + ldm_half) ^ (ldm_row & 7);
            uint32_t A[4];
            ldmatrix_m8n8x4(A, &sm_w[warp][ldm_row][col_u4]);
            mma_m16n8k16_bf16(d0, d1, d2, d3, A[0], A[1], A[2], A[3], bx0[ks], bx1[ks], d0, d1, d2, d3);
        }

        const int col0 = 2 * tid;
        const int col1 = col0 + 1;
        const int out_lo = row0 + gid;
        const int out_hi = row0 + gid + 8;
        if (col0 < M) {
            if (out_lo < N) out[(int64_t)col0 * N + out_lo] = __float2bfloat16(d0);
            if (out_hi < N) out[(int64_t)col0 * N + out_hi] = __float2bfloat16(d2);
        }
        if (col1 < M) {
            if (out_lo < N) out[(int64_t)col1 * N + out_lo] = __float2bfloat16(d1);
            if (out_hi < N) out[(int64_t)col1 * N + out_hi] = __float2bfloat16(d3);
        }
        __syncwarp();
    }
}

// ===========================================================================
// RANK 6A-2: Barrier-Free Vectorized K==64 GEMV (ctrl_fg, M = 1, 2, 4)
//   ZERO __syncthreads(), ZERO SMEM epilogue! 16 subwarps x 2 rows/subwarp,
//   packed bf16x2 32-bit aligned stores!
// ===========================================================================
template <int M, bool USE_CS, int STREAMS>
__launch_bounds__(128, (M <= 2) ? 8 : 6)
__global__ void bf16_gemv_k64_nobar_kernel(
    const uint4 * __restrict__ x0,
    const uint4 * __restrict__ x1,
    const uint4 * __restrict__ x2,
    const uint4 * __restrict__ w0,
    const uint4 * __restrict__ w1,
    const uint4 * __restrict__ w2,
    __nv_bfloat16 * __restrict__ y0,
    __nv_bfloat16 * __restrict__ y1,
    __nv_bfloat16 * __restrict__ y2,
    const int N
) {
    constexpr int SUBS = 16;
    const int s = (STREAMS == 1) ? 0 : (int)blockIdx.y;
    const uint4 * x4 = (s == 0) ? x0 : ((s == 1) ? x1 : x2);
    const uint4 * w4 = (s == 0) ? w0 : ((s == 1) ? w1 : w2);
    __nv_bfloat16 * out = (s == 0) ? y0 : ((s == 1) ? y1 : y2);

    const int sub = threadIdx.x >> 3;
    const int slane = threadIdx.x & 7;

    uint4 x_reg[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        x_reg[m] = __ldg(x4 + (int64_t)m * 8 + slane);
    }

    const int stride_rows = gridDim.x * (SUBS * 2);
    int row0 = blockIdx.x * (SUBS * 2) + sub * 2;
    if (row0 >= N) return;

    uint4 wa_cur = ld_w_u4<USE_CS>(w4 + (int64_t)row0 * 8 + slane);
    uint4 wb_cur = (row0 + 1 < N) ? ld_w_u4<USE_CS>(w4 + (int64_t)(row0 + 1) * 8 + slane) : make_uint4(0,0,0,0);

    for (; row0 < N; row0 += stride_rows) {
        const int row_nxt = row0 + stride_rows;
        uint4 wa_nxt = make_uint4(0,0,0,0);
        uint4 wb_nxt = make_uint4(0,0,0,0);
        if (row_nxt < N) {
            wa_nxt = ld_w_u4<USE_CS>(w4 + (int64_t)row_nxt * 8 + slane);
            if (row_nxt + 1 < N) wb_nxt = ld_w_u4<USE_CS>(w4 + (int64_t)(row_nxt + 1) * 8 + slane);
        }

        const __nv_bfloat162 * wba = reinterpret_cast<const __nv_bfloat162 *>(&wa_cur);
        const float2 wfa0 = __bfloat1622float2(wba[0]);
        const float2 wfa1 = __bfloat1622float2(wba[1]);
        const float2 wfa2 = __bfloat1622float2(wba[2]);
        const float2 wfa3 = __bfloat1622float2(wba[3]);

        const __nv_bfloat162 * wbb = reinterpret_cast<const __nv_bfloat162 *>(&wb_cur);
        const float2 wfb0 = __bfloat1622float2(wbb[0]);
        const float2 wfb1 = __bfloat1622float2(wbb[1]);
        const float2 wfb2 = __bfloat1622float2(wbb[2]);
        const float2 wfb3 = __bfloat1622float2(wbb[3]);

#pragma unroll
        for (int m = 0; m < M; ++m) {
            const __nv_bfloat162 * xb = reinterpret_cast<const __nv_bfloat162 *>(&x_reg[m]);
            const float2 xf0 = __bfloat1622float2(xb[0]);
            const float2 xf1 = __bfloat1622float2(xb[1]);
            const float2 xf2 = __bfloat1622float2(xb[2]);
            const float2 xf3 = __bfloat1622float2(xb[3]);

            float aa = xf0.x * wfa0.x;
            aa = __fmaf_rn(xf0.y, wfa0.y, aa);
            aa = __fmaf_rn(xf1.x, wfa1.x, aa);
            aa = __fmaf_rn(xf1.y, wfa1.y, aa);
            aa = __fmaf_rn(xf2.x, wfa2.x, aa);
            aa = __fmaf_rn(xf2.y, wfa2.y, aa);
            aa = __fmaf_rn(xf3.x, wfa3.x, aa);
            aa = __fmaf_rn(xf3.y, wfa3.y, aa);

            float ab = xf0.x * wfb0.x;
            ab = __fmaf_rn(xf0.y, wfb0.y, ab);
            ab = __fmaf_rn(xf1.x, wfb1.x, ab);
            ab = __fmaf_rn(xf1.y, wfb1.y, ab);
            ab = __fmaf_rn(xf2.x, wfb2.x, ab);
            ab = __fmaf_rn(xf2.y, wfb2.y, ab);
            ab = __fmaf_rn(xf3.x, wfb3.x, ab);
            ab = __fmaf_rn(xf3.y, wfb3.y, ab);

            aa += __shfl_xor_sync(0xFFFFFFFFu, aa, 4, 8);
            aa += __shfl_xor_sync(0xFFFFFFFFu, aa, 2, 8);
            aa += __shfl_xor_sync(0xFFFFFFFFu, aa, 1, 8);
            ab += __shfl_xor_sync(0xFFFFFFFFu, ab, 4, 8);
            ab += __shfl_xor_sync(0xFFFFFFFFu, ab, 2, 8);
            ab += __shfl_xor_sync(0xFFFFFFFFu, ab, 1, 8);

            if (slane == 0) {
                if (row0 + 1 < N) {
                    const __nv_bfloat162 packed = __floats2bfloat162_rn(aa, ab);
                    *reinterpret_cast<__nv_bfloat162 *>(out + (int64_t)m * N + row0) = packed;
                } else {
                    out[(int64_t)m * N + row0] = __float2bfloat16(aa);
                }
            }
        }
        wa_cur = wa_nxt;
        wb_cur = wb_nxt;
    }
}

// ===========================================================================
// RANK 6A-3: W-as-A mma.sync.m16n8k16 General BF16 GEMV (Split-K inside CTA!)
// ===========================================================================
template <int M, int WARPS, bool USE_CS, int STREAMS>
__launch_bounds__(WARPS * 32, (WARPS <= 4) ? 6 : 4)
__global__ void bf16_tc_gemv_splitk_cta_kernel(
    const uint4 * __restrict__ x0,
    const uint4 * __restrict__ x1,
    const uint4 * __restrict__ x2,
    const uint4 * __restrict__ w0,
    const uint4 * __restrict__ w1,
    const uint4 * __restrict__ w2,
    __nv_bfloat16 * __restrict__ y0,
    __nv_bfloat16 * __restrict__ y1,
    __nv_bfloat16 * __restrict__ y2,
    const int N,
    const int K
) {
    __shared__ uint4 sm_w[WARPS][16][8];
    __shared__ float sm_red[WARPS][16][8];

    const int s = (STREAMS == 1) ? 0 : (int)blockIdx.y;
    const uint4 * x4 = (s == 0) ? x0 : ((s == 1) ? x1 : x2);
    const uint4 * w4 = (s == 0) ? w0 : ((s == 1) ? w1 : w2);
    __nv_bfloat16 * out = (s == 0) ? y0 : ((s == 1) ? y1 : y2);

    const int row0 = (int)blockIdx.x * 16;
    if (row0 >= N) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int r_sub = lane >> 3;
    const int k_u4  = lane & 7;

    const int ldm_row = lane & 15;
    const int ldm_half = lane >> 4;
    const int k8 = K >> 3;
    const int k64_blks = K >> 6;
    const uint32_t * x32 = reinterpret_cast<const uint32_t *>(x4);
    const int k2 = K >> 1;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int r0_idx = (row0 +  0 + r_sub < N) ? (row0 +  0 + r_sub) : (N - 1);
    const int r1_idx = (row0 +  4 + r_sub < N) ? (row0 +  4 + r_sub) : (N - 1);
    const int r2_idx = (row0 +  8 + r_sub < N) ? (row0 +  8 + r_sub) : (N - 1);
    const int r3_idx = (row0 + 12 + r_sub < N) ? (row0 + 12 + r_sub) : (N - 1);

    int kb = warp;
    if (kb < k64_blks) {
        const int col0 = kb * 8 + k_u4;
        uint4 w_r0 = ld_w_u4<USE_CS>(w4 + (int64_t)r0_idx * k8 + col0);
        uint4 w_r1 = ld_w_u4<USE_CS>(w4 + (int64_t)r1_idx * k8 + col0);
        uint4 w_r2 = ld_w_u4<USE_CS>(w4 + (int64_t)r2_idx * k8 + col0);
        uint4 w_r3 = ld_w_u4<USE_CS>(w4 + (int64_t)r3_idx * k8 + col0);

#pragma unroll 1
        for (; kb < k64_blks; kb += WARPS) {
            sm_w[warp][ 0 + r_sub][k_u4 ^ (( 0 + r_sub) & 7)] = w_r0;
            sm_w[warp][ 4 + r_sub][k_u4 ^ (( 4 + r_sub) & 7)] = w_r1;
            sm_w[warp][ 8 + r_sub][k_u4 ^ (( 8 + r_sub) & 7)] = w_r2;
            sm_w[warp][12 + r_sub][k_u4 ^ ((12 + r_sub) & 7)] = w_r3;
            __syncwarp();

            const int kb_nxt = kb + WARPS;
            if (kb_nxt < k64_blks) {
                const int col_n = kb_nxt * 8 + k_u4;
                w_r0 = ld_w_u4<USE_CS>(w4 + (int64_t)r0_idx * k8 + col_n);
                w_r1 = ld_w_u4<USE_CS>(w4 + (int64_t)r1_idx * k8 + col_n);
                w_r2 = ld_w_u4<USE_CS>(w4 + (int64_t)r2_idx * k8 + col_n);
                w_r3 = ld_w_u4<USE_CS>(w4 + (int64_t)r3_idx * k8 + col_n);
            }

            const uint32_t * xr = (gid < M) ? (x32 + (int64_t)gid * k2 + kb * 32) : nullptr;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t b0 = (gid < M) ? __ldg(xr + ks * 8 + tid) : 0u;
                const uint32_t b1 = (gid < M) ? __ldg(xr + ks * 8 + 4 + tid) : 0u;
                const int col_u4 = (ks * 2 + ldm_half) ^ (ldm_row & 7);
                uint32_t A[4];
                ldmatrix_m8n8x4(A, &sm_w[warp][ldm_row][col_u4]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, A[0], A[1], A[2], A[3], b0, b1, d0, d1, d2, d3);
            }
            __syncwarp();
        }
    }

    const int c0 = 2 * tid;
    const int c1 = c0 + 1;
    if (c0 < M) {
        sm_red[warp][gid    ][c0] = d0;
        sm_red[warp][gid + 8][c0] = d2;
    }
    if (c1 < M) {
        sm_red[warp][gid    ][c1] = d1;
        sm_red[warp][gid + 8][c1] = d3;
    }
    __syncthreads();

    const int flat = threadIdx.x;
    if (flat < 16 * M) {
        const int m = flat >> 4;
        const int r = flat & 15;
        const int out_r = row0 + r;
        if (out_r < N) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) tot += sm_red[w][r][m];
            out[(int64_t)m * N + out_r] = __float2bfloat16(tot);
        }
    }
}

// ===========================================================================
// RANK 6A-4: Batched 3x/2x Row-CTA L1-X BF16 GEMV (ctrl_down / sconv_proj)
// ===========================================================================
template <int M, int THREADS, int MIN_BLKS, bool USE_CS, int STREAMS>
__launch_bounds__(THREADS, MIN_BLKS)
__global__ void bf16_gemv_rowcta_batched_kernel(
    const uint4 * __restrict__ x0,
    const uint4 * __restrict__ x1,
    const uint4 * __restrict__ x2,
    const uint4 * __restrict__ w0,
    const uint4 * __restrict__ w1,
    const uint4 * __restrict__ w2,
    __nv_bfloat16 * __restrict__ y0,
    __nv_bfloat16 * __restrict__ y1,
    __nv_bfloat16 * __restrict__ y2,
    const int N,
    const int k8
) {
    constexpr int NWARPS = THREADS / 32;
    __shared__ float sm_red[M][NWARPS];

    const int s = (STREAMS == 1) ? 0 : (int)blockIdx.y;
    const uint4 * x4 = (s == 0) ? x0 : ((s == 1) ? x1 : x2);
    const uint4 * w4 = (s == 0) ? w0 : ((s == 1) ? w1 : w2);
    __nv_bfloat16 * out = (s == 0) ? y0 : ((s == 1) ? y1 : y2);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

        const uint4 * wr = w4 + (int64_t)row * k8;
        uint4 w_cur = (tid < k8) ? ld_w_u4<USE_CS>(wr + tid) : make_uint4(0,0,0,0);

#pragma unroll 1
        for (int i = tid; i < k8; i += THREADS) {
            const int i_nxt = i + THREADS;
            uint4 w_nxt = (i_nxt < k8) ? ld_w_u4<USE_CS>(wr + i_nxt) : make_uint4(0,0,0,0);
            const __nv_bfloat162 * wb = reinterpret_cast<const __nv_bfloat162 *>(&w_cur);
            const float2 wf0 = __bfloat1622float2(wb[0]);
            const float2 wf1 = __bfloat1622float2(wb[1]);
            const float2 wf2 = __bfloat1622float2(wb[2]);
            const float2 wf3 = __bfloat1622float2(wb[3]);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = __ldg(x4 + (int64_t)m * k8 + i);
                const __nv_bfloat162 * xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);
                const float2 xf0 = __bfloat1622float2(xb[0]);
                const float2 xf1 = __bfloat1622float2(xb[1]);
                const float2 xf2 = __bfloat1622float2(xb[2]);
                const float2 xf3 = __bfloat1622float2(xb[3]);
                acc[m] = __fmaf_rn(xf0.x, wf0.x, acc[m]);
                acc[m] = __fmaf_rn(xf0.y, wf0.y, acc[m]);
                acc[m] = __fmaf_rn(xf1.x, wf1.x, acc[m]);
                acc[m] = __fmaf_rn(xf1.y, wf1.y, acc[m]);
                acc[m] = __fmaf_rn(xf2.x, wf2.x, acc[m]);
                acc[m] = __fmaf_rn(xf2.y, wf2.y, acc[m]);
                acc[m] = __fmaf_rn(xf3.x, wf3.x, acc[m]);
                acc[m] = __fmaf_rn(xf3.y, wf3.y, acc[m]);
            }
            w_cur = w_nxt;
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float s_w = warp_reduce_sum(acc[m]);
            if (lane == 0) sm_red[m][warp] = s_w;
        }
        __syncthreads();
        if (tid < M) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) tot += sm_red[tid][w];
            out[(int64_t)tid * N + row] = __float2bfloat16(tot);
        }
        __syncthreads();
    }
}


// ---------------------------------------------------------------------------
// Production Dispatch Entry Points (1x, 2x, 3x)
// ---------------------------------------------------------------------------
static inline bool try_launch_v35_bf16_1x(
    const __nv_bfloat16 * xp,
    const __nv_bfloat16 * wp,
    __nv_bfloat16 * op,
    int M, int N, int K,
    cudaStream_t stream
) {
    if ((((uintptr_t)xp | (uintptr_t)wp | (uintptr_t)op) & 15u) != 0u) return false;
    const auto * x4 = reinterpret_cast<const uint4 *>(xp);
    const auto * w4 = reinterpret_cast<const uint4 *>(wp);

    // ctrl_fg (K == 64, N >= 256, N % 16 == 0): M=1,2 -> nobar_1x_cs; M=4,8 -> tc_1x_cs
    if (K == 64 && N >= 256 && (N & 15) == 0) {
        if (M == 1) {
            const int g = (N + 31) / 32;
            bf16_gemv_k64_nobar_kernel<1, true, 1><<<dim3((unsigned)g, 1u), 128, 0, stream>>>(
                x4, nullptr, nullptr, w4, nullptr, nullptr, op, nullptr, nullptr, N);
            return true;
        }
        if (M == 2) {
            const int g = (N + 31) / 32;
            bf16_gemv_k64_nobar_kernel<2, true, 1><<<dim3((unsigned)g, 1u), 128, 0, stream>>>(
                x4, nullptr, nullptr, w4, nullptr, nullptr, op, nullptr, nullptr, N);
            return true;
        }
        if (M == 4) {
            const int g = (N + 63) / 64;
            bf16_tc_gemv_k64_kernel<4, true, 1><<<dim3((unsigned)g, 1u), 128, 0, stream>>>(
                x4, nullptr, nullptr, w4, nullptr, nullptr, op, nullptr, nullptr, N);
            return true;
        }
        if (M == 8) {
            const int g = (N + 63) / 64;
            bf16_tc_gemv_k64_kernel<8, true, 1><<<dim3((unsigned)g, 1u), 128, 0, stream>>>(
                x4, nullptr, nullptr, w4, nullptr, nullptr, op, nullptr, nullptr, N);
            return true;
        }
        return false;
    }

    // ctrl_down (N == 64, K == 4608): M=1,2 -> rowcta_1x_cs; M=4,8 -> tc_sk_w8_1x_cs
    if (N == 64 && K == 4608) {
        const int k8 = K >> 3;
        if (M == 1) {
            bf16_gemv_rowcta_batched_kernel<1, 96, 8, true, 1><<<dim3((unsigned)N, 1u), 96, 0, stream>>>(
                x4, nullptr, nullptr, w4, nullptr, nullptr, op, nullptr, nullptr, N, k8);
            return true;
        }
        if (M == 2) {
            bf16_gemv_rowcta_batched_kernel<2, 96, 8, true, 1><<<dim3((unsigned)N, 1u), 96, 0, stream>>>(
                x4, nullptr, nullptr, w4, nullptr, nullptr, op, nullptr, nullptr, N, k8);
            return true;
        }
        if (M == 4) {
            bf16_tc_gemv_splitk_cta_kernel<4, 8, true, 1><<<dim3((unsigned)((N + 15) / 16), 1u), 256, 0, stream>>>(
                x4, nullptr, nullptr, w4, nullptr, nullptr, op, nullptr, nullptr, N, K);
            return true;
        }
        if (M == 8) {
            bf16_tc_gemv_splitk_cta_kernel<8, 8, true, 1><<<dim3((unsigned)((N + 15) / 16), 1u), 256, 0, stream>>>(
                x4, nullptr, nullptr, w4, nullptr, nullptr, op, nullptr, nullptr, N, K);
            return true;
        }
        return false;
    }

    // wr_sink (408x2304) & general wide-K BF16 GEMV (K % 64 == 0, N % 8 == 0, N >= 128, K >= 1024):
    // M=2 -> tc_sk_w8_cs; M=4,8 -> tc_sk_w4_cs (M=1 stays on stock small_m)
    if ((K & 63) == 0 && (N & 7) == 0 && N >= 128 && K >= 1024) {
        const int g = (N + 15) / 16;
        if (M == 2) {
            bf16_tc_gemv_splitk_cta_kernel<2, 8, true, 1><<<dim3((unsigned)g, 1u), 256, 0, stream>>>(
                x4, nullptr, nullptr, w4, nullptr, nullptr, op, nullptr, nullptr, N, K);
            return true;
        }
        if (M == 4) {
            bf16_tc_gemv_splitk_cta_kernel<4, 4, true, 1><<<dim3((unsigned)g, 1u), 128, 0, stream>>>(
                x4, nullptr, nullptr, w4, nullptr, nullptr, op, nullptr, nullptr, N, K);
            return true;
        }
        if (M == 8) {
            bf16_tc_gemv_splitk_cta_kernel<8, 4, true, 1><<<dim3((unsigned)g, 1u), 128, 0, stream>>>(
                x4, nullptr, nullptr, w4, nullptr, nullptr, op, nullptr, nullptr, N, K);
            return true;
        }
        return false;
    }
    return false;
}

static inline void launch_v35_bf16_3x(
    const __nv_bfloat16 * x0, const __nv_bfloat16 * x1, const __nv_bfloat16 * x2,
    const __nv_bfloat16 * w0, const __nv_bfloat16 * w1, const __nv_bfloat16 * w2,
    __nv_bfloat16 * y0, __nv_bfloat16 * y1, __nv_bfloat16 * y2,
    int M, int N, int K,
    cudaStream_t stream
) {
    const auto * x0_4 = reinterpret_cast<const uint4 *>(x0);
    const auto * x1_4 = reinterpret_cast<const uint4 *>(x1);
    const auto * x2_4 = reinterpret_cast<const uint4 *>(x2);
    const auto * w0_4 = reinterpret_cast<const uint4 *>(w0);
    const auto * w1_4 = reinterpret_cast<const uint4 *>(w1);
    const auto * w2_4 = reinterpret_cast<const uint4 *>(w2);

    if (K == 64 && (N & 15) == 0) {
        if (M == 1) {
            bf16_gemv_k64_nobar_kernel<1, true, 3><<<dim3((unsigned)((N + 31) / 32), 3u), 128, 0, stream>>>(
                x0_4, x1_4, x2_4, w0_4, w1_4, w2_4, y0, y1, y2, N);
        } else if (M == 2) {
            bf16_gemv_k64_nobar_kernel<2, true, 3><<<dim3((unsigned)((N + 31) / 32), 3u), 128, 0, stream>>>(
                x0_4, x1_4, x2_4, w0_4, w1_4, w2_4, y0, y1, y2, N);
        } else if (M == 4) {
            bf16_tc_gemv_k64_kernel<4, true, 3><<<dim3((unsigned)((N + 63) / 64), 3u), 128, 0, stream>>>(
                x0_4, x1_4, x2_4, w0_4, w1_4, w2_4, y0, y1, y2, N);
        } else {
            bf16_tc_gemv_k64_kernel<8, true, 3><<<dim3((unsigned)((N + 63) / 64), 3u), 128, 0, stream>>>(
                x0_4, x1_4, x2_4, w0_4, w1_4, w2_4, y0, y1, y2, N);
        }
        return;
    }

    // ctrl_down (64x4608) & general K%64==0, N%16==0: M<=2 -> rowcta_3x_cs; M>=4 -> tc_sk_w8_3x_cs
    const int k8 = K >> 3;
    if (M == 1) {
        bf16_gemv_rowcta_batched_kernel<1, 96, 8, true, 3><<<dim3((unsigned)N, 3u), 96, 0, stream>>>(
            x0_4, x1_4, x2_4, w0_4, w1_4, w2_4, y0, y1, y2, N, k8);
    } else if (M == 2) {
        bf16_gemv_rowcta_batched_kernel<2, 96, 8, true, 3><<<dim3((unsigned)N, 3u), 96, 0, stream>>>(
            x0_4, x1_4, x2_4, w0_4, w1_4, w2_4, y0, y1, y2, N, k8);
    } else if (M == 4) {
        bf16_tc_gemv_splitk_cta_kernel<4, 8, true, 3><<<dim3((unsigned)((N + 15) / 16), 3u), 256, 0, stream>>>(
            x0_4, x1_4, x2_4, w0_4, w1_4, w2_4, y0, y1, y2, N, K);
    } else {
        bf16_tc_gemv_splitk_cta_kernel<8, 8, true, 3><<<dim3((unsigned)((N + 15) / 16), 3u), 256, 0, stream>>>(
            x0_4, x1_4, x2_4, w0_4, w1_4, w2_4, y0, y1, y2, N, K);
    }
}

static inline void launch_v35_bf16_2x(
    const __nv_bfloat16 * x0, const __nv_bfloat16 * x1,
    const __nv_bfloat16 * w0, const __nv_bfloat16 * w1,
    __nv_bfloat16 * y0, __nv_bfloat16 * y1,
    int M, int N, int K,
    cudaStream_t stream
) {
    const auto * x0_4 = reinterpret_cast<const uint4 *>(x0);
    const auto * x1_4 = reinterpret_cast<const uint4 *>(x1);
    const auto * w0_4 = reinterpret_cast<const uint4 *>(w0);
    const auto * w1_4 = reinterpret_cast<const uint4 *>(w1);
    const int k8 = K >> 3;
    if (M == 1) {
        bf16_gemv_rowcta_batched_kernel<1, 96, 8, false, 2><<<dim3((unsigned)N, 2u), 96, 0, stream>>>(
            x0_4, x1_4, nullptr, w0_4, w1_4, nullptr, y0, y1, nullptr, N, k8);
    } else if (M == 2) {
        bf16_gemv_rowcta_batched_kernel<2, 96, 8, false, 2><<<dim3((unsigned)N, 2u), 96, 0, stream>>>(
            x0_4, x1_4, nullptr, w0_4, w1_4, nullptr, y0, y1, nullptr, N, k8);
    } else if (M == 4) {
        bf16_gemv_rowcta_batched_kernel<4, 96, 8, false, 2><<<dim3((unsigned)N, 2u), 96, 0, stream>>>(
            x0_4, x1_4, nullptr, w0_4, w1_4, nullptr, y0, y1, nullptr, N, k8);
    } else {
        bf16_gemv_rowcta_batched_kernel<8, 96, 6, false, 2><<<dim3((unsigned)N, 2u), 96, 0, stream>>>(
            x0_4, x1_4, nullptr, w0_4, w1_4, nullptr, y0, y1, nullptr, N, k8);
    }
}

} // namespace inkling2_sm87_v35_bf16

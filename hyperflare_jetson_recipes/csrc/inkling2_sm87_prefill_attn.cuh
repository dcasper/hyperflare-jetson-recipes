// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// SM87 (ga10b) Shared PTX/Dequant Helpers and Zero-Spill Elementwise Kernels for Inkling-2-Mini:
//   1. Shared SM87 PTX/FP8/K4 dequant helpers (used by v3.5 attention & fusions)
//   2. inkling2_residual_mix_h2304_v2_kernel    (0-spill register-tiled 1-pass dynamic SMEM, 288t)
//   3. inkling2_cross_pass_probs_v2_*           (coalesced float4 tiled & small-T kernels)
//   4. inkling2_norm_cat_cross_pass_* / inkling2_gate_mix_rmsnorm_* (1x and fused 3x local)

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace inkling2_sm87 {

constexpr int WARP_SIZE = 32;
constexpr int PAGE_TOKENS = 128;
constexpr int REL_RANK = 16;

// ---------------------------------------------------------------------------
// Shared Low-Level PTX & Vectorized Dequant Helpers (SM87)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, off, WARP_SIZE);
    }
    return val;
}

template <int NWARPS>
__device__ __forceinline__ float block_reduce_sum_sm(float val, float * sm_warp) {
    val = warp_reduce_sum(val);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm_warp[warp] = val;
    __syncthreads();
    float tot = 0.0f;
    if (warp == 0) {
        tot = (lane < NWARPS) ? sm_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) sm_warp[0] = tot;
    }
    __syncthreads();
    return sm_warp[0];
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&v);
}

__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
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
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3])
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_m8n8x4_trans(uint32_t R[4], const void * smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.trans.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3])
        : "r"(addr)
    );
}

// Exact SM87 FP8 E4M3FN -> BF16x8 (100% exact for all 254 finite values incl. subnormals
// even under --use_fast_math / -ftz=true because FP16 HMUL2 never flushes subnormals!).
__device__ __forceinline__ uint4 e4m3x8_to_bf16x8(uint2 packed8) {
    const __half2 scale256 = __float2half2_rn(256.0f);
    uint4 out;
    {
        const uint32_t q = packed8.x;
        const uint32_t p01 = __byte_perm(q, 0u, 0x4140u);
        const uint32_t p23 = __byte_perm(q, 0u, 0x4342u);
        const uint32_t h01 = ((p01 & 0x00800080u) << 8) | ((p01 & 0x007F007Fu) << 7);
        const uint32_t h23 = ((p23 & 0x00800080u) << 8) | ((p23 & 0x007F007Fu) << 7);
        const float2 f01 = __half22float2(__hmul2(*reinterpret_cast<const __half2 *>(&h01), scale256));
        const float2 f23 = __half22float2(__hmul2(*reinterpret_cast<const __half2 *>(&h23), scale256));
        out.x = pack_bf16x2_rn(f01.x, f01.y);
        out.y = pack_bf16x2_rn(f23.x, f23.y);
    }
    {
        const uint32_t q = packed8.y;
        const uint32_t p01 = __byte_perm(q, 0u, 0x4140u);
        const uint32_t p23 = __byte_perm(q, 0u, 0x4342u);
        const uint32_t h01 = ((p01 & 0x00800080u) << 8) | ((p01 & 0x007F007Fu) << 7);
        const uint32_t h23 = ((p23 & 0x00800080u) << 8) | ((p23 & 0x007F007Fu) << 7);
        const float2 f01 = __half22float2(__hmul2(*reinterpret_cast<const __half2 *>(&h01), scale256));
        const float2 f23 = __half22float2(__hmul2(*reinterpret_cast<const __half2 *>(&h23), scale256));
        out.z = pack_bf16x2_rn(f01.x, f01.y);
        out.w = pack_bf16x2_rn(f23.x, f23.y);
    }
    return out;
}

__device__ __forceinline__ __half2 e4m3_sf_to_half2(uint8_t sf_byte) {
    const uint16_t raw = static_cast<uint16_t>(((uint32_t)(sf_byte & 0x80u) << 8) | ((uint32_t)(sf_byte & 0x7Fu) << 7));
    const __half sf_h = __hmul(__ushort_as_half(raw), __float2half(256.0f));
    return __half2half2(sf_h);
}

// Exact SM87 K4_int4 (8 packed nibbles sharing 1 group-16 FP8 E4M3 scale) -> uint4 (8 x BF16).
// Bit-exact vs FP32 dequant->BF16 because 4-bit mag * 4-bit FP8 mantissa = 8 bits <= 11-bit FP16 mantissa!
__device__ __forceinline__ uint4 k4x8_scaled_to_bf16x8(uint32_t packed, __half2 sf_h2) {
    constexpr uint32_t kHi0 = 0x43413E38u; // {0.5, 1.5, 2.5, 3.5} FP16 high bytes
    constexpr uint32_t kHi1 = 0x47464544u; // {4.5, 5.5, 6.5, 7.5} FP16 high bytes
    constexpr uint32_t kLo0 = 0x00000000u;
    constexpr uint32_t kLo1 = 0x80808080u;
    const uint32_t mag = packed & 0x77777777u;
    const uint32_t mag_a = mag;
    const uint32_t mag_b = mag >> 16;
    uint32_t hi_a = __byte_perm(kHi0, kHi1, mag_a);
    uint32_t hi_b = __byte_perm(kHi0, kHi1, mag_b);
    const uint32_t lo_a = __byte_perm(kLo0, kLo1, mag_a);
    const uint32_t lo_b = __byte_perm(kLo0, kLo1, mag_b);
    hi_a |= prmt_b32(packed << 4, packed, 0xD9C8u) & 0x80808080u;
    hi_b |= prmt_b32(packed << 4, packed, 0xFBEAu) & 0x80808080u;
    const uint32_t h0 = __byte_perm(lo_a, hi_a, 0x5140u);
    const uint32_t h1 = __byte_perm(lo_a, hi_a, 0x7362u);
    const uint32_t h2 = __byte_perm(lo_b, hi_b, 0x5140u);
    const uint32_t h3 = __byte_perm(lo_b, hi_b, 0x7362u);
    const float2 f0 = __half22float2(__hmul2(*reinterpret_cast<const __half2 *>(&h0), sf_h2));
    const float2 f1 = __half22float2(__hmul2(*reinterpret_cast<const __half2 *>(&h1), sf_h2));
    const float2 f2 = __half22float2(__hmul2(*reinterpret_cast<const __half2 *>(&h2), sf_h2));
    const float2 f3 = __half22float2(__hmul2(*reinterpret_cast<const __half2 *>(&h3), sf_h2));
    return make_uint4(
        pack_bf16x2_rn(f0.x, f0.y),
        pack_bf16x2_rn(f1.x, f1.y),
        pack_bf16x2_rn(f2.x, f2.y),
        pack_bf16x2_rn(f3.x, f3.y)
    );
}

// Helper: unpack 8 BF16 (uint4) -> 8 FP32
__device__ __forceinline__ void unpack_u4_bf16_to_f32x8(uint4 u, float f[8]) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.w));
    f[0] = f0.x; f[1] = f0.y; f[2] = f1.x; f[3] = f1.y;
    f[4] = f2.x; f[5] = f2.y; f[6] = f3.x; f[7] = f3.y;
}

__device__ __forceinline__ uint4 pack_f32x8_to_u4_bf16(const float f[8]) {
    return make_uint4(
        pack_bf16x2_rn(f[0], f[1]),
        pack_bf16x2_rn(f[2], f[3]),
        pack_bf16x2_rn(f[4], f[5]),
        pack_bf16x2_rn(f[6], f[7])
    );
}

// ===========================================================================
// 2. Optimized SM87 Block Attention Residual Mix (inkling2_residual_mix_v2)
// ===========================================================================
struct PtrArray9 {
    const __nv_bfloat16 * p[9];
};

__device__ __forceinline__ const __nv_bfloat16 * get_src_ptr(const PtrArray9 &a, int s) {
    switch (s) {
        case 0: return a.p[0];
        case 1: return a.p[1];
        case 2: return a.p[2];
        case 3: return a.p[3];
        case 4: return a.p[4];
        case 5: return a.p[5];
        case 6: return a.p[6];
        case 7: return a.p[7];
        default: return a.p[8];
    }
}

template <bool HAS_ADDEND, bool FUSE_NORM, int N_STREAMS>
__launch_bounds__(288, 2)
__global__ void inkling2_residual_mix_h2304_v2_kernel(
    PtrArray9 sources,
    const __nv_bfloat16 * __restrict__ addend,
    const float * __restrict__ queries,
    const float * __restrict__ norm0,
    const float * __restrict__ norm1,
    const float * __restrict__ norm2,
    void * __restrict__ out0,
    void * __restrict__ out1,
    void * __restrict__ out2,
    const int n_sources,
    const float eps,
    const int32_t * __restrict__ d_active_m = nullptr
) {
    constexpr int H = 2304;
    constexpr int NWARPS = 9;
    extern __shared__ uint4 sm_src_u4[];
    __shared__ float sm_red[NWARPS][9 * (1 + N_STREAMS)];
    __shared__ float sm_w[N_STREAMS][9];
    __shared__ float sm_norm[NWARPS];

    const int row = blockIdx.x;
    if (d_active_m != nullptr && row >= d_active_m[0]) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t row_u4 = (int64_t)row * 288 + tid;

    float q0[8], q1[8], q2[8];
    {
        const float4 qa = __ldg(reinterpret_cast<const float4 *>(queries) + 2 * tid);
        const float4 qb = __ldg(reinterpret_cast<const float4 *>(queries) + 2 * tid + 1);
        q0[0]=qa.x; q0[1]=qa.y; q0[2]=qa.z; q0[3]=qa.w;
        q0[4]=qb.x; q0[5]=qb.y; q0[6]=qb.z; q0[7]=qb.w;
    }
    if constexpr (N_STREAMS >= 2) {
        const float4 qa = __ldg(reinterpret_cast<const float4 *>(queries + H) + 2 * tid);
        const float4 qb = __ldg(reinterpret_cast<const float4 *>(queries + H) + 2 * tid + 1);
        q1[0]=qa.x; q1[1]=qa.y; q1[2]=qa.z; q1[3]=qa.w;
        q1[4]=qb.x; q1[5]=qb.y; q1[6]=qb.z; q1[7]=qb.w;
    }
    if constexpr (N_STREAMS >= 3) {
        const float4 qa = __ldg(reinterpret_cast<const float4 *>(queries + 2 * H) + 2 * tid);
        const float4 qb = __ldg(reinterpret_cast<const float4 *>(queries + 2 * H) + 2 * tid + 1);
        q2[0]=qa.x; q2[1]=qa.y; q2[2]=qa.z; q2[3]=qa.w;
        q2[4]=qb.x; q2[5]=qb.y; q2[6]=qb.z; q2[7]=qb.w;
    }

    for (int s = 0; s < n_sources - 1; ++s) {
        const uint4 u = __ldg(reinterpret_cast<const uint4 *>(get_src_ptr(sources, s)) + row_u4);
        sm_src_u4[s * 288 + tid] = u;
        float v[8];
        unpack_u4_bf16_to_f32x8(u, v);
        float ss = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            ss = __fmaf_rn(v[i], v[i], ss);
            d0 = __fmaf_rn(v[i], q0[i], d0);
            if constexpr (N_STREAMS >= 2) d1 = __fmaf_rn(v[i], q1[i], d1);
            if constexpr (N_STREAMS >= 3) d2 = __fmaf_rn(v[i], q2[i], d2);
        }
        ss = warp_reduce_sum(ss);
        d0 = warp_reduce_sum(d0);
        if constexpr (N_STREAMS >= 2) d1 = warp_reduce_sum(d1);
        if constexpr (N_STREAMS >= 3) d2 = warp_reduce_sum(d2);
        if (lane == 0) {
            sm_red[warp][s] = ss;
            sm_red[warp][9 + s] = d0;
            if constexpr (N_STREAMS >= 2) sm_red[warp][18 + s] = d1;
            if constexpr (N_STREAMS >= 3) sm_red[warp][27 + s] = d2;
        }
    }

    float v_last[8];
    {
        const int s = n_sources - 1;
        const uint4 u = __ldg(reinterpret_cast<const uint4 *>(get_src_ptr(sources, s)) + row_u4);
        unpack_u4_bf16_to_f32x8(u, v_last);
        if constexpr (HAS_ADDEND) {
            const uint4 ua = __ldg(reinterpret_cast<const uint4 *>(addend) + row_u4);
            float va[8];
            unpack_u4_bf16_to_f32x8(ua, va);
#pragma unroll
            for (int i = 0; i < 8; ++i) v_last[i] += va[i];
        }
        float ss = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            ss = __fmaf_rn(v_last[i], v_last[i], ss);
            d0 = __fmaf_rn(v_last[i], q0[i], d0);
            if constexpr (N_STREAMS >= 2) d1 = __fmaf_rn(v_last[i], q1[i], d1);
            if constexpr (N_STREAMS >= 3) d2 = __fmaf_rn(v_last[i], q2[i], d2);
        }
        ss = warp_reduce_sum(ss);
        d0 = warp_reduce_sum(d0);
        if constexpr (N_STREAMS >= 2) d1 = warp_reduce_sum(d1);
        if constexpr (N_STREAMS >= 3) d2 = warp_reduce_sum(d2);
        if (lane == 0) {
            sm_red[warp][s] = ss;
            sm_red[warp][9 + s] = d0;
            if constexpr (N_STREAMS >= 2) sm_red[warp][18 + s] = d1;
            if constexpr (N_STREAMS >= 3) sm_red[warp][27 + s] = d2;
        }
    }
    __syncthreads();

    if (warp == 0) {
        float tot_ss = 0.0f;
        if (lane < n_sources) {
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) tot_ss += sm_red[w][lane];
        }
        const float sinv = (lane < n_sources) ? rsqrtf(tot_ss * (1.0f / (float)H) + eps) : 0.0f;

#pragma unroll
        for (int st = 0; st < N_STREAMS; ++st) {
            float tot_dot = 0.0f;
            if (lane < n_sources) {
#pragma unroll
                for (int w = 0; w < NWARPS; ++w) tot_dot += sm_red[w][(1 + st) * 9 + lane];
            }
            const float sc = (lane < n_sources) ? (tot_dot * sinv) : -1e30f;
            float mx = sc;
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1, 16));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2, 16));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4, 16));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8, 16));
            const float ex = (lane < n_sources) ? expf(sc - mx) : 0.0f;
            float den = ex;
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 1, 16);
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 2, 16);
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 4, 16);
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 8, 16);
            if (lane < n_sources) {
                sm_w[st][lane] = (ex / den) * sinv;
            }
        }
    }
    __syncthreads();

    auto emit_stream = [&](int st, const float * np, void * out_ptr) {
        const float w_last = sm_w[st][n_sources - 1];
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = w_last * v_last[i];
        for (int s = 0; s < n_sources - 1; ++s) {
            const float ws = sm_w[st][s];
            float v[8];
            unpack_u4_bf16_to_f32x8(sm_src_u4[s * 288 + tid], v);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = __fmaf_rn(ws, v[i], acc[i]);
        }
        if constexpr (FUSE_NORM) {
            float oss = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) oss = __fmaf_rn(acc[i], acc[i], oss);
            const float inv = rsqrtf(block_reduce_sum_sm<NWARPS>(oss, sm_norm) * (1.0f / (float)H) + eps);
            const float4 na = __ldg(reinterpret_cast<const float4 *>(np) + 2 * tid);
            const float4 nb = __ldg(reinterpret_cast<const float4 *>(np) + 2 * tid + 1);
            acc[0] *= inv * na.x; acc[1] *= inv * na.y; acc[2] *= inv * na.z; acc[3] *= inv * na.w;
            acc[4] *= inv * nb.x; acc[5] *= inv * nb.y; acc[6] *= inv * nb.z; acc[7] *= inv * nb.w;
            reinterpret_cast<uint4 *>(out_ptr)[row_u4] = pack_f32x8_to_u4_bf16(acc);
        } else {
            float4 * dst_f4 = reinterpret_cast<float4 *>(out_ptr) + (int64_t)row * 576 + 2 * tid;
            dst_f4[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
            dst_f4[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
        }
    };

    emit_stream(0, norm0, out0);
    if constexpr (N_STREAMS >= 2) emit_stream(1, norm1, out1);
    if constexpr (N_STREAMS >= 3) emit_stream(2, norm2, out2);
}

// ===========================================================================
// 3. Optimized SM87 Cross-Pass Probs (inkling2_cross_pass_probs_v2)
// ===========================================================================
__launch_bounds__(256, 4)
__global__ void inkling2_cross_pass_probs_v2_tiled_kernel(
    const float * __restrict__ diff,
    const float * __restrict__ queries_t,
    float * __restrict__ probs,
    const int T,
    const int H,
    const int S
) {
    __shared__ union {
        struct {
            float a[16][65];
            float b[64][17];
        } tile;
        float red[4][16][16];
    } sm;

    const int n_base = blockIdx.x * 16;
    const int m_base = blockIdx.y * 16;
    const int tid = threadIdx.x;
    const int ks  = tid >> 6;
    const int stid = tid & 63;
    const int ty = stid >> 3;
    const int tx = stid & 7;

    const int a_row = tid >> 4;
    const int a_c4  = tid & 15;
    const int b_row = tid >> 2;
    const int b_c4  = tid & 3;

    const bool fast_aligned = ((H & 3) == 0) && ((S & 3) == 0);
    const bool a_row_valid = (m_base + a_row) < T;
    const bool b_col_valid = (n_base + 4 * b_c4 + 3) < S;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

    for (int kb = 0; kb < H; kb += 64) {
        float4 va = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (a_row_valid) {
            const int col = kb + 4 * a_c4;
            if (fast_aligned && col + 3 < H) {
                va = __ldg(reinterpret_cast<const float4 *>(diff + (int64_t)(m_base + a_row) * H + col));
            } else {
                const float * ap = diff + (int64_t)(m_base + a_row) * H;
                if (col + 0 < H) va.x = __ldg(ap + col + 0);
                if (col + 1 < H) va.y = __ldg(ap + col + 1);
                if (col + 2 < H) va.z = __ldg(ap + col + 2);
                if (col + 3 < H) va.w = __ldg(ap + col + 3);
            }
        }
        sm.tile.a[a_row][4 * a_c4 + 0] = va.x;
        sm.tile.a[a_row][4 * a_c4 + 1] = va.y;
        sm.tile.a[a_row][4 * a_c4 + 2] = va.z;
        sm.tile.a[a_row][4 * a_c4 + 3] = va.w;

        float4 vb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int br = kb + b_row;
        if (br < H) {
            const int bc = n_base + 4 * b_c4;
            if (fast_aligned && b_col_valid) {
                vb = __ldg(reinterpret_cast<const float4 *>(queries_t + (int64_t)br * S + bc));
            } else {
                const float * bp = queries_t + (int64_t)br * S;
                if (bc + 0 < S) vb.x = __ldg(bp + bc + 0);
                if (bc + 1 < S) vb.y = __ldg(bp + bc + 1);
                if (bc + 2 < S) vb.z = __ldg(bp + bc + 2);
                if (bc + 3 < S) vb.w = __ldg(bp + bc + 3);
            }
        }
        sm.tile.b[b_row][4 * b_c4 + 0] = vb.x;
        sm.tile.b[b_row][4 * b_c4 + 1] = vb.y;
        sm.tile.b[b_row][4 * b_c4 + 2] = vb.z;
        sm.tile.b[b_row][4 * b_c4 + 3] = vb.w;

        __syncthreads();

        const int k0 = ks * 16;
        const int r0 = 2 * ty;
        const int c0 = 2 * tx;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float a0 = sm.tile.a[r0 + 0][k0 + kk];
            const float a1 = sm.tile.a[r0 + 1][k0 + kk];
            const float b0 = sm.tile.b[k0 + kk][c0 + 0];
            const float b1 = sm.tile.b[k0 + kk][c0 + 1];
            c00 = __fmaf_rn(a0, b0, c00);
            c01 = __fmaf_rn(a0, b1, c01);
            c10 = __fmaf_rn(a1, b0, c10);
            c11 = __fmaf_rn(a1, b1, c11);
        }
        __syncthreads();
    }

    sm.red[ks][2 * ty + 0][2 * tx + 0] = c00;
    sm.red[ks][2 * ty + 0][2 * tx + 1] = c01;
    sm.red[ks][2 * ty + 1][2 * tx + 0] = c10;
    sm.red[ks][2 * ty + 1][2 * tx + 1] = c11;
    __syncthreads();

    const int om = tid >> 4;
    const int on = tid & 15;
    if ((m_base + om) < T && (n_base + on) < S) {
        const float tot = sm.red[0][om][on] + sm.red[1][om][on] + sm.red[2][om][on] + sm.red[3][om][on];
        probs[(int64_t)(m_base + om) * S + (n_base + on)] = 1.0f / (1.0f + expf(-tot));
    }
}

// ===========================================================================
// 4. Optimized SM87 norm_cat_cross_pass_v2 & gate_mix_rmsnorm_v2
// ===========================================================================
__launch_bounds__(288, 4)
__global__ void inkling2_norm_cat_cross_pass_h2304_v2_kernel(
    const float * __restrict__ hidden,
    const __nv_bfloat16 * __restrict__ n0,
    const __nv_bfloat16 * __restrict__ n1,
    const float * __restrict__ probs,
    __nv_bfloat16 * __restrict__ out_cat,
    const int stream_idx,
    const int num_streams,
    const float eps,
    const int32_t * __restrict__ d_active_m = nullptr
) {
    constexpr int H = 2304;
    constexpr int NWARPS = 9;
    __shared__ float sm_warp[2][NWARPS];

    const int row = blockIdx.x;
    if (d_active_m != nullptr && row >= d_active_m[0]) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float p1 = __ldg(probs + (int64_t)row * num_streams + stream_idx);
    const float p0 = 1.0f - p1;

    const int64_t row_u4 = (int64_t)row * 288 + tid;
    const float4 ha = __ldg(reinterpret_cast<const float4 *>(hidden) + (int64_t)row * 576 + 2 * tid);
    const float4 hb = __ldg(reinterpret_cast<const float4 *>(hidden) + (int64_t)row * 576 + 2 * tid + 1);
    const uint4 u0  = __ldg(reinterpret_cast<const uint4 *>(n0) + row_u4);
    const uint4 u1  = __ldg(reinterpret_cast<const uint4 *>(n1) + row_u4);

    float h[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
    float f0[8], f1[8], m[8];
    unpack_u4_bf16_to_f32x8(u0, f0);
    unpack_u4_bf16_to_f32x8(u1, f1);

    float ssh = 0.0f, ssm = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m[i] = __fmaf_rn(p1, f1[i], p0 * f0[i]);
        ssh = __fmaf_rn(h[i], h[i], ssh);
        ssm = __fmaf_rn(m[i], m[i], ssm);
    }

    ssh = warp_reduce_sum(ssh);
    ssm = warp_reduce_sum(ssm);
    if (lane == 0) {
        sm_warp[0][warp] = ssh;
        sm_warp[1][warp] = ssm;
    }
    __syncthreads();
    if (warp == 0) {
        float th = (lane < NWARPS) ? sm_warp[0][lane] : 0.0f;
        float tm = (lane < NWARPS) ? sm_warp[1][lane] : 0.0f;
        th = warp_reduce_sum(th);
        tm = warp_reduce_sum(tm);
        if (lane == 0) {
            sm_warp[0][0] = rsqrtf(th * (1.0f / (float)H) + eps);
            sm_warp[1][0] = rsqrtf(tm * (1.0f / (float)H) + eps);
        }
    }
    __syncthreads();

    const float inv_h = sm_warp[0][0];
    const float inv_m = sm_warp[1][0];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        h[i] *= inv_h;
        m[i] *= inv_m;
    }
    uint4 * dst = reinterpret_cast<uint4 *>(out_cat + (int64_t)row * (2 * H));
    dst[tid]       = pack_f32x8_to_u4_bf16(h);
    dst[288 + tid] = pack_f32x8_to_u4_bf16(m);
}

__launch_bounds__(288, 4)
__global__ void inkling2_gate_mix_rmsnorm_h2304_v2_kernel(
    const float * __restrict__ hidden,
    const __nv_bfloat16 * __restrict__ n0,
    const __nv_bfloat16 * __restrict__ n1,
    const float * __restrict__ probs,
    const __nv_bfloat16 * __restrict__ forget_gain,
    const float * __restrict__ norm_w,
    __nv_bfloat16 * __restrict__ out,
    const int stream_idx,
    const int num_streams,
    const float eps,
    const int32_t * __restrict__ d_active_m = nullptr
) {
    constexpr int H = 2304;
    constexpr int NWARPS = 9;
    __shared__ float sm_warp[NWARPS];

    const int row = blockIdx.x;
    if (d_active_m != nullptr && row >= d_active_m[0]) return;
    const int tid = threadIdx.x;
    const int64_t row_u4 = (int64_t)row * 288 + tid;

    const float p1 = __ldg(probs + (int64_t)row * num_streams + stream_idx);
    const float p0 = 1.0f - p1;

    const float4 ha = __ldg(reinterpret_cast<const float4 *>(hidden) + (int64_t)row * 576 + 2 * tid);
    const float4 hb = __ldg(reinterpret_cast<const float4 *>(hidden) + (int64_t)row * 576 + 2 * tid + 1);
    const uint4 u0  = __ldg(reinterpret_cast<const uint4 *>(n0) + row_u4);
    const uint4 u1  = __ldg(reinterpret_cast<const uint4 *>(n1) + row_u4);
    const uint4 * fg_u4 = reinterpret_cast<const uint4 *>(forget_gain + (int64_t)row * (2 * H));
    const uint4 uf  = __ldg(fg_u4 + tid);
    const uint4 ug  = __ldg(fg_u4 + 288 + tid);

    const float h[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
    float f0[8], f1[8], ff[8], gg[8];
    unpack_u4_bf16_to_f32x8(u0, f0);
    unpack_u4_bf16_to_f32x8(u1, f1);
    unpack_u4_bf16_to_f32x8(uf, ff);
    unpack_u4_bf16_to_f32x8(ug, gg);

    float mix[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float m = __fmaf_rn(p1, f1[i], p0 * f0[i]);
        const float f = tanhf(ff[i]);
        const float g = tanhf(gg[i]);
        const float v = __fmaf_rn(g, m, (1.0f - f) * h[i]);
        mix[i] = v;
        ss = __fmaf_rn(v, v, ss);
    }

    const float inv = rsqrtf(block_reduce_sum_sm<NWARPS>(ss, sm_warp) * (1.0f / (float)H) + eps);
    const float4 na = __ldg(reinterpret_cast<const float4 *>(norm_w) + 2 * tid);
    const float4 nb = __ldg(reinterpret_cast<const float4 *>(norm_w) + 2 * tid + 1);
    mix[0] *= inv * na.x; mix[1] *= inv * na.y; mix[2] *= inv * na.z; mix[3] *= inv * na.w;
    mix[4] *= inv * nb.x; mix[5] *= inv * nb.y; mix[6] *= inv * nb.z; mix[7] *= inv * nb.w;

    reinterpret_cast<uint4 *>(out)[row_u4] = pack_f32x8_to_u4_bf16(mix);
}

// ===========================================================================
// 5. Bonus 3-Stream Fused Local Cross-Pass Kernels (20 local visits: q, k, v)
// ===========================================================================
__launch_bounds__(288, 4)
__global__ void inkling2_norm_cat_cross_pass_3x_h2304_kernel(
    const float * __restrict__ hidden,
    const __nv_bfloat16 * __restrict__ n0,
    const __nv_bfloat16 * __restrict__ n1,
    const float * __restrict__ probs,
    __nv_bfloat16 * __restrict__ out_q,
    __nv_bfloat16 * __restrict__ out_k,
    __nv_bfloat16 * __restrict__ out_v,
    const int base_stream_idx,
    const int num_streams,
    const float eps,
    const int32_t * __restrict__ d_active_m = nullptr
) {
    constexpr int H = 2304;
    constexpr int NWARPS = 9;
    __shared__ float sm_warp[4][NWARPS];

    const int row = blockIdx.x;
    if (d_active_m != nullptr && row >= d_active_m[0]) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t row_u4 = (int64_t)row * 288 + tid;

    const float * pr = probs + (int64_t)row * num_streams + base_stream_idx;
    const float p1_0 = __ldg(pr + 0), p0_0 = 1.0f - p1_0;
    const float p1_1 = __ldg(pr + 1), p0_1 = 1.0f - p1_1;
    const float p1_2 = __ldg(pr + 2), p0_2 = 1.0f - p1_2;

    const float4 ha = __ldg(reinterpret_cast<const float4 *>(hidden) + (int64_t)row * 576 + 2 * tid);
    const float4 hb = __ldg(reinterpret_cast<const float4 *>(hidden) + (int64_t)row * 576 + 2 * tid + 1);
    const uint4 u0  = __ldg(reinterpret_cast<const uint4 *>(n0) + row_u4);
    const uint4 u1  = __ldg(reinterpret_cast<const uint4 *>(n1) + row_u4);

    float h[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
    float f0[8], f1[8];
    unpack_u4_bf16_to_f32x8(u0, f0);
    unpack_u4_bf16_to_f32x8(u1, f1);

    float ssh = 0.0f, ssm0 = 0.0f, ssm1 = 0.0f, ssm2 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float m0 = __fmaf_rn(p1_0, f1[i], p0_0 * f0[i]);
        const float m1 = __fmaf_rn(p1_1, f1[i], p0_1 * f0[i]);
        const float m2 = __fmaf_rn(p1_2, f1[i], p0_2 * f0[i]);
        ssh  = __fmaf_rn(h[i], h[i], ssh);
        ssm0 = __fmaf_rn(m0, m0, ssm0);
        ssm1 = __fmaf_rn(m1, m1, ssm1);
        ssm2 = __fmaf_rn(m2, m2, ssm2);
    }
    ssh  = warp_reduce_sum(ssh);
    ssm0 = warp_reduce_sum(ssm0);
    ssm1 = warp_reduce_sum(ssm1);
    ssm2 = warp_reduce_sum(ssm2);
    if (lane == 0) {
        sm_warp[0][warp] = ssh;
        sm_warp[1][warp] = ssm0;
        sm_warp[2][warp] = ssm1;
        sm_warp[3][warp] = ssm2;
    }
    __syncthreads();
    if (warp == 0) {
        float t0 = (lane < NWARPS) ? sm_warp[0][lane] : 0.0f;
        float t1 = (lane < NWARPS) ? sm_warp[1][lane] : 0.0f;
        float t2 = (lane < NWARPS) ? sm_warp[2][lane] : 0.0f;
        float t3 = (lane < NWARPS) ? sm_warp[3][lane] : 0.0f;
        t0 = warp_reduce_sum(t0); t1 = warp_reduce_sum(t1);
        t2 = warp_reduce_sum(t2); t3 = warp_reduce_sum(t3);
        if (lane == 0) {
            sm_warp[0][0] = rsqrtf(t0 * (1.0f / (float)H) + eps);
            sm_warp[1][0] = rsqrtf(t1 * (1.0f / (float)H) + eps);
            sm_warp[2][0] = rsqrtf(t2 * (1.0f / (float)H) + eps);
            sm_warp[3][0] = rsqrtf(t3 * (1.0f / (float)H) + eps);
        }
    }
    __syncthreads();

    const float inv_h  = sm_warp[0][0];
    const float inv_m0 = sm_warp[1][0];
    const float inv_m1 = sm_warp[2][0];
    const float inv_m2 = sm_warp[3][0];

#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] *= inv_h;
    const uint4 h_bf16 = pack_f32x8_to_u4_bf16(h);

    float m0[8], m1[8], m2[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m0[i] = __fmaf_rn(p1_0, f1[i], p0_0 * f0[i]) * inv_m0;
        m1[i] = __fmaf_rn(p1_1, f1[i], p0_1 * f0[i]) * inv_m1;
        m2[i] = __fmaf_rn(p1_2, f1[i], p0_2 * f0[i]) * inv_m2;
    }
    uint4 * dq = reinterpret_cast<uint4 *>(out_q + (int64_t)row * (2 * H));
    uint4 * dk = reinterpret_cast<uint4 *>(out_k + (int64_t)row * (2 * H));
    uint4 * dv = reinterpret_cast<uint4 *>(out_v + (int64_t)row * (2 * H));
    dq[tid] = h_bf16; dq[288 + tid] = pack_f32x8_to_u4_bf16(m0);
    dk[tid] = h_bf16; dk[288 + tid] = pack_f32x8_to_u4_bf16(m1);
    dv[tid] = h_bf16; dv[288 + tid] = pack_f32x8_to_u4_bf16(m2);
}

__launch_bounds__(288, 3)
__global__ void inkling2_gate_mix_rmsnorm_3x_h2304_kernel(
    const float * __restrict__ hidden,
    const __nv_bfloat16 * __restrict__ n0,
    const __nv_bfloat16 * __restrict__ n1,
    const float * __restrict__ probs,
    const __nv_bfloat16 * __restrict__ fg_q,
    const __nv_bfloat16 * __restrict__ fg_k,
    const __nv_bfloat16 * __restrict__ fg_v,
    const float * __restrict__ norm_w,
    __nv_bfloat16 * __restrict__ out_q,
    __nv_bfloat16 * __restrict__ out_k,
    __nv_bfloat16 * __restrict__ out_v,
    const int base_stream_idx,
    const int num_streams,
    const float eps,
    const int32_t * __restrict__ d_active_m = nullptr
) {
    constexpr int H = 2304;
    constexpr int NWARPS = 9;
    __shared__ float sm_warp[NWARPS];

    const int row = blockIdx.x;
    if (d_active_m != nullptr && row >= d_active_m[0]) return;
    const int tid = threadIdx.x;
    const int64_t row_u4 = (int64_t)row * 288 + tid;

    const float * pr = probs + (int64_t)row * num_streams + base_stream_idx;
    const float p1_0 = __ldg(pr + 0), p0_0 = 1.0f - p1_0;
    const float p1_1 = __ldg(pr + 1), p0_1 = 1.0f - p1_1;
    const float p1_2 = __ldg(pr + 2), p0_2 = 1.0f - p1_2;

    const float4 ha = __ldg(reinterpret_cast<const float4 *>(hidden) + (int64_t)row * 576 + 2 * tid);
    const float4 hb = __ldg(reinterpret_cast<const float4 *>(hidden) + (int64_t)row * 576 + 2 * tid + 1);
    const uint4 u0  = __ldg(reinterpret_cast<const uint4 *>(n0) + row_u4);
    const uint4 u1  = __ldg(reinterpret_cast<const uint4 *>(n1) + row_u4);
    const float4 na = __ldg(reinterpret_cast<const float4 *>(norm_w) + 2 * tid);
    const float4 nb = __ldg(reinterpret_cast<const float4 *>(norm_w) + 2 * tid + 1);

    const float h[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
    float f0[8], f1[8];
    unpack_u4_bf16_to_f32x8(u0, f0);
    unpack_u4_bf16_to_f32x8(u1, f1);

    auto run_one = [&](float p0, float p1, const __nv_bfloat16 * fg_ptr, __nv_bfloat16 * out_ptr) {
        const uint4 * fg_u4 = reinterpret_cast<const uint4 *>(fg_ptr + (int64_t)row * (2 * H));
        float ff[8], gg[8], mix[8];
        unpack_u4_bf16_to_f32x8(__ldg(fg_u4 + tid), ff);
        unpack_u4_bf16_to_f32x8(__ldg(fg_u4 + 288 + tid), gg);
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float m = __fmaf_rn(p1, f1[i], p0 * f0[i]);
            const float f = tanhf(ff[i]);
            const float g = tanhf(gg[i]);
            const float v = __fmaf_rn(g, m, (1.0f - f) * h[i]);
            mix[i] = v;
            ss = __fmaf_rn(v, v, ss);
        }
        const float inv = rsqrtf(block_reduce_sum_sm<NWARPS>(ss, sm_warp) * (1.0f / (float)H) + eps);
        mix[0] *= inv * na.x; mix[1] *= inv * na.y; mix[2] *= inv * na.z; mix[3] *= inv * na.w;
        mix[4] *= inv * nb.x; mix[5] *= inv * nb.y; mix[6] *= inv * nb.z; mix[7] *= inv * nb.w;
        reinterpret_cast<uint4 *>(out_ptr)[row_u4] = pack_f32x8_to_u4_bf16(mix);
    };

    run_one(p0_0, p1_0, fg_q, out_q);
    run_one(p0_1, p1_1, fg_k, out_k);
    run_one(p0_2, p1_2, fg_v, out_v);
}


// ===========================================================================
// 8. Sector-Aligned float4 Small-T Cross-Pass Probs (T = 1..8, S % 8 == 0)
// ===========================================================================
// Grid: (S / 8,) = 6 CTAs for S=48, Block: 256 threads (128 K-workers x 2 float4 = 32B sector!).
// 100% 32B-sector-aligned float4 LDG.128 on queries_t[H, S], 1 barrier total (vs 16 in small_t!).
template <int MAX_T>
__launch_bounds__(256, 4)
__global__ void inkling2_cross_pass_probs_small_t_fast_kernel(
    const float * __restrict__ diff,       // [T, H]
    const float * __restrict__ queries_t,  // [H, S]
    float * __restrict__ probs,            // [T, S]
    const int T,
    const int H,
    const int S
) {
    constexpr float NEG_LOG2E = -1.4426950408889634f;
    __shared__ float sm_w[8][MAX_T][8];    // <= 8 * 8 * 8 * 4 = 2,048 B

    const int s8_blk = blockIdx.x;         // 0..S/8 - 1 (each CTA owns 8 contiguous S cols = 32B sector)
    const int S4 = S >> 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_worker = tid >> 1;         // 0..127
    const int half_s4  = tid & 1;          // 0 -> cols 0..3, 1 -> cols 4..7 (adjacent lanes form 32B sector!)
    const int s4_col   = s8_blk * 2 + half_s4;

    float4 acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const float4 * qt4 = reinterpret_cast<const float4 *>(queries_t);
#pragma unroll 1
    for (int k = k_worker; k < H; k += 128) {
        const float4 qv = __ldg(qt4 + (int64_t)k * S4 + s4_col);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                const float d = __ldg(diff + (int64_t)t * H + k);
                acc[t].x = __fmaf_rn(d, qv.x, acc[t].x);
                acc[t].y = __fmaf_rn(d, qv.y, acc[t].y);
                acc[t].z = __fmaf_rn(d, qv.z, acc[t].z);
                acc[t].w = __fmaf_rn(d, qv.w, acc[t].w);
            }
        }
    }

    // Reduce 16 even lanes (half_s4=0) and 16 odd lanes (half_s4=1) independently via xor 16,8,4,2!
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
#pragma unroll
            for (int off = 16; off >= 2; off >>= 1) {
                acc[t].x += __shfl_xor_sync(0xFFFFFFFFu, acc[t].x, off, 32);
                acc[t].y += __shfl_xor_sync(0xFFFFFFFFu, acc[t].y, off, 32);
                acc[t].z += __shfl_xor_sync(0xFFFFFFFFu, acc[t].z, off, 32);
                acc[t].w += __shfl_xor_sync(0xFFFFFFFFu, acc[t].w, off, 32);
            }
            if (lane < 2) {
                const int cbase = lane * 4;
                sm_w[warp][t][cbase + 0] = acc[t].x;
                sm_w[warp][t][cbase + 1] = acc[t].y;
                sm_w[warp][t][cbase + 2] = acc[t].z;
                sm_w[warp][t][cbase + 3] = acc[t].w;
            }
        }
    }
    __syncthreads();

    // First T * 8 <= 64 threads reduce the 8 warp partials and write sigmoid in 1 barrier total!
    if (tid < T * 8) {
        const int t = tid >> 3;
        const int c = tid & 7;
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm_w[w][t][c];
        probs[(int64_t)t * S + (s8_blk * 8 + c)] = 1.0f / (1.0f + exp2f(tot * NEG_LOG2E));
    }
}

} // namespace inkling2_sm87

// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// SM87 (ga10b) Producer-Consumer Megakernel Fusions for Inkling-2-Mini:
//   1. fused_sigmoid_gate_quantize_q8_32_kernel:
//      Fuses strided sigmoid head gate + Q8_32 quantization for wo_ud (W%32==0).
//   2. fused_gate_mix_rmsnorm_fwht128_q8_128_h2304_kernel:
//      Fuses cross-pass MessageGate + RMSNorm + FWHT-128 + Q8_128 dual-output
//      (mlp_in BF16 for router + q8_in for PTQ1MoE) in one 576-thread zero-spill pass.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace inkling2_sm87 {

constexpr float INV_SQRT_128 = 0.08838834764831845f;

__host__ __device__ __forceinline__ int odd_pad(int M) {
    return (M & 1) ? M : (M + 1);
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ int warp_reduce_sum_i32(int v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

// ===========================================================================
// 1. Fused Strided Sigmoid Head Gate + Q8_32 Quantizer (wo_ud producer-consumer)
//    Exact layout match with quantize_q8_32_q4_bf16 / quantize_q8_32_v2_bf16:
//      y_q:  uint4[nb32 * cpad * 2]  at byte offset 0
//      y_db: float2[nb32 * cpad]     at byte offset nb32 * cpad * 32 -> {d, -8*d*sum_q}
// ===========================================================================
template <int BLOCKS_PER_CTA>
__launch_bounds__(BLOCKS_PER_CTA * 4, (BLOCKS_PER_CTA <= 8) ? 16 : 8)
__global__ void fused_sigmoid_gate_quantize_q8_32_kernel(
    const __nv_bfloat16 * __restrict__ x,   // [T, W]
    const __nv_bfloat16 * __restrict__ qg,  // [T, 2 * W] (gate in second half [:, W:2*W])
    uint8_t * __restrict__ vy,              // [nb32 * odd_pad(T) * 40]
    const int64_t W,
    const int64_t T
) {
    const int64_t nb32 = W >> 5;
    const int cpad = odd_pad((int)T);
    const int tid_cta = threadIdx.x;
    const int blk_in_cta = tid_cta >> 2;
    const int sub_lane = tid_cta & 3;

    const int64_t sb = (int64_t)blockIdx.x * BLOCKS_PER_CTA + blk_in_cta;
    if (sb >= nb32) return;
    for (int64_t row = blockIdx.y; row < T; row += gridDim.y) {

    const int64_t col_base = sb * 32;
    const uint4 x_u4 = __ldg(reinterpret_cast<const uint4 *>(x + row * W + col_base) + sub_lane);
    const uint4 g_u4 = __ldg(reinterpret_cast<const uint4 *>(qg + row * (2 * W) + W + col_base) + sub_lane);

    const __nv_bfloat162 * xp = reinterpret_cast<const __nv_bfloat162 *>(&x_u4);
    const __nv_bfloat162 * gp = reinterpret_cast<const __nv_bfloat162 *>(&g_u4);

    float f[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 xv = __bfloat1622float2(xp[i]);
        const float2 gv = __bfloat1622float2(gp[i]);
        const float r0 = xv.x / (1.0f + __expf(-gv.x));
        const float r1 = xv.y / (1.0f + __expf(-gv.y));
        f[2 * i + 0] = r0;
        f[2 * i + 1] = r1;
        amax = fmaxf(amax, fmaxf(fabsf(r0), fabsf(r1)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));

    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax == 0.0f) ? 0.0f : (127.0f / amax);

    int q[8];
    int sum_q = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qi = max(-127, min(127, __float2int_rn(f[i] * inv_d)));
        q[i] = qi;
        sum_q += qi;
    }
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1, 4);
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2, 4);

    const uint32_t w0 = ((uint32_t)(uint8_t)(int8_t)q[0])
                      | (((uint32_t)(uint8_t)(int8_t)q[1]) << 8)
                      | (((uint32_t)(uint8_t)(int8_t)q[2]) << 16)
                      | (((uint32_t)(uint8_t)(int8_t)q[3]) << 24);
    const uint32_t w1 = ((uint32_t)(uint8_t)(int8_t)q[4])
                      | (((uint32_t)(uint8_t)(int8_t)q[5]) << 8)
                      | (((uint32_t)(uint8_t)(int8_t)q[6]) << 16)
                      | (((uint32_t)(uint8_t)(int8_t)q[7]) << 24);

    const uint32_t w2 = __shfl_xor_sync(0xFFFFFFFFu, w0, 1, 4);
    const uint32_t w3 = __shfl_xor_sync(0xFFFFFFFFu, w1, 1, 4);

    uint4 * y_q4 = reinterpret_cast<uint4 *>(vy);
    float2 * y_db = reinterpret_cast<float2 *>(vy + (int64_t)nb32 * cpad * 32);
    if ((sub_lane & 1) == 0) {
        y_q4[(sb * cpad + row) * 2 + (sub_lane >> 1)] = make_uint4(w0, w1, w2, w3);
    }
    if (sub_lane == 0) {
        y_db[sb * cpad + row] = make_float2(d, -8.0f * d * (float)sum_q);
    }
    }
}

// ===========================================================================
// 2. Fused Cross-Pass GateMix + RMSNorm + FWHT-128 + Q8_128 (H = 2304)
// ===========================================================================
__device__ __forceinline__ void fwht_128_warp_inplace(
    float & x0, float & x1, float & x2, float & x3, const int lane
) {
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        const bool hi = (lane & h) != 0;
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, x0, h, WARP_SIZE);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, x1, h, WARP_SIZE);
        const float o2 = __shfl_xor_sync(0xFFFFFFFFu, x2, h, WARP_SIZE);
        const float o3 = __shfl_xor_sync(0xFFFFFFFFu, x3, h, WARP_SIZE);
        x0 = hi ? (o0 - x0) : (x0 + o0);
        x1 = hi ? (o1 - x1) : (x1 + o1);
        x2 = hi ? (o2 - x2) : (x2 + o2);
        x3 = hi ? (o3 - x3) : (x3 + o3);
    }
    const float a0 = x0 + x1;
    const float a1 = x0 - x1;
    const float a2 = x2 + x3;
    const float a3 = x2 - x3;
    x0 = a0 + a2;
    x1 = a1 + a3;
    x2 = a0 - a2;
    x3 = a1 - a3;
}

template <bool WRITE_BF16, bool TC_LAYOUT, bool USE_FWHT, bool HAS_SIGNS>
__device__ __forceinline__ void emit_bf16_and_fwht128_q8_128_warp(
    float y0, float y1, float y2, float y3,
    const float * __restrict__ signs,
    __nv_bfloat16 * __restrict__ out_bf16,
    uint8_t * __restrict__ vy,
    const int bpr,
    const int kb,
    const int num_rows,
    const int row,
    const int lane
) {
    const __nv_bfloat16 b0 = __float2bfloat16(y0);
    const __nv_bfloat16 b1 = __float2bfloat16(y1);
    const __nv_bfloat16 b2 = __float2bfloat16(y2);
    const __nv_bfloat16 b3 = __float2bfloat16(y3);
    if constexpr (WRITE_BF16) {
        __nv_bfloat16 * dst = out_bf16 + ((int64_t)row * bpr + kb) * 128;
        dst[  0 + lane] = b0;
        dst[ 32 + lane] = b1;
        dst[ 64 + lane] = b2;
        dst[ 96 + lane] = b3;
    }

    // Round via BF16 so q8_in is 100% bit-identical to unfused mlp_in -> quantize_q8_128_moe!
    float x0 = __bfloat162float(b0);
    float x1 = __bfloat162float(b1);
    float x2 = __bfloat162float(b2);
    float x3 = __bfloat162float(b3);

    if constexpr (USE_FWHT && HAS_SIGNS) {
        const float * sgn = signs + kb * 128;
        x0 *= __ldg(sgn +   0 + lane);
        x1 *= __ldg(sgn +  32 + lane);
        x2 *= __ldg(sgn +  64 + lane);
        x3 *= __ldg(sgn +  96 + lane);
    }
    if constexpr (USE_FWHT) {
        fwht_128_warp_inplace(x0, x1, x2, x3, lane);
    }

    float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    amax = warp_reduce_max(amax);
    const float scale_mul = USE_FWHT ? (INV_SQRT_128 / 127.0f) : (1.0f / 127.0f);
    const float d = amax * scale_mul;
    const float inv_d = (amax == 0.0f) ? 0.0f : (127.0f / amax);
    auto qclamp = [&](float v) -> int {
        return max(-127, min(127, __float2int_rn(v * inv_d)));
    };
    const int q0 = qclamp(x0);
    const int q1 = qclamp(x1);
    const int q2 = qclamp(x2);
    const int q3 = qclamp(x3);
    const int isum = warp_reduce_sum_i32(q0 + q1 + q2 + q3);

    auto pack4 = [](int q) -> uint32_t {
        const uint32_t c0 = (uint32_t)(uint8_t)(int8_t)q;
        const uint32_t c1 = __shfl_down_sync(0xFFFFFFFFu, c0, 1);
        const uint32_t c2 = __shfl_down_sync(0xFFFFFFFFu, c0, 2);
        const uint32_t c3 = __shfl_down_sync(0xFFFFFFFFu, c0, 3);
        return c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
    };
    const uint32_t w0 = pack4(q0);
    const uint32_t w1 = pack4(q1);
    const uint32_t w2 = pack4(q2);
    const uint32_t w3 = pack4(q3);

    const int64_t total_blks = (int64_t)num_rows * bpr;
    if constexpr (TC_LAYOUT) {
        const uint32_t o0 = __shfl_xor_sync(0xFFFFFFFFu, w0, 16);
        const uint32_t o1 = __shfl_xor_sync(0xFFFFFFFFu, w1, 16);
        const uint32_t o2 = __shfl_xor_sync(0xFFFFFFFFu, w2, 16);
        const uint32_t o3 = __shfl_xor_sync(0xFFFFFFFFu, w3, 16);
        if ((lane & 3) == 0 && lane < 16) {
            const int tid4 = lane >> 2;
            uint4 * y_tc = reinterpret_cast<uint4 *>(vy) + ((int64_t)kb * num_rows + row) * 8;
            y_tc[tid4 * 2 + 0] = make_uint4(w0, o0, w1, o1);
            y_tc[tid4 * 2 + 1] = make_uint4(w2, o2, w3, o3);
        }
        if (lane == 0) {
            float2 * y_db = reinterpret_cast<float2 *>(vy + total_blks * 128);
            y_db[(int64_t)kb * num_rows + row] = make_float2(d, -d * (float)isum);
        }
    } else {
        if ((lane & 3) == 0) {
            const int half = lane >> 4;
            const int tid4 = (lane & 15) >> 2;
            uint32_t * y32 = reinterpret_cast<uint32_t *>(vy) + ((int64_t)row * bpr + kb) * 32;
            y32[(0 + half) * 4 + tid4] = w0;
            y32[(2 + half) * 4 + tid4] = w1;
            y32[(4 + half) * 4 + tid4] = w2;
            y32[(6 + half) * 4 + tid4] = w3;
        }
        if (lane == 0) {
            float2 * y_db = reinterpret_cast<float2 *>(vy + total_blks * 128);
            y_db[(int64_t)row * bpr + kb] = make_float2(d, -d * (float)isum);
        }
    }
}

// 3B. Fused Cross-Pass GateMix + RMSNorm + FWHT-128 + Q8_128 (24 cross-pass MLP visits)
template <bool WRITE_BF16, bool TC_LAYOUT, bool USE_FWHT, bool HAS_SIGNS>
__launch_bounds__(576, 2)
__global__ void fused_gate_mix_rmsnorm_fwht128_q8_128_h2304_kernel(
    const float * __restrict__ hidden,
    const __nv_bfloat16 * __restrict__ n0,
    const __nv_bfloat16 * __restrict__ n1,
    const float * __restrict__ probs,
    const __nv_bfloat16 * __restrict__ forget_gain, // [T, 2 * H]
    const float * __restrict__ norm_w,              // [H]
    const float * __restrict__ signs,               // [H] or nullptr
    __nv_bfloat16 * __restrict__ out_bf16,          // [T, H] or nullptr
    uint8_t * __restrict__ out_q8,                  // [T * 18 * 136]
    const int stream_idx,
    const int num_streams,
    const int T,
    const float eps,
    const int32_t * __restrict__ d_active_m = nullptr
) {
    constexpr int H = 2304;
    constexpr int BPR = 18;
    __shared__ float sm_warp[BPR];

    const int row = blockIdx.x;
    if (d_active_m != nullptr && row >= d_active_m[0]) return;
    const int kb = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col0 = kb * 128 + lane;

    const float p1 = __ldg(probs + (int64_t)row * num_streams + stream_idx);
    const float p0 = 1.0f - p1;

    const float * hp = hidden + (int64_t)row * H + col0;
    const __nv_bfloat16 * n0p = n0 + (int64_t)row * H + col0;
    const __nv_bfloat16 * n1p = n1 + (int64_t)row * H + col0;
    const __nv_bfloat16 * fgp = forget_gain + (int64_t)row * (2 * H) + col0;

    float mix[4];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int off = i * 32;
        const float h = __ldg(hp + off);
        const float m = __fmaf_rn(
            p1, __bfloat162float(__ldg(n1p + off)),
            p0 * __bfloat162float(__ldg(n0p + off))
        );
        const float f = tanhf(__bfloat162float(__ldg(fgp + off)));
        const float g = tanhf(__bfloat162float(__ldg(fgp + H + off)));
        const float v = __fmaf_rn(g, m, (1.0f - f) * h);
        mix[i] = v;
        ss = __fmaf_rn(v, v, ss);
    }

    const float inv = rsqrtf(block_reduce_sum_sm<BPR>(ss, sm_warp) * (1.0f / (float)H) + eps);
    const float * np = norm_w + col0;
    const float y0 = mix[0] * inv * __ldg(np +  0);
    const float y1 = mix[1] * inv * __ldg(np + 32);
    const float y2 = mix[2] * inv * __ldg(np + 64);
    const float y3 = mix[3] * inv * __ldg(np + 96);

    emit_bf16_and_fwht128_q8_128_warp<WRITE_BF16, TC_LAYOUT, USE_FWHT, HAS_SIGNS>(
        y0, y1, y2, y3, signs, out_bf16, out_q8, BPR, kb, T, row, lane
    );
}

} // namespace inkling2_sm87

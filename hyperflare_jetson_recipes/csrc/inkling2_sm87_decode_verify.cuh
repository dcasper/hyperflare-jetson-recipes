// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// SM87 (ga10b) Decode, Speculative Verify, Short-Conv, Router & DSpark Kernels:
//   1. inkling2_attn_verify_merge_v2_kernel
//   2. inkling2_router_tc_small_m_kernel (M=8) + inkling2_topk8_router_v2_kernel
//   3. inkling2_sconv_static_v2_kernel, inkling2_sconv_static_pair_v2_kernel,
//      inkling2_sconv_dynamic_v2_kernel, inkling2_sconv_commit_batched_v2_kernel
//   4. inkling2_dspark_mix_features_h2304_v2_kernel

#pragma once

#include "inkling2_sm87_prefill_attn.cuh"

namespace inkling2_sm87 {

// ===========================================================================
// 3. Vectorized Merge Kernel (float4 LDG.128 + uint2 STG.64 + exp2f)
// ===========================================================================
__launch_bounds__(128, 8)
__global__ void inkling2_attn_verify_merge_v2_kernel(
    const float * __restrict__ partial_o,      // [T, H_q, num_splits, 128]
    const float2 * __restrict__ partial_ml,    // [T, H_q, num_splits] (natural-log m)
    const int32_t * __restrict__ cu_seqlens_q, // [B + 1]
    __nv_bfloat16 * __restrict__ out,          // [T, H_q, 128]
    const int T,
    const int B,
    const int H_q,
    const int num_splits
) {
    constexpr float LOG2E = 1.4426950408889634f;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 4 + warp;
    if (idx >= T * H_q) return;

    const int tok = idx / H_q;
    uint2 * dst_u2 = reinterpret_cast<uint2 *>(out + (int64_t)idx * 128);
    if (tok >= cu_seqlens_q[B]) {
        dst_u2[lane] = make_uint2(0u, 0u);
        return;
    }

    const int64_t base = (int64_t)idx * num_splits;
    float m_tot = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        const float2 ml = __ldg(partial_ml + base + s);
        if (ml.y > 0.0f) m_tot = fmaxf(m_tot, ml.x);
    }

    float l_tot = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float2 ml = __ldg(partial_ml + base + s);
        if (ml.y > 0.0f) {
            const float sc = exp2f((ml.x - m_tot) * LOG2E);
            l_tot += ml.y * sc;
            const float4 v = __ldg(reinterpret_cast<const float4 *>(partial_o + (base + s) * 128) + lane);
            a0 = __fmaf_rn(v.x, sc, a0);
            a1 = __fmaf_rn(v.y, sc, a1);
            a2 = __fmaf_rn(v.z, sc, a2);
            a3 = __fmaf_rn(v.w, sc, a3);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    dst_u2[lane] = make_uint2(
        pack_bf16x2_rn(a0 * inv_l, a1 * inv_l),
        pack_bf16x2_rn(a2 * inv_l, a3 * inv_l)
    );
}

// ===========================================================================
// 5. Tensor Core Small-M BF16 Router (M <= 8) + Zero-Spill Top-8 Epilogue
// ===========================================================================
// Grid: (8,) = 1 CTA/SM, 16 experts/CTA (= exact m16 TC tile!), 4 warps K-split (128 threads).
// Zero BF16->FP32 PRMT unpacks: uses mma.m16n8k16 (A = W[16, 16], B = X[8, 16])!
// Fuses top-8? No: 8 CTAs produce [M, 128] logits in ~10us, then tiny 1-CTA topk8 runs in ~3us!
template <int M>
__launch_bounds__(128, 6)
__global__ void inkling2_router_tc_small_m_kernel(
    const __nv_bfloat16 * __restrict__ x,      // [M, H]
    const __nv_bfloat16 * __restrict__ weight, // [128, H] BF16
    float * __restrict__ logits,               // [M, 128]
    const int H
) {
    static_assert(M >= 1 && M <= 8, "M must be 1..8");
    __shared__ float sm_red[4][16][8]; // 2,048 B

    const int e_base = blockIdx.x * 16; // 8 CTAs cover all 128 experts
    const int warp = threadIdx.x >> 5;  // 0..3 K-split warps
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;          // 0..7
    const int tid = lane & 3;           // 0..3

    const int e0 = e_base + gid;
    const int e1 = e0 + 8;
    const __nv_bfloat16 * w0 = weight + (int64_t)e0 * H;
    const __nv_bfloat16 * w1 = weight + (int64_t)e1 * H;
    const bool x_valid = (gid < M);
    const __nv_bfloat16 * xp = x_valid ? (x + (int64_t)gid * H) : nullptr;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    // H = 2304 -> 144 k16 steps -> 36 steps/warp!
    for (int ko = warp * 16; ko < H; ko += 64) {
        const uint32_t a0 = __ldg(reinterpret_cast<const uint32_t *>(w0 + ko + 2 * tid));
        const uint32_t a1 = __ldg(reinterpret_cast<const uint32_t *>(w1 + ko + 2 * tid));
        const uint32_t a2 = __ldg(reinterpret_cast<const uint32_t *>(w0 + ko + 8 + 2 * tid));
        const uint32_t a3 = __ldg(reinterpret_cast<const uint32_t *>(w1 + ko + 8 + 2 * tid));
        const uint32_t b0 = x_valid ? __ldg(reinterpret_cast<const uint32_t *>(xp + ko + 2 * tid)) : 0u;
        const uint32_t b1 = x_valid ? __ldg(reinterpret_cast<const uint32_t *>(xp + ko + 8 + 2 * tid)) : 0u;
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
    }

    // Store warp K-partials: d0=(gid, 2*tid), d1=(gid, 2*tid+1), d2=(gid+8, 2*tid), d3=(gid+8, 2*tid+1)
    sm_red[warp][gid    ][2 * tid + 0] = d0;
    sm_red[warp][gid    ][2 * tid + 1] = d1;
    sm_red[warp][gid + 8][2 * tid + 0] = d2;
    sm_red[warp][gid + 8][2 * tid + 1] = d3;
    __syncthreads();

    // 128 threads write all 16 * 8 = 128 (expert, token) outputs!
    const int le = threadIdx.x >> 3; // 0..15
    const int lm = threadIdx.x & 7;  // 0..7
    if (lm < M) {
        const float sum = sm_red[0][le][lm] + sm_red[1][le][lm] + sm_red[2][le][lm] + sm_red[3][le][lm];
        logits[(int64_t)lm * 128 + (e_base + le)] = sum;
    }
}

// Zero-spill Top-8 sigmoid + bias router (eliminates baseline chosen_id[8]/chosen_s[8] stack spills!).
__launch_bounds__(128, 8)
__global__ void inkling2_topk8_router_v2_kernel(
    const float * __restrict__ logits,     // [T, 128]
    const float * __restrict__ bias,       // [128]
    int32_t * __restrict__ topk_ids,       // [T, 8]
    float * __restrict__ topk_weights,     // [T, 8]
    const int T,
    const float route_scale
) {
    constexpr float NEG_LOG2E = -1.4426950408889634f;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.x * 4 + warp;
    if (tok >= T) return;

    const float * lp = logits + (int64_t)tok * 128;
    float s[4], sb[4];
    int idx[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = i * 32 + lane;
        const float sig = 1.0f / (1.0f + exp2f(__ldg(lp + e) * NEG_LOG2E));
        s[i] = sig;
        sb[i] = sig + __ldg(bias + e);
        idx[i] = e;
    }

    int my_id = 0;
    float my_s = 0.0f;
    float sum_s = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float best_v = -1e30f;
        int best_e = 0;
        float best_s = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (sb[i] > best_v || (sb[i] == best_v && idx[i] < best_e)) {
                best_v = sb[i]; best_e = idx[i]; best_s = s[i];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off, 32);
            const int oe   = __shfl_xor_sync(0xFFFFFFFFu, best_e, off, 32);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off, 32);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov; best_e = oe; best_s = os;
            }
        }
        if (lane == k) { my_id = best_e; my_s = best_s; }
        sum_s += best_s;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (idx[i] == best_e) sb[i] = -1e30f;
        }
    }
    if (lane < 8) {
        const float inv = route_scale / (sum_s + 1e-20f);
        topk_ids[(int64_t)tok * 8 + lane] = my_id;
        topk_weights[(int64_t)tok * 8 + lane] = my_s * inv;
    }
}

// ===========================================================================
// 6. Optimized Causal k=4 Short Convolutions (sconv_static / pair / dynamic / commit)
// ===========================================================================
// Fixes:
//  - float4 LDG.128 on weight[c][0..3] (eliminates 4x strided cache-line overfetch!)
//  - 128 threads/CTA -> 8 CTAs for C=1024 (100% of 8 SMs vs 50% idle in baseline!)
//  - Fused local K+V pair kernel (eliminates 40 launches/step!)
__launch_bounds__(128, 8)
__global__ void inkling2_sconv_static_v2_kernel(
    const __nv_bfloat16 * __restrict__ x,       // [T, C]
    const float * __restrict__ weight,          // [C, 4]
    const __nv_bfloat16 * __restrict__ history, // [state_rows, 3, C]
    const int32_t * __restrict__ state_rows,    // [B]
    const int32_t * __restrict__ starts,        // [B]
    const int32_t * __restrict__ lengths,       // [B]
    const int32_t * __restrict__ cu_seqlens_q,  // [B + 1]
    __nv_bfloat16 * __restrict__ out,           // [T, C]
    const int C,
    const int64_t hist_row_stride,
    const int T,
    const int B
) {
    constexpr float INV_SQRT_5 = 0.4472135954999579f;
    const int c = blockIdx.x * 128 + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C) return;

    const int q_len = lengths[b];
    if (q_len > 0) {
        const int q_start = cu_seqlens_q[b];
        const int pos0 = starts[b];
        const int srow = state_rows[b];

        const float4 w = __ldg(reinterpret_cast<const float4 *>(weight) + c);
        const float w3_p1 = w.w + 1.0f;

        const __nv_bfloat16 * hrow = history + (int64_t)srow * hist_row_stride;
        float v_m3 = (pos0 >= 3) ? __bfloat162float(__ldg(hrow + 0 * C + c)) : 0.0f;
        float v_m2 = (pos0 >= 2) ? __bfloat162float(__ldg(hrow + 1 * C + c)) : 0.0f;
        float v_m1 = (pos0 >= 1) ? __bfloat162float(__ldg(hrow + 2 * C + c)) : 0.0f;

        for (int i = 0; i < q_len; ++i) {
            const float v0 = __bfloat162float(__ldg(x + (int64_t)(q_start + i) * C + c));
            const float sum = __fmaf_rn(w.x, v_m3, __fmaf_rn(w.y, v_m2, __fmaf_rn(w.z, v_m1, w3_p1 * v0)));
            out[(int64_t)(q_start + i) * C + c] = __float2bfloat16(sum * INV_SQRT_5);
            v_m3 = v_m2;
            v_m2 = v_m1;
            v_m1 = v0;
        }
    }
    if (b == 0) {
        const int active_t = cu_seqlens_q[B];
        for (int tok = active_t; tok < T; ++tok) {
            out[(int64_t)tok * C + c] = __float2bfloat16(0.0f);
        }
    }
}

// Fused K+V static sconv pair (grid.z = 2: 0=K, 1=V) -> 16 CTAs on 8 SMs, -40 launches/step!
__launch_bounds__(128, 8)
__global__ void inkling2_sconv_static_pair_v2_kernel(
    const __nv_bfloat16 * __restrict__ x0,
    const float * __restrict__ w0,
    const __nv_bfloat16 * __restrict__ hist0,
    __nv_bfloat16 * __restrict__ out0,
    const __nv_bfloat16 * __restrict__ x1,
    const float * __restrict__ w1,
    const __nv_bfloat16 * __restrict__ hist1,
    __nv_bfloat16 * __restrict__ out1,
    const int32_t * __restrict__ state_rows,
    const int32_t * __restrict__ starts,
    const int32_t * __restrict__ lengths,
    const int32_t * __restrict__ cu_seqlens_q,
    const int C,
    const int64_t hist_row_stride,
    const int T,
    const int B
) {
    constexpr float INV_SQRT_5 = 0.4472135954999579f;
    const int c = blockIdx.x * 128 + threadIdx.x;
    const int b = blockIdx.y;
    const int sel = blockIdx.z;
    if (c >= C) return;

    const __nv_bfloat16 * x = (sel == 0) ? x0 : x1;
    const float * weight    = (sel == 0) ? w0 : w1;
    const __nv_bfloat16 * history = (sel == 0) ? hist0 : hist1;
    __nv_bfloat16 * out     = (sel == 0) ? out0 : out1;

    const int q_len = lengths[b];
    if (q_len > 0) {
        const int q_start = cu_seqlens_q[b];
        const int pos0 = starts[b];
        const int srow = state_rows[b];

        const float4 w = __ldg(reinterpret_cast<const float4 *>(weight) + c);
        const float w3_p1 = w.w + 1.0f;

        const __nv_bfloat16 * hrow = history + (int64_t)srow * hist_row_stride;
        float v_m3 = (pos0 >= 3) ? __bfloat162float(__ldg(hrow + 0 * C + c)) : 0.0f;
        float v_m2 = (pos0 >= 2) ? __bfloat162float(__ldg(hrow + 1 * C + c)) : 0.0f;
        float v_m1 = (pos0 >= 1) ? __bfloat162float(__ldg(hrow + 2 * C + c)) : 0.0f;

        for (int i = 0; i < q_len; ++i) {
            const float v0 = __bfloat162float(__ldg(x + (int64_t)(q_start + i) * C + c));
            const float sum = __fmaf_rn(w.x, v_m3, __fmaf_rn(w.y, v_m2, __fmaf_rn(w.z, v_m1, w3_p1 * v0)));
            out[(int64_t)(q_start + i) * C + c] = __float2bfloat16(sum * INV_SQRT_5);
            v_m3 = v_m2;
            v_m2 = v_m1;
            v_m1 = v0;
        }
    }
    if (b == 0) {
        const int active_t = cu_seqlens_q[B];
        for (int tok = active_t; tok < T; ++tok) {
            out[(int64_t)tok * C + c] = __float2bfloat16(0.0f);
        }
    }
}

__launch_bounds__(128, 8)
__global__ void inkling2_sconv_dynamic_v2_kernel(
    const __nv_bfloat16 * __restrict__ x,
    const float * __restrict__ static_w,
    const __nv_bfloat16 * __restrict__ dynamic_w,
    const __nv_bfloat16 * __restrict__ history,
    const int32_t * __restrict__ state_rows,
    const int32_t * __restrict__ starts,
    const int32_t * __restrict__ lengths,
    const int32_t * __restrict__ cu_seqlens_q,
    __nv_bfloat16 * __restrict__ out,
    const int C,
    const int kv_heads,
    const int head_dim,
    const int64_t hist_row_stride,
    const int T,
    const int B
) {
    constexpr float INV_3 = 0.3333333333333333f;
    const int c = blockIdx.x * 128 + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C) return;

    const int q_len = lengths[b];
    if (q_len > 0) {
        const int q_start = cu_seqlens_q[b];
        const int pos0 = starts[b];
        const int srow = state_rows[b];
        const int kh = c / head_dim;

        const float sw0 = __ldg(static_w + 0 * C + c) + 1.0f;
        const float sw1 = __ldg(static_w + 1 * C + c);
        const float sw2 = __ldg(static_w + 2 * C + c);
        const float sw3 = __ldg(static_w + 3 * C + c);

        const __nv_bfloat16 * hrow = history + (int64_t)srow * hist_row_stride;
        float v_m3 = (pos0 >= 3) ? __bfloat162float(__ldg(hrow + 0 * C + c)) : 0.0f;
        float v_m2 = (pos0 >= 2) ? __bfloat162float(__ldg(hrow + 1 * C + c)) : 0.0f;
        float v_m1 = (pos0 >= 1) ? __bfloat162float(__ldg(hrow + 2 * C + c)) : 0.0f;

        for (int i = 0; i < q_len; ++i) {
            const int tok = q_start + i;
            const float v0 = __bfloat162float(__ldg(x + (int64_t)tok * C + c));
            const uint2 dw_u2 = __ldg(reinterpret_cast<const uint2 *>(dynamic_w + ((int64_t)tok * kv_heads + kh) * 4));
            const float2 dw01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&dw_u2.x));
            const float2 dw23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&dw_u2.y));
            const float sum = __fmaf_rn(sw0 + dw01.x, v0,
                              __fmaf_rn(sw1 + dw01.y, v_m1,
                              __fmaf_rn(sw2 + dw23.x, v_m2, (sw3 + dw23.y) * v_m3)));
            out[(int64_t)tok * C + c] = __float2bfloat16(sum * INV_3);
            v_m3 = v_m2;
            v_m2 = v_m1;
            v_m1 = v0;
        }
    }
    if (b == 0) {
        const int active_t = cu_seqlens_q[B];
        for (int tok = active_t; tok < T; ++tok) {
            out[(int64_t)tok * C + c] = __float2bfloat16(0.0f);
        }
    }
}

// Vectorized uint4 (8 BF16/thread) batched commit across all 48 visits!
__launch_bounds__(128, 8)
__global__ void inkling2_sconv_commit_batched_v2_kernel(
    const __nv_bfloat16 * __restrict__ x_all,
    __nv_bfloat16 * __restrict__ history_pool,
    const int32_t * __restrict__ state_rows,
    const int32_t * __restrict__ starts,
    const int32_t * __restrict__ lengths,
    const int32_t * __restrict__ cu_seqlens_q,
    const int T,
    const int C,
    const int role_idx,
    const int64_t hist_row_stride,
    const int64_t hist_visit_stride,
    const int64_t hist_role_stride
) {
    const int c8 = blockIdx.x * 128 + threadIdx.x;
    const int C8 = C >> 3;
    const int b = blockIdx.y;
    const int v = blockIdx.z;
    if (c8 >= C8) return;

    const int q_len = lengths[b];
    if (q_len <= 0) return;
    const int q_start = cu_seqlens_q[b];
    const int pos0 = starts[b];
    const int srow = state_rows[b];

    const uint4 * x = reinterpret_cast<const uint4 *>(x_all + (int64_t)v * T * C);
    uint4 * hrow = reinterpret_cast<uint4 *>(
        history_pool
        + (int64_t)srow * hist_row_stride
        + (int64_t)v * hist_visit_stride
        + (int64_t)role_idx * hist_role_stride
    );

    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    if (q_len >= 3) {
        hrow[0 * C8 + c8] = __ldg(x + (int64_t)(q_start + q_len - 3) * C8 + c8);
        hrow[1 * C8 + c8] = __ldg(x + (int64_t)(q_start + q_len - 2) * C8 + c8);
        hrow[2 * C8 + c8] = __ldg(x + (int64_t)(q_start + q_len - 1) * C8 + c8);
    } else if (q_len == 2) {
        const uint4 old2 = (pos0 >= 1) ? hrow[2 * C8 + c8] : z;
        hrow[0 * C8 + c8] = old2;
        hrow[1 * C8 + c8] = __ldg(x + (int64_t)(q_start + 0) * C8 + c8);
        hrow[2 * C8 + c8] = __ldg(x + (int64_t)(q_start + 1) * C8 + c8);
    } else {
        const uint4 old1 = (pos0 >= 2) ? hrow[1 * C8 + c8] : z;
        const uint4 old2 = (pos0 >= 1) ? hrow[2 * C8 + c8] : z;
        hrow[0 * C8 + c8] = old1;
        hrow[1 * C8 + c8] = old2;
        hrow[2 * C8 + c8] = __ldg(x + (int64_t)(q_start + 0) * C8 + c8);
    }
}

// ===========================================================================
// 7. Single-Pass uint4/float4 DSpark mix_features (H = 2304, 288t, 0 spills)
// ===========================================================================
__launch_bounds__(288, 4)
__global__ void inkling2_dspark_mix_features_h2304_v2_kernel(
    const __nv_bfloat16 * __restrict__ features, // [T, 4, 2304]
    const float * __restrict__ alpha_row,        // [4]
    const float * __restrict__ norm_w,           // [2304]
    __nv_bfloat16 * __restrict__ out,            // [T, 2304]
    const float eps
) {
    constexpr int H = 2304;
    constexpr int NWARPS = 9;
    __shared__ float sm_warp[NWARPS];

    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const float a0 = alpha_row[0], a1 = alpha_row[1], a2 = alpha_row[2], a3 = alpha_row[3];

    const uint4 * fbase = reinterpret_cast<const uint4 *>(features + (int64_t)tok * 4 * H);
    float f0[8], f1[8], f2[8], f3[8], v[8];
    unpack_u4_bf16_to_f32x8(__ldg(fbase + 0 * 288 + tid), f0);
    unpack_u4_bf16_to_f32x8(__ldg(fbase + 1 * 288 + tid), f1);
    unpack_u4_bf16_to_f32x8(__ldg(fbase + 2 * 288 + tid), f2);
    unpack_u4_bf16_to_f32x8(__ldg(fbase + 3 * 288 + tid), f3);

    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float vi = __fmaf_rn(a0, f0[i], __fmaf_rn(a1, f1[i], __fmaf_rn(a2, f2[i], a3 * f3[i])));
        v[i] = vi;
        ss = __fmaf_rn(vi, vi, ss);
    }

    const float inv = rsqrtf(block_reduce_sum_sm<NWARPS>(ss, sm_warp) * (1.0f / (float)H) + eps);
    const float4 na = __ldg(reinterpret_cast<const float4 *>(norm_w) + 2 * tid);
    const float4 nb = __ldg(reinterpret_cast<const float4 *>(norm_w) + 2 * tid + 1);
    v[0] *= inv * na.x; v[1] *= inv * na.y; v[2] *= inv * na.z; v[3] *= inv * na.w;
    v[4] *= inv * nb.x; v[5] *= inv * nb.y; v[6] *= inv * nb.z; v[7] *= inv * nb.w;
    reinterpret_cast<uint4 *>(out + (int64_t)tok * H)[tid] = pack_f32x8_to_u4_bf16(v);
}

} // namespace inkling2_sm87

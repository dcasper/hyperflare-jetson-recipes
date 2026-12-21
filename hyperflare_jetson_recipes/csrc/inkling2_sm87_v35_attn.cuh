// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// SM87 (ga10b) v3.5 Production Attention Kernels (KEEP winners only, 0 spills):
//   1. inkling2_attn_verify_k4v8_v35_kernel  (VERIFY_MODE=7: KWARPS=8 BK=16 / 2x4 BQ=8, gs=2 ls=2)
//   2. inkling2_attn_prefill_k4v8_v35_kernel (PREFILL_MODE=1: WARPS=8 BK=32 2-stage cp.async, splits=1)

#pragma once

#include "inkling2_sm87_decode_verify.cuh"

namespace inkling2_sm87 {

// ---------------------------------------------------------------------------
// SM87 Low-Level PTX Helpers (ldmatrix.x2, cp.async, named bar.sync)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ldmatrix_m8n8x2(uint32_t R[2], const void * smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(R[0]), "=r"(R[1])
        : "r"(addr)
    );
}

__device__ __forceinline__ void cp_async_cg_16(void * smem_ptr, const void * gmem_ptr, bool pred) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(addr), "l"(gmem_ptr), "r"(src_bytes)
    );
}

__device__ __forceinline__ void cp_async_ca_8(void * smem_ptr, const void * gmem_ptr, bool pred) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = pred ? 8 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
        :: "r"(addr), "l"(gmem_ptr), "r"(src_bytes)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void bar_sync_64(int bar_id) {
    asm volatile("bar.sync %0, 64;\n" :: "r"(bar_id) : "memory");
}

__device__ __forceinline__ int select_eff_splits_v35(
    int k_tot, int num_splits, int local_override, int global_override, bool is_local
) {
    if (num_splits <= 1) return num_splits;
    if (is_local && local_override > 0) {
        return (local_override < num_splits) ? local_override : num_splits;
    }
    if (!is_local && global_override > 0) {
        return (global_override < num_splits) ? global_override : num_splits;
    }
    return num_splits;
}

template <typename KernelT>
static inline void ensure_dyn_smem_v35(KernelT kern, int smem_bytes) {
    if (smem_bytes > 49152) {
        cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    }
}

// ===========================================================================
// 2. v11 Multi-Warp Tensor Core Verify K4V8 Flash-Attention (2 CTAs/SM, 2-stage K+V cp.async, warp_active skip, 0-Spill)
// ===========================================================================
template <int G, int BQ, int QWARPS, int KWARPS, bool ASYNC2 = true, bool TWO_PASS_MERGE = false>
struct VerifyV35SmemLayout {
    static constexpr int BK = 16;
    static constexpr int MAX_R = BQ * G;
    static constexpr bool HALF_ROW = (MAX_R <= 8);
    static constexpr int Q_SMEM_ROWS = HALF_ROW ? 8 : (QWARPS * 16);
    static constexpr int RPB_SMEM_ROWS = (BQ <= 6) ? (BK + 8) : (BK + 16);
    static constexpr int V_STAGES = ASYNC2 ? 2 : 1;
    static constexpr int MERGE_COLS = TWO_PASS_MERGE ? 64 : 128;

    uint4 sm_q[Q_SMEM_ROWS][16];
    uint4 sm_rel[MAX_R][2];
    union {
        struct {
            uint4 kv[KWARPS][BK][16];
            uint4 rpb[KWARPS][RPB_SMEM_ROWS][2];
            struct {
                uint4 k[BK][4];
                uint2 ksf[BK];
            } raw_k[KWARPS];
            uint4 raw_v[V_STAGES][KWARPS][BK][8];
        } loop;
        struct {
            float  o[KWARPS][MAX_R][MERGE_COLS];
            float2 ml[KWARPS][MAX_R];
        } merge;
    } sm;
};

template <int G, int BQ, int QWARPS, int KWARPS, int MIN_BLOCKS, bool ASYNC2 = true, bool TWO_PASS_MERGE = false>
__launch_bounds__(QWARPS * KWARPS * 32, MIN_BLOCKS)
__global__ void inkling2_attn_verify_k4v8_v35_kernel(
    const __nv_bfloat16 * __restrict__ q_in,      // [T, H_q, 128]
    const __nv_bfloat16 * __restrict__ rel_in,    // [T, H_q, 16]
    const __nv_bfloat16 * __restrict__ rpb_rows,  // [rel_extent, 16]
    const __nv_bfloat16 * __restrict__ sinks,     // [T, H_q]
    const uint8_t * __restrict__ k_cache,
    const uint8_t * __restrict__ ksf_cache,
    const uint8_t * __restrict__ v_cache,
    const int32_t * __restrict__ state_rows,      // [B]
    const int32_t * __restrict__ starts,          // [B]
    const int32_t * __restrict__ lengths,         // [B]
    const int32_t * __restrict__ cu_seqlens_q,    // [B + 1]
    const int32_t * __restrict__ page_table,      // [B, max_pages]
    float * __restrict__ partial_o,               // [T, H_q, num_splits, 128]
    float2 * __restrict__ partial_ml,             // [T, H_q, num_splits]
    const int H_q,
    const int H_kv,
    const int max_pages,
    const int ring_len,
    const int64_t k_row_stride,
    const int64_t ksf_row_stride,
    const int64_t v_row_stride,
    const int64_t sink_stride,
    const int window_size,
    const int rel_extent,
    const int num_splits,
    const int local_splits_ovr,
    const int global_splits_ovr,
    const float qk_scale
) {
    static_assert(KWARPS > 1, "VERIFY_MODE=7 requires KWARPS > 1");
    using SmemT = VerifyV35SmemLayout<G, BQ, QWARPS, KWARPS, ASYNC2, TWO_PASS_MERGE>;
    constexpr int BK = 16;
    constexpr int NT = BK / 8;
    constexpr int MAX_R = BQ * G;
    constexpr bool HALF_ROW = (MAX_R <= 8);
    constexpr int Q_SMEM_ROWS = SmemT::Q_SMEM_ROWS;
    constexpr int RPB_SMEM_ROWS = SmemT::RPB_SMEM_ROWS;
    constexpr int TOTAL_WARPS = QWARPS * KWARPS;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    const float qk_scale_log2e = qk_scale * LOG2E;

    extern __shared__ uint4 smem_storage[];
    SmemT & s = *reinterpret_cast<SmemT *>(smem_storage);

    const int q_tile = blockIdx.x;
    const int kh = blockIdx.y;
    const int b = (int)blockIdx.z / num_splits;
    const int split = (int)blockIdx.z - b * num_splits;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kw = (QWARPS == 1) ? warp_id : (warp_id >> 1);
    const int qw = (QWARPS == 1) ? 0 : (warp_id & 1);

    const int q_len = lengths[b];
    if (q_tile * BQ >= q_len) return;

    const int q_base = cu_seqlens_q[b];
    const int pos_start = starts[b];

    const int ql_min_cta = q_tile * BQ;
    const int ql_max_cta = min(q_len - 1, q_tile * BQ + BQ - 1);
    const int pos_q_min_cta = pos_start + ql_min_cta;
    const int pos_q_max_cta = pos_start + ql_max_cta;

    const int k_min_all = (window_size > 0) ? max(0, pos_q_min_cta - window_size + 1) : 0;
    const int k_max_all = pos_q_max_cta + 1;
    const int k_tot = max(0, k_max_all - k_min_all);
    const bool is_local = (ring_len > 0 || window_size > 0);
    const int eff_splits = select_eff_splits_v35(k_tot, num_splits, local_splits_ovr, global_splits_ovr, is_local);

    const int r0 = qw * 16 + (lane >> 2);
    const int ql0_init = q_tile * BQ + (r0 / G);
    const bool v0 = (r0 < MAX_R) && (ql0_init < q_len);
    const bool v1 = (!HALF_ROW) && ((r0 + 8) < MAX_R) && ((q_tile * BQ + ((r0 + 8) / G)) < q_len);
    // Auto-TailSkip warp-uniform early exit: skips all 35 MMAs + RPB + softmax for idle qw=1 when q_len <= 5,
    // and skips dead v1 half whenever all lanes in the warp have v1 == false (e.g. qw=1 at q_len == 6).
    const bool warp_active = (__any_sync(0xFFFFFFFFu, v0 || v1) != 0);
    const bool warp_has_v1 = (!HALF_ROW) && (__any_sync(0xFFFFFFFFu, v1) != 0);

    if (split >= eff_splits) {
        if (kw == 0 && (lane & 3) == 0) {
            if (v0) partial_ml[((int64_t)(q_base + ql0_init) * H_q + (kh * G + (r0 % G))) * num_splits + split] = make_float2(-1e30f, 0.0f);
            if constexpr (!HALF_ROW) {
                if (v1) {
                    const int r1 = r0 + 8;
                    partial_ml[((int64_t)(q_base + q_tile * BQ + (r1 / G)) * H_q + (kh * G + (r1 % G))) * num_splits + split] = make_float2(-1e30f, 0.0f);
                }
            }
        }
        return;
    }

    const int total_tiles = (k_tot + BK - 1) / BK;
    const int tiles_per_split = (total_tiles + eff_splits - 1) / eff_splits;
    const int s_start = k_min_all + split * tiles_per_split * BK;
    const int s_end = min(k_max_all, s_start + tiles_per_split * BK);

    if (s_start >= s_end && split > 0) {
        if (kw == 0 && (lane & 3) == 0) {
            if (v0) partial_ml[((int64_t)(q_base + ql0_init) * H_q + (kh * G + (r0 % G))) * num_splits + split] = make_float2(-1e30f, 0.0f);
            if constexpr (!HALF_ROW) {
                if (v1) {
                    const int r1 = r0 + 8;
                    partial_ml[((int64_t)(q_base + q_tile * BQ + (r1 / G)) * H_q + (kh * G + (r1 % G))) * num_splits + split] = make_float2(-1e30f, 0.0f);
                }
            }
        }
        return;
    }

    // Cooperatively load sm_q & sm_rel ONCE across all warps in the CTA
    for (int idx = threadIdx.x; idx < Q_SMEM_ROWS * 16; idx += TOTAL_WARPS * 32) {
        const int r = idx >> 4;
        const int c = idx & 15;
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (r < MAX_R) {
            const int ql = q_tile * BQ + (r / G);
            if (ql < q_len) {
                const __nv_bfloat16 * qp = q_in + ((int64_t)(q_base + ql) * H_q + (kh * G + (r % G))) * 128;
                qv = bf16x8_to_f16x8(__ldg(reinterpret_cast<const uint4 *>(qp) + c));
            }
        }
        s.sm_q[r][c ^ (r & 7)] = qv;
    }
    for (int idx = threadIdx.x; idx < MAX_R * 2; idx += TOTAL_WARPS * 32) {
        const int r = idx >> 1;
        const int half_c = idx & 1;
        const int ql = q_tile * BQ + (r / G);
        s.sm_rel[r][half_c] = (ql < q_len)
            ? __ldg(reinterpret_cast<const uint4 *>(rel_in + ((int64_t)(q_base + ql) * H_q + (kh * G + (r % G))) * REL_RANK) + half_c)
            : make_uint4(0, 0, 0, 0);
    }
    if constexpr (TOTAL_WARPS > 1) __syncthreads();
    else __syncwarp();

    // Pack RPB shift + v0/v1 flags into 1 single register!
    const int r_warp_last = min(q_len * G - 1, q_tile * BQ * G + qw * 16 + 15);
    const int ql_max_warp = max(ql_min_cta, r_warp_last / G);
    const int ql1_init = q_tile * BQ + ((r0 + 8) / G);
    const uint32_t sr_packed =
        static_cast<uint32_t>(v0 ? (ql_max_warp - ql0_init) : 0) |
        (static_cast<uint32_t>(v1 ? (ql_max_warp - ql1_init) : 0) << 4) |
        (static_cast<uint32_t>(max(0, ql_max_cta - ql_max_warp)) << 8) |
        (v0 ? (1u << 16) : 0u) |
        (v1 ? (1u << 17) : 0u);

    const bool has_sink = (split == 0 && kw == 0);
    float m0 = (v0 && has_sink) ? (__bfloat162float(sinks[(int64_t)(q_base + ql0_init) * sink_stride + (kh * G + (r0 % G))]) * LOG2E) : -1e30f;
    float l0 = (v0 && has_sink) ? 1.0f : 0.0f;
    float m1 = (!HALF_ROW && v1 && has_sink) ? (__bfloat162float(sinks[(int64_t)(q_base + ql1_init) * sink_stride + (kh * G + ((r0 + 8) % G))]) * LOG2E) : -1e30f;
    float l1 = (!HALF_ROW && v1 && has_sink) ? 1.0f : 0.0f;

    float2 o_acc0[16];
    float2 o_acc1[HALF_ROW ? 1 : 16];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
        o_acc0[nb] = make_float2(0.0f, 0.0f);
        if constexpr (!HALF_ROW) o_acc1[nb] = make_float2(0.0f, 0.0f);
    }

    const int kb_step = KWARPS * BK;
    const int kb_init = s_start + kw * BK;
    int inner_kb = (ring_len > 0 && kb_init < s_end) ? (kb_init % ring_len) : 0;

    auto sync_kw = [&]() {
        if constexpr (QWARPS > 1) bar_sync_64(kw + 1);
        else __syncwarp();
    };

    constexpr int PAIR_THR = QWARPS * 32;
    constexpr int TOK_PER_QW = BK / QWARPS;

    auto issue_kv_async = [&](int v_st, int kb_t, int inner_t) {
        const int pair_tid = qw * 32 + lane;
        const int32_t * pt = page_table + (int64_t)b * max_pages;
        const bool same_page = (ring_len == 0) && (((kb_t & (PAGE_TOKENS - 1)) + BK) <= PAGE_TOKENS);
        const int64_t uni_outer = (ring_len > 0) ? (int64_t)state_rows[b] : (same_page ? (int64_t)__ldg(pt + (kb_t >> 7)) : 0);
        const int pg_inner0 = kb_t & (PAGE_TOKENS - 1);
#pragma unroll 1
        for (int idx = pair_tid; idx < BK * 4; idx += PAIR_THR) {
            const int ki = idx >> 2;
            const int c4 = idx & 3;
            const int p = kb_t + ki;
            const bool valid = (p < s_end);
            const uint8_t * gptr = k_cache;
            if (valid) {
                int64_t outer_idx = uni_outer;
                int ip;
                if (ring_len > 0) { ip = inner_t + ki; if (ip >= ring_len) ip -= ring_len; }
                else if (same_page) { ip = pg_inner0 + ki; }
                else { outer_idx = (int64_t)__ldg(pt + (p >> 7)); ip = p & (PAGE_TOKENS - 1); }
                gptr = k_cache + outer_idx * k_row_stride + ((int64_t)ip * H_kv + kh) * 64 + c4 * 16;
            }
            cp_async_cg_16(&s.sm.loop.raw_k[kw].k[ki][c4], gptr, valid);
        }
        if (pair_tid < BK) {
            const int ki = pair_tid;
            const int p = kb_t + ki;
            const bool valid = (p < s_end);
            const uint8_t * gptr = ksf_cache;
            if (valid) {
                int64_t outer_idx = uni_outer;
                int ip;
                if (ring_len > 0) { ip = inner_t + ki; if (ip >= ring_len) ip -= ring_len; }
                else if (same_page) { ip = pg_inner0 + ki; }
                else { outer_idx = (int64_t)__ldg(pt + (p >> 7)); ip = p & (PAGE_TOKENS - 1); }
                gptr = ksf_cache + outer_idx * ksf_row_stride + ((int64_t)ip * H_kv + kh) * 8;
            }
            cp_async_ca_8(&s.sm.loop.raw_k[kw].ksf[ki], gptr, valid);
        }
#pragma unroll 1
        for (int idx = pair_tid; idx < BK * 8; idx += PAIR_THR) {
            const int ki = idx >> 3;
            const int c8 = idx & 7;
            const int p = kb_t + ki;
            const bool valid = (p < s_end);
            const uint8_t * gptr = v_cache;
            if (valid) {
                int64_t outer_idx = uni_outer;
                int ip;
                if (ring_len > 0) { ip = inner_t + ki; if (ip >= ring_len) ip -= ring_len; }
                else if (same_page) { ip = pg_inner0 + ki; }
                else { outer_idx = (int64_t)__ldg(pt + (p >> 7)); ip = p & (PAGE_TOKENS - 1); }
                gptr = v_cache + outer_idx * v_row_stride + ((int64_t)ip * H_kv + kh) * 128 + c8 * 16;
            }
            cp_async_cg_16(&s.sm.loop.raw_v[v_st][kw][ki][c8], gptr, valid);
        }
        cp_async_commit();
    };

    int v_stage = 0;
    if (kb_init < s_end) {
        issue_kv_async(0, kb_init, inner_kb);
        cp_async_wait<0>();
        sync_kw();
    }

    for (int kb = kb_init; kb < s_end; kb += kb_step) {
        const int kb_next = kb + kb_step;
        const bool has_next = (kb_next < s_end);
        int next_inner = inner_kb;
        if (ring_len > 0 && has_next) {
            next_inner += kb_step;
            while (next_inner >= ring_len) next_inner -= ring_len;
        }
        const int next_v_stage = ASYNC2 ? (v_stage ^ 1) : 0;

        const int ld_sub = lane >> 4;
        const int ld_w   = lane & 15;
        const int ld_sf_shift = ((ld_w >> 1) & 3) * 8;

        // Stage 1: Load/dequant K -> s.sm.loop.kv[kw]
#pragma unroll 1
        for (int dt = 0; dt < TOK_PER_QW; dt += 2) {
            const int ki = qw * TOK_PER_QW + dt + ld_sub;
            const uint32_t k_packed = reinterpret_cast<const uint32_t *>(&s.sm.loop.raw_k[kw].k[ki][0])[ld_w];
            const uint2 ksf2 = s.sm.loop.raw_k[kw].ksf[ki];
            const uint32_t sf_u32 = (ld_w < 8) ? ksf2.x : ksf2.y;
            const uint8_t  sf_byte = static_cast<uint8_t>((sf_u32 >> ld_sf_shift) & 0xFFu);
            s.sm.loop.kv[kw][ki][ld_w ^ (ki & 7)] = k4x8_scaled_to_f16x8(k_packed, e4m3_sf_to_half2(sf_byte));
        }

        const int d_hi_cta = pos_q_max_cta - kb;
        const bool tile_has_rpb = ((pos_q_min_cta - (kb + BK - 1)) < rel_extent) && (d_hi_cta >= 0);
        if (tile_has_rpb) {
            constexpr int N_RPB = (BQ + BK + 7 < RPB_SMEM_ROWS) ? (BQ + BK + 7) : RPB_SMEM_ROWS;
            for (int idx = qw * 32 + lane; idx < N_RPB * 2; idx += PAIR_THR) {
                const int u = idx >> 1;
                const int half_c = idx & 1;
                const int d = d_hi_cta - u;
                s.sm.loop.rpb[kw][u][half_c] = (d >= 0 && d < rel_extent)
                    ? __ldg(reinterpret_cast<const uint4 *>(rpb_rows + (int64_t)d * REL_RANK) + half_c)
                    : make_uint4(0, 0, 0, 0);
            }
        }
        sync_kw();

        // v11 ASYNC2: raw_k is now free and V(t) lives in raw_v[v_stage], so prefetch K(t+1)+V(t+1)
        // across ALL of Q@K^T + RPB + Softmax + P@V!
        if constexpr (ASYNC2) {
            if (has_next) issue_kv_async(next_v_stage, kb_next, next_inner);
        }

        uint32_t pa0_0 = 0u, pa1_0 = 0u, pa2_0 = 0u, pa3_0 = 0u;
        if (warp_active) {
            // Stage 2: S = Q @ K^T
            float s0[NT], s1[NT], s2[NT], s3[NT];
#pragma unroll
            for (int j = 0; j < NT; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; s2[j] = 0.0f; s3[j] = 0.0f; }
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa0, qa1, qa2, qa3;
                if constexpr (HALF_ROW) {
                    uint32_t qr[2];
                    const int qr_i = lane & 7;
                    const int qc = 2 * ks + ((lane >> 3) & 1);
                    ldmatrix_m8n8x2(qr, &s.sm_q[qr_i][qc ^ (qr_i & 7)]);
                    qa0 = qr[0]; qa1 = 0u; qa2 = qr[1]; qa3 = 0u;
                } else {
                    uint32_t qr[4];
                    const int qr_i = qw * 16 + (lane & 15);
                    const int qc = 2 * ks + (lane >> 4);
                    ldmatrix_m8n8x4(qr, &s.sm_q[qr_i][qc ^ (qr_i & 7)]);
                    qa0 = qr[0]; qa1 = qr[1]; qa2 = qr[2]; qa3 = qr[3];
                }
                uint32_t kb0[4];
                {
                    const int kr = ((lane & 16) >> 1) + (lane & 7);
                    const int kc = 2 * ks + ((lane & 8) >> 3);
                    ldmatrix_m8n8x4(kb0, &s.sm.loop.kv[kw][kr][kc ^ (kr & 7)]);
                }
                if constexpr (HALF_ROW) {
                    float d2_0, d3_0, d2_1, d3_1;
                    mma_m16n8k16_f16(s0[0], s1[0], d2_0, d3_0, qa0, qa1, qa2, qa3, kb0[0], kb0[1], s0[0], s1[0], 0.0f, 0.0f);
                    mma_m16n8k16_f16(s0[1], s1[1], d2_1, d3_1, qa0, qa1, qa2, qa3, kb0[2], kb0[3], s0[1], s1[1], 0.0f, 0.0f);
                } else {
                    mma_m16n8k16_f16(s0[0], s1[0], s2[0], s3[0], qa0, qa1, qa2, qa3, kb0[0], kb0[1], s0[0], s1[0], s2[0], s3[0]);
                    mma_m16n8k16_f16(s0[1], s1[1], s2[1], s3[1], qa0, qa1, qa2, qa3, kb0[2], kb0[3], s0[1], s1[1], s2[1], s3[1]);
                }
            }

#pragma unroll
            for (int j = 0; j < NT; ++j) {
                s0[j] *= qk_scale_log2e;
                s1[j] *= qk_scale_log2e;
                if constexpr (!HALF_ROW) { s2[j] *= qk_scale_log2e; s3[j] *= qk_scale_log2e; }
            }

            const int gid = lane >> 2;
            const int tid = lane & 3;
            const bool lv0 = (sr_packed >> 16) & 1u;
            const bool lv1 = (!HALF_ROW) && ((sr_packed >> 17) & 1u);

            // Stage 3: Toeplitz-Shift TC RPB
            if (tile_has_rpb) {
                const int lr0 = qw * 16 + gid;
                const __nv_bfloat16 * rp0_sm = reinterpret_cast<const __nv_bfloat16 *>(&s.sm_rel[min(lr0, MAX_R - 1)][0]);
                const uint32_t ra0 = lv0 ? *reinterpret_cast<const uint32_t *>(rp0_sm + 2 * tid) : 0u;
                const uint32_t ra2 = lv0 ? *reinterpret_cast<const uint32_t *>(rp0_sm + 8 + 2 * tid) : 0u;
                uint32_t ra1 = 0u, ra3 = 0u;
                if constexpr (!HALF_ROW) {
                    const __nv_bfloat16 * rp1_sm = reinterpret_cast<const __nv_bfloat16 *>(&s.sm_rel[min(lr0 + 8, MAX_R - 1)][0]);
                    ra1 = lv1 ? *reinterpret_cast<const uint32_t *>(rp1_sm + 2 * tid) : 0u;
                    ra3 = lv1 ? *reinterpret_cast<const uint32_t *>(rp1_sm + 8 + 2 * tid) : 0u;
                }
                const int s_r0 = static_cast<int>(sr_packed & 0xFu);
                const int s_r1 = static_cast<int>((sr_packed >> 4) & 0xFu);
                const int warp_rpb_off = static_cast<int>((sr_packed >> 8) & 0xFFu);
                const int hs0 = s_r0 >> 1, odd0 = s_r0 & 1;
                const int hs1 = s_r1 >> 1, odd1 = s_r1 & 1;
                const int shfl0_e = (gid << 2) | ((tid + hs0) & 3);
                const int shfl0_o = (gid << 2) | ((tid + hs0 + odd0) & 3);
                const int shfl1_e = (gid << 2) | ((tid + hs1) & 3);
                const int shfl1_o = (gid << 2) | ((tid + hs1 + odd1) & 3);
                const bool wrap0_e = (tid + hs0) >= 4;
                const bool wrap0_o = (tid + hs0 + odd0) >= 4;
                const bool wrap1_e = (tid + hs1) >= 4;
                const bool wrap1_o = (tid + hs1 + odd1) >= 4;
#pragma unroll
                for (int t = 0; t < NT + 1; ++t) {
                    const int rpb_r = warp_rpb_off + 8 * t + gid;
                    const __nv_bfloat16 * rowp = reinterpret_cast<const __nv_bfloat16 *>(&s.sm.loop.rpb[kw][rpb_r][0]);
                    const uint32_t rb0 = *reinterpret_cast<const uint32_t *>(rowp + 2 * tid);
                    const uint32_t rb1 = *reinterpret_cast<const uint32_t *>(rowp + 8 + 2 * tid);
                    float r0_v, r1_v, r2_v, r3_v;
                    mma_m16n8k16_bf16(r0_v, r1_v, r2_v, r3_v, ra0, ra1, ra2, ra3, rb0, rb1, 0.0f, 0.0f, 0.0f, 0.0f);
                    const float e0_v = __shfl_sync(0xFFFFFFFFu, odd0 ? r1_v : r0_v, shfl0_e);
                    const float o0_v = __shfl_sync(0xFFFFFFFFu, odd0 ? r0_v : r1_v, shfl0_o);
                    if (t < NT) {
                        if (!wrap0_e) s0[t] = __fmaf_rn(e0_v, LOG2E, s0[t]);
                        if (!wrap0_o) s1[t] = __fmaf_rn(o0_v, LOG2E, s1[t]);
                    }
                    if (t > 0) {
                        if (wrap0_e) s0[t - 1] = __fmaf_rn(e0_v, LOG2E, s0[t - 1]);
                        if (wrap0_o) s1[t - 1] = __fmaf_rn(o0_v, LOG2E, s1[t - 1]);
                    }
                    if constexpr (!HALF_ROW) {
                        if (warp_has_v1) {
                            const float e1_v = __shfl_sync(0xFFFFFFFFu, odd1 ? r3_v : r2_v, shfl1_e);
                            const float o1_v = __shfl_sync(0xFFFFFFFFu, odd1 ? r2_v : r3_v, shfl1_o);
                            if (t < NT) {
                                if (!wrap1_e) s2[t] = __fmaf_rn(e1_v, LOG2E, s2[t]);
                                if (!wrap1_o) s3[t] = __fmaf_rn(o1_v, LOG2E, s3[t]);
                            }
                            if (t > 0) {
                                if (wrap1_e) s2[t - 1] = __fmaf_rn(e1_v, LOG2E, s2[t - 1]);
                                if (wrap1_o) s3[t - 1] = __fmaf_rn(o1_v, LOG2E, s3[t - 1]);
                            }
                        }
                    }
                }
            }

            // Stage 4: Mask + in-place online softmax (0 p0..p3 temp arrays!)
            const bool tile_full_valid =
                (pos_q_min_cta >= kb + BK - 1) &&
                (kb + BK <= s_end) &&
                (window_size == 0 || (pos_q_max_cta - kb) < window_size);
            if (!tile_full_valid) {
                const int lr0 = qw * 16 + gid;
                const int pq0 = pos_start + q_tile * BQ + (lr0 / G);
                const int pq1 = pos_start + q_tile * BQ + ((lr0 + 8) / G);
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int pe = kb + 8 * j + 2 * tid;
                    const int po = pe + 1;
                    const int de0 = pq0 - pe, do0 = pq0 - po;
                    if (!lv0 || pe >= s_end || de0 < 0 || (window_size > 0 && de0 >= window_size)) s0[j] = -1e30f;
                    if (!lv0 || po >= s_end || do0 < 0 || (window_size > 0 && do0 >= window_size)) s1[j] = -1e30f;
                    if constexpr (!HALF_ROW) {
                        if (warp_has_v1) {
                            const int de1 = pq1 - pe, do1 = pq1 - po;
                            if (!lv1 || pe >= s_end || de1 < 0 || (window_size > 0 && de1 >= window_size)) s2[j] = -1e30f;
                            if (!lv1 || po >= s_end || do1 < 0 || (window_size > 0 && do1 >= window_size)) s3[j] = -1e30f;
                        }
                    }
                }
            } else {
                if (!lv0) {
#pragma unroll
                    for (int j = 0; j < NT; ++j) { s0[j] = -1e30f; s1[j] = -1e30f; }
                }
                if constexpr (!HALF_ROW) {
                    if (warp_has_v1 && !lv1) {
#pragma unroll
                        for (int j = 0; j < NT; ++j) { s2[j] = -1e30f; s3[j] = -1e30f; }
                    }
                }
            }

            float rm0 = fmaxf(s0[0], s1[0]);
#pragma unroll
            for (int j = 1; j < NT; ++j) rm0 = fmaxf(rm0, fmaxf(s0[j], s1[j]));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1, 4));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2, 4));
            const float nm0 = fmaxf(m0, rm0);

            float lb0 = 0.0f;
            const bool act0 = lv0 && (nm0 > -1e20f);
            if (act0) {
                if (nm0 > m0) {
                    const float alpha0 = (m0 > -1e20f) ? exp2f(m0 - nm0) : 0.0f;
                    l0 *= alpha0;
#pragma unroll
                    for (int nb = 0; nb < 16; ++nb) { o_acc0[nb].x *= alpha0; o_acc0[nb].y *= alpha0; }
                    m0 = nm0;
                }
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    s0[j] = exp2f(s0[j] - m0);
                    s1[j] = exp2f(s1[j] - m0);
                    lb0 += s0[j] + s1[j];
                }
            } else {
#pragma unroll
                for (int j = 0; j < NT; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
            }
            lb0 += __shfl_xor_sync(0xFFFFFFFFu, lb0, 1, 4);
            lb0 += __shfl_xor_sync(0xFFFFFFFFu, lb0, 2, 4);
            if (act0) l0 += lb0;

            pa0_0 = pack_f16x2_rn(s0[0], s1[0]);
            pa2_0 = pack_f16x2_rn(s0[1], s1[1]);

            if constexpr (!HALF_ROW) {
                if (warp_has_v1) {
                    float rm1 = fmaxf(s2[0], s3[0]);
#pragma unroll
                    for (int j = 1; j < NT; ++j) rm1 = fmaxf(rm1, fmaxf(s2[j], s3[j]));
                    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1, 4));
                    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2, 4));
                    const float nm1 = fmaxf(m1, rm1);

                    float lb1 = 0.0f;
                    const bool act1 = lv1 && (nm1 > -1e20f);
                    if (act1) {
                        if (nm1 > m1) {
                            const float alpha1 = (m1 > -1e20f) ? exp2f(m1 - nm1) : 0.0f;
                            l1 *= alpha1;
#pragma unroll
                            for (int nb = 0; nb < 16; ++nb) { o_acc1[nb].x *= alpha1; o_acc1[nb].y *= alpha1; }
                            m1 = nm1;
                        }
#pragma unroll
                        for (int j = 0; j < NT; ++j) {
                            s2[j] = (s2[j] > -1e20f) ? exp2f(s2[j] - m1) : 0.0f;
                            s3[j] = (s3[j] > -1e20f) ? exp2f(s3[j] - m1) : 0.0f;
                            lb1 += s2[j] + s3[j];
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < NT; ++j) { s2[j] = 0.0f; s3[j] = 0.0f; }
                    }
                    lb1 += __shfl_xor_sync(0xFFFFFFFFu, lb1, 1, 4);
                    lb1 += __shfl_xor_sync(0xFFFFFFFFu, lb1, 2, 4);
                    if (act1) l1 += lb1;
                    pa1_0 = pack_f16x2_rn(s2[0], s3[0]);
                    pa3_0 = pack_f16x2_rn(s2[1], s3[1]);
                }
            }
        }

        // Stage 5: Dequant V(t) -> s.sm.loop.kv[kw], run P@V while K(t+1)+V(t+1) finish streaming
        sync_kw();
#pragma unroll 1
        for (int dt = 0; dt < TOK_PER_QW; dt += 2) {
            const int ki = qw * TOK_PER_QW + dt + ld_sub;
            const uint2 v_packed = reinterpret_cast<const uint2 *>(&s.sm.loop.raw_v[v_stage][kw][ki][0])[ld_w];
            s.sm.loop.kv[kw][ki][ld_w ^ (ki & 7)] = e4m3x8_to_f16x8(v_packed);
        }
        sync_kw();

        if constexpr (!ASYNC2) {
            if (has_next) issue_kv_async(0, kb_next, next_inner);
        }

        if (warp_active) {
#pragma unroll
            for (int nc = 0; nc < 8; ++nc) {
                uint32_t vb0[4];
                const int vr = lane & 15;
                const int vc = 2 * nc + (lane >> 4);
                ldmatrix_m8n8x4_trans(vb0, &s.sm.loop.kv[kw][vr][vc ^ (vr & 7)]);
                if constexpr (HALF_ROW) {
                    float d2_0, d3_0, d2_1, d3_1;
                    mma_m16n8k16_f16(
                        o_acc0[2 * nc + 0].x, o_acc0[2 * nc + 0].y, d2_0, d3_0,
                        pa0_0, 0u, pa2_0, 0u, vb0[0], vb0[1],
                        o_acc0[2 * nc + 0].x, o_acc0[2 * nc + 0].y, 0.0f, 0.0f
                    );
                    mma_m16n8k16_f16(
                        o_acc0[2 * nc + 1].x, o_acc0[2 * nc + 1].y, d2_1, d3_1,
                        pa0_0, 0u, pa2_0, 0u, vb0[2], vb0[3],
                        o_acc0[2 * nc + 1].x, o_acc0[2 * nc + 1].y, 0.0f, 0.0f
                    );
                } else {
                    mma_m16n8k16_f16(
                        o_acc0[2 * nc + 0].x, o_acc0[2 * nc + 0].y, o_acc1[2 * nc + 0].x, o_acc1[2 * nc + 0].y,
                        pa0_0, pa1_0, pa2_0, pa3_0, vb0[0], vb0[1],
                        o_acc0[2 * nc + 0].x, o_acc0[2 * nc + 0].y, o_acc1[2 * nc + 0].x, o_acc1[2 * nc + 0].y
                    );
                    mma_m16n8k16_f16(
                        o_acc0[2 * nc + 1].x, o_acc0[2 * nc + 1].y, o_acc1[2 * nc + 1].x, o_acc1[2 * nc + 1].y,
                        pa0_0, pa1_0, pa2_0, pa3_0, vb0[2], vb0[3],
                        o_acc0[2 * nc + 1].x, o_acc0[2 * nc + 1].y, o_acc1[2 * nc + 1].x, o_acc1[2 * nc + 1].y
                    );
                }
            }
        }

        if (has_next) cp_async_wait<0>();
        sync_kw();
        inner_kb = next_inner;
        v_stage = next_v_stage;
    }

    // Epilogue: recompute row indices once (keeps loop reg count minimal!)
    const int gid_e = lane >> 2;
    const int tid_e = lane & 3;
    const int r0_e = qw * 16 + gid_e;
    const int r1_e = r0_e + 8;
    const bool lv0_e = (sr_packed >> 16) & 1u;
    const bool lv1_e = (!HALF_ROW) && ((sr_packed >> 17) & 1u);

    __syncthreads();
    if (lv0_e && tid_e == 0) s.sm.merge.ml[kw][r0_e] = make_float2(m0, l0);
    if constexpr (!HALF_ROW) {
        if (lv1_e && tid_e == 0) s.sm.merge.ml[kw][r1_e] = make_float2(m1, l1);
    }

    if constexpr (!TWO_PASS_MERGE) {
        if (lv0_e) {
            float * dst_sm0 = s.sm.merge.o[kw][r0_e];
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
                *reinterpret_cast<float2 *>(dst_sm0 + nb * 8 + 2 * tid_e) = o_acc0[nb];
            }
        }
        if constexpr (!HALF_ROW) {
            if (lv1_e) {
                float * dst_sm1 = s.sm.merge.o[kw][r1_e];
#pragma unroll
                for (int nb = 0; nb < 16; ++nb) {
                    *reinterpret_cast<float2 *>(dst_sm1 + nb * 8 + 2 * tid_e) = o_acc1[nb];
                }
            }
        }
        __syncthreads();

        for (int r = warp_id; r < MAX_R; r += TOTAL_WARPS) {
            const int ql = q_tile * BQ + (r / G);
            if (ql >= q_len) continue;
            const int tok = q_base + ql;
            const int h = kh * G + (r % G);
            float m_tot = -1e30f;
#pragma unroll
            for (int k = 0; k < KWARPS; ++k) {
                const float2 ml = s.sm.merge.ml[k][r];
                if (ml.y > 0.0f) m_tot = fmaxf(m_tot, ml.x);
            }
            float l_tot = 0.0f;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int k = 0; k < KWARPS; ++k) {
                const float2 ml = s.sm.merge.ml[k][r];
                if (ml.y > 0.0f) {
                    const float sc = exp2f(ml.x - m_tot);
                    l_tot += ml.y * sc;
                    const float4 ov = reinterpret_cast<const float4 *>(s.sm.merge.o[k][r])[lane];
                    acc.x = __fmaf_rn(ov.x, sc, acc.x);
                    acc.y = __fmaf_rn(ov.y, sc, acc.y);
                    acc.z = __fmaf_rn(ov.z, sc, acc.z);
                    acc.w = __fmaf_rn(ov.w, sc, acc.w);
                }
            }
            const int64_t out_idx = ((int64_t)tok * H_q + h) * num_splits + split;
            reinterpret_cast<float4 *>(partial_o + out_idx * 128)[lane] = acc;
            if (lane == 0) {
                partial_ml[out_idx] = make_float2((m_tot > -1e20f) ? (m_tot * LN2) : -1e30f, l_tot);
            }
        }
    } else {
        // 2-pass merge (cols 0..63 then 64..127) keeps BQ=8 merge SMEM <= 50.5 KiB for 2 CTAs/SM!
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (lv0_e) {
                float * dst_sm0 = s.sm.merge.o[kw][r0_e];
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    *reinterpret_cast<float2 *>(dst_sm0 + nb * 8 + 2 * tid_e) = o_acc0[half * 8 + nb];
                }
            }
            if constexpr (!HALF_ROW) {
                if (lv1_e) {
                    float * dst_sm1 = s.sm.merge.o[kw][r1_e];
#pragma unroll
                    for (int nb = 0; nb < 8; ++nb) {
                        *reinterpret_cast<float2 *>(dst_sm1 + nb * 8 + 2 * tid_e) = o_acc1[half * 8 + nb];
                    }
                }
            }
            __syncthreads();
            for (int r = warp_id; r < MAX_R; r += TOTAL_WARPS) {
                const int ql = q_tile * BQ + (r / G);
                if (ql >= q_len) continue;
                const int tok = q_base + ql;
                const int h = kh * G + (r % G);
                float m_tot = -1e30f;
#pragma unroll
                for (int k = 0; k < KWARPS; ++k) {
                    const float2 ml = s.sm.merge.ml[k][r];
                    if (ml.y > 0.0f) m_tot = fmaxf(m_tot, ml.x);
                }
                float l_tot = 0.0f;
                float2 acc = make_float2(0.0f, 0.0f);
#pragma unroll
                for (int k = 0; k < KWARPS; ++k) {
                    const float2 ml = s.sm.merge.ml[k][r];
                    if (ml.y > 0.0f) {
                        const float sc = exp2f(ml.x - m_tot);
                        l_tot += ml.y * sc;
                        const float2 ov = reinterpret_cast<const float2 *>(s.sm.merge.o[k][r])[lane];
                        acc.x = __fmaf_rn(ov.x, sc, acc.x);
                        acc.y = __fmaf_rn(ov.y, sc, acc.y);
                    }
                }
                const int64_t out_idx = ((int64_t)tok * H_q + h) * num_splits + split;
                reinterpret_cast<float2 *>(partial_o + out_idx * 128 + half * 64)[lane] = acc;
                if (half == 0 && lane == 0) {
                    partial_ml[out_idx] = make_float2((m_tot > -1e20f) ? (m_tot * LN2) : -1e30f, l_tot);
                }
            }
            if (half == 0) __syncthreads();
        }
    }
}

// ===========================================================================
// 3. v14 Prefill K4V8 Tensor Core Flash-Attention:
//    - Tail (max_q_len <= 128): W=4, BK=32 (49.7 KiB -> 2 CTAs/SM)
//    - Bulk (max_q_len >  128): W=12, BK=64 aliased sm_kv + single-stage raw_k + 2-stage raw_v
//      (97.0 KiB -> 1 CTA/SM = 12 warps/SM = 3 warps/SMSP, 168 regs, 0 spills, bit-exact!)
//      Exact full waves on 8 SMs for M=768 (12x8=96 CTAs) & M=512 (8x8=64 CTAs), -15..17% latency!
// ===========================================================================
template <int G, int WARPS, int BK>
struct PrefillV35SmemLayout {
    static constexpr int Q_ROWS = WARPS * 16;
    static constexpr int RPB_ROWS = (WARPS == 12) ? (BK + 72) : ((WARPS == 8) ? (BK + 52) : ((WARPS == 6) ? (BK + 40) : (BK + 32)));
    static constexpr bool ALIASED_KV = (WARPS >= 12);

    uint4 sm_q[Q_ROWS][16];
    uint4 sm_rel[Q_ROWS][2];
    uint4 sm_rpb[RPB_ROWS][2];
    uint4 sm_k[BK][16];
    uint4 sm_v[ALIASED_KV ? 1 : BK][16];

    struct RawStage2S {
        uint4 k[BK][4];
        uint4 v[BK][8];
        uint2 ksf[BK];
    };
    struct RawAliased {
        uint4 k[BK][4];
        uint2 ksf[BK];
        uint4 v[2][BK][8];
    };
    union {
        RawStage2S stages[ALIASED_KV ? 1 : 2];
        RawAliased aliased;
    } raw;
};

template <int G, int WARPS, int BK, int MIN_BLOCKS, bool IS_RING = false>
__launch_bounds__(WARPS * 32, MIN_BLOCKS)
__global__ void inkling2_attn_prefill_k4v8_v35_kernel(
    const __nv_bfloat16 * __restrict__ q_in,      // [T, H_q, 128]
    const __nv_bfloat16 * __restrict__ rel_in,    // [T, H_q, 16]
    const __nv_bfloat16 * __restrict__ rpb_rows,  // [rel_extent, 16]
    const __nv_bfloat16 * __restrict__ sinks,     // [T, H_q]
    const uint8_t * __restrict__ k_cache,
    const uint8_t * __restrict__ ksf_cache,
    const uint8_t * __restrict__ v_cache,
    const int32_t * __restrict__ state_rows,      // [B]
    const int32_t * __restrict__ starts,          // [B]
    const int32_t * __restrict__ lengths,         // [B]
    const int32_t * __restrict__ cu_seqlens_q,    // [B + 1]
    const int32_t * __restrict__ page_table,      // [B, max_pages]
    __nv_bfloat16 * __restrict__ out,             // [T, H_q, 128]
    const int H_q,
    const int H_kv,
    const int max_pages,
    const int ring_len,
    const int64_t k_row_stride,
    const int64_t ksf_row_stride,
    const int64_t v_row_stride,
    const int64_t sink_stride,
    const int window_size,
    const int rel_extent,
    const float qk_scale,
    const __nv_bfloat16 * __restrict__ qg_gate = nullptr // optional [T, 2*H_q*128] for fused sigmoid head-gate epilogue
) {
    static_assert(BK == 32 || BK == 64, "PREFILL_MODE=1 uses BK=32 or BK=64");
    static_assert(WARPS == 4 || WARPS == 6 || WARPS == 8 || WARPS == 12, "WARPS must be 4, 6, 8, or 12");
    using SmemT = PrefillV35SmemLayout<G, WARPS, BK>;
    constexpr bool ALIASED_KV = SmemT::ALIASED_KV;
    constexpr int Q_ROWS = WARPS * 16;
    constexpr int NT = BK / 8;
    constexpr int K16 = BK / 16;
    constexpr int CTA_THR = WARPS * 32;
    constexpr float LOG2E = 1.4426950408889634f;
    const float qk_scale_log2e = qk_scale * LOG2E;

    extern __shared__ uint4 smem_storage[];
    SmemT & sm = *reinterpret_cast<SmemT *>(smem_storage);

    const int q_tile = blockIdx.x;
    const int kh = blockIdx.y;
    const int b = blockIdx.z;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int q_len = lengths[b];
    const int total_q_rows = q_len * G;
    const int r_tile_base = q_tile * Q_ROWS;
    if (r_tile_base >= total_q_rows) return;

    const int q_base_init = cu_seqlens_q[b];
    const int pos_start_init = starts[b];

    const int r_tile_last = min(total_q_rows - 1, r_tile_base + Q_ROWS - 1);
    const int ql_min_cta = r_tile_base / G;
    const int ql_max_cta = r_tile_last / G;
    const int pos_q_max_cta = pos_start_init + ql_max_cta;
    const int cta_pos_span = ql_max_cta - ql_min_cta;
    const int pos_q_min_cta_init = pos_q_max_cta - cta_pos_span;

    const int k_start = (window_size > 0) ? max(0, pos_q_min_cta_init - window_size + 1) : 0;
    const int k_end = pos_q_max_cta + 1;

    const int r0_init = r_tile_base + warp * 16 + (lane >> 2);
    const int r1_init = r0_init + 8;
    const int ql0_init = r0_init / G;
    const int ql1_init = r1_init / G;
    const bool v0 = (r0_init < total_q_rows);
    const bool v1 = (r1_init < total_q_rows);

    // Load sm_q & sm_rel cooperatively
    {
        const int sub = lane >> 4;
        const int c   = lane & 15;
#pragma unroll
        for (int dr = 0; dr < 16; dr += 2) {
            const int lr = warp * 16 + dr + sub;
            const int gr = r_tile_base + lr;
            uint4 qv = make_uint4(0, 0, 0, 0);
            if (gr < total_q_rows) {
                const int ql = gr / G;
                const int gg = gr - ql * G;
                const __nv_bfloat16 * qp = q_in + ((int64_t)(q_base_init + ql) * H_q + (kh * G + gg)) * 128;
                qv = bf16x8_to_f16x8(__ldg(reinterpret_cast<const uint4 *>(qp) + c));
            }
            sm.sm_q[lr][c ^ (lr & 7)] = qv;
        }
        const int lr = warp * 16 + (lane >> 1);
        const int half_c = lane & 1;
        const int gr = r_tile_base + lr;
        uint4 rv = make_uint4(0, 0, 0, 0);
        if (gr < total_q_rows) {
            const int ql = gr / G;
            const int gg = gr - ql * G;
            rv = __ldg(reinterpret_cast<const uint4 *>(rel_in + ((int64_t)(q_base_init + ql) * H_q + (kh * G + gg)) * REL_RANK) + half_c);
        }
        sm.sm_rel[lr][half_c] = rv;
    }

    const int r_warp_last = min(total_q_rows - 1, r_tile_base + warp * 16 + 15);
    const int ql_max_warp = r_warp_last / G;
    const uint32_t sr_packed =
        static_cast<uint32_t>(v0 ? (ql_max_warp - ql0_init) : 0) |
        (static_cast<uint32_t>(v1 ? (ql_max_warp - ql1_init) : 0) << 4) |
        (static_cast<uint32_t>(ql_max_cta - ql_max_warp) << 8) |
        (v0 ? (1u << 16) : 0u) |
        (v1 ? (1u << 17) : 0u) |
        (static_cast<uint32_t>(cta_pos_span & 0x7F) << 18);

    float m0 = v0 ? (__bfloat162float(sinks[(int64_t)(q_base_init + ql0_init) * sink_stride + (kh * G + (r0_init - ql0_init * G))]) * LOG2E) : -1e30f;
    float l0 = 1.0f;
    float m1 = v1 ? (__bfloat162float(sinks[(int64_t)(q_base_init + ql1_init) * sink_stride + (kh * G + (r1_init - ql1_init * G))]) * LOG2E) : -1e30f;
    float l1 = 1.0f;

    float4 o_acc[16];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) o_acc[nb] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    constexpr int N_HW = WARPS * 2;
    int inner_kb = (IS_RING && k_start < k_end) ? (k_start % ring_len) : 0;

    auto issue_kv_2s = [&](int kb_t, int inner_t, int st) {
        const int b_cur = (int)blockIdx.z;
        const int32_t * pt = page_table + (int64_t)b_cur * max_pages;
        const bool same_page = (!IS_RING) && (((kb_t & (PAGE_TOKENS - 1)) + BK) <= PAGE_TOKENS);
        const int64_t uni_outer = IS_RING ? (int64_t)state_rows[b_cur] : (same_page ? (int64_t)__ldg(pt + (kb_t >> 7)) : 0);
        const int pg_inner0 = kb_t & (PAGE_TOKENS - 1);
        auto slot_offset = [&](int ki, int & ip_out, int64_t & outer_out) {
            if constexpr (IS_RING) {
                outer_out = uni_outer;
                ip_out = inner_t + ki;
                if (ip_out >= ring_len) ip_out -= ring_len;
            } else if (same_page) {
                outer_out = uni_outer;
                ip_out = pg_inner0 + ki;
            } else {
                const int p = kb_t + ki;
                outer_out = (int64_t)__ldg(pt + (p >> 7));
                ip_out = p & (PAGE_TOKENS - 1);
            }
        };
#pragma unroll 1
        for (int idx = threadIdx.x; idx < BK * 4; idx += CTA_THR) {
            const int ki = idx >> 2, c4 = idx & 3;
            const bool valid = (kb_t + ki < k_end);
            const uint8_t * gptr = k_cache;
            if (valid) {
                int ip; int64_t outer_idx;
                slot_offset(ki, ip, outer_idx);
                gptr = k_cache + outer_idx * k_row_stride + ((int64_t)ip * H_kv + kh) * 64 + c4 * 16;
            }
            if constexpr (ALIASED_KV) cp_async_cg_16(&sm.raw.aliased.k[ki][c4], gptr, valid);
            else                      cp_async_cg_16(&sm.raw.stages[st].k[ki][c4], gptr, valid);
        }
#pragma unroll 1
        for (int idx = threadIdx.x; idx < BK * 8; idx += CTA_THR) {
            const int ki = idx >> 3, c8 = idx & 7;
            const bool valid = (kb_t + ki < k_end);
            const uint8_t * gptr = v_cache;
            if (valid) {
                int ip; int64_t outer_idx;
                slot_offset(ki, ip, outer_idx);
                gptr = v_cache + outer_idx * v_row_stride + ((int64_t)ip * H_kv + kh) * 128 + c8 * 16;
            }
            if constexpr (ALIASED_KV) cp_async_cg_16(&sm.raw.aliased.v[st][ki][c8], gptr, valid);
            else                      cp_async_cg_16(&sm.raw.stages[st].v[ki][c8], gptr, valid);
        }
        for (int ki = threadIdx.x; ki < BK; ki += CTA_THR) {
            const bool valid = (kb_t + ki < k_end);
            const uint8_t * gptr = ksf_cache;
            if (valid) {
                int ip; int64_t outer_idx;
                slot_offset(ki, ip, outer_idx);
                gptr = ksf_cache + outer_idx * ksf_row_stride + ((int64_t)ip * H_kv + kh) * 8;
            }
            if constexpr (ALIASED_KV) cp_async_ca_8(&sm.raw.aliased.ksf[ki], gptr, valid);
            else                      cp_async_ca_8(&sm.raw.stages[st].ksf[ki], gptr, valid);
        }
        cp_async_commit();
    };

    int stage = 0;
    if (k_start < k_end) { issue_kv_2s(k_start, inner_kb, 0); cp_async_wait<0>(); }
    __syncthreads();

    for (int kb = k_start; kb < k_end; kb += BK) {
        const int ld_w = lane & 15;
        const int ld_sf_shift = ((ld_w >> 1) & 3) * 8;
        const int half_warp = threadIdx.x >> 4;

        if constexpr (!ALIASED_KV) {
            if (kb + BK < k_end) {
                int inner_next = inner_kb;
                if constexpr (IS_RING) {
                    inner_next += BK;
                    while (inner_next >= ring_len) inner_next -= ring_len;
                }
                issue_kv_2s(kb + BK, inner_next, stage ^ 1);
            }
            const auto & rs = sm.raw.stages[stage];
#pragma unroll 1
            for (int ki = half_warp; ki < BK; ki += N_HW) {
                const uint32_t k_packed = reinterpret_cast<const uint32_t *>(&rs.k[ki][0])[ld_w];
                const uint2 ksf2 = rs.ksf[ki];
                const uint32_t sf_u32 = (ld_w < 8) ? ksf2.x : ksf2.y;
                const uint8_t  sf_byte = static_cast<uint8_t>((sf_u32 >> ld_sf_shift) & 0xFFu);
                const uint2 v_packed = reinterpret_cast<const uint2 *>(&rs.v[ki][0])[ld_w];
                const int swz = ld_w ^ (ki & 7);
                sm.sm_k[ki][swz] = k4x8_scaled_to_f16x8(k_packed, e4m3_sf_to_half2(sf_byte));
                sm.sm_v[ki][swz] = e4m3x8_to_f16x8(v_packed);
            }
        } else {
#pragma unroll 1
            for (int ki = half_warp; ki < BK; ki += N_HW) {
                const uint32_t k_packed = reinterpret_cast<const uint32_t *>(&sm.raw.aliased.k[ki][0])[ld_w];
                const uint2 ksf2 = sm.raw.aliased.ksf[ki];
                const uint32_t sf_u32 = (ld_w < 8) ? ksf2.x : ksf2.y;
                const uint8_t  sf_byte = static_cast<uint8_t>((sf_u32 >> ld_sf_shift) & 0xFFu);
                sm.sm_k[ki][ld_w ^ (ki & 7)] = k4x8_scaled_to_f16x8(k_packed, e4m3_sf_to_half2(sf_byte));
            }
        }

        const int pos_q_min_cur = pos_q_max_cta - static_cast<int>((sr_packed >> 18) & 0x7Fu);
        const int d_hi_cta = pos_q_max_cta - kb;
        const bool tile_has_rpb = ((pos_q_min_cur - (kb + BK - 1)) < rel_extent) && (d_hi_cta >= 0);
        if (tile_has_rpb) {
            const int n_rpb = min(SmemT::RPB_ROWS, static_cast<int>((sr_packed >> 18) & 0x7Fu) + BK + 8);
            for (int idx = threadIdx.x; idx < n_rpb * 2; idx += CTA_THR) {
                const int u = idx >> 1;
                const int half_c = idx & 1;
                const int d = d_hi_cta - u;
                sm.sm_rpb[u][half_c] = (d >= 0 && d < rel_extent)
                    ? __ldg(reinterpret_cast<const uint4 *>(rpb_rows + (int64_t)d * REL_RANK) + half_c)
                    : make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        if constexpr (ALIASED_KV) {
            // raw.aliased.k is now free and V(t) lives in raw.aliased.v[stage]; prefetch K(t+1)+V(t+1) across Q@K^T+RPB+Softmax+P@V!
            if (kb + BK < k_end) {
                int inner_next = inner_kb;
                if constexpr (IS_RING) {
                    inner_next += BK;
                    while (inner_next >= ring_len) inner_next -= ring_len;
                }
                issue_kv_2s(kb + BK, inner_next, stage ^ 1);
            }
        }

        // S = Q @ K^T
        float s0[NT], s1[NT], s2[NT], s3[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; s2[j] = 0.0f; s3[j] = 0.0f; }

#pragma unroll 2
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t qa[4];
            {
                const int qr = warp * 16 + (lane & 15);
                const int qc = 2 * ks + (lane >> 4);
                ldmatrix_m8n8x4(qa, &sm.sm_q[qr][qc ^ (qr & 7)]);
            }
#pragma unroll
            for (int ksub = 0; ksub < K16; ++ksub) {
                uint32_t kbv[4];
                const int kr = ksub * 16 + ((lane & 16) >> 1) + (lane & 7);
                const int kc = 2 * ks + ((lane & 8) >> 3);
                ldmatrix_m8n8x4(kbv, &sm.sm_k[kr][kc ^ (kr & 7)]);
                const int j0 = ksub * 2;
                mma_m16n8k16_f16(s0[j0  ], s1[j0  ], s2[j0  ], s3[j0  ], qa[0], qa[1], qa[2], qa[3], kbv[0], kbv[1], s0[j0  ], s1[j0  ], s2[j0  ], s3[j0  ]);
                mma_m16n8k16_f16(s0[j0+1], s1[j0+1], s2[j0+1], s3[j0+1], qa[0], qa[1], qa[2], qa[3], kbv[2], kbv[3], s0[j0+1], s1[j0+1], s2[j0+1], s3[j0+1]);
            }
        }

#pragma unroll
        for (int j = 0; j < NT; ++j) {
            s0[j] *= qk_scale_log2e;
            s1[j] *= qk_scale_log2e;
            s2[j] *= qk_scale_log2e;
            s3[j] *= qk_scale_log2e;
        }

        const int gid = lane >> 2;
        const int tid = lane & 3;
        const bool lv0 = (sr_packed >> 16) & 1u;
        const bool lv1 = (sr_packed >> 17) & 1u;

        if (tile_has_rpb) {
            const __nv_bfloat16 * rp0_sm = reinterpret_cast<const __nv_bfloat16 *>(&sm.sm_rel[warp * 16 + gid][0]);
            const __nv_bfloat16 * rp1_sm = reinterpret_cast<const __nv_bfloat16 *>(&sm.sm_rel[warp * 16 + 8 + gid][0]);
            const uint32_t ra0 = *reinterpret_cast<const uint32_t *>(rp0_sm + 2 * tid);
            const uint32_t ra1 = *reinterpret_cast<const uint32_t *>(rp1_sm + 2 * tid);
            const uint32_t ra2 = *reinterpret_cast<const uint32_t *>(rp0_sm + 8 + 2 * tid);
            const uint32_t ra3 = *reinterpret_cast<const uint32_t *>(rp1_sm + 8 + 2 * tid);

            const int s_r0 = static_cast<int>(sr_packed & 0xFu);
            const int s_r1 = static_cast<int>((sr_packed >> 4) & 0xFu);
            const int warp_rpb_off = static_cast<int>((sr_packed >> 8) & 0xFFu);
            const int hs0 = s_r0 >> 1, odd0 = s_r0 & 1;
            const int hs1 = s_r1 >> 1, odd1 = s_r1 & 1;
            const int shfl0_e = (gid << 2) | ((tid + hs0) & 3);
            const int shfl0_o = (gid << 2) | ((tid + hs0 + odd0) & 3);
            const int shfl1_e = (gid << 2) | ((tid + hs1) & 3);
            const int shfl1_o = (gid << 2) | ((tid + hs1 + odd1) & 3);
            const bool wrap0_e = (tid + hs0) >= 4;
            const bool wrap0_o = (tid + hs0 + odd0) >= 4;
            const bool wrap1_e = (tid + hs1) >= 4;
            const bool wrap1_o = (tid + hs1 + odd1) >= 4;

#pragma unroll
            for (int t = 0; t < NT + 1; ++t) {
                const int rpb_r = warp_rpb_off + 8 * t + gid;
                const __nv_bfloat16 * rowp = reinterpret_cast<const __nv_bfloat16 *>(&sm.sm_rpb[rpb_r][0]);
                const uint32_t rb0 = *reinterpret_cast<const uint32_t *>(rowp + 2 * tid);
                const uint32_t rb1 = *reinterpret_cast<const uint32_t *>(rowp + 8 + 2 * tid);
                float r0_v, r1_v, r2_v, r3_v;
                mma_m16n8k16_bf16(r0_v, r1_v, r2_v, r3_v, ra0, ra1, ra2, ra3, rb0, rb1, 0.0f, 0.0f, 0.0f, 0.0f);
                const float e0_v = __shfl_sync(0xFFFFFFFFu, odd0 ? r1_v : r0_v, shfl0_e);
                const float o0_v = __shfl_sync(0xFFFFFFFFu, odd0 ? r0_v : r1_v, shfl0_o);
                const float e1_v = __shfl_sync(0xFFFFFFFFu, odd1 ? r3_v : r2_v, shfl1_e);
                const float o1_v = __shfl_sync(0xFFFFFFFFu, odd1 ? r2_v : r3_v, shfl1_o);
                if (t < NT) {
                    if (!wrap0_e) s0[t] = __fmaf_rn(e0_v, LOG2E, s0[t]);
                    if (!wrap0_o) s1[t] = __fmaf_rn(o0_v, LOG2E, s1[t]);
                    if (!wrap1_e) s2[t] = __fmaf_rn(e1_v, LOG2E, s2[t]);
                    if (!wrap1_o) s3[t] = __fmaf_rn(o1_v, LOG2E, s3[t]);
                }
                if (t > 0) {
                    if (wrap0_e) s0[t - 1] = __fmaf_rn(e0_v, LOG2E, s0[t - 1]);
                    if (wrap0_o) s1[t - 1] = __fmaf_rn(o0_v, LOG2E, s1[t - 1]);
                    if (wrap1_e) s2[t - 1] = __fmaf_rn(e1_v, LOG2E, s2[t - 1]);
                    if (wrap1_o) s3[t - 1] = __fmaf_rn(o1_v, LOG2E, s3[t - 1]);
                }
            }
        }

        const bool tile_full_valid =
            (pos_q_min_cur >= kb + BK - 1) &&
            (kb + BK <= k_end) &&
            (window_size == 0 || (pos_q_max_cta - kb) < window_size);
        if (!tile_full_valid) {
            const int pos_start_cur = starts[(int)blockIdx.z];
            const int r0_m = blockIdx.x * Q_ROWS + warp * 16 + gid;
            const int pq0 = pos_start_cur + (r0_m / G);
            const int pq1 = pos_start_cur + ((r0_m + 8) / G);
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int pe = kb + 8 * j + 2 * tid;
                const int po = pe + 1;
                const int de0 = pq0 - pe, do0 = pq0 - po;
                const int de1 = pq1 - pe, do1 = pq1 - po;
                if (!lv0 || pe >= k_end || de0 < 0 || (window_size > 0 && de0 >= window_size)) s0[j] = -1e30f;
                if (!lv0 || po >= k_end || do0 < 0 || (window_size > 0 && do0 >= window_size)) s1[j] = -1e30f;
                if (!lv1 || pe >= k_end || de1 < 0 || (window_size > 0 && de1 >= window_size)) s2[j] = -1e30f;
                if (!lv1 || po >= k_end || do1 < 0 || (window_size > 0 && do1 >= window_size)) s3[j] = -1e30f;
            }
        } else {
            if (!lv0) {
#pragma unroll
                for (int j = 0; j < NT; ++j) { s0[j] = -1e30f; s1[j] = -1e30f; }
            }
            if (!lv1) {
#pragma unroll
                for (int j = 0; j < NT; ++j) { s2[j] = -1e30f; s3[j] = -1e30f; }
            }
        }

        // Interleaved row0/row1 in-place online softmax (hides exp2f SFU latency & eliminates p0..p3 temp arrays!)
        float rm0 = fmaxf(s0[0], s1[0]);
        float rm1 = fmaxf(s2[0], s3[0]);
#pragma unroll
        for (int j = 1; j < NT; ++j) {
            rm0 = fmaxf(rm0, fmaxf(s0[j], s1[j]));
            rm1 = fmaxf(rm1, fmaxf(s2[j], s3[j]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1, 4));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1, 4));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2, 4));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2, 4));
        const float nm0 = fmaxf(m0, rm0);
        const float nm1 = fmaxf(m1, rm1);

        const bool act0 = lv0 && (nm0 > -1e20f);
        const bool act1 = lv1 && (nm1 > -1e20f);
        if (act0 && nm0 > m0) {
            const float alpha0 = (m0 > -1e20f) ? exp2f(m0 - nm0) : 0.0f;
            l0 *= alpha0;
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) { o_acc[nb].x *= alpha0; o_acc[nb].y *= alpha0; }
            m0 = nm0;
        }
        if (act1 && nm1 > m1) {
            const float alpha1 = (m1 > -1e20f) ? exp2f(m1 - nm1) : 0.0f;
            l1 *= alpha1;
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) { o_acc[nb].z *= alpha1; o_acc[nb].w *= alpha1; }
            m1 = nm1;
        }
        float lb0 = 0.0f, lb1 = 0.0f;
        if (act0 && act1) {
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                // Masked entries are -1e30f and m > -1e20f, so exp2f(-1e30f - m) == 0.0f exact in FTZ.
                s0[j] = exp2f(s0[j] - m0);
                s2[j] = exp2f(s2[j] - m1);
                s1[j] = exp2f(s1[j] - m0);
                s3[j] = exp2f(s3[j] - m1);
                lb0 += s0[j] + s1[j];
                lb1 += s2[j] + s3[j];
            }
        } else {
            if (act0) {
#pragma unroll
                for (int j = 0; j < NT; ++j) { s0[j] = exp2f(s0[j] - m0); s1[j] = exp2f(s1[j] - m0); lb0 += s0[j] + s1[j]; }
            } else {
#pragma unroll
                for (int j = 0; j < NT; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
            }
            if (act1) {
#pragma unroll
                for (int j = 0; j < NT; ++j) { s2[j] = exp2f(s2[j] - m1); s3[j] = exp2f(s3[j] - m1); lb1 += s2[j] + s3[j]; }
            } else {
#pragma unroll
                for (int j = 0; j < NT; ++j) { s2[j] = 0.0f; s3[j] = 0.0f; }
            }
        }
        lb0 += __shfl_xor_sync(0xFFFFFFFFu, lb0, 1, 4);
        lb1 += __shfl_xor_sync(0xFFFFFFFFu, lb1, 1, 4);
        lb0 += __shfl_xor_sync(0xFFFFFFFFu, lb0, 2, 4);
        lb1 += __shfl_xor_sync(0xFFFFFFFFu, lb1, 2, 4);
        if (act0) l0 += lb0;
        if (act1) l1 += lb1;

        uint32_t pa0[K16], pa1[K16], pa2[K16], pa3[K16];
#pragma unroll
        for (int ksub = 0; ksub < K16; ++ksub) {
            pa0[ksub] = pack_f16x2_rn(s0[ksub * 2], s1[ksub * 2]);
            pa2[ksub] = pack_f16x2_rn(s0[ksub * 2 + 1], s1[ksub * 2 + 1]);
            pa1[ksub] = pack_f16x2_rn(s2[ksub * 2], s3[ksub * 2]);
            pa3[ksub] = pack_f16x2_rn(s2[ksub * 2 + 1], s3[ksub * 2 + 1]);
        }

        if constexpr (IS_RING) {
            inner_kb += BK;
            while (inner_kb >= ring_len) inner_kb -= ring_len;
        }

        if constexpr (ALIASED_KV) {
            __syncthreads();
#pragma unroll 1
            for (int ki = half_warp; ki < BK; ki += N_HW) {
                const uint2 v_packed = reinterpret_cast<const uint2 *>(&sm.raw.aliased.v[stage][ki][0])[ld_w];
                sm.sm_k[ki][ld_w ^ (ki & 7)] = e4m3x8_to_f16x8(v_packed);
            }
            __syncthreads();
        }

#pragma unroll
        for (int nbp = 0; nbp < 8; ++nbp) {
            const int vc = 2 * nbp + (lane >> 4);
            const int nb0 = 2 * nbp;
            const int nb1 = nb0 + 1;
#pragma unroll
            for (int ksub = 0; ksub < K16; ++ksub) {
                const int vr = ksub * 16 + (lane & 15);
                uint32_t vb[4];
                if constexpr (ALIASED_KV) ldmatrix_m8n8x4_trans(vb, &sm.sm_k[vr][vc ^ (vr & 7)]);
                else                      ldmatrix_m8n8x4_trans(vb, &sm.sm_v[vr][vc ^ (vr & 7)]);
                mma_m16n8k16_f16(o_acc[nb0].x, o_acc[nb0].y, o_acc[nb0].z, o_acc[nb0].w,
                                  pa0[ksub], pa1[ksub], pa2[ksub], pa3[ksub], vb[0], vb[1],
                                  o_acc[nb0].x, o_acc[nb0].y, o_acc[nb0].z, o_acc[nb0].w);
                mma_m16n8k16_f16(o_acc[nb1].x, o_acc[nb1].y, o_acc[nb1].z, o_acc[nb1].w,
                                  pa0[ksub], pa1[ksub], pa2[ksub], pa3[ksub], vb[2], vb[3],
                                  o_acc[nb1].x, o_acc[nb1].y, o_acc[nb1].z, o_acc[nb1].w);
            }
        }

        if (kb + BK < k_end) cp_async_wait<0>();
        stage ^= 1;
        __syncthreads();
    }

    const int q_base_e = cu_seqlens_q[(int)blockIdx.z];
    const int gid_e = lane >> 2;
    const int tid_e = lane & 3;
    const int r0_e = blockIdx.x * Q_ROWS + warp * 16 + gid_e;
    const int r1_e = r0_e + 8;
    const int ql0_e = r0_e / G;
    const int ql1_e = r1_e / G;
    const int tok0_e = q_base_e + ql0_e;
    const int tok1_e = q_base_e + ql1_e;
    const int h0_e = kh * G + (r0_e - ql0_e * G);
    const int h1_e = kh * G + (r1_e - ql1_e * G);
    const bool lv0_e = (sr_packed >> 16) & 1u;
    const bool lv1_e = (sr_packed >> 17) & 1u;

    if (lv0_e) {
        const float inv0 = 1.0f / l0;
        __nv_bfloat16 * dst0 = out + ((int64_t)tok0_e * H_q + h0_e) * 128;
        if (qg_gate != nullptr) {
            const __nv_bfloat16 * gp0 = qg_gate + ((int64_t)tok0_e * (2 * H_q) + H_q + h0_e) * 128;
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
                const float2 xf = __bfloat1622float2(__floats2bfloat162_rn(o_acc[nb].x * inv0, o_acc[nb].y * inv0));
                const float2 gf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162 *>(gp0 + nb * 8 + 2 * tid_e)));
                *reinterpret_cast<uint32_t *>(dst0 + nb * 8 + 2 * tid_e) =
                    pack_bf16x2_rn(xf.x / (1.0f + __expf(-gf.x)), xf.y / (1.0f + __expf(-gf.y)));
            }
        } else {
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
                *reinterpret_cast<uint32_t *>(dst0 + nb * 8 + 2 * tid_e) =
                    pack_bf16x2_rn(o_acc[nb].x * inv0, o_acc[nb].y * inv0);
            }
        }
    }
    if (lv1_e) {
        const float inv1 = 1.0f / l1;
        __nv_bfloat16 * dst1 = out + ((int64_t)tok1_e * H_q + h1_e) * 128;
        if (qg_gate != nullptr) {
            const __nv_bfloat16 * gp1 = qg_gate + ((int64_t)tok1_e * (2 * H_q) + H_q + h1_e) * 128;
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
                const float2 xf = __bfloat1622float2(__floats2bfloat162_rn(o_acc[nb].z * inv1, o_acc[nb].w * inv1));
                const float2 gf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162 *>(gp1 + nb * 8 + 2 * tid_e)));
                *reinterpret_cast<uint32_t *>(dst1 + nb * 8 + 2 * tid_e) =
                    pack_bf16x2_rn(xf.x / (1.0f + __expf(-gf.x)), xf.y / (1.0f + __expf(-gf.y)));
            }
        } else {
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
                *reinterpret_cast<uint32_t *>(dst1 + nb * 8 + 2 * tid_e) =
                    pack_bf16x2_rn(o_acc[nb].z * inv1, o_acc[nb].w * inv1);
            }
        }
    }
}

} // namespace inkling2_sm87

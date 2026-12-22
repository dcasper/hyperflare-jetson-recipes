// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// SM87 CUDA kernels for Inkling-2-Mini (looped MoE + FP8 KV + RPB + sinks + sconv + AttnRes).
//
// Contents:
//   1. Exact BF16 -> Q4_0 packer (d = fp16(max_abs / 7.0), round_nearest_even, [-8, 7])
//      matching Quatrain src/quatrain/q4_0.py and SM87 Q4Linear (pq2_q8_ops.cu).
//   2. Block Attention Residual (AttnRes) mixture + optional addend + optional fused RMSNorm.
//   3. Cross-pass message router prepare + message gate mix + RMSNorm (single & shared-QKV).
//   4. Static (k=4, /sqrt(5)) & Dynamic (k=4, /3) causal short convolutions with history update.
//   5. Q/Rel L2Clip + LogScale + K L2Clip + V RMSNorm + FP8 E4M3FN paged/ring KV writer.
//   6. SM87 FP8 E4M3FN paged/ring GQA attention (decode Split-K & prefill online-softmax)
//      with fused distance-banded relative position bias (d_rel=16, rel_extent=1024) and sinks.
//   7. FP32 Top-8 sigmoid+bias router, gated sigmoid output, and logit softcapping.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include "inkling2_sm87_prefill_attn.cuh"
#include "inkling2_sm87_fusions.cuh"
#include "inkling2_sm87_decode_verify.cuh"
#include "inkling2_sm87_v35_attn.cuh"
#include "inkling2_sm87_v35_bf16_gemv.cuh"
#include <cmath>
#include <vector>

namespace {

constexpr int WARP_SIZE = 32;
constexpr int PAGE_TOKENS = 128;
constexpr int REL_RANK = 16;

// Exact branchless FP8 E4M3FN -> FP32 ALU decoder (zero __constant__ 32-way warp serialization!).
static inline void ensure_fp8_lut_initialized() {}

__device__ __forceinline__ uint8_t float_to_fp8_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float fp8_e4m3_to_float(uint8_t b) {
    const uint32_t s = ((uint32_t)b & 0x80u) << 24;
    const uint32_t e = ((uint32_t)b >> 3) & 0xFu;
    const uint32_t m = (uint32_t)b & 0x7u;
    const float norm = __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
    const float sub  = __uint_as_float(s | __float_as_uint((float)m * 0.001953125f));
    return (e == 0u) ? sub : ((e == 15u && m == 7u) ? 0.0f : norm);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, off, WARP_SIZE);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFF, val, off, WARP_SIZE));
    }
    return val;
}

template <int NWARPS>
__device__ __forceinline__ float block_reduce_sum(float val, float * sm_warp) {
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

// ---------------------------------------------------------------------------
// 1. Exact BF16 -> Q4_0 Packer (matches src/quatrain/q4_0.py & Q4Linear)
// ---------------------------------------------------------------------------
// 1 thread per 32-element block: d_h = fp16(max_abs / 7.0), q = clamp(rn(w / d), -8, 7).
__launch_bounds__(256, 4)
__global__ void quantize_bf16_to_q4_0_kernel(
    const __nv_bfloat16 * __restrict__ src,
    uint32_t * __restrict__ dst_qs,
    __half * __restrict__ dst_d,
    const int64_t nb32
) {
    const int64_t ib = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ib >= nb32) return;

    const __nv_bfloat16 * blk = src + ib * 32;
    float vals[32];
    float max_abs = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float v = __bfloat162float(blk[j]);
        vals[j] = v;
        max_abs = fmaxf(max_abs, fabsf(v));
    }
    const __half d_h = __float2half(__fdiv_rn(max_abs, 7.0f));
    const float d = __half2float(d_h);
    dst_d[ib] = d_h;

    uint32_t * out = dst_qs + ib * 4;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        uint32_t word = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int qlo = (d == 0.0f) ? 0 : max(-8, min(7, __float2int_rn(__fdiv_rn(vals[4 * t + k], d))));
            const int qhi = (d == 0.0f) ? 0 : max(-8, min(7, __float2int_rn(__fdiv_rn(vals[16 + 4 * t + k], d))));
            const uint32_t b = (uint32_t)(qlo + 8) | ((uint32_t)(qhi + 8) << 4);
            word |= (b << (8 * k));
        }
        out[t] = word;
    }
}

// ---------------------------------------------------------------------------
// 2. Block Attention Residual (AttnRes) + Optional Addend + Optional RMSNorm
// ---------------------------------------------------------------------------
// Each CTA handles 1 token row (H = 2304, 256 threads -> 9 elements/thread in registers!).
struct PtrArray9 {
    const __nv_bfloat16 * p[9];
};

template <bool HAS_ADDEND, bool FUSE_NORM, int MAX_ELEMS_PER_THR>
__launch_bounds__(256, 4)
__global__ void inkling2_residual_mix_kernel(
    PtrArray9 sources,
    const __nv_bfloat16 * __restrict__ addend,
    const float * __restrict__ queries, // [STREAMS, H] pre-scaled by H^-0.5
    const float * __restrict__ norm0,
    const float * __restrict__ norm1,
    const float * __restrict__ norm2,
    void * __restrict__ out0, // BF16 if FUSE_NORM else FP32
    void * __restrict__ out1,
    void * __restrict__ out2,
    const int n_sources,
    const int n_streams,
    const int H,
    const float eps
) {
    __shared__ float sm_warp[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    // Cache normalized sources in registers? No: n_sources <= 9, load per source per stream
    // (total 9 * 2304 * 2 B = 41 KiB fits in L1 cache for a single token!).
    const float * norms[3] = {norm0, norm1, norm2};
    void * outs[3] = {out0, out1, out2};

    // Preload source RMS norms once across streams (at most 9 sources).
    float src_inv[9];
    for (int s = 0; s < n_sources; ++s) {
        float ss = 0.0f;
        const __nv_bfloat16 * sp = sources.p[s] + (int64_t)row * H;
        for (int c = tid; c < H; c += 256) {
            float v = __bfloat162float(sp[c]);
            if constexpr (HAS_ADDEND) {
                if (s == n_sources - 1) v += __bfloat162float(addend[(int64_t)row * H + c]);
            }
            ss += v * v;
        }
        const float tot_ss = block_reduce_sum<8>(ss, sm_warp);
        src_inv[s] = rsqrtf(tot_ss / (float)H + eps);
    }

    for (int st = 0; st < n_streams; ++st) {
        const float * qp = queries + (int64_t)st * H;
        float scores[9];
        float max_s = -1e30f;
        for (int s = 0; s < n_sources; ++s) {
            const __nv_bfloat16 * sp = sources.p[s] + (int64_t)row * H;
            float dot = 0.0f;
            for (int c = tid; c < H; c += 256) {
                float v = __bfloat162float(sp[c]);
                if constexpr (HAS_ADDEND) {
                    if (s == n_sources - 1) v += __bfloat162float(addend[(int64_t)row * H + c]);
                }
                dot += v * qp[c];
            }
            const float tot_dot = block_reduce_sum<8>(dot, sm_warp);
            scores[s] = tot_dot * src_inv[s];
            max_s = fmaxf(max_s, scores[s]);
        }
        float denom = 0.0f;
        float probs[9];
        for (int s = 0; s < n_sources; ++s) {
            probs[s] = expf(scores[s] - max_s);
            denom += probs[s];
        }
        const float inv_denom = 1.0f / denom;
        for (int s = 0; s < n_sources; ++s) probs[s] *= inv_denom;

        float mixed_reg[MAX_ELEMS_PER_THR];
        float out_ss = 0.0f;
        int idx = 0;
        for (int c = tid; c < H; c += 256, ++idx) {
            float acc = 0.0f;
            for (int s = 0; s < n_sources; ++s) {
                float v = __bfloat162float(sources.p[s][(int64_t)row * H + c]);
                if constexpr (HAS_ADDEND) {
                    if (s == n_sources - 1) v += __bfloat162float(addend[(int64_t)row * H + c]);
                }
                acc = __fmaf_rn(probs[s] * src_inv[s], v, acc);
            }
            mixed_reg[idx] = acc;
            if constexpr (FUSE_NORM) out_ss += acc * acc;
        }
        if constexpr (FUSE_NORM) {
            const float tot_ss = block_reduce_sum<8>(out_ss, sm_warp);
            const float out_inv = rsqrtf(tot_ss / (float)H + eps);
            const float * np = norms[st];
            __nv_bfloat16 * dst = reinterpret_cast<__nv_bfloat16 *>(outs[st]) + (int64_t)row * H;
            idx = 0;
            for (int c = tid; c < H; c += 256, ++idx) {
                dst[c] = __float2bfloat16(mixed_reg[idx] * out_inv * np[c]);
            }
        } else {
            float * dst = reinterpret_cast<float *>(outs[st]) + (int64_t)row * H;
            idx = 0;
            for (int c = tid; c < H; c += 256, ++idx) {
                dst[c] = mixed_reg[idx];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Cross-Pass Router Prepare & Loop Message Gate + RMSNorm
// ---------------------------------------------------------------------------
__launch_bounds__(256, 4)
__global__ void inkling2_cross_pass_prepare_kernel(
    const __nv_bfloat16 * __restrict__ s0,
    const __nv_bfloat16 * __restrict__ s1,
    __nv_bfloat16 * __restrict__ n0_out,
    __nv_bfloat16 * __restrict__ n1_out,
    float * __restrict__ diff_out,
    const int H,
    const float eps
) {
    __shared__ float sm_warp[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    float ss0 = 0.0f, ss1 = 0.0f;
    for (int c = tid; c < H; c += 256) {
        const float v0 = __bfloat162float(s0[(int64_t)row * H + c]);
        const float v1 = __bfloat162float(s1[(int64_t)row * H + c]);
        ss0 += v0 * v0;
        ss1 += v1 * v1;
    }
    const float inv0 = rsqrtf(block_reduce_sum<8>(ss0, sm_warp) / (float)H + eps);
    const float inv1 = rsqrtf(block_reduce_sum<8>(ss1, sm_warp) / (float)H + eps);

    for (int c = tid; c < H; c += 256) {
        const float a = __bfloat162float(s0[(int64_t)row * H + c]) * inv0;
        const float b = __bfloat162float(s1[(int64_t)row * H + c]) * inv1;
        n0_out[(int64_t)row * H + c] = __float2bfloat16(a);
        n1_out[(int64_t)row * H + c] = __float2bfloat16(b);
        diff_out[(int64_t)row * H + c] = b - a;
    }
}

__launch_bounds__(256, 4)
__global__ void inkling2_norm_cat_cross_pass_kernel(
    const float * __restrict__ hidden,
    const __nv_bfloat16 * __restrict__ n0,
    const __nv_bfloat16 * __restrict__ n1,
    const float * __restrict__ probs, // [T, num_streams]
    __nv_bfloat16 * __restrict__ out_cat, // [T, 2*H]
    const int stream_idx,
    const int num_streams,
    const int H,
    const float eps
) {
    __shared__ float sm_warp[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float p1 = probs[(int64_t)row * num_streams + stream_idx];
    const float p0 = 1.0f - p1;

    float ssh = 0.0f, ssm = 0.0f;
    for (int c = tid; c < H; c += 256) {
        const float h = hidden[(int64_t)row * H + c];
        const float m = p0 * __bfloat162float(n0[(int64_t)row * H + c])
                      + p1 * __bfloat162float(n1[(int64_t)row * H + c]);
        ssh += h * h;
        ssm += m * m;
    }
    const float inv_h = rsqrtf(block_reduce_sum<8>(ssh, sm_warp) / (float)H + eps);
    const float inv_m = rsqrtf(block_reduce_sum<8>(ssm, sm_warp) / (float)H + eps);

    __nv_bfloat16 * dst = out_cat + (int64_t)row * (2 * H);
    for (int c = tid; c < H; c += 256) {
        const float h = hidden[(int64_t)row * H + c];
        const float m = p0 * __bfloat162float(n0[(int64_t)row * H + c])
                      + p1 * __bfloat162float(n1[(int64_t)row * H + c]);
        dst[c]     = __float2bfloat16(h * inv_h);
        dst[H + c] = __float2bfloat16(m * inv_m);
    }
}

namespace inkling2_ncd {

__device__ __forceinline__ void cp_async_cg_16(void * dst, const void * src) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldmatrix_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float & c0, float & c1, float & c2, float & c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&v);
}

// v7 Zero-Waste Fused norm_cat + down GEMM [T, 2*H] @ [64, 2*H]^T -> [T, 64]
// Eliminates cat[T, 4608] DRAM write+read (1.36 GB/chunk) & up to 21 MiB graph_pool, 0 spills!
__launch_bounds__(128, 2)
__global__ void fused_norm_cat_down_1x_kernel(
    const float * __restrict__ hidden,
    const __nv_bfloat16 * __restrict__ n0,
    const __nv_bfloat16 * __restrict__ n1,
    const float * __restrict__ probs,
    const __nv_bfloat16 * __restrict__ w_down,
    __nv_bfloat16 * __restrict__ out,
    const int T, const int H, const int stream_idx, const int num_streams, const float eps,
    const int32_t * __restrict__ d_active_m
) {
    const int eff_m = (d_active_m != nullptr) ? min(T, max(0, __ldg(d_active_m))) : T;
    const int m0 = blockIdx.x * 16;
    if (m0 >= eff_m) return;

    const int th = threadIdx.x;
    const int warp = th >> 5, lane = th & 31;
    const int r_ld = th >> 3, c_ld = th & 7;
    const int gm = m0 + r_ld;
    const bool valid_r = (gm < eff_m);
    const float p1 = valid_r ? __ldg(probs + (int64_t)gm * num_streams + stream_idx) : 0.0f;
    const float p0 = 1.0f - p1;

    __shared__ __align__(16) uint4 sm_wh[2][64][8];
    __shared__ __align__(16) uint4 sm_wm[2][64][8];
    __shared__ __align__(16) uint4 sm_ah[16][8];
    __shared__ __align__(16) uint4 sm_am[16][8];
    __shared__ float sm_inv_h[16], sm_inv_m[16];

    const int num_kt = H >> 6;
    const int w_stride_u4 = (2 * H) >> 3;
    const uint4 * w_u4 = reinterpret_cast<const uint4 *>(w_down);
    auto stage_w = [&](int st, int kt) {
        const int k_u4 = kt * 8;
#pragma unroll
        for (int idx = th; idx < 64 * 8; idx += 128) {
            const int nr = idx >> 3, nc = idx & 7;
            const int swz = nc ^ (nr & 7);
            cp_async_cg_16(&sm_wh[st][nr][swz], w_u4 + (int64_t)nr * w_stride_u4 + k_u4 + nc);
            cp_async_cg_16(&sm_wm[st][nr][swz], w_u4 + (int64_t)nr * w_stride_u4 + (H >> 3) + k_u4 + nc);
        }
        cp_async_commit();
    };

    stage_w(0, 0);

    float acc_h[2][4] = {{0,0,0,0},{0,0,0,0}};
    float acc_m[2][4] = {{0,0,0,0},{0,0,0,0}};
    float ss_h = 0.0f, ss_m = 0.0f;

    const int ldm_r = lane & 15, ldm_k = lane >> 4;
    const int b_r = warp * 16 + ((lane & 16) >> 1) + (lane & 7);
    const int b_k_off = (lane & 8) >> 3;

#pragma unroll 1
    for (int kt = 0; kt < num_kt; ++kt) {
        const int st = kt & 1;
        if (kt + 1 < num_kt) stage_w(st ^ 1, kt + 1);

        uint4 ah_v = make_uint4(0, 0, 0, 0);
        uint4 am_v = make_uint4(0, 0, 0, 0);
        if (valid_r) {
            const int col = kt * 64 + c_ld * 8;
            const float4 h0 = __ldg(reinterpret_cast<const float4 *>(hidden + (int64_t)gm * H + col));
            const float4 h1 = __ldg(reinterpret_cast<const float4 *>(hidden + (int64_t)gm * H + col + 4));
            ss_h += h0.x*h0.x + h0.y*h0.y + h0.z*h0.z + h0.w*h0.w + h1.x*h1.x + h1.y*h1.y + h1.z*h1.z + h1.w*h1.w;
            ah_v = make_uint4(pack_bf2(h0.x, h0.y), pack_bf2(h0.z, h0.w), pack_bf2(h1.x, h1.y), pack_bf2(h1.z, h1.w));

            const uint4 u0 = __ldg(reinterpret_cast<const uint4 *>(n0 + (int64_t)gm * H + col));
            const uint4 u1 = __ldg(reinterpret_cast<const uint4 *>(n1 + (int64_t)gm * H + col));
            auto mix2 = [&](uint32_t a, uint32_t b) -> uint32_t {
                const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a));
                const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&b));
                const float m0v = __fmaf_rn(p1, fb.x, p0 * fa.x);
                const float m1v = __fmaf_rn(p1, fb.y, p0 * fa.y);
                ss_m += m0v * m0v + m1v * m1v;
                return pack_bf2(m0v, m1v);
            };
            am_v = make_uint4(mix2(u0.x, u1.x), mix2(u0.y, u1.y), mix2(u0.z, u1.z), mix2(u0.w, u1.w));
        }
        sm_ah[r_ld][c_ld ^ (r_ld & 7)] = ah_v;
        sm_am[r_ld][c_ld ^ (r_ld & 7)] = am_v;

        if (kt + 1 < num_kt) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            const int ac = (ks * 2 + ldm_k) ^ (ldm_r & 7);
            const int bc = (ks * 2 + b_k_off) ^ (b_r & 7);
            ldmatrix_x4(a0, a1, a2, a3, &sm_ah[ldm_r][ac]);
            ldmatrix_x4(b0, b1, b2, b3, &sm_wh[st][b_r][bc]);
            mma_m16n8k16_bf16(acc_h[0][0], acc_h[0][1], acc_h[0][2], acc_h[0][3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16(acc_h[1][0], acc_h[1][1], acc_h[1][2], acc_h[1][3], a0, a1, a2, a3, b2, b3);

            ldmatrix_x4(a0, a1, a2, a3, &sm_am[ldm_r][ac]);
            ldmatrix_x4(b0, b1, b2, b3, &sm_wm[st][b_r][bc]);
            mma_m16n8k16_bf16(acc_m[0][0], acc_m[0][1], acc_m[0][2], acc_m[0][3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16(acc_m[1][0], acc_m[1][1], acc_m[1][2], acc_m[1][3], a0, a1, a2, a3, b2, b3);
        }
        __syncthreads();
    }

    ss_h += __shfl_xor_sync(0xFFFFFFFFu, ss_h, 4, 8);
    ss_h += __shfl_xor_sync(0xFFFFFFFFu, ss_h, 2, 8);
    ss_h += __shfl_xor_sync(0xFFFFFFFFu, ss_h, 1, 8);
    ss_m += __shfl_xor_sync(0xFFFFFFFFu, ss_m, 4, 8);
    ss_m += __shfl_xor_sync(0xFFFFFFFFu, ss_m, 2, 8);
    ss_m += __shfl_xor_sync(0xFFFFFFFFu, ss_m, 1, 8);
    if (c_ld == 0) {
        const float inv_H = 1.0f / (float)H;
        sm_inv_h[r_ld] = rsqrtf(ss_h * inv_H + eps);
        sm_inv_m[r_ld] = rsqrtf(ss_m * inv_H + eps);
    }
    __syncthreads();

    const int gid = lane >> 2, tid = lane & 3;
    const int row_lo = m0 + gid, row_hi = row_lo + 8;
    const float ih_lo = sm_inv_h[gid],     im_lo = sm_inv_m[gid];
    const float ih_hi = sm_inv_h[gid + 8], im_hi = sm_inv_m[gid + 8];
#pragma unroll
    for (int sn = 0; sn < 2; ++sn) {
        const int col = warp * 16 + sn * 8 + 2 * tid;
        if (row_lo < eff_m) {
            *reinterpret_cast<uint32_t *>(out + (int64_t)row_lo * 64 + col) = pack_bf2(
                acc_h[sn][0] * ih_lo + acc_m[sn][0] * im_lo,
                acc_h[sn][1] * ih_lo + acc_m[sn][1] * im_lo);
        }
        if (row_hi < eff_m) {
            *reinterpret_cast<uint32_t *>(out + (int64_t)row_hi * 64 + col) = pack_bf2(
                acc_h[sn][2] * ih_hi + acc_m[sn][2] * im_hi,
                acc_h[sn][3] * ih_hi + acc_m[sn][3] * im_hi);
        }
    }
}

__launch_bounds__(128, 3)
__global__ void fused_norm_cat_down_3x_kernel(
    const float * __restrict__ hidden,
    const __nv_bfloat16 * __restrict__ n0,
    const __nv_bfloat16 * __restrict__ n1,
    const float * __restrict__ probs,
    const __nv_bfloat16 * __restrict__ w_q,
    const __nv_bfloat16 * __restrict__ w_k,
    const __nv_bfloat16 * __restrict__ w_v,
    __nv_bfloat16 * __restrict__ out_q,
    __nv_bfloat16 * __restrict__ out_k,
    __nv_bfloat16 * __restrict__ out_v,
    const int T, const int H, const int base_s, const int num_streams, const float eps,
    const int32_t * __restrict__ d_active_m
) {
    const int eff_m = (d_active_m != nullptr) ? min(T, max(0, __ldg(d_active_m))) : T;
    const int m0 = blockIdx.x * 16;
    if (m0 >= eff_m) return;

    const int th = threadIdx.x;
    const int warp = th >> 5, lane = th & 31;
    const int r_ld = th >> 3, c_ld = th & 7;
    const int gm = m0 + r_ld;
    const bool valid_r = (gm < eff_m);
    const float pq1 = valid_r ? __ldg(probs + (int64_t)gm * num_streams + base_s + 0) : 0.0f;
    const float pk1 = valid_r ? __ldg(probs + (int64_t)gm * num_streams + base_s + 1) : 0.0f;
    const float pv1 = valid_r ? __ldg(probs + (int64_t)gm * num_streams + base_s + 2) : 0.0f;
    const float pq0 = 1.0f - pq1, pk0 = 1.0f - pk1, pv0 = 1.0f - pv1;

    __shared__ __align__(16) uint4 sm_w[2][64][8];
    __shared__ __align__(16) uint4 sm_ah[16][8];
    __shared__ __align__(16) uint4 sm_am[3][16][8];
    __shared__ float sm_inv_h[16], sm_inv_m[3][16];

    const int num_kt = H >> 6;
    const int w_stride_u4 = (2 * H) >> 3;
    const uint4 * w_ptrs[3] = {
        reinterpret_cast<const uint4 *>(w_q),
        reinterpret_cast<const uint4 *>(w_k),
        reinterpret_cast<const uint4 *>(w_v)
    };
    auto stage_w_half = [&](int st, const uint4 * wp, int k_u4) {
#pragma unroll
        for (int idx = th; idx < 64 * 8; idx += 128) {
            const int nr = idx >> 3, nc = idx & 7;
            cp_async_cg_16(&sm_w[st][nr][nc ^ (nr & 7)], wp + (int64_t)nr * w_stride_u4 + k_u4 + nc);
        }
        cp_async_commit();
    };

    float acc_h[3][2][4];
    float acc_m[3][2][4];
#pragma unroll
    for (int s = 0; s < 3; ++s)
#pragma unroll
        for (int sn = 0; sn < 2; ++sn)
            for (int k = 0; k < 4; ++k) { acc_h[s][sn][k] = 0.0f; acc_m[s][sn][k] = 0.0f; }

    float ss_h = 0.0f, ss_m0 = 0.0f, ss_m1 = 0.0f, ss_m2 = 0.0f;
    const int ldm_r = lane & 15, ldm_k = lane >> 4;
    const int b_r = warp * 16 + ((lane & 16) >> 1) + (lane & 7);
    const int b_k_off = (lane & 8) >> 3;

    stage_w_half(0, w_ptrs[0], 0);

    auto mma_step = [&](int st, const uint4 (&sm_a)[16][8], float (&acc)[2][4]) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            const int ac = (ks * 2 + ldm_k) ^ (ldm_r & 7);
            const int bc = (ks * 2 + b_k_off) ^ (b_r & 7);
            ldmatrix_x4(a0, a1, a2, a3, &sm_a[ldm_r][ac]);
            ldmatrix_x4(b0, b1, b2, b3, &sm_w[st][b_r][bc]);
            mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b2, b3);
        }
    };

#pragma unroll 1
    for (int kt = 0; kt < num_kt; ++kt) {
        const int k_u4 = kt * 8;
        const int km_u4 = (H >> 3) + k_u4;
        stage_w_half(1, w_ptrs[0], km_u4);

        uint4 ah_v = make_uint4(0,0,0,0), am0_v = make_uint4(0,0,0,0), am1_v = make_uint4(0,0,0,0), am2_v = make_uint4(0,0,0,0);
        if (valid_r) {
            const int col = kt * 64 + c_ld * 8;
            const float4 h0 = __ldg(reinterpret_cast<const float4 *>(hidden + (int64_t)gm * H + col));
            const float4 h1 = __ldg(reinterpret_cast<const float4 *>(hidden + (int64_t)gm * H + col + 4));
            ss_h += h0.x*h0.x + h0.y*h0.y + h0.z*h0.z + h0.w*h0.w + h1.x*h1.x + h1.y*h1.y + h1.z*h1.z + h1.w*h1.w;
            ah_v = make_uint4(pack_bf2(h0.x, h0.y), pack_bf2(h0.z, h0.w), pack_bf2(h1.x, h1.y), pack_bf2(h1.z, h1.w));

            const uint4 u0 = __ldg(reinterpret_cast<const uint4 *>(n0 + (int64_t)gm * H + col));
            const uint4 u1 = __ldg(reinterpret_cast<const uint4 *>(n1 + (int64_t)gm * H + col));
            auto mix3_2 = [&](uint32_t a, uint32_t b, uint32_t & o0, uint32_t & o1, uint32_t & o2) {
                const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a));
                const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&b));
                const float qx = __fmaf_rn(pq1, fb.x, pq0 * fa.x), qy = __fmaf_rn(pq1, fb.y, pq0 * fa.y);
                const float kx = __fmaf_rn(pk1, fb.x, pk0 * fa.x), ky = __fmaf_rn(pk1, fb.y, pk0 * fa.y);
                const float vx = __fmaf_rn(pv1, fb.x, pv0 * fa.x), vy = __fmaf_rn(pv1, fb.y, pv0 * fa.y);
                ss_m0 += qx*qx + qy*qy; ss_m1 += kx*kx + ky*ky; ss_m2 += vx*vx + vy*vy;
                o0 = pack_bf2(qx, qy); o1 = pack_bf2(kx, ky); o2 = pack_bf2(vx, vy);
            };
            mix3_2(u0.x, u1.x, am0_v.x, am1_v.x, am2_v.x);
            mix3_2(u0.y, u1.y, am0_v.y, am1_v.y, am2_v.y);
            mix3_2(u0.z, u1.z, am0_v.z, am1_v.z, am2_v.z);
            mix3_2(u0.w, u1.w, am0_v.w, am1_v.w, am2_v.w);
        }
        const int swz_a = c_ld ^ (r_ld & 7);
        sm_ah[r_ld][swz_a] = ah_v;
        sm_am[0][r_ld][swz_a] = am0_v;
        sm_am[1][r_ld][swz_a] = am1_v;
        sm_am[2][r_ld][swz_a] = am2_v;

        cp_async_wait<1>(); __syncthreads();
        mma_step(0, sm_ah, acc_h[0]);
        __syncthreads(); stage_w_half(0, w_ptrs[1], k_u4);

        cp_async_wait<1>(); __syncthreads();
        mma_step(1, sm_am[0], acc_m[0]);
        __syncthreads(); stage_w_half(1, w_ptrs[1], km_u4);

        cp_async_wait<1>(); __syncthreads();
        mma_step(0, sm_ah, acc_h[1]);
        __syncthreads(); stage_w_half(0, w_ptrs[2], k_u4);

        cp_async_wait<1>(); __syncthreads();
        mma_step(1, sm_am[1], acc_m[1]);
        __syncthreads(); stage_w_half(1, w_ptrs[2], km_u4);

        cp_async_wait<1>(); __syncthreads();
        mma_step(0, sm_ah, acc_h[2]);
        __syncthreads();
        if (kt + 1 < num_kt) stage_w_half(0, w_ptrs[0], (kt + 1) * 8);

        if (kt + 1 < num_kt) cp_async_wait<1>(); else cp_async_wait<0>();
        __syncthreads();
        mma_step(1, sm_am[2], acc_m[2]);
        __syncthreads();
    }

    auto red8 = [](float v) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1, 8);
        return v;
    };
    ss_h = red8(ss_h); ss_m0 = red8(ss_m0); ss_m1 = red8(ss_m1); ss_m2 = red8(ss_m2);
    if (c_ld == 0) {
        const float inv_H = 1.0f / (float)H;
        sm_inv_h[r_ld] = rsqrtf(ss_h * inv_H + eps);
        sm_inv_m[0][r_ld] = rsqrtf(ss_m0 * inv_H + eps);
        sm_inv_m[1][r_ld] = rsqrtf(ss_m1 * inv_H + eps);
        sm_inv_m[2][r_ld] = rsqrtf(ss_m2 * inv_H + eps);
    }
    __syncthreads();

    const int gid = lane >> 2, tid = lane & 3;
    const int row_lo = m0 + gid, row_hi = row_lo + 8;
    const float ih_lo = sm_inv_h[gid], ih_hi = sm_inv_h[gid + 8];
    __nv_bfloat16 * outs[3] = {out_q, out_k, out_v};
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        const float im_lo = sm_inv_m[s][gid], im_hi = sm_inv_m[s][gid + 8];
#pragma unroll
        for (int sn = 0; sn < 2; ++sn) {
            const int col = warp * 16 + sn * 8 + 2 * tid;
            if (row_lo < eff_m) {
                *reinterpret_cast<uint32_t *>(outs[s] + (int64_t)row_lo * 64 + col) = pack_bf2(
                    acc_h[s][sn][0] * ih_lo + acc_m[s][sn][0] * im_lo,
                    acc_h[s][sn][1] * ih_lo + acc_m[s][sn][1] * im_lo);
            }
            if (row_hi < eff_m) {
                *reinterpret_cast<uint32_t *>(outs[s] + (int64_t)row_hi * 64 + col) = pack_bf2(
                    acc_h[s][sn][2] * ih_hi + acc_m[s][sn][2] * im_hi,
                    acc_h[s][sn][3] * ih_hi + acc_m[s][sn][3] * im_hi);
            }
        }
    }
}

static inline void ensure_ncd_max_shared() {
    static bool done = false;
    if (done) return;
    cudaFuncSetAttribute((const void *)fused_norm_cat_down_1x_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute((const void *)fused_norm_cat_down_3x_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    done = true;
}

} // namespace inkling2_ncd

__launch_bounds__(256, 4)
__global__ void inkling2_gate_mix_rmsnorm_kernel(
    const float * __restrict__ hidden,
    const __nv_bfloat16 * __restrict__ n0,
    const __nv_bfloat16 * __restrict__ n1,
    const float * __restrict__ probs,
    const __nv_bfloat16 * __restrict__ forget_gain, // [T, 2*H]
    const float * __restrict__ norm_w,              // [H]
    __nv_bfloat16 * __restrict__ out,               // [T, H]
    const int stream_idx,
    const int num_streams,
    const int H,
    const float eps
) {
    __shared__ float sm_warp[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float p1 = probs[(int64_t)row * num_streams + stream_idx];
    const float p0 = 1.0f - p1;

    float mixed_reg[16];
    float ss = 0.0f;
    int idx = 0;
    const __nv_bfloat16 * fg = forget_gain + (int64_t)row * (2 * H);
    for (int c = tid; c < H; c += 256, ++idx) {
        const float h = hidden[(int64_t)row * H + c];
        const float m = p0 * __bfloat162float(n0[(int64_t)row * H + c])
                      + p1 * __bfloat162float(n1[(int64_t)row * H + c]);
        const float f = tanhf(__bfloat162float(fg[c]));
        const float g = tanhf(__bfloat162float(fg[H + c]));
        const float mix = (1.0f - f) * h + g * m;
        mixed_reg[idx] = mix;
        ss += mix * mix;
    }
    const float inv = rsqrtf(block_reduce_sum<8>(ss, sm_warp) / (float)H + eps);
    __nv_bfloat16 * dst = out + (int64_t)row * H;
    idx = 0;
    for (int c = tid; c < H; c += 256, ++idx) {
        dst[c] = __float2bfloat16(mixed_reg[idx] * inv * norm_w[c]);
    }
}

// ---------------------------------------------------------------------------
// 4. Causal k=4 Short Convolutions (Static & Dynamic) + History Commit
// ---------------------------------------------------------------------------
// Batched commit across all N_visits (e.g. 48 visits x 2 roles) in a single kernel launch.
// x_all: [N_visits, T, C], history_pool: [state_rows, N_visits, 2, 3, C] (strided on dim 0).
__launch_bounds__(256, 4)
__global__ void inkling2_sconv_commit_batched_kernel(
    const __nv_bfloat16 * __restrict__ x_all,   // [N_visits, T, C]
    __nv_bfloat16 * __restrict__ history_pool,  // [state_rows, N_visits, 2, 3, C]
    const int32_t * __restrict__ state_rows,    // [B]
    const int32_t * __restrict__ starts,        // [B]
    const int32_t * __restrict__ lengths,       // [B]
    const int32_t * __restrict__ cu_seqlens_q,  // [B + 1]
    const int T,
    const int C,
    const int role_idx,
    const int64_t hist_row_stride,
    const int64_t hist_visit_stride,
    const int64_t hist_role_stride
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    const int v = blockIdx.z;
    if (c >= C) return;

    const int q_len = lengths[b];
    if (q_len <= 0) return;
    const int q_start = cu_seqlens_q[b];
    const int pos0 = starts[b];
    const int srow = state_rows[b];
    const __nv_bfloat16 * x = x_all + (int64_t)v * T * C;
    __nv_bfloat16 * hrow = history_pool
        + (int64_t)srow * hist_row_stride
        + (int64_t)v * hist_visit_stride
        + (int64_t)role_idx * hist_role_stride;

    __nv_bfloat16 old1 = (pos0 >= 2) ? hrow[1 * C + c] : __float2bfloat16(0.0f);
    __nv_bfloat16 old2 = (pos0 >= 1) ? hrow[2 * C + c] : __float2bfloat16(0.0f);

    if (q_len >= 3) {
        hrow[0 * C + c] = x[(int64_t)(q_start + q_len - 3) * C + c];
        hrow[1 * C + c] = x[(int64_t)(q_start + q_len - 2) * C + c];
        hrow[2 * C + c] = x[(int64_t)(q_start + q_len - 1) * C + c];
    } else if (q_len == 2) {
        hrow[0 * C + c] = old2;
        hrow[1 * C + c] = x[(int64_t)(q_start + 0) * C + c];
        hrow[2 * C + c] = x[(int64_t)(q_start + 1) * C + c];
    } else {
        hrow[0 * C + c] = old1;
        hrow[1 * C + c] = old2;
        hrow[2 * C + c] = x[(int64_t)(q_start + 0) * C + c];
    }
}

// Commit last 3 raw inputs of each request into history[state_row, 0..2, C].
template <bool FP32_IN = false>
__launch_bounds__(256, 4)
__global__ void inkling2_sconv_commit_kernel(
    const void * __restrict__ x_raw,            // [T, C] BF16 or FP32
    __nv_bfloat16 * __restrict__ history,       // [state_rows, 3, C] (strided!)
    const int32_t * __restrict__ state_rows,    // [B]
    const int32_t * __restrict__ starts,        // [B]
    const int32_t * __restrict__ lengths,       // [B]
    const int32_t * __restrict__ cu_seqlens_q,  // [B + 1]
    const int C,
    const int64_t hist_row_stride
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C) return;

    const int q_len = lengths[b];
    if (q_len <= 0) return;
    const int q_start = cu_seqlens_q[b];
    const int pos0 = starts[b];
    const int srow = state_rows[b];
    __nv_bfloat16 * hrow = history + (int64_t)srow * hist_row_stride;

    auto ld_x = [&](int tok) -> __nv_bfloat16 {
        if constexpr (FP32_IN) {
            return __float2bfloat16(reinterpret_cast<const float *>(x_raw)[(int64_t)tok * C + c]);
        } else {
            return reinterpret_cast<const __nv_bfloat16 *>(x_raw)[(int64_t)tok * C + c];
        }
    };

    __nv_bfloat16 old1 = (pos0 >= 2) ? hrow[1 * C + c] : __float2bfloat16(0.0f);
    __nv_bfloat16 old2 = (pos0 >= 1) ? hrow[2 * C + c] : __float2bfloat16(0.0f);

    if (q_len >= 3) {
        hrow[0 * C + c] = ld_x(q_start + q_len - 3);
        hrow[1 * C + c] = ld_x(q_start + q_len - 2);
        hrow[2 * C + c] = ld_x(q_start + q_len - 1);
    } else if (q_len == 2) {
        hrow[0 * C + c] = old2;
        hrow[1 * C + c] = ld_x(q_start + 0);
        hrow[2 * C + c] = ld_x(q_start + 1);
    } else { // q_len == 1
        hrow[0 * C + c] = old1;
        hrow[1 * C + c] = old2;
        hrow[2 * C + c] = ld_x(q_start + 0);
    }
}

// ---------------------------------------------------------------------------
// 5. Q/Rel Clip+LogScale & K/V Norm + FP8 E4M3FN Paged/Ring KV Write
// ---------------------------------------------------------------------------
// Q: 1 warp per (token, q_head) for head_dim=128 (4 elems/lane).
__launch_bounds__(128, 8)
__global__ void inkling2_q_clip_logscale_kernel(
    const __nv_bfloat16 * __restrict__ q_in,  // [T, H_q, 128]
    const float * __restrict__ q_scale,       // [H_q, 128]
    const int64_t * __restrict__ positions,   // [T]
    __nv_bfloat16 * __restrict__ q_out,       // [T, H_q, 128]
    const int T,
    const int H_q,
    const float threshold,
    const bool use_log_scale,
    const float log_floor,
    const float log_alpha
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 4 + warp;
    if (idx >= T * H_q) return;

    const int tok = idx / H_q;
    const int h = idx - tok * H_q;
    const int64_t pos = positions[tok];
    if (pos < 0) return;

    const __nv_bfloat16 * qp = q_in + (int64_t)idx * 128;
    const float * sp = q_scale + (int64_t)h * 128;

    float v0 = __bfloat162float(qp[  0 + lane]) * sp[  0 + lane];
    float v1 = __bfloat162float(qp[ 32 + lane]) * sp[ 32 + lane];
    float v2 = __bfloat162float(qp[ 64 + lane]) * sp[ 64 + lane];
    float v3 = __bfloat162float(qp[ 96 + lane]) * sp[ 96 + lane];

    const float ss = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    const float norm = sqrtf(ss);
    float mul = fminf(1.0f, threshold / (norm + 1e-6f));
    if (use_log_scale) {
        const float ratio = fmaxf(1.0f, (float)(pos + 1) / log_floor);
        mul *= (1.0f + log_alpha * logf(ratio));
    }
    __nv_bfloat16 * dst = q_out + (int64_t)idx * 128;
    dst[  0 + lane] = __float2bfloat16(v0 * mul);
    dst[ 32 + lane] = __float2bfloat16(v1 * mul);
    dst[ 64 + lane] = __float2bfloat16(v2 * mul);
    dst[ 96 + lane] = __float2bfloat16(v3 * mul);
}

// Rel: 16 threads (half-warp) per (token, q_head) for d_rel=16.
__launch_bounds__(128, 8)
__global__ void inkling2_rel_clip_logscale_kernel(
    const __nv_bfloat16 * __restrict__ rel_in, // [T, H_q, 16]
    const float * __restrict__ rel_scale,      // [H_q, 16]
    const int64_t * __restrict__ positions,    // [T]
    __nv_bfloat16 * __restrict__ rel_out,      // [T, H_q, 16]
    const int T,
    const int H_q,
    const float threshold,
    const bool use_log_scale,
    const float log_floor,
    const float log_alpha
) {
    const int sub = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int idx = blockIdx.x * 8 + sub;
    if (idx >= T * H_q) return;

    const int tok = idx / H_q;
    const int h = idx - tok * H_q;
    const int64_t pos = positions[tok];
    if (pos < 0) return;

    float v = __bfloat162float(rel_in[(int64_t)idx * 16 + lane]) * rel_scale[(int64_t)h * 16 + lane];
    float ss = v * v;
    ss += __shfl_xor_sync(0xFFFFFFFF, ss, 8, 16);
    ss += __shfl_xor_sync(0xFFFFFFFF, ss, 4, 16);
    ss += __shfl_xor_sync(0xFFFFFFFF, ss, 2, 16);
    ss += __shfl_xor_sync(0xFFFFFFFF, ss, 1, 16);
    float mul = fminf(1.0f, threshold / (sqrtf(ss) + 1e-6f));
    if (use_log_scale) {
        const float ratio = fmaxf(1.0f, (float)(pos + 1) / log_floor);
        mul *= (1.0f + log_alpha * logf(ratio));
    }
    rel_out[(int64_t)idx * 16 + lane] = __float2bfloat16(v * mul);
}

// K L2Clip + V UnweightedRMSNorm -> FP8 E4M3FN written directly to global page OR local ring!
// ring_len == 0 -> global paged cache [N_pages, 128, H_kv, 128] indexed via page_table[req, pos>>7].
// ring_len >  0 -> local ring [state_rows, ring_len, H_kv, 128] indexed via state_rows[req], pos % ring_len.
__launch_bounds__(128, 8)
__global__ void inkling2_kv_prep_write_fp8_kernel(
    const __nv_bfloat16 * __restrict__ k_in, // [T, H_kv, 128]
    const __nv_bfloat16 * __restrict__ v_in, // [T, H_kv, 128]
    uint8_t * __restrict__ k_cache,
    uint8_t * __restrict__ v_cache,
    const int64_t * __restrict__ positions,  // [T]
    const int32_t * __restrict__ req_of_tok, // [T]
    const int32_t * __restrict__ state_rows, // [B]
    const int32_t * __restrict__ page_table, // [B, max_pages] (ignored if ring_len > 0)
    const int T,
    const int H_kv,
    const int max_pages,
    const int ring_len,
    const int64_t k_row_stride,
    const int64_t v_row_stride,
    const float k_threshold,
    const float eps
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 4 + warp;
    if (idx >= T * H_kv) return;

    const int tok = idx / H_kv;
    const int kh = idx - tok * H_kv;
    const int64_t pos = positions[tok];
    if (pos < 0) return;

    const int req = req_of_tok[tok];
    int64_t outer_idx, inner_pos;
    if (ring_len > 0) {
        outer_idx = state_rows[req];
        inner_pos = pos % ring_len;
    } else {
        outer_idx = page_table[(int64_t)req * max_pages + (pos >> 7)];
        inner_pos = pos & (PAGE_TOKENS - 1);
    }

    const __nv_bfloat16 * kp = k_in + (int64_t)idx * 128;
    const __nv_bfloat16 * vp = v_in + (int64_t)idx * 128;

    float k0 = __bfloat162float(kp[  0 + lane]);
    float k1 = __bfloat162float(kp[ 32 + lane]);
    float k2 = __bfloat162float(kp[ 64 + lane]);
    float k3 = __bfloat162float(kp[ 96 + lane]);
    const float k_norm = sqrtf(warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3));
    const float k_mul = fminf(1.0f, k_threshold / (k_norm + 1e-6f));

    float v0 = __bfloat162float(vp[  0 + lane]);
    float v1 = __bfloat162float(vp[ 32 + lane]);
    float v2 = __bfloat162float(vp[ 64 + lane]);
    float v3 = __bfloat162float(vp[ 96 + lane]);
    const float v_inv = rsqrtf(warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) * (1.0f / 128.0f) + eps);

    const int64_t inner_off = (inner_pos * H_kv + kh) * 128;
    uint8_t * kd = k_cache + outer_idx * k_row_stride + inner_off;
    uint8_t * vd = v_cache + outer_idx * v_row_stride + inner_off;
    kd[  0 + lane] = float_to_fp8_e4m3(k0 * k_mul);
    kd[ 32 + lane] = float_to_fp8_e4m3(k1 * k_mul);
    kd[ 64 + lane] = float_to_fp8_e4m3(k2 * k_mul);
    kd[ 96 + lane] = float_to_fp8_e4m3(k3 * k_mul);
    vd[  0 + lane] = float_to_fp8_e4m3(v0 * v_inv);
    vd[ 32 + lane] = float_to_fp8_e4m3(v1 * v_inv);
    vd[ 64 + lane] = float_to_fp8_e4m3(v2 * v_inv);
    vd[ 96 + lane] = float_to_fp8_e4m3(v3 * v_inv);
}

// K4_int4 (group-16 FP8 E4M3 scale, midpoint signed 4-bit) helpers for 128-dim heads.
__device__ __forceinline__ uint8_t quantize_k4_int4_val(float v, float inv_sf) {
    const uint8_t sign = signbit(v) ? 0x8u : 0x0u;
    const int mag = min(7, static_cast<int>(fabsf(v) * inv_sf));
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(mag));
}

__device__ __forceinline__ float dequant_k4_int4_nibble(uint8_t nib, float sf) {
    const float mag = static_cast<float>(nib & 7u) + 0.5f;
    return ((nib & 8u) ? -mag : mag) * sf;
}

__device__ __forceinline__ void quantize_store_k4_group16_warp(
    float val, int chunk_idx, int lane, uint8_t * __restrict__ k_dst, uint8_t * __restrict__ ksf_dst
) {
    float amax = fabsf(val);
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off, 16));
    }
    const uint8_t sf_fp8 = float_to_fp8_e4m3(amax * (1.0f / 7.5f));
    const float sf_q = fp8_e4m3_to_float(sf_fp8);
    const float inv_sf = (sf_q > 0.0f) ? (1.0f / sf_q) : 0.0f;
    const uint8_t nib = quantize_k4_int4_val(val, inv_sf);
    const uint8_t hi = static_cast<uint8_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<int>(nib), 1));
    if ((lane & 1) == 0) {
        k_dst[chunk_idx * 16 + (lane >> 1)] = static_cast<uint8_t>(nib | (hi << 4));
    }
    if ((lane & 15) == 0) {
        ksf_dst[chunk_idx * 2 + (lane >> 4)] = sf_fp8;
    }
}

__device__ __forceinline__ void load_k4_int4_128(
    const uint8_t * __restrict__ kp,
    const uint8_t * __restrict__ ksfp,
    int lane,
    float &k0, float &k1, float &k2, float &k3
) {
    const int half = lane >> 4;
    const int byte_lane = lane >> 1;
    const int shift = (lane & 1) << 2;
    const float sf0 = fp8_e4m3_to_float(ksfp[0 + half]);
    const float sf1 = fp8_e4m3_to_float(ksfp[2 + half]);
    const float sf2 = fp8_e4m3_to_float(ksfp[4 + half]);
    const float sf3 = fp8_e4m3_to_float(ksfp[6 + half]);
    k0 = dequant_k4_int4_nibble((kp[ 0 + byte_lane] >> shift) & 0x0Fu, sf0);
    k1 = dequant_k4_int4_nibble((kp[16 + byte_lane] >> shift) & 0x0Fu, sf1);
    k2 = dequant_k4_int4_nibble((kp[32 + byte_lane] >> shift) & 0x0Fu, sf2);
    k3 = dequant_k4_int4_nibble((kp[48 + byte_lane] >> shift) & 0x0Fu, sf3);
}

// K L2Clip -> K4_int4 (64B nibbles + 8B FP8 scales) + V UnweightedRMSNorm -> FP8 E4M3FN (128B).
__launch_bounds__(128, 8)
__global__ void inkling2_kv_prep_write_k4v8_kernel(
    const __nv_bfloat16 * __restrict__ k_in, // [T, H_kv, 128]
    const __nv_bfloat16 * __restrict__ v_in, // [T, H_kv, 128]
    uint8_t * __restrict__ k_cache,          // [outer, inner, H_kv, 64]
    uint8_t * __restrict__ ksf_cache,        // [outer, inner, H_kv, 8]
    uint8_t * __restrict__ v_cache,          // [outer, inner, H_kv, 128]
    const int64_t * __restrict__ positions,  // [T]
    const int32_t * __restrict__ req_of_tok, // [T]
    const int32_t * __restrict__ state_rows, // [B]
    const int32_t * __restrict__ page_table, // [B, max_pages]
    const int T,
    const int H_kv,
    const int max_pages,
    const int ring_len,
    const int64_t k_row_stride,
    const int64_t ksf_row_stride,
    const int64_t v_row_stride,
    const float k_threshold,
    const float eps
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 4 + warp;
    if (idx >= T * H_kv) return;

    const int tok = idx / H_kv;
    const int kh = idx - tok * H_kv;
    const int64_t pos = positions[tok];
    if (pos < 0) return;

    const int req = req_of_tok[tok];
    int64_t outer_idx, inner_pos;
    if (ring_len > 0) {
        outer_idx = state_rows[req];
        inner_pos = pos % ring_len;
    } else {
        outer_idx = page_table[(int64_t)req * max_pages + (pos >> 7)];
        inner_pos = pos & (PAGE_TOKENS - 1);
    }

    const __nv_bfloat16 * kp = k_in + (int64_t)idx * 128;
    const __nv_bfloat16 * vp = v_in + (int64_t)idx * 128;

    float k0 = __bfloat162float(kp[  0 + lane]);
    float k1 = __bfloat162float(kp[ 32 + lane]);
    float k2 = __bfloat162float(kp[ 64 + lane]);
    float k3 = __bfloat162float(kp[ 96 + lane]);
    const float k_norm = sqrtf(warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3));
    const float k_mul = fminf(1.0f, k_threshold / (k_norm + 1e-6f));

    float v0 = __bfloat162float(vp[  0 + lane]);
    float v1 = __bfloat162float(vp[ 32 + lane]);
    float v2 = __bfloat162float(vp[ 64 + lane]);
    float v3 = __bfloat162float(vp[ 96 + lane]);
    const float v_inv = rsqrtf(warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) * (1.0f / 128.0f) + eps);

    const int64_t slot_h = inner_pos * H_kv + kh;
    uint8_t * kd = k_cache + outer_idx * k_row_stride + slot_h * 64;
    uint8_t * ksfd = ksf_cache + outer_idx * ksf_row_stride + slot_h * 8;
    uint8_t * vd = v_cache + outer_idx * v_row_stride + slot_h * 128;

    quantize_store_k4_group16_warp(k0 * k_mul, 0, lane, kd, ksfd);
    quantize_store_k4_group16_warp(k1 * k_mul, 1, lane, kd, ksfd);
    quantize_store_k4_group16_warp(k2 * k_mul, 2, lane, kd, ksfd);
    quantize_store_k4_group16_warp(k3 * k_mul, 3, lane, kd, ksfd);

    vd[  0 + lane] = float_to_fp8_e4m3(v0 * v_inv);
    vd[ 32 + lane] = float_to_fp8_e4m3(v1 * v_inv);
    vd[ 64 + lane] = float_to_fp8_e4m3(v2 * v_inv);
    vd[ 96 + lane] = float_to_fp8_e4m3(v3 * v_inv);
}

// ---------------------------------------------------------------------------
// 6. SM87 FP8 E4M3FN Inkling-2 Attention (Paged Global & Ring Sliding Window)
// ---------------------------------------------------------------------------
// Decode Split-K kernel (1 CTA = 1 (request, kv_head, split), 4 warps = 128 threads).
// Each warp processes 1/4 of the split's K tokens across ALL G=3 Q heads sharing the KV head,
// loading each FP8 K and V token ONCE from DRAM (3x DRAM bandwidth savings!).
// Uses exact online softmax with sink on split 0 (m = sink, l = 1.0) and (-inf, 0.0) on split > 0.
template <int G>
__launch_bounds__(128, 6)
__global__ void inkling2_attn_decode_fp8_splitk_kernel(
    const __nv_bfloat16 * __restrict__ q_in,      // [B, H_q, 128]
    const __nv_bfloat16 * __restrict__ rel_in,    // [B, H_q, 16]
    const __nv_bfloat16 * __restrict__ rpb_rows,  // [rel_extent, 16]
    const __nv_bfloat16 * __restrict__ sinks,     // [B, H_q]
    const uint8_t * __restrict__ k_cache,
    const uint8_t * __restrict__ v_cache,
    const int32_t * __restrict__ state_rows,      // [B]
    const int32_t * __restrict__ starts,          // [B]
    const int32_t * __restrict__ lengths,         // [B]
    const int32_t * __restrict__ page_table,      // [B, max_pages]
    float * __restrict__ partial_o,               // [B, H_q, num_splits, 128]
    float2 * __restrict__ partial_ml,             // [B, H_q, num_splits] = {m, l}
    const int H_q,
    const int H_kv,
    const int max_pages,
    const int ring_len,
    const int64_t k_row_stride,
    const int64_t v_row_stride,
    const int64_t sink_stride,
    const int window_size,
    const int rel_extent,
    const int num_splits,
    const float qk_scale
) {
    const int kh = blockIdx.x;
    const int split = blockIdx.y;
    const int b = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int q_len = lengths[b];
    if (q_len <= 0) {
        if (warp == 0 && lane == 0) {
            for (int g = 0; g < G; ++g) {
                const int h = kh * G + g;
                partial_ml[((int64_t)b * H_q + h) * num_splits + split] = make_float2(-1e30f, 0.0f);
            }
        }
        return;
    }

    const int pos_q = starts[b] + q_len - 1;
    const int k_min = (window_size > 0) ? max(0, pos_q - window_size + 1) : 0;
    const int k_max = pos_q + 1; // exclusive
    const int k_tot = k_max - k_min;
    const int chunk = (k_tot + num_splits - 1) / num_splits;
    const int s_start = k_min + split * chunk;
    const int s_end = min(k_max, s_start + chunk);

    // Load Q[G][4] and rel[G] (in SMEM for fast 16-elem dot)
    __shared__ float sm_rel[G][REL_RANK];
    __shared__ float sm_out[4][G][128];
    __shared__ float2 sm_ml[4][G];

    float q0[G], q1[G], q2[G], q3[G];
    float o0[G], o1[G], o2[G], o3[G];
    float m_val[G], l_val[G];

#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int h = kh * G + g;
        const __nv_bfloat16 * qp = q_in + ((int64_t)b * H_q + h) * 128;
        q0[g] = __bfloat162float(qp[  0 + lane]) * qk_scale;
        q1[g] = __bfloat162float(qp[ 32 + lane]) * qk_scale;
        q2[g] = __bfloat162float(qp[ 64 + lane]) * qk_scale;
        q3[g] = __bfloat162float(qp[ 96 + lane]) * qk_scale;
        o0[g] = 0.0f; o1[g] = 0.0f; o2[g] = 0.0f; o3[g] = 0.0f;
        if (split == 0 && warp == 0) {
            m_val[g] = __bfloat162float(sinks[(int64_t)b * sink_stride + h]);
            l_val[g] = 1.0f;
        } else {
            m_val[g] = -1e30f;
            l_val[g] = 0.0f;
        }
        if (warp == 0 && lane < REL_RANK) {
            sm_rel[g][lane] = __bfloat162float(rel_in[((int64_t)b * H_q + h) * REL_RANK + lane]);
        }
    }
    __syncthreads();

    const int srow = state_rows[b];
    const int32_t * pt = page_table + (int64_t)b * max_pages;

    for (int p = s_start + warp; p < s_end; p += 4) {
        int64_t outer_idx, inner_pos;
        if (ring_len > 0) {
            outer_idx = srow;
            inner_pos = p % ring_len;
        } else {
            outer_idx = pt[p >> 7];
            inner_pos = p & (PAGE_TOKENS - 1);
        }
        const int64_t inner_off = (inner_pos * H_kv + kh) * 128;
        const uint8_t * kp = k_cache + outer_idx * k_row_stride + inner_off;
        const uint8_t * vp = v_cache + outer_idx * v_row_stride + inner_off;

        const float k0 = fp8_e4m3_to_float(kp[  0 + lane]);
        const float k1 = fp8_e4m3_to_float(kp[ 32 + lane]);
        const float k2 = fp8_e4m3_to_float(kp[ 64 + lane]);
        const float k3 = fp8_e4m3_to_float(kp[ 96 + lane]);

        const float v0 = fp8_e4m3_to_float(vp[  0 + lane]);
        const float v1 = fp8_e4m3_to_float(vp[ 32 + lane]);
        const float v2 = fp8_e4m3_to_float(vp[ 64 + lane]);
        const float v3 = fp8_e4m3_to_float(vp[ 96 + lane]);

        const int dist = pos_q - p;
        const bool has_rpb = (dist >= 0 && dist < rel_extent);
        const float rpb_el = (has_rpb && lane < REL_RANK)
            ? __bfloat162float(__ldg(rpb_rows + (int64_t)dist * REL_RANK + lane)) : 0.0f;

#pragma unroll
        for (int g = 0; g < G; ++g) {
            float dot = q0[g] * k0 + q1[g] * k1 + q2[g] * k2 + q3[g] * k3;
            if (has_rpb) {
                dot += (lane < REL_RANK) ? (sm_rel[g][lane] * rpb_el) : 0.0f;
            }
            const float score = warp_reduce_sum(dot);
            if (score > m_val[g]) {
                const float alpha = (m_val[g] > -1e20f) ? __expf(m_val[g] - score) : 0.0f;
                l_val[g] = __fmaf_rn(l_val[g], alpha, 1.0f);
                o0[g] = __fmaf_rn(o0[g], alpha, v0);
                o1[g] = __fmaf_rn(o1[g], alpha, v1);
                o2[g] = __fmaf_rn(o2[g], alpha, v2);
                o3[g] = __fmaf_rn(o3[g], alpha, v3);
                m_val[g] = score;
            } else {
                const float beta = __expf(score - m_val[g]);
                l_val[g] += beta;
                o0[g] = __fmaf_rn(beta, v0, o0[g]);
                o1[g] = __fmaf_rn(beta, v1, o1[g]);
                o2[g] = __fmaf_rn(beta, v2, o2[g]);
                o3[g] = __fmaf_rn(beta, v3, o3[g]);
            }
        }
    }

    // Reduce across the 4 warps in SMEM
#pragma unroll
    for (int g = 0; g < G; ++g) {
        sm_out[warp][g][  0 + lane] = o0[g];
        sm_out[warp][g][ 32 + lane] = o1[g];
        sm_out[warp][g][ 64 + lane] = o2[g];
        sm_out[warp][g][ 96 + lane] = o3[g];
        if (lane == 0) sm_ml[warp][g] = make_float2(m_val[g], l_val[g]);
    }
    __syncthreads();

    if (warp < G) {
        const int g = warp;
        const int h = kh * G + g;
        float m_tot = -1e30f;
        for (int w = 0; w < 4; ++w) m_tot = fmaxf(m_tot, sm_ml[w][g].x);
        float l_tot = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int w = 0; w < 4; ++w) {
            const float2 ml = sm_ml[w][g];
            if (ml.y > 0.0f) {
                const float sc = expf(ml.x - m_tot);
                l_tot += ml.y * sc;
                a0 += sm_out[w][g][  0 + lane] * sc;
                a1 += sm_out[w][g][ 32 + lane] * sc;
                a2 += sm_out[w][g][ 64 + lane] * sc;
                a3 += sm_out[w][g][ 96 + lane] * sc;
            }
        }
        const int64_t out_idx = ((int64_t)b * H_q + h) * num_splits + split;
        float * dst = partial_o + out_idx * 128;
        dst[  0 + lane] = a0;
        dst[ 32 + lane] = a1;
        dst[ 64 + lane] = a2;
        dst[ 96 + lane] = a3;
        if (lane == 0) partial_ml[out_idx] = make_float2(m_tot, l_tot);
    }
}

__launch_bounds__(128, 8)
__global__ void inkling2_attn_decode_merge_kernel(
    const float * __restrict__ partial_o,    // [B, H_q, num_splits, 128]
    const float2 * __restrict__ partial_ml,  // [B, H_q, num_splits]
    const int32_t * __restrict__ lengths,    // [B]
    __nv_bfloat16 * __restrict__ out,        // [B, H_q, 128]
    const int B,
    const int H_q,
    const int num_splits
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 4 + warp;
    if (idx >= B * H_q) return;

    const int b = idx / H_q;
    __nv_bfloat16 * dst = out + (int64_t)idx * 128;
    if (lengths[b] <= 0) {
        dst[  0 + lane] = __float2bfloat16(0.0f);
        dst[ 32 + lane] = __float2bfloat16(0.0f);
        dst[ 64 + lane] = __float2bfloat16(0.0f);
        dst[ 96 + lane] = __float2bfloat16(0.0f);
        return;
    }

    const int64_t base = (int64_t)idx * num_splits;
    float m_tot = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        const float2 ml = partial_ml[base + s];
        if (ml.y > 0.0f) m_tot = fmaxf(m_tot, ml.x);
    }
    float l_tot = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float2 ml = partial_ml[base + s];
        if (ml.y > 0.0f) {
            const float sc = expf(ml.x - m_tot);
            l_tot += ml.y * sc;
            const float * po = partial_o + (base + s) * 128;
            a0 += po[  0 + lane] * sc;
            a1 += po[ 32 + lane] * sc;
            a2 += po[ 64 + lane] * sc;
            a3 += po[ 96 + lane] * sc;
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    dst[  0 + lane] = __float2bfloat16(a0 * inv_l);
    dst[ 32 + lane] = __float2bfloat16(a1 * inv_l);
    dst[ 64 + lane] = __float2bfloat16(a2 * inv_l);
    dst[ 96 + lane] = __float2bfloat16(a3 * inv_l);
}

// Prefill FP8 GQA attention (1 CTA = 4 query tokens x 1 KV head = 4 warps, 3 Q heads/warp).
// Stages BK=16 K/V tokens in SMEM once across the 4 warps (4x3 = 12 Q-heads reuse every FP8 K/V load!).
template <int G>
__launch_bounds__(128, 4)
__global__ void inkling2_attn_prefill_fp8_kernel(
    const __nv_bfloat16 * __restrict__ q_in,      // [T, H_q, 128]
    const __nv_bfloat16 * __restrict__ rel_in,    // [T, H_q, 16]
    const __nv_bfloat16 * __restrict__ rpb_rows,  // [rel_extent, 16]
    const __nv_bfloat16 * __restrict__ sinks,     // [T, H_q]
    const uint8_t * __restrict__ k_cache,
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
    const int64_t v_row_stride,
    const int window_size,
    const int rel_extent,
    const float qk_scale
) {
    constexpr int BQ = 4;
    constexpr int BK = 16;
    __shared__ float sm_k[BK][128]; // 8 KiB
    __shared__ float sm_v[BK][128]; // 8 KiB
    __shared__ float sm_rel[BQ][G][REL_RANK];

    const int q_tile = blockIdx.x;
    const int kh = blockIdx.y;
    const int b = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int q_len = lengths[b];
    const int q_local = q_tile * BQ + warp;
    const int q_base = cu_seqlens_q[b];
    const int pos_start = starts[b];
    if (q_tile * BQ >= q_len) return;

    const bool q_valid = (q_local < q_len);
    const int tok = q_base + q_local;
    const int pos_q = pos_start + q_local;

    float q0[G], q1[G], q2[G], q3[G];
    float o0[G], o1[G], o2[G], o3[G];
    float m_val[G], l_val[G];

#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int h = kh * G + g;
        if (q_valid) {
            const __nv_bfloat16 * qp = q_in + ((int64_t)tok * H_q + h) * 128;
            q0[g] = __bfloat162float(qp[  0 + lane]) * qk_scale;
            q1[g] = __bfloat162float(qp[ 32 + lane]) * qk_scale;
            q2[g] = __bfloat162float(qp[ 64 + lane]) * qk_scale;
            q3[g] = __bfloat162float(qp[ 96 + lane]) * qk_scale;
            m_val[g] = __bfloat162float(sinks[(int64_t)tok * H_q + h]);
            l_val[g] = 1.0f;
            if (lane < REL_RANK) {
                sm_rel[warp][g][lane] = __bfloat162float(rel_in[((int64_t)tok * H_q + h) * REL_RANK + lane]);
            }
        } else {
            q0[g] = q1[g] = q2[g] = q3[g] = 0.0f;
            m_val[g] = -1e30f;
            l_val[g] = 1.0f;
        }
        o0[g] = o1[g] = o2[g] = o3[g] = 0.0f;
    }

    const int pos_q_min = pos_start + q_tile * BQ;
    const int pos_q_max = pos_start + min(q_len - 1, q_tile * BQ + BQ - 1);
    const int k_start = (window_size > 0) ? max(0, pos_q_min - window_size + 1) : 0;
    const int k_end = pos_q_max + 1;
    const int srow = state_rows[b];
    const int32_t * pt = page_table + (int64_t)b * max_pages;

    for (int kb = k_start; kb < k_end; kb += BK) {
        // Cooperatively load BK=16 FP8 K/V tokens into SMEM (4 warps x 4 iterations x 32 lanes x 4 elems).
        for (int ki = warp; ki < BK; ki += 4) {
            const int p = kb + ki;
            if (p < k_end) {
                int64_t outer_idx, inner_pos;
                if (ring_len > 0) {
                    outer_idx = srow;
                    inner_pos = p % ring_len;
                } else {
                    outer_idx = pt[p >> 7];
                    inner_pos = p & (PAGE_TOKENS - 1);
                }
                const int64_t inner_off = (inner_pos * H_kv + kh) * 128;
                const uint8_t * kp = k_cache + outer_idx * k_row_stride + inner_off;
                const uint8_t * vp = v_cache + outer_idx * v_row_stride + inner_off;
                sm_k[ki][  0 + lane] = fp8_e4m3_to_float(kp[  0 + lane]);
                sm_k[ki][ 32 + lane] = fp8_e4m3_to_float(kp[ 32 + lane]);
                sm_k[ki][ 64 + lane] = fp8_e4m3_to_float(kp[ 64 + lane]);
                sm_k[ki][ 96 + lane] = fp8_e4m3_to_float(kp[ 96 + lane]);
                sm_v[ki][  0 + lane] = fp8_e4m3_to_float(vp[  0 + lane]);
                sm_v[ki][ 32 + lane] = fp8_e4m3_to_float(vp[ 32 + lane]);
                sm_v[ki][ 64 + lane] = fp8_e4m3_to_float(vp[ 64 + lane]);
                sm_v[ki][ 96 + lane] = fp8_e4m3_to_float(vp[ 96 + lane]);
            }
        }
        __syncthreads();

        if (q_valid) {
            const int lim = min(BK, k_end - kb);
            for (int ki = 0; ki < lim; ++ki) {
                const int p = kb + ki;
                const int dist = pos_q - p;
                if (dist < 0 || (window_size > 0 && dist >= window_size)) continue;

                const float k0 = sm_k[ki][  0 + lane];
                const float k1 = sm_k[ki][ 32 + lane];
                const float k2 = sm_k[ki][ 64 + lane];
                const float k3 = sm_k[ki][ 96 + lane];
                const float v0 = sm_v[ki][  0 + lane];
                const float v1 = sm_v[ki][ 32 + lane];
                const float v2 = sm_v[ki][ 64 + lane];
                const float v3 = sm_v[ki][ 96 + lane];

                const bool has_rpb = (dist < rel_extent);
                const float rpb_el = (has_rpb && lane < REL_RANK)
                    ? __bfloat162float(rpb_rows[(int64_t)dist * REL_RANK + lane]) : 0.0f;

#pragma unroll
                for (int g = 0; g < G; ++g) {
                    float dot = q0[g] * k0 + q1[g] * k1 + q2[g] * k2 + q3[g] * k3;
                    if (has_rpb) {
                        dot += (lane < REL_RANK) ? (sm_rel[warp][g][lane] * rpb_el) : 0.0f;
                    }
                    const float score = warp_reduce_sum(dot);
                    const float m_new = fmaxf(m_val[g], score);
                    const float alpha = expf(m_val[g] - m_new);
                    const float beta = expf(score - m_new);
                    l_val[g] = l_val[g] * alpha + beta;
                    o0[g] = o0[g] * alpha + beta * v0;
                    o1[g] = o1[g] * alpha + beta * v1;
                    o2[g] = o2[g] * alpha + beta * v2;
                    o3[g] = o3[g] * alpha + beta * v3;
                    m_val[g] = m_new;
                }
            }
        }
        __syncthreads();
    }

    if (q_valid) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const int h = kh * G + g;
            const float inv_l = 1.0f / l_val[g];
            __nv_bfloat16 * dst = out + ((int64_t)tok * H_q + h) * 128;
            dst[  0 + lane] = __float2bfloat16(o0[g] * inv_l);
            dst[ 32 + lane] = __float2bfloat16(o1[g] * inv_l);
            dst[ 64 + lane] = __float2bfloat16(o2[g] * inv_l);
            dst[ 96 + lane] = __float2bfloat16(o3[g] * inv_l);
        }
    }
}

// Split-K verify FP8 GQA attention (1 CTA = 4 query tokens x 1 KV head x 1 split).
// Shares FP8 K/V loads across 4 query tokens x 3 Q-heads = 12 Q-heads while splitting K across
// num_splits CTAs so short verification blocks (q_len = 2..8) saturate all SMs at long context.
template <int G>
__launch_bounds__(128, 4)
__global__ void inkling2_attn_verify_fp8_splitk_kernel(
    const __nv_bfloat16 * __restrict__ q_in,      // [T, H_q, 128]
    const __nv_bfloat16 * __restrict__ rel_in,    // [T, H_q, 16]
    const __nv_bfloat16 * __restrict__ rpb_rows,  // [rel_extent, 16]
    const __nv_bfloat16 * __restrict__ sinks,     // [T, H_q]
    const uint8_t * __restrict__ k_cache,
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
    const int64_t v_row_stride,
    const int64_t sink_stride,
    const int window_size,
    const int rel_extent,
    const int num_splits,
    const float qk_scale
) {
    constexpr int BQ = 4;
    constexpr int BK = 16;
    __shared__ float sm_k[BK][128];
    __shared__ float sm_v[BK][128];
    __shared__ float sm_rel[BQ][G][REL_RANK];

    const int q_tile = blockIdx.x;
    const int kh = blockIdx.y;
    const int b = blockIdx.z / num_splits;
    const int split = blockIdx.z - b * num_splits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int q_len = lengths[b];
    if (q_tile * BQ >= q_len) return;

    const int q_local = q_tile * BQ + warp;
    const int q_base = cu_seqlens_q[b];
    const int pos_start = starts[b];
    const bool q_valid = (q_local < q_len);
    const int tok = q_base + q_local;
    const int pos_q = pos_start + q_local;

    float q0[G], q1[G], q2[G], q3[G];
    float o0[G], o1[G], o2[G], o3[G];
    float m_val[G], l_val[G];

#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int h = kh * G + g;
        if (q_valid) {
            const __nv_bfloat16 * qp = q_in + ((int64_t)tok * H_q + h) * 128;
            q0[g] = __bfloat162float(qp[  0 + lane]) * qk_scale;
            q1[g] = __bfloat162float(qp[ 32 + lane]) * qk_scale;
            q2[g] = __bfloat162float(qp[ 64 + lane]) * qk_scale;
            q3[g] = __bfloat162float(qp[ 96 + lane]) * qk_scale;
            if (split == 0) {
                m_val[g] = __bfloat162float(sinks[(int64_t)tok * H_q + h]);
                l_val[g] = 1.0f;
            } else {
                m_val[g] = -1e30f;
                l_val[g] = 0.0f;
            }
            if (lane < REL_RANK) {
                sm_rel[warp][g][lane] = __bfloat162float(rel_in[((int64_t)tok * H_q + h) * REL_RANK + lane]);
            }
        } else {
            q0[g] = q1[g] = q2[g] = q3[g] = 0.0f;
            m_val[g] = -1e30f;
            l_val[g] = 0.0f;
        }
        o0[g] = o1[g] = o2[g] = o3[g] = 0.0f;
    }

    const int pos_q_min = pos_start + q_tile * BQ;
    const int pos_q_max = pos_start + min(q_len - 1, q_tile * BQ + BQ - 1);
    const int k_start = (window_size > 0) ? max(0, pos_q_min - window_size + 1) : 0;
    const int k_end = pos_q_max + 1;
    const int k_tot = k_end - k_start;
    const int chunk = (k_tot + num_splits - 1) / num_splits;
    const int s_start = k_start + split * chunk;
    const int s_end = min(k_end, s_start + chunk);

    const int srow = state_rows[b];
    const int32_t * pt = page_table + (int64_t)b * max_pages;

    for (int kb = s_start; kb < s_end; kb += BK) {
        for (int ki = warp; ki < BK; ki += 4) {
            const int p = kb + ki;
            if (p < s_end) {
                int64_t outer_idx, inner_pos;
                if (ring_len > 0) {
                    outer_idx = srow;
                    inner_pos = p % ring_len;
                } else {
                    outer_idx = pt[p >> 7];
                    inner_pos = p & (PAGE_TOKENS - 1);
                }
                const int64_t inner_off = (inner_pos * H_kv + kh) * 128;
                const uint8_t * kp = k_cache + outer_idx * k_row_stride + inner_off;
                const uint8_t * vp = v_cache + outer_idx * v_row_stride + inner_off;
                sm_k[ki][  0 + lane] = fp8_e4m3_to_float(kp[  0 + lane]);
                sm_k[ki][ 32 + lane] = fp8_e4m3_to_float(kp[ 32 + lane]);
                sm_k[ki][ 64 + lane] = fp8_e4m3_to_float(kp[ 64 + lane]);
                sm_k[ki][ 96 + lane] = fp8_e4m3_to_float(kp[ 96 + lane]);
                sm_v[ki][  0 + lane] = fp8_e4m3_to_float(vp[  0 + lane]);
                sm_v[ki][ 32 + lane] = fp8_e4m3_to_float(vp[ 32 + lane]);
                sm_v[ki][ 64 + lane] = fp8_e4m3_to_float(vp[ 64 + lane]);
                sm_v[ki][ 96 + lane] = fp8_e4m3_to_float(vp[ 96 + lane]);
            }
        }
        __syncthreads();

        if (q_valid) {
            const int lim = min(BK, s_end - kb);
            for (int ki = 0; ki < lim; ++ki) {
                const int p = kb + ki;
                const int dist = pos_q - p;
                if (dist < 0 || (window_size > 0 && dist >= window_size)) continue;

                const float k0 = sm_k[ki][  0 + lane];
                const float k1 = sm_k[ki][ 32 + lane];
                const float k2 = sm_k[ki][ 64 + lane];
                const float k3 = sm_k[ki][ 96 + lane];
                const float v0 = sm_v[ki][  0 + lane];
                const float v1 = sm_v[ki][ 32 + lane];
                const float v2 = sm_v[ki][ 64 + lane];
                const float v3 = sm_v[ki][ 96 + lane];

                const bool has_rpb = (dist < rel_extent);
                const float rpb_el = (has_rpb && lane < REL_RANK)
                    ? __bfloat162float(rpb_rows[(int64_t)dist * REL_RANK + lane]) : 0.0f;

#pragma unroll
                for (int g = 0; g < G; ++g) {
                    float dot = q0[g] * k0 + q1[g] * k1 + q2[g] * k2 + q3[g] * k3;
                    if (has_rpb) {
                        dot += (lane < REL_RANK) ? (sm_rel[warp][g][lane] * rpb_el) : 0.0f;
                    }
                    const float score = warp_reduce_sum(dot);
                    const float m_new = fmaxf(m_val[g], score);
                    const float alpha = (m_val[g] > -1e20f) ? expf(m_val[g] - m_new) : 0.0f;
                    const float beta = expf(score - m_new);
                    l_val[g] = l_val[g] * alpha + beta;
                    o0[g] = o0[g] * alpha + beta * v0;
                    o1[g] = o1[g] * alpha + beta * v1;
                    o2[g] = o2[g] * alpha + beta * v2;
                    o3[g] = o3[g] * alpha + beta * v3;
                    m_val[g] = m_new;
                }
            }
        }
        __syncthreads();
    }

    if (q_valid) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const int h = kh * G + g;
            const int64_t out_idx = ((int64_t)tok * H_q + h) * num_splits + split;
            float * dst = partial_o + out_idx * 128;
            dst[  0 + lane] = o0[g];
            dst[ 32 + lane] = o1[g];
            dst[ 64 + lane] = o2[g];
            dst[ 96 + lane] = o3[g];
            if (lane == 0) partial_ml[out_idx] = make_float2(m_val[g], l_val[g]);
        }
    }
}

__launch_bounds__(128, 8)
__global__ void inkling2_attn_verify_merge_kernel(
    const float * __restrict__ partial_o,    // [T, H_q, num_splits, 128]
    const float2 * __restrict__ partial_ml,  // [T, H_q, num_splits]
    const int32_t * __restrict__ cu_seqlens_q, // [B + 1]
    __nv_bfloat16 * __restrict__ out,        // [T, H_q, 128]
    const int T,
    const int B,
    const int H_q,
    const int num_splits
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 4 + warp;
    if (idx >= T * H_q) return;

    const int tok = idx / H_q;
    __nv_bfloat16 * dst = out + (int64_t)idx * 128;
    if (tok >= cu_seqlens_q[B]) {
        dst[  0 + lane] = __float2bfloat16(0.0f);
        dst[ 32 + lane] = __float2bfloat16(0.0f);
        dst[ 64 + lane] = __float2bfloat16(0.0f);
        dst[ 96 + lane] = __float2bfloat16(0.0f);
        return;
    }

    const int64_t base = (int64_t)idx * num_splits;
    float m_tot = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        const float2 ml = partial_ml[base + s];
        if (ml.y > 0.0f) m_tot = fmaxf(m_tot, ml.x);
    }
    float l_tot = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float2 ml = partial_ml[base + s];
        if (ml.y > 0.0f) {
            const float sc = expf(ml.x - m_tot);
            l_tot += ml.y * sc;
            const float * po = partial_o + (base + s) * 128;
            a0 += po[  0 + lane] * sc;
            a1 += po[ 32 + lane] * sc;
            a2 += po[ 64 + lane] * sc;
            a3 += po[ 96 + lane] * sc;
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    dst[  0 + lane] = __float2bfloat16(a0 * inv_l);
    dst[ 32 + lane] = __float2bfloat16(a1 * inv_l);
    dst[ 64 + lane] = __float2bfloat16(a2 * inv_l);
    dst[ 96 + lane] = __float2bfloat16(a3 * inv_l);
}

// ---------------------------------------------------------------------------
// 7. Top-8 Sigmoid+Bias Router, Sigmoid Head Gate, and Logit Softcap
// ---------------------------------------------------------------------------
// 1 warp per token for E=128 experts (4 experts per lane).
template <typename LogitT>
__launch_bounds__(128, 8)
__global__ void inkling2_topk8_router_kernel(
    const LogitT * __restrict__ logits, // [T, 128] BF16 or FP32
    const float * __restrict__ bias,    // [128]
    int32_t * __restrict__ topk_ids,    // [T, 8]
    float * __restrict__ topk_weights,  // [T, 8]
    const int T,
    const float route_scale,
    const int32_t * __restrict__ d_active_m = nullptr
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.x * 4 + warp;
    if (tok >= T) return;
    if (d_active_m != nullptr && tok >= d_active_m[0]) {
        if (lane < 8) {
            topk_ids[(int64_t)tok * 8 + lane] = -1;
            topk_weights[(int64_t)tok * 8 + lane] = 0.0f;
        }
        return;
    }

    const LogitT * lp = logits + (int64_t)tok * 128;
    float s[4], sb[4];
    int idx[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = i * 32 + lane;
        float logit_f;
        if constexpr (std::is_same_v<LogitT, __nv_bfloat16>) {
            logit_f = __bfloat162float(__ldg(lp + e));
        } else {
            logit_f = __ldg(lp + e);
        }
        const float sig = 1.0f / (1.0f + expf(-logit_f));
        s[i] = sig;
        sb[i] = sig + bias[e];
        idx[i] = e;
    }

    int chosen_id[8];
    float chosen_s[8];
    float sum_s = 0.0f;

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float best_v = -1e30f;
        int best_e = 0;
        float best_s = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (sb[i] > best_v || (sb[i] == best_v && idx[i] < best_e)) {
                best_v = sb[i];
                best_e = idx[i];
                best_s = s[i];
            }
        }
        // Warp-wide argmax
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFF, best_v, off, 32);
            const int oe   = __shfl_xor_sync(0xFFFFFFFF, best_e, off, 32);
            const float os = __shfl_xor_sync(0xFFFFFFFF, best_s, off, 32);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
                best_s = os;
            }
        }
        chosen_id[k] = best_e;
        chosen_s[k] = best_s;
        sum_s += best_s;
        // Mask out chosen expert across lanes
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (idx[i] == best_e) sb[i] = -1e30f;
        }
    }

    if (lane < 8) {
        const float inv = route_scale / (sum_s + 1e-20f);
        topk_ids[(int64_t)tok * 8 + lane] = chosen_id[lane];
        topk_weights[(int64_t)tok * 8 + lane] = chosen_s[lane] * inv;
    }
}

__launch_bounds__(256, 4)
__global__ void inkling2_sigmoid_gate_bf16_kernel(
    const __nv_bfloat16 * __restrict__ x,
    const __nv_bfloat16 * __restrict__ gate,
    __nv_bfloat16 * __restrict__ out,
    const int64_t n
) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float xv = __bfloat162float(x[i]);
    const float gv = __bfloat162float(gate[i]);
    out[i] = __float2bfloat16(xv / (1.0f + __expf(-gv)));
}

__launch_bounds__(256, 4)
__global__ void inkling2_softcap_fp32_kernel(
    const __nv_bfloat16 * __restrict__ src, // [M, V_in]
    float * __restrict__ dst,               // [M, V_out]
    const int M,
    const int V_in,
    const int V_out,
    const float cap
) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    const int row = blockIdx.y;
    if (col >= V_out || row >= M) return;
    const float x = __bfloat162float(src[(int64_t)row * V_in + col]);
    const float z = __fdividef(x, cap);
    const float az = fabsf(z);
    // Avoid CUDA 13.2 --use_fast_math tanh.approx.f32 (~7.5e-6 * cap > 1e-4) while staying branchless.
    const float e2 = exp2f(-2.8853900817779268f * az);
    const float th = (az < 1e-4f) ? z : copysignf((1.0f - e2) / (1.0f + e2), z);
    dst[(int64_t)row * V_out + col] = cap * th;
}

__launch_bounds__(256, 4)
__global__ void inkling2_rmsnorm_bf16_kernel(
    const __nv_bfloat16 * __restrict__ x,
    const float * __restrict__ weight,
    __nv_bfloat16 * __restrict__ out,
    const int H,
    const float eps
) {
    __shared__ float sm_warp[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int c = tid; c < H; c += 256) {
        const float v = __bfloat162float(x[(int64_t)row * H + c]);
        ss += v * v;
    }
    const float inv = rsqrtf(block_reduce_sum<8>(ss, sm_warp) / (float)H + eps);
    for (int c = tid; c < H; c += 256) {
        out[(int64_t)row * H + c] = __float2bfloat16(__bfloat162float(x[(int64_t)row * H + c]) * inv * weight[c]);
    }
}

// ---------------------------------------------------------------------------
// 8. Fused Graph-Node & Cubin-Reduction Kernels (SM87 Zero-Waste)
// ---------------------------------------------------------------------------
// Single-launch fused Q(strided from qg) + Rel clip+logscale + K4_int4 + FP8-V write (vectorized uint2/float4/uint32_t).
__launch_bounds__(128, 6)
__global__ void inkling2_qkv_prep_write_k4v8_fused_kernel(
    const __nv_bfloat16 * __restrict__ qg_in,   // [T, qg_stride] (Q occupies [0..H_q*128))
    const float * __restrict__ q_scale,         // [H_q, 128]
    const __nv_bfloat16 * __restrict__ rel_in,  // [T, H_q, 16]
    const float * __restrict__ rel_scale,       // [H_q, 16]
    const __nv_bfloat16 * __restrict__ k_in,    // [T, H_kv, 128]
    const __nv_bfloat16 * __restrict__ v_in,    // [T, H_kv, 128]
    __nv_bfloat16 * __restrict__ q_out,         // [T, H_q, 128]
    __nv_bfloat16 * __restrict__ rel_out,       // [T, H_q, 16]
    uint8_t * __restrict__ k_cache,             // [outer, inner, H_kv, 64]
    uint8_t * __restrict__ ksf_cache,           // [outer, inner, H_kv, 8]
    uint8_t * __restrict__ v_cache,             // [outer, inner, H_kv, 128]
    const int64_t * __restrict__ positions,     // [T]
    const int32_t * __restrict__ req_of_tok,    // [T]
    const int32_t * __restrict__ state_rows,    // [B]
    const int32_t * __restrict__ page_table,    // [B, max_pages]
    const int T,
    const int H_q,
    const int H_kv,
    const int64_t qg_stride,
    const int64_t rel_stride,
    const int max_pages,
    const int ring_len,
    const int64_t k_row_stride,
    const int64_t ksf_row_stride,
    const int64_t v_row_stride,
    const float qk_threshold,
    const float rel_threshold,
    const bool use_log_scale,
    const float log_floor,
    const float log_alpha,
    const float eps
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 4 + warp;
    const int n_q = T * H_q;
    const int n_tot = n_q + T * H_kv;
    if (idx >= n_tot) return;

    if (idx < n_q) {
        const int tok = idx / H_q;
        const int h = idx - tok * H_q;
        const int64_t pos = __ldg(positions + tok);
        if (pos < 0) return;

        float log_mul = 1.0f;
        if (use_log_scale) {
            const float ratio = fmaxf(1.0f, (float)(pos + 1) / log_floor);
            log_mul = 1.0f + log_alpha * logf(ratio);
        }

        const uint2 qv = __ldg(reinterpret_cast<const uint2 *>(qg_in + (int64_t)tok * qg_stride + (int64_t)h * 128) + lane);
        const float4 sv = __ldg(reinterpret_cast<const float4 *>(q_scale + (int64_t)h * 128) + lane);
        const __nv_bfloat162 * qb = reinterpret_cast<const __nv_bfloat162 *>(&qv);
        const float2 q01 = __bfloat1622float2(qb[0]);
        const float2 q23 = __bfloat1622float2(qb[1]);
        const float v0 = q01.x * sv.x;
        const float v1 = q01.y * sv.y;
        const float v2 = q23.x * sv.z;
        const float v3 = q23.y * sv.w;
        const float q_norm = sqrtf(warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3));
        const float q_mul = fminf(1.0f, qk_threshold / (q_norm + 1e-6f)) * log_mul;
        uint2 qout_v;
        __nv_bfloat162 * qob = reinterpret_cast<__nv_bfloat162 *>(&qout_v);
        qob[0] = __floats2bfloat162_rn(v0 * q_mul, v1 * q_mul);
        qob[1] = __floats2bfloat162_rn(v2 * q_mul, v3 * q_mul);
        reinterpret_cast<uint2 *>(q_out + (int64_t)idx * 128)[lane] = qout_v;

        float rv = (lane < REL_RANK)
            ? (__bfloat162float(__ldg(rel_in + (int64_t)tok * rel_stride + (int64_t)h * REL_RANK + lane)) * __ldg(rel_scale + (int64_t)h * REL_RANK + lane))
            : 0.0f;
        float rss = rv * rv;
        rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 8, 16);
        rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 4, 16);
        rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 2, 16);
        rss += __shfl_xor_sync(0xFFFFFFFFu, rss, 1, 16);
        if (lane < REL_RANK) {
            const float r_mul = fminf(1.0f, rel_threshold / (sqrtf(rss) + 1e-6f)) * log_mul;
            rel_out[(int64_t)idx * REL_RANK + lane] = __float2bfloat16(rv * r_mul);
        }
    } else {
        const int kv_idx = idx - n_q;
        const int tok = kv_idx / H_kv;
        const int kh = kv_idx - tok * H_kv;
        const int64_t pos = __ldg(positions + tok);
        if (pos < 0) return;

        const int req = __ldg(req_of_tok + tok);
        int64_t outer_idx, inner_pos;
        if (ring_len > 0) {
            outer_idx = __ldg(state_rows + req);
            inner_pos = pos % ring_len;
        } else {
            outer_idx = __ldg(page_table + (int64_t)req * max_pages + (pos >> 7));
            inner_pos = pos & (PAGE_TOKENS - 1);
        }

        const uint2 kv = __ldg(reinterpret_cast<const uint2 *>(k_in + (int64_t)kv_idx * 128) + lane);
        const uint2 vv = __ldg(reinterpret_cast<const uint2 *>(v_in + (int64_t)kv_idx * 128) + lane);
        const __nv_bfloat162 * kb = reinterpret_cast<const __nv_bfloat162 *>(&kv);
        const __nv_bfloat162 * vb = reinterpret_cast<const __nv_bfloat162 *>(&vv);
        const float2 k01 = __bfloat1622float2(kb[0]);
        const float2 k23 = __bfloat1622float2(kb[1]);
        const float2 v01 = __bfloat1622float2(vb[0]);
        const float2 v23 = __bfloat1622float2(vb[1]);
        const float k_norm = sqrtf(warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y));
        const float k_mul = fminf(1.0f, qk_threshold / (k_norm + 1e-6f));
        const float v_inv = rsqrtf(warp_reduce_sum(v01.x * v01.x + v01.y * v01.y + v23.x * v23.x + v23.y * v23.y) * (1.0f / 128.0f) + eps);

        const int64_t slot_h = inner_pos * H_kv + kh;
        uint8_t * kd = k_cache + outer_idx * k_row_stride + slot_h * 64;
        uint8_t * ksfd = ksf_cache + outer_idx * ksf_row_stride + slot_h * 8;
        uint8_t * vd = v_cache + outer_idx * v_row_stride + slot_h * 128;

        // Exact K4_int4 group-16 quantization (4 contiguous lanes = 16 elements = 1 group, 100% bit-exact!)
        const float s0 = k01.x * k_mul, s1 = k01.y * k_mul, s2 = k23.x * k_mul, s3 = k23.y * k_mul;
        float amax = fmaxf(fmaxf(fabsf(s0), fabsf(s1)), fmaxf(fabsf(s2), fabsf(s3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
        const uint8_t sf_fp8 = float_to_fp8_e4m3(amax * (1.0f / 7.5f));
        const float sf_q = fp8_e4m3_to_float(sf_fp8);
        const float inv_sf = (sf_q > 0.0f) ? (1.0f / sf_q) : 0.0f;
        const uint8_t n0 = quantize_k4_int4_val(s0, inv_sf);
        const uint8_t n1 = quantize_k4_int4_val(s1, inv_sf);
        const uint8_t n2 = quantize_k4_int4_val(s2, inv_sf);
        const uint8_t n3 = quantize_k4_int4_val(s3, inv_sf);
        const uint16_t pk2 = static_cast<uint16_t>(
            static_cast<uint32_t>(n0 | (n1 << 4)) | (static_cast<uint32_t>(n2 | (n3 << 4)) << 8)
        );
        reinterpret_cast<uint16_t *>(kd)[lane] = pk2;
        if ((lane & 3) == 0) {
            ksfd[lane >> 2] = sf_fp8;
        }

        const uint32_t vpk = static_cast<uint32_t>(float_to_fp8_e4m3(v01.x * v_inv))
                           | (static_cast<uint32_t>(float_to_fp8_e4m3(v01.y * v_inv)) << 8)
                           | (static_cast<uint32_t>(float_to_fp8_e4m3(v23.x * v_inv)) << 16)
                           | (static_cast<uint32_t>(float_to_fp8_e4m3(v23.y * v_inv)) << 24);
        reinterpret_cast<uint32_t *>(vd)[lane] = vpk;
    }
}

// Token-parallel vectorized sconv_static for prefill (T >= 128, even C, BF16 or FP32 input, 0 spills, bit-exact)
template <bool FP32_IN = false>
__launch_bounds__(256, 4)
__global__ void inkling2_sconv_static_prefill_vec2_kernel(
    const void * __restrict__ x_raw,
    const float * __restrict__ weight,
    const __nv_bfloat16 * __restrict__ history,
    const int32_t * __restrict__ state_rows,
    const int32_t * __restrict__ starts,
    const int32_t * __restrict__ lengths,
    const int32_t * __restrict__ cu_seqlens_q,
    __nv_bfloat16 * __restrict__ out,
    const int C,
    const int64_t hist_row_stride,
    const int T,
    const int B
) {
    constexpr float INV_SQRT_5 = 0.4472135954999579f;
    const int c2 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (c2 + 1 >= C) return;
    const int b = blockIdx.z;
    const int q_len = lengths[b];
    const int t0 = blockIdx.y * 16;

    if (t0 < q_len) {
        const int q_start = cu_seqlens_q[b];
        const int pos0 = starts[b];
        const int srow = state_rows[b];
        const int t_end = min(q_len, t0 + 16);

        const float4 wa = __ldg(reinterpret_cast<const float4 *>(weight) + c2);
        const float4 wb = __ldg(reinterpret_cast<const float4 *>(weight) + c2 + 1);
        const float wa3 = wa.w + 1.0f, wb3 = wb.w + 1.0f;
        const __nv_bfloat16 * hrow = history + (int64_t)srow * hist_row_stride;

        auto ld_x_pair = [&](int tok) -> float2 {
            if constexpr (FP32_IN) {
                const float2 f = __ldg(reinterpret_cast<const float2 *>(reinterpret_cast<const float *>(x_raw) + (int64_t)tok * C + c2));
                return __bfloat1622float2(__floats2bfloat162_rn(f.x, f.y));
            } else {
                return __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162 *>(reinterpret_cast<const __nv_bfloat16 *>(x_raw) + (int64_t)tok * C + c2)));
            }
        };

        auto load_pair = [&](int i) -> float2 {
            if (i >= 0) return ld_x_pair(q_start + i);
            if (pos0 + i >= 0) {
                return __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162 *>(hrow + (int64_t)(3 + i) * C + c2)));
            }
            return make_float2(0.0f, 0.0f);
        };

        float2 vm3 = load_pair(t0 - 3);
        float2 vm2 = load_pair(t0 - 2);
        float2 vm1 = load_pair(t0 - 1);
        for (int i = t0; i < t_end; ++i) {
            const float2 v0 = ld_x_pair(q_start + i);
            const float sa = __fmaf_rn(wa.x, vm3.x, __fmaf_rn(wa.y, vm2.x, __fmaf_rn(wa.z, vm1.x, wa3 * v0.x))) * INV_SQRT_5;
            const float sb = __fmaf_rn(wb.x, vm3.y, __fmaf_rn(wb.y, vm2.y, __fmaf_rn(wb.z, vm1.y, wb3 * v0.y))) * INV_SQRT_5;
            *reinterpret_cast<__nv_bfloat162 *>(out + (int64_t)(q_start + i) * C + c2) = __floats2bfloat162_rn(sa, sb);
            vm3 = vm2; vm2 = vm1; vm1 = v0;
        }
    }
    if (b == 0) {
        const int active_t = cu_seqlens_q[B];
        const int z0 = max(active_t, t0);
        const int z1 = min(T, t0 + 16);
        for (int tok = z0; tok < z1; ++tok) {
            *reinterpret_cast<__nv_bfloat162 *>(out + (int64_t)tok * C + c2) = __floats2bfloat162_rn(0.0f, 0.0f);
        }
    }
}

// Strided sigmoid head gate reading gate directly from qg[tok, q_width + col].
__launch_bounds__(256, 4)
__global__ void inkling2_sigmoid_gate_strided_bf16_kernel(
    const __nv_bfloat16 * __restrict__ x,   // [T, W]
    const __nv_bfloat16 * __restrict__ qg,  // [T, 2*W]
    __nv_bfloat16 * __restrict__ out,       // [T, W]
    const int T,
    const int W
) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t)T * W) return;
    const int tok = (int)(i / W);
    const int col = (int)(i - (int64_t)tok * W);
    const float xv = __bfloat162float(x[i]);
    const float gv = __bfloat162float(qg[(int64_t)tok * (2 * W) + W + col]);
    out[i] = __float2bfloat16(xv / (1.0f + __expf(-gv)));
}

__launch_bounds__(256, 4)
__global__ void inkling2_sigmoid_gate_strided_bf16_vec8_kernel(
    const uint4 * __restrict__ x,   // [T, W/8]
    const uint4 * __restrict__ qg,  // [T, 2*W/8]
    uint4 * __restrict__ out,       // [T, W/8]
    const int vec_w,
    const int32_t * __restrict__ d_active_m = nullptr
) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (col >= vec_w) return;
    const int tok = blockIdx.y;
    if (d_active_m != nullptr && tok >= d_active_m[0]) return;
    const uint4 xv = x[(int64_t)tok * vec_w + col];
    const uint4 gv = qg[(int64_t)tok * (2 * vec_w) + vec_w + col];
    auto apply2 = [](const uint32_t xw, const uint32_t gw) -> uint32_t {
        const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&xw));
        const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gw));
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(
            xf.x / (1.0f + __expf(-gf.x)),
            xf.y / (1.0f + __expf(-gf.y))
        );
        return *reinterpret_cast<const uint32_t *>(&b2);
    };
    out[(int64_t)tok * vec_w + col] = make_uint4(
        apply2(xv.x, gv.x), apply2(xv.y, gv.y), apply2(xv.z, gv.z), apply2(xv.w, gv.w)
    );
}

// Fused BF16 residual additions (exact FP32 accumulation -> BF16; uint4 vec8 + optional d_active_m).
__launch_bounds__(256, 4)
__global__ void inkling2_add2_bf16_kernel(
    const __nv_bfloat16 * __restrict__ a,
    const __nv_bfloat16 * __restrict__ b,
    __nv_bfloat16 * __restrict__ out,
    const int64_t n
) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

__launch_bounds__(256, 4)
__global__ void inkling2_add2_bf16_vec8_kernel(
    const uint4 * __restrict__ a,
    const uint4 * __restrict__ b,
    uint4 * __restrict__ out,
    const int32_t * __restrict__ d_active_m,
    const int T,
    const int vec_w
) {
    const int lim_m = (d_active_m != nullptr) ? min(d_active_m[0], T) : T;
    const int64_t lim = (int64_t)lim_m * vec_w;
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= lim) return;
    const uint4 av = __ldg(a + i);
    const uint4 bv = __ldg(b + i);
    auto ap2 = [](uint32_t x, uint32_t y) -> uint32_t {
        const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x));
        const float2 fy = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&y));
        const __nv_bfloat162 r = __floats2bfloat162_rn(fx.x + fy.x, fx.y + fy.y);
        return *reinterpret_cast<const uint32_t *>(&r);
    };
    out[i] = make_uint4(ap2(av.x, bv.x), ap2(av.y, bv.y), ap2(av.z, bv.z), ap2(av.w, bv.w));
}

__launch_bounds__(256, 4)
__global__ void inkling2_add3_bf16_kernel(
    const __nv_bfloat16 * __restrict__ a,
    const __nv_bfloat16 * __restrict__ b,
    const __nv_bfloat16 * __restrict__ c,
    __nv_bfloat16 * __restrict__ out,
    const int64_t n
) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]) + __bfloat162float(c[i]));
}

__launch_bounds__(256, 4)
__global__ void inkling2_add3_bf16_vec8_kernel(
    const uint4 * __restrict__ a,
    const uint4 * __restrict__ b,
    const uint4 * __restrict__ c,
    uint4 * __restrict__ out,
    const int32_t * __restrict__ d_active_m,
    const int T,
    const int vec_w
) {
    const int lim_m = (d_active_m != nullptr) ? min(d_active_m[0], T) : T;
    const int64_t lim = (int64_t)lim_m * vec_w;
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= lim) return;
    const uint4 av = __ldg(a + i);
    const uint4 bv = __ldg(b + i);
    const uint4 cv = __ldg(c + i);
    auto ap3 = [](uint32_t x, uint32_t y, uint32_t z) -> uint32_t {
        const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x));
        const float2 fy = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&y));
        const float2 fz = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&z));
        const __nv_bfloat162 r = __floats2bfloat162_rn(fx.x + fy.x + fz.x, fx.y + fy.y + fz.y);
        return *reinterpret_cast<const uint32_t *>(&r);
    };
    out[i] = make_uint4(ap3(av.x, bv.x, cv.x), ap3(av.y, bv.y, cv.y), ap3(av.z, bv.z, cv.z), ap3(av.w, bv.w, cv.w));
}

// Multi-CTA float4/uint4-vectorized weight-shared router GEMV for T <= 8 (E = 128).
// Grid: (16,), Block: 256 (8 warps = 8 experts/CTA -> 128 experts across 16 CTAs).
// Reads weight[e, H] ONCE across all M tokens via 16B loads (BF16 weight cuts DRAM 2x, bit-exact!).
template <int M, bool BF16_W = false>
__launch_bounds__(256, 4)
__global__ void inkling2_router_gemv_multi_cta_kernel(
    const __nv_bfloat16 * __restrict__ x,      // [M, H]
    const void * __restrict__ weight,          // [128, H] FP32 or BF16
    float * __restrict__ logits,               // [M, 128]
    const int H
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.x * 8 + warp;
    if (e >= 128) return;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if constexpr (BF16_W) {
        const int h8 = H >> 3;
        const uint4 * w8 = reinterpret_cast<const uint4 *>(
            reinterpret_cast<const __nv_bfloat16 *>(weight) + (int64_t)e * H
        );
        for (int i = lane; i < h8; i += 32) {
            const uint4 wv = __ldg(w8 + i);
            const __nv_bfloat162 * wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
            const float2 wf0 = __bfloat1622float2(wb[0]);
            const float2 wf1 = __bfloat1622float2(wb[1]);
            const float2 wf2 = __bfloat1622float2(wb[2]);
            const float2 wf3 = __bfloat1622float2(wb[3]);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4 *>(x + (int64_t)m * H) + i);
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
        }
    } else {
        const int h4 = H >> 2;
        const float4 * w4 = reinterpret_cast<const float4 *>(
            reinterpret_cast<const float *>(weight) + (int64_t)e * H
        );
        for (int i = lane; i < h4; i += 32) {
            const float4 wv = __ldg(w4 + i);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint2 xv = __ldg(reinterpret_cast<const uint2 *>(x + (int64_t)m * H) + i);
                const __nv_bfloat162 * xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);
                const float2 f0 = __bfloat1622float2(xb[0]);
                const float2 f1 = __bfloat1622float2(xb[1]);
                acc[m] = __fmaf_rn(f0.x, wv.x, acc[m]);
                acc[m] = __fmaf_rn(f0.y, wv.y, acc[m]);
                acc[m] = __fmaf_rn(f1.x, wv.z, acc[m]);
                acc[m] = __fmaf_rn(f1.y, wv.w, acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] = warp_reduce_sum(acc[m]);
        if (lane == 0) logits[(int64_t)m * 128 + e] = acc[m];
    }
}

// Fused BF16-input x (FP32 or BF16)-weight Top-8 sigmoid+bias router (used for prefill T > 8).
// Grid: (T,), Block: 256 (8 warps, 16 experts/warp, SMEM caches FP32 x[H], 16B weight loads).
template <bool BF16_W = false>
__launch_bounds__(256, 4)
__global__ void inkling2_bf16_router_topk8_kernel(
    const __nv_bfloat16 * __restrict__ x,      // [T, H]
    const void * __restrict__ weight,          // [128, H] FP32 or BF16
    const float * __restrict__ bias,           // [128]
    int32_t * __restrict__ topk_ids,           // [T, 8]
    float * __restrict__ topk_weights,         // [T, 8]
    const int H,
    const float route_scale
) {
    extern __shared__ float sm_buf[];          // sm_x[H] + sm_logits[128]
    float * sm_x = sm_buf;
    float * sm_logits = sm_buf + H;

    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16 * xp = x + (int64_t)tok * H;
    for (int k = tid; k < H; k += 256) {
        sm_x[k] = __bfloat162float(xp[k]);
    }
    __syncthreads();

    if constexpr (BF16_W) {
        if ((H & 7) == 0) {
            const int h8 = H >> 3;
            const float4 * sm_x4 = reinterpret_cast<const float4 *>(sm_x);
            for (int e = warp; e < 128; e += 8) {
                const uint4 * w8 = reinterpret_cast<const uint4 *>(
                    reinterpret_cast<const __nv_bfloat16 *>(weight) + (int64_t)e * H
                );
                float acc = 0.0f;
                for (int i = lane; i < h8; i += 32) {
                    const float4 x0 = sm_x4[2 * i + 0];
                    const float4 x1 = sm_x4[2 * i + 1];
                    const uint4 wv = __ldg(w8 + i);
                    const __nv_bfloat162 * wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
                    const float2 wf0 = __bfloat1622float2(wb[0]);
                    const float2 wf1 = __bfloat1622float2(wb[1]);
                    const float2 wf2 = __bfloat1622float2(wb[2]);
                    const float2 wf3 = __bfloat1622float2(wb[3]);
                    acc = __fmaf_rn(x0.x, wf0.x, acc);
                    acc = __fmaf_rn(x0.y, wf0.y, acc);
                    acc = __fmaf_rn(x0.z, wf1.x, acc);
                    acc = __fmaf_rn(x0.w, wf1.y, acc);
                    acc = __fmaf_rn(x1.x, wf2.x, acc);
                    acc = __fmaf_rn(x1.y, wf2.y, acc);
                    acc = __fmaf_rn(x1.z, wf3.x, acc);
                    acc = __fmaf_rn(x1.w, wf3.y, acc);
                }
                acc = warp_reduce_sum(acc);
                if (lane == 0) sm_logits[e] = acc;
            }
        } else {
            for (int e = warp; e < 128; e += 8) {
                const __nv_bfloat16 * wp = reinterpret_cast<const __nv_bfloat16 *>(weight) + (int64_t)e * H;
                float acc = 0.0f;
                for (int k = lane; k < H; k += 32) {
                    acc += sm_x[k] * __bfloat162float(wp[k]);
                }
                acc = warp_reduce_sum(acc);
                if (lane == 0) sm_logits[e] = acc;
            }
        }
    } else if ((H & 3) == 0) {
        const int h4 = H >> 2;
        const float4 * sm_x4 = reinterpret_cast<const float4 *>(sm_x);
        for (int e = warp; e < 128; e += 8) {
            const float4 * w4 = reinterpret_cast<const float4 *>(
                reinterpret_cast<const float *>(weight) + (int64_t)e * H
            );
            float acc = 0.0f;
            for (int i = lane; i < h4; i += 32) {
                const float4 xv = sm_x4[i];
                const float4 wv = __ldg(w4 + i);
                acc = __fmaf_rn(xv.x, wv.x, acc);
                acc = __fmaf_rn(xv.y, wv.y, acc);
                acc = __fmaf_rn(xv.z, wv.z, acc);
                acc = __fmaf_rn(xv.w, wv.w, acc);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) sm_logits[e] = acc;
        }
    } else {
        for (int e = warp; e < 128; e += 8) {
            const float * wp = reinterpret_cast<const float *>(weight) + (int64_t)e * H;
            float acc = 0.0f;
            for (int k = lane; k < H; k += 32) {
                acc += sm_x[k] * wp[k];
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) sm_logits[e] = acc;
        }
    }
    __syncthreads();

    if (warp == 0) {
        float s[4], sb[4];
        int idx[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = i * 32 + lane;
            const float sig = 1.0f / (1.0f + expf(-sm_logits[e]));
            s[i] = sig;
            sb[i] = sig + bias[e];
            idx[i] = e;
        }
        int chosen_id[8];
        float chosen_s[8];
        float sum_s = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float best_v = -1e30f;
            int best_e = 0;
            float best_s = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (sb[i] > best_v || (sb[i] == best_v && idx[i] < best_e)) {
                    best_v = sb[i];
                    best_e = idx[i];
                    best_s = s[i];
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off, 32);
                const int oe   = __shfl_xor_sync(0xFFFFFFFFu, best_e, off, 32);
                const float os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off, 32);
                if (ov > best_v || (ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                    best_s = os;
                }
            }
            chosen_id[k] = best_e;
            chosen_s[k] = best_s;
            sum_s += best_s;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (idx[i] == best_e) sb[i] = -1e30f;
            }
        }
        if (lane < 8) {
            const float inv = route_scale / (sum_s + 1e-20f);
            topk_ids[(int64_t)tok * 8 + lane] = chosen_id[lane];
            topk_weights[(int64_t)tok * 8 + lane] = chosen_s[lane] * inv;
        }
    }
}

// Fast weight-sharing small-M BF16 linear (y = x @ w.T [+ bias]) for M = 1..8 (zero cuBLAS decode cubins).
// Reads each 16B uint4 weight ONCE across all M tokens, and selects SUBW in {8, 16, 32} so small-K
// matrices (e.g. K=64 controller forget_gain) have ZERO idle warp lanes!
// Grid: ((N + SUBS - 1) / SUBS,), Block: 128.
template <int M, int SUBW, bool FP32_OUT, bool HAS_BIAS>
__launch_bounds__(128, 8)
__global__ void inkling2_bf16_linear_small_m_kernel(
    const __nv_bfloat16 * __restrict__ x,      // [M, K]
    const __nv_bfloat16 * __restrict__ w,      // [N, K]
    const float * __restrict__ bias,           // [N] or nullptr
    void * __restrict__ out,                   // [M, N] bf16 or fp32
    const int N,
    const int K
) {
    constexpr int SUBS = 128 / SUBW;
    const int sub = threadIdx.x / SUBW;
    const int slane = threadIdx.x & (SUBW - 1);
    const int n = blockIdx.x * SUBS + sub;
    if (n >= N) return;

    const __nv_bfloat16 * wp = w + (int64_t)n * K;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if ((K & 7) == 0) {
        const int k8 = K >> 3;
        const uint4 * w4 = reinterpret_cast<const uint4 *>(wp);
        for (int i = slane; i < k8; i += SUBW) {
            const uint4 wv = __ldg(w4 + i);
            const __nv_bfloat162 * wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
            const float2 wf0 = __bfloat1622float2(wb[0]);
            const float2 wf1 = __bfloat1622float2(wb[1]);
            const float2 wf2 = __bfloat1622float2(wb[2]);
            const float2 wf3 = __bfloat1622float2(wb[3]);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4 *>(x + (int64_t)m * K) + i);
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
        }
    } else {
        for (int k = slane; k < K; k += SUBW) {
            const float wf = __bfloat162float(__ldg(wp + k));
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[m] = __fmaf_rn(__bfloat162float(__ldg(x + (int64_t)m * K + k)), wf, acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        if constexpr (SUBW >= 32) v += __shfl_xor_sync(0xFFFFFFFFu, v, 16, SUBW);
        if constexpr (SUBW >= 16) v += __shfl_xor_sync(0xFFFFFFFFu, v,  8, SUBW);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4, SUBW);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2, SUBW);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1, SUBW);
        if (slane == 0) {
            if constexpr (HAS_BIAS) v += bias[n];
            if constexpr (FP32_OUT) {
                reinterpret_cast<float *>(out)[(int64_t)m * N + n] = v;
            } else {
                reinterpret_cast<__nv_bfloat16 *>(out)[(int64_t)m * N + n] = __float2bfloat16(v);
            }
        }
    }
}

// Fused DSpark mix_features: weighted sum of 4 BF16 taps + FP32 RMSNorm -> BF16.
// Eliminates PyTorch PowKernel (15.5 MiB) + rsqrt (8.0 MiB) + MeanOps (4.2 MiB) cubins!
__launch_bounds__(256, 4)
__global__ void inkling2_dspark_mix_features_kernel(
    const __nv_bfloat16 * __restrict__ features, // [T, 4, H]
    const float * __restrict__ alpha_row,        // [4]
    const float * __restrict__ norm_w,           // [H]
    __nv_bfloat16 * __restrict__ out,            // [T, H]
    const int H,
    const float eps
) {
    __shared__ float sm_warp[8];
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const float a0 = alpha_row[0], a1 = alpha_row[1], a2 = alpha_row[2], a3 = alpha_row[3];
    const __nv_bfloat16 * f0 = features + ((int64_t)tok * 4 + 0) * H;
    const __nv_bfloat16 * f1 = features + ((int64_t)tok * 4 + 1) * H;
    const __nv_bfloat16 * f2 = features + ((int64_t)tok * 4 + 2) * H;
    const __nv_bfloat16 * f3 = features + ((int64_t)tok * 4 + 3) * H;

    float ss = 0.0f;
    for (int c = tid; c < H; c += 256) {
        const float v = a0 * __bfloat162float(f0[c])
                      + a1 * __bfloat162float(f1[c])
                      + a2 * __bfloat162float(f2[c])
                      + a3 * __bfloat162float(f3[c]);
        ss += v * v;
    }
    const float inv = rsqrtf(block_reduce_sum<8>(ss, sm_warp) / (float)H + eps);
    __nv_bfloat16 * dst = out + (int64_t)tok * H;
    for (int c = tid; c < H; c += 256) {
        const float v = a0 * __bfloat162float(f0[c])
                      + a1 * __bfloat162float(f1[c])
                      + a2 * __bfloat162float(f2[c])
                      + a3 * __bfloat162float(f3[c]);
        dst[c] = __float2bfloat16(v * inv * norm_w[c]);
    }
}

// Fused exact-BF16 DSpark Markov recurrent gate (eliminates PyTorch sigmoid/tanh cubins).
__launch_bounds__(256, 4)
__global__ void inkling2_dspark_recurrent_gate_kernel(
    const float * __restrict__ dyn,       // [B, 3*R]
    const float * __restrict__ fixed,     // [B, 3*R]
    const __nv_bfloat16 * __restrict__ state, // [B, R]
    __nv_bfloat16 * __restrict__ new_state,   // [B, R]
    __nv_bfloat16 * __restrict__ latent,      // [B, R]
    const int B,
    const int R
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= B * R) return;
    const int b = idx / R;
    const int r = idx - b * R;
    const int64_t base = (int64_t)b * (3 * R) + r;
    const float g_raw = __bfloat162float(__float2bfloat16(dyn[base + 0 * R] + fixed[base + 0 * R]));
    const float c_raw = __bfloat162float(__float2bfloat16(dyn[base + 1 * R] + fixed[base + 1 * R]));
    const float o_raw = __bfloat162float(__float2bfloat16(dyn[base + 2 * R] + fixed[base + 2 * R]));

    const float gate = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-g_raw))));
    const float cand = __bfloat162float(__float2bfloat16(tanhf(c_raw)));
    const float st   = __bfloat162float(state[idx]);
    const float keep = __bfloat162float(__float2bfloat16(gate * st));
    const float one_m_g = __bfloat162float(__float2bfloat16(1.0f - gate));
    const float upd  = __bfloat162float(__float2bfloat16(one_m_g * cand));
    new_state[idx] = __float2bfloat16(keep + upd);
    latent[idx] = __float2bfloat16(tanhf(o_raw));
}

// Fused DSpark base_logits + corr -> BF16 round -> FP32 tanh softcap.
__launch_bounds__(256, 4)
__global__ void inkling2_add_softcap_fp32_kernel(
    const __nv_bfloat16 * __restrict__ a, // [B, V]
    const __nv_bfloat16 * __restrict__ b, // [B, V]
    float * __restrict__ out,             // [B, V]
    const int64_t n,
    const float cap
) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float s = __bfloat162float(__float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i])));
    out[i] = cap * tanhf(s / cap);
}

} // namespace

// ---------------------------------------------------------------------------
// PyTorch Extension Entrypoints
// ---------------------------------------------------------------------------
void quantize_bf16_to_q4_0(torch::Tensor src_bf16, torch::Tensor dst_qs, torch::Tensor dst_scales) {
    TORCH_CHECK(src_bf16.is_cuda() && src_bf16.dtype() == torch::kBFloat16 && src_bf16.is_contiguous());
    TORCH_CHECK(dst_qs.is_cuda() && dst_qs.dtype() == torch::kInt32 && dst_qs.is_contiguous());
    TORCH_CHECK(dst_scales.is_cuda() && dst_scales.dtype() == torch::kFloat16 && dst_scales.is_contiguous());
    TORCH_CHECK(src_bf16.numel() % 32 == 0);
    const int64_t nb32 = src_bf16.numel() / 32;
    TORCH_CHECK(dst_qs.numel() == nb32 * 4 && dst_scales.numel() == nb32);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int grid = (int)((nb32 + 255) / 256);
    quantize_bf16_to_q4_0_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(src_bf16.data_ptr()),
        reinterpret_cast<uint32_t *>(dst_qs.data_ptr()),
        reinterpret_cast<__half *>(dst_scales.data_ptr()),
        nb32
    );
}

void inkling2_residual_mix(
    std::vector<torch::Tensor> sources,
    c10::optional<torch::Tensor> addend_opt,
    torch::Tensor queries,
    std::vector<torch::Tensor> norms,
    std::vector<torch::Tensor> outs,
    double eps,
    c10::optional<torch::Tensor> d_active_m_opt = c10::nullopt
) {
    const int32_t * am = (d_active_m_opt.has_value() && d_active_m_opt->defined())
        ? d_active_m_opt->data_ptr<int32_t>() : nullptr;
    const int n_src = (int)sources.size();
    const int n_str = (int)outs.size();
    TORCH_CHECK(n_src >= 1 && n_src <= 9 && n_str >= 1 && n_str <= 3);
    const int T = (int)sources[0].size(0);
    const int H = (int)sources[0].size(1);
    TORCH_CHECK(H <= 256 * 16);
    const bool fuse_norm = !norms.empty();
    const bool has_add = addend_opt.has_value() && addend_opt->defined();

    PtrArray9 ptrs{};
    for (int i = 0; i < n_src; ++i) {
        TORCH_CHECK(sources[i].is_cuda() && sources[i].dtype() == torch::kBFloat16 && sources[i].is_contiguous());
        ptrs.p[i] = reinterpret_cast<const __nv_bfloat16 *>(sources[i].data_ptr());
    }
    const __nv_bfloat16 * add_ptr = has_add ? reinterpret_cast<const __nv_bfloat16 *>(addend_opt->data_ptr()) : nullptr;
    const float * q_ptr = queries.data_ptr<float>();
    const float * n0 = (fuse_norm && n_str >= 1) ? norms[0].data_ptr<float>() : nullptr;
    const float * n1 = (fuse_norm && n_str >= 2) ? norms[1].data_ptr<float>() : nullptr;
    const float * n2 = (fuse_norm && n_str >= 3) ? norms[2].data_ptr<float>() : nullptr;
    void * o0 = outs[0].data_ptr();
    void * o1 = (n_str >= 2) ? outs[1].data_ptr() : nullptr;
    void * o2 = (n_str >= 3) ? outs[2].data_ptr() : nullptr;

    if (T == 0) return;
    if (has_add) {
        TORCH_CHECK(addend_opt->is_cuda() && addend_opt->dtype() == torch::kBFloat16 && addend_opt->is_contiguous());
    }
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (H == 2304 && n_src >= 1 && n_src <= 9 && (n_str == 1 || n_str == 3)) {
        inkling2_sm87::PtrArray9 ptrs2{};
        for (int i = 0; i < n_src; ++i) ptrs2.p[i] = ptrs.p[i];
        const size_t dyn_smem = (size_t)max(0, n_src - 1) * 288 * sizeof(uint4);
#define LAUNCH_RM2(ADD, NORM, STR) \
        inkling2_sm87::inkling2_residual_mix_h2304_v2_kernel<ADD, NORM, STR> \
            <<<T, 288, dyn_smem, stream>>>(ptrs2, add_ptr, q_ptr, n0, n1, n2, o0, o1, o2, n_src, (float)eps, am)
        if (n_str == 1) {
            if (has_add && fuse_norm)       LAUNCH_RM2(true,  true,  1);
            else if (has_add && !fuse_norm) LAUNCH_RM2(true,  false, 1);
            else if (!has_add && fuse_norm) LAUNCH_RM2(false, true,  1);
            else                            LAUNCH_RM2(false, false, 1);
        } else {
            if (has_add && fuse_norm)       LAUNCH_RM2(true,  true,  3);
            else if (has_add && !fuse_norm) LAUNCH_RM2(true,  false, 3);
            else if (!has_add && fuse_norm) LAUNCH_RM2(false, true,  3);
            else                            LAUNCH_RM2(false, false, 3);
        }
#undef LAUNCH_RM2
        return;
    }
    if (has_add && fuse_norm) {
        inkling2_residual_mix_kernel<true, true, 16><<<T, 256, 0, stream>>>(ptrs, add_ptr, q_ptr, n0, n1, n2, o0, o1, o2, n_src, n_str, H, (float)eps);
    } else if (has_add && !fuse_norm) {
        inkling2_residual_mix_kernel<true, false, 16><<<T, 256, 0, stream>>>(ptrs, add_ptr, q_ptr, n0, n1, n2, o0, o1, o2, n_src, n_str, H, (float)eps);
    } else if (!has_add && fuse_norm) {
        inkling2_residual_mix_kernel<false, true, 16><<<T, 256, 0, stream>>>(ptrs, add_ptr, q_ptr, n0, n1, n2, o0, o1, o2, n_src, n_str, H, (float)eps);
    } else {
        inkling2_residual_mix_kernel<false, false, 16><<<T, 256, 0, stream>>>(ptrs, add_ptr, q_ptr, n0, n1, n2, o0, o1, o2, n_src, n_str, H, (float)eps);
    }
}

void inkling2_cross_pass_prepare(
    torch::Tensor s0, torch::Tensor s1,
    torch::Tensor n0, torch::Tensor n1, torch::Tensor diff, double eps
) {
    const int T = (int)s0.size(0), H = (int)s0.size(1);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    inkling2_cross_pass_prepare_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(s0.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(s1.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(n0.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(n1.data_ptr()),
        diff.data_ptr<float>(), H, (float)eps
    );
}

void inkling2_norm_cat_cross_pass(
    torch::Tensor hidden, torch::Tensor n0, torch::Tensor n1, torch::Tensor probs,
    torch::Tensor out_cat, int64_t stream_idx, int64_t num_streams, double eps,
    c10::optional<torch::Tensor> d_active_m_opt = c10::nullopt
) {
    const int T = (int)hidden.size(0), H = (int)hidden.size(1);
    if (T == 0) return;
    const int32_t * am = (d_active_m_opt.has_value() && d_active_m_opt->defined())
        ? d_active_m_opt->data_ptr<int32_t>() : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (H == 2304) {
        inkling2_sm87::inkling2_norm_cat_cross_pass_h2304_v2_kernel<<<T, 288, 0, stream>>>(
            hidden.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16 *>(n0.data_ptr()),
            reinterpret_cast<const __nv_bfloat16 *>(n1.data_ptr()),
            probs.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16 *>(out_cat.data_ptr()),
            (int)stream_idx, (int)num_streams, (float)eps, am
        );
        return;
    }
    inkling2_norm_cat_cross_pass_kernel<<<T, 256, 0, stream>>>(
        hidden.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16 *>(n0.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(n1.data_ptr()),
        probs.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 *>(out_cat.data_ptr()),
        (int)stream_idx, (int)num_streams, H, (float)eps
    );
}

void inkling2_gate_mix_rmsnorm(
    torch::Tensor hidden, torch::Tensor n0, torch::Tensor n1, torch::Tensor probs,
    torch::Tensor forget_gain, torch::Tensor norm_w, torch::Tensor out,
    int64_t stream_idx, int64_t num_streams, double eps,
    c10::optional<torch::Tensor> d_active_m_opt = c10::nullopt
) {
    const int T = (int)hidden.size(0), H = (int)hidden.size(1);
    if (T == 0) return;
    const int32_t * am = (d_active_m_opt.has_value() && d_active_m_opt->defined())
        ? d_active_m_opt->data_ptr<int32_t>() : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (H == 2304) {
        inkling2_sm87::inkling2_gate_mix_rmsnorm_h2304_v2_kernel<<<T, 288, 0, stream>>>(
            hidden.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16 *>(n0.data_ptr()),
            reinterpret_cast<const __nv_bfloat16 *>(n1.data_ptr()),
            probs.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16 *>(forget_gain.data_ptr()),
            norm_w.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
            (int)stream_idx, (int)num_streams, (float)eps, am
        );
        return;
    }
    inkling2_gate_mix_rmsnorm_kernel<<<T, 256, 0, stream>>>(
        hidden.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16 *>(n0.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(n1.data_ptr()),
        probs.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16 *>(forget_gain.data_ptr()),
        norm_w.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        (int)stream_idx, (int)num_streams, H, (float)eps
    );
}

void inkling2_norm_cat_cross_pass_3x(
    torch::Tensor hidden, torch::Tensor n0, torch::Tensor n1, torch::Tensor probs,
    torch::Tensor out_q, torch::Tensor out_k, torch::Tensor out_v,
    int64_t base_stream_idx, int64_t num_streams, double eps,
    c10::optional<torch::Tensor> d_active_m_opt = c10::nullopt
) {
    const int T = (int)hidden.size(0);
    TORCH_CHECK(hidden.size(1) == 2304);
    if (T == 0) return;
    const int32_t * am = (d_active_m_opt.has_value() && d_active_m_opt->defined())
        ? d_active_m_opt->data_ptr<int32_t>() : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    inkling2_sm87::inkling2_norm_cat_cross_pass_3x_h2304_kernel<<<T, 288, 0, stream>>>(
        hidden.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16 *>(n0.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(n1.data_ptr()),
        probs.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 *>(out_q.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out_k.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out_v.data_ptr()),
        (int)base_stream_idx, (int)num_streams, (float)eps, am
    );
}

void inkling2_fused_norm_cat_down(
    torch::Tensor hidden, torch::Tensor n0, torch::Tensor n1, torch::Tensor probs,
    torch::Tensor w_down, torch::Tensor out,
    int64_t stream_idx, int64_t num_streams, double eps,
    c10::optional<torch::Tensor> d_active_m_opt = c10::nullopt
) {
    const int T = (int)hidden.size(0), H = (int)hidden.size(1);
    TORCH_CHECK((H & 63) == 0 && w_down.size(0) == 64 && w_down.size(1) == 2 * H);
    if (T == 0) return;
    inkling2_ncd::ensure_ncd_max_shared();
    const int32_t * am = (d_active_m_opt.has_value() && d_active_m_opt->defined())
        ? d_active_m_opt->data_ptr<int32_t>() : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    inkling2_ncd::fused_norm_cat_down_1x_kernel<<<(T + 15) / 16, 128, 0, stream>>>(
        hidden.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16 *>(n0.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(n1.data_ptr()),
        probs.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16 *>(w_down.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        T, H, (int)stream_idx, (int)num_streams, (float)eps, am
    );
}

void inkling2_fused_norm_cat_down_3x(
    torch::Tensor hidden, torch::Tensor n0, torch::Tensor n1, torch::Tensor probs,
    torch::Tensor w_q, torch::Tensor w_k, torch::Tensor w_v,
    torch::Tensor out_q, torch::Tensor out_k, torch::Tensor out_v,
    int64_t base_stream_idx, int64_t num_streams, double eps,
    c10::optional<torch::Tensor> d_active_m_opt = c10::nullopt
) {
    const int T = (int)hidden.size(0), H = (int)hidden.size(1);
    TORCH_CHECK((H & 63) == 0 && w_q.size(0) == 64 && w_q.size(1) == 2 * H);
    if (T == 0) return;
    inkling2_ncd::ensure_ncd_max_shared();
    const int32_t * am = (d_active_m_opt.has_value() && d_active_m_opt->defined())
        ? d_active_m_opt->data_ptr<int32_t>() : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    inkling2_ncd::fused_norm_cat_down_3x_kernel<<<(T + 15) / 16, 128, 0, stream>>>(
        hidden.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16 *>(n0.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(n1.data_ptr()),
        probs.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16 *>(w_q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(w_k.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(w_v.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out_q.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out_k.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out_v.data_ptr()),
        T, H, (int)base_stream_idx, (int)num_streams, (float)eps, am
    );
}

void inkling2_gate_mix_rmsnorm_3x(
    torch::Tensor hidden, torch::Tensor n0, torch::Tensor n1, torch::Tensor probs,
    torch::Tensor fg_q, torch::Tensor fg_k, torch::Tensor fg_v,
    torch::Tensor norm_w,
    torch::Tensor out_q, torch::Tensor out_k, torch::Tensor out_v,
    int64_t base_stream_idx, int64_t num_streams, double eps,
    c10::optional<torch::Tensor> d_active_m_opt = c10::nullopt
) {
    const int T = (int)hidden.size(0);
    TORCH_CHECK(hidden.size(1) == 2304);
    if (T == 0) return;
    const int32_t * am = (d_active_m_opt.has_value() && d_active_m_opt->defined())
        ? d_active_m_opt->data_ptr<int32_t>() : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    inkling2_sm87::inkling2_gate_mix_rmsnorm_3x_h2304_kernel<<<T, 288, 0, stream>>>(
        hidden.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16 *>(n0.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(n1.data_ptr()),
        probs.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16 *>(fg_q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(fg_k.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(fg_v.data_ptr()),
        norm_w.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 *>(out_q.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out_k.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out_v.data_ptr()),
        (int)base_stream_idx, (int)num_streams, (float)eps, am
    );
}


void inkling2_fused_sigmoid_gate_quantize_q8_32(
    torch::Tensor x, torch::Tensor qg, torch::Tensor out_q8, bool round_bf16_inter
) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
    TORCH_CHECK(qg.is_cuda() && qg.dtype() == torch::kBFloat16 && qg.is_contiguous());
    const int64_t T = x.size(0);
    const int64_t W = x.size(1);
    TORCH_CHECK((W & 31) == 0 && qg.size(0) == T && qg.size(1) == 2 * W);
    if (T == 0 || W == 0) return;
    const int64_t nb32 = W >> 5;
    const int64_t cpad = (T & 1) ? T : (T + 1);
    TORCH_CHECK(out_q8.is_cuda() && out_q8.dtype() == torch::kUInt8 && out_q8.is_contiguous() && out_q8.numel() >= nb32 * cpad * 40);
    const unsigned grid_y = (unsigned)(T < 65535 ? T : 65535);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const auto * xp = reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr());
    const auto * qgp = reinterpret_cast<const __nv_bfloat16 *>(qg.data_ptr());
    uint8_t * vy = out_q8.data_ptr<uint8_t>();
    TORCH_CHECK(!round_bf16_inter, "round_bf16_inter=true is unsupported");
    if (T <= 4) {
        dim3 grid((unsigned)((nb32 + 7) / 8), grid_y);
        inkling2_sm87::fused_sigmoid_gate_quantize_q8_32_kernel<8><<<grid, 32, 0, stream>>>(xp, qgp, vy, W, T);
    } else {
        dim3 grid((unsigned)((nb32 + 31) / 32), grid_y);
        inkling2_sm87::fused_sigmoid_gate_quantize_q8_32_kernel<32><<<grid, 128, 0, stream>>>(xp, qgp, vy, W, T);
    }
}

void inkling2_fused_gate_mix_rmsnorm_fwht128_q8_128(
    torch::Tensor hidden, torch::Tensor n0, torch::Tensor n1, torch::Tensor probs,
    torch::Tensor forget_gain, torch::Tensor norm_w,
    c10::optional<torch::Tensor> signs_opt,
    torch::Tensor out_bf16, torch::Tensor out_q8,
    int64_t stream_idx, int64_t num_streams, double eps,
    bool tc_layout, bool use_fwht,
    c10::optional<torch::Tensor> d_active_m_opt = c10::nullopt
) {
    const int T = (int)hidden.size(0);
    TORCH_CHECK(hidden.size(1) == 2304);
    if (T == 0) return;
    TORCH_CHECK(out_q8.is_cuda() && out_q8.dtype() == torch::kUInt8 && out_q8.is_contiguous() && out_q8.numel() >= (int64_t)T * 18 * 136);
    const float * signs = (use_fwht && signs_opt.has_value() && signs_opt->defined())
        ? signs_opt->contiguous().data_ptr<float>() : nullptr;
    const int32_t * am = (d_active_m_opt.has_value() && d_active_m_opt->defined())
        ? d_active_m_opt->data_ptr<int32_t>() : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const float * hp = hidden.data_ptr<float>();
    const auto * n0p = reinterpret_cast<const __nv_bfloat16 *>(n0.data_ptr());
    const auto * n1p = reinterpret_cast<const __nv_bfloat16 *>(n1.data_ptr());
    const float * pp = probs.data_ptr<float>();
    const auto * fgp = reinterpret_cast<const __nv_bfloat16 *>(forget_gain.data_ptr());
    const float * nwp = norm_w.data_ptr<float>();
    auto * ob = reinterpret_cast<__nv_bfloat16 *>(out_bf16.data_ptr());
    uint8_t * oq = out_q8.data_ptr<uint8_t>();
    const int si = (int)stream_idx;
    const int ns = (int)num_streams;
    const float feps = (float)eps;
    if (tc_layout) {
        if (!use_fwht) {
            inkling2_sm87::fused_gate_mix_rmsnorm_fwht128_q8_128_h2304_kernel<true, true, false, false><<<T, 576, 0, stream>>>(hp, n0p, n1p, pp, fgp, nwp, nullptr, ob, oq, si, ns, T, feps, am);
        } else if (signs != nullptr) {
            inkling2_sm87::fused_gate_mix_rmsnorm_fwht128_q8_128_h2304_kernel<true, true, true, true><<<T, 576, 0, stream>>>(hp, n0p, n1p, pp, fgp, nwp, signs, ob, oq, si, ns, T, feps, am);
        } else {
            inkling2_sm87::fused_gate_mix_rmsnorm_fwht128_q8_128_h2304_kernel<true, true, true, false><<<T, 576, 0, stream>>>(hp, n0p, n1p, pp, fgp, nwp, nullptr, ob, oq, si, ns, T, feps, am);
        }
    } else {
        if (!use_fwht) {
            inkling2_sm87::fused_gate_mix_rmsnorm_fwht128_q8_128_h2304_kernel<true, false, false, false><<<T, 576, 0, stream>>>(hp, n0p, n1p, pp, fgp, nwp, nullptr, ob, oq, si, ns, T, feps, am);
        } else if (signs != nullptr) {
            inkling2_sm87::fused_gate_mix_rmsnorm_fwht128_q8_128_h2304_kernel<true, false, true, true><<<T, 576, 0, stream>>>(hp, n0p, n1p, pp, fgp, nwp, signs, ob, oq, si, ns, T, feps, am);
        } else {
            inkling2_sm87::fused_gate_mix_rmsnorm_fwht128_q8_128_h2304_kernel<true, false, true, false><<<T, 576, 0, stream>>>(hp, n0p, n1p, pp, fgp, nwp, nullptr, ob, oq, si, ns, T, feps, am);
        }
    }
}

void inkling2_sconv_static(
    torch::Tensor x, torch::Tensor weight, torch::Tensor history,
    torch::Tensor state_rows, torch::Tensor starts, torch::Tensor lengths, torch::Tensor cu_seqlens_q,
    torch::Tensor out, bool commit
) {
    const int T = (int)x.size(0);
    const int C = (int)x.size(1);
    const int B = (int)lengths.size(0);
    const int64_t hist_row_stride = history.stride(0);
    if (B == 0 || C == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const bool fp32_in = (x.dtype() == torch::kFloat32);
    if (T >= 128 && ((C & 1) == 0)) {
        dim3 grid_p((unsigned)(((C >> 1) + 255) / 256), (unsigned)((T + 15) / 16), (unsigned)B);
        if (fp32_in) {
            inkling2_sconv_static_prefill_vec2_kernel<true><<<grid_p, 256, 0, stream>>>(
                x.data_ptr(), weight.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16 *>(history.data_ptr()),
                state_rows.data_ptr<int32_t>(), starts.data_ptr<int32_t>(),
                lengths.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(),
                reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), C, hist_row_stride, T, B
            );
        } else {
            inkling2_sconv_static_prefill_vec2_kernel<false><<<grid_p, 256, 0, stream>>>(
                x.data_ptr(), weight.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16 *>(history.data_ptr()),
                state_rows.data_ptr<int32_t>(), starts.data_ptr<int32_t>(),
                lengths.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(),
                reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), C, hist_row_stride, T, B
            );
        }
    } else {
        TORCH_CHECK(!fp32_in, "inkling2_sconv_static FP32 input requires T>=128 and even C");
        // v10: For C=2304 (24*96), 96 threads x 24 CTAs = exact 3 CTAs/SM with zero tail wave (vs 18 CTAs @ 128t)!
        const int thr = ((C % 96) == 0 && (C % 128) != 0) ? 96 : 128;
        dim3 grid_v2((unsigned)((C + thr - 1) / thr), (unsigned)B);
        inkling2_sm87::inkling2_sconv_static_v2_kernel<<<grid_v2, thr, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
            weight.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16 *>(history.data_ptr()),
            state_rows.data_ptr<int32_t>(), starts.data_ptr<int32_t>(),
            lengths.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), C, hist_row_stride, T, B
        );
    }
    if (commit) {
        dim3 grid((unsigned)((C + 255) / 256), (unsigned)B);
        if (fp32_in) {
            inkling2_sconv_commit_kernel<true><<<grid, 256, 0, stream>>>(
                x.data_ptr(),
                reinterpret_cast<__nv_bfloat16 *>(history.data_ptr()),
                state_rows.data_ptr<int32_t>(), starts.data_ptr<int32_t>(),
                lengths.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(), C, hist_row_stride
            );
        } else {
            inkling2_sconv_commit_kernel<false><<<grid, 256, 0, stream>>>(
                x.data_ptr(),
                reinterpret_cast<__nv_bfloat16 *>(history.data_ptr()),
                state_rows.data_ptr<int32_t>(), starts.data_ptr<int32_t>(),
                lengths.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(), C, hist_row_stride
            );
        }
    }
}

void inkling2_sconv_static_pair(
    torch::Tensor x0, torch::Tensor w0, torch::Tensor hist0, torch::Tensor out0,
    torch::Tensor x1, torch::Tensor w1, torch::Tensor hist1, torch::Tensor out1,
    torch::Tensor state_rows, torch::Tensor starts, torch::Tensor lengths,
    torch::Tensor cu_seqlens_q, bool commit
) {
    const int T = (int)x0.size(0);
    const int C = (int)x0.size(1);
    const int B = (int)lengths.size(0);
    TORCH_CHECK(hist0.stride(0) == hist1.stride(0));
    if (B == 0 || C == 0) return;
    const int64_t hist_row_stride = hist0.stride(0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid_v2((unsigned)((C + 127) / 128), (unsigned)B, 2u);
    inkling2_sm87::inkling2_sconv_static_pair_v2_kernel<<<grid_v2, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x0.data_ptr()), w0.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16 *>(hist0.data_ptr()), reinterpret_cast<__nv_bfloat16 *>(out0.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(x1.data_ptr()), w1.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16 *>(hist1.data_ptr()), reinterpret_cast<__nv_bfloat16 *>(out1.data_ptr()),
        state_rows.data_ptr<int32_t>(), starts.data_ptr<int32_t>(),
        lengths.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(),
        C, hist_row_stride, T, B
    );
    if (commit) {
        dim3 grid((unsigned)((C + 255) / 256), (unsigned)B);
        inkling2_sconv_commit_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(x0.data_ptr()),
            reinterpret_cast<__nv_bfloat16 *>(hist0.data_ptr()),
            state_rows.data_ptr<int32_t>(), starts.data_ptr<int32_t>(),
            lengths.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(), C, hist_row_stride
        );
        inkling2_sconv_commit_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(x1.data_ptr()),
            reinterpret_cast<__nv_bfloat16 *>(hist1.data_ptr()),
            state_rows.data_ptr<int32_t>(), starts.data_ptr<int32_t>(),
            lengths.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(), C, hist_row_stride
        );
    }
}

void inkling2_sconv_dynamic(
    torch::Tensor x, torch::Tensor static_w, torch::Tensor dynamic_w, torch::Tensor history,
    torch::Tensor state_rows, torch::Tensor starts, torch::Tensor lengths, torch::Tensor cu_seqlens_q,
    torch::Tensor out, int64_t kv_heads, int64_t head_dim, bool commit
) {
    const int T = (int)x.size(0);
    const int C = (int)x.size(1);
    const int B = (int)lengths.size(0);
    const int64_t hist_row_stride = history.stride(0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (B == 0 || C == 0) return;
    dim3 grid_v2((unsigned)((C + 127) / 128), (unsigned)B);
    inkling2_sm87::inkling2_sconv_dynamic_v2_kernel<<<grid_v2, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
        static_w.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16 *>(dynamic_w.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(history.data_ptr()),
        state_rows.data_ptr<int32_t>(), starts.data_ptr<int32_t>(),
        lengths.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), C, (int)kv_heads, (int)head_dim, hist_row_stride, T, B
    );
    if (commit) {
        dim3 grid((unsigned)((C + 255) / 256), (unsigned)B);
        inkling2_sconv_commit_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
            reinterpret_cast<__nv_bfloat16 *>(history.data_ptr()),
            state_rows.data_ptr<int32_t>(), starts.data_ptr<int32_t>(),
            lengths.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(), C, hist_row_stride
        );
    }
}

void inkling2_sconv_commit_batched(
    torch::Tensor x_all, torch::Tensor history_pool, int64_t role_idx,
    torch::Tensor state_rows, torch::Tensor starts, torch::Tensor lengths, torch::Tensor cu_seqlens_q
) {
    const int N_visits = (int)x_all.size(0);
    const int T = (int)x_all.size(1);
    const int C = (int)x_all.size(2);
    const int B = (int)lengths.size(0);
    const int64_t hist_row_stride = history_pool.stride(0);
    const int64_t hist_visit_stride = history_pool.stride(1);
    const int64_t hist_role_stride = history_pool.stride(2);
    if (B == 0 || C == 0 || N_visits == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if ((C & 7) == 0
        && (hist_row_stride & 7) == 0
        && (hist_visit_stride & 7) == 0
        && (hist_role_stride & 7) == 0
        && (reinterpret_cast<uintptr_t>(x_all.data_ptr()) & 15u) == 0
        && (reinterpret_cast<uintptr_t>(history_pool.data_ptr()) & 15u) == 0) {
        const int C8 = C >> 3;
        dim3 grid_v2((unsigned)((C8 + 127) / 128), (unsigned)B, (unsigned)N_visits);
        inkling2_sm87::inkling2_sconv_commit_batched_v2_kernel<<<grid_v2, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(x_all.data_ptr()),
            reinterpret_cast<__nv_bfloat16 *>(history_pool.data_ptr()),
            state_rows.data_ptr<int32_t>(), starts.data_ptr<int32_t>(),
            lengths.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(),
            T, C, (int)role_idx, hist_row_stride, hist_visit_stride, hist_role_stride
        );
        return;
    }
    dim3 grid((unsigned)((C + 255) / 256), (unsigned)B, (unsigned)N_visits);
    inkling2_sconv_commit_batched_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x_all.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(history_pool.data_ptr()),
        state_rows.data_ptr<int32_t>(), starts.data_ptr<int32_t>(),
        lengths.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(),
        T, C, (int)role_idx, hist_row_stride, hist_visit_stride, hist_role_stride
    );
}

void inkling2_sconv_commit(
    torch::Tensor x, torch::Tensor history,
    torch::Tensor state_rows, torch::Tensor starts, torch::Tensor lengths, torch::Tensor cu_seqlens_q
) {
    const int C = (int)x.size(1);
    const int B = (int)lengths.size(0);
    const int64_t hist_row_stride = history.stride(0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)((C + 255) / 256), (unsigned)B);
    inkling2_sconv_commit_kernel<false><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(history.data_ptr()),
        state_rows.data_ptr<int32_t>(), starts.data_ptr<int32_t>(),
        lengths.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(), C, hist_row_stride
    );
}

void inkling2_qkv_prep_write_fp8(
    torch::Tensor q_in, torch::Tensor q_scale,
    torch::Tensor rel_in, torch::Tensor rel_scale,
    torch::Tensor k_in, torch::Tensor v_in,
    torch::Tensor q_out, torch::Tensor rel_out,
    torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor positions, torch::Tensor req_of_tok,
    torch::Tensor state_rows, torch::Tensor page_table,
    int64_t ring_len,
    double qk_threshold, double rel_threshold,
    bool use_log_scale, double log_floor, double log_alpha, double eps
) {
    ensure_fp8_lut_initialized();
    const int T = (int)q_in.size(0);
    const int H_q = (int)q_in.size(1);
    const int H_kv = (int)k_in.size(1);
    const int max_pages = (int)page_table.size(1);
    const int64_t k_row_stride = k_cache.stride(0);
    const int64_t v_row_stride = v_cache.stride(0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    inkling2_q_clip_logscale_kernel<<<(T * H_q + 3) / 4, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(q_in.data_ptr()),
        q_scale.data_ptr<float>(),
        positions.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16 *>(q_out.data_ptr()),
        T, H_q, (float)qk_threshold, use_log_scale, (float)log_floor, (float)log_alpha
    );
    inkling2_rel_clip_logscale_kernel<<<(T * H_q + 7) / 8, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(rel_in.data_ptr()),
        rel_scale.data_ptr<float>(),
        positions.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16 *>(rel_out.data_ptr()),
        T, H_q, (float)rel_threshold, use_log_scale, (float)log_floor, (float)log_alpha
    );
    inkling2_kv_prep_write_fp8_kernel<<<(T * H_kv + 3) / 4, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(k_in.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(v_in.data_ptr()),
        k_cache.data_ptr<uint8_t>(),
        v_cache.data_ptr<uint8_t>(),
        positions.data_ptr<int64_t>(),
        req_of_tok.data_ptr<int32_t>(),
        state_rows.data_ptr<int32_t>(),
        page_table.data_ptr<int32_t>(),
        T, H_kv, max_pages, (int)ring_len, k_row_stride, v_row_stride, (float)qk_threshold, (float)eps
    );
}

void inkling2_attn_decode_fp8(
    torch::Tensor q, torch::Tensor rel, torch::Tensor rpb_rows, torch::Tensor sinks,
    torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor state_rows, torch::Tensor starts, torch::Tensor lengths, torch::Tensor page_table,
    torch::Tensor partial_o, torch::Tensor partial_ml, torch::Tensor out,
    int64_t ring_len, int64_t window_size, int64_t num_splits, double qk_scale
) {
    ensure_fp8_lut_initialized();
    const int B = (int)q.size(0);
    const int H_q = (int)q.size(1);
    const int H_kv = (int)k_cache.size(2);
    TORCH_CHECK(H_q == H_kv * 3, "Inkling-2-Mini GQA requires H_q == 3 * H_kv");
    TORCH_CHECK(sinks.dtype() == torch::kBFloat16);
    const int max_pages = (int)page_table.size(1);
    const int rel_extent = (int)rpb_rows.size(0);
    const int64_t k_row_stride = k_cache.stride(0);
    const int64_t v_row_stride = v_cache.stride(0);
    const int64_t sink_stride = sinks.stride(0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    dim3 grid((unsigned)H_kv, (unsigned)num_splits, (unsigned)B);
    inkling2_attn_decode_fp8_splitk_kernel<3><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(rel.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(rpb_rows.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(sinks.data_ptr()),
        k_cache.data_ptr<uint8_t>(), v_cache.data_ptr<uint8_t>(),
        state_rows.data_ptr<int32_t>(), starts.data_ptr<int32_t>(),
        lengths.data_ptr<int32_t>(), page_table.data_ptr<int32_t>(),
        partial_o.data_ptr<float>(),
        reinterpret_cast<float2 *>(partial_ml.data_ptr()),
        H_q, H_kv, max_pages, (int)ring_len, k_row_stride, v_row_stride, sink_stride,
        (int)window_size, rel_extent, (int)num_splits, (float)qk_scale
    );
    inkling2_attn_decode_merge_kernel<<<(B * H_q + 3) / 4, 128, 0, stream>>>(
        partial_o.data_ptr<float>(),
        reinterpret_cast<const float2 *>(partial_ml.data_ptr()),
        lengths.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        B, H_q, (int)num_splits
    );
}

void inkling2_attn_prefill_fp8(
    torch::Tensor q, torch::Tensor rel, torch::Tensor rpb_rows, torch::Tensor sinks,
    torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor state_rows, torch::Tensor starts, torch::Tensor lengths,
    torch::Tensor cu_seqlens_q, torch::Tensor page_table,
    torch::Tensor out,
    int64_t ring_len, int64_t window_size, int64_t max_q_len, double qk_scale
) {
    ensure_fp8_lut_initialized();
    const int B = (int)lengths.size(0);
    const int H_q = (int)q.size(1);
    const int H_kv = (int)k_cache.size(2);
    TORCH_CHECK(H_q == H_kv * 3, "Inkling-2-Mini GQA requires H_q == 3 * H_kv");
    TORCH_CHECK(sinks.dtype() == torch::kBFloat16);
    const int max_pages = (int)page_table.size(1);
    const int rel_extent = (int)rpb_rows.size(0);
    const int64_t k_row_stride = k_cache.stride(0);
    const int64_t v_row_stride = v_cache.stride(0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    dim3 grid((unsigned)((max_q_len + 3) / 4), (unsigned)H_kv, (unsigned)B);
    inkling2_attn_prefill_fp8_kernel<3><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(rel.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(rpb_rows.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(sinks.data_ptr()),
        k_cache.data_ptr<uint8_t>(), v_cache.data_ptr<uint8_t>(),
        state_rows.data_ptr<int32_t>(), starts.data_ptr<int32_t>(),
        lengths.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(),
        page_table.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        H_q, H_kv, max_pages, (int)ring_len, k_row_stride, v_row_stride,
        (int)window_size, rel_extent, (float)qk_scale
    );
}

void inkling2_attn_verify_fp8(
    torch::Tensor q, torch::Tensor rel, torch::Tensor rpb_rows, torch::Tensor sinks,
    torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor state_rows, torch::Tensor starts, torch::Tensor lengths,
    torch::Tensor cu_seqlens_q, torch::Tensor page_table,
    torch::Tensor partial_o, torch::Tensor partial_ml, torch::Tensor out,
    int64_t ring_len, int64_t window_size, int64_t max_q_len, int64_t num_splits, double qk_scale
) {
    ensure_fp8_lut_initialized();
    const int T = (int)q.size(0);
    const int B = (int)lengths.size(0);
    const int H_q = (int)q.size(1);
    const int H_kv = (int)k_cache.size(2);
    TORCH_CHECK(H_q == H_kv * 3, "Inkling-2-Mini GQA requires H_q == 3 * H_kv");
    TORCH_CHECK(sinks.dtype() == torch::kBFloat16);
    TORCH_CHECK(num_splits >= 1);
    const int max_pages = (int)page_table.size(1);
    const int rel_extent = (int)rpb_rows.size(0);
    const int64_t k_row_stride = k_cache.stride(0);
    const int64_t v_row_stride = v_cache.stride(0);
    const int64_t sink_stride = sinks.stride(0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    dim3 grid((unsigned)((max_q_len + 3) / 4), (unsigned)H_kv, (unsigned)(B * num_splits));
    inkling2_attn_verify_fp8_splitk_kernel<3><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(rel.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(rpb_rows.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(sinks.data_ptr()),
        k_cache.data_ptr<uint8_t>(), v_cache.data_ptr<uint8_t>(),
        state_rows.data_ptr<int32_t>(), starts.data_ptr<int32_t>(),
        lengths.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(),
        page_table.data_ptr<int32_t>(),
        partial_o.data_ptr<float>(),
        reinterpret_cast<float2 *>(partial_ml.data_ptr()),
        H_q, H_kv, max_pages, (int)ring_len, k_row_stride, v_row_stride, sink_stride,
        (int)window_size, rel_extent, (int)num_splits, (float)qk_scale
    );
    inkling2_attn_verify_merge_kernel<<<(T * H_q + 3) / 4, 128, 0, stream>>>(
        partial_o.data_ptr<float>(),
        reinterpret_cast<const float2 *>(partial_ml.data_ptr()),
        cu_seqlens_q.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        T, B, H_q, (int)num_splits
    );
}

void inkling2_qkv_prep_write_k4v8(
    torch::Tensor q_in, torch::Tensor q_scale,
    torch::Tensor rel_in, torch::Tensor rel_scale,
    torch::Tensor k_in, torch::Tensor v_in,
    torch::Tensor q_out, torch::Tensor rel_out,
    torch::Tensor k_cache, torch::Tensor ksf_cache, torch::Tensor v_cache,
    torch::Tensor positions, torch::Tensor req_of_tok,
    torch::Tensor state_rows, torch::Tensor page_table,
    int64_t ring_len,
    double qk_threshold, double rel_threshold,
    bool use_log_scale, double log_floor, double log_alpha, double eps
) {
    ensure_fp8_lut_initialized();
    const int T = (int)q_in.size(0);
    const int H_q = (int)q_in.size(1);
    const int H_kv = (int)k_in.size(1);
    const int max_pages = (int)page_table.size(1);
    const int64_t k_row_stride = k_cache.stride(0);
    const int64_t ksf_row_stride = ksf_cache.stride(0);
    const int64_t v_row_stride = v_cache.stride(0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    inkling2_q_clip_logscale_kernel<<<(T * H_q + 3) / 4, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(q_in.data_ptr()),
        q_scale.data_ptr<float>(),
        positions.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16 *>(q_out.data_ptr()),
        T, H_q, (float)qk_threshold, use_log_scale, (float)log_floor, (float)log_alpha
    );
    inkling2_rel_clip_logscale_kernel<<<(T * H_q + 7) / 8, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(rel_in.data_ptr()),
        rel_scale.data_ptr<float>(),
        positions.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16 *>(rel_out.data_ptr()),
        T, H_q, (float)rel_threshold, use_log_scale, (float)log_floor, (float)log_alpha
    );
    inkling2_kv_prep_write_k4v8_kernel<<<(T * H_kv + 3) / 4, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(k_in.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(v_in.data_ptr()),
        k_cache.data_ptr<uint8_t>(),
        ksf_cache.data_ptr<uint8_t>(),
        v_cache.data_ptr<uint8_t>(),
        positions.data_ptr<int64_t>(),
        req_of_tok.data_ptr<int32_t>(),
        state_rows.data_ptr<int32_t>(),
        page_table.data_ptr<int32_t>(),
        T, H_kv, max_pages, (int)ring_len, k_row_stride, ksf_row_stride, v_row_stride,
        (float)qk_threshold, (float)eps
    );
}

void inkling2_attn_prefill_k4v8(
    torch::Tensor q, torch::Tensor rel, torch::Tensor rpb_rows, torch::Tensor sinks,
    torch::Tensor k_cache, torch::Tensor ksf_cache, torch::Tensor v_cache,
    torch::Tensor state_rows, torch::Tensor starts, torch::Tensor lengths,
    torch::Tensor cu_seqlens_q, torch::Tensor page_table,
    torch::Tensor out,
    int64_t ring_len, int64_t window_size, int64_t max_q_len, double qk_scale,
    c10::optional<torch::Tensor> qg_gate_opt = c10::nullopt
) {
    ensure_fp8_lut_initialized();
    const int B = (int)lengths.size(0);
    const int H_q = (int)q.size(1);
    const int H_kv = (int)k_cache.size(2);
    TORCH_CHECK(H_q == H_kv * 3, "Inkling-2-Mini GQA requires H_q == 3 * H_kv");
    TORCH_CHECK(sinks.dtype() == torch::kBFloat16);
    const int max_pages = (int)page_table.size(1);
    const int rel_extent = (int)rpb_rows.size(0);
    const int64_t k_row_stride = k_cache.stride(0);
    const int64_t ksf_row_stride = ksf_cache.stride(0);
    const int64_t v_row_stride = v_cache.stride(0);
    const int64_t sink_stride = sinks.stride(0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    const int T = (int)q.size(0);
    if (T == 0 || B == 0 || max_q_len == 0) return;
    const int total_q_rows = (int)max_q_len * 3;
    const auto * qp   = reinterpret_cast<const __nv_bfloat16 *>(q.data_ptr());
    const auto * rp   = reinterpret_cast<const __nv_bfloat16 *>(rel.data_ptr());
    const auto * rpbp = reinterpret_cast<const __nv_bfloat16 *>(rpb_rows.data_ptr());
    const auto * sp   = reinterpret_cast<const __nv_bfloat16 *>(sinks.data_ptr());
    const auto * kc   = k_cache.data_ptr<uint8_t>();
    const auto * ksf  = ksf_cache.data_ptr<uint8_t>();
    const auto * vc   = v_cache.data_ptr<uint8_t>();
    const auto * srp  = state_rows.data_ptr<int32_t>();
    const auto * stp  = starts.data_ptr<int32_t>();
    const auto * lnp  = lengths.data_ptr<int32_t>();
    const auto * cup  = cu_seqlens_q.data_ptr<int32_t>();
    const auto * ptp  = page_table.data_ptr<int32_t>();
    auto * op         = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    const __nv_bfloat16 * qgp = (qg_gate_opt.has_value() && qg_gate_opt->defined())
        ? reinterpret_cast<const __nv_bfloat16 *>(qg_gate_opt->data_ptr())
        : nullptr;

    // v14 Prefill K4V8 Flash-Attention:
    //   - Specializes IS_RING (Paged vs Ring KV) to strip ring branches from all 48 paged target layers.
    //   - max_q_len <= 128 (tail prefill): W=4, BK=32 (49.7 KiB -> 2 CTAs/SM, 2x CTAs, -20%..-45% faster!)
    //   - max_q_len >  128 (bulk prefill): W=12, BK=64 aliased sm_kv + 2-stage raw_v (97.0 KiB -> 1 CTA/SM = 12w/SM,
    //     3 warps/SMSP, 168 regs, 0 spills, exact 96/64 CTAs for M=768/512, -15..17% faster than W=8 BK=64!)
    auto launch_prefill = [&](auto w_tag, auto bk_tag, auto mb_tag) {
        constexpr int W = decltype(w_tag)::value;
        constexpr int BK = decltype(bk_tag)::value;
        constexpr int MB = decltype(mb_tag)::value;
        constexpr int Q_ROWS = W * 16;
        dim3 grid((unsigned)((total_q_rows + Q_ROWS - 1) / Q_ROWS), (unsigned)H_kv, (unsigned)B);
        constexpr int SMEM = (int)sizeof(inkling2_sm87::PrefillV35SmemLayout<3, W, BK>);
        auto kern = (ring_len > 0)
            ? inkling2_sm87::inkling2_attn_prefill_k4v8_v35_kernel<3, W, BK, MB, true>
            : inkling2_sm87::inkling2_attn_prefill_k4v8_v35_kernel<3, W, BK, MB, false>;
        inkling2_sm87::ensure_dyn_smem_v35(kern, SMEM);
        kern<<<grid, W * 32, SMEM, stream>>>(
            qp, rp, rpbp, sp, kc, ksf, vc, srp, stp, lnp, cup, ptp, op,
            H_q, H_kv, max_pages, (int)ring_len, k_row_stride, ksf_row_stride, v_row_stride, sink_stride,
            (int)window_size, rel_extent, (float)qk_scale, qgp
        );
    };
    if (max_q_len > 128) {
        launch_prefill(std::integral_constant<int, 12>{}, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{});
    } else {
        launch_prefill(std::integral_constant<int, 4>{}, std::integral_constant<int, 32>{}, std::integral_constant<int, 2>{});
    }
}

void inkling2_attn_verify_k4v8(
    torch::Tensor q, torch::Tensor rel, torch::Tensor rpb_rows, torch::Tensor sinks,
    torch::Tensor k_cache, torch::Tensor ksf_cache, torch::Tensor v_cache,
    torch::Tensor state_rows, torch::Tensor starts, torch::Tensor lengths,
    torch::Tensor cu_seqlens_q, torch::Tensor page_table,
    torch::Tensor partial_o, torch::Tensor partial_ml, torch::Tensor out,
    int64_t ring_len, int64_t window_size, int64_t max_q_len, int64_t num_splits, double qk_scale
) {
    ensure_fp8_lut_initialized();
    const int T = (int)q.size(0);
    const int B = (int)lengths.size(0);
    const int H_q = (int)q.size(1);
    const int H_kv = (int)k_cache.size(2);
    TORCH_CHECK(H_q == H_kv * 3, "Inkling-2-Mini GQA requires H_q == 3 * H_kv");
    TORCH_CHECK(sinks.dtype() == torch::kBFloat16);
    TORCH_CHECK(num_splits >= 1);
    const int max_pages = (int)page_table.size(1);
    const int rel_extent = (int)rpb_rows.size(0);
    const int64_t k_row_stride = k_cache.stride(0);
    const int64_t ksf_row_stride = ksf_cache.stride(0);
    const int64_t v_row_stride = v_cache.stride(0);
    const int64_t sink_stride = sinks.stride(0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    if (T == 0 || B == 0 || max_q_len == 0) return;
    const auto * qp    = reinterpret_cast<const __nv_bfloat16 *>(q.data_ptr());
    const auto * relp  = reinterpret_cast<const __nv_bfloat16 *>(rel.data_ptr());
    const auto * rpbp  = reinterpret_cast<const __nv_bfloat16 *>(rpb_rows.data_ptr());
    const auto * sp    = reinterpret_cast<const __nv_bfloat16 *>(sinks.data_ptr());
    const auto * kp    = k_cache.data_ptr<uint8_t>();
    const auto * ksfp  = ksf_cache.data_ptr<uint8_t>();
    const auto * vp    = v_cache.data_ptr<uint8_t>();
    const auto * srowp = state_rows.data_ptr<int32_t>();
    const auto * startp = starts.data_ptr<int32_t>();
    const auto * lenp  = lengths.data_ptr<int32_t>();
    const auto * cuqp  = cu_seqlens_q.data_ptr<int32_t>();
    const auto * ptp   = page_table.data_ptr<int32_t>();
    float * pop        = partial_o.data_ptr<float>();
    auto * pmlp        = reinterpret_cast<float2 *>(partial_ml.data_ptr());

    // v15 SM87 Wave-Exact Split-K (2 CTAs/SM x 8 SMs = 16 concurrent CTAs):
    //   - H_kv >= 8 (Inkling-2-Mini target): target_splits=2 -> 16 CTAs (1 exact full wave, -0.53..-0.60 ms/step!)
    //   - H_kv <  8 (DSpark / small GQA):    target_splits=4 -> 16 CTAs
    const int target_splits = (H_kv >= 8) ? 2 : 4;
    const int launch_splits = (partial_o.is_contiguous() && partial_ml.is_contiguous() && num_splits >= target_splits)
        ? target_splits : (int)num_splits;
    auto launch_m7 = [&](auto tag_bq, auto tag_qw, auto tag_kw, auto tag_a2, auto tag_tp) {
        constexpr int BQ = decltype(tag_bq)::value;
        constexpr int QW = decltype(tag_qw)::value;
        constexpr int KW = decltype(tag_kw)::value;
        constexpr bool A2 = decltype(tag_a2)::value;
        constexpr bool TP = decltype(tag_tp)::value;
        constexpr int SMEM = (int)sizeof(inkling2_sm87::VerifyV35SmemLayout<3, BQ, QW, KW, A2, TP>);
        auto kern = inkling2_sm87::inkling2_attn_verify_k4v8_v35_kernel<3, BQ, QW, KW, 2, A2, TP>;
        inkling2_sm87::ensure_dyn_smem_v35(kern, SMEM);
        dim3 grid((unsigned)((max_q_len + BQ - 1) / BQ), (unsigned)H_kv, (unsigned)(B * launch_splits));
        kern<<<grid, QW * KW * 32, SMEM, stream>>>(
            qp, relp, rpbp, sp, kp, ksfp, vp, srowp, startp, lenp, cuqp, ptp,
            pop, pmlp,
            H_q, H_kv, max_pages, (int)ring_len, k_row_stride, ksf_row_stride, v_row_stride, sink_stride,
            (int)window_size, rel_extent, launch_splits, launch_splits, launch_splits, (float)qk_scale
        );
    };
    if (max_q_len <= 2) {
        launch_m7(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{}, std::true_type{}, std::false_type{});
    } else if (max_q_len <= 4) {
        launch_m7(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{}, std::true_type{}, std::false_type{});
    } else if (max_q_len <= 6) {
        launch_m7(std::integral_constant<int, 6>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, std::true_type{}, std::false_type{});
    } else {
        launch_m7(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, std::false_type{}, std::true_type{});
    }
    inkling2_sm87::inkling2_attn_verify_merge_v2_kernel<<<(T * H_q + 3) / 4, 128, 0, stream>>>(
        pop, pmlp, cuqp, reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        T, B, H_q, launch_splits
    );
}

void inkling2_topk8_router(
    torch::Tensor logits, torch::Tensor bias,
    torch::Tensor topk_ids, torch::Tensor topk_weights, double route_scale,
    c10::optional<torch::Tensor> d_active_m_opt = c10::nullopt
) {
    const int T = (int)logits.size(0);
    TORCH_CHECK(logits.size(1) == 128 && logits.is_contiguous() && bias.is_contiguous());
    if (T == 0) return;
    const int32_t * am = (d_active_m_opt.has_value() && d_active_m_opt->defined())
        ? d_active_m_opt->data_ptr<int32_t>() : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (logits.scalar_type() == torch::kBFloat16) {
        inkling2_topk8_router_kernel<__nv_bfloat16><<<(T + 3) / 4, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(logits.data_ptr()), bias.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
            T, (float)route_scale, am
        );
    } else {
        TORCH_CHECK(logits.scalar_type() == torch::kFloat32, "logits must be BF16 or FP32");
        inkling2_topk8_router_kernel<float><<<(T + 3) / 4, 128, 0, stream>>>(
            logits.data_ptr<float>(), bias.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
            T, (float)route_scale, am
        );
    }
}

void inkling2_sigmoid_gate_bf16(torch::Tensor x, torch::Tensor gate, torch::Tensor out) {
    const int64_t n = x.numel();
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    inkling2_sigmoid_gate_bf16_kernel<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(gate.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), n
    );
}

void inkling2_softcap_fp32(torch::Tensor src, torch::Tensor dst, double cap) {
    const int M = (int)src.size(0);
    const int V_in = (int)src.size(1);
    const int V_out = (int)dst.size(1);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)((V_out + 255) / 256), (unsigned)M);
    inkling2_softcap_fp32_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(src.data_ptr()),
        dst.data_ptr<float>(), M, V_in, V_out, (float)cap
    );
}

void inkling2_rmsnorm_bf16(torch::Tensor x, torch::Tensor weight, torch::Tensor out, double eps) {
    const int T = (int)x.size(0), H = (int)x.size(1);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    inkling2_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
        weight.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), H, (float)eps
    );
}

void inkling2_qkv_prep_write_k4v8_fused(
    torch::Tensor qg_in, torch::Tensor q_scale,
    torch::Tensor rel_in, torch::Tensor rel_scale,
    torch::Tensor k_in, torch::Tensor v_in,
    torch::Tensor q_out, torch::Tensor rel_out,
    torch::Tensor k_cache, torch::Tensor ksf_cache, torch::Tensor v_cache,
    torch::Tensor positions, torch::Tensor req_of_tok,
    torch::Tensor state_rows, torch::Tensor page_table,
    int64_t ring_len,
    double qk_threshold, double rel_threshold,
    bool use_log_scale, double log_floor, double log_alpha, double eps
) {
    ensure_fp8_lut_initialized();
    const int T = (int)q_out.size(0);
    const int H_q = (int)q_out.size(1);
    const int H_kv = (int)k_in.size(1);
    const int64_t qg_stride = qg_in.stride(0);
    const int64_t rel_stride = rel_in.stride(0);
    const int max_pages = (int)page_table.size(1);
    const int64_t k_row_stride = k_cache.stride(0);
    const int64_t ksf_row_stride = ksf_cache.stride(0);
    const int64_t v_row_stride = v_cache.stride(0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int n_warps = T * (H_q + H_kv);
    inkling2_qkv_prep_write_k4v8_fused_kernel<<<(n_warps + 3) / 4, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(qg_in.data_ptr()),
        q_scale.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16 *>(rel_in.data_ptr()),
        rel_scale.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16 *>(k_in.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(v_in.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(q_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(rel_out.data_ptr()),
        k_cache.data_ptr<uint8_t>(), ksf_cache.data_ptr<uint8_t>(), v_cache.data_ptr<uint8_t>(),
        positions.data_ptr<int64_t>(), req_of_tok.data_ptr<int32_t>(),
        state_rows.data_ptr<int32_t>(), page_table.data_ptr<int32_t>(),
        T, H_q, H_kv, qg_stride, rel_stride, max_pages, (int)ring_len,
        k_row_stride, ksf_row_stride, v_row_stride,
        (float)qk_threshold, (float)rel_threshold,
        use_log_scale, (float)log_floor, (float)log_alpha, (float)eps
    );
}

void inkling2_sigmoid_gate_strided_bf16(
    torch::Tensor x, torch::Tensor qg, torch::Tensor out,
    c10::optional<torch::Tensor> d_active_m_opt = c10::nullopt
) {
    const int T = (int)x.size(0);
    const int W = (int)x.size(1);
    if (T == 0 || W == 0) return;
    const int32_t * am = (d_active_m_opt.has_value() && d_active_m_opt->defined())
        ? d_active_m_opt->data_ptr<int32_t>() : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if ((W & 7) == 0) {
        const int vec_w = W >> 3;
        dim3 grid((unsigned)((vec_w + 255) >> 8), (unsigned)T);
        inkling2_sigmoid_gate_strided_bf16_vec8_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint4 *>(x.data_ptr()),
            reinterpret_cast<const uint4 *>(qg.data_ptr()),
            reinterpret_cast<uint4 *>(out.data_ptr()), vec_w, am
        );
    } else {
        const int64_t n = (int64_t)T * W;
        inkling2_sigmoid_gate_strided_bf16_kernel<<<(int)((n + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16 *>(qg.data_ptr()),
            reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), T, W
        );
    }
}

void inkling2_add2_bf16(
    torch::Tensor a, torch::Tensor b, torch::Tensor out,
    c10::optional<torch::Tensor> d_active_m_opt = c10::nullopt
) {
    const int64_t n = a.numel();
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int32_t * am = (d_active_m_opt.has_value() && d_active_m_opt->defined())
        ? d_active_m_opt->data_ptr<int32_t>() : nullptr;
    if (a.dim() == 2 && (a.size(1) & 7) == 0 &&
        (((uintptr_t)a.data_ptr() | (uintptr_t)b.data_ptr() | (uintptr_t)out.data_ptr()) & 15u) == 0u) {
        const int T = (int)a.size(0), vec_w = (int)(a.size(1) >> 3);
        const int64_t nv = (int64_t)T * vec_w;
        inkling2_add2_bf16_vec8_kernel<<<(int)((nv + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const uint4 *>(a.data_ptr()),
            reinterpret_cast<const uint4 *>(b.data_ptr()),
            reinterpret_cast<uint4 *>(out.data_ptr()), am, T, vec_w
        );
        return;
    }
    inkling2_add2_bf16_kernel<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(a.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(b.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), n
    );
}

void inkling2_add3_bf16(
    torch::Tensor a, torch::Tensor b, torch::Tensor c, torch::Tensor out,
    c10::optional<torch::Tensor> d_active_m_opt = c10::nullopt
) {
    const int64_t n = a.numel();
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int32_t * am = (d_active_m_opt.has_value() && d_active_m_opt->defined())
        ? d_active_m_opt->data_ptr<int32_t>() : nullptr;
    if (a.dim() == 2 && (a.size(1) & 7) == 0 &&
        (((uintptr_t)a.data_ptr() | (uintptr_t)b.data_ptr() | (uintptr_t)c.data_ptr() | (uintptr_t)out.data_ptr()) & 15u) == 0u) {
        const int T = (int)a.size(0), vec_w = (int)(a.size(1) >> 3);
        const int64_t nv = (int64_t)T * vec_w;
        inkling2_add3_bf16_vec8_kernel<<<(int)((nv + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const uint4 *>(a.data_ptr()),
            reinterpret_cast<const uint4 *>(b.data_ptr()),
            reinterpret_cast<const uint4 *>(c.data_ptr()),
            reinterpret_cast<uint4 *>(out.data_ptr()), am, T, vec_w
        );
        return;
    }
    inkling2_add3_bf16_kernel<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(a.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(b.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(c.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), n
    );
}

void inkling2_bf16_router_topk8(
    torch::Tensor x, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor topk_ids, torch::Tensor topk_weights, double route_scale,
    c10::optional<torch::Tensor> sync_counter_opt = c10::nullopt,
    c10::optional<torch::Tensor> d_active_m_opt = c10::nullopt
) {
    const int T = (int)x.size(0);
    const int H = (int)x.size(1);
    TORCH_CHECK(weight.size(0) == 128 && weight.size(1) == H);
    const bool is_bf16_w = (weight.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(is_bf16_w || weight.scalar_type() == torch::kFloat32, "router_w must be BF16 or FP32");
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const auto * xp = reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr());
    const void * wp = weight.data_ptr();
    const int32_t * am = (d_active_m_opt.has_value() && d_active_m_opt->defined())
        ? d_active_m_opt->data_ptr<int32_t>() : nullptr;
    if (T >= 1 && T <= 8 && (is_bf16_w ? ((H & 7) == 0) : ((H & 3) == 0))) {
        auto logits = torch::empty({T, 128}, x.options().dtype(torch::kFloat32));
        float * lp = logits.data_ptr<float>();
        if (is_bf16_w && (H % 64) == 0 && sync_counter_opt.has_value() && sync_counter_opt->defined()) {
            const auto * x4 = reinterpret_cast<const uint4 *>(xp);
            const auto * w4 = reinterpret_cast<const uint4 *>(wp);
            const float * bp = bias.data_ptr<float>();
            int32_t * cp = sync_counter_opt->data_ptr<int32_t>();
            int32_t * ip = topk_ids.data_ptr<int32_t>();
            float * wtp = topk_weights.data_ptr<float>();
            const float rs = (float)route_scale;
            switch (T) {
                case 1: inkling2_sm87::inkling2_router_tc_topk8_fused_v10_kernel<1, 8><<<8, 256, 0, stream>>>(x4, w4, bp, lp, cp, ip, wtp, H, rs, am); break;
                case 2: inkling2_sm87::inkling2_router_tc_topk8_fused_v10_kernel<2, 8><<<8, 256, 0, stream>>>(x4, w4, bp, lp, cp, ip, wtp, H, rs, am); break;
                case 3: inkling2_sm87::inkling2_router_tc_topk8_fused_v10_kernel<3, 8><<<8, 256, 0, stream>>>(x4, w4, bp, lp, cp, ip, wtp, H, rs, am); break;
                case 4: inkling2_sm87::inkling2_router_tc_topk8_fused_v10_kernel<4, 8><<<8, 256, 0, stream>>>(x4, w4, bp, lp, cp, ip, wtp, H, rs, am); break;
                case 5: inkling2_sm87::inkling2_router_tc_topk8_fused_v10_kernel<5, 8><<<8, 256, 0, stream>>>(x4, w4, bp, lp, cp, ip, wtp, H, rs, am); break;
                case 6: inkling2_sm87::inkling2_router_tc_topk8_fused_v10_kernel<6, 8><<<8, 256, 0, stream>>>(x4, w4, bp, lp, cp, ip, wtp, H, rs, am); break;
                case 7: inkling2_sm87::inkling2_router_tc_topk8_fused_v10_kernel<7, 8><<<8, 256, 0, stream>>>(x4, w4, bp, lp, cp, ip, wtp, H, rs, am); break;
                case 8: inkling2_sm87::inkling2_router_tc_topk8_fused_v10_kernel<8, 8><<<8, 256, 0, stream>>>(x4, w4, bp, lp, cp, ip, wtp, H, rs, am); break;
            }
            return;
        }
        if (is_bf16_w && T == 8 && (H % 64) == 0) {
            const auto * wbf = reinterpret_cast<const __nv_bfloat16 *>(wp);
            inkling2_sm87::inkling2_router_tc_small_m_kernel<8><<<8, 128, 0, stream>>>(xp, wbf, lp, H);
        } else if (is_bf16_w) {
            switch (T) {
                case 1: inkling2_router_gemv_multi_cta_kernel<1, true><<<16, 256, 0, stream>>>(xp, wp, lp, H); break;
                case 2: inkling2_router_gemv_multi_cta_kernel<2, true><<<16, 256, 0, stream>>>(xp, wp, lp, H); break;
                case 3: inkling2_router_gemv_multi_cta_kernel<3, true><<<16, 256, 0, stream>>>(xp, wp, lp, H); break;
                case 4: inkling2_router_gemv_multi_cta_kernel<4, true><<<16, 256, 0, stream>>>(xp, wp, lp, H); break;
                case 5: inkling2_router_gemv_multi_cta_kernel<5, true><<<16, 256, 0, stream>>>(xp, wp, lp, H); break;
                case 6: inkling2_router_gemv_multi_cta_kernel<6, true><<<16, 256, 0, stream>>>(xp, wp, lp, H); break;
                case 7: inkling2_router_gemv_multi_cta_kernel<7, true><<<16, 256, 0, stream>>>(xp, wp, lp, H); break;
                case 8: inkling2_router_gemv_multi_cta_kernel<8, true><<<16, 256, 0, stream>>>(xp, wp, lp, H); break;
            }
        } else {
            switch (T) {
                case 1: inkling2_router_gemv_multi_cta_kernel<1, false><<<16, 256, 0, stream>>>(xp, wp, lp, H); break;
                case 2: inkling2_router_gemv_multi_cta_kernel<2, false><<<16, 256, 0, stream>>>(xp, wp, lp, H); break;
                case 3: inkling2_router_gemv_multi_cta_kernel<3, false><<<16, 256, 0, stream>>>(xp, wp, lp, H); break;
                case 4: inkling2_router_gemv_multi_cta_kernel<4, false><<<16, 256, 0, stream>>>(xp, wp, lp, H); break;
                case 5: inkling2_router_gemv_multi_cta_kernel<5, false><<<16, 256, 0, stream>>>(xp, wp, lp, H); break;
                case 6: inkling2_router_gemv_multi_cta_kernel<6, false><<<16, 256, 0, stream>>>(xp, wp, lp, H); break;
                case 7: inkling2_router_gemv_multi_cta_kernel<7, false><<<16, 256, 0, stream>>>(xp, wp, lp, H); break;
                case 8: inkling2_router_gemv_multi_cta_kernel<8, false><<<16, 256, 0, stream>>>(xp, wp, lp, H); break;
            }
        }
        inkling2_sm87::inkling2_topk8_router_v2_kernel<<<(T + 3) / 4, 128, 0, stream>>>(
            lp, bias.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
            T, (float)route_scale
        );
        return;
    }
    const size_t smem = (size_t)(H + 128) * sizeof(float);
    if (is_bf16_w) {
        inkling2_bf16_router_topk8_kernel<true><<<T, 256, smem, stream>>>(
            xp, wp, bias.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
            H, (float)route_scale
        );
    } else {
        inkling2_bf16_router_topk8_kernel<false><<<T, 256, smem, stream>>>(
            xp, wp, bias.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
            H, (float)route_scale
        );
    }
}

void inkling2_cross_pass_probs(torch::Tensor diff, torch::Tensor queries_t, torch::Tensor probs) {
    const int T = (int)diff.size(0);
    const int H = (int)diff.size(1);
    const int S = (int)queries_t.size(1);
    if (T == 0 || S == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const bool qt_aligned16 = (reinterpret_cast<uintptr_t>(queries_t.data_ptr()) & 15u) == 0;
    if (T <= 8 && (S & 7) == 0 && (H & 3) == 0 && qt_aligned16) {
        const unsigned grid_x = (unsigned)(S >> 3);
        if (T <= 1) {
            inkling2_sm87::inkling2_cross_pass_probs_small_t_fast_kernel<1><<<grid_x, 256, 0, stream>>>(
                diff.data_ptr<float>(), queries_t.data_ptr<float>(), probs.data_ptr<float>(), T, H, S);
        } else if (T <= 4) {
            inkling2_sm87::inkling2_cross_pass_probs_small_t_fast_kernel<4><<<grid_x, 256, 0, stream>>>(
                diff.data_ptr<float>(), queries_t.data_ptr<float>(), probs.data_ptr<float>(), T, H, S);
        } else {
            inkling2_sm87::inkling2_cross_pass_probs_small_t_fast_kernel<8><<<grid_x, 256, 0, stream>>>(
                diff.data_ptr<float>(), queries_t.data_ptr<float>(), probs.data_ptr<float>(), T, H, S);
        }
        return;
    }
    dim3 grid((unsigned)((S + 15) / 16), (unsigned)((T + 15) / 16));
    inkling2_sm87::inkling2_cross_pass_probs_v2_tiled_kernel<<<grid, 256, 0, stream>>>(
        diff.data_ptr<float>(), queries_t.data_ptr<float>(), probs.data_ptr<float>(), T, H, S
    );
}

template <int M, int SUBW>
static void launch_bf16_linear_small_m_impl(
    const __nv_bfloat16 * x, const __nv_bfloat16 * w, const float * bias, void * out,
    int N, int K, bool fp32_out, bool has_bias, cudaStream_t stream
) {
    constexpr int SUBS = 128 / SUBW;
    const unsigned grid = (unsigned)((N + SUBS - 1) / SUBS);
    if (fp32_out) {
        if (has_bias) inkling2_bf16_linear_small_m_kernel<M, SUBW, true, true><<<grid, 128, 0, stream>>>(x, w, bias, out, N, K);
        else          inkling2_bf16_linear_small_m_kernel<M, SUBW, true, false><<<grid, 128, 0, stream>>>(x, w, nullptr, out, N, K);
    } else {
        if (has_bias) inkling2_bf16_linear_small_m_kernel<M, SUBW, false, true><<<grid, 128, 0, stream>>>(x, w, bias, out, N, K);
        else          inkling2_bf16_linear_small_m_kernel<M, SUBW, false, false><<<grid, 128, 0, stream>>>(x, w, nullptr, out, N, K);
    }
}

template <int M>
static void launch_bf16_linear_small_m_subw(
    const __nv_bfloat16 * x, const __nv_bfloat16 * w, const float * bias, void * out,
    int N, int K, bool fp32_out, bool has_bias, cudaStream_t stream
) {
    if ((K & 7) == 0 && (K >> 3) <= 8) {
        launch_bf16_linear_small_m_impl<M, 8>(x, w, bias, out, N, K, fp32_out, has_bias, stream);
    } else if ((K & 7) == 0 && (K >> 3) <= 16) {
        launch_bf16_linear_small_m_impl<M, 16>(x, w, bias, out, N, K, fp32_out, has_bias, stream);
    } else {
        launch_bf16_linear_small_m_impl<M, 32>(x, w, bias, out, N, K, fp32_out, has_bias, stream);
    }
}


void inkling2_bf16_linear_small_m(
    torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> bias_opt, torch::Tensor out
) {
    const int M = (int)x.size(0);
    const int K = (int)x.size(1);
    const int N = (int)w.size(0);
    TORCH_CHECK(M >= 1 && M <= 8, "inkling2_bf16_linear_small_m supports 1 <= M <= 8, got ", M);
    const bool fp32_out = (out.dtype() == torch::kFloat32);
    const bool has_bias = bias_opt.has_value() && bias_opt.value().defined();
    const float * bias_ptr = has_bias ? bias_opt.value().data_ptr<float>() : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const auto * xp = reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr());
    const auto * wp = reinterpret_cast<const __nv_bfloat16 *>(w.data_ptr());
    void * op = out.data_ptr();
    if (!has_bias && !fp32_out && (M == 1 || M == 2 || M == 4 || M == 5 || M == 6 || M == 8)) {
        if (inkling2_sm87_v35_bf16::try_launch_v35_bf16_1x(
                xp, wp, reinterpret_cast<__nv_bfloat16 *>(op), M, N, K, stream)) {
            return;
        }
    }
    switch (M) {
        case 1: launch_bf16_linear_small_m_subw<1>(xp, wp, bias_ptr, op, N, K, fp32_out, has_bias, stream); break;
        case 2: launch_bf16_linear_small_m_subw<2>(xp, wp, bias_ptr, op, N, K, fp32_out, has_bias, stream); break;
        case 3: launch_bf16_linear_small_m_subw<3>(xp, wp, bias_ptr, op, N, K, fp32_out, has_bias, stream); break;
        case 4: launch_bf16_linear_small_m_subw<4>(xp, wp, bias_ptr, op, N, K, fp32_out, has_bias, stream); break;
        case 5: launch_bf16_linear_small_m_subw<5>(xp, wp, bias_ptr, op, N, K, fp32_out, has_bias, stream); break;
        case 6: launch_bf16_linear_small_m_subw<6>(xp, wp, bias_ptr, op, N, K, fp32_out, has_bias, stream); break;
        case 7: launch_bf16_linear_small_m_subw<7>(xp, wp, bias_ptr, op, N, K, fp32_out, has_bias, stream); break;
        case 8: launch_bf16_linear_small_m_subw<8>(xp, wp, bias_ptr, op, N, K, fp32_out, has_bias, stream); break;
    }
}

void inkling2_bf16_linear_3x(
    torch::Tensor x0, torch::Tensor x1, torch::Tensor x2,
    torch::Tensor w0, torch::Tensor w1, torch::Tensor w2,
    torch::Tensor y0, torch::Tensor y1, torch::Tensor y2
) {
    TORCH_CHECK(
        x0.is_cuda() && x1.is_cuda() && x2.is_cuda() &&
        w0.is_cuda() && w1.is_cuda() && w2.is_cuda() &&
        y0.is_cuda() && y1.is_cuda() && y2.is_cuda() &&
        x0.is_contiguous() && x1.is_contiguous() && x2.is_contiguous() &&
        w0.is_contiguous() && w1.is_contiguous() && w2.is_contiguous() &&
        y0.is_contiguous() && y1.is_contiguous() && y2.is_contiguous(),
        "inkling2_bf16_linear_3x requires contiguous CUDA tensors"
    );
    TORCH_CHECK(
        (((uintptr_t)x0.data_ptr() | (uintptr_t)x1.data_ptr() | (uintptr_t)x2.data_ptr() |
          (uintptr_t)w0.data_ptr() | (uintptr_t)w1.data_ptr() | (uintptr_t)w2.data_ptr() |
          (uintptr_t)y0.data_ptr() | (uintptr_t)y1.data_ptr() | (uintptr_t)y2.data_ptr()) & 15u) == 0u,
        "inkling2_bf16_linear_3x requires 16-byte aligned pointers"
    );
    const int M = (int)x0.size(0);
    const int K = (int)x0.size(1);
    const int N = (int)w0.size(0);
    TORCH_CHECK(M == 1 || M == 2 || M == 4 || M == 5 || M == 6 || M == 8, "inkling2_bf16_linear_3x supports M in {1,2,4,5,6,8}, got ", M);
    TORCH_CHECK((K & 63) == 0 && (N & 15) == 0, "inkling2_bf16_linear_3x requires K%64==0, N%16==0");
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    inkling2_sm87_v35_bf16::launch_v35_bf16_3x(
        reinterpret_cast<const __nv_bfloat16 *>(x0.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(x1.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(x2.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(w0.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(w1.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(w2.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(y0.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(y1.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(y2.data_ptr()),
        M, N, K, stream
    );
}

void inkling2_bf16_linear_2x(
    torch::Tensor x0, torch::Tensor x1,
    torch::Tensor w0, torch::Tensor w1,
    torch::Tensor y0, torch::Tensor y1
) {
    TORCH_CHECK(
        x0.is_cuda() && x1.is_cuda() &&
        w0.is_cuda() && w1.is_cuda() &&
        y0.is_cuda() && y1.is_cuda() &&
        x0.is_contiguous() && x1.is_contiguous() &&
        w0.is_contiguous() && w1.is_contiguous() &&
        y0.is_contiguous() && y1.is_contiguous(),
        "inkling2_bf16_linear_2x requires contiguous CUDA tensors"
    );
    TORCH_CHECK(
        (((uintptr_t)x0.data_ptr() | (uintptr_t)x1.data_ptr() |
          (uintptr_t)w0.data_ptr() | (uintptr_t)w1.data_ptr() |
          (uintptr_t)y0.data_ptr() | (uintptr_t)y1.data_ptr()) & 15u) == 0u,
        "inkling2_bf16_linear_2x requires 16-byte aligned pointers"
    );
    const int M = (int)x0.size(0);
    const int K = (int)x0.size(1);
    const int N = (int)w0.size(0);
    TORCH_CHECK(M == 1 || M == 2 || M == 4 || M == 5 || M == 6 || M == 8, "inkling2_bf16_linear_2x supports M in {1,2,4,5,6,8}, got ", M);
    TORCH_CHECK((K & 7) == 0, "inkling2_bf16_linear_2x requires K%8==0");
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    inkling2_sm87_v35_bf16::launch_v35_bf16_2x(
        reinterpret_cast<const __nv_bfloat16 *>(x0.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(x1.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(w0.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(w1.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(y0.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(y1.data_ptr()),
        M, N, K, stream
    );
}

void inkling2_dspark_mix_features(
    torch::Tensor features, torch::Tensor alpha_row, torch::Tensor norm_w, torch::Tensor out, double eps
) {
    const int T = (int)features.size(0);
    const int H = (int)features.size(2);
    TORCH_CHECK(features.size(1) == 4);
    if (T == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (H == 2304) {
        inkling2_sm87::inkling2_dspark_mix_features_h2304_v2_kernel<<<T, 288, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(features.data_ptr()),
            alpha_row.data_ptr<float>(), norm_w.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), (float)eps
        );
        return;
    }
    inkling2_dspark_mix_features_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(features.data_ptr()),
        alpha_row.data_ptr<float>(), norm_w.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), H, (float)eps
    );
}

void inkling2_dspark_recurrent_gate(
    torch::Tensor dyn, torch::Tensor fixed, torch::Tensor state,
    torch::Tensor new_state, torch::Tensor latent
) {
    const int B = (int)state.size(0);
    const int R = (int)state.size(1);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    inkling2_dspark_recurrent_gate_kernel<<<(B * R + 255) / 256, 256, 0, stream>>>(
        dyn.data_ptr<float>(), fixed.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16 *>(state.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(new_state.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(latent.data_ptr()), B, R
    );
}

void inkling2_add_softcap_fp32(torch::Tensor a, torch::Tensor b, torch::Tensor out, double cap) {
    const int64_t n = a.numel();
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    inkling2_add_softcap_fp32_kernel<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(a.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(b.data_ptr()),
        out.data_ptr<float>(), n, (float)cap
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize_bf16_to_q4_0", &quantize_bf16_to_q4_0, "Exact BF16 -> Q4_0 packer (max_abs / 7.0)");
    m.def("inkling2_residual_mix", &inkling2_residual_mix, "Block Attention Residual mixture + optional RMSNorm",
          py::arg("sources"), py::arg("addend"), py::arg("queries"), py::arg("norms"), py::arg("outs"), py::arg("eps"), py::arg("d_active_m") = c10::nullopt);
    m.def("inkling2_cross_pass_prepare", &inkling2_cross_pass_prepare, "Cross-pass source RMSNorm & diff");
    m.def("inkling2_norm_cat_cross_pass", &inkling2_norm_cat_cross_pass, "Cross-pass message norm-cat",
          py::arg("hidden"), py::arg("n0"), py::arg("n1"), py::arg("probs"), py::arg("out_cat"), py::arg("stream_idx"), py::arg("num_streams"), py::arg("eps"), py::arg("d_active_m") = c10::nullopt);
    m.def("inkling2_gate_mix_rmsnorm", &inkling2_gate_mix_rmsnorm, "Message gate mix + RMSNorm",
          py::arg("hidden"), py::arg("n0"), py::arg("n1"), py::arg("probs"), py::arg("forget_gain"), py::arg("norm_w"), py::arg("out"), py::arg("stream_idx"), py::arg("num_streams"), py::arg("eps"), py::arg("d_active_m") = c10::nullopt);
    m.def("inkling2_sconv_static", &inkling2_sconv_static, "Causal k=4 static short conv");
    m.def("inkling2_sconv_dynamic", &inkling2_sconv_dynamic, "Causal k=4 dynamic short conv");
    m.def("inkling2_sconv_commit", &inkling2_sconv_commit, "Commit accepted tokens to k=4 short conv history");
    m.def("inkling2_sconv_commit_batched", &inkling2_sconv_commit_batched, "Batched commit across all 48 visits");
    m.def("inkling2_qkv_prep_write_fp8", &inkling2_qkv_prep_write_fp8, "Q/Rel clip+logscale & K/V FP8 KV write");
    m.def("inkling2_attn_decode_fp8", &inkling2_attn_decode_fp8, "SM87 FP8 Inkling-2 decode Split-K attention");
    m.def("inkling2_attn_prefill_fp8", &inkling2_attn_prefill_fp8, "SM87 FP8 Inkling-2 prefill attention");
    m.def("inkling2_attn_verify_fp8", &inkling2_attn_verify_fp8, "SM87 FP8 Inkling-2 verify Split-K attention");
    m.def("inkling2_qkv_prep_write_k4v8", &inkling2_qkv_prep_write_k4v8, "Q/Rel clip+logscale & K4_int4 + FP8-V KV write");
    m.def("inkling2_qkv_prep_write_k4v8_fused", &inkling2_qkv_prep_write_k4v8_fused, "Single-launch strided Q+Rel+K4V8 write");
    m.def("inkling2_attn_prefill_k4v8", &inkling2_attn_prefill_k4v8, "SM87 K4V8 Inkling-2 prefill attention",
          py::arg("q"), py::arg("rel"), py::arg("rpb_rows"), py::arg("sinks"),
          py::arg("k_cache"), py::arg("ksf_cache"), py::arg("v_cache"),
          py::arg("state_rows"), py::arg("starts"), py::arg("lengths"),
          py::arg("cu_seqlens_q"), py::arg("page_table"), py::arg("out"),
          py::arg("ring_len"), py::arg("window_size"), py::arg("max_q_len"), py::arg("qk_scale"),
          py::arg("qg_gate") = c10::nullopt);
    m.def("inkling2_attn_verify_k4v8", &inkling2_attn_verify_k4v8, "SM87 K4V8 Inkling-2 verify Split-K attention");
    m.def("inkling2_topk8_router", &inkling2_topk8_router, "FP32 Top-8 sigmoid+bias router",
          py::arg("logits"), py::arg("bias"), py::arg("topk_ids"), py::arg("topk_weights"), py::arg("route_scale"), py::arg("d_active_m") = c10::nullopt);
    m.def("inkling2_bf16_router_topk8", &inkling2_bf16_router_topk8, "Fused BF16xFP32 Top-8 router",
          py::arg("x"), py::arg("weight"), py::arg("bias"), py::arg("topk_ids"), py::arg("topk_weights"), py::arg("route_scale"),
          py::arg("sync_counter") = c10::nullopt, py::arg("d_active_m") = c10::nullopt);
    m.def("inkling2_cross_pass_probs", &inkling2_cross_pass_probs, "Fused cross-pass matmul + sigmoid");
    m.def("inkling2_bf16_linear_small_m", &inkling2_bf16_linear_small_m, "Small-M BF16 linear avoiding cuBLAS decode");
    m.def("inkling2_bf16_linear_3x", &inkling2_bf16_linear_3x, "v3.5 3x batched BF16 ctrl GEMV");
    m.def("inkling2_bf16_linear_2x", &inkling2_bf16_linear_2x, "v3.5 2x batched BF16 sconv_proj GEMV");
    m.def("inkling2_sigmoid_gate_bf16", &inkling2_sigmoid_gate_bf16, "Fused sigmoid head gate");
    m.def("inkling2_sigmoid_gate_strided_bf16", &inkling2_sigmoid_gate_strided_bf16, "Strided fused sigmoid head gate",
          py::arg("x"), py::arg("qg"), py::arg("out"), py::arg("d_active_m") = c10::nullopt);
    m.def("inkling2_add2_bf16", &inkling2_add2_bf16, "Fused FP32-accum BF16 add2", py::arg("a"), py::arg("b"), py::arg("out"), py::arg("d_active_m") = c10::nullopt);
    m.def("inkling2_add3_bf16", &inkling2_add3_bf16, "Fused FP32-accum BF16 add3", py::arg("a"), py::arg("b"), py::arg("c"), py::arg("out"), py::arg("d_active_m") = c10::nullopt);
    m.def("inkling2_dspark_mix_features", &inkling2_dspark_mix_features, "Fused DSpark 4-tap feature mix + RMSNorm");
    m.def("inkling2_dspark_recurrent_gate", &inkling2_dspark_recurrent_gate, "Fused exact-BF16 DSpark recurrent gate");
    m.def("inkling2_add_softcap_fp32", &inkling2_add_softcap_fp32, "Fused BF16 add + FP32 tanh softcap");
    m.def("inkling2_softcap_fp32", &inkling2_softcap_fp32, "Logit softcapping BF16 -> FP32");
    m.def("inkling2_rmsnorm_bf16", &inkling2_rmsnorm_bf16, "FP32-weight RMSNorm on BF16");
    m.def("inkling2_norm_cat_cross_pass_3x", &inkling2_norm_cat_cross_pass_3x, "Fused 3-stream local norm_cat_cross_pass",
          py::arg("hidden"), py::arg("n0"), py::arg("n1"), py::arg("probs"), py::arg("out_q"), py::arg("out_k"), py::arg("out_v"), py::arg("base_stream_idx"), py::arg("num_streams"), py::arg("eps"), py::arg("d_active_m") = c10::nullopt);
    m.def("inkling2_fused_norm_cat_down", &inkling2_fused_norm_cat_down, "Fused norm_cat + down GEMM (zero cat buffer)",
          py::arg("hidden"), py::arg("n0"), py::arg("n1"), py::arg("probs"), py::arg("w_down"), py::arg("out"), py::arg("stream_idx"), py::arg("num_streams"), py::arg("eps"), py::arg("d_active_m") = c10::nullopt);
    m.def("inkling2_fused_norm_cat_down_3x", &inkling2_fused_norm_cat_down_3x, "Fused 3x local norm_cat + down GEMM (zero cat buffers)",
          py::arg("hidden"), py::arg("n0"), py::arg("n1"), py::arg("probs"), py::arg("w_q"), py::arg("w_k"), py::arg("w_v"), py::arg("out_q"), py::arg("out_k"), py::arg("out_v"), py::arg("base_stream_idx"), py::arg("num_streams"), py::arg("eps"), py::arg("d_active_m") = c10::nullopt);
    m.def("inkling2_gate_mix_rmsnorm_3x", &inkling2_gate_mix_rmsnorm_3x, "Fused 3-stream local gate_mix_rmsnorm",
          py::arg("hidden"), py::arg("n0"), py::arg("n1"), py::arg("probs"), py::arg("fg_q"), py::arg("fg_k"), py::arg("fg_v"), py::arg("norm_w"), py::arg("out_q"), py::arg("out_k"), py::arg("out_v"), py::arg("base_stream_idx"), py::arg("num_streams"), py::arg("eps"), py::arg("d_active_m") = c10::nullopt);
    m.def("inkling2_fused_sigmoid_gate_quantize_q8_32", &inkling2_fused_sigmoid_gate_quantize_q8_32, "Fused strided sigmoid gate + Q8_32 quant");
    m.def("inkling2_sconv_static_pair", &inkling2_sconv_static_pair, "Fused K+V local static sconv");
    m.def("inkling2_fused_gate_mix_rmsnorm_fwht128_q8_128", &inkling2_fused_gate_mix_rmsnorm_fwht128_q8_128, "Fused gate_mix + RMSNorm + FWHT-128 + Q8_128",
          py::arg("hidden"), py::arg("n0"), py::arg("n1"), py::arg("probs"), py::arg("forget_gain"), py::arg("norm_w"), py::arg("signs"), py::arg("out_bf16"), py::arg("out_q8"), py::arg("stream_idx"), py::arg("num_streams"), py::arg("eps"), py::arg("tc_layout"), py::arg("use_fwht"), py::arg("d_active_m") = c10::nullopt);
}

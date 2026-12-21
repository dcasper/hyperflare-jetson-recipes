// SPDX-License-Identifier: Apache-2.0
// SM87 CUDA kernels for Ternary-Bonsai-2-9B:
//   - FWHT-4096 (block_size=4096, scale=1/64) + fused RMSNorm / GDN norm-gate-perm / Attn gate + Q8_128 quantizer
//   - PQ2_0 (2-bit ternary, group-128) aligned repack, M=1..2 sub-warp dp4a MMVQ, M=3..16 INT8 Tensor Core MMVQ (+SwiGLU),
//     vectorized dequantization, and direct row embedding lookup
//   - Q8_0 (8-bit, group-32) aligned repack, M=1..2 sub-warp dp4a MMVQ, M=3..16 INT8 Tensor Core MMVQ (+SwiGLU),
//     vectorized dequantization, and direct row embedding lookup (DFlash2 + Qwen3.5 mmproj)
//   - DFlash2 fused K/V context injection (RMSNorm + YaRN RoPE + packed FP8 KV write) and Q/K/V draft prep

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <type_traits>

namespace {

constexpr int QK_PQ2_0 = 128;
constexpr int QK_Q8_0  = 32;
constexpr int WARP_SIZE = 32;

__device__ __forceinline__ int dp4a_us(const uint32_t a, const int b, int c) {
    int res;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

__device__ __forceinline__ int dp4a_ss(const int a, const int b, int c) {
    int res;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int & c0, int & c1, int & c2, int & c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4 * ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t * ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint16_t ld_cs_u16(const void * ptr) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void cp_async_cg_16_pq2(void * smem_ptr, const void * gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4 *>(smem_ptr) = *reinterpret_cast<const uint4 *>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit_pq2() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait_pq2() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
#endif
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, offset, WARP_SIZE);
    }
    return val;
}

__device__ __forceinline__ int warp_reduce_sum_i32(int val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, offset, WARP_SIZE);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFF, val, offset, WARP_SIZE));
    }
    return val;
}

__host__ __device__ __forceinline__ int odd_pad(int M) {
    return (M & 1) ? M : (M + 1);
}

// ---------------------------------------------------------------------------
// 1. Unified Q8_128 Activation Store (supports M=1..16 for PQ2_0)
//    - M <= 2: plane-major [8_planes][bpr][cpad] of int4 (16B)
//    - M >= 3: TC-packed  [bpr][cpad][4_tid][2_u4] (128B per block/col)
//    - Scales/biases: float2 y_db[bpr][cpad] = {d, -d * isum} at byte offset bpr*cpad*128
// ---------------------------------------------------------------------------
__device__ __forceinline__ void quantize_store_q8_128_warp(
    const float x0, const float x1, const float x2, const float x3,
    uint8_t * __restrict__ vy,
    const int64_t nblk128,
    const int64_t kb,
    const int M,
    const int cpad,
    const int64_t row,
    const int lane
) {
    float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    amax = warp_reduce_max(amax);
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax == 0.0f) ? 0.0f : (127.0f / amax);
    auto qclamp = [&](float v) -> int {
        const int qi = __float2int_rn(v * inv_d);
        return max(-127, min(127, qi));
    };
    const int q0 = qclamp(x0);
    const int q1 = qclamp(x1);
    const int q2 = qclamp(x2);
    const int q3 = qclamp(x3);
    const int isum = warp_reduce_sum_i32(q0 + q1 + q2 + q3);

    auto pack4 = [](int q) -> uint32_t {
        const uint32_t b0 = (uint32_t)(uint8_t)(int8_t)q;
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFF, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xFFFFFFFF, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xFFFFFFFF, b0, 3);
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    };
    const uint32_t w0 = pack4(q0);
    const uint32_t w1 = pack4(q1);
    const uint32_t w2 = pack4(q2);
    const uint32_t w3 = pack4(q3);

    const int64_t bpr_c = nblk128 * cpad;
    if (M >= 3) {
        const uint32_t o0 = __shfl_xor_sync(0xFFFFFFFF, w0, 16);
        const uint32_t o1 = __shfl_xor_sync(0xFFFFFFFF, w1, 16);
        const uint32_t o2 = __shfl_xor_sync(0xFFFFFFFF, w2, 16);
        const uint32_t o3 = __shfl_xor_sync(0xFFFFFFFF, w3, 16);
        if ((lane & 3) == 0 && lane < 16) {
            const int tid4 = lane >> 2;
            uint4 * y_tc = reinterpret_cast<uint4 *>(vy) + (kb * cpad + row) * 8;
            y_tc[tid4 * 2 + 0] = make_uint4(w0, o0, w1, o1);
            y_tc[tid4 * 2 + 1] = make_uint4(w2, o2, w3, o3);
        }
    } else {
        if ((lane & 3) == 0) {
            const int half = lane >> 4;
            const int tid4 = (lane & 15) >> 2;
            uint32_t * y_planes32 = reinterpret_cast<uint32_t *>(vy);
            const int64_t pstep32 = bpr_c * 4;
            const int64_t base = (kb * cpad + row) * 4 + tid4;
            y_planes32[(0 + half) * pstep32 + base] = w0;
            y_planes32[(2 + half) * pstep32 + base] = w1;
            y_planes32[(4 + half) * pstep32 + base] = w2;
            y_planes32[(6 + half) * pstep32 + base] = w3;
        }
    }
    if (lane == 0) {
        float2 * y_db = reinterpret_cast<float2 *>(vy + bpr_c * 128);
        y_db[kb * cpad + row] = make_float2(d, -d * (float)isum);
    }
}

__launch_bounds__(128, 8)
__global__ void quantize_q8_128_pq2_bf16_kernel(
    const __nv_bfloat16 * __restrict__ x,
    uint8_t * __restrict__ vy,
    const int64_t K,
    const int64_t M
) {
    const int64_t bpr = K >> 7;
    const int cpad = odd_pad((int)M);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t kb = (int64_t)blockIdx.x * 4 + warp;
    const int64_t row = blockIdx.y;
    if (kb >= bpr || row >= M) return;
    const __nv_bfloat16 * xb = x + row * K + kb * 128;
    quantize_store_q8_128_warp(
        __bfloat162float(xb[  0 + lane]),
        __bfloat162float(xb[ 32 + lane]),
        __bfloat162float(xb[ 64 + lane]),
        __bfloat162float(xb[ 96 + lane]),
        vy, bpr, kb, (int)M, cpad, row, lane
    );
}

// ---------------------------------------------------------------------------
// 2. FWHT-4096 Core Device Helper (512 threads = 16 warps, 16 KiB SMEM)
//    Transforms 4096 floats held in v[0..7] per thread (elements 8*tid + 0..7)
//    and leaves the 4096 transformed floats in smem[0..4095].
// ---------------------------------------------------------------------------
__device__ __forceinline__ void fwht_4096_in_smem(
    float (&v)[8],
    float * __restrict__ smem,
    const int tid
) {
    const int lane = tid & 31;

    // Stage 0 (stride 1), Stage 1 (stride 2), Stage 2 (stride 4) in registers
    {
        float a0 = v[0] + v[1], a1 = v[0] - v[1];
        float a2 = v[2] + v[3], a3 = v[2] - v[3];
        float a4 = v[4] + v[5], a5 = v[4] - v[5];
        float a6 = v[6] + v[7], a7 = v[6] - v[7];

        float b0 = a0 + a2, b2 = a0 - a2;
        float b1 = a1 + a3, b3 = a1 - a3;
        float b4 = a4 + a6, b6 = a4 - a6;
        float b5 = a5 + a7, b7 = a5 - a7;

        v[0] = b0 + b4; v[4] = b0 - b4;
        v[1] = b1 + b5; v[5] = b1 - b5;
        v[2] = b2 + b6; v[6] = b2 - b6;
        v[3] = b3 + b7; v[7] = b3 - b7;
    }

    // Stages 3..7 (strides 8, 16, 32, 64, 128) via warp shuffles (each warp owns 256 contiguous elems)
#pragma unroll
    for (int h = 1; h < WARP_SIZE; h <<= 1) {
        const bool lo = (lane & h) == 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float o = __shfl_xor_sync(0xFFFFFFFF, v[k], h, WARP_SIZE);
            v[k] = lo ? (v[k] + o) : (o - v[k]);
        }
    }

    // Store to SMEM (contiguous per thread)
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        smem[tid * 8 + k] = v[k];
    }
    __syncthreads();

    // Stages 8..11 (strides 256, 512, 1024, 2048): 256 threads x 16 elems, zero bank conflicts!
    if (tid < 256) {
        float u[16];
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            u[c] = smem[tid + c * 256];
        }
        // Stride 256 (c stride 1)
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            float x = u[i], y = u[i + 1];
            u[i] = x + y; u[i + 1] = x - y;
        }
        // Stride 512 (c stride 2)
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                float x = u[i + k], y = u[i + k + 2];
                u[i + k] = x + y; u[i + k + 2] = x - y;
            }
        }
        // Stride 1024 (c stride 4)
#pragma unroll
        for (int i = 0; i < 16; i += 8) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float x = u[i + k], y = u[i + k + 4];
                u[i + k] = x + y; u[i + k + 4] = x - y;
            }
        }
        // Stride 2048 (c stride 8)
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float x = u[k], y = u[k + 8];
            smem[tid + k * 256]       = x + y;
            smem[tid + (k + 8) * 256] = x - y;
        }
    }
    __syncthreads();
}

template <bool HAS_SIGNS, bool INVERSE>
__launch_bounds__(512, 2)
__global__ void fwht_4096_bf16_kernel(
    const __nv_bfloat16 * __restrict__ src,
    __nv_bfloat16 * __restrict__ dst,
    const float * __restrict__ signs,
    const int64_t n_blocks,
    const int n_blk_per_row
) {
    constexpr int N = 4096;
    constexpr float SCALE = 0.015625f; // 1 / sqrt(4096)

    const int64_t r = blockIdx.x;
    if (r >= n_blocks) return;
    const int tid = threadIdx.x;
    const int blk = (int)(r % n_blk_per_row);

    const uint4 sv = __ldg(reinterpret_cast<const uint4 *>(src + r * N) + tid);
    const __nv_bfloat162 * s2 = reinterpret_cast<const __nv_bfloat162 *>(&sv);
    float v[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(s2[k]);
        v[2 * k + 0] = f.x * SCALE;
        v[2 * k + 1] = f.y * SCALE;
    }
    if constexpr (HAS_SIGNS && !INVERSE) {
        const float4 sg0 = __ldg(reinterpret_cast<const float4 *>(signs + blk * N) + tid * 2 + 0);
        const float4 sg1 = __ldg(reinterpret_cast<const float4 *>(signs + blk * N) + tid * 2 + 1);
        v[0] *= sg0.x; v[1] *= sg0.y; v[2] *= sg0.z; v[3] *= sg0.w;
        v[4] *= sg1.x; v[5] *= sg1.y; v[6] *= sg1.z; v[7] *= sg1.w;
    }

    __shared__ float smem[N];
    fwht_4096_in_smem(v, smem, tid);

    float out_v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        out_v[k] = smem[tid * 8 + k];
    }
    if constexpr (HAS_SIGNS && INVERSE) {
        const float4 sg0 = __ldg(reinterpret_cast<const float4 *>(signs + blk * N) + tid * 2 + 0);
        const float4 sg1 = __ldg(reinterpret_cast<const float4 *>(signs + blk * N) + tid * 2 + 1);
        out_v[0] *= sg0.x; out_v[1] *= sg0.y; out_v[2] *= sg0.z; out_v[3] *= sg0.w;
        out_v[4] *= sg1.x; out_v[5] *= sg1.y; out_v[6] *= sg1.z; out_v[7] *= sg1.w;
    }
    uint4 ov;
    __nv_bfloat162 * o2 = reinterpret_cast<__nv_bfloat162 *>(&ov);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        o2[k] = __floats2bfloat162_rn(out_v[2 * k + 0], out_v[2 * k + 1]);
    }
    reinterpret_cast<uint4 *>(dst + r * N)[tid] = ov;
}

template <bool HAS_SIGNS>
__launch_bounds__(512, 2)
__global__ void fused_fwht_4096_q8_128_kernel(
    const __nv_bfloat16 * __restrict__ src,
    const float * __restrict__ signs,
    uint8_t * __restrict__ vy,
    const int64_t M,
    const int64_t K
) {
    constexpr int N = 4096;
    constexpr float SCALE = 0.015625f;
    const int n_blk_4096 = (int)(K >> 12);
    const int64_t r = blockIdx.x;
    if (r >= M * n_blk_4096) return;
    const int64_t row = r / n_blk_4096;
    const int blk = (int)(r - row * n_blk_4096);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4 sv = __ldg(reinterpret_cast<const uint4 *>(src + r * N) + tid);
    const __nv_bfloat162 * s2 = reinterpret_cast<const __nv_bfloat162 *>(&sv);
    float v[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(s2[k]);
        v[2 * k + 0] = f.x * SCALE;
        v[2 * k + 1] = f.y * SCALE;
    }
    if constexpr (HAS_SIGNS) {
        const float4 sg0 = __ldg(reinterpret_cast<const float4 *>(signs + blk * N) + tid * 2 + 0);
        const float4 sg1 = __ldg(reinterpret_cast<const float4 *>(signs + blk * N) + tid * 2 + 1);
        v[0] *= sg0.x; v[1] *= sg0.y; v[2] *= sg0.z; v[3] *= sg0.w;
        v[4] *= sg1.x; v[5] *= sg1.y; v[6] *= sg1.z; v[7] *= sg1.w;
    }

    __shared__ float smem[N];
    fwht_4096_in_smem(v, smem, tid);

    const int64_t nblk128 = K >> 7;
    const int cpad = odd_pad((int)M);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = warp * 2 + p;
        const float * sm_blk = smem + sb * 128;
        quantize_store_q8_128_warp(
            sm_blk[0 + lane], sm_blk[32 + lane], sm_blk[64 + lane], sm_blk[96 + lane],
            vy, nblk128, (int64_t)blk * 32 + sb, (int)M, cpad, row, lane
        );
    }
}

template <bool HAS_SIGNS>
__launch_bounds__(512, 2)
__global__ void fused_norm_fwht_4096_q8_128_kernel(
    const __nv_bfloat16 * __restrict__ hidden,
    const float * __restrict__ rrms_in,
    const float * __restrict__ norm_w,
    const float * __restrict__ signs,
    uint8_t * __restrict__ vy,
    const int64_t M,
    const int64_t K
) {
    constexpr int N = 4096;
    constexpr float SCALE = 0.015625f;
    const int n_blk_4096 = (int)(K >> 12);
    const int64_t r = blockIdx.x;
    if (r >= M * n_blk_4096) return;
    const int64_t row = r / n_blk_4096;
    const int blk = (int)(r - row * n_blk_4096);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float rrms_sc = __ldg(rrms_in + row) * SCALE;
    const uint4 hv = __ldg(reinterpret_cast<const uint4 *>(hidden + r * N) + tid);
    const __nv_bfloat162 * h2 = reinterpret_cast<const __nv_bfloat162 *>(&hv);
    const float4 nw0 = __ldg(reinterpret_cast<const float4 *>(norm_w + blk * N) + tid * 2 + 0);
    const float4 nw1 = __ldg(reinterpret_cast<const float4 *>(norm_w + blk * N) + tid * 2 + 1);
    float2 f0 = __bfloat1622float2(h2[0]);
    float2 f1 = __bfloat1622float2(h2[1]);
    float2 f2 = __bfloat1622float2(h2[2]);
    float2 f3 = __bfloat1622float2(h2[3]);
    float v[8] = {
        f0.x * rrms_sc * nw0.x, f0.y * rrms_sc * nw0.y,
        f1.x * rrms_sc * nw0.z, f1.y * rrms_sc * nw0.w,
        f2.x * rrms_sc * nw1.x, f2.y * rrms_sc * nw1.y,
        f3.x * rrms_sc * nw1.z, f3.y * rrms_sc * nw1.w,
    };
    if constexpr (HAS_SIGNS) {
        const float4 sg0 = __ldg(reinterpret_cast<const float4 *>(signs + blk * N) + tid * 2 + 0);
        const float4 sg1 = __ldg(reinterpret_cast<const float4 *>(signs + blk * N) + tid * 2 + 1);
        v[0] *= sg0.x; v[1] *= sg0.y; v[2] *= sg0.z; v[3] *= sg0.w;
        v[4] *= sg1.x; v[5] *= sg1.y; v[6] *= sg1.z; v[7] *= sg1.w;
    }

    __shared__ float smem[N];
    fwht_4096_in_smem(v, smem, tid);

    const int64_t nblk128 = K >> 7;
    const int cpad = odd_pad((int)M);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = warp * 2 + p;
        const float * sm_blk = smem + sb * 128;
        quantize_store_q8_128_warp(
            sm_blk[0 + lane], sm_blk[32 + lane], sm_blk[64 + lane], sm_blk[96 + lane],
            vy, nblk128, (int64_t)blk * 32 + sb, (int)M, cpad, row, lane
        );
    }
}

template <bool HAS_SIGNS>
__launch_bounds__(512, 2)
__global__ void fused_gdn_norm_gate_perm_fwht_4096_q8_128_kernel(
    const __nv_bfloat16 * __restrict__ gdn_out,  // [M, num_v_heads, 128]
    const __nv_bfloat16 * __restrict__ z,        // [M, num_v_heads*128] strided
    const float * __restrict__ ssm_norm_w,       // [128]
    const float * __restrict__ signs,            // [K] or nullptr
    uint8_t * __restrict__ vy,
    const int64_t M,
    const int64_t z_row_stride,
    const float eps,
    const int num_v_heads,
    const int num_k_heads,
    const bool permute_grouped
) {
    constexpr int N = 4096;
    constexpr float SCALE = 0.015625f;
    const int n_blk_4096 = (num_v_heads * 128) >> 12;
    const int64_t r = blockIdx.x;
    if (r >= M * n_blk_4096) return;
    const int64_t row = r / n_blk_4096;
    const int blk = (int)(r - row * n_blk_4096);
    const int tid = threadIdx.x;
    const int warp = tid >> 5; // 0..15
    const int lane = tid & 31; // 0..31 -> 4 elems per lane

    __shared__ float smem[N];
    const float4 nw = __ldg(reinterpret_cast<const float4 *>(ssm_norm_w + lane * 4));
    const int rep = num_v_heads / num_k_heads;

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int local_h = warp * 2 + p;
        const int out_h = blk * 32 + local_h;
        int src_h = out_h;
        if (permute_grouped) {
            const int hk = out_h / rep;
            const int grp = out_h - hk * rep;
            src_h = grp * num_k_heads + hk;
        }
        const __nv_bfloat16 * gp = gdn_out + ((int64_t)row * num_v_heads + src_h) * 128;
        const __nv_bfloat16 * zp = z + (int64_t)row * z_row_stride + (int64_t)src_h * 128;
        const uint2 gv = __ldg(reinterpret_cast<const uint2 *>(gp + lane * 4));
        const uint2 zv = __ldg(reinterpret_cast<const uint2 *>(zp + lane * 4));
        const __nv_bfloat162 * g2 = reinterpret_cast<const __nv_bfloat162 *>(&gv);
        const __nv_bfloat162 * z2 = reinterpret_cast<const __nv_bfloat162 *>(&zv);
        float2 gf01 = __bfloat1622float2(g2[0]), gf23 = __bfloat1622float2(g2[1]);
        float2 zf01 = __bfloat1622float2(z2[0]), zf23 = __bfloat1622float2(z2[1]);

        float sq = gf01.x * gf01.x + gf01.y * gf01.y + gf23.x * gf23.x + gf23.y * gf23.y;
        sq = warp_reduce_sum(sq);
        const float rrms_sc = rsqrtf(sq * (1.0f / 128.0f) + eps) * SCALE;

        float x0 = gf01.x * rrms_sc * nw.x * (zf01.x / (1.0f + __expf(-zf01.x)));
        float x1 = gf01.y * rrms_sc * nw.y * (zf01.y / (1.0f + __expf(-zf01.y)));
        float x2 = gf23.x * rrms_sc * nw.z * (zf23.x / (1.0f + __expf(-zf23.x)));
        float x3 = gf23.y * rrms_sc * nw.w * (zf23.y / (1.0f + __expf(-zf23.y)));
        if constexpr (HAS_SIGNS) {
            const float4 sg = __ldg(reinterpret_cast<const float4 *>(signs + out_h * 128 + lane * 4));
            x0 *= sg.x; x1 *= sg.y; x2 *= sg.z; x3 *= sg.w;
        }
        float * sm_dst = smem + local_h * 128 + lane * 4;
        sm_dst[0] = x0; sm_dst[1] = x1; sm_dst[2] = x2; sm_dst[3] = x3;
    }
    __syncthreads();

    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = smem[tid * 8 + k];
    fwht_4096_in_smem(v, smem, tid);

    const int64_t nblk128 = num_v_heads;
    const int cpad = odd_pad((int)M);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = warp * 2 + p;
        const float * sm_blk = smem + sb * 128;
        quantize_store_q8_128_warp(
            sm_blk[0 + lane], sm_blk[32 + lane], sm_blk[64 + lane], sm_blk[96 + lane],
            vy, nblk128, (int64_t)blk * 32 + sb, (int)M, cpad, row, lane
        );
    }
}

template <bool HAS_SIGNS>
__launch_bounds__(512, 2)
__global__ void fused_attn_sigmoid_gate_fwht_4096_q8_128_kernel(
    const __nv_bfloat16 * __restrict__ attn_out,
    const __nv_bfloat16 * __restrict__ gate,
    const float * __restrict__ signs,
    uint8_t * __restrict__ vy,
    const int64_t M,
    const int64_t K
) {
    constexpr int N = 4096;
    constexpr float SCALE = 0.015625f;
    const int n_blk_4096 = (int)(K >> 12);
    const int64_t r = blockIdx.x;
    if (r >= M * n_blk_4096) return;
    const int64_t row = r / n_blk_4096;
    const int blk = (int)(r - row * n_blk_4096);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4 av = __ldg(reinterpret_cast<const uint4 *>(attn_out + r * N) + tid);
    const uint4 gv = __ldg(reinterpret_cast<const uint4 *>(gate + r * N) + tid);
    const __nv_bfloat162 * a2 = reinterpret_cast<const __nv_bfloat162 *>(&av);
    const __nv_bfloat162 * g2 = reinterpret_cast<const __nv_bfloat162 *>(&gv);
    float v[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 af = __bfloat1622float2(a2[k]);
        float2 gf = __bfloat1622float2(g2[k]);
        v[2 * k + 0] = af.x / (1.0f + __expf(-gf.x)) * SCALE;
        v[2 * k + 1] = af.y / (1.0f + __expf(-gf.y)) * SCALE;
    }
    if constexpr (HAS_SIGNS) {
        const float4 sg0 = __ldg(reinterpret_cast<const float4 *>(signs + blk * N) + tid * 2 + 0);
        const float4 sg1 = __ldg(reinterpret_cast<const float4 *>(signs + blk * N) + tid * 2 + 1);
        v[0] *= sg0.x; v[1] *= sg0.y; v[2] *= sg0.z; v[3] *= sg0.w;
        v[4] *= sg1.x; v[5] *= sg1.y; v[6] *= sg1.z; v[7] *= sg1.w;
    }

    __shared__ float smem[N];
    fwht_4096_in_smem(v, smem, tid);

    const int64_t nblk128 = K >> 7;
    const int cpad = odd_pad((int)M);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = warp * 2 + p;
        const float * sm_blk = smem + sb * 128;
        quantize_store_q8_128_warp(
            sm_blk[0 + lane], sm_blk[32 + lane], sm_blk[64 + lane], sm_blk[96 + lane],
            vy, nblk128, (int64_t)blk * 32 + sb, (int)M, cpad, row, lane
        );
    }
}

// ---------------------------------------------------------------------------
// 3. PQ2_0 Aligned Repack + Sub-warp MMVQ (M=1..2) + Zero-SMEM INT8 TC (M=3..16)
//    + Vectorized Dequant + Direct Embedding Lookup
// ---------------------------------------------------------------------------
// GGUF PQ2_0 block (34 bytes / 128 weights):
//   bytes [0..1]: __half d
//   bytes [2..33]: qs[32], elem j -> (qs[j >> 2] >> ((j & 3) * 2)) & 3, val = (q - 1) * d
// Aligned PQ2 layout (EXACT same 34 bytes / 128 weights):
//   qs:     uint32_t[nb * 8] (2 x uint4, 16B aligned)
//   scales: __half[nb]
//   Inside each 16-elem word grp=0..7 (e=0..15): code placed at bit (e & 3)*8 + (e >> 2)*2
//   so (word >> (2*p)) & 0x03030303u yields contiguous elements [4*p .. 4*p+3]!
__global__ void repack_pq2_0_aligned_kernel(
    const uint8_t * __restrict__ src,
    uint32_t * __restrict__ dst_qs,
    __half * __restrict__ dst_d,
    const int64_t nb
) {
    const int64_t ib = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ib >= nb) return;
    const uint8_t * blk = src + ib * 34;
    const uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
    dst_d[ib] = __ushort_as_half(d_bits);
    const uint8_t * qs = blk + 2;
    uint32_t * out = dst_qs + ib * 8;
#pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
        // 4 consecutive source bytes hold 16 consecutive 2-bit codes
        const uint8_t b0 = qs[grp * 4 + 0];
        const uint8_t b1 = qs[grp * 4 + 1];
        const uint8_t b2 = qs[grp * 4 + 2];
        const uint8_t b3 = qs[grp * 4 + 3];
        // Pack so byte k (0..3) gets bit-pairs from elements (k, k+4, k+8, k+12) -> bits (0..1, 2..3, 4..5, 6..7)
        //Wait: elem e = 4*p + k comes from byte b_p at shift 2*k!
        uint32_t word = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t bp = (p == 0) ? b0 : ((p == 1) ? b1 : ((p == 2) ? b2 : b3));
            const uint32_t c0 = (bp >> 0) & 3u;
            const uint32_t c1 = (bp >> 2) & 3u;
            const uint32_t c2 = (bp >> 4) & 3u;
            const uint32_t c3 = (bp >> 6) & 3u;
            word |= (c0 << (2 * p)) | (c1 << (8 + 2 * p)) | (c2 << (16 + 2 * p)) | (c3 << (24 + 2 * p));
        }
        out[grp] = word;
    }
}

// Pack row-major uint8 2-bit codes [nb * 128] (values 0..3) into 16B-aligned PQ2/Q2_S128 layout.
__global__ void pack_q2_s128_kernel(
    const uint8_t * __restrict__ src_q,
    uint32_t * __restrict__ dst_qs,
    const int64_t nb
) {
    const int64_t ib = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ib >= nb) return;
    const uint8_t * src = src_q + ib * 128;
    uint32_t * out = dst_qs + ib * 8;
#pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
        const uint8_t * g = src + grp * 16;
        uint32_t word = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t c0 = (uint32_t)(g[4 * p + 0] & 3u);
            const uint32_t c1 = (uint32_t)(g[4 * p + 1] & 3u);
            const uint32_t c2 = (uint32_t)(g[4 * p + 2] & 3u);
            const uint32_t c3 = (uint32_t)(g[4 * p + 3] & 3u);
            word |= (c0 << (2 * p)) | (c1 << (8 + 2 * p)) | (c2 << (16 + 2 * p)) | (c3 << (24 + 2 * p));
        }
        out[grp] = word;
    }
}

// Zero-SMEM sub-warp PQ2 / Q2_S128 MMVQ for M = 1..2 (using Q8_128 plane-major layout)
template <int NCOLS, int ROWS, bool HAS_GATE, int BLK, int SUBW, int MIN_BLKS, bool SYM4 = false>
__launch_bounds__(BLK, MIN_BLKS)
__global__ void mul_mat_vec_pq2_sw_q8128_kernel(
    const uint4 * __restrict__ qs,
    const __half * __restrict__ scales,
    const uint8_t * __restrict__ vy,
    __nv_bfloat16 * __restrict__ dst,
    const int bpr,
    const int N
) {
    constexpr int SUBS = BLK / SUBW;
    const int sub = threadIdx.x / SUBW;
    const int slane = threadIdx.x & (SUBW - 1);
    const int row0 = (blockIdx.x * SUBS + sub) * ROWS;
    if (row0 >= N) return;

    constexpr int NB = HAS_GATE ? (2 * ROWS) : ROWS;
    constexpr int CPAD = (NCOLS & 1) ? NCOLS : (NCOLS + 1);
    const int pstride = bpr * CPAD;
    const int4 * yp = reinterpret_cast<const int4 *>(vy) + slane * CPAD;
    const float2 * dbp = reinterpret_cast<const float2 *>(vy + (int64_t)bpr * CPAD * 128) + slane * CPAD;

    float sum[NCOLS][NB];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < NB; ++i) sum[j][i] = 0.0f;

    int64_t row_bi[NB];
#pragma unroll
    for (int i = 0; i < NB; ++i) {
        const int r = HAS_GATE
            ? ((2 * row0 + i < 2 * N) ? (2 * row0 + i) : (2 * N - 1))
            : ((row0 + i < N) ? (row0 + i) : (N - 1));
        row_bi[i] = (int64_t)r * bpr + slane;
    }

#pragma unroll 1
    for (int kbx = slane; kbx < bpr; kbx += SUBW) {
        uint4 w0[NB], w1[NB];
        float dw[NB];
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            w0[i] = ld_cs_u4(qs + row_bi[i] * 2 + 0);
            w1[i] = ld_cs_u4(qs + row_bi[i] * 2 + 1);
            dw[i] = __half2float(__ushort_as_half(ld_cs_u16(scales + row_bi[i])));
            row_bi[i] += SUBW;
        }
        int sumi[NCOLS][NB];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < NB; ++i) sumi[j][i] = 0;

        auto do_plane = [&](int p, uint32_t (&wp)[NB]) {
            const int4 * ypt = yp + p * pstride;
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const int4 u = __ldg(ypt + j);
#pragma unroll
                for (int i = 0; i < NB; ++i) {
                    const uint32_t w = wp[i];
                    sumi[j][i] = dp4a_us((w      ) & 0x03030303u, u.x, sumi[j][i]);
                    sumi[j][i] = dp4a_us((w >>  2) & 0x03030303u, u.y, sumi[j][i]);
                    sumi[j][i] = dp4a_us((w >>  4) & 0x03030303u, u.z, sumi[j][i]);
                    sumi[j][i] = dp4a_us((w >>  6) & 0x03030303u, u.w, sumi[j][i]);
                }
            }
        };
        uint32_t wp[NB];
#pragma unroll
        for (int i = 0; i < NB; ++i) wp[i] = w0[i].x; do_plane(0, wp);
#pragma unroll
        for (int i = 0; i < NB; ++i) wp[i] = w0[i].y; do_plane(1, wp);
#pragma unroll
        for (int i = 0; i < NB; ++i) wp[i] = w0[i].z; do_plane(2, wp);
#pragma unroll
        for (int i = 0; i < NB; ++i) wp[i] = w0[i].w; do_plane(3, wp);
#pragma unroll
        for (int i = 0; i < NB; ++i) wp[i] = w1[i].x; do_plane(4, wp);
#pragma unroll
        for (int i = 0; i < NB; ++i) wp[i] = w1[i].y; do_plane(5, wp);
#pragma unroll
        for (int i = 0; i < NB; ++i) wp[i] = w1[i].z; do_plane(6, wp);
#pragma unroll
        for (int i = 0; i < NB; ++i) wp[i] = w1[i].w; do_plane(7, wp);

        constexpr float BIAS_SCALE = SYM4 ? 1.5f : 1.0f;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float2 db = __ldg(dbp + j);
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                sum[j][i] = __fmaf_rn(dw[i], __fmaf_rn(db.x, (float)sumi[j][i], BIAS_SCALE * db.y), sum[j][i]);
            }
        }
        yp += SUBW * CPAD;
        dbp += SUBW * CPAD;
    }

#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            float v = sum[j][i];
            if constexpr (SUBW >= 32) v += __shfl_xor_sync(0xFFFFFFFF, v, 16, SUBW);
            if constexpr (SUBW >= 16) v += __shfl_xor_sync(0xFFFFFFFF, v,  8, SUBW);
            v += __shfl_xor_sync(0xFFFFFFFF, v, 4, SUBW);
            v += __shfl_xor_sync(0xFFFFFFFF, v, 2, SUBW);
            v += __shfl_xor_sync(0xFFFFFFFF, v, 1, SUBW);
            sum[j][i] = v;
        }
    }

    if (slane == 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                const int r = row0 + i;
                if (r < N) {
                    float res = sum[j][HAS_GATE ? (2 * i) : i];
                    if constexpr (HAS_GATE) {
                        const float g = sum[j][2 * i + 1];
                        res = (g / (1.0f + __expf(-g))) * res;
                    }
                    dst[(int64_t)j * N + r] = __float2bfloat16(res);
                }
            }
        }
    }
}

// Coalesced 4-block SMEM INT8 Tensor Core PQ2 / Q2_S128 kernel for M = 3..16 (100% coalesced 128B loads, zero spill)
template <int NCOLS, bool HAS_GATE, int WARPS, bool SYM4 = false, int MIN_BLKS = 8>
__launch_bounds__(WARPS * 32, MIN_BLKS)
__global__ void pq2_tc128_warp_kernel(
    const uint4 * __restrict__ qs,
    const __half * __restrict__ scales,
    const uint8_t * __restrict__ vy,
    __nv_bfloat16 * __restrict__ dst,
    const int bpr,
    const int N
) {
    constexpr int NPASS = (NCOLS + 7) >> 3; // 1 for M<=8, 2 for 9<=M<=16
    constexpr int CPAD = (NCOLS & 1) ? NCOLS : (NCOLS + 1);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;   // 0..7
    const int tid = lane & 3;    // 0..3
    const int r_sub = lane >> 3; // 0..3 (4 rows loaded in parallel)
    const int k_u4  = lane & 7;  // 0..7 (8 x 16B = 128B contiguous cache line)
    const int r_sc  = lane >> 1; // 0..15
    const int t_sc  = (lane & 1) * 2;

    const int raw_N = HAS_GATE ? (2 * N) : N;
    const int raw_row0 = (blockIdx.x * WARPS + warp) * 16;
    if (raw_row0 >= raw_N) return;

    // Stride 9 uint4s (= 36 banks) gives bank = (gid * 4) % 32: 0% bank conflicts across all 8 gids.
    __shared__ uint4 sm_qs[WARPS][16][9];
    __shared__ __half sm_sc[WARPS][16][4];

    const uint4 * y_tc = reinterpret_cast<const uint4 *>(vy);
    const float2 * y_db = reinterpret_cast<const float2 *>(vy + (int64_t)bpr * CPAD * 128);

    float sum0[NPASS], sum1[NPASS], sum2[NPASS], sum3[NPASS];
#pragma unroll
    for (int p = 0; p < NPASS; ++p) {
        sum0[p] = 0.0f; sum1[p] = 0.0f; sum2[p] = 0.0f; sum3[p] = 0.0f;
    }

    const int shift = tid * 2;
    const int r_sc_clamped = (raw_row0 + r_sc < raw_N) ? (raw_row0 + r_sc) : (raw_N - 1);
    const int r_ld0 = (raw_row0 +  0 + r_sub < raw_N) ? (raw_row0 +  0 + r_sub) : (raw_N - 1);
    const int r_ld1 = (raw_row0 +  4 + r_sub < raw_N) ? (raw_row0 +  4 + r_sub) : (raw_N - 1);
    const int r_ld2 = (raw_row0 +  8 + r_sub < raw_N) ? (raw_row0 +  8 + r_sub) : (raw_N - 1);
    const int r_ld3 = (raw_row0 + 12 + r_sub < raw_N) ? (raw_row0 + 12 + r_sub) : (raw_N - 1);

    const int kb_main = bpr & ~3;
#pragma unroll 1
    for (int kb0 = 0; kb0 < kb_main; kb0 += 4) {
        // 4 fully coalesced 128-byte DRAM cache-line loads covering 16 rows x 4 PQ2 blocks.
        sm_qs[warp][ 0 + r_sub][k_u4] = __ldg(qs + ((int64_t)r_ld0 * bpr + kb0) * 2 + k_u4);
        sm_qs[warp][ 4 + r_sub][k_u4] = __ldg(qs + ((int64_t)r_ld1 * bpr + kb0) * 2 + k_u4);
        sm_qs[warp][ 8 + r_sub][k_u4] = __ldg(qs + ((int64_t)r_ld2 * bpr + kb0) * 2 + k_u4);
        sm_qs[warp][12 + r_sub][k_u4] = __ldg(qs + ((int64_t)r_ld3 * bpr + kb0) * 2 + k_u4);
        *reinterpret_cast<uint32_t *>(&sm_sc[warp][r_sc][t_sc]) =
            __ldg(reinterpret_cast<const uint32_t *>(scales + (int64_t)r_sc_clamped * bpr + kb0 + t_sc));
        __syncwarp();

#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int kb = kb0 + t;
            const uint4 wl0 = sm_qs[warp][gid    ][2 * t + 0];
            const uint4 wl1 = sm_qs[warp][gid    ][2 * t + 1];
            const uint4 wh0 = sm_qs[warp][gid + 8][2 * t + 0];
            const uint4 wh1 = sm_qs[warp][gid + 8][2 * t + 1];
            const float d_lo = __half2float(sm_sc[warp][gid    ][t]);
            const float d_hi = __half2float(sm_sc[warp][gid + 8][t]);

#pragma unroll
            for (int p = 0; p < NPASS; ++p) {
                const int c_base = p * 8;
                const int col_b = (c_base + gid < NCOLS) ? (c_base + gid) : 0;
                const uint4 * yb = y_tc + ((int64_t)kb * CPAD + col_b) * 8 + tid * 2;
                const uint4 b03 = __ldg(yb + 0);
                const uint4 b47 = __ldg(yb + 1);

                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                mma_m16n8k32_s8(c0, c1, c2, c3, (wl0.x >> shift) & 0x03030303u, (wh0.x >> shift) & 0x03030303u, (wl0.y >> shift) & 0x03030303u, (wh0.y >> shift) & 0x03030303u, b03.x, b03.y);
                mma_m16n8k32_s8(c0, c1, c2, c3, (wl0.z >> shift) & 0x03030303u, (wh0.z >> shift) & 0x03030303u, (wl0.w >> shift) & 0x03030303u, (wh0.w >> shift) & 0x03030303u, b03.z, b03.w);
                mma_m16n8k32_s8(c0, c1, c2, c3, (wl1.x >> shift) & 0x03030303u, (wh1.x >> shift) & 0x03030303u, (wl1.y >> shift) & 0x03030303u, (wh1.y >> shift) & 0x03030303u, b47.x, b47.y);
                mma_m16n8k32_s8(c0, c1, c2, c3, (wl1.z >> shift) & 0x03030303u, (wh1.z >> shift) & 0x03030303u, (wl1.w >> shift) & 0x03030303u, (wh1.w >> shift) & 0x03030303u, b47.z, b47.w);

                const int col0 = (c_base + 2 * tid     < NCOLS) ? (c_base + 2 * tid    ) : 0;
                const int col1 = (c_base + 2 * tid + 1 < NCOLS) ? (c_base + 2 * tid + 1) : 0;
                const float2 db0 = __ldg(y_db + (int64_t)kb * CPAD + col0);
                const float2 db1 = __ldg(y_db + (int64_t)kb * CPAD + col1);
                constexpr float BIAS_SCALE = SYM4 ? 1.5f : 1.0f;
                sum0[p] = __fmaf_rn(d_lo, __fmaf_rn(db0.x, (float)c0, BIAS_SCALE * db0.y), sum0[p]);
                sum1[p] = __fmaf_rn(d_lo, __fmaf_rn(db1.x, (float)c1, BIAS_SCALE * db1.y), sum1[p]);
                sum2[p] = __fmaf_rn(d_hi, __fmaf_rn(db0.x, (float)c2, BIAS_SCALE * db0.y), sum2[p]);
                sum3[p] = __fmaf_rn(d_hi, __fmaf_rn(db1.x, (float)c3, BIAS_SCALE * db1.y), sum3[p]);
            }
        }
        __syncwarp();
    }

    // Scalar tail for bpr not divisible by 4
    const int r_lo = (raw_row0 + gid     < raw_N) ? (raw_row0 + gid    ) : (raw_N - 1);
    const int r_hi = (raw_row0 + gid + 8 < raw_N) ? (raw_row0 + gid + 8) : (raw_N - 1);
    for (int kb = kb_main; kb < bpr; ++kb) {
        const uint4 wl0 = __ldg(qs + ((int64_t)r_lo * bpr + kb) * 2 + 0);
        const uint4 wl1 = __ldg(qs + ((int64_t)r_lo * bpr + kb) * 2 + 1);
        const uint4 wh0 = __ldg(qs + ((int64_t)r_hi * bpr + kb) * 2 + 0);
        const uint4 wh1 = __ldg(qs + ((int64_t)r_hi * bpr + kb) * 2 + 1);
        const float d_lo = __half2float(__ldg(scales + (int64_t)r_lo * bpr + kb));
        const float d_hi = __half2float(__ldg(scales + (int64_t)r_hi * bpr + kb));
#pragma unroll
        for (int p = 0; p < NPASS; ++p) {
            const int c_base = p * 8;
            const int col_b = (c_base + gid < NCOLS) ? (c_base + gid) : 0;
            const uint4 * yb = y_tc + ((int64_t)kb * CPAD + col_b) * 8 + tid * 2;
            const uint4 b03 = __ldg(yb + 0);
            const uint4 b47 = __ldg(yb + 1);
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            mma_m16n8k32_s8(c0, c1, c2, c3, (wl0.x >> shift) & 0x03030303u, (wh0.x >> shift) & 0x03030303u, (wl0.y >> shift) & 0x03030303u, (wh0.y >> shift) & 0x03030303u, b03.x, b03.y);
            mma_m16n8k32_s8(c0, c1, c2, c3, (wl0.z >> shift) & 0x03030303u, (wh0.z >> shift) & 0x03030303u, (wl0.w >> shift) & 0x03030303u, (wh0.w >> shift) & 0x03030303u, b03.z, b03.w);
            mma_m16n8k32_s8(c0, c1, c2, c3, (wl1.x >> shift) & 0x03030303u, (wh1.x >> shift) & 0x03030303u, (wl1.y >> shift) & 0x03030303u, (wh1.y >> shift) & 0x03030303u, b47.x, b47.y);
            mma_m16n8k32_s8(c0, c1, c2, c3, (wl1.z >> shift) & 0x03030303u, (wh1.z >> shift) & 0x03030303u, (wl1.w >> shift) & 0x03030303u, (wh1.w >> shift) & 0x03030303u, b47.z, b47.w);
            const int col0 = (c_base + 2 * tid     < NCOLS) ? (c_base + 2 * tid    ) : 0;
            const int col1 = (c_base + 2 * tid + 1 < NCOLS) ? (c_base + 2 * tid + 1) : 0;
            const float2 db0 = __ldg(y_db + (int64_t)kb * CPAD + col0);
            const float2 db1 = __ldg(y_db + (int64_t)kb * CPAD + col1);
            constexpr float BIAS_SCALE = SYM4 ? 1.5f : 1.0f;
            sum0[p] = __fmaf_rn(d_lo, __fmaf_rn(db0.x, (float)c0, BIAS_SCALE * db0.y), sum0[p]);
            sum1[p] = __fmaf_rn(d_lo, __fmaf_rn(db1.x, (float)c1, BIAS_SCALE * db1.y), sum1[p]);
            sum2[p] = __fmaf_rn(d_hi, __fmaf_rn(db0.x, (float)c2, BIAS_SCALE * db0.y), sum2[p]);
            sum3[p] = __fmaf_rn(d_hi, __fmaf_rn(db1.x, (float)c3, BIAS_SCALE * db1.y), sum3[p]);
        }
    }

#pragma unroll
    for (int p = 0; p < NPASS; ++p) {
        const int col0 = p * 8 + 2 * tid;
        const int col1 = col0 + 1;
        if constexpr (HAS_GATE) {
            float g0 = __shfl_xor_sync(0xFFFFFFFF, sum0[p], 4);
            float g1 = __shfl_xor_sync(0xFFFFFFFF, sum1[p], 4);
            float g2 = __shfl_xor_sync(0xFFFFFFFF, sum2[p], 4);
            float g3 = __shfl_xor_sync(0xFFFFFFFF, sum3[p], 4);
            if ((gid & 1) == 0) {
                const int out_lo = (raw_row0 + gid) >> 1;
                const int out_hi = (raw_row0 + gid + 8) >> 1;
                if (col0 < NCOLS && out_lo < N) dst[(int64_t)col0 * N + out_lo] = __float2bfloat16((g0 / (1.0f + __expf(-g0))) * sum0[p]);
                if (col1 < NCOLS && out_lo < N) dst[(int64_t)col1 * N + out_lo] = __float2bfloat16((g1 / (1.0f + __expf(-g1))) * sum1[p]);
                if (col0 < NCOLS && out_hi < N) dst[(int64_t)col0 * N + out_hi] = __float2bfloat16((g2 / (1.0f + __expf(-g2))) * sum2[p]);
                if (col1 < NCOLS && out_hi < N) dst[(int64_t)col1 * N + out_hi] = __float2bfloat16((g3 / (1.0f + __expf(-g3))) * sum3[p]);
            }
        } else {
            const int out_lo = raw_row0 + gid;
            const int out_hi = raw_row0 + gid + 8;
            if (col0 < NCOLS && out_lo < N) dst[(int64_t)col0 * N + out_lo] = __float2bfloat16(sum0[p]);
            if (col1 < NCOLS && out_lo < N) dst[(int64_t)col1 * N + out_lo] = __float2bfloat16(sum1[p]);
            if (col0 < NCOLS && out_hi < N) dst[(int64_t)col0 * N + out_hi] = __float2bfloat16(sum2[p]);
            if (col1 < NCOLS && out_hi < N) dst[(int64_t)col1 * N + out_hi] = __float2bfloat16(sum3[p]);
        }
    }
}

// Single-launch SM87 INT8 Tensor Core PQ2_0 / Q2_S128 Q8_128 GEMM (+ fused row-interleaved SwiGLU) for M > 16.
// CTA tile: BN=64 output rows x BM=64 tokens, 256 threads = 8 warps (4 row-warps x 2 col-warps).
// Each warp computes 16 rows x 32 tokens (4 x m16n8k32 n-tiles), decoding each 16B-aligned PQ2 block once
// across all 4 n-tiles. Zero intermediate BF16 weight scratch.
template <bool SYM4>
__device__ __forceinline__ void pq2_tc128_do_1blk_4nt(
    const uint4 wl0,
    const uint4 wl1,
    const uint4 wh0,
    const uint4 wh1,
    const float d_lo,
    const float d_hi,
    const uint4 (* __restrict__ sm_b)[9],
    const float2 * __restrict__ sm_db,
    const int gid,
    const int tid,
    const int col_base,
    float (&acc)[4][4]
) {
    const int shift = tid * 2;
    int c[4][4];
    uint4 b03[4], b47[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int br = col_base + nt * 8 + gid;
        b03[nt] = sm_b[br][tid * 2 + 0];
        b47[nt] = sm_b[br][tid * 2 + 1];
        c[nt][0] = 0; c[nt][1] = 0; c[nt][2] = 0; c[nt][3] = 0;
    }

    {
        const uint32_t a0 = (wl0.x >> shift) & 0x03030303u;
        const uint32_t a1 = (wh0.x >> shift) & 0x03030303u;
        const uint32_t a2 = (wl0.y >> shift) & 0x03030303u;
        const uint32_t a3 = (wh0.y >> shift) & 0x03030303u;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b03[nt].x, b03[nt].y);
        }
    }
    {
        const uint32_t a0 = (wl0.z >> shift) & 0x03030303u;
        const uint32_t a1 = (wh0.z >> shift) & 0x03030303u;
        const uint32_t a2 = (wl0.w >> shift) & 0x03030303u;
        const uint32_t a3 = (wh0.w >> shift) & 0x03030303u;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b03[nt].z, b03[nt].w);
        }
    }
    {
        const uint32_t a0 = (wl1.x >> shift) & 0x03030303u;
        const uint32_t a1 = (wh1.x >> shift) & 0x03030303u;
        const uint32_t a2 = (wl1.y >> shift) & 0x03030303u;
        const uint32_t a3 = (wh1.y >> shift) & 0x03030303u;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b47[nt].x, b47[nt].y);
        }
    }
    {
        const uint32_t a0 = (wl1.z >> shift) & 0x03030303u;
        const uint32_t a1 = (wh1.z >> shift) & 0x03030303u;
        const uint32_t a2 = (wl1.w >> shift) & 0x03030303u;
        const uint32_t a3 = (wh1.w >> shift) & 0x03030303u;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b47[nt].z, b47[nt].w);
        }
    }

    constexpr float BIAS_SCALE = SYM4 ? 1.5f : 1.0f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const float2 db0 = sm_db[col_base + nt * 8 + 2 * tid + 0];
        const float2 db1 = sm_db[col_base + nt * 8 + 2 * tid + 1];
        acc[nt][0] = __fmaf_rn(d_lo, __fmaf_rn(db0.x, (float)c[nt][0], BIAS_SCALE * db0.y), acc[nt][0]);
        acc[nt][1] = __fmaf_rn(d_lo, __fmaf_rn(db1.x, (float)c[nt][1], BIAS_SCALE * db1.y), acc[nt][1]);
        acc[nt][2] = __fmaf_rn(d_hi, __fmaf_rn(db0.x, (float)c[nt][2], BIAS_SCALE * db0.y), acc[nt][2]);
        acc[nt][3] = __fmaf_rn(d_hi, __fmaf_rn(db1.x, (float)c[nt][3], BIAS_SCALE * db1.y), acc[nt][3]);
    }
}

template <bool HAS_GATE, bool SYM4 = false>
__launch_bounds__(256, 2)
__global__ void pq2_tc128_gemm_kernel(
    const uint4 * __restrict__ qs,
    const __half * __restrict__ scales,
    const uint8_t * __restrict__ vy,
    __nv_bfloat16 * __restrict__ dst,
    const int bpr,
    const int M,
    const int N
) {
    const int th = threadIdx.x;
    const int warp = th >> 5;
    const int lane = th & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int row_warp = warp >> 1;   // 0..3 (16 rows each -> 64 rows/CTA)
    const int col_warp = warp & 1;    // 0..1 (32 tokens each -> 64 tokens/CTA)

    const int raw_N = HAS_GATE ? (2 * N) : N;
    const int m0 = blockIdx.x * 64;
    const int raw_row0 = blockIdx.y * 64;
    if (m0 >= M || raw_row0 >= raw_N) return;

    // 38.0 KiB static SMEM: stride 9 uint4s (= 36 banks) gives 0% bank conflicts on both sm_w and sm_b.
    __shared__ __align__(16) uint4  sm_w[2][64][9];
    __shared__ __align__(16) __half sm_sc[2][64][4];
    __shared__ __align__(16) uint4  sm_b[2][64][9];
    __shared__ __align__(16) float2 sm_db[2][64];

    const int cpad = odd_pad(M);
    const uint4 * y_tc_base = reinterpret_cast<const uint4 *>(vy);
    const float2 * y_db_base = reinterpret_cast<const float2 *>(vy + (int64_t)bpr * cpad * 128);
    const int n_tiles = bpr >> 2;

    // Coalesced B-load indices (256 threads x 2 u4 = 512 u4 = 64 tokens x 128 B).
    const int b_row0 = th >> 3;
    const int b_col = th & 7;
    const int m_cl0 = (m0 + b_row0      < M) ? (m0 + b_row0     ) : (M - 1);
    const int m_cl1 = (m0 + b_row0 + 32 < M) ? (m0 + b_row0 + 32) : (M - 1);
    const int m_cl_db = (m0 + th < M) ? (m0 + th) : (M - 1);

    // Coalesced W-load indices: 128B per row (8 x uint4). Prologue loads all 64 rows; loop prefetches 16 rows/sub.
    const int w_r_init0 = th >> 3; // 0..31
    const int w_u = th & 7;        // 0..7
    const int gr_init0 = (raw_row0 + w_r_init0      < raw_N) ? (raw_row0 + w_r_init0     ) : (raw_N - 1);
    const int gr_init1 = (raw_row0 + w_r_init0 + 32 < raw_N) ? (raw_row0 + w_r_init0 + 32) : (raw_N - 1);

    // Prologue: load t=0 weights (512 u4 + 64 x 8B scales) and kb=0 activations + db.
    cp_async_cg_16_pq2(&sm_w[0][w_r_init0     ][w_u], qs + ((int64_t)gr_init0 * bpr) * 2 + w_u);
    cp_async_cg_16_pq2(&sm_w[0][w_r_init0 + 32][w_u], qs + ((int64_t)gr_init1 * bpr) * 2 + w_u);
    cp_async_cg_16_pq2(&sm_b[0][b_row0     ][b_col], y_tc_base + (int64_t)m_cl0 * 8 + b_col);
    cp_async_cg_16_pq2(&sm_b[0][b_row0 + 32][b_col], y_tc_base + (int64_t)m_cl1 * 8 + b_col);
    cp_async_commit_pq2();
    if (th < 64) {
        const int gr = (raw_row0 + th < raw_N) ? (raw_row0 + th) : (raw_N - 1);
        *reinterpret_cast<uint64_t *>(&sm_sc[0][th][0]) =
            __ldg(reinterpret_cast<const uint64_t *>(scales + (int64_t)gr * bpr));
        sm_db[0][th] = __ldg(y_db_base + m_cl_db);
    }
    cp_async_wait_pq2<0>();
    __syncthreads();

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int col_base = col_warp * 32;
    const int w_row_lo = row_warp * 16 + gid;
    const int w_row_hi = w_row_lo + 8;

#pragma unroll 1
    for (int kb = 0; kb < bpr; ++kb) {
        const int t = kb >> 2;
        const int sub = kb & 3;
        const int sw = t & 1;
        const int sb = kb & 1;

        if (kb + 1 < bpr) {
            const uint4 * y_next = y_tc_base + (int64_t)(kb + 1) * cpad * 8;
            cp_async_cg_16_pq2(&sm_b[sb ^ 1][b_row0     ][b_col], y_next + (int64_t)m_cl0 * 8 + b_col);
            cp_async_cg_16_pq2(&sm_b[sb ^ 1][b_row0 + 32][b_col], y_next + (int64_t)m_cl1 * 8 + b_col);
            if (t + 1 < n_tiles && th < 128) {
                const int r = (sub << 4) + (th >> 3);
                const int gr = (raw_row0 + r < raw_N) ? (raw_row0 + r) : (raw_N - 1);
                cp_async_cg_16_pq2(
                    &sm_w[sw ^ 1][r][w_u],
                    qs + ((int64_t)gr * bpr + (t + 1) * 4) * 2 + w_u
                );
            }
            cp_async_commit_pq2();
            if (th < 64) {
                sm_db[sb ^ 1][th] = __ldg(y_db_base + (int64_t)(kb + 1) * cpad + m_cl_db);
                if (t + 1 < n_tiles && th < 16) {
                    const int r = (sub << 4) + th;
                    const int gr = (raw_row0 + r < raw_N) ? (raw_row0 + r) : (raw_N - 1);
                    *reinterpret_cast<uint64_t *>(&sm_sc[sw ^ 1][r][0]) =
                        __ldg(reinterpret_cast<const uint64_t *>(scales + (int64_t)gr * bpr + (t + 1) * 4));
                }
            }
        }

        pq2_tc128_do_1blk_4nt<SYM4>(
            sm_w[sw][w_row_lo][2 * sub + 0],
            sm_w[sw][w_row_lo][2 * sub + 1],
            sm_w[sw][w_row_hi][2 * sub + 0],
            sm_w[sw][w_row_hi][2 * sub + 1],
            __half2float(sm_sc[sw][w_row_lo][sub]),
            __half2float(sm_sc[sw][w_row_hi][sub]),
            sm_b[sb],
            sm_db[sb],
            gid, tid, col_base, acc
        );

        if (kb + 1 < bpr) {
            cp_async_wait_pq2<0>();
            __syncthreads();
        }
    }

    if constexpr (HAS_GATE) {
        const int out_lo = (raw_row0 + w_row_lo) >> 1;
        const int out_hi = (raw_row0 + w_row_hi) >> 1;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float g0 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][0], 4);
            float g1 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][1], 4);
            float g2 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][2], 4);
            float g3 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][3], 4);
            if ((gid & 1) == 0) {
                const int col0 = m0 + col_base + nt * 8 + 2 * tid;
                const int col1 = col0 + 1;
                if (col0 < M && out_lo < N) dst[(int64_t)col0 * N + out_lo] = __float2bfloat16((g0 / (1.0f + __expf(-g0))) * acc[nt][0]);
                if (col1 < M && out_lo < N) dst[(int64_t)col1 * N + out_lo] = __float2bfloat16((g1 / (1.0f + __expf(-g1))) * acc[nt][1]);
                if (col0 < M && out_hi < N) dst[(int64_t)col0 * N + out_hi] = __float2bfloat16((g2 / (1.0f + __expf(-g2))) * acc[nt][2]);
                if (col1 < M && out_hi < N) dst[(int64_t)col1 * N + out_hi] = __float2bfloat16((g3 / (1.0f + __expf(-g3))) * acc[nt][3]);
            }
        }
    } else {
        const int out_lo = raw_row0 + w_row_lo;
        const int out_hi = raw_row0 + w_row_hi;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col0 = m0 + col_base + nt * 8 + 2 * tid;
            const int col1 = col0 + 1;
            if (col0 < M && out_lo < N) dst[(int64_t)col0 * N + out_lo] = __float2bfloat16(acc[nt][0]);
            if (col1 < M && out_lo < N) dst[(int64_t)col1 * N + out_lo] = __float2bfloat16(acc[nt][1]);
            if (col0 < M && out_hi < N) dst[(int64_t)col0 * N + out_hi] = __float2bfloat16(acc[nt][2]);
            if (col1 < M && out_hi < N) dst[(int64_t)col1 * N + out_hi] = __float2bfloat16(acc[nt][3]);
        }
    }
}

template <bool HAS_GATE, bool SYM4 = false>
static void launch_pq2_tc128_gemm(
    const uint4 * qs, const __half * scales,
    const uint8_t * vy, __nv_bfloat16 * dst,
    int K, int M, int N, cudaStream_t stream
) {
    static bool carveout_set = false;
    if (!carveout_set) {
        cudaFuncSetAttribute(
            pq2_tc128_gemm_kernel<HAS_GATE, SYM4>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        );
        carveout_set = true;
    }
    const int bpr = K >> 7;
    const int raw_N = HAS_GATE ? (2 * N) : N;
    // blockIdx.x = M-tiles (inner) so concurrent M-tiles reuse weight rows in L2 cache.
    dim3 grid((unsigned)((M + 63) >> 6), (unsigned)((raw_N + 63) >> 6));
    pq2_tc128_gemm_kernel<HAS_GATE, SYM4><<<grid, 256, 0, stream>>>(qs, scales, vy, dst, bpr, M, N);
}

template <int NCOLS, bool HAS_GATE, bool SYM4 = false>
static void launch_pq2_mmvq(
    const uint4 * qs, const __half * scales,
    const uint8_t * vy, __nv_bfloat16 * dst,
    int K, int N, cudaStream_t stream
) {
    const int bpr = K >> 7;
    if constexpr (NCOLS >= 3) {
        const int raw_N = HAS_GATE ? (2 * N) : N;
        if constexpr (!HAS_GATE && NCOLS <= 8) {
            if (raw_N >= 65536) {
                constexpr int WARPS = 4;
                const int grid = (raw_N + WARPS * 16 - 1) / (WARPS * 16);
                pq2_tc128_warp_kernel<NCOLS, HAS_GATE, WARPS, SYM4, 6><<<grid, WARPS * 32, 0, stream>>>(qs, scales, vy, dst, bpr, N);
                return;
            }
        }
        constexpr int WARPS = 2;
        const int grid = (raw_N + WARPS * 16 - 1) / (WARPS * 16);
        pq2_tc128_warp_kernel<NCOLS, HAS_GATE, WARPS, SYM4, 8><<<grid, WARPS * 32, 0, stream>>>(qs, scales, vy, dst, bpr, N);
        return;
    } else if constexpr (NCOLS == 1) {
        if constexpr (HAS_GATE) {
            const int grid = (N + 7) >> 3;
            mul_mat_vec_pq2_sw_q8128_kernel<1, 1, true, 64, 8, 16, SYM4><<<grid, 64, 0, stream>>>(qs, scales, vy, dst, bpr, N);
        } else {
            const int grid = (N + 7) >> 3;
            mul_mat_vec_pq2_sw_q8128_kernel<1, 1, false, 64, 8, 16, SYM4><<<grid, 64, 0, stream>>>(qs, scales, vy, dst, bpr, N);
        }
    } else {
        const int grid = (N + 7) >> 3;
        mul_mat_vec_pq2_sw_q8128_kernel<2, 1, HAS_GATE, 64, 8, 12, SYM4><<<grid, 64, 0, stream>>>(qs, scales, vy, dst, bpr, N);
    }
}

template <bool SYM4 = false>
__launch_bounds__(256)
__global__ void pq2_dequant_bf16_kernel(
    const uint32_t * __restrict__ qs,
    const __half * __restrict__ scales,
    __nv_bfloat16 * __restrict__ out,
    const int64_t nb
) {
    // 8 threads per 128-weight block -> 1 thread per uint32 (16 weights = 32B = 2 x uint4)
    const int64_t gid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t ib = gid >> 3;
    if (ib >= nb) return;
    const float d = __half2float(__ldg(scales + ib));
    const __nv_bfloat16 lut[4] = {
        __float2bfloat16(SYM4 ? (-1.5f * d) : (-d)),
        __float2bfloat16(SYM4 ? (-0.5f * d) : 0.0f),
        __float2bfloat16(SYM4 ? ( 0.5f * d) : d),
        __float2bfloat16(SYM4 ? ( 1.5f * d) : (2.0f * d)),
    };
    const uint32_t w = __ldg(qs + gid);
    uint4 out0, out1;
    __nv_bfloat16 * p0 = reinterpret_cast<__nv_bfloat16 *>(&out0);
    __nv_bfloat16 * p1 = reinterpret_cast<__nv_bfloat16 *>(&out1);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const uint32_t q = (w >> (2 * p)) & 0x03030303u;
        p0[p * 4 + 0] = lut[(q >>  0) & 3u];
        p0[p * 4 + 1] = lut[(q >>  8) & 3u];
        p0[p * 4 + 2] = lut[(q >> 16) & 3u];
        p0[p * 4 + 3] = lut[(q >> 24) & 3u];
    }
#pragma unroll
    for (int p = 2; p < 4; ++p) {
        const uint32_t q = (w >> (2 * p)) & 0x03030303u;
        p1[(p - 2) * 4 + 0] = lut[(q >>  0) & 3u];
        p1[(p - 2) * 4 + 1] = lut[(q >>  8) & 3u];
        p1[(p - 2) * 4 + 2] = lut[(q >> 16) & 3u];
        p1[(p - 2) * 4 + 3] = lut[(q >> 24) & 3u];
    }
    uint4 * dst = reinterpret_cast<uint4 *>(out) + gid * 2;
    dst[0] = out0;
    dst[1] = out1;
}

template <typename IdxT>
__launch_bounds__(256)
__global__ void pq2_embedding_bf16_kernel(
    const uint32_t * __restrict__ qs,
    const __half * __restrict__ scales,
    const IdxT * __restrict__ ids,
    __nv_bfloat16 * __restrict__ out,
    const int64_t vocab_size,
    const int64_t K
) {
    const int64_t tok = blockIdx.x;
    const int64_t id = (int64_t)ids[tok];
    const int64_t n_words = K >> 4; // 16 weights per uint32
    uint4 * dst_u4 = reinterpret_cast<uint4 *>(out + tok * K);

    if (id < 0 || id >= vocab_size) {
        const uint4 zero4 = make_uint4(0, 0, 0, 0);
        for (int64_t i = threadIdx.x; i < n_words * 2; i += blockDim.x) {
            dst_u4[i] = zero4;
        }
        return;
    }

    const int64_t bpr = K >> 7;
    const uint32_t * row_qs = qs + id * bpr * 8;
    const __half * row_sc = scales + id * bpr;

    for (int64_t wi = threadIdx.x; wi < n_words; wi += blockDim.x) {
        const int64_t ib = wi >> 3;
        const float d = __half2float(__ldg(row_sc + ib));
        const __nv_bfloat16 lut[4] = {
            __float2bfloat16(-d),
            __float2bfloat16(0.0f),
            __float2bfloat16(d),
            __float2bfloat16(2.0f * d),
        };
        const uint32_t w = __ldg(row_qs + wi);
        uint4 out0, out1;
        __nv_bfloat16 * p0 = reinterpret_cast<__nv_bfloat16 *>(&out0);
        __nv_bfloat16 * p1 = reinterpret_cast<__nv_bfloat16 *>(&out1);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const uint32_t q = (w >> (2 * p)) & 0x03030303u;
            p0[p * 4 + 0] = lut[(q >>  0) & 3u];
            p0[p * 4 + 1] = lut[(q >>  8) & 3u];
            p0[p * 4 + 2] = lut[(q >> 16) & 3u];
            p0[p * 4 + 3] = lut[(q >> 24) & 3u];
        }
#pragma unroll
        for (int p = 2; p < 4; ++p) {
            const uint32_t q = (w >> (2 * p)) & 0x03030303u;
            p1[(p - 2) * 4 + 0] = lut[(q >>  0) & 3u];
            p1[(p - 2) * 4 + 1] = lut[(q >>  8) & 3u];
            p1[(p - 2) * 4 + 2] = lut[(q >> 16) & 3u];
            p1[(p - 2) * 4 + 3] = lut[(q >> 24) & 3u];
        }
        dst_u4[wi * 2 + 0] = out0;
        dst_u4[wi * 2 + 1] = out1;
    }
}

// ---------------------------------------------------------------------------
// 4. Q8_0 Aligned Repack + Unified Q8_32 Quantizer + MMVQ (M=1..16)
//    + Vectorized Dequant + Direct Row Embedding Lookup
// ---------------------------------------------------------------------------
// GGUF Q8_0 block (34 bytes / 32 weights):
//   bytes [0..1]: __half d
//   bytes [2..33]: int8_t qs[32]
// Aligned Q8_0 layout (EXACT same 34 bytes / 32 weights):
//   qs:     int32_t[nb32 * 8] (2 x uint4, 16B aligned, exact natural byte order)
//   scales: __half[nb32]
__global__ void repack_q8_0_aligned_kernel(
    const uint8_t * __restrict__ src,
    uint32_t * __restrict__ dst_qs,
    __half * __restrict__ dst_d,
    const int64_t nb32
) {
    const int64_t ib = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ib >= nb32) return;
    const uint8_t * blk = src + ib * 34;
    const uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
    dst_d[ib] = __ushort_as_half(d_bits);
    const uint8_t * qs = blk + 2;
    uint32_t * out = dst_qs + ib * 8;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        out[g] = (uint32_t)qs[4 * g + 0]
               | ((uint32_t)qs[4 * g + 1] << 8)
               | ((uint32_t)qs[4 * g + 2] << 16)
               | ((uint32_t)qs[4 * g + 3] << 24);
    }
}

// Unified Q8_32 activation quantizer for M = 1..16:
//   y_q: uint32_t[nb32][cpad][8]   (32B per block/col)
//   y_d: float[nb32][cpad]         at byte offset nb32 * cpad * 32
__launch_bounds__(128, 8)
__global__ void quantize_q8_32_bf16_kernel(
    const __nv_bfloat16 * __restrict__ x,
    uint8_t * __restrict__ vy,
    const int64_t K,
    const int64_t M
) {
    const int64_t nb32 = K >> 5;
    const int cpad = odd_pad((int)M);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t sb = (int64_t)blockIdx.x * 4 + warp;
    const int64_t row = blockIdx.y;
    if (sb >= nb32 || row >= M) return;

    const float xi = __bfloat162float(x[row * K + sb * 32 + lane]);
    const float amax = warp_reduce_max(fabsf(xi));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax == 0.0f) ? 0.0f : (127.0f / amax);
    const int qi = max(-127, min(127, __float2int_rn(xi * inv_d)));

    const uint32_t b0 = (uint32_t)(uint8_t)(int8_t)qi;
    const uint32_t b1 = __shfl_down_sync(0xFFFFFFFF, b0, 1);
    const uint32_t b2 = __shfl_down_sync(0xFFFFFFFF, b0, 2);
    const uint32_t b3 = __shfl_down_sync(0xFFFFFFFF, b0, 3);
    if ((lane & 3) == 0) {
        const uint32_t pack = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        uint32_t * y_q = reinterpret_cast<uint32_t *>(vy);
        y_q[((int64_t)sb * cpad + row) * 8 + (lane >> 2)] = pack;
    }
    if (lane == 0) {
        float * y_d = reinterpret_cast<float *>(vy + (int64_t)nb32 * cpad * 32);
        y_d[sb * cpad + row] = d;
    }
}

// Sub-warp dp4a.s32.s32 Q8_0 MMVQ for M = 1..2 (zero SMEM, coalesced 16B loads)
template <int NCOLS, bool HAS_GATE, int SUBW, int MIN_BLKS>
__launch_bounds__(128, MIN_BLKS)
__global__ void mul_mat_vec_q8_0_sw_kernel(
    const uint4 * __restrict__ qs,
    const __half * __restrict__ scales,
    const uint8_t * __restrict__ vy,
    __nv_bfloat16 * __restrict__ dst,
    const int nb32,
    const int N
) {
    constexpr int SUBS = 128 / SUBW;
    const int sub = threadIdx.x / SUBW;
    const int slane = threadIdx.x & (SUBW - 1);
    const int row = blockIdx.x * SUBS + sub;
    if (row >= N) return;

    constexpr int NB = HAS_GATE ? 2 : 1;
    constexpr int CPAD = (NCOLS & 1) ? NCOLS : (NCOLS + 1);
    const uint4 * y_q = reinterpret_cast<const uint4 *>(vy);
    const float * y_d = reinterpret_cast<const float *>(vy + (int64_t)nb32 * CPAD * 32);

    float sum[NCOLS][NB];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < NB; ++i) sum[j][i] = 0.0f;

    const int64_t base0 = (int64_t)(HAS_GATE ? (2 * row) : row) * nb32;
    const int64_t base1 = (int64_t)(2 * row + 1) * nb32;

    for (int sb = slane; sb < nb32; sb += SUBW) {
        const uint4 w0_a = ld_cs_u4(qs + (base0 + sb) * 2 + 0);
        const uint4 w0_b = ld_cs_u4(qs + (base0 + sb) * 2 + 1);
        const float d0 = __half2float(__ushort_as_half(ld_cs_u16(scales + base0 + sb)));
        uint4 w1_a, w1_b;
        float d1 = 0.0f;
        if constexpr (HAS_GATE) {
            w1_a = ld_cs_u4(qs + (base1 + sb) * 2 + 0);
            w1_b = ld_cs_u4(qs + (base1 + sb) * 2 + 1);
            d1 = __half2float(__ushort_as_half(ld_cs_u16(scales + base1 + sb)));
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const uint4 a0 = __ldg(y_q + ((int64_t)sb * CPAD + j) * 2 + 0);
            const uint4 a1 = __ldg(y_q + ((int64_t)sb * CPAD + j) * 2 + 1);
            const float da = __ldg(y_d + (int64_t)sb * CPAD + j);
            int s0 = 0;
            s0 = dp4a_ss((int)w0_a.x, (int)a0.x, s0);
            s0 = dp4a_ss((int)w0_a.y, (int)a0.y, s0);
            s0 = dp4a_ss((int)w0_a.z, (int)a0.z, s0);
            s0 = dp4a_ss((int)w0_a.w, (int)a0.w, s0);
            s0 = dp4a_ss((int)w0_b.x, (int)a1.x, s0);
            s0 = dp4a_ss((int)w0_b.y, (int)a1.y, s0);
            s0 = dp4a_ss((int)w0_b.z, (int)a1.z, s0);
            s0 = dp4a_ss((int)w0_b.w, (int)a1.w, s0);
            sum[j][0] = __fmaf_rn(d0 * da, (float)s0, sum[j][0]);
            if constexpr (HAS_GATE) {
                int s1 = 0;
                s1 = dp4a_ss((int)w1_a.x, (int)a0.x, s1);
                s1 = dp4a_ss((int)w1_a.y, (int)a0.y, s1);
                s1 = dp4a_ss((int)w1_a.z, (int)a0.z, s1);
                s1 = dp4a_ss((int)w1_a.w, (int)a0.w, s1);
                s1 = dp4a_ss((int)w1_b.x, (int)a1.x, s1);
                s1 = dp4a_ss((int)w1_b.y, (int)a1.y, s1);
                s1 = dp4a_ss((int)w1_b.z, (int)a1.z, s1);
                s1 = dp4a_ss((int)w1_b.w, (int)a1.w, s1);
                sum[j][1] = __fmaf_rn(d1 * da, (float)s1, sum[j][1]);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            float v = sum[j][i];
            if constexpr (SUBW >= 32) v += __shfl_xor_sync(0xFFFFFFFF, v, 16, SUBW);
            if constexpr (SUBW >= 16) v += __shfl_xor_sync(0xFFFFFFFF, v,  8, SUBW);
            v += __shfl_xor_sync(0xFFFFFFFF, v, 4, SUBW);
            v += __shfl_xor_sync(0xFFFFFFFF, v, 2, SUBW);
            v += __shfl_xor_sync(0xFFFFFFFF, v, 1, SUBW);
            sum[j][i] = v;
        }
    }

    if (slane == 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float res = sum[j][0];
            if constexpr (HAS_GATE) {
                const float g = sum[j][1];
                res = (g / (1.0f + __expf(-g))) * res;
            }
            dst[(int64_t)j * N + row] = __float2bfloat16(res);
        }
    }
}

// Coalesced 4-block SMEM INT8 Tensor Core Q8_0 kernel for M = 3..16 (100% coalesced 128B loads, zero bank conflicts)
template <int NCOLS, bool HAS_GATE, int WARPS>
__launch_bounds__(WARPS * 32, 8)
__global__ void q8_0_tc32_warp_kernel(
    const uint32_t * __restrict__ qs,
    const __half * __restrict__ scales,
    const uint8_t * __restrict__ vy,
    __nv_bfloat16 * __restrict__ dst,
    const int nb32,
    const int N
) {
    constexpr int NPASS = (NCOLS + 7) >> 3;
    constexpr int CPAD = (NCOLS & 1) ? NCOLS : (NCOLS + 1);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;   // 0..7
    const int tid = lane & 3;    // 0..3
    const int r_sub = lane >> 3; // 0..3
    const int k_u4  = lane & 7;  // 0..7 (128B contiguous cache line)
    const int r_sc  = lane >> 1; // 0..15
    const int t_sc  = (lane & 1) * 2;

    const int raw_N = HAS_GATE ? (2 * N) : N;
    const int raw_row0 = (blockIdx.x * WARPS + warp) * 16;
    if (raw_row0 >= raw_N) return;

    __shared__ uint4 sm_qs[WARPS][16][9];
    __shared__ __half sm_sc[WARPS][16][4];

    const uint4 * qs4 = reinterpret_cast<const uint4 *>(qs);
    const uint32_t * y_q = reinterpret_cast<const uint32_t *>(vy);
    const float * y_d = reinterpret_cast<const float *>(vy + (int64_t)nb32 * CPAD * 32);

    float sum0[NPASS], sum1[NPASS], sum2[NPASS], sum3[NPASS];
#pragma unroll
    for (int p = 0; p < NPASS; ++p) {
        sum0[p] = 0.0f; sum1[p] = 0.0f; sum2[p] = 0.0f; sum3[p] = 0.0f;
    }

    const int r_sc_clamped = (raw_row0 + r_sc < raw_N) ? (raw_row0 + r_sc) : (raw_N - 1);
    const int r_ld0 = (raw_row0 +  0 + r_sub < raw_N) ? (raw_row0 +  0 + r_sub) : (raw_N - 1);
    const int r_ld1 = (raw_row0 +  4 + r_sub < raw_N) ? (raw_row0 +  4 + r_sub) : (raw_N - 1);
    const int r_ld2 = (raw_row0 +  8 + r_sub < raw_N) ? (raw_row0 +  8 + r_sub) : (raw_N - 1);
    const int r_ld3 = (raw_row0 + 12 + r_sub < raw_N) ? (raw_row0 + 12 + r_sub) : (raw_N - 1);

    const int sb_main = nb32 & ~3;
#pragma unroll 1
    for (int sb0 = 0; sb0 < sb_main; sb0 += 4) {
        // 4 fully coalesced 128-byte DRAM cache-line loads covering 16 rows x 4 Q8_0 blocks.
        sm_qs[warp][ 0 + r_sub][k_u4] = __ldg(qs4 + ((int64_t)r_ld0 * nb32 + sb0) * 2 + k_u4);
        sm_qs[warp][ 4 + r_sub][k_u4] = __ldg(qs4 + ((int64_t)r_ld1 * nb32 + sb0) * 2 + k_u4);
        sm_qs[warp][ 8 + r_sub][k_u4] = __ldg(qs4 + ((int64_t)r_ld2 * nb32 + sb0) * 2 + k_u4);
        sm_qs[warp][12 + r_sub][k_u4] = __ldg(qs4 + ((int64_t)r_ld3 * nb32 + sb0) * 2 + k_u4);
        *reinterpret_cast<uint32_t *>(&sm_sc[warp][r_sc][t_sc]) =
            __ldg(reinterpret_cast<const uint32_t *>(scales + (int64_t)r_sc_clamped * nb32 + sb0 + t_sc));
        __syncwarp();

#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int sb = sb0 + t;
            const uint32_t * slo = reinterpret_cast<const uint32_t *>(&sm_qs[warp][gid    ][2 * t]);
            const uint32_t * shi = reinterpret_cast<const uint32_t *>(&sm_qs[warp][gid + 8][2 * t]);
            const uint32_t a0 = slo[tid];
            const uint32_t a2 = slo[4 + tid];
            const uint32_t a1 = shi[tid];
            const uint32_t a3 = shi[4 + tid];
            const float d_lo = __half2float(sm_sc[warp][gid    ][t]);
            const float d_hi = __half2float(sm_sc[warp][gid + 8][t]);

#pragma unroll
            for (int p = 0; p < NPASS; ++p) {
                const int c_base = p * 8;
                const int col_b = (c_base + gid < NCOLS) ? (c_base + gid) : 0;
                const uint32_t * yb = y_q + ((int64_t)sb * CPAD + col_b) * 8;
                const uint32_t b0 = __ldg(yb + tid);
                const uint32_t b1 = __ldg(yb + 4 + tid);

                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);

                const int col0 = (c_base + 2 * tid     < NCOLS) ? (c_base + 2 * tid    ) : 0;
                const int col1 = (c_base + 2 * tid + 1 < NCOLS) ? (c_base + 2 * tid + 1) : 0;
                const float da0 = __ldg(y_d + (int64_t)sb * CPAD + col0);
                const float da1 = __ldg(y_d + (int64_t)sb * CPAD + col1);
                sum0[p] = __fmaf_rn(d_lo * da0, (float)c0, sum0[p]);
                sum1[p] = __fmaf_rn(d_lo * da1, (float)c1, sum1[p]);
                sum2[p] = __fmaf_rn(d_hi * da0, (float)c2, sum2[p]);
                sum3[p] = __fmaf_rn(d_hi * da1, (float)c3, sum3[p]);
            }
        }
        __syncwarp();
    }

    // Scalar tail for nb32 not divisible by 4
    const int r_lo = (raw_row0 + gid     < raw_N) ? (raw_row0 + gid    ) : (raw_N - 1);
    const int r_hi = (raw_row0 + gid + 8 < raw_N) ? (raw_row0 + gid + 8) : (raw_N - 1);
    for (int sb = sb_main; sb < nb32; ++sb) {
        const uint32_t a0 = __ldg(qs + ((int64_t)r_lo * nb32 + sb) * 8 + tid);
        const uint32_t a2 = __ldg(qs + ((int64_t)r_lo * nb32 + sb) * 8 + 4 + tid);
        const uint32_t a1 = __ldg(qs + ((int64_t)r_hi * nb32 + sb) * 8 + tid);
        const uint32_t a3 = __ldg(qs + ((int64_t)r_hi * nb32 + sb) * 8 + 4 + tid);
        const float d_lo = __half2float(__ldg(scales + (int64_t)r_lo * nb32 + sb));
        const float d_hi = __half2float(__ldg(scales + (int64_t)r_hi * nb32 + sb));
#pragma unroll
        for (int p = 0; p < NPASS; ++p) {
            const int c_base = p * 8;
            const int col_b = (c_base + gid < NCOLS) ? (c_base + gid) : 0;
            const uint32_t * yb = y_q + ((int64_t)sb * CPAD + col_b) * 8;
            const uint32_t b0 = __ldg(yb + tid);
            const uint32_t b1 = __ldg(yb + 4 + tid);
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            const int col0 = (c_base + 2 * tid     < NCOLS) ? (c_base + 2 * tid    ) : 0;
            const int col1 = (c_base + 2 * tid + 1 < NCOLS) ? (c_base + 2 * tid + 1) : 0;
            const float da0 = __ldg(y_d + (int64_t)sb * CPAD + col0);
            const float da1 = __ldg(y_d + (int64_t)sb * CPAD + col1);
            sum0[p] = __fmaf_rn(d_lo * da0, (float)c0, sum0[p]);
            sum1[p] = __fmaf_rn(d_lo * da1, (float)c1, sum1[p]);
            sum2[p] = __fmaf_rn(d_hi * da0, (float)c2, sum2[p]);
            sum3[p] = __fmaf_rn(d_hi * da1, (float)c3, sum3[p]);
        }
    }

#pragma unroll
    for (int p = 0; p < NPASS; ++p) {
        const int col0 = p * 8 + 2 * tid;
        const int col1 = col0 + 1;
        if constexpr (HAS_GATE) {
            float g0 = __shfl_xor_sync(0xFFFFFFFF, sum0[p], 4);
            float g1 = __shfl_xor_sync(0xFFFFFFFF, sum1[p], 4);
            float g2 = __shfl_xor_sync(0xFFFFFFFF, sum2[p], 4);
            float g3 = __shfl_xor_sync(0xFFFFFFFF, sum3[p], 4);
            if ((gid & 1) == 0) {
                const int out_lo = (raw_row0 + gid) >> 1;
                const int out_hi = (raw_row0 + gid + 8) >> 1;
                if (col0 < NCOLS && out_lo < N) dst[(int64_t)col0 * N + out_lo] = __float2bfloat16((g0 / (1.0f + __expf(-g0))) * sum0[p]);
                if (col1 < NCOLS && out_lo < N) dst[(int64_t)col1 * N + out_lo] = __float2bfloat16((g1 / (1.0f + __expf(-g1))) * sum1[p]);
                if (col0 < NCOLS && out_hi < N) dst[(int64_t)col0 * N + out_hi] = __float2bfloat16((g2 / (1.0f + __expf(-g2))) * sum2[p]);
                if (col1 < NCOLS && out_hi < N) dst[(int64_t)col1 * N + out_hi] = __float2bfloat16((g3 / (1.0f + __expf(-g3))) * sum3[p]);
            }
        } else {
            const int out_lo = raw_row0 + gid;
            const int out_hi = raw_row0 + gid + 8;
            if (col0 < NCOLS && out_lo < N) dst[(int64_t)col0 * N + out_lo] = __float2bfloat16(sum0[p]);
            if (col1 < NCOLS && out_lo < N) dst[(int64_t)col1 * N + out_lo] = __float2bfloat16(sum1[p]);
            if (col0 < NCOLS && out_hi < N) dst[(int64_t)col0 * N + out_hi] = __float2bfloat16(sum2[p]);
            if (col1 < NCOLS && out_hi < N) dst[(int64_t)col1 * N + out_hi] = __float2bfloat16(sum3[p]);
        }
    }
}

template <int NCOLS, bool HAS_GATE>
static void launch_q8_0_mmvq(
    const uint32_t * qs, const __half * scales,
    const uint8_t * vy, __nv_bfloat16 * dst,
    int K, int N, cudaStream_t stream
) {
    const int nb32 = K >> 5;
    if constexpr (NCOLS >= 3) {
        const int raw_N = HAS_GATE ? (2 * N) : N;
        constexpr int WARPS = 2;
        const int grid = (raw_N + WARPS * 16 - 1) / (WARPS * 16);
        q8_0_tc32_warp_kernel<NCOLS, HAS_GATE, WARPS><<<grid, WARPS * 32, 0, stream>>>(qs, scales, vy, dst, nb32, N);
        return;
    } else if constexpr (NCOLS == 1) {
        const int grid = (N + 3) >> 2;
        mul_mat_vec_q8_0_sw_kernel<1, HAS_GATE, 32, 8><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint4 *>(qs), scales, vy, dst, nb32, N);
    } else {
        const int grid = (N + 7) >> 3;
        mul_mat_vec_q8_0_sw_kernel<2, HAS_GATE, 16, 6><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint4 *>(qs), scales, vy, dst, nb32, N);
    }
}

__launch_bounds__(256)
__global__ void q8_0_dequant_bf16_kernel(
    const uint2 * __restrict__ qs,
    const __half * __restrict__ scales,
    __nv_bfloat16 * __restrict__ out,
    const int64_t nb32
) {
    // 4 threads per 32-weight block -> 1 thread per uint2 (8 int8 weights -> 1 x uint4 BF16)
    const int64_t gid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t ib = gid >> 2;
    if (ib >= nb32) return;
    const float d = __half2float(__ldg(scales + ib));
    const uint2 w = __ldg(qs + gid);
    const int8_t * q = reinterpret_cast<const int8_t *>(&w);
    uint4 outv;
    __nv_bfloat162 * o2 = reinterpret_cast<__nv_bfloat162 *>(&outv);
    o2[0] = __floats2bfloat162_rn(d * (float)q[0], d * (float)q[1]);
    o2[1] = __floats2bfloat162_rn(d * (float)q[2], d * (float)q[3]);
    o2[2] = __floats2bfloat162_rn(d * (float)q[4], d * (float)q[5]);
    o2[3] = __floats2bfloat162_rn(d * (float)q[6], d * (float)q[7]);
    reinterpret_cast<uint4 *>(out)[gid] = outv;
}

template <typename IdxT>
__launch_bounds__(256)
__global__ void q8_0_embedding_bf16_kernel(
    const uint2 * __restrict__ qs,
    const __half * __restrict__ scales,
    const IdxT * __restrict__ ids,
    __nv_bfloat16 * __restrict__ out,
    const int64_t vocab_size,
    const int64_t K
) {
    const int64_t tok = blockIdx.x;
    const int64_t id = (int64_t)ids[tok];
    const int64_t n_u2 = K >> 3; // 8 weights per uint2
    uint4 * dst_u4 = reinterpret_cast<uint4 *>(out + tok * K);

    if (id < 0 || id >= vocab_size) {
        const uint4 zero4 = make_uint4(0, 0, 0, 0);
        for (int64_t i = threadIdx.x; i < n_u2; i += blockDim.x) {
            dst_u4[i] = zero4;
        }
        return;
    }

    const int64_t nb32 = K >> 5;
    const uint2 * row_qs = qs + id * nb32 * 4;
    const __half * row_sc = scales + id * nb32;
    for (int64_t gi = threadIdx.x; gi < n_u2; gi += blockDim.x) {
        const float d = __half2float(__ldg(row_sc + (gi >> 2)));
        const uint2 w = __ldg(row_qs + gi);
        const int8_t * q = reinterpret_cast<const int8_t *>(&w);
        uint4 outv;
        __nv_bfloat162 * o2 = reinterpret_cast<__nv_bfloat162 *>(&outv);
        o2[0] = __floats2bfloat162_rn(d * (float)q[0], d * (float)q[1]);
        o2[1] = __floats2bfloat162_rn(d * (float)q[2], d * (float)q[3]);
        o2[2] = __floats2bfloat162_rn(d * (float)q[4], d * (float)q[5]);
        o2[3] = __floats2bfloat162_rn(d * (float)q[6], d * (float)q[7]);
        dst_u4[gi] = outv;
    }
}

// ---------------------------------------------------------------------------
// 5. DFlash2 Fused Context KV Write + Draft Q/K Norm + Full-128 YaRN RoPE
// ---------------------------------------------------------------------------
// Context injection: writes all num_layers (6) layers of [T, num_layers, 2, num_kv_heads, 128]
// into packed FP8 KV cache [num_pages, num_layers, 2, page_size, num_kv_heads, 128] in ONE launch!
// cos_buf, sin_buf: [T, 64] FP32 (already include YaRN mscale!)
__launch_bounds__(32, 8)
__global__ void fused_dflash_context_kv_write_packed_fp8_kernel(
    const __nv_bfloat16 * __restrict__ kv_all,    // [T, num_layers * 2 * num_kv_heads * 128]
    const float * __restrict__ k_norm_all,        // [num_layers, 128]
    const float * __restrict__ cos_buf,           // [T, 64]
    const float * __restrict__ sin_buf,           // [T, 64]
    const int64_t * __restrict__ slots,           // [T]
    __nv_fp8_e4m3 * __restrict__ kv_cache_base,   // packed FP8 [pages, num_layers, 2, page_size, num_kv_heads, 128]
    const int num_layers,
    const int num_kv_heads,
    const int page_size,
    const float eps
) {
    constexpr int HD = 128;
    const int lh = blockIdx.x; // 0 .. num_layers * num_kv_heads - 1
    const int tok = blockIdx.y;
    const int lane = threadIdx.x; // 0..31

    const int64_t slot = slots[tok];
    if (slot < 0) return;

    const int layer = lh / num_kv_heads;
    const int hkv = lh - layer * num_kv_heads;

    const int kv_w = num_kv_heads * HD;
    const int layer_in_w = 2 * kv_w;
    const __nv_bfloat16 * k_src = kv_all + ((int64_t)tok * num_layers + layer) * layer_in_w + hkv * HD;
    const __nv_bfloat16 * v_src = k_src + kv_w;
    const float * knw = k_norm_all + (int64_t)layer * HD;

    const int64_t page = slot / page_size;
    const int64_t off = slot - page * page_size;
    const int64_t plane_bytes = (int64_t)page_size * num_kv_heads * HD;
    const int64_t page_stride = (int64_t)num_layers * 2 * plane_bytes;
    const int64_t elem_off = page * page_stride + off * kv_w + hkv * HD;
    __nv_fp8_e4m3 * kc_dst = kv_cache_base + (int64_t)(layer * 2 + 0) * plane_bytes + elem_off;
    __nv_fp8_e4m3 * vc_dst = kv_cache_base + (int64_t)(layer * 2 + 1) * plane_bytes + elem_off;

    // 4 elements per lane: [lane, lane+32, lane+64, lane+96]
    const float k0 = __bfloat162float(__ldg(k_src + lane));
    const float k1 = __bfloat162float(__ldg(k_src + lane + 32));
    const float k2 = __bfloat162float(__ldg(k_src + lane + 64));
    const float k3 = __bfloat162float(__ldg(k_src + lane + 96));

    // Write V directly to FP8
    vc_dst[lane]      = __nv_fp8_e4m3(__bfloat162float(__ldg(v_src + lane)));
    vc_dst[lane + 32] = __nv_fp8_e4m3(__bfloat162float(__ldg(v_src + lane + 32)));
    vc_dst[lane + 64] = __nv_fp8_e4m3(__bfloat162float(__ldg(v_src + lane + 64)));
    vc_dst[lane + 96] = __nv_fp8_e4m3(__bfloat162float(__ldg(v_src + lane + 96)));

    float sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
    sq = warp_reduce_sum(sq);
    const float rrms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    const float n0 = k0 * rrms * __ldg(knw + lane);
    const float n1 = k1 * rrms * __ldg(knw + lane + 32);
    const float n2 = k2 * rrms * __ldg(knw + lane + 64);
    const float n3 = k3 * rrms * __ldg(knw + lane + 96);

    const float c0 = __ldg(cos_buf + (int64_t)tok * 64 + lane);
    const float s0 = __ldg(sin_buf + (int64_t)tok * 64 + lane);
    const float c1 = __ldg(cos_buf + (int64_t)tok * 64 + lane + 32);
    const float s1 = __ldg(sin_buf + (int64_t)tok * 64 + lane + 32);

    // rotate_half on 128 dims: (n0, n2) pair at lane, (n1, n3) pair at lane+32
    kc_dst[lane]      = __nv_fp8_e4m3(n0 * c0 - n2 * s0);
    kc_dst[lane + 32] = __nv_fp8_e4m3(n1 * c1 - n3 * s1);
    kc_dst[lane + 64] = __nv_fp8_e4m3(n2 * c0 + n0 * s0);
    kc_dst[lane + 96] = __nv_fp8_e4m3(n3 * c1 + n1 * s1);
}

// Draft block Q/K/V split + Q/K RMSNorm + full-128 YaRN RoPE -> BF16
__launch_bounds__(32, 8)
__global__ void fused_dflash_qkv_norm_rope_bf16_kernel(
    const __nv_bfloat16 * __restrict__ qkv_all,  // [T, (num_heads + 2*num_kv_heads) * 128]
    const float * __restrict__ q_norm_w,         // [128]
    const float * __restrict__ k_norm_w,         // [128]
    const float * __restrict__ cos_buf,          // [T, 64]
    const float * __restrict__ sin_buf,          // [T, 64]
    __nv_bfloat16 * __restrict__ q_out,          // [T, num_heads, 128]
    __nv_bfloat16 * __restrict__ k_out,          // [T, num_kv_heads, 128]
    __nv_bfloat16 * __restrict__ v_out,          // [T, num_kv_heads, 128]
    const int num_heads,
    const int num_kv_heads,
    const float eps
) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;

    const int q_w = num_heads * HD;
    const int kv_w = num_kv_heads * HD;
    const __nv_bfloat16 * row = qkv_all + (int64_t)tok * (q_w + 2 * kv_w);

    const float c0 = __ldg(cos_buf + (int64_t)tok * 64 + lane);
    const float s0 = __ldg(sin_buf + (int64_t)tok * 64 + lane);
    const float c1 = __ldg(cos_buf + (int64_t)tok * 64 + lane + 32);
    const float s1 = __ldg(sin_buf + (int64_t)tok * 64 + lane + 32);

    if (h < num_heads) {
        const __nv_bfloat16 * src = row + h * HD;
        __nv_bfloat16 * dst = q_out + ((int64_t)tok * num_heads + h) * HD;
        const float x0 = __bfloat162float(__ldg(src + lane));
        const float x1 = __bfloat162float(__ldg(src + lane + 32));
        const float x2 = __bfloat162float(__ldg(src + lane + 64));
        const float x3 = __bfloat162float(__ldg(src + lane + 96));
        float sq = warp_reduce_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
        const float rrms = rsqrtf(sq * (1.0f / 128.0f) + eps);
        const float n0 = x0 * rrms * __ldg(q_norm_w + lane);
        const float n1 = x1 * rrms * __ldg(q_norm_w + lane + 32);
        const float n2 = x2 * rrms * __ldg(q_norm_w + lane + 64);
        const float n3 = x3 * rrms * __ldg(q_norm_w + lane + 96);
        dst[lane]      = __float2bfloat16(n0 * c0 - n2 * s0);
        dst[lane + 32] = __float2bfloat16(n1 * c1 - n3 * s1);
        dst[lane + 64] = __float2bfloat16(n2 * c0 + n0 * s0);
        dst[lane + 96] = __float2bfloat16(n3 * c1 + n1 * s1);
    } else {
        const int hkv = h - num_heads;
        const __nv_bfloat16 * ks = row + q_w + hkv * HD;
        const __nv_bfloat16 * vs = row + q_w + kv_w + hkv * HD;
        __nv_bfloat16 * kd = k_out + ((int64_t)tok * num_kv_heads + hkv) * HD;
        __nv_bfloat16 * vd = v_out + ((int64_t)tok * num_kv_heads + hkv) * HD;

        vd[lane]      = __ldg(vs + lane);
        vd[lane + 32] = __ldg(vs + lane + 32);
        vd[lane + 64] = __ldg(vs + lane + 64);
        vd[lane + 96] = __ldg(vs + lane + 96);

        const float x0 = __bfloat162float(__ldg(ks + lane));
        const float x1 = __bfloat162float(__ldg(ks + lane + 32));
        const float x2 = __bfloat162float(__ldg(ks + lane + 64));
        const float x3 = __bfloat162float(__ldg(ks + lane + 96));
        float sq = warp_reduce_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
        const float rrms = rsqrtf(sq * (1.0f / 128.0f) + eps);
        const float n0 = x0 * rrms * __ldg(k_norm_w + lane);
        const float n1 = x1 * rrms * __ldg(k_norm_w + lane + 32);
        const float n2 = x2 * rrms * __ldg(k_norm_w + lane + 64);
        const float n3 = x3 * rrms * __ldg(k_norm_w + lane + 96);
        kd[lane]      = __float2bfloat16(n0 * c0 - n2 * s0);
        kd[lane + 32] = __float2bfloat16(n1 * c1 - n3 * s1);
        kd[lane + 64] = __float2bfloat16(n2 * c0 + n0 * s0);
        kd[lane + 96] = __float2bfloat16(n3 * c1 + n1 * s1);
    }
}

// ---------------------------------------------------------------------------
// 6. Q4_0 Aligned Quantizer/Repack + Unified Q8_32(db) + MMVQ/INT8-TC (M=1..16)
//    + Vectorized Dequant + Direct Row Embedding + Fused DFlash2 Block Attn+Merge
// ---------------------------------------------------------------------------
// Aligned Q4_0 layout (18 bytes / 32 weights = 0.5625 B/weight):
//   qs:     uint32_t[nb32 * 4]  (1 x uint4 = 16B per 32-weight block, 16B aligned)
//           word[t] (t=0..3) holds 4 bytes k=0..3:
//             low  nibble = u[4*t + k]      = q[4*t + k] + 8       in [0..15]
//             high nibble = u[16 + 4*t + k] = q[16 + 4*t + k] + 8  in [0..15]
//   scales: __half[nb32]
//           val[j] = d * (u[j] - 8)
__global__ void quantize_q4_0_from_q8_0_aligned_kernel(
    const uint8_t * __restrict__ src,
    uint32_t * __restrict__ dst_qs,
    __half * __restrict__ dst_d,
    const int64_t nb32
) {
    const int64_t ib = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ib >= nb32) return;
    const uint8_t * blk = src + ib * 34;
    const uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
    const float d8 = __half2float(__ushort_as_half(d_bits));
    const int8_t * q8 = reinterpret_cast<const int8_t *>(blk + 2);

    int amax = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int v = abs((int)q8[j]);
        if (v > amax) amax = v;
    }
    const float max_abs = fabsf(d8) * (float)amax;
    const __half d4_h = __float2half(max_abs * (1.0f / 7.0f));
    const float d4 = __half2float(d4_h);
    const float scale = (d4 == 0.0f) ? 0.0f : (d8 / d4);
    dst_d[ib] = d4_h;

    uint32_t * out = dst_qs + ib * 4;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        uint32_t word = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int qlo = max(-8, min(7, __float2int_rn((float)q8[4 * t + k] * scale)));
            const int qhi = max(-8, min(7, __float2int_rn((float)q8[16 + 4 * t + k] * scale)));
            const uint32_t b = (uint32_t)(qlo + 8) | ((uint32_t)(qhi + 8) << 4);
            word |= (b << (8 * k));
        }
        out[t] = word;
    }
}

// Vectorized Q8_32 activation quantizer for Q4_0 (M = 1..4096+, bit-exact with scalar Q8_32):
//   y_q:  uint4[nb32 * cpad * 2]   at byte offset 0
//   y_db: float2[nb32 * cpad]      at byte offset nb32 * cpad * 32 -> {d_x, -8 * d_x * sum(q_x)}
__launch_bounds__(128, 8)
__global__ void quantize_q8_32_v2_bf16_kernel(
    const __nv_bfloat16 * __restrict__ x,
    uint8_t * __restrict__ vy,
    const int64_t K,
    const int64_t M
) {
    const int64_t nb32 = K >> 5;
    const int cpad = (M & 1) ? (int)M : ((int)M + 1);
    const int tid_cta = threadIdx.x;
    const int blk_in_cta = tid_cta >> 2;
    const int sub_lane = tid_cta & 3;

    uint4 * y_q4 = reinterpret_cast<uint4 *>(vy);
    float2 * y_db = reinterpret_cast<float2 *>(vy + (int64_t)nb32 * cpad * 32);

    const int64_t sb = (int64_t)blockIdx.x * 32 + blk_in_cta;
    if (sb >= nb32) return;

    for (int64_t row = blockIdx.y; row < M; row += gridDim.y) {
        const uint4 v_u4 = __ldg(reinterpret_cast<const uint4 *>(x + row * K + sb * 32) + sub_lane);
        const __nv_bfloat162 * bp = reinterpret_cast<const __nv_bfloat162 *>(&v_u4);

        float f[8];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 p = __bfloat1622float2(bp[i]);
            f[2 * i + 0] = p.x;
            f[2 * i + 1] = p.y;
            amax = fmaxf(amax, fmaxf(fabsf(p.x), fabsf(p.y)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));

        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax == 0.0f) ? 0.0f : (127.0f / amax);

        int q[8];
        int sum_q = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int qi = max(-127, min(127, __float2int_rn(f[i] * inv_d)));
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
        if ((sub_lane & 1) == 0) {
            y_q4[(sb * cpad + row) * 2 + (sub_lane >> 1)] = make_uint4(w0, w1, w2, w3);
        }
        if (sub_lane == 0) {
            y_db[sb * cpad + row] = make_float2(d, -8.0f * d * (float)sum_q);
        }
    }
}

__global__ void quantize_q8_32_v2_3x_bf16_kernel(
    const __nv_bfloat16 * __restrict__ x0,
    const __nv_bfloat16 * __restrict__ x1,
    const __nv_bfloat16 * __restrict__ x2,
    uint8_t * __restrict__ vy0,
    uint8_t * __restrict__ vy1,
    uint8_t * __restrict__ vy2,
    const int64_t K,
    const int64_t M
) {
    const int64_t nb32 = K >> 5;
    const int cpad = (M & 1) ? (int)M : ((int)M + 1);
    const int tid_cta = threadIdx.x;
    const int blk_in_cta = tid_cta >> 2;
    const int sub_lane = tid_cta & 3;
    const int64_t sb = (int64_t)blockIdx.x * 32 + blk_in_cta;
    if (sb >= nb32) return;

    const int64_t ym = (int64_t)blockIdx.y;
    const int which = (int)(ym / M);
    const int64_t row = ym - (int64_t)which * M;
    const __nv_bfloat16 * x = (which == 0) ? x0 : ((which == 1) ? x1 : x2);
    uint8_t * vy = (which == 0) ? vy0 : ((which == 1) ? vy1 : vy2);

    uint4 * y_q4 = reinterpret_cast<uint4 *>(vy);
    float2 * y_db = reinterpret_cast<float2 *>(vy + (int64_t)nb32 * cpad * 32);

    const uint4 v_u4 = __ldg(reinterpret_cast<const uint4 *>(x + row * K + sb * 32) + sub_lane);
    const __nv_bfloat162 * bp = reinterpret_cast<const __nv_bfloat162 *>(&v_u4);

    float f[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 p = __bfloat1622float2(bp[i]);
        f[2 * i + 0] = p.x;
        f[2 * i + 1] = p.y;
        amax = fmaxf(amax, fmaxf(fabsf(p.x), fabsf(p.y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));

    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax == 0.0f) ? 0.0f : (127.0f / amax);

    int q[8];
    int sum_q = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int qi = max(-127, min(127, __float2int_rn(f[i] * inv_d)));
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
    if ((sub_lane & 1) == 0) {
        y_q4[(sb * cpad + row) * 2 + (sub_lane >> 1)] = make_uint4(w0, w1, w2, w3);
    }
    if (sub_lane == 0) {
        y_db[sb * cpad + row] = make_float2(d, -8.0f * d * (float)sum_q);
    }
}

// Sub-warp dp4a.u32.s32 Q4_0 MMVQ for M = 1..2 (zero SMEM, coalesced 16B loads, optional fused FP32 softcap)
template <int NCOLS, bool HAS_GATE, int SUBW, int MIN_BLKS, bool SOFTCAP_FP32 = false>
__launch_bounds__(128, MIN_BLKS)
__global__ void mul_mat_vec_q4_0_sw_kernel(
    const uint4 * __restrict__ qs,
    const __half * __restrict__ scales,
    const uint8_t * __restrict__ vy,
    void * __restrict__ dst,
    const int nb32,
    const int N,
    const float softcap = 0.0f
) {
    constexpr int SUBS = 128 / SUBW;
    const int sub = threadIdx.x / SUBW;
    const int slane = threadIdx.x & (SUBW - 1);
    const int row = blockIdx.x * SUBS + sub;
    if (row >= N) return;

    constexpr int NB = HAS_GATE ? 2 : 1;
    constexpr int CPAD = (NCOLS & 1) ? NCOLS : (NCOLS + 1);
    const uint4 * y_q = reinterpret_cast<const uint4 *>(vy);
    const float2 * y_db = reinterpret_cast<const float2 *>(vy + (int64_t)nb32 * CPAD * 32);

    float sum[NCOLS][NB];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < NB; ++i) sum[j][i] = 0.0f;

    const int64_t base0 = (int64_t)(HAS_GATE ? (2 * row) : row) * nb32;
    const int64_t base1 = (int64_t)(2 * row + 1) * nb32;

    for (int sb = slane; sb < nb32; sb += SUBW) {
        const uint4 w0 = ld_cs_u4(qs + base0 + sb);
        const float d0 = __half2float(__ushort_as_half(ld_cs_u16(scales + base0 + sb)));
        uint4 w1;
        float d1 = 0.0f;
        if constexpr (HAS_GATE) {
            w1 = ld_cs_u4(qs + base1 + sb);
            d1 = __half2float(__ushort_as_half(ld_cs_u16(scales + base1 + sb)));
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const uint4 a0 = __ldg(y_q + ((int64_t)sb * CPAD + j) * 2 + 0);
            const uint4 a1 = __ldg(y_q + ((int64_t)sb * CPAD + j) * 2 + 1);
            const float2 db = __ldg(y_db + (int64_t)sb * CPAD + j);
            int s0 = 0;
            s0 = dp4a_us(w0.x & 0x0F0F0F0Fu, (int)a0.x, s0);
            s0 = dp4a_us(w0.y & 0x0F0F0F0Fu, (int)a0.y, s0);
            s0 = dp4a_us(w0.z & 0x0F0F0F0Fu, (int)a0.z, s0);
            s0 = dp4a_us(w0.w & 0x0F0F0F0Fu, (int)a0.w, s0);
            s0 = dp4a_us((w0.x >> 4) & 0x0F0F0F0Fu, (int)a1.x, s0);
            s0 = dp4a_us((w0.y >> 4) & 0x0F0F0F0Fu, (int)a1.y, s0);
            s0 = dp4a_us((w0.z >> 4) & 0x0F0F0F0Fu, (int)a1.z, s0);
            s0 = dp4a_us((w0.w >> 4) & 0x0F0F0F0Fu, (int)a1.w, s0);
            sum[j][0] = __fmaf_rn(d0, __fmaf_rn(db.x, (float)s0, db.y), sum[j][0]);
            if constexpr (HAS_GATE) {
                int s1 = 0;
                s1 = dp4a_us(w1.x & 0x0F0F0F0Fu, (int)a0.x, s1);
                s1 = dp4a_us(w1.y & 0x0F0F0F0Fu, (int)a0.y, s1);
                s1 = dp4a_us(w1.z & 0x0F0F0F0Fu, (int)a0.z, s1);
                s1 = dp4a_us(w1.w & 0x0F0F0F0Fu, (int)a0.w, s1);
                s1 = dp4a_us((w1.x >> 4) & 0x0F0F0F0Fu, (int)a1.x, s1);
                s1 = dp4a_us((w1.y >> 4) & 0x0F0F0F0Fu, (int)a1.y, s1);
                s1 = dp4a_us((w1.z >> 4) & 0x0F0F0F0Fu, (int)a1.z, s1);
                s1 = dp4a_us((w1.w >> 4) & 0x0F0F0F0Fu, (int)a1.w, s1);
                sum[j][1] = __fmaf_rn(d1, __fmaf_rn(db.x, (float)s1, db.y), sum[j][1]);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            float v = sum[j][i];
            if constexpr (SUBW >= 32) v += __shfl_xor_sync(0xFFFFFFFF, v, 16, SUBW);
            if constexpr (SUBW >= 16) v += __shfl_xor_sync(0xFFFFFFFF, v,  8, SUBW);
            v += __shfl_xor_sync(0xFFFFFFFF, v, 4, SUBW);
            v += __shfl_xor_sync(0xFFFFFFFF, v, 2, SUBW);
            v += __shfl_xor_sync(0xFFFFFFFF, v, 1, SUBW);
            sum[j][i] = v;
        }
    }

    if (slane == 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float res = sum[j][0];
            if constexpr (HAS_GATE) {
                const float g = sum[j][1];
                res = (g / (1.0f + __expf(-g))) * res;
            }
            if constexpr (SOFTCAP_FP32) {
                reinterpret_cast<float *>(dst)[(int64_t)j * N + row] = softcap * tanhf(res / softcap);
            } else {
                reinterpret_cast<__nv_bfloat16 *>(dst)[(int64_t)j * N + row] = __float2bfloat16(res);
            }
        }
    }
}

// Coalesced 8-block SMEM INT8 Tensor Core Q4_0 kernel for M = 3..16 (128B coalesced loads, 0% bank conflicts, optional fused FP32 softcap)
template <int NCOLS, bool HAS_GATE, int WARPS, bool SOFTCAP_FP32 = false>
__launch_bounds__(WARPS * 32, 8)
__global__ void q4_0_tc32_warp_kernel(
    const uint32_t * __restrict__ qs,
    const __half * __restrict__ scales,
    const uint8_t * __restrict__ vy,
    void * __restrict__ dst,
    const int nb32,
    const int N,
    const float softcap = 0.0f
) {
    constexpr int NPASS = (NCOLS + 7) >> 3;
    constexpr int CPAD = (NCOLS & 1) ? NCOLS : (NCOLS + 1);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;   // 0..7
    const int tid = lane & 3;    // 0..3
    const int r_sub = lane >> 3; // 0..3
    const int k_u4  = lane & 7;  // 0..7 (8 blocks = 128B contiguous cache line)

    const int raw_N = HAS_GATE ? (2 * N) : N;
    const int raw_row0 = (blockIdx.x * WARPS + warp) * 16;
    if (raw_row0 >= raw_N) return;

    __shared__ uint4  sm_qs[WARPS][16][9];
    __shared__ __half sm_sc[WARPS][16][8];

    const uint4 * qs4 = reinterpret_cast<const uint4 *>(qs);
    const uint32_t * y_q = reinterpret_cast<const uint32_t *>(vy);
    const float2 * y_db = reinterpret_cast<const float2 *>(vy + (int64_t)nb32 * CPAD * 32);

    float sum0[NPASS], sum1[NPASS], sum2[NPASS], sum3[NPASS];
#pragma unroll
    for (int p = 0; p < NPASS; ++p) {
        sum0[p] = 0.0f; sum1[p] = 0.0f; sum2[p] = 0.0f; sum3[p] = 0.0f;
    }

    const int r_ld0 = (raw_row0 +  0 + r_sub < raw_N) ? (raw_row0 +  0 + r_sub) : (raw_N - 1);
    const int r_ld1 = (raw_row0 +  4 + r_sub < raw_N) ? (raw_row0 +  4 + r_sub) : (raw_N - 1);
    const int r_ld2 = (raw_row0 +  8 + r_sub < raw_N) ? (raw_row0 +  8 + r_sub) : (raw_N - 1);
    const int r_ld3 = (raw_row0 + 12 + r_sub < raw_N) ? (raw_row0 + 12 + r_sub) : (raw_N - 1);

    const int sb_main = nb32 & ~7;
#pragma unroll 1
    for (int sb0 = 0; sb0 < sb_main; sb0 += 8) {
        // 4 fully coalesced 128-byte DRAM cache-line loads covering 16 rows x 8 Q4_0 blocks (256 weights).
        sm_qs[warp][ 0 + r_sub][k_u4] = __ldg(qs4 + (int64_t)r_ld0 * nb32 + sb0 + k_u4);
        sm_qs[warp][ 4 + r_sub][k_u4] = __ldg(qs4 + (int64_t)r_ld1 * nb32 + sb0 + k_u4);
        sm_qs[warp][ 8 + r_sub][k_u4] = __ldg(qs4 + (int64_t)r_ld2 * nb32 + sb0 + k_u4);
        sm_qs[warp][12 + r_sub][k_u4] = __ldg(qs4 + (int64_t)r_ld3 * nb32 + sb0 + k_u4);
        sm_sc[warp][ 0 + r_sub][k_u4] = __ldg(scales + (int64_t)r_ld0 * nb32 + sb0 + k_u4);
        sm_sc[warp][ 4 + r_sub][k_u4] = __ldg(scales + (int64_t)r_ld1 * nb32 + sb0 + k_u4);
        sm_sc[warp][ 8 + r_sub][k_u4] = __ldg(scales + (int64_t)r_ld2 * nb32 + sb0 + k_u4);
        sm_sc[warp][12 + r_sub][k_u4] = __ldg(scales + (int64_t)r_ld3 * nb32 + sb0 + k_u4);
        __syncwarp();

#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int sb = sb0 + t;
            const uint32_t wlo = reinterpret_cast<const uint32_t *>(&sm_qs[warp][gid    ][t])[tid];
            const uint32_t whi = reinterpret_cast<const uint32_t *>(&sm_qs[warp][gid + 8][t])[tid];
            const uint32_t a0 =  wlo       & 0x0F0F0F0Fu;
            const uint32_t a2 = (wlo >> 4) & 0x0F0F0F0Fu;
            const uint32_t a1 =  whi       & 0x0F0F0F0Fu;
            const uint32_t a3 = (whi >> 4) & 0x0F0F0F0Fu;
            const float d_lo = __half2float(sm_sc[warp][gid    ][t]);
            const float d_hi = __half2float(sm_sc[warp][gid + 8][t]);

#pragma unroll
            for (int p = 0; p < NPASS; ++p) {
                const int c_base = p * 8;
                const int col_b = (c_base + gid < NCOLS) ? (c_base + gid) : 0;
                const uint32_t * yb = y_q + ((int64_t)sb * CPAD + col_b) * 8;
                const uint32_t b0 = __ldg(yb + tid);
                const uint32_t b1 = __ldg(yb + 4 + tid);

                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);

                const int col0 = (c_base + 2 * tid     < NCOLS) ? (c_base + 2 * tid    ) : 0;
                const int col1 = (c_base + 2 * tid + 1 < NCOLS) ? (c_base + 2 * tid + 1) : 0;
                const float2 db0 = __ldg(y_db + (int64_t)sb * CPAD + col0);
                const float2 db1 = __ldg(y_db + (int64_t)sb * CPAD + col1);
                sum0[p] = __fmaf_rn(d_lo, __fmaf_rn(db0.x, (float)c0, db0.y), sum0[p]);
                sum1[p] = __fmaf_rn(d_lo, __fmaf_rn(db1.x, (float)c1, db1.y), sum1[p]);
                sum2[p] = __fmaf_rn(d_hi, __fmaf_rn(db0.x, (float)c2, db0.y), sum2[p]);
                sum3[p] = __fmaf_rn(d_hi, __fmaf_rn(db1.x, (float)c3, db1.y), sum3[p]);
            }
        }
        __syncwarp();
    }

    // Scalar tail for nb32 not divisible by 8
    const int r_lo = (raw_row0 + gid     < raw_N) ? (raw_row0 + gid    ) : (raw_N - 1);
    const int r_hi = (raw_row0 + gid + 8 < raw_N) ? (raw_row0 + gid + 8) : (raw_N - 1);
    for (int sb = sb_main; sb < nb32; ++sb) {
        const uint32_t wlo = __ldg(qs + ((int64_t)r_lo * nb32 + sb) * 4 + tid);
        const uint32_t whi = __ldg(qs + ((int64_t)r_hi * nb32 + sb) * 4 + tid);
        const uint32_t a0 =  wlo       & 0x0F0F0F0Fu;
        const uint32_t a2 = (wlo >> 4) & 0x0F0F0F0Fu;
        const uint32_t a1 =  whi       & 0x0F0F0F0Fu;
        const uint32_t a3 = (whi >> 4) & 0x0F0F0F0Fu;
        const float d_lo = __half2float(__ldg(scales + (int64_t)r_lo * nb32 + sb));
        const float d_hi = __half2float(__ldg(scales + (int64_t)r_hi * nb32 + sb));
#pragma unroll
        for (int p = 0; p < NPASS; ++p) {
            const int c_base = p * 8;
            const int col_b = (c_base + gid < NCOLS) ? (c_base + gid) : 0;
            const uint32_t * yb = y_q + ((int64_t)sb * CPAD + col_b) * 8;
            const uint32_t b0 = __ldg(yb + tid);
            const uint32_t b1 = __ldg(yb + 4 + tid);
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            const int col0 = (c_base + 2 * tid     < NCOLS) ? (c_base + 2 * tid    ) : 0;
            const int col1 = (c_base + 2 * tid + 1 < NCOLS) ? (c_base + 2 * tid + 1) : 0;
            const float2 db0 = __ldg(y_db + (int64_t)sb * CPAD + col0);
            const float2 db1 = __ldg(y_db + (int64_t)sb * CPAD + col1);
            sum0[p] = __fmaf_rn(d_lo, __fmaf_rn(db0.x, (float)c0, db0.y), sum0[p]);
            sum1[p] = __fmaf_rn(d_lo, __fmaf_rn(db1.x, (float)c1, db1.y), sum1[p]);
            sum2[p] = __fmaf_rn(d_hi, __fmaf_rn(db0.x, (float)c2, db0.y), sum2[p]);
            sum3[p] = __fmaf_rn(d_hi, __fmaf_rn(db1.x, (float)c3, db1.y), sum3[p]);
        }
    }

#pragma unroll
    for (int p = 0; p < NPASS; ++p) {
        const int col0 = p * 8 + 2 * tid;
        const int col1 = col0 + 1;
        if constexpr (HAS_GATE) {
            float g0 = __shfl_xor_sync(0xFFFFFFFF, sum0[p], 4);
            float g1 = __shfl_xor_sync(0xFFFFFFFF, sum1[p], 4);
            float g2 = __shfl_xor_sync(0xFFFFFFFF, sum2[p], 4);
            float g3 = __shfl_xor_sync(0xFFFFFFFF, sum3[p], 4);
            if ((gid & 1) == 0) {
                const int out_lo = (raw_row0 + gid) >> 1;
                const int out_hi = (raw_row0 + gid + 8) >> 1;
                if (col0 < NCOLS && out_lo < N) reinterpret_cast<__nv_bfloat16 *>(dst)[(int64_t)col0 * N + out_lo] = __float2bfloat16((g0 / (1.0f + __expf(-g0))) * sum0[p]);
                if (col1 < NCOLS && out_lo < N) reinterpret_cast<__nv_bfloat16 *>(dst)[(int64_t)col1 * N + out_lo] = __float2bfloat16((g1 / (1.0f + __expf(-g1))) * sum1[p]);
                if (col0 < NCOLS && out_hi < N) reinterpret_cast<__nv_bfloat16 *>(dst)[(int64_t)col0 * N + out_hi] = __float2bfloat16((g2 / (1.0f + __expf(-g2))) * sum2[p]);
                if (col1 < NCOLS && out_hi < N) reinterpret_cast<__nv_bfloat16 *>(dst)[(int64_t)col1 * N + out_hi] = __float2bfloat16((g3 / (1.0f + __expf(-g3))) * sum3[p]);
            }
        } else {
            const int out_lo = raw_row0 + gid;
            const int out_hi = raw_row0 + gid + 8;
            if constexpr (SOFTCAP_FP32) {
                float * dst_f = reinterpret_cast<float *>(dst);
                if (col0 < NCOLS && out_lo < N) dst_f[(int64_t)col0 * N + out_lo] = softcap * tanhf(sum0[p] / softcap);
                if (col1 < NCOLS && out_lo < N) dst_f[(int64_t)col1 * N + out_lo] = softcap * tanhf(sum1[p] / softcap);
                if (col0 < NCOLS && out_hi < N) dst_f[(int64_t)col0 * N + out_hi] = softcap * tanhf(sum2[p] / softcap);
                if (col1 < NCOLS && out_hi < N) dst_f[(int64_t)col1 * N + out_hi] = softcap * tanhf(sum3[p] / softcap);
            } else {
                __nv_bfloat16 * dst_b = reinterpret_cast<__nv_bfloat16 *>(dst);
                if (col0 < NCOLS && out_lo < N) dst_b[(int64_t)col0 * N + out_lo] = __float2bfloat16(sum0[p]);
                if (col1 < NCOLS && out_lo < N) dst_b[(int64_t)col1 * N + out_lo] = __float2bfloat16(sum1[p]);
                if (col0 < NCOLS && out_hi < N) dst_b[(int64_t)col0 * N + out_hi] = __float2bfloat16(sum2[p]);
                if (col1 < NCOLS && out_hi < N) dst_b[(int64_t)col1 * N + out_hi] = __float2bfloat16(sum3[p]);
            }
        }
    }
}

__device__ __forceinline__ float fast_softcap_q4_v8(float v, float softcap, float inv_softcap) {
    if (softcap <= 0.0f) return v;
    float t;
    const float x = v * inv_softcap;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x));
    return softcap * t;
}

__device__ __forceinline__ uint32_t orderable_f32_q4v8(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ uint64_t pack_cand_key_q4v8(float v, int id) {
    return ((uint64_t)orderable_f32_q4v8(v) << 32) | (uint64_t)(0x7FFFFFFFu - (uint32_t)id);
}

// Single-launch software-pipelined fused DSpark Markov head (K = 256 -> nb32 = 8):
//   inline SMEM Q8_32 quantization of latent[B, 256] + pipelined SUBW=8 Q4_0 matvec (98 GB/s!) +
//   folded_bias + base_logits + fast tanh.approx.f32 softcap -> out_fp32[B, V] (+ optional global max).
template <bool EMIT_MAX>
__launch_bounds__(128, 8)
__global__ void q4_0_folded_head_add_softcap_fp32_kernel(
    const uint4 * __restrict__ qs,              // [V * 8]
    const __half * __restrict__ scales,         // [V * 8]
    const __nv_bfloat16 * __restrict__ latent,  // [B, 256]
    const __nv_bfloat16 * __restrict__ bias,    // [V]
    const __nv_bfloat16 * __restrict__ base,    // [B, V]
    float * __restrict__ out,                   // [B, V]
    uint32_t * __restrict__ d_max_ord,          // optional [B] (scratch_i32[b, 0])
    const int V,
    const float softcap,
    const float inv_softcap,
    const int * __restrict__ d_keep
) {
    if (d_keep != nullptr && __ldg(d_keep) == 0) return;

    __shared__ uint32_t sm_yq[8][8];
    __shared__ float2   sm_ydb[8];

    const int b = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // 4 warps quantize all 8 blocks of 32 (2 blocks per warp) directly into SMEM (320 bytes).
    const __nv_bfloat16 * lx = latent + (int64_t)b * 256;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = warp * 2 + p;
        const float xi = __bfloat162float(__ldg(lx + sb * 32 + lane));
        const float amax = warp_reduce_max(fabsf(xi));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax == 0.0f) ? 0.0f : (127.0f / amax);
        const int qi = max(-127, min(127, __float2int_rn(xi * inv_d)));
        int sum_q = warp_reduce_sum_i32(qi);
        const uint32_t b0 = (uint32_t)(uint8_t)(int8_t)qi;
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
        if ((lane & 3) == 0) {
            sm_yq[sb][lane >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        if (lane == 0) {
            sm_ydb[sb] = make_float2(d, -8.0f * d * (float)sum_q);
        }
    }
    __syncthreads();

    // 16 rows/CTA with SUBW = 8 -> 1 Q4_0 block per thread, 0% idle lanes, 100% coalesced 16B loads!
    // Persistent grid-stride loop quantizes latent[b, 256] once per CTA (<=96x instead of 12,504x)
    // and cuts d_keep==0 CTA retirement floor from ~85 us to <8 us on SM87.
    const int sub = threadIdx.x >> 3;
    const int slane = threadIdx.x & 7;
    const uint4 a0 = reinterpret_cast<const uint4 *>(sm_yq[slane])[0];
    const uint4 a1 = reinterpret_cast<const uint4 *>(sm_yq[slane])[1];
    const float2 db = sm_ydb[slane];
    const int stride_rows = gridDim.x * 16;
    const __nv_bfloat16 * base_b = base + (int64_t)b * V;
    float * out_b = out + (int64_t)b * V;

    float my_max = -INFINITY;
    int row0 = blockIdx.x * 16;
    int first_row = row0 + sub;
    uint4 w_cur = make_uint4(0, 0, 0, 0);
    uint16_t d_cur = 0;
    if (first_row < V) {
        const int64_t blk = (int64_t)first_row * 8 + slane;
        w_cur = ld_cs_u4(qs + blk);
        d_cur = ld_cs_u16(scales + blk);
    }

#pragma unroll 1
    for (; row0 < V; row0 += stride_rows) {
        const int row = row0 + sub;
        const int next_row = row0 + stride_rows + sub;
        uint4 w_nxt = make_uint4(0, 0, 0, 0);
        uint16_t d_nxt = 0;
        if (next_row < V) {
            const int64_t nblk = (int64_t)next_row * 8 + slane;
            w_nxt = ld_cs_u4(qs + nblk);
            d_nxt = ld_cs_u16(scales + nblk);
        }

        int s0 = 0;
        s0 = dp4a_us(w_cur.x & 0x0F0F0F0Fu, (int)a0.x, s0);
        s0 = dp4a_us(w_cur.y & 0x0F0F0F0Fu, (int)a0.y, s0);
        s0 = dp4a_us(w_cur.z & 0x0F0F0F0Fu, (int)a0.z, s0);
        s0 = dp4a_us(w_cur.w & 0x0F0F0F0Fu, (int)a0.w, s0);
        s0 = dp4a_us((w_cur.x >> 4) & 0x0F0F0F0Fu, (int)a1.x, s0);
        s0 = dp4a_us((w_cur.y >> 4) & 0x0F0F0F0Fu, (int)a1.y, s0);
        s0 = dp4a_us((w_cur.z >> 4) & 0x0F0F0F0Fu, (int)a1.z, s0);
        s0 = dp4a_us((w_cur.w >> 4) & 0x0F0F0F0Fu, (int)a1.w, s0);

        const float d0 = __half2float(__ushort_as_half(d_cur));
        float v = d0 * __fmaf_rn(db.x, (float)s0, db.y);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1, 8);

        if (slane == 0 && row < V) {
            const float corr = __bfloat162float(__float2bfloat16(v + __bfloat162float(__ldg(bias + row))));
            const float tot = __bfloat162float(__ldg(base_b + row)) + corr;
            const float sc_v = fast_softcap_q4_v8(tot, softcap, inv_softcap);
            out_b[row] = sc_v;
            if constexpr (EMIT_MAX) {
                if (!isnan(sc_v)) my_max = fmaxf(my_max, sc_v);
            }
        }
        w_cur = w_nxt;
        d_cur = d_nxt;
    }

    if constexpr (EMIT_MAX) {
        float wmax = warp_reduce_max(my_max);
        if (lane == 0 && wmax > -INFINITY) {
            atomicMax(d_max_ord + (int64_t)b * 2050, orderable_f32_q4v8(wmax));
        }
    }
}

// L2-hot exact top-64 over out_fp32[B, V] (0.80 MB stays 100% L2-resident right after folded_head!).
// scratch_i32 layout per batch row [2050]: [0]=d_max_ord, [1]=cand_cnt, [2..2049]=g_hist[2048].
__launch_bounds__(256, 4)
__global__ void l2_top64_hist_q4v8_kernel(
    const float * __restrict__ logits,
    int32_t * __restrict__ scratch_i32,
    const int V,
    const int * __restrict__ d_keep
) {
    if (d_keep != nullptr && __ldg(d_keep) == 0) return;
    __shared__ int sm_hist[2048];
    const int b = blockIdx.y;
    const int th = threadIdx.x;
#pragma unroll
    for (int i = th; i < 2048; i += 256) sm_hist[i] = 0;
    __syncthreads();

    int32_t * sb = scratch_i32 + (int64_t)b * 2050;
    const uint32_t mu = static_cast<uint32_t>(sb[0]);
    const uint32_t mask = (mu & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    const float max_v = (mu == 0u) ? 0.0f : __uint_as_float(mu ^ mask);

    const float * x = logits + (int64_t)b * V;
    const int v4 = V >> 2;
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    const int stride = gridDim.x * 256;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
        for (int idx4 = blockIdx.x * 256 + th; idx4 < v4; idx4 += stride) {
            const float4 q = x4[idx4];
            int b0 = max(0, min(2047, __float2int_rd((max_v - q.x) * 32.0f)));
            int b1 = max(0, min(2047, __float2int_rd((max_v - q.y) * 32.0f)));
            int b2 = max(0, min(2047, __float2int_rd((max_v - q.z) * 32.0f)));
            int b3 = max(0, min(2047, __float2int_rd((max_v - q.w) * 32.0f)));
            atomicAdd(&sm_hist[b0], 1);
            atomicAdd(&sm_hist[b1], 1);
            atomicAdd(&sm_hist[b2], 1);
            atomicAdd(&sm_hist[b3], 1);
        }
        if (blockIdx.x == 0) {
            const int rem = (v4 << 2) + th;
            if (rem < V) {
                int br = max(0, min(2047, __float2int_rd((max_v - x[rem]) * 32.0f)));
                atomicAdd(&sm_hist[br], 1);
            }
        }
    } else {
        for (int idx = blockIdx.x * 256 + th; idx < V; idx += stride) {
            int bin = max(0, min(2047, __float2int_rd((max_v - x[idx]) * 32.0f)));
            atomicAdd(&sm_hist[bin], 1);
        }
    }
    __syncthreads();

    int32_t * gh = sb + 2;
#pragma unroll
    for (int i = th; i < 2048; i += 256) {
        const int c = sm_hist[i];
        if (c > 0) atomicAdd(&gh[i], c);
    }
}

__launch_bounds__(256, 4)
__global__ void l2_top64_collect_q4v8_kernel(
    const float * __restrict__ logits,
    int32_t * __restrict__ scratch_i32,
    uint64_t * __restrict__ cand_keys,
    float * __restrict__ cand_vals,
    const int V,
    const int MAX_CAND,
    const int * __restrict__ d_keep
) {
    if (d_keep != nullptr && __ldg(d_keep) == 0) return;
    __shared__ int sm_bcut;
    const int b = blockIdx.y;
    const int th = threadIdx.x;
    int32_t * sb = scratch_i32 + (int64_t)b * 2050;
    const int32_t * gh = sb + 2;

    if (th < 32) {
        int running = 0;
        int found = 2047;
        for (int blk = 0; blk < 2048; blk += 32) {
            int c = gh[blk + th];
            int ps = c;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int o = __shfl_up_sync(0xFFFFFFFFu, ps, off);
                if (th >= off) ps += o;
            }
            const unsigned hit = __ballot_sync(0xFFFFFFFFu, running + ps >= 64);
            if (hit) {
                found = blk + (__ffs(hit) - 1);
                break;
            }
            running += __shfl_sync(0xFFFFFFFFu, ps, 31);
        }
        if (th == 0) sm_bcut = found;
    }
    __syncthreads();

    const int b_cut = sm_bcut;
    const uint32_t mu = static_cast<uint32_t>(sb[0]);
    const uint32_t mask = (mu & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    const float max_v = (mu == 0u) ? 0.0f : __uint_as_float(mu ^ mask);
    const float v_floor = (b_cut >= 2047) ? -INFINITY : (max_v - (float)(b_cut + 1) * 0.03125f - 1e-4f);

    const float * x = logits + (int64_t)b * V;
    uint64_t * ck = cand_keys + (int64_t)b * MAX_CAND;
    float    * cv = cand_vals + (int64_t)b * MAX_CAND;
    int32_t  * cnt_ptr = sb + 1;
    const int stride = gridDim.x * 256;

    auto emit = [&](const float v, const int idx) {
        if (v >= v_floor) {
            const int pos = atomicAdd(cnt_ptr, 1);
            if (pos < MAX_CAND) {
                ck[pos] = pack_cand_key_q4v8(v, idx);
                cv[pos] = v;
            }
        }
    };

    const int v4 = V >> 2;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
        const float4 * x4 = reinterpret_cast<const float4 *>(x);
        for (int idx4 = blockIdx.x * 256 + th; idx4 < v4; idx4 += stride) {
            const float4 q = x4[idx4];
            const int base_i = idx4 << 2;
            emit(q.x, base_i + 0);
            emit(q.y, base_i + 1);
            emit(q.z, base_i + 2);
            emit(q.w, base_i + 3);
        }
        if (blockIdx.x == 0) {
            const int rem = (v4 << 2) + th;
            if (rem < V) emit(x[rem], rem);
        }
    } else {
        for (int idx = blockIdx.x * 256 + th; idx < V; idx += stride) {
            emit(x[idx], idx);
        }
    }
}

__launch_bounds__(256, 1)
__global__ void l2_top64_finish_q4v8_kernel(
    const uint64_t * __restrict__ cand_keys,
    const float * __restrict__ cand_vals,
    const int32_t * __restrict__ scratch_i32,
    float * __restrict__ out_scores,
    int64_t * __restrict__ out_ids,
    const int MAX_CAND,
    const int * __restrict__ d_keep
) {
    if (d_keep != nullptr && __ldg(d_keep) == 0) return;
    const int b = blockIdx.x;
    const int th = threadIdx.x;
    const int warp = th >> 5;
    const int lane = th & 31;
    const int M_total = min(scratch_i32[(int64_t)b * 2050 + 1], MAX_CAND);

    // Degenerate guard (e.g., all-NaN logits): emit 64 valid unique IDs with -inf scores
    if (M_total < 64) {
        if (th < 64) {
            out_scores[(int64_t)b * 64 + th] = -INFINITY;
            out_ids[(int64_t)b * 64 + th] = (int64_t)th;
        }
        return;
    }

    uint64_t my_k[8];
    float    my_v[8];
    const uint64_t * pk = cand_keys + (int64_t)b * MAX_CAND;
    const float    * pv = cand_vals + (int64_t)b * MAX_CAND;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = th + i * 256;
        if (idx < M_total) { my_k[i] = pk[idx]; my_v[i] = pv[idx]; }
        else { my_k[i] = 0ULL; my_v[i] = -INFINITY; }
    }

    __shared__ int sm_wsum[8];
    __shared__ int sm_total;
    uint32_t hi_thresh = 0u;
#pragma unroll 1
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t probe = hi_thresh | (1u << bit);
        int cnt = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) cnt += ((uint32_t)(my_k[i] >> 32) >= probe) ? 1 : 0;
        cnt = warp_reduce_sum_i32(cnt);
        if (lane == 0) sm_wsum[warp] = cnt;
        __syncthreads();
        if (warp == 0) {
            int s = (lane < 8) ? sm_wsum[lane] : 0;
            s = warp_reduce_sum_i32(s);
            if (lane == 0) sm_total = s;
        }
        __syncthreads();
        if (sm_total >= 64) hi_thresh = probe;
    }

    uint64_t thresh64 = ((uint64_t)hi_thresh << 32);
    {
        int cnt = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) cnt += ((uint32_t)(my_k[i] >> 32) >= hi_thresh) ? 1 : 0;
        cnt = warp_reduce_sum_i32(cnt);
        if (lane == 0) sm_wsum[warp] = cnt;
        __syncthreads();
        if (warp == 0) {
            int s = (lane < 8) ? sm_wsum[lane] : 0;
            s = warp_reduce_sum_i32(s);
            if (lane == 0) sm_total = s;
        }
        __syncthreads();
        if (sm_total > 64) {
            for (int bit = 31; bit >= 0; --bit) {
                const uint64_t probe = thresh64 | (1ULL << bit);
                int c2 = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) c2 += (my_k[i] >= probe) ? 1 : 0;
                c2 = warp_reduce_sum_i32(c2);
                if (lane == 0) sm_wsum[warp] = c2;
                __syncthreads();
                if (warp == 0) {
                    int s = (lane < 8) ? sm_wsum[lane] : 0;
                    s = warp_reduce_sum_i32(s);
                    if (lane == 0) sm_total = s;
                }
                __syncthreads();
                if (sm_total >= 64) thresh64 = probe;
            }
        }
    }

    __shared__ int sm_out_cnt;
    if (th == 0) sm_out_cnt = 0;
    __syncthreads();
    float * os = out_scores + (int64_t)b * 64;
    int64_t * oi = out_ids + (int64_t)b * 64;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (my_k[i] >= thresh64 && my_k[i] != 0ULL) {
            const int pos = atomicAdd(&sm_out_cnt, 1);
            if (pos < 64) {
                os[pos] = my_v[i];
                oi[pos] = (int64_t)(0x7FFFFFFFu - (uint32_t)(my_k[i] & 0xFFFFFFFFULL));
            }
        }
    }
}

constexpr int MAX_NB32_SMEM_Q4 = 72; // K <= 2304 (Inkling-2-Mini hidden_size)

__device__ __forceinline__ int dp4a_q4_block_u4(const uint4 w0, const uint4 a0, const uint4 a1) {
    int s = 0;
    s = dp4a_us(w0.x & 0x0F0F0F0Fu, (int)a0.x, s);
    s = dp4a_us(w0.y & 0x0F0F0F0Fu, (int)a0.y, s);
    s = dp4a_us(w0.z & 0x0F0F0F0Fu, (int)a0.z, s);
    s = dp4a_us(w0.w & 0x0F0F0F0Fu, (int)a0.w, s);
    s = dp4a_us((w0.x >> 4) & 0x0F0F0F0Fu, (int)a1.x, s);
    s = dp4a_us((w0.y >> 4) & 0x0F0F0F0Fu, (int)a1.y, s);
    s = dp4a_us((w0.z >> 4) & 0x0F0F0F0Fu, (int)a1.z, s);
    s = dp4a_us((w0.w >> 4) & 0x0F0F0F0Fu, (int)a1.w, s);
    return s;
}

__device__ __forceinline__ float fast_softcap_q4(float v, float softcap, float inv_softcap) {
    if (softcap <= 0.0f) return v;
    float t;
    const float x = v * inv_softcap;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x));
    return softcap * t;
}

template <typename KernelFn>
static inline void ensure_max_smem_carveout_q4(KernelFn fn) {
    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

// Persistent SM87 8-SM grid-stride SUBW=8 dp4a Q4_0 GEMV with all y_q/y_db locked in SMEM.
// Proven SM87 Angle C winners: M=2 FP32+softcap (-0.473 ms, +14.9%), M=3 BF16 (-0.188 ms).
template <int NCOLS, int THREADS, int MIN_BLKS, bool SOFTCAP_FP32>
__launch_bounds__(THREADS, MIN_BLKS)
__global__ void q4_sw8_persist_kernel(
    const uint4 * __restrict__ qs,
    const __half * __restrict__ scales,
    const uint8_t * __restrict__ vy,
    void * __restrict__ dst,
    const int nb32,
    const int N,
    const float softcap,
    const float inv_softcap
) {
    constexpr int SUBW = 8;
    constexpr int SUBS = THREADS / SUBW;
    constexpr int CPAD = (NCOLS & 1) ? NCOLS : (NCOLS + 1);

    __shared__ uint4  sm_ylo[NCOLS][MAX_NB32_SMEM_Q4];
    __shared__ uint4  sm_yhi[NCOLS][MAX_NB32_SMEM_Q4];
    __shared__ float2 sm_ydb[NCOLS][MAX_NB32_SMEM_Q4];
    __shared__ float  sm_ep[SUBS];

    const uint4 * y_q = reinterpret_cast<const uint4 *>(vy);
    const float2 * y_db = reinterpret_cast<const float2 *>(vy + (int64_t)nb32 * CPAD * 32);

    const int total_blks = NCOLS * nb32;
    for (int idx = threadIdx.x; idx < total_blks; idx += THREADS) {
        const int j = idx / nb32;
        const int sb = idx - j * nb32;
        const int64_t src = (int64_t)sb * CPAD + j;
        sm_ylo[j][sb] = __ldg(y_q + src * 2 + 0);
        sm_yhi[j][sb] = __ldg(y_q + src * 2 + 1);
        sm_ydb[j][sb] = __ldg(y_db + src);
    }
    __syncthreads();

    const int sub = threadIdx.x >> 3;
    const int slane = threadIdx.x & 7;
    const int stride_rows = gridDim.x * SUBS;

    for (int row0 = blockIdx.x * SUBS; row0 < N; row0 += stride_rows) {
        const int row = row0 + sub;
        float sum[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) sum[j] = 0.0f;

        if (row < N) {
            const int64_t base = (int64_t)row * nb32;
            uint4 w_cur = ld_cs_u4(qs + base + slane);
            uint16_t d_cur = ld_cs_u16(scales + base + slane);

#pragma unroll 1
            for (int sb = slane; sb < nb32; sb += SUBW) {
                const int sb_next = sb + SUBW;
                uint4 w_nxt;
                uint16_t d_nxt = 0;
                if (sb_next < nb32) {
                    w_nxt = ld_cs_u4(qs + base + sb_next);
                    d_nxt = ld_cs_u16(scales + base + sb_next);
                }
                const float d0 = __half2float(__ushort_as_half(d_cur));
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const uint4 a0 = sm_ylo[j][sb];
                    const uint4 a1 = sm_yhi[j][sb];
                    const float2 db = sm_ydb[j][sb];
                    const int s0 = dp4a_q4_block_u4(w_cur, a0, a1);
                    sum[j] = __fmaf_rn(d0, __fmaf_rn(db.x, (float)s0, db.y), sum[j]);
                }
                w_cur = w_nxt;
                d_cur = d_nxt;
            }
        }

#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float v = sum[j];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1, 8);
            if (slane == 0) sm_ep[sub] = v;
            __syncthreads();
            if (threadIdx.x < SUBS) {
                const int out_r = row0 + threadIdx.x;
                if (out_r < N) {
                    const float fv = sm_ep[threadIdx.x];
                    if constexpr (SOFTCAP_FP32) {
                        reinterpret_cast<float *>(dst)[(int64_t)j * N + out_r] = fast_softcap_q4(fv, softcap, inv_softcap);
                    } else {
                        reinterpret_cast<__nv_bfloat16 *>(dst)[(int64_t)j * N + out_r] = __float2bfloat16(fv);
                    }
                }
            }
            __syncthreads();
        }
    }
}


// ===========================================================================
// v3.3 SM87 Silicon Winner (Candidate 1): q4_sw8_persist_v33_kernel
//   Dispatched ONLY on proven >0.15 ms/rd, max_diff=0.0 shapes:
//     - wk_dv / wv_dv: M=2, N=1024, K=2304 (96x/rd: -0.327 ms/rd, 99.7 GB/s)
//     - wo_ud:         M=3, N=2304, K=3072 (48x/rd: -0.154 ms/rd, 76.7 GB/s)
// ===========================================================================
constexpr int MAX_NB32_V33_Q4 = 96;

template <int NCOLS, int THREADS, int MIN_BLKS>
__launch_bounds__(THREADS, MIN_BLKS)
__global__ void q4_sw8_persist_v33_kernel(
    const uint4 * __restrict__ qs,
    const __half * __restrict__ scales,
    const uint8_t * __restrict__ vy,
    __nv_bfloat16 * __restrict__ dst,
    const int nb32,
    const int N
) {
    constexpr int SUBW = 8;
    constexpr int SUBS = THREADS / SUBW;
    constexpr int CPAD = (NCOLS & 1) ? NCOLS : (NCOLS + 1);

    __shared__ uint4  sm_ylo[NCOLS][MAX_NB32_V33_Q4];
    __shared__ uint4  sm_yhi[NCOLS][MAX_NB32_V33_Q4];
    __shared__ float2 sm_ydb[NCOLS][MAX_NB32_V33_Q4];
    __shared__ float  sm_ep[NCOLS][SUBS];

    const uint4 * y_q = reinterpret_cast<const uint4 *>(vy);
    const float2 * y_db = reinterpret_cast<const float2 *>(vy + (int64_t)nb32 * CPAD * 32);

    const int total_blks = NCOLS * nb32;
    for (int idx = threadIdx.x; idx < total_blks; idx += THREADS) {
        const int j = idx / nb32;
        const int sb = idx - j * nb32;
        const int64_t src = (int64_t)sb * CPAD + j;
        sm_ylo[j][sb] = __ldg(y_q + src * 2 + 0);
        sm_yhi[j][sb] = __ldg(y_q + src * 2 + 1);
        sm_ydb[j][sb] = __ldg(y_db + src);
    }
    __syncthreads();

    const int sub = threadIdx.x >> 3;
    const int slane = threadIdx.x & 7;
    const int stride_rows = gridDim.x * SUBS;

    for (int row0 = blockIdx.x * SUBS; row0 < N; row0 += stride_rows) {
        const int row = row0 + sub;
        float sum[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) sum[j] = 0.0f;

        if (row < N) {
            const int64_t base = (int64_t)row * nb32;
            uint4 w_cur = ld_cs_u4(qs + base + slane);
            uint16_t d_cur = ld_cs_u16(scales + base + slane);

#pragma unroll 1
            for (int sb = slane; sb < nb32; sb += SUBW) {
                const int sb_next = sb + SUBW;
                uint4 w_nxt;
                uint16_t d_nxt = 0;
                if (sb_next < nb32) {
                    w_nxt = ld_cs_u4(qs + base + sb_next);
                    d_nxt = ld_cs_u16(scales + base + sb_next);
                }
                const float d0 = __half2float(__ushort_as_half(d_cur));
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const uint4 a0 = sm_ylo[j][sb];
                    const uint4 a1 = sm_yhi[j][sb];
                    const float2 db = sm_ydb[j][sb];
                    const int s0 = dp4a_q4_block_u4(w_cur, a0, a1);
                    sum[j] = __fmaf_rn(d0, __fmaf_rn(db.x, (float)s0, db.y), sum[j]);
                }
                w_cur = w_nxt;
                d_cur = d_nxt;
            }
        }

#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float v = sum[j];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1, 8);
            if (slane == 0) sm_ep[j][sub] = v;
        }
        __syncthreads();
        if (threadIdx.x < NCOLS * SUBS) {
            const int j = threadIdx.x / SUBS;
            const int r_loc = threadIdx.x - j * SUBS;
            const int out_r = row0 + r_loc;
            if (out_r < N) {
                dst[(int64_t)j * N + out_r] = __float2bfloat16(sm_ep[j][r_loc]);
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void cp_async_ca_16_q4v8(void * smem_ptr, const void * gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4 *>(smem_ptr) = *reinterpret_cast<const uint4 *>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_ca_8_q4v8(void * smem_ptr, const void * gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint2 *>(smem_ptr) = *reinterpret_cast<const uint2 *>(gmem_ptr);
#endif
}

// ===========================================================================
// v8.0 SM87 Silicon Winner: 2-stage cp.async.cg Q4_0 INT8 TC GEMV (M = 3..8)
//   - 2-stage cp.async.cg.16 qs (XOR-swizzled [r][t^(r&7)], 0% bank conflicts)
//   - 16B cp.async.ca.16 scales (1 instruction/warp for 16 rows x 8 scales!)
//   - Persistent variant locks all y_q/y_db in SMEM (91-95 GB/s, 0 spills!)
//   - Streaming variant handles arbitrary K (fixed 23.5 KiB SMEM)
//   - Coalesced SMEM epilogue + fast_softcap_q4 (tanh.approx.f32)
// ===========================================================================
template <int NCOLS, bool HAS_GATE, int WARPS, int MIN_BLKS, bool SOFTCAP_FP32>
__launch_bounds__(WARPS * 32, MIN_BLKS)
__global__ void q4_0_tc32_v2_stream_kernel(
    const uint4 * __restrict__ qs4,
    const __half * __restrict__ scales,
    const uint8_t * __restrict__ vy,
    void * __restrict__ dst,
    const int nb32,
    const int N,
    const float softcap,
    const float inv_softcap
) {
    constexpr int CPAD = (NCOLS & 1) ? NCOLS : (NCOLS + 1);
    constexpr int THREADS = WARPS * 32;
    const int th   = threadIdx.x;
    const int warp = th >> 5;
    const int lane = th & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int r_sub = lane >> 3;
    const int k_u4  = lane & 7;

    const int raw_N = HAS_GATE ? (2 * N) : N;
    const int cta_row0 = blockIdx.x * (WARPS * 16);
    if (cta_row0 >= raw_N) return;

    const int raw_row0 = cta_row0 + warp * 16;
    const bool warp_active = (raw_row0 < raw_N);

    __shared__ __align__(16) uint4    sm_qs[2][WARPS][16][8];
    __shared__ __align__(16) __half   sm_sc[2][WARPS][16][8];
    __shared__ __align__(16) uint32_t sm_yq[2][8][8][8];
    __shared__ __align__(16) float2   sm_ydb[2][8][8];

    const uint4 * y_q4 = reinterpret_cast<const uint4 *>(vy);
    const float2 * y_db = reinterpret_cast<const float2 *>(vy + (int64_t)nb32 * CPAD * 32);

    const int r_ld0 = (raw_row0 +  0 + r_sub < raw_N) ? (raw_row0 +  0 + r_sub) : (raw_N - 1);
    const int r_ld1 = (raw_row0 +  4 + r_sub < raw_N) ? (raw_row0 +  4 + r_sub) : (raw_N - 1);
    const int r_ld2 = (raw_row0 +  8 + r_sub < raw_N) ? (raw_row0 +  8 + r_sub) : (raw_N - 1);
    const int r_ld3 = (raw_row0 + 12 + r_sub < raw_N) ? (raw_row0 + 12 + r_sub) : (raw_N - 1);
    const int r_sc  = (raw_row0 + lane < raw_N) ? (raw_row0 + lane) : (raw_N - 1);

    const int k_swz0 = k_u4 ^ (( 0 + r_sub) & 7);
    const int k_swz1 = k_u4 ^ (( 4 + r_sub) & 7);
    const int k_swz2 = k_u4 ^ (( 8 + r_sub) & 7);
    const int k_swz3 = k_u4 ^ ((12 + r_sub) & 7);

    auto stage_tile = [&](const int st, const int sb0) {
        if (warp_active) {
            cp_async_cg_16_pq2(&sm_qs[st][warp][ 0 + r_sub][k_swz0], qs4 + (int64_t)r_ld0 * nb32 + sb0 + k_u4);
            cp_async_cg_16_pq2(&sm_qs[st][warp][ 4 + r_sub][k_swz1], qs4 + (int64_t)r_ld1 * nb32 + sb0 + k_u4);
            cp_async_cg_16_pq2(&sm_qs[st][warp][ 8 + r_sub][k_swz2], qs4 + (int64_t)r_ld2 * nb32 + sb0 + k_u4);
            cp_async_cg_16_pq2(&sm_qs[st][warp][12 + r_sub][k_swz3], qs4 + (int64_t)r_ld3 * nb32 + sb0 + k_u4);
            if (lane < 16) {
                cp_async_ca_16_q4v8(&sm_sc[st][warp][lane][0], scales + (int64_t)r_sc * nb32 + sb0);
            }
        }
        constexpr int YQ_U4 = 8 * NCOLS * 2;
#pragma unroll
        for (int idx = th; idx < YQ_U4; idx += THREADS) {
            const int half_vec = idx & 1;
            const int tmp = idx >> 1;
            const int col = tmp % NCOLS;
            const int t   = tmp / NCOLS;
            const int64_t src_blk = (int64_t)(sb0 + t) * CPAD + col;
            cp_async_ca_16_q4v8(&sm_yq[st][t][col][half_vec * 4], y_q4 + src_blk * 2 + half_vec);
        }
        constexpr int YDB_N = 8 * NCOLS;
#pragma unroll
        for (int idx = th; idx < YDB_N; idx += THREADS) {
            const int col = idx % NCOLS;
            const int t   = idx / NCOLS;
            const int64_t src_blk = (int64_t)(sb0 + t) * CPAD + col;
            cp_async_ca_8_q4v8(&sm_ydb[st][t][col], y_db + src_blk);
        }
        cp_async_commit_pq2();
    };

    const int num_tiles = nb32 >> 3;
    stage_tile(0, 0);
    cp_async_wait_pq2<0>();
    __syncthreads();

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    const int col_b = (gid < NCOLS) ? gid : 0;
    const int col0  = (2 * tid     < NCOLS) ? (2 * tid    ) : 0;
    const int col1  = (2 * tid + 1 < NCOLS) ? (2 * tid + 1) : 0;

#pragma unroll 1
    for (int kt = 0; kt < num_tiles; ++kt) {
        const int st = kt & 1;
        if (kt + 1 < num_tiles) {
            stage_tile(st ^ 1, (kt + 1) * 8);
        }
        if (warp_active) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int t_swz = t ^ gid;
                const uint32_t wlo = reinterpret_cast<const uint32_t *>(&sm_qs[st][warp][gid    ][t_swz])[tid];
                const uint32_t whi = reinterpret_cast<const uint32_t *>(&sm_qs[st][warp][gid + 8][t_swz])[tid];
                const uint32_t a0 =  wlo       & 0x0F0F0F0Fu;
                const uint32_t a2 = (wlo >> 4) & 0x0F0F0F0Fu;
                const uint32_t a1 =  whi       & 0x0F0F0F0Fu;
                const uint32_t a3 = (whi >> 4) & 0x0F0F0F0Fu;
                const float d_lo = __half2float(sm_sc[st][warp][gid    ][t]);
                const float d_hi = __half2float(sm_sc[st][warp][gid + 8][t]);

                const uint32_t b0 = sm_yq[st][t][col_b][tid];
                const uint32_t b1 = sm_yq[st][t][col_b][4 + tid];

                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);

                const float2 db0 = sm_ydb[st][t][col0];
                const float2 db1 = sm_ydb[st][t][col1];
                sum0 = __fmaf_rn(d_lo, __fmaf_rn(db0.x, (float)c0, db0.y), sum0);
                sum1 = __fmaf_rn(d_lo, __fmaf_rn(db1.x, (float)c1, db1.y), sum1);
                sum2 = __fmaf_rn(d_hi, __fmaf_rn(db0.x, (float)c2, db0.y), sum2);
                sum3 = __fmaf_rn(d_hi, __fmaf_rn(db1.x, (float)c3, db1.y), sum3);
            }
        }
        if (kt + 1 < num_tiles) {
            cp_async_wait_pq2<0>();
            __syncthreads();
        }
    }

    if (!warp_active) return;

    __syncwarp();
    float * sm_ep = reinterpret_cast<float *>(&sm_qs[0][warp][0][0]);
    const int c0_i = 2 * tid;
    const int c1_i = c0_i + 1;
    if constexpr (HAS_GATE) {
        float g0 = __shfl_xor_sync(0xFFFFFFFFu, sum0, 4);
        float g1 = __shfl_xor_sync(0xFFFFFFFFu, sum1, 4);
        float g2 = __shfl_xor_sync(0xFFFFFFFFu, sum2, 4);
        float g3 = __shfl_xor_sync(0xFFFFFFFFu, sum3, 4);
        if ((gid & 1) == 0) {
            const int r_lo = gid >> 1;
            const int r_hi = (gid + 8) >> 1;
            if (c0_i < NCOLS) sm_ep[c0_i * 8 + r_lo] = (g0 / (1.0f + __expf(-g0))) * sum0;
            if (c1_i < NCOLS) sm_ep[c1_i * 8 + r_lo] = (g1 / (1.0f + __expf(-g1))) * sum1;
            if (c0_i < NCOLS) sm_ep[c0_i * 8 + r_hi] = (g2 / (1.0f + __expf(-g2))) * sum2;
            if (c1_i < NCOLS) sm_ep[c1_i * 8 + r_hi] = (g3 / (1.0f + __expf(-g3))) * sum3;
        }
        __syncwarp();
        const int out_base = raw_row0 >> 1;
        __nv_bfloat16 * dst_b = reinterpret_cast<__nv_bfloat16 *>(dst);
#pragma unroll
        for (int idx = lane; idx < NCOLS * 8; idx += 32) {
            const int c = idx >> 3;
            const int r = idx & 7;
            if (out_base + r < N) dst_b[(int64_t)c * N + out_base + r] = __float2bfloat16(sm_ep[idx]);
        }
    } else {
        if (c0_i < NCOLS) { sm_ep[c0_i * 16 + gid] = sum0; sm_ep[c0_i * 16 + gid + 8] = sum2; }
        if (c1_i < NCOLS) { sm_ep[c1_i * 16 + gid] = sum1; sm_ep[c1_i * 16 + gid + 8] = sum3; }
        __syncwarp();
        if constexpr (SOFTCAP_FP32) {
            float * dst_f = reinterpret_cast<float *>(dst);
#pragma unroll
            for (int idx = lane; idx < NCOLS * 16; idx += 32) {
                const int c = idx >> 4;
                const int r = idx & 15;
                if (raw_row0 + r < N) dst_f[(int64_t)c * N + raw_row0 + r] = fast_softcap_q4(sm_ep[idx], softcap, inv_softcap);
            }
        } else {
            __nv_bfloat16 * dst_b = reinterpret_cast<__nv_bfloat16 *>(dst);
#pragma unroll
            for (int idx = lane; idx < NCOLS * 16; idx += 32) {
                const int c = idx >> 4;
                const int r = idx & 15;
                if (raw_row0 + r < N) dst_b[(int64_t)c * N + raw_row0 + r] = __float2bfloat16(sm_ep[idx]);
            }
        }
    }
}

template <int NCOLS, bool HAS_GATE, int WARPS, int MIN_BLKS, bool SOFTCAP_FP32>
__launch_bounds__(WARPS * 32, MIN_BLKS)
__global__ void q4_0_tc32_v2_persist_kernel(
    const uint4 * __restrict__ qs4,
    const __half * __restrict__ scales,
    const uint8_t * __restrict__ vy,
    void * __restrict__ dst,
    const int nb32,
    const int N,
    const float softcap,
    const float inv_softcap
) {
    constexpr int CPAD = (NCOLS & 1) ? NCOLS : (NCOLS + 1);
    constexpr int THREADS = WARPS * 32;
    const int th   = threadIdx.x;
    const int warp = th >> 5;
    const int lane = th & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int r_sub = lane >> 3;
    const int k_u4  = lane & 7;

    __shared__ __align__(16) uint4  sm_qs[2][WARPS][16][8];
    __shared__ __align__(16) __half sm_sc[2][WARPS][16][8];
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    uint32_t * sm_yq_raw = reinterpret_cast<uint32_t *>(dyn_smem);
    float2   * sm_ydb    = reinterpret_cast<float2 *>(dyn_smem + (size_t)nb32 * NCOLS * 32);

    const uint4 * y_q4 = reinterpret_cast<const uint4 *>(vy);
    const float2 * y_db = reinterpret_cast<const float2 *>(vy + (int64_t)nb32 * CPAD * 32);

    const int total_u4 = nb32 * NCOLS * 2;
    for (int idx = th; idx < total_u4; idx += THREADS) {
        const int hv = idx & 1;
        const int tmp = idx >> 1;
        const int col = tmp % NCOLS;
        const int sb  = tmp / NCOLS;
        const int64_t src_blk = (int64_t)sb * CPAD + col;
        reinterpret_cast<uint4 *>(sm_yq_raw)[idx] = __ldg(y_q4 + src_blk * 2 + hv);
    }
    const int total_db = nb32 * NCOLS;
    for (int idx = th; idx < total_db; idx += THREADS) {
        const int col = idx % NCOLS;
        const int sb  = idx / NCOLS;
        const int64_t src_blk = (int64_t)sb * CPAD + col;
        sm_ydb[idx] = __ldg(y_db + src_blk);
    }
    __syncthreads();

    const int raw_N = HAS_GATE ? (2 * N) : N;
    const int stride_rows = gridDim.x * (WARPS * 16);
    const int k_swz0 = k_u4 ^ (( 0 + r_sub) & 7);
    const int k_swz1 = k_u4 ^ (( 4 + r_sub) & 7);
    const int k_swz2 = k_u4 ^ (( 8 + r_sub) & 7);
    const int k_swz3 = k_u4 ^ ((12 + r_sub) & 7);
    const int col_b = (gid < NCOLS) ? gid : 0;
    const int col0  = (2 * tid     < NCOLS) ? (2 * tid    ) : 0;
    const int col1  = (2 * tid + 1 < NCOLS) ? (2 * tid + 1) : 0;
    const int num_tiles = nb32 >> 3;

    for (int cta_row0 = blockIdx.x * (WARPS * 16); cta_row0 < raw_N; cta_row0 += stride_rows) {
        const int raw_row0 = cta_row0 + warp * 16;
        if (raw_row0 >= raw_N) break;

        const int r_ld0 = (raw_row0 +  0 + r_sub < raw_N) ? (raw_row0 +  0 + r_sub) : (raw_N - 1);
        const int r_ld1 = (raw_row0 +  4 + r_sub < raw_N) ? (raw_row0 +  4 + r_sub) : (raw_N - 1);
        const int r_ld2 = (raw_row0 +  8 + r_sub < raw_N) ? (raw_row0 +  8 + r_sub) : (raw_N - 1);
        const int r_ld3 = (raw_row0 + 12 + r_sub < raw_N) ? (raw_row0 + 12 + r_sub) : (raw_N - 1);
        const int r_sc  = (raw_row0 + lane < raw_N) ? (raw_row0 + lane) : (raw_N - 1);

        auto stage_w = [&](const int st, const int sb0) {
            cp_async_cg_16_pq2(&sm_qs[st][warp][ 0 + r_sub][k_swz0], qs4 + (int64_t)r_ld0 * nb32 + sb0 + k_u4);
            cp_async_cg_16_pq2(&sm_qs[st][warp][ 4 + r_sub][k_swz1], qs4 + (int64_t)r_ld1 * nb32 + sb0 + k_u4);
            cp_async_cg_16_pq2(&sm_qs[st][warp][ 8 + r_sub][k_swz2], qs4 + (int64_t)r_ld2 * nb32 + sb0 + k_u4);
            cp_async_cg_16_pq2(&sm_qs[st][warp][12 + r_sub][k_swz3], qs4 + (int64_t)r_ld3 * nb32 + sb0 + k_u4);
            if (lane < 16) {
                cp_async_ca_16_q4v8(&sm_sc[st][warp][lane][0], scales + (int64_t)r_sc * nb32 + sb0);
            }
            cp_async_commit_pq2();
        };

        stage_w(0, 0);
        cp_async_wait_pq2<0>();
        __syncwarp();

        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
#pragma unroll 1
        for (int kt = 0; kt < num_tiles; ++kt) {
            const int st = kt & 1;
            if (kt + 1 < num_tiles) {
                stage_w(st ^ 1, (kt + 1) * 8);
            }
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int sb = kt * 8 + t;
                const int t_swz = t ^ gid;
                const uint32_t wlo = reinterpret_cast<const uint32_t *>(&sm_qs[st][warp][gid    ][t_swz])[tid];
                const uint32_t whi = reinterpret_cast<const uint32_t *>(&sm_qs[st][warp][gid + 8][t_swz])[tid];
                const uint32_t a0 =  wlo       & 0x0F0F0F0Fu;
                const uint32_t a2 = (wlo >> 4) & 0x0F0F0F0Fu;
                const uint32_t a1 =  whi       & 0x0F0F0F0Fu;
                const uint32_t a3 = (whi >> 4) & 0x0F0F0F0Fu;
                const float d_lo = __half2float(sm_sc[st][warp][gid    ][t]);
                const float d_hi = __half2float(sm_sc[st][warp][gid + 8][t]);

                const uint32_t * yptr = sm_yq_raw + ((size_t)sb * NCOLS + col_b) * 8;
                const uint32_t b0 = yptr[tid];
                const uint32_t b1 = yptr[4 + tid];

                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);

                const float2 db0 = sm_ydb[sb * NCOLS + col0];
                const float2 db1 = sm_ydb[sb * NCOLS + col1];
                sum0 = __fmaf_rn(d_lo, __fmaf_rn(db0.x, (float)c0, db0.y), sum0);
                sum1 = __fmaf_rn(d_lo, __fmaf_rn(db1.x, (float)c1, db1.y), sum1);
                sum2 = __fmaf_rn(d_hi, __fmaf_rn(db0.x, (float)c2, db0.y), sum2);
                sum3 = __fmaf_rn(d_hi, __fmaf_rn(db1.x, (float)c3, db1.y), sum3);
            }
            if (kt + 1 < num_tiles) {
                cp_async_wait_pq2<0>();
                __syncwarp();
            }
        }

        __syncwarp();
        float * sm_ep = reinterpret_cast<float *>(&sm_qs[0][warp][0][0]);
        const int c0_i = 2 * tid;
        const int c1_i = c0_i + 1;
        if constexpr (HAS_GATE) {
            float g0 = __shfl_xor_sync(0xFFFFFFFFu, sum0, 4);
            float g1 = __shfl_xor_sync(0xFFFFFFFFu, sum1, 4);
            float g2 = __shfl_xor_sync(0xFFFFFFFFu, sum2, 4);
            float g3 = __shfl_xor_sync(0xFFFFFFFFu, sum3, 4);
            if ((gid & 1) == 0) {
                const int r_lo = gid >> 1;
                const int r_hi = (gid + 8) >> 1;
                if (c0_i < NCOLS) sm_ep[c0_i * 8 + r_lo] = (g0 / (1.0f + __expf(-g0))) * sum0;
                if (c1_i < NCOLS) sm_ep[c1_i * 8 + r_lo] = (g1 / (1.0f + __expf(-g1))) * sum1;
                if (c0_i < NCOLS) sm_ep[c0_i * 8 + r_hi] = (g2 / (1.0f + __expf(-g2))) * sum2;
                if (c1_i < NCOLS) sm_ep[c1_i * 8 + r_hi] = (g3 / (1.0f + __expf(-g3))) * sum3;
            }
            __syncwarp();
            const int out_base = raw_row0 >> 1;
            __nv_bfloat16 * dst_b = reinterpret_cast<__nv_bfloat16 *>(dst);
#pragma unroll
            for (int idx = lane; idx < NCOLS * 8; idx += 32) {
                const int c = idx >> 3;
                const int r = idx & 7;
                if (out_base + r < N) dst_b[(int64_t)c * N + out_base + r] = __float2bfloat16(sm_ep[idx]);
            }
        } else {
            if (c0_i < NCOLS) { sm_ep[c0_i * 16 + gid] = sum0; sm_ep[c0_i * 16 + gid + 8] = sum2; }
            if (c1_i < NCOLS) { sm_ep[c1_i * 16 + gid] = sum1; sm_ep[c1_i * 16 + gid + 8] = sum3; }
            __syncwarp();
            if constexpr (SOFTCAP_FP32) {
                float * dst_f = reinterpret_cast<float *>(dst);
#pragma unroll
                for (int idx = lane; idx < NCOLS * 16; idx += 32) {
                    const int c = idx >> 4;
                    const int r = idx & 15;
                    if (raw_row0 + r < N) dst_f[(int64_t)c * N + raw_row0 + r] = fast_softcap_q4(sm_ep[idx], softcap, inv_softcap);
                }
            } else {
                __nv_bfloat16 * dst_b = reinterpret_cast<__nv_bfloat16 *>(dst);
#pragma unroll
                for (int idx = lane; idx < NCOLS * 16; idx += 32) {
                    const int c = idx >> 4;
                    const int r = idx & 15;
                    if (raw_row0 + r < N) dst_b[(int64_t)c * N + raw_row0 + r] = __float2bfloat16(sm_ep[idx]);
                }
            }
        }
        __syncwarp();
    }
}

// v9.0 Fused 3-Output Persistent Q4_0 Kernel (CTA-partitioned across Q/K/V,
// 0 B spills, bit-exact, works for both shared_qkv and distinct vy_q/k/v!)
template <int NCOLS, int WARPS, int MIN_BLKS>
__launch_bounds__(WARPS * 32, MIN_BLKS)
__global__ void q4_0_tc32_v2_qkv_3out_kernel(
    const uint4 * __restrict__ qs_q, const __half * __restrict__ sc_q, const uint8_t * __restrict__ vy_q, __nv_bfloat16 * __restrict__ dst_q, const int N_q,
    const uint4 * __restrict__ qs_k, const __half * __restrict__ sc_k, const uint8_t * __restrict__ vy_k, __nv_bfloat16 * __restrict__ dst_k, const int N_k,
    const uint4 * __restrict__ qs_v, const __half * __restrict__ sc_v, const uint8_t * __restrict__ vy_v, __nv_bfloat16 * __restrict__ dst_v, const int N_v,
    const int nb32,
    const int ctas_q, const int ctas_k, const int ctas_v
) {
    constexpr int CPAD = (NCOLS & 1) ? NCOLS : (NCOLS + 1);
    constexpr int THREADS = WARPS * 32;
    const int th   = threadIdx.x;
    const int warp = th >> 5;
    const int lane = th & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int r_sub = lane >> 3;
    const int k_u4  = lane & 7;

    const int bid = blockIdx.x;
    const uint4 * qs4;
    const __half * scales;
    const uint8_t * vy;
    __nv_bfloat16 * dst_b;
    int N, local_bid, local_grid;
    if (bid < ctas_q) {
        qs4 = qs_q; scales = sc_q; vy = vy_q; dst_b = dst_q; N = N_q;
        local_bid = bid; local_grid = ctas_q;
    } else if (bid < ctas_q + ctas_k) {
        qs4 = qs_k; scales = sc_k; vy = vy_k; dst_b = dst_k; N = N_k;
        local_bid = bid - ctas_q; local_grid = ctas_k;
    } else {
        qs4 = qs_v; scales = sc_v; vy = vy_v; dst_b = dst_v; N = N_v;
        local_bid = bid - ctas_q - ctas_k; local_grid = ctas_v;
    }

    __shared__ __align__(16) uint4  sm_qs[2][WARPS][16][8];
    __shared__ __align__(16) __half sm_sc[2][WARPS][16][8];
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    uint32_t * sm_yq_raw = reinterpret_cast<uint32_t *>(dyn_smem);
    float2   * sm_ydb    = reinterpret_cast<float2 *>(dyn_smem + (size_t)nb32 * NCOLS * 32);

    const uint4 * y_q4 = reinterpret_cast<const uint4 *>(vy);
    const float2 * y_db = reinterpret_cast<const float2 *>(vy + (int64_t)nb32 * CPAD * 32);

    const int total_u4 = nb32 * NCOLS * 2;
    for (int idx = th; idx < total_u4; idx += THREADS) {
        const int hv = idx & 1;
        const int tmp = idx >> 1;
        const int col = tmp % NCOLS;
        const int sb  = tmp / NCOLS;
        const int64_t src_blk = (int64_t)sb * CPAD + col;
        reinterpret_cast<uint4 *>(sm_yq_raw)[idx] = __ldg(y_q4 + src_blk * 2 + hv);
    }
    const int total_db = nb32 * NCOLS;
    for (int idx = th; idx < total_db; idx += THREADS) {
        const int col = idx % NCOLS;
        const int sb  = idx / NCOLS;
        const int64_t src_blk = (int64_t)sb * CPAD + col;
        sm_ydb[idx] = __ldg(y_db + src_blk);
    }
    __syncthreads();

    const int stride_rows = local_grid * (WARPS * 16);
    const int k_swz0 = k_u4 ^ (( 0 + r_sub) & 7);
    const int k_swz1 = k_u4 ^ (( 4 + r_sub) & 7);
    const int k_swz2 = k_u4 ^ (( 8 + r_sub) & 7);
    const int k_swz3 = k_u4 ^ ((12 + r_sub) & 7);
    const int col_b = (gid < NCOLS) ? gid : 0;
    const int col0  = (2 * tid     < NCOLS) ? (2 * tid    ) : 0;
    const int col1  = (2 * tid + 1 < NCOLS) ? (2 * tid + 1) : 0;
    const int num_tiles = nb32 >> 3;

    for (int cta_row0 = local_bid * (WARPS * 16); cta_row0 < N; cta_row0 += stride_rows) {
        const int raw_row0 = cta_row0 + warp * 16;
        if (raw_row0 >= N) break;

        const int r_ld0 = (raw_row0 +  0 + r_sub < N) ? (raw_row0 +  0 + r_sub) : (N - 1);
        const int r_ld1 = (raw_row0 +  4 + r_sub < N) ? (raw_row0 +  4 + r_sub) : (N - 1);
        const int r_ld2 = (raw_row0 +  8 + r_sub < N) ? (raw_row0 +  8 + r_sub) : (N - 1);
        const int r_ld3 = (raw_row0 + 12 + r_sub < N) ? (raw_row0 + 12 + r_sub) : (N - 1);
        const int r_sc  = (raw_row0 + lane < N) ? (raw_row0 + lane) : (N - 1);

        auto stage_w = [&](const int st, const int sb0) {
            cp_async_cg_16_pq2(&sm_qs[st][warp][ 0 + r_sub][k_swz0], qs4 + (int64_t)r_ld0 * nb32 + sb0 + k_u4);
            cp_async_cg_16_pq2(&sm_qs[st][warp][ 4 + r_sub][k_swz1], qs4 + (int64_t)r_ld1 * nb32 + sb0 + k_u4);
            cp_async_cg_16_pq2(&sm_qs[st][warp][ 8 + r_sub][k_swz2], qs4 + (int64_t)r_ld2 * nb32 + sb0 + k_u4);
            cp_async_cg_16_pq2(&sm_qs[st][warp][12 + r_sub][k_swz3], qs4 + (int64_t)r_ld3 * nb32 + sb0 + k_u4);
            if (lane < 16) {
                cp_async_ca_16_q4v8(&sm_sc[st][warp][lane][0], scales + (int64_t)r_sc * nb32 + sb0);
            }
            cp_async_commit_pq2();
        };

        stage_w(0, 0);
        cp_async_wait_pq2<0>();
        __syncwarp();

        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
#pragma unroll 1
        for (int kt = 0; kt < num_tiles; ++kt) {
            const int st = kt & 1;
            if (kt + 1 < num_tiles) {
                stage_w(st ^ 1, (kt + 1) * 8);
            }
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int sb = kt * 8 + t;
                const int t_swz = t ^ gid;
                const uint32_t wlo = reinterpret_cast<const uint32_t *>(&sm_qs[st][warp][gid    ][t_swz])[tid];
                const uint32_t whi = reinterpret_cast<const uint32_t *>(&sm_qs[st][warp][gid + 8][t_swz])[tid];
                const uint32_t a0 =  wlo       & 0x0F0F0F0Fu;
                const uint32_t a2 = (wlo >> 4) & 0x0F0F0F0Fu;
                const uint32_t a1 =  whi       & 0x0F0F0F0Fu;
                const uint32_t a3 = (whi >> 4) & 0x0F0F0F0Fu;
                const float d_lo = __half2float(sm_sc[st][warp][gid    ][t]);
                const float d_hi = __half2float(sm_sc[st][warp][gid + 8][t]);

                const uint32_t * yptr = sm_yq_raw + ((size_t)sb * NCOLS + col_b) * 8;
                const uint32_t b0 = yptr[tid];
                const uint32_t b1 = yptr[4 + tid];

                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);

                const float2 db0 = sm_ydb[sb * NCOLS + col0];
                const float2 db1 = sm_ydb[sb * NCOLS + col1];
                sum0 = __fmaf_rn(d_lo, __fmaf_rn(db0.x, (float)c0, db0.y), sum0);
                sum1 = __fmaf_rn(d_lo, __fmaf_rn(db1.x, (float)c1, db1.y), sum1);
                sum2 = __fmaf_rn(d_hi, __fmaf_rn(db0.x, (float)c2, db0.y), sum2);
                sum3 = __fmaf_rn(d_hi, __fmaf_rn(db1.x, (float)c3, db1.y), sum3);
            }
            if (kt + 1 < num_tiles) {
                cp_async_wait_pq2<0>();
                __syncwarp();
            }
        }

        __syncwarp();
        float * sm_ep = reinterpret_cast<float *>(&sm_qs[0][warp][0][0]);
        const int c0_i = 2 * tid;
        const int c1_i = c0_i + 1;
        if (c0_i < NCOLS) { sm_ep[c0_i * 16 + gid] = sum0; sm_ep[c0_i * 16 + gid + 8] = sum2; }
        if (c1_i < NCOLS) { sm_ep[c1_i * 16 + gid] = sum1; sm_ep[c1_i * 16 + gid + 8] = sum3; }
        __syncwarp();
#pragma unroll
        for (int idx = lane; idx < NCOLS * 16; idx += 32) {
            const int c = idx >> 4;
            const int r = idx & 15;
            if (raw_row0 + r < N) dst_b[(int64_t)c * N + raw_row0 + r] = __float2bfloat16(sm_ep[idx]);
        }
        __syncwarp();
    }
}

template <int NCOLS>
static void launch_q4_0_mmvq_3out(
    const uint4 * qs_q, const __half * sc_q, const uint8_t * vy_q, __nv_bfloat16 * dst_q, int N_q,
    const uint4 * qs_k, const __half * sc_k, const uint8_t * vy_k, __nv_bfloat16 * dst_k, int N_k,
    const uint4 * qs_v, const __half * sc_v, const uint8_t * vy_v, __nv_bfloat16 * dst_v, int N_v,
    int K, cudaStream_t stream
) {
    const int nb32 = K >> 5;
    const size_t dyn_bytes = (size_t)nb32 * NCOLS * 40;
    static bool init = false;
    if (!init) {
        ensure_max_smem_carveout_q4(q4_0_tc32_v2_qkv_3out_kernel<NCOLS, 4, 2>);
        init = true;
    }
    const int tq = (N_q + 63) / 64;
    const int tk = (N_k + 63) / 64;
    const int tv = (N_v + 63) / 64;
    const int ttot = tq + tk + tv;
    const int total_ctas = 16;
    const int ck = std::max(1, (total_ctas * tk + ttot / 2) / ttot);
    const int cv = std::max(1, (total_ctas * tv + ttot / 2) / ttot);
    const int cq = std::max(1, total_ctas - ck - cv);
    const int grid = cq + ck + cv;
    q4_0_tc32_v2_qkv_3out_kernel<NCOLS, 4, 2><<<grid, 128, dyn_bytes, stream>>>(
        qs_q, sc_q, vy_q, dst_q, N_q,
        qs_k, sc_k, vy_k, dst_k, N_k,
        qs_v, sc_v, vy_v, dst_v, N_v,
        nb32, cq, ck, cv
    );
}

template <int NCOLS, bool HAS_GATE, bool SOFTCAP_FP32 = false>
static void launch_q4_0_mmvq(
    const uint32_t * qs, const __half * scales,
    const uint8_t * vy, void * dst,
    int K, int N, cudaStream_t stream, float softcap = 0.0f
) {
    const int nb32 = K >> 5;
    if constexpr (!HAS_GATE && !SOFTCAP_FP32 && NCOLS == 2) {
        if (N == 1024 && K == 2304) {
            static bool persist2_v33_carveout = false;
            if (!persist2_v33_carveout) {
                ensure_max_smem_carveout_q4(q4_sw8_persist_v33_kernel<2, 128, 8>);
                persist2_v33_carveout = true;
            }
            q4_sw8_persist_v33_kernel<2, 128, 8><<<64, 128, 0, stream>>>(
                reinterpret_cast<const uint4 *>(qs), scales, vy,
                reinterpret_cast<__nv_bfloat16 *>(dst), nb32, N);
            return;
        }
    }
    if constexpr (!HAS_GATE && SOFTCAP_FP32 && NCOLS == 2) {
        if (nb32 >= 8 && nb32 <= MAX_NB32_SMEM_Q4 && N >= 32768) {
            const float inv_sc = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
            q4_sw8_persist_kernel<2, 128, 8, true><<<64, 128, 0, stream>>>(
                reinterpret_cast<const uint4 *>(qs), scales, vy, dst, nb32, N, softcap, inv_sc);
            return;
        }
    }
    if constexpr (NCOLS >= 3 && NCOLS <= 8) {
        const bool aligned_16 =
            (nb32 >= 8) && ((nb32 & 7) == 0) &&
            ((reinterpret_cast<uintptr_t>(qs) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(scales) & 15u) == 0u);
        if (aligned_16) {
            const int raw_N = HAS_GATE ? (2 * N) : N;
            const float inv_sc = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
            const size_t dyn_bytes = (size_t)nb32 * NCOLS * 40;
            if (dyn_bytes <= 30720u) {
                // v10: Exact-144 warp-tile wo_ud [2304, 3072] (24 CTAs x 6 warps = 144 exact warps = 3 CTAs/SM,
                // 0 load imbalance, 1 tile/warp: -0.55 ms/rd @ M=4, -0.30 ms/rd @ M=6, 0 spills, bit-exact!)
                if constexpr (!HAS_GATE && !SOFTCAP_FP32 && NCOLS >= 3 && NCOLS <= 6) {
                    if (raw_N == 2304 && nb32 == 96) {
                        constexpr int MIN_BLKS_W6 = (NCOLS <= 4) ? 2 : 1;
                        static bool w6_carveout = false;
                        if (!w6_carveout) {
                            auto k6 = q4_0_tc32_v2_persist_kernel<NCOLS, HAS_GATE, 6, MIN_BLKS_W6, SOFTCAP_FP32>;
                            cudaFuncSetAttribute(k6, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn_bytes);
                            ensure_max_smem_carveout_q4(k6);
                            w6_carveout = true;
                        }
                        q4_0_tc32_v2_persist_kernel<NCOLS, HAS_GATE, 6, MIN_BLKS_W6, SOFTCAP_FP32><<<24, 192, dyn_bytes, stream>>>(
                            reinterpret_cast<const uint4 *>(qs), scales, vy, dst, nb32, N, softcap, inv_sc);
                        return;
                    }
                }
                if (raw_N <= 1024) {
                    static bool w2_carveout = false;
                    if (!w2_carveout) {
                        ensure_max_smem_carveout_q4(q4_0_tc32_v2_persist_kernel<NCOLS, HAS_GATE, 2, 3, SOFTCAP_FP32>);
                        w2_carveout = true;
                    }
                    const int max_grid = (raw_N + 31) / 32;
                    const int grid = max_grid < 32 ? max_grid : 32;
                    q4_0_tc32_v2_persist_kernel<NCOLS, HAS_GATE, 2, 3, SOFTCAP_FP32><<<grid, 64, dyn_bytes, stream>>>(
                        reinterpret_cast<const uint4 *>(qs), scales, vy, dst, nb32, N, softcap, inv_sc);
                    return;
                }
                static bool w4_carveout = false;
                if (!w4_carveout) {
                    ensure_max_smem_carveout_q4(q4_0_tc32_v2_persist_kernel<NCOLS, HAS_GATE, 4, 2, SOFTCAP_FP32>);
                    w4_carveout = true;
                }
                const int max_grid = (raw_N + 63) / 64;
                const int target_ctas = (dyn_bytes > 14336u) ? 16 : 24;
                const int grid = max_grid < target_ctas ? max_grid : target_ctas;
                q4_0_tc32_v2_persist_kernel<NCOLS, HAS_GATE, 4, 2, SOFTCAP_FP32><<<grid, 128, dyn_bytes, stream>>>(
                    reinterpret_cast<const uint4 *>(qs), scales, vy, dst, nb32, N, softcap, inv_sc);
                return;
            } else {
                static bool stream_carveout = false;
                if (!stream_carveout) {
                    ensure_max_smem_carveout_q4(q4_0_tc32_v2_stream_kernel<NCOLS, HAS_GATE, 4, 4, SOFTCAP_FP32>);
                    stream_carveout = true;
                }
                const int grid = (raw_N + 63) / 64;
                q4_0_tc32_v2_stream_kernel<NCOLS, HAS_GATE, 4, 4, SOFTCAP_FP32><<<grid, 128, 0, stream>>>(
                    reinterpret_cast<const uint4 *>(qs), scales, vy, dst, nb32, N, softcap, inv_sc);
                return;
            }
        }
    }
    if constexpr (NCOLS >= 3) {
        const int raw_N = HAS_GATE ? (2 * N) : N;
        constexpr int WARPS = 2;
        const int grid = (raw_N + WARPS * 16 - 1) / (WARPS * 16);
        q4_0_tc32_warp_kernel<NCOLS, HAS_GATE, WARPS, SOFTCAP_FP32><<<grid, WARPS * 32, 0, stream>>>(
            qs, scales, vy, dst, nb32, N, softcap);
        return;
    } else if constexpr (NCOLS == 1) {
        if (nb32 <= 8 || ((nb32 & 7) == 0 && (nb32 & 31) != 0)) {
            const int grid = (N + 15) >> 4;
            mul_mat_vec_q4_0_sw_kernel<1, HAS_GATE, 8, 8, SOFTCAP_FP32><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint4 *>(qs), scales, vy, dst, nb32, N, softcap);
        } else {
            const int grid = (N + 3) >> 2;
            mul_mat_vec_q4_0_sw_kernel<1, HAS_GATE, 32, 8, SOFTCAP_FP32><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint4 *>(qs), scales, vy, dst, nb32, N, softcap);
        }
    } else {
        const int grid = (N + 7) >> 3;
        mul_mat_vec_q4_0_sw_kernel<2, HAS_GATE, 16, 6, SOFTCAP_FP32><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint4 *>(qs), scales, vy, dst, nb32, N, softcap);
    }
}

__device__ __forceinline__ void unpack_q4_half16(
    const uint4 w, const float d, const int shift, uint4 & out0, uint4 & out1
) {
    __nv_bfloat162 * p0 = reinterpret_cast<__nv_bfloat162 *>(&out0);
    __nv_bfloat162 * p1 = reinterpret_cast<__nv_bfloat162 *>(&out1);
    const uint32_t v0 = (w.x >> shift) & 0x0F0F0F0Fu;
    const uint32_t v1 = (w.y >> shift) & 0x0F0F0F0Fu;
    const uint32_t v2 = (w.z >> shift) & 0x0F0F0F0Fu;
    const uint32_t v3 = (w.w >> shift) & 0x0F0F0F0Fu;
    p0[0] = __floats2bfloat162_rn(d * ((float)((v0      ) & 15u) - 8.0f), d * ((float)((v0 >>  8) & 15u) - 8.0f));
    p0[1] = __floats2bfloat162_rn(d * ((float)((v0 >> 16) & 15u) - 8.0f), d * ((float)((v0 >> 24) & 15u) - 8.0f));
    p0[2] = __floats2bfloat162_rn(d * ((float)((v1      ) & 15u) - 8.0f), d * ((float)((v1 >>  8) & 15u) - 8.0f));
    p0[3] = __floats2bfloat162_rn(d * ((float)((v1 >> 16) & 15u) - 8.0f), d * ((float)((v1 >> 24) & 15u) - 8.0f));
    p1[0] = __floats2bfloat162_rn(d * ((float)((v2      ) & 15u) - 8.0f), d * ((float)((v2 >>  8) & 15u) - 8.0f));
    p1[1] = __floats2bfloat162_rn(d * ((float)((v2 >> 16) & 15u) - 8.0f), d * ((float)((v2 >> 24) & 15u) - 8.0f));
    p1[2] = __floats2bfloat162_rn(d * ((float)((v3      ) & 15u) - 8.0f), d * ((float)((v3 >>  8) & 15u) - 8.0f));
    p1[3] = __floats2bfloat162_rn(d * ((float)((v3 >> 16) & 15u) - 8.0f), d * ((float)((v3 >> 24) & 15u) - 8.0f));
}

__device__ __forceinline__ void cp_async_cg_16_zero_q4(void * smem_ptr, const void * gmem_ptr, bool pred) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
#else
    if (pred) {
        *reinterpret_cast<uint4 *>(smem_ptr) = *reinterpret_cast<const uint4 *>(gmem_ptr);
    } else {
        *reinterpret_cast<uint4 *>(smem_ptr) = make_uint4(0, 0, 0, 0);
    }
#endif
}

__device__ __forceinline__ void cp_async_ca_8_zero_q4(void * smem_ptr, const void * gmem_ptr, bool pred) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
#else
    if (pred) {
        *reinterpret_cast<uint2 *>(smem_ptr) = *reinterpret_cast<const uint2 *>(gmem_ptr);
    } else {
        *reinterpret_cast<uint2 *>(smem_ptr) = make_uint2(0, 0);
    }
#endif
}

__device__ __forceinline__ void cp_async_ca_4_zero_q4(void * smem_ptr, const void * gmem_ptr, bool pred) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
#else
    if (pred) {
        *reinterpret_cast<uint32_t *>(smem_ptr) = *reinterpret_cast<const uint32_t *>(gmem_ptr);
    } else {
        *reinterpret_cast<uint32_t *>(smem_ptr) = 0u;
    }
#endif
}

// Native SM87 INT8 Tensor Core Q4_0 x Q8_32 Prefill GEMM (mma.m16n8k32.s8, 3-stage cp.async, L2 GROUP_M=8 swizzle)
template <int BM, int WARPS_M, int WARPS_N, int STAGES>
__launch_bounds__(128, 6)
__global__ void q4_0_tc_gemm_bf16_kernel(
    const uint4 * __restrict__ qs,
    const __half * __restrict__ scales,
    const uint8_t * __restrict__ vy,
    const void * __restrict__ bias_ptr,
    __nv_bfloat16 * __restrict__ dst,
    const int M,
    const int N,
    const int nb32,
    const int grid_m,
    const int grid_n,
    const bool bias_is_fp32
) {
    static_assert(WARPS_M * WARPS_N == 4, "CTA must have 4 warps (128 threads)");
    constexpr int BN = 64;
    constexpr int WM = BM / WARPS_M; // 32
    constexpr int WN = BN / WARPS_N; // 32 or 16
    constexpr int M_TILES = WM / 16; // 2
    constexpr int N_TILES = WN / 8;  // 4 or 2
    constexpr int GROUP_M = 2; // 256 rows (~1.18-1.57 MiB) stays L2-resident on ga10b 2 MiB L2 (+33% TF at M=768!)

    const int pid = blockIdx.x;
    const int num_pid_in_group = GROUP_M * grid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(grid_m - first_pid_m, GROUP_M);
    const int pid_in_group = pid % num_pid_in_group;
    const int pid_m = first_pid_m + (pid_in_group % group_size_m);
    const int pid_n = pid_in_group / group_size_m;

    const int m_cta = pid_m * BM;
    const int n_cta = pid_n * BN;
    const int cpad = odd_pad(M);

    const uint4 * y_q = reinterpret_cast<const uint4 *>(vy);
    const float2 * y_db = reinterpret_cast<const float2 *>(vy + (int64_t)nb32 * cpad * 32);

    __shared__ uint4    sm_qs[STAGES][BN][2];
    __shared__ uint4    sm_yq[STAGES][2][BM][2];
    __shared__ float2   sm_ydb[STAGES][2][BM];
    __shared__ uint32_t sm_sc_u32[STAGES][BN];

    const int tid_cta = threadIdx.x;
    const int warp = tid_cta >> 5;
    const int lane = tid_cta & 31;
    const int warp_m = warp / WARPS_N;
    const int warp_n = warp % WARPS_N;
    const int gid = lane >> 2; // 0..7
    const int tid = lane & 3;  // 0..3

    float acc[M_TILES][N_TILES][4];
#pragma unroll
    for (int sm = 0; sm < M_TILES; ++sm) {
#pragma unroll
        for (int sn = 0; sn < N_TILES; ++sn) {
            acc[sm][sn][0] = 0.0f;
            acc[sm][sn][1] = 0.0f;
            acc[sm][sn][2] = 0.0f;
            acc[sm][sn][3] = 0.0f;
        }
    }

    auto load_stage = [&](int st, int sb0) {
        // 1. Weight qs: 64 rows x 2 Q4_0 blocks = 128 x uint4 (1 cp.async.cg.16 per thread, 32B/row sector-coalesced)
        {
            const int n_loc = tid_cta >> 1;
            const int kb = tid_cta & 1;
            const int n_gl = n_cta + n_loc;
            const int sb = sb0 + kb;
            const bool pred_w = (n_gl < N) && (sb < nb32);
            const int kb_swz = kb ^ ((n_loc >> 2) & 1);
            const uint4 * g_qs = pred_w ? (qs + (int64_t)n_gl * nb32 + sb) : qs;
            cp_async_cg_16_zero_q4(&sm_qs[st][n_loc][kb_swz], g_qs, pred_w);
        }
        // 2. Weight scales: 64 rows x 2 FP16 = 64 x uint32_t
        if (tid_cta < BN) {
            const int n_loc = tid_cta;
            const int n_gl = n_cta + n_loc;
            if (((nb32 & 1) == 0) && (sb0 + 1 < nb32) && ((reinterpret_cast<uintptr_t>(scales) & 3u) == 0u)) {
                const bool pred_sc = (n_gl < N);
                const uint32_t * g_sc = pred_sc
                    ? reinterpret_cast<const uint32_t *>(scales + (int64_t)n_gl * nb32 + sb0)
                    : reinterpret_cast<const uint32_t *>(scales);
                cp_async_ca_4_zero_q4(&sm_sc_u32[st][n_loc], g_sc, pred_sc);
            } else {
                const uint16_t s0 = (n_gl < N && sb0 < nb32) ? ld_cs_u16(scales + (int64_t)n_gl * nb32 + sb0) : 0u;
                const uint16_t s1 = (n_gl < N && sb0 + 1 < nb32) ? ld_cs_u16(scales + (int64_t)n_gl * nb32 + sb0 + 1) : 0u;
                sm_sc_u32[st][n_loc] = (uint32_t)s0 | ((uint32_t)s1 << 16);
            }
        }
        // 3. Activation y_q + y_db
        if constexpr (BM == 64) {
            const int m_loc = tid_cta >> 1;
            const int half = tid_cta & 1;
            const int half_swz = half ^ ((m_loc >> 2) & 1);
            const int m_gl = m_cta + m_loc;
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                const int sb = sb0 + kb;
                const bool pred_x = (m_gl < M) && (sb < nb32);
                const uint4 * g_yq = pred_x ? (y_q + ((int64_t)sb * cpad + m_gl) * 2 + half) : y_q;
                cp_async_cg_16_zero_q4(&sm_yq[st][kb][m_loc][half_swz], g_yq, pred_x);
            }
            const int kb_db = tid_cta >> 6;
            const int m_db = tid_cta & 63;
            const int m_db_gl = m_cta + m_db;
            const int sb_db = sb0 + kb_db;
            const bool pred_db = (m_db_gl < M) && (sb_db < nb32);
            const float2 * g_db = pred_db ? (y_db + (int64_t)sb_db * cpad + m_db_gl) : y_db;
            cp_async_ca_8_zero_q4(&sm_ydb[st][kb_db][m_db], g_db, pred_db);
        } else {
            // BM == 32: 128 uint4 total across kb=0..1 -> 1 cp.async.cg.16 per thread
            const int kb = tid_cta >> 6;
            const int m_loc = (tid_cta >> 1) & 31;
            const int half = tid_cta & 1;
            const int half_swz = half ^ ((m_loc >> 2) & 1);
            const int m_gl = m_cta + m_loc;
            const int sb = sb0 + kb;
            const bool pred_x = (m_gl < M) && (sb < nb32);
            const uint4 * g_yq = pred_x ? (y_q + ((int64_t)sb * cpad + m_gl) * 2 + half) : y_q;
            cp_async_cg_16_zero_q4(&sm_yq[st][kb][m_loc][half_swz], g_yq, pred_x);
            if (tid_cta < 64) {
                const int kb_db = tid_cta >> 5;
                const int m_db = tid_cta & 31;
                const int m_db_gl = m_cta + m_db;
                const int sb_db = sb0 + kb_db;
                const bool pred_db = (m_db_gl < M) && (sb_db < nb32);
                const float2 * g_db = pred_db ? (y_db + (int64_t)sb_db * cpad + m_db_gl) : y_db;
                cp_async_ca_8_zero_q4(&sm_ydb[st][kb_db][m_db], g_db, pred_db);
            }
        }
    };

    const int num_k_tiles = (nb32 + 1) >> 1;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_k_tiles) {
            load_stage(s, s * 2);
        }
        cp_async_commit_pq2();
    }

#pragma unroll 1
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int read_st = kt % STAGES;
        const int write_st = (kt + STAGES - 1) % STAGES;
        const int next_kt = kt + STAGES - 1;
        if (next_kt < num_k_tiles) {
            load_stage(write_st, next_kt * 2);
        }
        cp_async_commit_pq2();
        cp_async_wait_pq2<STAGES - 1>();
        __syncthreads();

        const int sb0 = kt * 2;
        const __half * sc_stage = reinterpret_cast<const __half *>(sm_sc_u32[read_st]);

#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            if (sb0 + kb >= nb32) break;
            uint32_t b0_reg[N_TILES], b1_reg[N_TILES];
            float dw0_reg[N_TILES], dw1_reg[N_TILES];
#pragma unroll
            for (int sn = 0; sn < N_TILES; ++sn) {
                const int n_col = warp_n * WN + sn * 8 + gid;
                const int kb_swz = kb ^ ((n_col >> 2) & 1);
                const uint32_t w = reinterpret_cast<const uint32_t *>(&sm_qs[read_st][n_col][kb_swz])[tid];
                b0_reg[sn] =  w       & 0x0F0F0F0Fu;
                b1_reg[sn] = (w >> 4) & 0x0F0F0F0Fu;
                const int n0 = warp_n * WN + sn * 8 + 2 * tid;
                dw0_reg[sn] = __half2float(sc_stage[n0 * 2 + kb]);
                dw1_reg[sn] = __half2float(sc_stage[(n0 + 1) * 2 + kb]);
            }

#pragma unroll
            for (int sm = 0; sm < M_TILES; ++sm) {
                const int m_lo = warp_m * WM + sm * 16 + gid;
                const int m_hi = m_lo + 8;
                const int swz0 = (m_lo >> 2) & 1;
                const int swz1 = swz0 ^ 1;
                const uint32_t a0 = reinterpret_cast<const uint32_t *>(&sm_yq[read_st][kb][m_lo][swz0])[tid];
                const uint32_t a1 = reinterpret_cast<const uint32_t *>(&sm_yq[read_st][kb][m_hi][swz0])[tid];
                const uint32_t a2 = reinterpret_cast<const uint32_t *>(&sm_yq[read_st][kb][m_lo][swz1])[tid];
                const uint32_t a3 = reinterpret_cast<const uint32_t *>(&sm_yq[read_st][kb][m_hi][swz1])[tid];
                const float2 db_lo = sm_ydb[read_st][kb][m_lo];
                const float2 db_hi = sm_ydb[read_st][kb][m_hi];

#pragma unroll
                for (int sn = 0; sn < N_TILES; ++sn) {
                    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                    mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0_reg[sn], b1_reg[sn]);
                    acc[sm][sn][0] = __fmaf_rn(dw0_reg[sn], __fmaf_rn(db_lo.x, (float)c0, db_lo.y), acc[sm][sn][0]);
                    acc[sm][sn][1] = __fmaf_rn(dw1_reg[sn], __fmaf_rn(db_lo.x, (float)c1, db_lo.y), acc[sm][sn][1]);
                    acc[sm][sn][2] = __fmaf_rn(dw0_reg[sn], __fmaf_rn(db_hi.x, (float)c2, db_hi.y), acc[sm][sn][2]);
                    acc[sm][sn][3] = __fmaf_rn(dw1_reg[sn], __fmaf_rn(db_hi.x, (float)c3, db_hi.y), acc[sm][sn][3]);
                }
            }
        }
        __syncthreads();
    }
    cp_async_wait_pq2<0>();

#pragma unroll
    for (int sm = 0; sm < M_TILES; ++sm) {
        const int m_lo = m_cta + warp_m * WM + sm * 16 + gid;
        const int m_hi = m_lo + 8;
#pragma unroll
        for (int sn = 0; sn < N_TILES; ++sn) {
            const int n0 = n_cta + warp_n * WN + sn * 8 + 2 * tid;
            const int n1 = n0 + 1;
            float v0 = acc[sm][sn][0], v1 = acc[sm][sn][1];
            float v2 = acc[sm][sn][2], v3 = acc[sm][sn][3];
            if (bias_ptr != nullptr) {
                float b0 = 0.0f, b1 = 0.0f;
                if (bias_is_fp32) {
                    const float * bf = reinterpret_cast<const float *>(bias_ptr);
                    if (n0 < N) b0 = __ldg(bf + n0);
                    if (n1 < N) b1 = __ldg(bf + n1);
                } else {
                    const __nv_bfloat16 * bb = reinterpret_cast<const __nv_bfloat16 *>(bias_ptr);
                    if (n0 < N) b0 = __bfloat162float(__ldg(bb + n0));
                    if (n1 < N) b1 = __bfloat162float(__ldg(bb + n1));
                }
                v0 += b0; v1 += b1;
                v2 += b0; v3 += b1;
            }
            if (m_lo < M) {
                if (n1 < N && ((N & 1) == 0)) {
                    *reinterpret_cast<__nv_bfloat162 *>(dst + (int64_t)m_lo * N + n0) = __floats2bfloat162_rn(v0, v1);
                } else {
                    if (n0 < N) dst[(int64_t)m_lo * N + n0] = __float2bfloat16(v0);
                    if (n1 < N) dst[(int64_t)m_lo * N + n1] = __float2bfloat16(v1);
                }
            }
            if (m_hi < M) {
                if (n1 < N && ((N & 1) == 0)) {
                    *reinterpret_cast<__nv_bfloat162 *>(dst + (int64_t)m_hi * N + n0) = __floats2bfloat162_rn(v2, v3);
                } else {
                    if (n0 < N) dst[(int64_t)m_hi * N + n0] = __float2bfloat16(v2);
                    if (n1 < N) dst[(int64_t)m_hi * N + n1] = __float2bfloat16(v3);
                }
            }
        }
    }
}

__launch_bounds__(256)
__global__ void q4_0_dequant_bf16_kernel(
    const uint4 * __restrict__ qs,
    const __half * __restrict__ scales,
    __nv_bfloat16 * __restrict__ out,
    const int64_t nb32
) {
    // 2 threads per 32-weight block: half=0 unpacks [0..15] (lo nibbles), half=1 unpacks [16..31] (hi nibbles) -> 2 x uint4 BF16
    const int64_t gid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t ib = gid >> 1;
    if (ib >= nb32) return;
    const int shift = (int)(gid & 1) * 4;
    const float d = __half2float(__ldg(scales + ib));
    const uint4 w = __ldg(qs + ib);
    uint4 out0, out1;
    unpack_q4_half16(w, d, shift, out0, out1);
    uint4 * dst = reinterpret_cast<uint4 *>(out) + gid * 2;
    dst[0] = out0;
    dst[1] = out1;
}

template <typename IdxT>
__launch_bounds__(256)
__global__ void q4_0_embedding_bf16_kernel(
    const uint4 * __restrict__ qs,
    const __half * __restrict__ scales,
    const IdxT * __restrict__ ids,
    __nv_bfloat16 * __restrict__ out,
    const int64_t vocab_size,
    const int64_t K
) {
    const int64_t tok = blockIdx.x;
    const int64_t id = (int64_t)ids[tok];
    const int64_t n_halves = K >> 4; // 16 weights per half-block
    uint4 * dst_u4 = reinterpret_cast<uint4 *>(out + tok * K);

    if (id < 0 || id >= vocab_size) {
        const uint4 zero4 = make_uint4(0, 0, 0, 0);
        for (int64_t i = threadIdx.x; i < n_halves * 2; i += blockDim.x) {
            dst_u4[i] = zero4;
        }
        return;
    }

    const int64_t nb32 = K >> 5;
    const uint4 * row_qs = qs + id * nb32;
    const __half * row_sc = scales + id * nb32;
    for (int64_t gi = threadIdx.x; gi < n_halves; gi += blockDim.x) {
        const int64_t ib = gi >> 1;
        const int shift = (int)(gi & 1) * 4;
        const float d = __half2float(__ldg(row_sc + ib));
        const uint4 w = __ldg(row_qs + ib);
        uint4 out0, out1;
        unpack_q4_half16(w, d, shift, out0, out1);
        dst_u4[gi * 2 + 0] = out0;
        dst_u4[gi * 2 + 1] = out1;
    }
}

static __device__ __forceinline__ uint32_t embed_cache_set(uint32_t tid, uint32_t set_mask) {
    return ((tid * 2654435761u) >> 16) & set_mask;
}

template <typename IdxT>
__launch_bounds__(128)
__global__ void q4_0_gpu_cache_lookup_kernel(
    const IdxT * __restrict__ ids,
    const int4 * __restrict__ cache_tags,
    int64_t * __restrict__ cold_ids,
    int32_t * __restrict__ hit_slots,
    const int64_t N,
    const int64_t total_rows,
    const int64_t vocab_size,
    const uint32_t set_mask
) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_rows) return;
    if (i >= N) {
        cold_ids[i] = -1;
        return;
    }
    const int64_t tid = (int64_t)ids[i];
    if (tid < 0 || tid >= vocab_size) {
        cold_ids[i] = -1;
        hit_slots[i] = -1;
        return;
    }
    const uint32_t set = embed_cache_set((uint32_t)tid, set_mask);
    const int32_t key = (int32_t)(tid + 1);
    const int4 tags = cache_tags[set];
    int32_t slot = -1;
    if (tags.x == key) slot = (int32_t)(set * 4u + 0u);
    else if (tags.y == key) slot = (int32_t)(set * 4u + 1u);
    else if (tags.z == key) slot = (int32_t)(set * 4u + 2u);
    else if (tags.w == key) slot = (int32_t)(set * 4u + 3u);

    if (slot >= 0) {
        hit_slots[i] = slot;
        cold_ids[i] = -1;
    } else {
        hit_slots[i] = -1;
        cold_ids[i] = tid;
    }
}

__launch_bounds__(256)
__global__ void q4_0_hybrid_embed_dequant_bf16_kernel(
    const uint4 * __restrict__ cache_qs,
    const __half * __restrict__ cache_scales,
    const uint4 * __restrict__ staged_qs,
    const __half * __restrict__ staged_scales,
    const int32_t * __restrict__ hit_slots,
    const int64_t * __restrict__ cold_ids,
    __nv_bfloat16 * __restrict__ out,
    const int32_t cache_slots,
    const int64_t K
) {
    const int64_t tok = blockIdx.x;
    const int32_t slot = hit_slots[tok];
    const int64_t cid = cold_ids[tok];
    const int64_t n_halves = K >> 4;
    const int64_t nb32 = K >> 5;
    uint4 * dst_u4 = reinterpret_cast<uint4 *>(out + tok * K);

    const uint4 * row_qs = nullptr;
    const __half * row_sc = nullptr;
    if (slot >= 0 && slot < cache_slots) {
        row_qs = cache_qs + (int64_t)slot * nb32;
        row_sc = cache_scales + (int64_t)slot * nb32;
    } else if (cid >= 0) {
        row_qs = staged_qs + tok * nb32;
        row_sc = staged_scales + tok * nb32;
    } else {
        const uint4 zero4 = make_uint4(0, 0, 0, 0);
        for (int64_t i = threadIdx.x; i < n_halves * 2; i += blockDim.x) {
            dst_u4[i] = zero4;
        }
        return;
    }

    for (int64_t gi = threadIdx.x; gi < n_halves; gi += blockDim.x) {
        const int64_t ib = gi >> 1;
        const int shift = (int)(gi & 1) * 4;
        const float d = __half2float(__ldg(row_sc + ib));
        const uint4 w = __ldg(row_qs + ib);
        uint4 out0, out1;
        unpack_q4_half16(w, d, shift, out0, out1);
        dst_u4[gi * 2 + 0] = out0;
        dst_u4[gi * 2 + 1] = out1;
    }
}

__launch_bounds__(128)
__global__ void q4_0_gpu_cache_insert_kernel(
    const int64_t * __restrict__ cold_ids,
    const uint4 * __restrict__ staged_qs,
    const __half * __restrict__ staged_scales,
    uint4 * __restrict__ cache_qs,
    __half * __restrict__ cache_scales,
    int32_t * __restrict__ cache_tags,
    uint8_t * __restrict__ cache_rr,
    const int64_t N,
    const int64_t nb32,
    const uint32_t set_mask
) {
    const int64_t tok = blockIdx.x;
    __shared__ int32_t s_slot;
    if (threadIdx.x == 0) {
        int32_t slot = -1;
        const int64_t tid = cold_ids[tok];
        if (tid >= 0) {
            const uint32_t my_set = embed_cache_set((uint32_t)tid, set_mask);
            bool last_writer = true;
            for (int64_t j = tok + 1; j < N; ++j) {
                const int64_t jid = cold_ids[j];
                if (jid >= 0 && embed_cache_set((uint32_t)jid, set_mask) == my_set) {
                    last_writer = false;
                    break;
                }
            }
            if (last_writer) {
                const uint8_t w = cache_rr[my_set] & 3u;
                cache_rr[my_set] = (uint8_t)((w + 1u) & 3u);
                slot = (int32_t)(my_set * 4u + w);
                cache_tags[slot] = (int32_t)(tid + 1);
            }
        }
        s_slot = slot;
    }
    __syncthreads();
    const int32_t slot = s_slot;
    if (slot < 0) return;

    const uint4 * src_q = staged_qs + tok * nb32;
    const __half * src_s = staged_scales + tok * nb32;
    uint4 * dst_q = cache_qs + (int64_t)slot * nb32;
    __half * dst_s = cache_scales + (int64_t)slot * nb32;
    for (int64_t t = threadIdx.x; t < nb32; t += blockDim.x) {
        dst_q[t] = src_q[t];
        dst_s[t] = src_s[t];
    }
}

// Fused DFlash2 ephemeral block non-causal self-attention (blk <= 16, HD = 128)
// + exact online-softmax LSE merge with committed context (o_ctx, lse_ctx_log2).
// Grid: (H_Q, B), Block: 128 threads (4 warps). One CTA loads K/V for (b, h_kv) into SMEM once.
__launch_bounds__(128, 4)
__global__ void fused_dflash_block_attn_merge_bf16_kernel(
    const __nv_bfloat16 * __restrict__ q,             // [B * blk, H_Q, 128]
    const __nv_bfloat16 * __restrict__ k_blk,         // [B * blk, H_KV, 128]
    const __nv_bfloat16 * __restrict__ v_blk,         // [B * blk, H_KV, 128]
    const __nv_bfloat16 * __restrict__ o_ctx,         // [B * blk, H_Q, 128]
    const float * __restrict__ lse_ctx_log2,          // [B * blk, H_Q]
    const int32_t * __restrict__ ctx_seqlens,         // [B]
    __nv_bfloat16 * __restrict__ out,                 // [B * blk, H_Q, 128]
    const int blk,
    const int H_Q,
    const int H_KV
) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int h_kv = h / (H_Q / H_KV);
    const int th = threadIdx.x;
    const int warp = th >> 5;
    const int lane = th & 31;

    __shared__ __nv_bfloat16 sm_k[16][HD];
    __shared__ __nv_bfloat16 sm_v[16][HD];

    // Load [blk, 128] K and V into SMEM (blk * 128 BF16 elements).
    const int total_elems = blk * HD;
    const int tok_base = b * blk;
    for (int idx = th; idx < total_elems; idx += 128) {
        const int j = idx >> 7;
        const int d = idx & 127;
        const int64_t kv_off = ((int64_t)(tok_base + j) * H_KV + h_kv) * HD + d;
        sm_k[j][d] = __ldg(k_blk + kv_off);
        sm_v[j][d] = __ldg(v_blk + kv_off);
    }
    __syncthreads();

    const bool has_ctx = (ctx_seqlens[b] > 0);
    constexpr float INV_SQRT_HD = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr float LN2 = 0.6931471805599453f;

    for (int qi = warp; qi < blk; qi += 4) {
        const int tok = tok_base + qi;
        const int64_t q_off = ((int64_t)tok * H_Q + h) * HD;
        const float q0 = __bfloat162float(__ldg(q + q_off + lane     )) * INV_SQRT_HD;
        const float q1 = __bfloat162float(__ldg(q + q_off + lane + 32)) * INV_SQRT_HD;
        const float q2 = __bfloat162float(__ldg(q + q_off + lane + 64)) * INV_SQRT_HD;
        const float q3 = __bfloat162float(__ldg(q + q_off + lane + 96)) * INV_SQRT_HD;

        float scores[16];
        float max_s = -1e30f;
#pragma unroll
        for (int kj = 0; kj < 16; ++kj) {
            if (kj < blk) {
                float dot = q0 * __bfloat162float(sm_k[kj][lane     ])
                          + q1 * __bfloat162float(sm_k[kj][lane + 32])
                          + q2 * __bfloat162float(sm_k[kj][lane + 64])
                          + q3 * __bfloat162float(sm_k[kj][lane + 96]);
                dot = warp_reduce_sum(dot);
                scores[kj] = dot;
                if (dot > max_s) max_s = dot;
            } else {
                scores[kj] = 0.0f;
            }
        }

        float sum_exp = 0.0f;
#pragma unroll
        for (int kj = 0; kj < 16; ++kj) {
            if (kj < blk) {
                const float ex = expf(scores[kj] - max_s);
                scores[kj] = ex;
                sum_exp += ex;
            }
        }
        const float inv_sum = 1.0f / sum_exp;
        const float lse_blk = max_s + logf(sum_exp);

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int kj = 0; kj < 16; ++kj) {
            if (kj < blk) {
                const float p = scores[kj] * inv_sum;
                o0 = __fmaf_rn(p, __bfloat162float(sm_v[kj][lane     ]), o0);
                o1 = __fmaf_rn(p, __bfloat162float(sm_v[kj][lane + 32]), o1);
                o2 = __fmaf_rn(p, __bfloat162float(sm_v[kj][lane + 64]), o2);
                o3 = __fmaf_rn(p, __bfloat162float(sm_v[kj][lane + 96]), o3);
            }
        }

        float w_ctx = 0.0f;
        if (has_ctx) {
            const float lse_log2 = __ldg(lse_ctx_log2 + (int64_t)tok * H_Q + h);
            if (isfinite(lse_log2)) {
                const float lse_ctx = lse_log2 * LN2;
                w_ctx = 1.0f / (1.0f + expf(lse_blk - lse_ctx));
            }
        }
        const float w_blk = 1.0f - w_ctx;
        if (w_ctx > 0.0f) {
            o0 = __fmaf_rn(w_ctx, __bfloat162float(__ldg(o_ctx + q_off + lane     )), w_blk * o0);
            o1 = __fmaf_rn(w_ctx, __bfloat162float(__ldg(o_ctx + q_off + lane + 32)), w_blk * o1);
            o2 = __fmaf_rn(w_ctx, __bfloat162float(__ldg(o_ctx + q_off + lane + 64)), w_blk * o2);
            o3 = __fmaf_rn(w_ctx, __bfloat162float(__ldg(o_ctx + q_off + lane + 96)), w_blk * o3);
        }

        out[q_off + lane     ] = __float2bfloat16(o0);
        out[q_off + lane + 32] = __float2bfloat16(o1);
        out[q_off + lane + 64] = __float2bfloat16(o2);
        out[q_off + lane + 96] = __float2bfloat16(o3);
    }
}


// ---------------------------------------------------------------------------
// Phase 3.5 Rocket #2: Unfused SM87 Q4_0 -> BF16 HMMA m16n8k16 GEMM (H1_BF16)
//   - Native BF16 inputs via cp.async.cg.16 -> XOR-swizzled SMEM -> ldmatrix.x4
//   - In-register LOP3(0x43004300) + HFMA2.BF16_V2 unpack (0 I2FP, 0 q8_32!)
//   - Primary 128x128 (2x4 warps, 2 stages, MaxShared 100 KiB): 7.07-7.54 TFLOPS
//   - 64x64 fallback for small M<128 or N<128; arbitrary M>=1, N>=1, K%32==0
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t q4_hmma_lop3_ea(const uint32_t a, const uint32_t b, const uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ void q4_hmma_cp_async_cg_16_z(void * smem_ptr, const void * gmem_ptr, const int src_bytes) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void q4_hmma_ldmatrix_x4(
    uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3,
    const void * smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void q4_hmma_m16n8k16_bf16(
    float & c0, float & c1, float & c2, float & c3,
    const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
    const uint32_t b0, const uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

namespace v35_q4_prod {


__device__ __forceinline__ void cp_async_ca_4_z(void * smem_ptr, const void * gmem_ptr, const int src_bytes) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ uint32_t unpack_nib2_bf16_v35(
    const uint32_t nib_src,
    const __nv_bfloat162 d_bf2,
    const uint32_t one_u32,
    const uint32_t neg136_u32
) {
    const uint32_t raw = q4_hmma_lop3_ea(nib_src, 0x000F000Fu, 0x43004300u);
    uint32_t sub;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(sub) : "r"(raw), "r"(one_u32), "r"(neg136_u32));
    __nv_bfloat162 v = __hmul2(*reinterpret_cast<const __nv_bfloat162 *>(&sub), d_bf2);
    return *reinterpret_cast<const uint32_t *>(&v);
}

template <int BM, int BN, int STAGES>
constexpr size_t q4_hmma_v35_smem_bytes() {
    // sm_a[STAGES][BM][8] uint4 + sm_qs[STAGES][BN][2] uint4 + sm_sc[STAGES][BN][2] __half
    return (size_t)STAGES * ((size_t)BM * 8 * 16 + (size_t)BN * 2 * 16 + (size_t)BN * 2 * 2);
}

template <int BM, int BN, int WARPS_M, int WARPS_N, int STAGES, int MIN_BLKS>
__launch_bounds__(WARPS_M * WARPS_N * 32, MIN_BLKS)
__global__ void q4_0_hmma_v35_bf16_kernel(
    const __nv_bfloat16 * __restrict__ x,      // [M, K]
    const uint4 * __restrict__ qs,             // [N, nb32]
    const __half * __restrict__ scales,        // [N, nb32]
    const void * __restrict__ bias_ptr,        // optional [N] BF16 or FP32
    __nv_bfloat16 * __restrict__ dst,          // [M, N]
    const int32_t * __restrict__ d_active_m,   // optional 1-element device active M
    const int M,
    const int N,
    const int K,
    const int nb32,
    const int grid_m,
    const int grid_n,
    const bool bias_is_fp32
) {
    constexpr int THREADS = WARPS_M * WARPS_N * 32;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int M_TILES = WM / 16;
    constexpr int N_TILES = WN / 8;
    constexpr int GROUP_M = 2; // 256 rows (~1.18-1.57 MiB) stays L2-resident on ga10b 2 MiB L2 (+33% TF at M=768!)

    const int eff_m = (d_active_m != nullptr) ? min(M, max(0, __ldg(d_active_m))) : M;

    const int pid = blockIdx.x;
    const int num_pid_in_group = GROUP_M * grid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(grid_m - first_pid_m, GROUP_M);
    const int pid_in_group = pid % num_pid_in_group;
    const int pid_m = first_pid_m + (pid_in_group % group_size_m);
    const int pid_n = pid_in_group / group_size_m;

    const int m_cta = pid_m * BM;
    const int n_cta = pid_n * BN;
    if (m_cta >= eff_m || n_cta >= N) return;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint4  (*sm_a)[BM][8]  = reinterpret_cast<uint4  (*)[BM][8]>(smem_raw);
    uint4  (*sm_qs)[BN][2] = reinterpret_cast<uint4  (*)[BN][2]>(smem_raw + (size_t)STAGES * BM * 8 * 16);
    __half (*sm_sc)[BN][2] = reinterpret_cast<__half (*)[BN][2]>(smem_raw + (size_t)STAGES * (BM * 8 * 16 + BN * 2 * 16));

    const int th     = threadIdx.x;
    const int warp   = th >> 5;
    const int lane   = th & 31;
    const int warp_m = warp / WARPS_N;
    const int warp_n = warp % WARPS_N;
    const int gid    = lane >> 2;
    const int tid    = lane & 3;
    const int ldm_r  = lane & 15;
    const int ldm_k  = lane >> 4;

    const int num_k_tiles = (nb32 + 1) >> 1;
    const bool even_nb32_aligned = ((nb32 & 1) == 0) && ((reinterpret_cast<uintptr_t>(scales) & 3u) == 0u);

    auto stage_tile = [&](const int st, const int kt) {
        const int kb0 = kt * 2;
        const int k0  = kb0 * 32;
        const bool has_kb1 = (kb0 + 1 < nb32);

#pragma unroll
        for (int idx = th; idx < BN * 2; idx += THREADS) {
            const int r = idx >> 1;
            const int kb_loc = idx & 1;
            const int gr = (n_cta + r < N) ? (n_cta + r) : (N - 1);
            const int kb_swz = kb_loc ^ ((r >> 2) & 1);
            if (kb_loc == 0 || has_kb1) {
                cp_async_cg_16_pq2(&sm_qs[st][r][kb_swz], qs + (int64_t)gr * nb32 + (kb0 + kb_loc));
            }
        }
        if (even_nb32_aligned) {
#pragma unroll
            for (int r = th; r < BN; r += THREADS) {
                const int gr = (n_cta + r < N) ? (n_cta + r) : (N - 1);
                cp_async_ca_4_z(&sm_sc[st][r][0], scales + (int64_t)gr * nb32 + kb0, 4);
            }
        } else {
#pragma unroll
            for (int idx = th; idx < BN * 2; idx += THREADS) {
                const int r = idx >> 1;
                const int kb_loc = idx & 1;
                const int gr = (n_cta + r < N) ? (n_cta + r) : (N - 1);
                sm_sc[st][r][kb_loc] = (kb_loc == 0 || has_kb1) ? __ldg(scales + (int64_t)gr * nb32 + (kb0 + kb_loc)) : __float2half(0.0f);
            }
        }
        const int total_a = BM * 8;
#pragma unroll
        for (int idx = th; idx < total_a; idx += THREADS) {
            const int r = idx >> 3;
            const int c = idx & 7;
            const int swz_c = c ^ (r & 7);
            const int gm = m_cta + r;
            const int gk = k0 + c * 8;
            const int valid_bytes = (gm < eff_m && gk < K) ? 16 : 0;
            const __nv_bfloat16 * src_p = (valid_bytes > 0) ? (x + (int64_t)gm * K + gk) : x;
            q4_hmma_cp_async_cg_16_z(&sm_a[st][r][swz_c], src_p, valid_bytes);
        }
        cp_async_commit_pq2();
    };

    const int preload = min(STAGES - 1, num_k_tiles);
    for (int s = 0; s < preload; ++s) {
        stage_tile(s, s);
    }
    if (num_k_tiles >= STAGES - 1) {
        cp_async_wait_pq2<STAGES - 2>();
    } else {
        cp_async_wait_pq2<0>();
    }
    __syncthreads();

    float acc[M_TILES][N_TILES][4];
#pragma unroll
    for (int sm = 0; sm < M_TILES; ++sm) {
#pragma unroll
        for (int sn = 0; sn < N_TILES; ++sn) {
            acc[sm][sn][0] = 0.0f; acc[sm][sn][1] = 0.0f;
            acc[sm][sn][2] = 0.0f; acc[sm][sn][3] = 0.0f;
        }
    }

    uint32_t one_u32 = 0x3f803f80u;
    uint32_t neg136_u32 = 0xc308c308u;
    asm("" : "+r"(one_u32), "+r"(neg136_u32));

#pragma unroll 1
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int read_st = kt % STAGES;
        const int next_kt = kt + (STAGES - 1);
        if (next_kt < num_k_tiles) {
            stage_tile(next_kt % STAGES, next_kt);
        }

        // Load both FP16 scales for [kb0, kb0+1] in a single LDS.32 per N_TILE
        __nv_bfloat162 d_bf2_k0[N_TILES], d_bf2_k1[N_TILES];
#pragma unroll
        for (int sn = 0; sn < N_TILES; ++sn) {
            const int n_row = warp_n * WN + sn * 8 + gid;
            const __half2 sc01 = *reinterpret_cast<const __half2 *>(&sm_sc[read_st][n_row][0]);
            const float2 sc_f = __half22float2(sc01);
            d_bf2_k0[sn] = __bfloat162bfloat162(__float2bfloat16(sc_f.x));
            d_bf2_k1[sn] = __bfloat162bfloat162(__float2bfloat16(sc_f.y));
        }

#pragma unroll
        for (int kb_loc = 0; kb_loc < 2; ++kb_loc) {
            uint32_t p0_t[N_TILES], p1_t[N_TILES];
            uint32_t b0[N_TILES], b1[N_TILES];
#pragma unroll
            for (int sn = 0; sn < N_TILES; ++sn) {
                const int n_row = warp_n * WN + sn * 8 + gid;
                const int kb_swz = kb_loc ^ ((n_row >> 2) & 1);
                const uint16_t * qs16 = reinterpret_cast<const uint16_t *>(&sm_qs[read_st][n_row][kb_swz]);
                const uint32_t t0 = __byte_perm((uint32_t)qs16[tid], 0, 0x4140);
                const uint32_t t1 = __byte_perm((uint32_t)qs16[4 + tid], 0, 0x4140);
                p0_t[sn] = t0;
                p1_t[sn] = t1;
                const __nv_bfloat162 d_bf2 = (kb_loc == 0) ? d_bf2_k0[sn] : d_bf2_k1[sn];
                b0[sn] = unpack_nib2_bf16_v35(t0, d_bf2, one_u32, neg136_u32);
                b1[sn] = unpack_nib2_bf16_v35(t1, d_bf2, one_u32, neg136_u32);
            }

            const int k_vec_lo = kb_loc * 4 + ldm_k;
#pragma unroll
            for (int sm = 0; sm < M_TILES; ++sm) {
                const int a_row = warp_m * WM + sm * 16 + ldm_r;
                const int swz_c = k_vec_lo ^ (a_row & 7);
                uint32_t a0, a1, a2, a3;
                q4_hmma_ldmatrix_x4(a0, a1, a2, a3, &sm_a[read_st][a_row][swz_c]);
#pragma unroll
                for (int sn = 0; sn < N_TILES; ++sn) {
                    q4_hmma_m16n8k16_bf16(
                        acc[sm][sn][0], acc[sm][sn][1], acc[sm][sn][2], acc[sm][sn][3],
                        a0, a1, a2, a3, b0[sn], b1[sn]
                    );
                }
            }

#pragma unroll
            for (int sn = 0; sn < N_TILES; ++sn) {
                const __nv_bfloat162 d_bf2 = (kb_loc == 0) ? d_bf2_k0[sn] : d_bf2_k1[sn];
                b0[sn] = unpack_nib2_bf16_v35(p0_t[sn] >> 4, d_bf2, one_u32, neg136_u32);
                b1[sn] = unpack_nib2_bf16_v35(p1_t[sn] >> 4, d_bf2, one_u32, neg136_u32);
            }

            const int k_vec_hi = kb_loc * 4 + 2 + ldm_k;
#pragma unroll
            for (int sm = 0; sm < M_TILES; ++sm) {
                const int a_row = warp_m * WM + sm * 16 + ldm_r;
                const int swz_c = k_vec_hi ^ (a_row & 7);
                uint32_t a0, a1, a2, a3;
                q4_hmma_ldmatrix_x4(a0, a1, a2, a3, &sm_a[read_st][a_row][swz_c]);
#pragma unroll
                for (int sn = 0; sn < N_TILES; ++sn) {
                    q4_hmma_m16n8k16_bf16(
                        acc[sm][sn][0], acc[sm][sn][1], acc[sm][sn][2], acc[sm][sn][3],
                        a0, a1, a2, a3, b0[sn], b1[sn]
                    );
                }
            }
        }

        if (kt + 1 < num_k_tiles) {
            if (next_kt < num_k_tiles) {
                cp_async_wait_pq2<STAGES - 2>();
            } else {
                cp_async_wait_pq2<0>();
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int sm = 0; sm < M_TILES; ++sm) {
        const int m_lo = m_cta + warp_m * WM + sm * 16 + gid;
        const int m_hi = m_lo + 8;
#pragma unroll
        for (int sn = 0; sn < N_TILES; ++sn) {
            const int n0 = n_cta + warp_n * WN + sn * 8 + 2 * tid;
            const int n1 = n0 + 1;
            float v0 = acc[sm][sn][0], v1 = acc[sm][sn][1];
            float v2 = acc[sm][sn][2], v3 = acc[sm][sn][3];
            if (bias_ptr != nullptr) {
                float b0_v = 0.0f, b1_v = 0.0f;
                if (bias_is_fp32) {
                    const float * bf = reinterpret_cast<const float *>(bias_ptr);
                    if (n0 < N) b0_v = __ldg(bf + n0);
                    if (n1 < N) b1_v = __ldg(bf + n1);
                } else {
                    const __nv_bfloat16 * bb = reinterpret_cast<const __nv_bfloat16 *>(bias_ptr);
                    if (n0 < N) b0_v = __bfloat162float(__ldg(bb + n0));
                    if (n1 < N) b1_v = __bfloat162float(__ldg(bb + n1));
                }
                v0 += b0_v; v1 += b1_v;
                v2 += b0_v; v3 += b1_v;
            }
            if (m_lo < eff_m) {
                if (n1 < N && ((N & 1) == 0)) {
                    *reinterpret_cast<__nv_bfloat162 *>(dst + (int64_t)m_lo * N + n0) = __floats2bfloat162_rn(v0, v1);
                } else {
                    if (n0 < N) dst[(int64_t)m_lo * N + n0] = __float2bfloat16(v0);
                    if (n1 < N) dst[(int64_t)m_lo * N + n1] = __float2bfloat16(v1);
                }
            }
            if (m_hi < eff_m) {
                if (n1 < N && ((N & 1) == 0)) {
                    *reinterpret_cast<__nv_bfloat162 *>(dst + (int64_t)m_hi * N + n0) = __floats2bfloat162_rn(v2, v3);
                } else {
                    if (n0 < N) dst[(int64_t)m_hi * N + n0] = __float2bfloat16(v2);
                    if (n1 < N) dst[(int64_t)m_hi * N + n1] = __float2bfloat16(v3);
                }
            }
        }
    }
}


// v3.5 Production Winner #4: shape-adaptive N >= 4608 ? m1 (STAGES=3) : m2 (STAGES=2) + active_m
// Modes 3..8 (24-32w/SM) are HARD EXCLUDED (tripped Orin Nano 25W OC3 droop in Stage 2).
static inline void launch_q4_hmma_v35_prod(
    const __nv_bfloat16 * xp,
    const uint4 * qp,
    const __half * sp,
    const void * bias_ptr,
    __nv_bfloat16 * dp,
    const int32_t * d_active_m,
    int M, int N, int K, int nb32,
    bool bias_is_fp32,
    cudaStream_t stream
) {
    auto run_cfg = [&](auto bm_tag, auto bn_tag, auto wm_tag, auto wn_tag, auto st_tag, auto mb_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        constexpr int BN = decltype(bn_tag)::value;
        constexpr int WM = decltype(wm_tag)::value;
        constexpr int WN = decltype(wn_tag)::value;
        constexpr int STAGES = decltype(st_tag)::value;
        constexpr int MIN_BLKS = decltype(mb_tag)::value;
        constexpr size_t SMEM = q4_hmma_v35_smem_bytes<BM, BN, STAGES>();
        static bool configured = false;
        if (!configured) {
            cudaFuncSetAttribute(
                (const void *)q4_0_hmma_v35_bf16_kernel<BM, BN, WM, WN, STAGES, MIN_BLKS>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared
            );
            if (SMEM > 49152) {
                cudaFuncSetAttribute(
                    (const void *)q4_0_hmma_v35_bf16_kernel<BM, BN, WM, WN, STAGES, MIN_BLKS>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    (int)SMEM
                );
            }
            configured = true;
        }
        const int gm = (M + BM - 1) / BM;
        const int gn = (N + BN - 1) / BN;
        q4_0_hmma_v35_bf16_kernel<BM, BN, WM, WN, STAGES, MIN_BLKS><<<gm * gn, WM * WN * 32, SMEM, stream>>>(
            xp, qp, sp, bias_ptr, dp, d_active_m, M, N, K, nb32, gm, gn, bias_is_fp32
        );
    };
    if (M < 128 || N < 128) {
        run_cfg(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{},
                std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{},
                std::integral_constant<int, 3>{}, std::integral_constant<int, 3>{});
        return;
    }
    // v13: 128x192 1x8w st2 mb2 (46.6 KiB SMEM -> 2 CTAs/SM, 96 acc regs, 0 spills) for large N divisible by 192
    // (e.g. wq_gate N=6144 -> 32 CTAs = 2 full 8-SM waves, 33% fewer input activation reads vs 128x128).
    if (N >= 3072 && (N % 192) == 0) {
        run_cfg(std::integral_constant<int, 128>{}, std::integral_constant<int, 192>{},
                std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{},
                std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
        return;
    }
    // v7 Zero-Waste Winner: unified 128x128 1x8w st2 mb2 GROUP_M=2 (128 regs, 0 spills, 8.6-8.95 TF across wk/wv/wo_ud!)
    run_cfg(std::integral_constant<int, 128>{}, std::integral_constant<int, 128>{},
            std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{},
            std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
}

} // namespace v35_q4_prod


} // namespace

// ---------------------------------------------------------------------------
// Host Dispatch Wrappers
// ---------------------------------------------------------------------------

void fwht_4096_bf16(torch::Tensor src, c10::optional<torch::Tensor> signs, bool inverse, torch::Tensor dst) {
    TORCH_CHECK(src.is_cuda() && src.dtype() == torch::kBFloat16 && src.is_contiguous());
    TORCH_CHECK(dst.is_cuda() && dst.dtype() == torch::kBFloat16 && dst.is_contiguous());
    const int64_t K = src.size(-1);
    TORCH_CHECK(K % 4096 == 0, "FWHT-4096 requires last dim divisible by 4096");
    const int n_blk_per_row = (int)(K >> 12);
    const int64_t n_blocks = src.numel() >> 12;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const __nv_bfloat16 * sp = reinterpret_cast<const __nv_bfloat16 *>(src.data_ptr());
    __nv_bfloat16 * dp = reinterpret_cast<__nv_bfloat16 *>(dst.data_ptr());
    if (signs.has_value() && signs.value().defined()) {
        const float * sg = signs.value().data_ptr<float>();
        if (inverse) {
            fwht_4096_bf16_kernel<true, true><<<(unsigned)n_blocks, 512, 0, stream>>>(sp, dp, sg, n_blocks, n_blk_per_row);
        } else {
            fwht_4096_bf16_kernel<true, false><<<(unsigned)n_blocks, 512, 0, stream>>>(sp, dp, sg, n_blocks, n_blk_per_row);
        }
    } else {
        fwht_4096_bf16_kernel<false, false><<<(unsigned)n_blocks, 512, 0, stream>>>(sp, dp, nullptr, n_blocks, n_blk_per_row);
    }
}

void quantize_q8_128_pq2_bf16(torch::Tensor x, torch::Tensor out_q8) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    TORCH_CHECK(K % QK_PQ2_0 == 0);
    const int64_t bpr = K >> 7;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)((bpr + 3) >> 2), (unsigned)M);
    quantize_q8_128_pq2_bf16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
        out_q8.data_ptr<uint8_t>(), K, M
    );
}

void fused_fwht_4096_q8_128_bf16(torch::Tensor src, c10::optional<torch::Tensor> signs, torch::Tensor out_q8) {
    TORCH_CHECK(src.is_cuda() && src.dtype() == torch::kBFloat16 && src.is_contiguous());
    const int64_t M = src.size(0);
    const int64_t K = src.size(1);
    TORCH_CHECK(K % 4096 == 0);
    const int64_t n_blocks = M * (K >> 12);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const __nv_bfloat16 * sp = reinterpret_cast<const __nv_bfloat16 *>(src.data_ptr());
    uint8_t * vy = out_q8.data_ptr<uint8_t>();
    if (signs.has_value() && signs.value().defined()) {
        fused_fwht_4096_q8_128_kernel<true><<<(unsigned)n_blocks, 512, 0, stream>>>(
            sp, signs.value().data_ptr<float>(), vy, M, K);
    } else {
        fused_fwht_4096_q8_128_kernel<false><<<(unsigned)n_blocks, 512, 0, stream>>>(
            sp, nullptr, vy, M, K);
    }
}

void fused_norm_fwht_4096_q8_128_bf16(
    torch::Tensor hidden, torch::Tensor rrms_in, torch::Tensor norm_w,
    c10::optional<torch::Tensor> signs, torch::Tensor out_q8
) {
    const int64_t M = hidden.size(0);
    const int64_t K = hidden.size(1);
    TORCH_CHECK(K % 4096 == 0);
    const int64_t n_blocks = M * (K >> 12);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const __nv_bfloat16 * hp = reinterpret_cast<const __nv_bfloat16 *>(hidden.data_ptr());
    const float * rp = rrms_in.data_ptr<float>();
    const float * nw = norm_w.data_ptr<float>();
    uint8_t * vy = out_q8.data_ptr<uint8_t>();
    if (signs.has_value() && signs.value().defined()) {
        fused_norm_fwht_4096_q8_128_kernel<true><<<(unsigned)n_blocks, 512, 0, stream>>>(
            hp, rp, nw, signs.value().data_ptr<float>(), vy, M, K);
    } else {
        fused_norm_fwht_4096_q8_128_kernel<false><<<(unsigned)n_blocks, 512, 0, stream>>>(
            hp, rp, nw, nullptr, vy, M, K);
    }
}

void fused_gdn_norm_gate_perm_fwht_4096_q8_128(
    torch::Tensor gdn_out, torch::Tensor z, torch::Tensor ssm_norm_w,
    c10::optional<torch::Tensor> signs, torch::Tensor out_q8,
    double eps, int64_t num_v_heads, int64_t num_k_heads, bool permute_grouped
) {
    const int64_t M = gdn_out.size(0);
    const int64_t n_blocks = M * ((num_v_heads * 128) >> 12);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const __nv_bfloat16 * gp = reinterpret_cast<const __nv_bfloat16 *>(gdn_out.data_ptr());
    const __nv_bfloat16 * zp = reinterpret_cast<const __nv_bfloat16 *>(z.data_ptr());
    const float * nw = ssm_norm_w.data_ptr<float>();
    uint8_t * vy = out_q8.data_ptr<uint8_t>();
    const int64_t z_stride = z.stride(0);
    if (signs.has_value() && signs.value().defined()) {
        fused_gdn_norm_gate_perm_fwht_4096_q8_128_kernel<true><<<(unsigned)n_blocks, 512, 0, stream>>>(
            gp, zp, nw, signs.value().data_ptr<float>(), vy, M, z_stride, (float)eps,
            (int)num_v_heads, (int)num_k_heads, permute_grouped);
    } else {
        fused_gdn_norm_gate_perm_fwht_4096_q8_128_kernel<false><<<(unsigned)n_blocks, 512, 0, stream>>>(
            gp, zp, nw, nullptr, vy, M, z_stride, (float)eps,
            (int)num_v_heads, (int)num_k_heads, permute_grouped);
    }
}

void fused_attn_sigmoid_gate_fwht_4096_q8_128(
    torch::Tensor attn_out, torch::Tensor gate,
    c10::optional<torch::Tensor> signs, torch::Tensor out_q8
) {
    const int64_t M = attn_out.size(0);
    const int64_t K = attn_out.numel() / M;
    TORCH_CHECK(K % 4096 == 0);
    const int64_t n_blocks = M * (K >> 12);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const __nv_bfloat16 * ap = reinterpret_cast<const __nv_bfloat16 *>(attn_out.data_ptr());
    const __nv_bfloat16 * gp = reinterpret_cast<const __nv_bfloat16 *>(gate.data_ptr());
    uint8_t * vy = out_q8.data_ptr<uint8_t>();
    if (signs.has_value() && signs.value().defined()) {
        fused_attn_sigmoid_gate_fwht_4096_q8_128_kernel<true><<<(unsigned)n_blocks, 512, 0, stream>>>(
            ap, gp, signs.value().data_ptr<float>(), vy, M, K);
    } else {
        fused_attn_sigmoid_gate_fwht_4096_q8_128_kernel<false><<<(unsigned)n_blocks, 512, 0, stream>>>(
            ap, gp, nullptr, vy, M, K);
    }
}

void repack_pq2_0_aligned(torch::Tensor w_pq2, torch::Tensor out_qs, torch::Tensor out_scales) {
    const int64_t nb = out_scales.numel();
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int grid = (int)((nb + 255) / 256);
    repack_pq2_0_aligned_kernel<<<grid, 256, 0, stream>>>(
        w_pq2.data_ptr<uint8_t>(),
        reinterpret_cast<uint32_t *>(out_qs.data_ptr()),
        reinterpret_cast<__half *>(out_scales.data_ptr()),
        nb
    );
}

#define DISPATCH_M16(M, FN, ...) \
    switch (M) { \
        case  1: FN< 1>(__VA_ARGS__); break; \
        case  2: FN< 2>(__VA_ARGS__); break; \
        case  3: FN< 3>(__VA_ARGS__); break; \
        case  4: FN< 4>(__VA_ARGS__); break; \
        case  5: FN< 5>(__VA_ARGS__); break; \
        case  6: FN< 6>(__VA_ARGS__); break; \
        case  7: FN< 7>(__VA_ARGS__); break; \
        case  8: FN< 8>(__VA_ARGS__); break; \
        case  9: FN< 9>(__VA_ARGS__); break; \
        case 10: FN<10>(__VA_ARGS__); break; \
        case 11: FN<11>(__VA_ARGS__); break; \
        case 12: FN<12>(__VA_ARGS__); break; \
        case 13: FN<13>(__VA_ARGS__); break; \
        case 14: FN<14>(__VA_ARGS__); break; \
        case 15: FN<15>(__VA_ARGS__); break; \
        case 16: FN<16>(__VA_ARGS__); break; \
        default: TORCH_CHECK(false, "Expected 1 <= M <= 16, got ", M); \
    }

template <int M> static void _call_pq2_lin(const uint4 * qs, const __half * sc, const uint8_t * vy, __nv_bfloat16 * dst, int K, int N, cudaStream_t st) {
    launch_pq2_mmvq<M, false, false>(qs, sc, vy, dst, K, N, st);
}
template <int M> static void _call_pq2_swiglu(const uint4 * qs, const __half * sc, const uint8_t * vy, __nv_bfloat16 * dst, int K, int N, cudaStream_t st) {
    launch_pq2_mmvq<M, true, false>(qs, sc, vy, dst, K, N, st);
}
template <int M> static void _call_q2s128_lin(const uint4 * qs, const __half * sc, const uint8_t * vy, __nv_bfloat16 * dst, int K, int N, cudaStream_t st) {
    launch_pq2_mmvq<M, false, true>(qs, sc, vy, dst, K, N, st);
}
template <int M> static void _call_q2s128_swiglu(const uint4 * qs, const __half * sc, const uint8_t * vy, __nv_bfloat16 * dst, int K, int N, cudaStream_t st) {
    launch_pq2_mmvq<M, true, true>(qs, sc, vy, dst, K, N, st);
}

void pack_q2_s128(torch::Tensor q_u8, torch::Tensor out_qs) {
    TORCH_CHECK(q_u8.is_cuda() && q_u8.dtype() == torch::kUInt8 && q_u8.is_contiguous());
    const int64_t nb = q_u8.numel() / QK_PQ2_0;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int grid = (int)((nb + 255) / 256);
    pack_q2_s128_kernel<<<grid, 256, 0, stream>>>(
        q_u8.data_ptr<uint8_t>(),
        reinterpret_cast<uint32_t *>(out_qs.data_ptr()),
        nb
    );
}

void pq2_mmvq_bf16(torch::Tensor qs, torch::Tensor scales, torch::Tensor x_q8, torch::Tensor out, int64_t K) {
    const int M = (int)out.size(0);
    const int N = (int)out.size(1);
    TORCH_CHECK(M >= 1 && K % QK_PQ2_0 == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (M > 16) {
        TORCH_CHECK(K % 512 == 0 && K >= 512, "PQ2 TC128 GEMM requires K divisible by 512, got ", K);
        launch_pq2_tc128_gemm<false, false>(
            reinterpret_cast<const uint4 *>(qs.data_ptr()),
            reinterpret_cast<const __half *>(scales.data_ptr()),
            x_q8.data_ptr<uint8_t>(),
            reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
            (int)K, M, N, stream);
        return;
    }
    DISPATCH_M16(M, _call_pq2_lin,
        reinterpret_cast<const uint4 *>(qs.data_ptr()),
        reinterpret_cast<const __half *>(scales.data_ptr()),
        x_q8.data_ptr<uint8_t>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        (int)K, N, stream);
}

void pq2_mmvq_swiglu_packed_bf16(torch::Tensor up_gate_qs, torch::Tensor up_gate_scales, torch::Tensor x_q8, torch::Tensor out, int64_t K) {
    const int M = (int)out.size(0);
    const int N = (int)out.size(1);
    TORCH_CHECK(M >= 1 && K % QK_PQ2_0 == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (M > 16) {
        TORCH_CHECK(K % 512 == 0 && K >= 512, "PQ2 SwiGLU TC128 GEMM requires K divisible by 512, got ", K);
        launch_pq2_tc128_gemm<true, false>(
            reinterpret_cast<const uint4 *>(up_gate_qs.data_ptr()),
            reinterpret_cast<const __half *>(up_gate_scales.data_ptr()),
            x_q8.data_ptr<uint8_t>(),
            reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
            (int)K, M, N, stream);
        return;
    }
    DISPATCH_M16(M, _call_pq2_swiglu,
        reinterpret_cast<const uint4 *>(up_gate_qs.data_ptr()),
        reinterpret_cast<const __half *>(up_gate_scales.data_ptr()),
        x_q8.data_ptr<uint8_t>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        (int)K, N, stream);
}

void pq2_dequant_bf16(torch::Tensor qs, torch::Tensor scales, torch::Tensor out) {
    const int64_t nb = scales.numel();
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t threads = nb * 8;
    const int grid = (int)((threads + 255) / 256);
    pq2_dequant_bf16_kernel<false><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint32_t *>(qs.data_ptr()),
        reinterpret_cast<const __half *>(scales.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        nb
    );
}

void q2_s128_mmvq_bf16(torch::Tensor qs, torch::Tensor scales, torch::Tensor x_q8, torch::Tensor out, int64_t K) {
    const int M = (int)out.size(0);
    const int N = (int)out.size(1);
    TORCH_CHECK(M >= 1 && K % QK_PQ2_0 == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (M > 16) {
        TORCH_CHECK(K % 512 == 0 && K >= 512, "Q2_S128 TC128 GEMM requires K divisible by 512, got ", K);
        launch_pq2_tc128_gemm<false, true>(
            reinterpret_cast<const uint4 *>(qs.data_ptr()),
            reinterpret_cast<const __half *>(scales.data_ptr()),
            x_q8.data_ptr<uint8_t>(),
            reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
            (int)K, M, N, stream);
        return;
    }
    DISPATCH_M16(M, _call_q2s128_lin,
        reinterpret_cast<const uint4 *>(qs.data_ptr()),
        reinterpret_cast<const __half *>(scales.data_ptr()),
        x_q8.data_ptr<uint8_t>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        (int)K, N, stream);
}

void q2_s128_mmvq_swiglu_packed_bf16(torch::Tensor up_gate_qs, torch::Tensor up_gate_scales, torch::Tensor x_q8, torch::Tensor out, int64_t K) {
    const int M = (int)out.size(0);
    const int N = (int)out.size(1);
    TORCH_CHECK(M >= 1 && K % QK_PQ2_0 == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (M > 16) {
        TORCH_CHECK(K % 512 == 0 && K >= 512, "Q2_S128 SwiGLU TC128 GEMM requires K divisible by 512, got ", K);
        launch_pq2_tc128_gemm<true, true>(
            reinterpret_cast<const uint4 *>(up_gate_qs.data_ptr()),
            reinterpret_cast<const __half *>(up_gate_scales.data_ptr()),
            x_q8.data_ptr<uint8_t>(),
            reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
            (int)K, M, N, stream);
        return;
    }
    DISPATCH_M16(M, _call_q2s128_swiglu,
        reinterpret_cast<const uint4 *>(up_gate_qs.data_ptr()),
        reinterpret_cast<const __half *>(up_gate_scales.data_ptr()),
        x_q8.data_ptr<uint8_t>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        (int)K, N, stream);
}

void q2_s128_dequant_bf16(torch::Tensor qs, torch::Tensor scales, torch::Tensor out) {
    const int64_t nb = scales.numel();
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t threads = nb * 8;
    const int grid = (int)((threads + 255) / 256);
    pq2_dequant_bf16_kernel<true><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint32_t *>(qs.data_ptr()),
        reinterpret_cast<const __half *>(scales.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        nb
    );
}

void pq2_embedding_bf16(torch::Tensor qs, torch::Tensor scales, torch::Tensor ids, torch::Tensor out, int64_t vocab_size) {
    const int64_t T = ids.numel();
    const int64_t K = out.size(-1);
    TORCH_CHECK(K % QK_PQ2_0 == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const uint32_t * qp = reinterpret_cast<const uint32_t *>(qs.data_ptr());
    const __half * sp = reinterpret_cast<const __half *>(scales.data_ptr());
    __nv_bfloat16 * dst = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    if (ids.dtype() == torch::kInt32) {
        pq2_embedding_bf16_kernel<int32_t><<<(unsigned)T, 256, 0, stream>>>(qp, sp, ids.data_ptr<int32_t>(), dst, vocab_size, K);
    } else {
        pq2_embedding_bf16_kernel<int64_t><<<(unsigned)T, 256, 0, stream>>>(qp, sp, ids.data_ptr<int64_t>(), dst, vocab_size, K);
    }
}

void repack_q8_0_aligned(torch::Tensor w_q8, torch::Tensor out_qs, torch::Tensor out_scales) {
    const int64_t nb32 = out_scales.numel();
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int grid = (int)((nb32 + 255) / 256);
    repack_q8_0_aligned_kernel<<<grid, 256, 0, stream>>>(
        w_q8.data_ptr<uint8_t>(),
        reinterpret_cast<uint32_t *>(out_qs.data_ptr()),
        reinterpret_cast<__half *>(out_scales.data_ptr()),
        nb32
    );
}

void quantize_q8_32_bf16(torch::Tensor x, torch::Tensor out_q8) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    TORCH_CHECK(K % QK_Q8_0 == 0);
    const int64_t nb32 = K >> 5;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (M == 0) return;
    dim3 grid((unsigned)((nb32 + 3) >> 2), (unsigned)(M < 65535 ? M : 65535));
    quantize_q8_32_bf16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
        out_q8.data_ptr<uint8_t>(), K, M
    );
}

template <int M> static void _call_q8_lin(const uint32_t * qs, const __half * sc, const uint8_t * vy, __nv_bfloat16 * dst, int K, int N, cudaStream_t st) {
    launch_q8_0_mmvq<M, false>(qs, sc, vy, dst, K, N, st);
}
template <int M> static void _call_q8_swiglu(const uint32_t * qs, const __half * sc, const uint8_t * vy, __nv_bfloat16 * dst, int K, int N, cudaStream_t st) {
    launch_q8_0_mmvq<M, true>(qs, sc, vy, dst, K, N, st);
}

void q8_0_mmvq_bf16(torch::Tensor qs, torch::Tensor scales, torch::Tensor x_q8, torch::Tensor out, int64_t K) {
    const int M = (int)out.size(0);
    const int N = (int)out.size(1);
    TORCH_CHECK(M >= 1 && M <= 16 && K % QK_Q8_0 == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_M16(M, _call_q8_lin,
        reinterpret_cast<const uint32_t *>(qs.data_ptr()),
        reinterpret_cast<const __half *>(scales.data_ptr()),
        x_q8.data_ptr<uint8_t>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        (int)K, N, stream);
}

void q8_0_mmvq_swiglu_packed_bf16(torch::Tensor up_gate_qs, torch::Tensor up_gate_scales, torch::Tensor x_q8, torch::Tensor out, int64_t K) {
    const int M = (int)out.size(0);
    const int N = (int)out.size(1);
    TORCH_CHECK(M >= 1 && M <= 16 && K % QK_Q8_0 == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_M16(M, _call_q8_swiglu,
        reinterpret_cast<const uint32_t *>(up_gate_qs.data_ptr()),
        reinterpret_cast<const __half *>(up_gate_scales.data_ptr()),
        x_q8.data_ptr<uint8_t>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        (int)K, N, stream);
}

void q8_0_dequant_bf16(torch::Tensor qs, torch::Tensor scales, torch::Tensor out) {
    const int64_t nb32 = scales.numel();
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t threads = nb32 * 4;
    const int grid = (int)((threads + 255) / 256);
    q8_0_dequant_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint2 *>(qs.data_ptr()),
        reinterpret_cast<const __half *>(scales.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        nb32
    );
}

void q8_0_embedding_bf16(torch::Tensor qs, torch::Tensor scales, torch::Tensor ids, torch::Tensor out, int64_t vocab_size) {
    const int64_t T = ids.numel();
    const int64_t K = out.size(-1);
    TORCH_CHECK(K % QK_Q8_0 == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const uint2 * qp = reinterpret_cast<const uint2 *>(qs.data_ptr());
    const __half * sp = reinterpret_cast<const __half *>(scales.data_ptr());
    __nv_bfloat16 * dst = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    if (ids.dtype() == torch::kInt32) {
        q8_0_embedding_bf16_kernel<int32_t><<<(unsigned)T, 256, 0, stream>>>(qp, sp, ids.data_ptr<int32_t>(), dst, vocab_size, K);
    } else {
        q8_0_embedding_bf16_kernel<int64_t><<<(unsigned)T, 256, 0, stream>>>(qp, sp, ids.data_ptr<int64_t>(), dst, vocab_size, K);
    }
}

void fused_dflash_context_kv_write_packed_fp8(
    torch::Tensor kv_all, torch::Tensor k_norm_all,
    torch::Tensor cos_buf, torch::Tensor sin_buf, torch::Tensor slots,
    torch::Tensor kv_cache_u8, int64_t num_layers, int64_t num_kv_heads, int64_t page_size, double eps
) {
    const int T = (int)kv_all.size(0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)(num_layers * num_kv_heads), (unsigned)T);
    fused_dflash_context_kv_write_packed_fp8_kernel<<<grid, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(kv_all.data_ptr()),
        k_norm_all.data_ptr<float>(),
        cos_buf.data_ptr<float>(),
        sin_buf.data_ptr<float>(),
        slots.data_ptr<int64_t>(),
        reinterpret_cast<__nv_fp8_e4m3 *>(kv_cache_u8.data_ptr<uint8_t>()),
        (int)num_layers, (int)num_kv_heads, (int)page_size, (float)eps
    );
}

void fused_dflash_qkv_norm_rope_bf16(
    torch::Tensor qkv_all, torch::Tensor q_norm_w, torch::Tensor k_norm_w,
    torch::Tensor cos_buf, torch::Tensor sin_buf,
    torch::Tensor q_out, torch::Tensor k_out, torch::Tensor v_out,
    int64_t num_heads, int64_t num_kv_heads, double eps
) {
    const int T = (int)qkv_all.size(0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)(num_heads + num_kv_heads), (unsigned)T);
    fused_dflash_qkv_norm_rope_bf16_kernel<<<grid, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(qkv_all.data_ptr()),
        q_norm_w.data_ptr<float>(),
        k_norm_w.data_ptr<float>(),
        cos_buf.data_ptr<float>(),
        sin_buf.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 *>(q_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(k_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(v_out.data_ptr()),
        (int)num_heads, (int)num_kv_heads, (float)eps
    );
}

void quantize_q4_0_from_q8_0_aligned(torch::Tensor w_q8, torch::Tensor out_qs, torch::Tensor out_scales) {
    const int64_t nb32 = out_scales.numel();
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int grid = (int)((nb32 + 255) / 256);
    quantize_q4_0_from_q8_0_aligned_kernel<<<grid, 256, 0, stream>>>(
        w_q8.data_ptr<uint8_t>(),
        reinterpret_cast<uint32_t *>(out_qs.data_ptr()),
        reinterpret_cast<__half *>(out_scales.data_ptr()),
        nb32
    );
}

void quantize_q8_32_q4_bf16(torch::Tensor x, torch::Tensor out_q8) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    TORCH_CHECK(K % QK_Q8_0 == 0);
    const int64_t nb32 = K >> 5;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (M == 0) return;
    dim3 grid((unsigned)((nb32 + 31) >> 5), (unsigned)(M < 65535 ? M : 65535));
    quantize_q8_32_v2_bf16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
        out_q8.data_ptr<uint8_t>(), K, M
    );
}

void quantize_q8_32_q4_3x_bf16(
    torch::Tensor x0, torch::Tensor x1, torch::Tensor x2,
    torch::Tensor vy0, torch::Tensor vy1, torch::Tensor vy2
) {
    TORCH_CHECK(x0.is_cuda() && x1.is_cuda() && x2.is_cuda());
    TORCH_CHECK(x0.dtype() == torch::kBFloat16 && x0.is_contiguous() && x1.is_contiguous() && x2.is_contiguous());
    const int64_t M = x0.size(0);
    const int64_t K = x0.size(1);
    TORCH_CHECK(K % QK_Q8_0 == 0);
    if (M == 0) return;
    const int64_t nb32 = K >> 5;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)((nb32 + 31) >> 5), (unsigned)(3 * M));
    quantize_q8_32_v2_3x_bf16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x0.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(x1.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(x2.data_ptr()),
        vy0.data_ptr<uint8_t>(), vy1.data_ptr<uint8_t>(), vy2.data_ptr<uint8_t>(),
        K, M
    );
}

void q4_0_mmvq_3out_bf16(
    torch::Tensor qs_q, torch::Tensor sc_q, torch::Tensor vy_q, torch::Tensor out_q,
    torch::Tensor qs_k, torch::Tensor sc_k, torch::Tensor vy_k, torch::Tensor out_k,
    torch::Tensor qs_v, torch::Tensor sc_v, torch::Tensor vy_v, torch::Tensor out_v,
    int64_t K
) {
    const int M = (int)out_q.size(0);
    const int N_q = (int)out_q.size(1), N_k = (int)out_k.size(1), N_v = (int)out_v.size(1);
    TORCH_CHECK(M >= 3 && M <= 8 && (K % 256) == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const auto * qsq = reinterpret_cast<const uint4 *>(qs_q.data_ptr());
    const auto * scq = reinterpret_cast<const __half *>(sc_q.data_ptr());
    const auto * vyq = vy_q.data_ptr<uint8_t>();
    auto * dq = reinterpret_cast<__nv_bfloat16 *>(out_q.data_ptr());
    const auto * qsk = reinterpret_cast<const uint4 *>(qs_k.data_ptr());
    const auto * sck = reinterpret_cast<const __half *>(sc_k.data_ptr());
    const auto * vyk = vy_k.data_ptr<uint8_t>();
    auto * dk = reinterpret_cast<__nv_bfloat16 *>(out_k.data_ptr());
    const auto * qsv = reinterpret_cast<const uint4 *>(qs_v.data_ptr());
    const auto * scv = reinterpret_cast<const __half *>(sc_v.data_ptr());
    const auto * vyv = vy_v.data_ptr<uint8_t>();
    auto * dv = reinterpret_cast<__nv_bfloat16 *>(out_v.data_ptr());
    switch (M) {
        case 3: launch_q4_0_mmvq_3out<3>(qsq, scq, vyq, dq, N_q, qsk, sck, vyk, dk, N_k, qsv, scv, vyv, dv, N_v, (int)K, stream); break;
        case 4: launch_q4_0_mmvq_3out<4>(qsq, scq, vyq, dq, N_q, qsk, sck, vyk, dk, N_k, qsv, scv, vyv, dv, N_v, (int)K, stream); break;
        case 5: launch_q4_0_mmvq_3out<5>(qsq, scq, vyq, dq, N_q, qsk, sck, vyk, dk, N_k, qsv, scv, vyv, dv, N_v, (int)K, stream); break;
        case 6: launch_q4_0_mmvq_3out<6>(qsq, scq, vyq, dq, N_q, qsk, sck, vyk, dk, N_k, qsv, scv, vyv, dv, N_v, (int)K, stream); break;
        case 7: launch_q4_0_mmvq_3out<7>(qsq, scq, vyq, dq, N_q, qsk, sck, vyk, dk, N_k, qsv, scv, vyv, dv, N_v, (int)K, stream); break;
        case 8: launch_q4_0_mmvq_3out<8>(qsq, scq, vyq, dq, N_q, qsk, sck, vyk, dk, N_k, qsv, scv, vyv, dv, N_v, (int)K, stream); break;
        default: TORCH_CHECK(false, "Unsupported M for q4_0_mmvq_3out_bf16");
    }
}

template <int M> static void _call_q4_lin(const uint32_t * qs, const __half * sc, const uint8_t * vy, void * dst, int K, int N, cudaStream_t st) {
    launch_q4_0_mmvq<M, false, false>(qs, sc, vy, dst, K, N, st);
}
template <int M> static void _call_q4_swiglu(const uint32_t * qs, const __half * sc, const uint8_t * vy, void * dst, int K, int N, cudaStream_t st) {
    launch_q4_0_mmvq<M, true, false>(qs, sc, vy, dst, K, N, st);
}
template <int M> static void _call_q4_softcap(const uint32_t * qs, const __half * sc, const uint8_t * vy, void * dst, int K, int N, float cap, cudaStream_t st) {
    launch_q4_0_mmvq<M, false, true>(qs, sc, vy, dst, K, N, st, cap);
}

void q4_0_mmvq_bf16(torch::Tensor qs, torch::Tensor scales, torch::Tensor x_q8, torch::Tensor out, int64_t K) {
    const int M = (int)out.size(0);
    const int N = (int)out.size(1);
    TORCH_CHECK(M >= 1 && M <= 16 && K % QK_Q8_0 == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_M16(M, _call_q4_lin,
        reinterpret_cast<const uint32_t *>(qs.data_ptr()),
        reinterpret_cast<const __half *>(scales.data_ptr()),
        x_q8.data_ptr<uint8_t>(),
        out.data_ptr(),
        (int)K, N, stream);
}

void q4_0_mmvq_softcap_fp32(torch::Tensor qs, torch::Tensor scales, torch::Tensor x_q8, torch::Tensor out_fp32, int64_t K, double softcap) {
    const int M = (int)out_fp32.size(0);
    const int N = (int)out_fp32.size(1);
    TORCH_CHECK(out_fp32.dtype() == torch::kFloat32 && M >= 1 && M <= 16 && K % QK_Q8_0 == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_M16(M, _call_q4_softcap,
        reinterpret_cast<const uint32_t *>(qs.data_ptr()),
        reinterpret_cast<const __half *>(scales.data_ptr()),
        x_q8.data_ptr<uint8_t>(),
        out_fp32.data_ptr(),
        (int)K, N, (float)softcap, stream);
}

void q4_0_folded_head_add_softcap_fp32(
    torch::Tensor qs, torch::Tensor scales,
    torch::Tensor latent, torch::Tensor bias, torch::Tensor base_logits,
    torch::Tensor out_fp32, double softcap,
    c10::optional<torch::Tensor> d_keep = c10::nullopt
) {
    const int B = (int)latent.size(0);
    const int V = (int)out_fp32.size(1);
    TORCH_CHECK(latent.size(1) == 256 && latent.dtype() == torch::kBFloat16 && latent.is_contiguous());
    TORCH_CHECK(bias.dtype() == torch::kBFloat16 && base_logits.dtype() == torch::kBFloat16 && out_fp32.dtype() == torch::kFloat32);
    const int * keep_ptr = nullptr;
    if (d_keep.has_value() && d_keep->defined()) {
        TORCH_CHECK(d_keep->is_cuda() && d_keep->dtype() == torch::kInt32 && d_keep->numel() >= 1);
        keep_ptr = d_keep->data_ptr<int>();
    }
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int n_tiles = (V + 15) / 16;
    const int grid_x = n_tiles < 96 ? n_tiles : 96;
    const float sc = (float)softcap;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    dim3 grid((unsigned)grid_x, (unsigned)B);
    q4_0_folded_head_add_softcap_fp32_kernel<false><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint4 *>(qs.data_ptr()),
        reinterpret_cast<const __half *>(scales.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(latent.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(bias.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(base_logits.data_ptr()),
        out_fp32.data_ptr<float>(),
        nullptr,
        V, sc, inv_sc, keep_ptr
    );
}

void q4_0_folded_head_top64_fp32(
    torch::Tensor qs, torch::Tensor scales,
    torch::Tensor latent, torch::Tensor bias, torch::Tensor base_logits,
    torch::Tensor out_fp32, torch::Tensor scratch_i32,
    torch::Tensor cand_keys, torch::Tensor cand_vals,
    torch::Tensor out_scores, torch::Tensor out_ids,
    double softcap,
    c10::optional<torch::Tensor> d_keep = c10::nullopt
) {
    const int B = (int)latent.size(0);
    const int V = (int)out_fp32.size(1);
    const int MAX_CAND = (int)cand_keys.size(1);
    TORCH_CHECK(latent.size(1) == 256 && latent.dtype() == torch::kBFloat16 && latent.is_contiguous());
    TORCH_CHECK(bias.dtype() == torch::kBFloat16 && base_logits.dtype() == torch::kBFloat16 && out_fp32.dtype() == torch::kFloat32);
    TORCH_CHECK(scratch_i32.size(0) == B && scratch_i32.size(1) == 2050 && scratch_i32.dtype() == torch::kInt32);
    TORCH_CHECK(out_scores.size(0) == B && out_scores.size(1) == 64 && out_scores.dtype() == torch::kFloat32);
    TORCH_CHECK(out_ids.size(0) == B && out_ids.size(1) == 64 && out_ids.dtype() == torch::kInt64);
    const int * keep_ptr = nullptr;
    if (d_keep.has_value() && d_keep->defined()) {
        TORCH_CHECK(d_keep->is_cuda() && d_keep->dtype() == torch::kInt32 && d_keep->numel() >= 1);
        keep_ptr = d_keep->data_ptr<int>();
    }
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    cudaMemsetAsync(scratch_i32.data_ptr(), 0, (size_t)B * 2050 * sizeof(int32_t), stream);

    const int n_tiles = (V + 15) / 16;
    const int grid_x = n_tiles < 96 ? n_tiles : 96;
    const float sc = (float)softcap;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    dim3 grid1((unsigned)grid_x, (unsigned)B);
    q4_0_folded_head_add_softcap_fp32_kernel<true><<<grid1, 128, 0, stream>>>(
        reinterpret_cast<const uint4 *>(qs.data_ptr()),
        reinterpret_cast<const __half *>(scales.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(latent.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(bias.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(base_logits.data_ptr()),
        out_fp32.data_ptr<float>(),
        reinterpret_cast<uint32_t *>(scratch_i32.data_ptr()),
        V, sc, inv_sc, keep_ptr
    );
    dim3 grid2(16u, (unsigned)B);
    l2_top64_hist_q4v8_kernel<<<grid2, 256, 0, stream>>>(
        out_fp32.data_ptr<float>(),
        scratch_i32.data_ptr<int32_t>(),
        V, keep_ptr
    );
    l2_top64_collect_q4v8_kernel<<<grid2, 256, 0, stream>>>(
        out_fp32.data_ptr<float>(),
        scratch_i32.data_ptr<int32_t>(),
        reinterpret_cast<uint64_t *>(cand_keys.data_ptr()),
        cand_vals.data_ptr<float>(),
        V, MAX_CAND, keep_ptr
    );
    l2_top64_finish_q4v8_kernel<<<(unsigned)B, 256, 0, stream>>>(
        reinterpret_cast<const uint64_t *>(cand_keys.data_ptr()),
        cand_vals.data_ptr<float>(),
        scratch_i32.data_ptr<int32_t>(),
        out_scores.data_ptr<float>(),
        out_ids.data_ptr<int64_t>(),
        MAX_CAND, keep_ptr
    );
}

void q4_0_mmvq_swiglu_packed_bf16(torch::Tensor up_gate_qs, torch::Tensor up_gate_scales, torch::Tensor x_q8, torch::Tensor out, int64_t K) {
    const int M = (int)out.size(0);
    const int N = (int)out.size(1);
    TORCH_CHECK(M >= 1 && M <= 16 && K % QK_Q8_0 == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_M16(M, _call_q4_swiglu,
        reinterpret_cast<const uint32_t *>(up_gate_qs.data_ptr()),
        reinterpret_cast<const __half *>(up_gate_scales.data_ptr()),
        x_q8.data_ptr<uint8_t>(),
        out.data_ptr(),
        (int)K, N, stream);
}


void q4_0_tc_gemm_bf16(
    torch::Tensor qs,
    torch::Tensor scales,
    torch::Tensor x_q8,
    torch::Tensor out,
    c10::optional<torch::Tensor> bias,
    int64_t K
) {
    TORCH_CHECK(qs.is_cuda() && scales.is_cuda() && x_q8.is_cuda() && out.is_cuda());
    TORCH_CHECK(out.dtype() == torch::kBFloat16 && out.is_contiguous());
    const int M = (int)out.size(0);
    const int N = (int)out.size(1);
    if (M == 0 || N == 0) return;
    TORCH_CHECK(K >= 32 && (K % QK_Q8_0) == 0);
    const int nb32 = (int)(K >> 5);
    const void * bias_ptr = nullptr;
    bool bias_is_fp32 = false;
    if (bias.has_value() && bias->defined()) {
        TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() && bias->numel() == N);
        TORCH_CHECK(bias->dtype() == torch::kBFloat16 || bias->dtype() == torch::kFloat32);
        bias_ptr = bias->data_ptr();
        bias_is_fp32 = (bias->dtype() == torch::kFloat32);
    }
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int grid_n = (N + 63) >> 6;
    const int grid_m64 = (M + 63) >> 6;
    if (M <= 48 || (grid_m64 * grid_n) < 32) {
        const int grid_m32 = (M + 31) >> 5;
        dim3 grid((unsigned)(grid_m32 * grid_n));
        q4_0_tc_gemm_bf16_kernel<32, 1, 4, 3><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint4 *>(qs.data_ptr()),
            reinterpret_cast<const __half *>(scales.data_ptr()),
            x_q8.data_ptr<uint8_t>(),
            bias_ptr,
            reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
            M, N, nb32, grid_m32, grid_n, bias_is_fp32
        );
    } else {
        dim3 grid((unsigned)(grid_m64 * grid_n));
        q4_0_tc_gemm_bf16_kernel<64, 2, 2, 3><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint4 *>(qs.data_ptr()),
            reinterpret_cast<const __half *>(scales.data_ptr()),
            x_q8.data_ptr<uint8_t>(),
            bias_ptr,
            reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
            M, N, nb32, grid_m64, grid_n, bias_is_fp32
        );
    }
}

void q4_0_hmma_bf16(
    torch::Tensor qs,
    torch::Tensor scales,
    torch::Tensor x,
    torch::Tensor out,
    c10::optional<torch::Tensor> bias,
    int64_t K,
    c10::optional<torch::Tensor> d_active_m_opt = c10::nullopt
) {
    TORCH_CHECK(qs.is_cuda() && scales.is_cuda() && x.is_cuda() && out.is_cuda());
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.is_contiguous());
    TORCH_CHECK(out.dtype() == torch::kBFloat16 && out.is_contiguous());
    const int M = (int)out.size(0);
    const int N = (int)out.size(1);
    if (M == 0 || N == 0) return;
    TORCH_CHECK(K >= 32 && (K % QK_Q8_0) == 0);
    const int nb32 = (int)(K >> 5);
    const void * bias_ptr = nullptr;
    bool bias_is_fp32 = false;
    if (bias.has_value() && bias->defined()) {
        TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() && bias->numel() == N);
        TORCH_CHECK(bias->dtype() == torch::kBFloat16 || bias->dtype() == torch::kFloat32);
        bias_ptr = bias->data_ptr();
        bias_is_fp32 = (bias->dtype() == torch::kFloat32);
    }
    const int32_t * active_ptr = nullptr;
    if (d_active_m_opt.has_value() && d_active_m_opt->defined()) {
        TORCH_CHECK(d_active_m_opt->is_cuda() && d_active_m_opt->dtype() == torch::kInt32 && d_active_m_opt->numel() >= 1);
        active_ptr = d_active_m_opt->data_ptr<int32_t>();
    }
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const auto * xp = reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr());
    const auto * qp = reinterpret_cast<const uint4 *>(qs.data_ptr());
    const auto * sp = reinterpret_cast<const __half *>(scales.data_ptr());
    auto * dp = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    v35_q4_prod::launch_q4_hmma_v35_prod(xp, qp, sp, bias_ptr, dp, active_ptr, M, N, (int)K, nb32, bias_is_fp32, stream);
}

void q4_0_dequant_bf16(torch::Tensor qs, torch::Tensor scales, torch::Tensor out) {
    const int64_t nb32 = scales.numel();
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t threads = nb32 * 2;
    const int grid = (int)((threads + 255) / 256);
    q4_0_dequant_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint4 *>(qs.data_ptr()),
        reinterpret_cast<const __half *>(scales.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        nb32
    );
}

void q4_0_embedding_bf16(torch::Tensor qs, torch::Tensor scales, torch::Tensor ids, torch::Tensor out, int64_t vocab_size) {
    const int64_t T = ids.numel();
    const int64_t K = out.size(-1);
    TORCH_CHECK(K % QK_Q8_0 == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const uint4 * qp = reinterpret_cast<const uint4 *>(qs.data_ptr());
    const __half * sp = reinterpret_cast<const __half *>(scales.data_ptr());
    __nv_bfloat16 * dst = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    if (ids.dtype() == torch::kInt32) {
        q4_0_embedding_bf16_kernel<int32_t><<<(unsigned)T, 256, 0, stream>>>(qp, sp, ids.data_ptr<int32_t>(), dst, vocab_size, K);
    } else {
        q4_0_embedding_bf16_kernel<int64_t><<<(unsigned)T, 256, 0, stream>>>(qp, sp, ids.data_ptr<int64_t>(), dst, vocab_size, K);
    }
}

void q4_0_gpu_cache_lookup(
    torch::Tensor ids,
    torch::Tensor cache_tags,
    torch::Tensor cold_ids,
    torch::Tensor hit_slots,
    int64_t vocab_size,
    int64_t num_sets
) {
    const int64_t N = ids.numel();
    const int64_t total_rows = cold_ids.numel();
    TORCH_CHECK(num_sets > 0 && (num_sets & (num_sets - 1)) == 0, "num_sets must be power of 2");
    TORCH_CHECK(hit_slots.numel() >= N && total_rows >= N);
    const uint32_t set_mask = (uint32_t)(num_sets - 1);
    const unsigned grid = (unsigned)((total_rows + 127) / 128);
    if (grid == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int4 * tags_p = reinterpret_cast<const int4 *>(cache_tags.data_ptr<int32_t>());
    if (ids.dtype() == torch::kInt32) {
        q4_0_gpu_cache_lookup_kernel<int32_t><<<grid, 128, 0, stream>>>(
            ids.data_ptr<int32_t>(), tags_p, cold_ids.data_ptr<int64_t>(),
            hit_slots.data_ptr<int32_t>(), N, total_rows, vocab_size, set_mask
        );
    } else {
        q4_0_gpu_cache_lookup_kernel<int64_t><<<grid, 128, 0, stream>>>(
            ids.data_ptr<int64_t>(), tags_p, cold_ids.data_ptr<int64_t>(),
            hit_slots.data_ptr<int32_t>(), N, total_rows, vocab_size, set_mask
        );
    }
}

void q4_0_hybrid_embed_dequant_bf16(
    torch::Tensor cache_qs,
    torch::Tensor cache_scales,
    torch::Tensor staged_qs,
    torch::Tensor staged_scales,
    torch::Tensor hit_slots,
    torch::Tensor cold_ids,
    torch::Tensor out,
    int64_t cache_slots
) {
    const int64_t N = hit_slots.numel();
    const int64_t K = out.size(-1);
    TORCH_CHECK(K % QK_Q8_0 == 0);
    if (N == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    q4_0_hybrid_embed_dequant_bf16_kernel<<<(unsigned)N, 256, 0, stream>>>(
        reinterpret_cast<const uint4 *>(cache_qs.data_ptr()),
        reinterpret_cast<const __half *>(cache_scales.data_ptr()),
        reinterpret_cast<const uint4 *>(staged_qs.data_ptr()),
        reinterpret_cast<const __half *>(staged_scales.data_ptr()),
        hit_slots.data_ptr<int32_t>(),
        cold_ids.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        (int32_t)cache_slots,
        K
    );
}

void q4_0_gpu_cache_insert(
    torch::Tensor cold_ids,
    torch::Tensor staged_qs,
    torch::Tensor staged_scales,
    torch::Tensor cache_qs,
    torch::Tensor cache_scales,
    torch::Tensor cache_tags,
    torch::Tensor cache_rr,
    int64_t N,
    int64_t hidden_size,
    int64_t num_sets
) {
    TORCH_CHECK(hidden_size % QK_Q8_0 == 0);
    TORCH_CHECK(num_sets > 0 && (num_sets & (num_sets - 1)) == 0);
    if (N == 0) return;
    const int64_t nb32 = hidden_size >> 5;
    const uint32_t set_mask = (uint32_t)(num_sets - 1);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    q4_0_gpu_cache_insert_kernel<<<(unsigned)N, 128, 0, stream>>>(
        cold_ids.data_ptr<int64_t>(),
        reinterpret_cast<const uint4 *>(staged_qs.data_ptr()),
        reinterpret_cast<const __half *>(staged_scales.data_ptr()),
        reinterpret_cast<uint4 *>(cache_qs.data_ptr()),
        reinterpret_cast<__half *>(cache_scales.data_ptr()),
        cache_tags.data_ptr<int32_t>(),
        cache_rr.data_ptr<uint8_t>(),
        N,
        nb32,
        set_mask
    );
}

void fused_dflash_block_attn_merge_bf16(
    torch::Tensor q, torch::Tensor k_blk, torch::Tensor v_blk,
    torch::Tensor o_ctx, torch::Tensor lse_ctx_log2, torch::Tensor ctx_seqlens,
    torch::Tensor out, int64_t blk
) {
    const int B = (int)ctx_seqlens.size(0);
    const int H_Q = (int)q.size(1);
    const int H_KV = (int)k_blk.size(1);
    TORCH_CHECK(blk >= 1 && blk <= 16 && q.size(2) == 128 && (H_Q % H_KV) == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)H_Q, (unsigned)B);
    fused_dflash_block_attn_merge_bf16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(k_blk.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(v_blk.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(o_ctx.data_ptr()),
        lse_ctx_log2.data_ptr<float>(),
        ctx_seqlens.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        (int)blk, H_Q, H_KV
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwht_4096_bf16", &fwht_4096_bf16, "Fast Walsh-Hadamard Transform (N=4096) on BF16");
    m.def("quantize_q8_128_pq2_bf16", &quantize_q8_128_pq2_bf16, "Unified Q8_128 activation quantizer (M=1..16)");
    m.def("fused_fwht_4096_q8_128_bf16", &fused_fwht_4096_q8_128_bf16, "Fused FWHT-4096 + Q8_128 quantization");
    m.def("fused_norm_fwht_4096_q8_128_bf16", &fused_norm_fwht_4096_q8_128_bf16, "Fused RMSNorm + FWHT-4096 + Q8_128");
    m.def("fused_gdn_norm_gate_perm_fwht_4096_q8_128", &fused_gdn_norm_gate_perm_fwht_4096_q8_128, "Fused GDN norm+gate+perm+FWHT-4096+Q8_128");
    m.def("fused_attn_sigmoid_gate_fwht_4096_q8_128", &fused_attn_sigmoid_gate_fwht_4096_q8_128, "Fused attn gate + FWHT-4096 + Q8_128");
    m.def("repack_pq2_0_aligned", &repack_pq2_0_aligned, "Repack GGUF PQ2_0 -> 16B-aligned PQ2");
    m.def("pack_q2_s128", &pack_q2_s128, "Pack uint8 2-bit codes -> 16B-aligned Q2_S128");
    m.def("pq2_mmvq_bf16", &pq2_mmvq_bf16, "Aligned PQ2 MMVQ / INT8 TC (M=1..16) -> BF16");
    m.def("pq2_mmvq_swiglu_packed_bf16", &pq2_mmvq_swiglu_packed_bf16, "Fused SwiGLU aligned PQ2 MMVQ / INT8 TC (M=1..16)");
    m.def("pq2_dequant_bf16", &pq2_dequant_bf16, "Aligned PQ2 dequant -> BF16");
    m.def("q2_s128_mmvq_bf16", &q2_s128_mmvq_bf16, "Aligned Q2_S128 symmetric 4-level MMVQ / INT8 TC (M=1..16) -> BF16");
    m.def("q2_s128_mmvq_swiglu_packed_bf16", &q2_s128_mmvq_swiglu_packed_bf16, "Fused SwiGLU aligned Q2_S128 MMVQ / INT8 TC (M=1..16)");
    m.def("q2_s128_dequant_bf16", &q2_s128_dequant_bf16, "Aligned Q2_S128 dequant -> BF16");
    m.def("pq2_embedding_bf16", &pq2_embedding_bf16, "Aligned PQ2 direct row embedding lookup -> BF16");
    m.def("repack_q8_0_aligned", &repack_q8_0_aligned, "Repack GGUF Q8_0 -> 16B-aligned Q8_0");
    m.def("quantize_q8_32_bf16", &quantize_q8_32_bf16, "Unified Q8_32 activation quantizer (M=1..16)");
    m.def("q8_0_mmvq_bf16", &q8_0_mmvq_bf16, "Aligned Q8_0 MMVQ / INT8 TC (M=1..16) -> BF16");
    m.def("q8_0_mmvq_swiglu_packed_bf16", &q8_0_mmvq_swiglu_packed_bf16, "Fused SwiGLU aligned Q8_0 MMVQ / INT8 TC (M=1..16)");
    m.def("q8_0_dequant_bf16", &q8_0_dequant_bf16, "Aligned Q8_0 vectorized dequant -> BF16");
    m.def("q8_0_embedding_bf16", &q8_0_embedding_bf16, "Aligned Q8_0 direct row embedding lookup -> BF16");
    m.def("quantize_q4_0_from_q8_0_aligned", &quantize_q4_0_from_q8_0_aligned, "Quantize GGUF Q8_0 -> 16B-aligned Q4_0");
    m.def("quantize_q8_32_q4_bf16", &quantize_q8_32_q4_bf16, "Unified Q8_32 activation quantizer with Q4_0 bias sum (M=1..16)");
    m.def("quantize_q8_32_q4_3x_bf16", &quantize_q8_32_q4_3x_bf16, "Fused 1-launch 3x Q8_32 activation quantizer for Q/K/V (M=1..16)");
    m.def("q4_0_mmvq_bf16", &q4_0_mmvq_bf16, "Aligned Q4_0 MMVQ / INT8 TC (M=1..16) -> BF16");
    m.def("q4_0_mmvq_3out_bf16", &q4_0_mmvq_3out_bf16, "Fused 3-output persistent Q4_0 INT8 TC for Q/K/V (M=3..8) -> BF16");
    m.def("q4_0_mmvq_softcap_fp32", &q4_0_mmvq_softcap_fp32, "Aligned Q4_0 MMVQ / INT8 TC + FP32 tanh softcap (M=1..16)");
    m.def("q4_0_folded_head_add_softcap_fp32", &q4_0_folded_head_add_softcap_fp32, "Fused DSpark Markov Q4_0 K=256 matvec + bias + base_logits + FP32 softcap (optional d_keep)",
          py::arg("qs"), py::arg("scales"), py::arg("latent"), py::arg("bias"),
          py::arg("base_logits"), py::arg("out_fp32"), py::arg("softcap"),
          py::arg("d_keep") = c10::nullopt);
    m.def("q4_0_folded_head_top64_fp32", &q4_0_folded_head_top64_fp32, "Fused DSpark Markov Q4_0 K=256 matvec + softcap + L2-hot exact top-64 shortlist (optional d_keep)",
          py::arg("qs"), py::arg("scales"), py::arg("latent"), py::arg("bias"),
          py::arg("base_logits"), py::arg("out_fp32"), py::arg("scratch_i32"),
          py::arg("cand_keys"), py::arg("cand_vals"), py::arg("out_scores"),
          py::arg("out_ids"), py::arg("softcap"),
          py::arg("d_keep") = c10::nullopt);
    m.def("q4_0_mmvq_swiglu_packed_bf16", &q4_0_mmvq_swiglu_packed_bf16, "Fused SwiGLU aligned Q4_0 MMVQ / INT8 TC (M=1..16)");
    m.def("q4_0_tc_gemm_bf16", &q4_0_tc_gemm_bf16, "Native SM87 INT8 TC Q4_0 x Q8_32 GEMM -> BF16");
    m.def("q4_0_hmma_bf16", &q4_0_hmma_bf16, "Native SM87 BF16 HMMA Q4_0 GEMM -> BF16 (v3.5 shape-adaptive m1/m2, optional d_active_m)",
          py::arg("qs"), py::arg("scales"), py::arg("x"), py::arg("out"),
          py::arg("bias"), py::arg("K"), py::arg("d_active_m") = c10::nullopt);
    m.def("q4_0_dequant_bf16", &q4_0_dequant_bf16, "Aligned Q4_0 vectorized dequant -> BF16");
    m.def("q4_0_embedding_bf16", &q4_0_embedding_bf16, "Aligned Q4_0 direct row embedding lookup -> BF16");
    m.def("q4_0_gpu_cache_lookup", &q4_0_gpu_cache_lookup, "4-way set-associative GPU Q4_0 embedding cache lookup");
    m.def("q4_0_hybrid_embed_dequant_bf16", &q4_0_hybrid_embed_dequant_bf16, "Hybrid GPU-cache / disk-staged Q4_0 embedding dequant -> BF16");
    m.def("q4_0_gpu_cache_insert", &q4_0_gpu_cache_insert, "Race-free 4-way set-associative GPU Q4_0 embedding cache insert");
    m.def("fused_dflash_context_kv_write_packed_fp8", &fused_dflash_context_kv_write_packed_fp8, "Fused DFlash2 context K/V norm+YaRN RoPE+packed FP8 write");
    m.def("fused_dflash_qkv_norm_rope_bf16", &fused_dflash_qkv_norm_rope_bf16, "Fused DFlash2 Q/K/V split + norm + YaRN RoPE");
    m.def("fused_dflash_block_attn_merge_bf16", &fused_dflash_block_attn_merge_bf16, "Fused DFlash2 ephemeral block self-attention + context LSE merge");
}

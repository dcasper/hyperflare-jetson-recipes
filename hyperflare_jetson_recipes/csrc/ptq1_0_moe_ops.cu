// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// SM87 Native Packed PTQ1_0 (28 B / 128 weights, 1.75 bpp) Top-K MoE kernels.
//
// Design properties:
//   - Zero PTQ2 expansion: expert weights remain natively packed block_ptq1_0
//     (qs[24], qh[2], __half d = 28 bytes per 128 ternary weights {-d, 0, +d}).
//   - Arbitrary K % 128 == 0 (no K % 512 == 0 restriction): directly handles
//     Inkling-2-Mini H=2304 (bpr=18) and I=1152 (bpr=9) without weight padding.
//   - Optional zero-overhead warp-level FWHT-128 rotation fused into Q8_128
//     activation quantization (1/sqrt(128) folded into the block float2 scale).
//   - Native Inkling-2 row-interleaved w13 layout (row 2*r = gate, 2*r+1 = up)
//     and exact FP32 softcapped SwiGLU:
//       gate_cap * tanh(g / gate_cap) * sigmoid(g) * up_cap * tanh(u / up_cap)
//     (falls back to standard SiLU(g) * u when gate_cap <= 0).
//   - 100% CUDA-graph capture safe across decode (M=1..8) and grouped-MoE
//     INT8 Tensor Core prefill (M>8): zero host sync, fixed grid bounds.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int QK_PTQ1_0 = 128;
constexpr int WARP_SIZE = 32;
constexpr float INV_SQRT_128 = 0.08838834764831845f; // 1 / sqrt(128)

struct block_ptq1_0 {
    uint8_t qs[24];
    uint8_t qh[2];
    __half d;
};
static_assert(sizeof(block_ptq1_0) == 28, "block_ptq1_0 must be 28 bytes");

// ---------------------------------------------------------------------------
// Low-level SM87 primitives
// ---------------------------------------------------------------------------
__device__ __forceinline__ int dp4a_us(const uint32_t a, const int b, int c) {
    int res;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int & c0, int & c1, int & c2, int & c3,
    const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
    const uint32_t b0, const uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t ld_cs_u32(const void * ptr, int word_idx) {
    uint32_t v;
    const uint32_t * p = reinterpret_cast<const uint32_t *>(ptr) + word_idx;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void cp_async_ca_4(void * smem_ptr, const void * gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint32_t *>(smem_ptr) = *reinterpret_cast<const uint32_t *>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_cg_16(void * smem_ptr, const void * gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4 *>(smem_ptr) = *reinterpret_cast<const uint4 *>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
#endif
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFF, val, offset, WARP_SIZE));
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

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, offset, WARP_SIZE);
    }
    return val;
}

// Inline-PTX single-instruction IADD3 (3*v = v + v + v) on SM87 INT32 ALU pipe:
// prevents ptxas from strength-reducing mul3_iadd3(v) back into FMA-pipe IMAD.
__device__ __forceinline__ uint32_t mul3_iadd3(const uint32_t v) {
    uint32_t w;
    asm("{\n\t"
        ".reg .u32 t;\n\t"
        "add.u32 t, %1, %1;\n\t"
        "add.u32 %0, t, %1;\n\t"
        "}" : "=r"(w) : "r"(v));
    return w;
}

// Stock shift-add trit extraction (kept untouched for tc128_gemm Tensor Core prefill scheduling).
__device__ __forceinline__ uint32_t ptq1_0_trit_step(uint32_t & vlo, uint32_t & vhi) {
    const uint32_t wlo = vlo + (vlo << 1);
    const uint32_t whi = vhi + (vhi << 1);
    vlo = wlo & 0x00FF00FFu;
    vhi = whi & 0x00FF00FFu;
    return __byte_perm(wlo, whi, 0x7531);
}

__device__ __forceinline__ uint32_t ptq1_0_trit_last(const uint32_t vlo, const uint32_t vhi) {
    const uint32_t wlo = vlo + (vlo << 1);
    const uint32_t whi = vhi + (vhi << 1);
    return __byte_perm(wlo, whi, 0x7531);
}

// ALU-pipe IADD3 base-3 trit extraction (zero IMAD contention with IDP.4A in dp4a decode!).
__device__ __forceinline__ uint32_t ptq1_0_trit_step_iadd3(uint32_t & vlo, uint32_t & vhi) {
    const uint32_t wlo = mul3_iadd3(vlo);
    const uint32_t whi = mul3_iadd3(vhi);
    vlo = wlo & 0x00FF00FFu;
    vhi = whi & 0x00FF00FFu;
    return __byte_perm(wlo, whi, 0x7531);
}

__device__ __forceinline__ uint32_t ptq1_0_trit_last_iadd3(const uint32_t vlo, const uint32_t vhi) {
    const uint32_t wlo = mul3_iadd3(vlo);
    const uint32_t whi = mul3_iadd3(vhi);
    return __byte_perm(wlo, whi, 0x7531);
}

// Exact Inkling-2 softcapped SwiGLU in FP32 (standard SiLU*up when gate_cap <= 0).
__device__ __forceinline__ float eval_swiglu(
    const float gate, const float up, const float gate_cap, const float up_cap
) {
    const float sig = 1.0f / (1.0f + __expf(-gate));
    if (gate_cap > 0.0f) {
        const float g_cap = gate_cap * tanhf(gate / gate_cap);
        const float u_cap = (up_cap > 0.0f) ? (up_cap * tanhf(up / up_cap)) : up;
        return g_cap * sig * u_cap;
    }
    return (gate * sig) * up;
}

// In-register 1-warp unscaled Walsh-Hadamard Transform on 128 elements:
//   lane holds x0=elem[lane], x1=elem[32+lane], x2=elem[64+lane], x3=elem[96+lane].
// Callers fold 1/sqrt(128) either into the output or into the Q8_128 block scale.
__device__ __forceinline__ void fwht_128_warp_inplace(
    float & x0, float & x1, float & x2, float & x3, const int lane
) {
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        const bool hi = (lane & h) != 0;
        const float o0 = __shfl_xor_sync(0xFFFFFFFF, x0, h, WARP_SIZE);
        const float o1 = __shfl_xor_sync(0xFFFFFFFF, x1, h, WARP_SIZE);
        const float o2 = __shfl_xor_sync(0xFFFFFFFF, x2, h, WARP_SIZE);
        const float o3 = __shfl_xor_sync(0xFFFFFFFF, x3, h, WARP_SIZE);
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

// ---------------------------------------------------------------------------
// 1. Standalone FWHT-128 & Exact PTQ1_0 Pack / Dequant Utilities
// ---------------------------------------------------------------------------
template <bool HAS_SIGNS, bool INVERSE>
__launch_bounds__(128, 8)
__global__ void fwht_128_bf16_kernel(
    const __nv_bfloat16 * __restrict__ src,
    __nv_bfloat16 * __restrict__ dst,
    const float * __restrict__ signs,
    const int64_t n_rows,
    const int bpr
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t idx = (int64_t)blockIdx.x * 4 + warp;
    const int64_t total_blks = n_rows * bpr;
    if (idx >= total_blks) return;

    const int kb = (int)(idx % bpr);
    const __nv_bfloat16 * sptr = src + idx * QK_PTQ1_0;
    __nv_bfloat16 * dptr = dst + idx * QK_PTQ1_0;
    const float * sgn = HAS_SIGNS ? (signs + kb * QK_PTQ1_0) : nullptr;

    float x0 = __bfloat162float(sptr[  0 + lane]);
    float x1 = __bfloat162float(sptr[ 32 + lane]);
    float x2 = __bfloat162float(sptr[ 64 + lane]);
    float x3 = __bfloat162float(sptr[ 96 + lane]);

    if constexpr (HAS_SIGNS && !INVERSE) {
        x0 *= sgn[  0 + lane];
        x1 *= sgn[ 32 + lane];
        x2 *= sgn[ 64 + lane];
        x3 *= sgn[ 96 + lane];
    }
    fwht_128_warp_inplace(x0, x1, x2, x3, lane);
    x0 *= INV_SQRT_128;
    x1 *= INV_SQRT_128;
    x2 *= INV_SQRT_128;
    x3 *= INV_SQRT_128;
    if constexpr (HAS_SIGNS && INVERSE) {
        x0 *= sgn[  0 + lane];
        x1 *= sgn[ 32 + lane];
        x2 *= sgn[ 64 + lane];
        x3 *= sgn[ 96 + lane];
    }
    dptr[  0 + lane] = __float2bfloat16(x0);
    dptr[ 32 + lane] = __float2bfloat16(x1);
    dptr[ 64 + lane] = __float2bfloat16(x2);
    dptr[ 96 + lane] = __float2bfloat16(x3);
}

// Pack exact int8 trits in {-1, 0, +1} and fp16 scales into block_ptq1_0.
// 1 warp packs 1 block_ptq1_0 (lanes 0..15 -> qs[0..15], 16..23 -> qs[16..23],
// lanes 24..25 -> qh[0..1], lane 26 -> d).
__launch_bounds__(128, 8)
__global__ void pack_ptq1_0_from_trits_kernel(
    const int8_t * __restrict__ trits,
    const __half * __restrict__ scales,
    block_ptq1_0 * __restrict__ out,
    const int64_t nb
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = (int64_t)blockIdx.x * 4 + warp;
    if (ib >= nb) return;

    const int8_t * t = trits + ib * QK_PTQ1_0;
    block_ptq1_0 * dst = out + ib;

    if (lane < 16) {
        const int j = lane;
        const int s = ((int)t[j +  0] + 1) * 81
                    + ((int)t[j + 16] + 1) * 27
                    + ((int)t[j + 32] + 1) * 9
                    + ((int)t[j + 48] + 1) * 3
                    + ((int)t[j + 64] + 1);
        dst->qs[j] = (uint8_t)((s * 256 + 242) / 243);
    } else if (lane < 24) {
        const int j = lane - 16;
        const int s = ((int)t[80 + j] + 1) * 81
                    + ((int)t[88 + j] + 1) * 27
                    + ((int)t[96 + j] + 1) * 9
                    + ((int)t[104 + j] + 1) * 3
                    + ((int)t[112 + j] + 1);
        dst->qs[16 + j] = (uint8_t)((s * 256 + 242) / 243);
    } else if (lane < 26) {
        const int j = lane - 24;
        const int s = ((int)t[120 + j] + 1) * 27
                    + ((int)t[122 + j] + 1) * 9
                    + ((int)t[124 + j] + 1) * 3
                    + ((int)t[126 + j] + 1);
        dst->qh[j] = (uint8_t)((s * 256 + 80) / 81);
    } else if (lane == 26) {
        dst->d = scales[ib];
    }
}

// Quantize BF16 rows -> block_ptq1_0 with optional FWHT-128 rotation and
// 3-iteration MSE-optimal ternary scale per 128-element block.
template <bool USE_FWHT, bool HAS_SIGNS>
__launch_bounds__(128, 4)
__global__ void quantize_pack_ptq1_0_bf16_kernel(
    const __nv_bfloat16 * __restrict__ src,
    const float * __restrict__ signs,
    block_ptq1_0 * __restrict__ out,
    const int64_t n_rows,
    const int bpr
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = (int64_t)blockIdx.x * 4 + warp;
    if (ib >= n_rows * bpr) return;

    __shared__ int8_t sm_trits[4][QK_PTQ1_0];

    const int kb = (int)(ib % bpr);
    const __nv_bfloat16 * sptr = src + ib * QK_PTQ1_0;
    float x0 = __bfloat162float(sptr[  0 + lane]);
    float x1 = __bfloat162float(sptr[ 32 + lane]);
    float x2 = __bfloat162float(sptr[ 64 + lane]);
    float x3 = __bfloat162float(sptr[ 96 + lane]);

    if constexpr (USE_FWHT) {
        if constexpr (HAS_SIGNS) {
            const float * sgn = signs + kb * QK_PTQ1_0;
            x0 *= sgn[  0 + lane];
            x1 *= sgn[ 32 + lane];
            x2 *= sgn[ 64 + lane];
            x3 *= sgn[ 96 + lane];
        }
        fwht_128_warp_inplace(x0, x1, x2, x3, lane);
        x0 *= INV_SQRT_128;
        x1 *= INV_SQRT_128;
        x2 *= INV_SQRT_128;
        x3 *= INV_SQRT_128;
    }

    const float ax0 = fabsf(x0), ax1 = fabsf(x1), ax2 = fabsf(x2), ax3 = fabsf(x3);
    float d = warp_reduce_sum_f32(ax0 + ax1 + ax2 + ax3) * (1.0f / 128.0f);
    // 3 fixed-point iterations for L2-optimal symmetric ternary scale.
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const float thr = 0.5f * d;
        float num = (ax0 > thr ? ax0 : 0.0f) + (ax1 > thr ? ax1 : 0.0f)
                  + (ax2 > thr ? ax2 : 0.0f) + (ax3 > thr ? ax3 : 0.0f);
        int cnt = (ax0 > thr) + (ax1 > thr) + (ax2 > thr) + (ax3 > thr);
        num = warp_reduce_sum_f32(num);
        cnt = warp_reduce_sum_i32(cnt);
        if (cnt > 0) d = num / (float)cnt;
    }
    const __half d_h = __float2half(d);
    const float d_q = __half2float(d_h);
    const float thr = 0.5f * d_q;
    auto to_trit = [&](float v) -> int8_t {
        if (d_q == 0.0f) return 0;
        if (v > thr) return 1;
        if (v < -thr) return -1;
        return 0;
    };
    int8_t * t = sm_trits[warp];
    t[  0 + lane] = to_trit(x0);
    t[ 32 + lane] = to_trit(x1);
    t[ 64 + lane] = to_trit(x2);
    t[ 96 + lane] = to_trit(x3);
    __syncwarp();

    block_ptq1_0 * dst = out + ib;
    if (lane < 16) {
        const int j = lane;
        const int s = ((int)t[j +  0] + 1) * 81
                    + ((int)t[j + 16] + 1) * 27
                    + ((int)t[j + 32] + 1) * 9
                    + ((int)t[j + 48] + 1) * 3
                    + ((int)t[j + 64] + 1);
        dst->qs[j] = (uint8_t)((s * 256 + 242) / 243);
    } else if (lane < 24) {
        const int j = lane - 16;
        const int s = ((int)t[80 + j] + 1) * 81
                    + ((int)t[88 + j] + 1) * 27
                    + ((int)t[96 + j] + 1) * 9
                    + ((int)t[104 + j] + 1) * 3
                    + ((int)t[112 + j] + 1);
        dst->qs[16 + j] = (uint8_t)((s * 256 + 242) / 243);
    } else if (lane < 26) {
        const int j = lane - 24;
        const int s = ((int)t[120 + j] + 1) * 27
                    + ((int)t[122 + j] + 1) * 9
                    + ((int)t[124 + j] + 1) * 3
                    + ((int)t[126 + j] + 1);
        dst->qh[j] = (uint8_t)((s * 256 + 80) / 81);
    } else if (lane == 26) {
        dst->d = d_h;
    }
}

__device__ __forceinline__ void dequantize_ptq1_0_qs4(
    uint32_t packed, const __nv_bfloat16 (&lut)[3], __nv_bfloat16 * y, int base, int stride
) {
    uint32_t v_lo = __byte_perm(packed, 0, 0x4140);
    uint32_t v_hi = __byte_perm(packed, 0, 0x4342);
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        const uint32_t w_lo = v_lo + (v_lo << 1);
        const uint32_t w_hi = v_hi + (v_hi << 1);
        v_lo = w_lo & 0x00FF00FFu;
        v_hi = w_hi & 0x00FF00FFu;
        const uint32_t q = __byte_perm(w_lo, w_hi, 0x7531);
        y[base + t * stride + 0] = lut[(q      ) & 3u];
        y[base + t * stride + 1] = lut[(q >>  8) & 3u];
        y[base + t * stride + 2] = lut[(q >> 16) & 3u];
        y[base + t * stride + 3] = lut[(q >> 24) & 3u];
    }
}

__global__ void dequantize_ptq1_0_bf16_kernel(
    const block_ptq1_0 * __restrict__ x,
    __nv_bfloat16 * __restrict__ y,
    const int64_t nb
) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int T_PER_BLK = 8;
    constexpr int Q_PER_CTA = BLOCK_SIZE / T_PER_BLK;
    __shared__ __align__(16) __nv_bfloat16 smem[Q_PER_CTA * QK_PTQ1_0];

    const int64_t ib0 = (int64_t)blockIdx.x * Q_PER_CTA;
    const int64_t ib = ib0 + threadIdx.x / T_PER_BLK;
    const int lane = threadIdx.x % T_PER_BLK;
    const bool valid = ib < nb;

    const block_ptq1_0 * bq = valid ? x + ib : x;
    float d = (valid && lane == 7) ? __half2float(bq->d) : 0.0f;
    d = __shfl_sync(__activemask(), d, 7, T_PER_BLK);

    const __nv_bfloat16 lut[3] = {
        __float2bfloat16(-d),
        __float2bfloat16(0.0f),
        __float2bfloat16(d),
    };

    __nv_bfloat16 * out = smem + (threadIdx.x / T_PER_BLK) * QK_PTQ1_0;
    if (valid && lane < 4) {
        const uint32_t packed = __ldg(reinterpret_cast<const uint32_t *>(bq->qs) + lane);
        dequantize_ptq1_0_qs4(packed, lut, out, 4 * lane, 16);
    } else if (valid && lane < 6) {
        const int g = lane - 4;
        const uint32_t packed = __ldg(reinterpret_cast<const uint32_t *>(bq->qs + 16) + g);
        dequantize_ptq1_0_qs4(packed, lut, out, 80 + 4 * g, 8);
    } else if (valid && lane == 6) {
        uint32_t v = (uint32_t)bq->qh[0] | ((uint32_t)bq->qh[1] << 16);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t w = mul3_iadd3(v);
            v = w & 0x00FF00FFu;
            out[120 + 2 * t + 0] = lut[(w >> 8) & 3u];
            out[120 + 2 * t + 1] = lut[(w >> 24) & 3u];
        }
    }
    __syncthreads();

    const int nblocks = (nb - ib0 < Q_PER_CTA) ? (int)(nb - ib0) : Q_PER_CTA;
    const int nvec = nblocks * (QK_PTQ1_0 >> 3);
    uint4 * y4 = reinterpret_cast<uint4 *>(y + ib0 * QK_PTQ1_0);
    const uint4 * s4 = reinterpret_cast<const uint4 *>(smem);
    for (int i = threadIdx.x; i < nvec; i += BLOCK_SIZE) {
        y4[i] = s4[i];
    }
}

// ---------------------------------------------------------------------------
// 2. Q8_128 Activation Quantization (+ Optional Fused Warp FWHT-128)
// ---------------------------------------------------------------------------
// Decode layout (per-row contiguous planes for L1 broadcast across top-k slots):
//   planes: int4  [num_rows][bpr][8]        (offset 0)
//   db:     float2[num_rows][bpr]           (offset num_rows * bpr * 128)
//
// Prefill TC layout (block-major for coalesced mma.m16n8k32 gather/load):
//   tc:     uint4 [bpr][num_rows][8]        (offset 0)
//   db:     float2[bpr][num_rows]           (offset bpr * num_rows * 128)
template <bool TC_LAYOUT, bool USE_FWHT>
__device__ __forceinline__ void quantize_store_q8_128_moe_warp(
    float x0, float x1, float x2, float x3,
    uint8_t * __restrict__ vy,
    const int bpr,
    const int kb,
    const int num_rows,
    const int row,
    const int lane
) {
    if constexpr (USE_FWHT) {
        fwht_128_warp_inplace(x0, x1, x2, x3, lane);
    }
    float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    amax = warp_reduce_max(amax);
    const float scale_mul = USE_FWHT ? (INV_SQRT_128 / 127.0f) : (1.0f / 127.0f);
    const float d = amax * scale_mul;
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

    const int64_t total_blks = (int64_t)num_rows * bpr;
    if constexpr (TC_LAYOUT) {
        const uint32_t o0 = __shfl_xor_sync(0xFFFFFFFF, w0, 16);
        const uint32_t o1 = __shfl_xor_sync(0xFFFFFFFF, w1, 16);
        const uint32_t o2 = __shfl_xor_sync(0xFFFFFFFF, w2, 16);
        const uint32_t o3 = __shfl_xor_sync(0xFFFFFFFF, w3, 16);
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

template <bool TC_LAYOUT, bool USE_FWHT, bool HAS_SIGNS>
__launch_bounds__(128, 8)
__global__ void quantize_q8_128_moe_kernel(
    const __nv_bfloat16 * __restrict__ x,
    const float * __restrict__ signs,
    uint8_t * __restrict__ vy,
    const int bpr,
    const int num_rows,
    const int32_t * __restrict__ d_active_m = nullptr,
    const int row_mult = 1
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kb = blockIdx.x * 4 + warp;
    const int row = blockIdx.y;
    if (kb >= bpr || row >= num_rows) return;
    if (d_active_m != nullptr) {
        const int lim = max(0, d_active_m[0]) * row_mult;
        if (row >= lim) return;
    }

    const __nv_bfloat16 * x_blk = x + ((int64_t)row * bpr + kb) * QK_PTQ1_0;
    float x0 = __bfloat162float(x_blk[  0 + lane]);
    float x1 = __bfloat162float(x_blk[ 32 + lane]);
    float x2 = __bfloat162float(x_blk[ 64 + lane]);
    float x3 = __bfloat162float(x_blk[ 96 + lane]);
    if constexpr (USE_FWHT && HAS_SIGNS) {
        const float * sgn = signs + kb * QK_PTQ1_0;
        x0 *= sgn[  0 + lane];
        x1 *= sgn[ 32 + lane];
        x2 *= sgn[ 64 + lane];
        x3 *= sgn[ 96 + lane];
    }
    quantize_store_q8_128_moe_warp<TC_LAYOUT, USE_FWHT>(x0, x1, x2, x3, vy, bpr, kb, num_rows, row, lane);
}

// ---------------------------------------------------------------------------
// 3. Decode Kernels (M = 1..8, zero-SMEM dp4a MMVQ, zero atomics)
// ---------------------------------------------------------------------------
// Helper: dot 1 block_ptq1_0 against 1 per-row Q8_128 block (8 contiguous int4 planes).
__device__ __forceinline__ float ptq1_0_decode_1blk_dot(
    const block_ptq1_0 * __restrict__ bq,
    const int4 * __restrict__ yp,
    const float2 db
) {
    int sumi = 0;
    uint32_t vlo[4], vhi[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t packed = ld_cs_u32(bq->qs, g);
        vlo[g] = __byte_perm(packed, 0, 0x4140);
        vhi[g] = __byte_perm(packed, 0, 0x4342);
    }
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        const int4 u = __ldg(yp + t);
        const uint32_t q0 = (t < 4) ? ptq1_0_trit_step_iadd3(vlo[0], vhi[0]) : ptq1_0_trit_last_iadd3(vlo[0], vhi[0]);
        const uint32_t q1 = (t < 4) ? ptq1_0_trit_step_iadd3(vlo[1], vhi[1]) : ptq1_0_trit_last_iadd3(vlo[1], vhi[1]);
        const uint32_t q2 = (t < 4) ? ptq1_0_trit_step_iadd3(vlo[2], vhi[2]) : ptq1_0_trit_last_iadd3(vlo[2], vhi[2]);
        const uint32_t q3 = (t < 4) ? ptq1_0_trit_step_iadd3(vlo[3], vhi[3]) : ptq1_0_trit_last_iadd3(vlo[3], vhi[3]);
        sumi = dp4a_us(q0, u.x, sumi);
        sumi = dp4a_us(q1, u.y, sumi);
        sumi = dp4a_us(q2, u.z, sumi);
        sumi = dp4a_us(q3, u.w, sumi);
    }

    uint32_t vlo2[2], vhi2[2];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const uint32_t packed = ld_cs_u32(bq->qs + 16, g);
        vlo2[g] = __byte_perm(packed, 0, 0x4140);
        vhi2[g] = __byte_perm(packed, 0, 0x4342);
    }
#pragma unroll
    for (int p = 5; p <= 6; ++p) {
        const int4 u = __ldg(yp + p);
        const uint32_t q0 = ptq1_0_trit_step_iadd3(vlo2[0], vhi2[0]);
        const uint32_t q1 = ptq1_0_trit_step_iadd3(vlo2[1], vhi2[1]);
        const uint32_t q2 = ptq1_0_trit_step_iadd3(vlo2[0], vhi2[0]);
        const uint32_t q3 = ptq1_0_trit_step_iadd3(vlo2[1], vhi2[1]);
        sumi = dp4a_us(q0, u.x, sumi);
        sumi = dp4a_us(q1, u.y, sumi);
        sumi = dp4a_us(q2, u.z, sumi);
        sumi = dp4a_us(q3, u.w, sumi);
    }

    const int4 u7 = __ldg(yp + 7);
    const uint32_t q0 = ptq1_0_trit_last_iadd3(vlo2[0], vhi2[0]);
    const uint32_t q1 = ptq1_0_trit_last_iadd3(vlo2[1], vhi2[1]);
    const uint32_t w6 = ld_cs_u32(bq, 6);
    const float d_w = __half2float(__ushort_as_half((unsigned short)(w6 >> 16)));
    uint32_t v = __byte_perm(w6, 0, 0x4140);
    const uint32_t w0 = mul3_iadd3(v); v = w0 & 0x00FF00FFu;
    const uint32_t w1 = mul3_iadd3(v); v = w1 & 0x00FF00FFu;
    const uint32_t q2 = __byte_perm(w0, w1, 0x7531);
    const uint32_t w2 = mul3_iadd3(v); v = w2 & 0x00FF00FFu;
    const uint32_t w3 = mul3_iadd3(v);
    const uint32_t q3 = __byte_perm(w2, w3, 0x7531);
    sumi = dp4a_us(q0, u7.x, sumi);
    sumi = dp4a_us(q1, u7.y, sumi);
    sumi = dp4a_us(q2, u7.z, sumi);
    sumi = dp4a_us(q3, u7.w, sumi);
    return d_w * __fmaf_rn(db.x, (float)sumi, db.y);
}

// Helper: dot 2 rows (gate + up, or 2 adjacent w2 rows) simultaneously against the same Q8_128 block.
// USE_LDG=true uses __ldg (L1-cached, preserves 32B sectors across consecutive kb iterations for small SUBW);
// USE_LDG=false uses ld.global.cs.u32 (streaming hint).
template <bool USE_LDG = false>
__device__ __forceinline__ void ptq1_0_decode_1blk_dot2(
    const block_ptq1_0 * __restrict__ bq_gate,
    const block_ptq1_0 * __restrict__ bq_up,
    const int4 * __restrict__ yp,
    const float2 db,
    float & sum_gate,
    float & sum_up
) {
    auto load_w = [](const void * ptr, int word_idx) -> uint32_t {
        if constexpr (USE_LDG) {
            return __ldg(reinterpret_cast<const uint32_t *>(ptr) + word_idx);
        } else {
            return ld_cs_u32(ptr, word_idx);
        }
    };
    const block_ptq1_0 * bq[2] = {bq_gate, bq_up};
    int sumi[2] = {0, 0};

    uint32_t vlo[2][4], vhi[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t packed = load_w(bq[i]->qs, g);
            vlo[i][g] = __byte_perm(packed, 0, 0x4140);
            vhi[i][g] = __byte_perm(packed, 0, 0x4342);
        }
    }
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        const int4 u = __ldg(yp + t);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t q0 = (t < 4) ? ptq1_0_trit_step_iadd3(vlo[i][0], vhi[i][0]) : ptq1_0_trit_last_iadd3(vlo[i][0], vhi[i][0]);
            const uint32_t q1 = (t < 4) ? ptq1_0_trit_step_iadd3(vlo[i][1], vhi[i][1]) : ptq1_0_trit_last_iadd3(vlo[i][1], vhi[i][1]);
            const uint32_t q2 = (t < 4) ? ptq1_0_trit_step_iadd3(vlo[i][2], vhi[i][2]) : ptq1_0_trit_last_iadd3(vlo[i][2], vhi[i][2]);
            const uint32_t q3 = (t < 4) ? ptq1_0_trit_step_iadd3(vlo[i][3], vhi[i][3]) : ptq1_0_trit_last_iadd3(vlo[i][3], vhi[i][3]);
            sumi[i] = dp4a_us(q0, u.x, sumi[i]);
            sumi[i] = dp4a_us(q1, u.y, sumi[i]);
            sumi[i] = dp4a_us(q2, u.z, sumi[i]);
            sumi[i] = dp4a_us(q3, u.w, sumi[i]);
        }
    }

    uint32_t vlo2[2][2], vhi2[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t packed = load_w(bq[i]->qs + 16, g);
            vlo2[i][g] = __byte_perm(packed, 0, 0x4140);
            vhi2[i][g] = __byte_perm(packed, 0, 0x4342);
        }
    }
#pragma unroll
    for (int p = 5; p <= 6; ++p) {
        const int4 u = __ldg(yp + p);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t q0 = ptq1_0_trit_step_iadd3(vlo2[i][0], vhi2[i][0]);
            const uint32_t q1 = ptq1_0_trit_step_iadd3(vlo2[i][1], vhi2[i][1]);
            const uint32_t q2 = ptq1_0_trit_step_iadd3(vlo2[i][0], vhi2[i][0]);
            const uint32_t q3 = ptq1_0_trit_step_iadd3(vlo2[i][1], vhi2[i][1]);
            sumi[i] = dp4a_us(q0, u.x, sumi[i]);
            sumi[i] = dp4a_us(q1, u.y, sumi[i]);
            sumi[i] = dp4a_us(q2, u.z, sumi[i]);
            sumi[i] = dp4a_us(q3, u.w, sumi[i]);
        }
    }

    const int4 u7 = __ldg(yp + 7);
    float d_row[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t q0 = ptq1_0_trit_last_iadd3(vlo2[i][0], vhi2[i][0]);
        const uint32_t q1 = ptq1_0_trit_last_iadd3(vlo2[i][1], vhi2[i][1]);
        const uint32_t w6 = load_w(bq[i], 6);
        d_row[i] = __half2float(__ushort_as_half((unsigned short)(w6 >> 16)));
        uint32_t v = __byte_perm(w6, 0, 0x4140);
        const uint32_t w0 = mul3_iadd3(v); v = w0 & 0x00FF00FFu;
        const uint32_t w1 = mul3_iadd3(v); v = w1 & 0x00FF00FFu;
        const uint32_t q2 = __byte_perm(w0, w1, 0x7531);
        const uint32_t w2 = mul3_iadd3(v); v = w2 & 0x00FF00FFu;
        const uint32_t w3 = mul3_iadd3(v);
        const uint32_t q3 = __byte_perm(w2, w3, 0x7531);
        sumi[i] = dp4a_us(q0, u7.x, sumi[i]);
        sumi[i] = dp4a_us(q1, u7.y, sumi[i]);
        sumi[i] = dp4a_us(q2, u7.z, sumi[i]);
        sumi[i] = dp4a_us(q3, u7.w, sumi[i]);
    }
    sum_gate = __fmaf_rn(d_row[0], __fmaf_rn(db.x, (float)sumi[0], db.y), sum_gate);
    sum_up   = __fmaf_rn(d_row[1], __fmaf_rn(db.x, (float)sumi[1], db.y), sum_up);
}

// Zero-spill, compile-time-unrolled N-token (N in {1, 2, 4}) 1-block (2-row) PTQ1_0 dp4a helper.
// Unpacks each 28-byte block_ptq1_0 ONCE and applies dp4a_us across N L1-cached Q8_128 token vectors.
template <int N, bool USE_LDG = false>
__device__ __forceinline__ void ptq1_0_decode_1blk_dot2_n(
    const block_ptq1_0 * __restrict__ bq_gate,
    const block_ptq1_0 * __restrict__ bq_up,
    const int4 * __restrict__ q8_base,
    const float2 * __restrict__ db_base,
    const int (&rkb)[N],
    float (&sg)[N],
    float (&su)[N]
) {
    auto load_w = [](const void * ptr, int word_idx) -> uint32_t {
        if constexpr (USE_LDG) {
            return __ldg(reinterpret_cast<const uint32_t *>(ptr) + word_idx);
        } else {
            return ld_cs_u32(ptr, word_idx);
        }
    };
    const block_ptq1_0 * bq[2] = {bq_gate, bq_up};
    int sumi_g[N], sumi_u[N];
#pragma unroll
    for (int j = 0; j < N; ++j) { sumi_g[j] = 0; sumi_u[j] = 0; }

    uint32_t vlo[2][4], vhi[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t packed = load_w(bq[i]->qs, g);
            vlo[i][g] = __byte_perm(packed, 0, 0x4140);
            vhi[i][g] = __byte_perm(packed, 0, 0x4342);
        }
    }
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        const uint32_t qg0 = (t < 4) ? ptq1_0_trit_step_iadd3(vlo[0][0], vhi[0][0]) : ptq1_0_trit_last_iadd3(vlo[0][0], vhi[0][0]);
        const uint32_t qg1 = (t < 4) ? ptq1_0_trit_step_iadd3(vlo[0][1], vhi[0][1]) : ptq1_0_trit_last_iadd3(vlo[0][1], vhi[0][1]);
        const uint32_t qg2 = (t < 4) ? ptq1_0_trit_step_iadd3(vlo[0][2], vhi[0][2]) : ptq1_0_trit_last_iadd3(vlo[0][2], vhi[0][2]);
        const uint32_t qg3 = (t < 4) ? ptq1_0_trit_step_iadd3(vlo[0][3], vhi[0][3]) : ptq1_0_trit_last_iadd3(vlo[0][3], vhi[0][3]);
        const uint32_t qu0 = (t < 4) ? ptq1_0_trit_step_iadd3(vlo[1][0], vhi[1][0]) : ptq1_0_trit_last_iadd3(vlo[1][0], vhi[1][0]);
        const uint32_t qu1 = (t < 4) ? ptq1_0_trit_step_iadd3(vlo[1][1], vhi[1][1]) : ptq1_0_trit_last_iadd3(vlo[1][1], vhi[1][1]);
        const uint32_t qu2 = (t < 4) ? ptq1_0_trit_step_iadd3(vlo[1][2], vhi[1][2]) : ptq1_0_trit_last_iadd3(vlo[1][2], vhi[1][2]);
        const uint32_t qu3 = (t < 4) ? ptq1_0_trit_step_iadd3(vlo[1][3], vhi[1][3]) : ptq1_0_trit_last_iadd3(vlo[1][3], vhi[1][3]);
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int4 u = __ldg(q8_base + rkb[j] * 8 + t);
            sumi_g[j] = dp4a_us(qg0, u.x, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg1, u.y, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg2, u.z, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg3, u.w, sumi_g[j]);
            sumi_u[j] = dp4a_us(qu0, u.x, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu1, u.y, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu2, u.z, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu3, u.w, sumi_u[j]);
        }
    }

    uint32_t vlo2[2][2], vhi2[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t packed = load_w(bq[i]->qs + 16, g);
            vlo2[i][g] = __byte_perm(packed, 0, 0x4140);
            vhi2[i][g] = __byte_perm(packed, 0, 0x4342);
        }
    }
#pragma unroll
    for (int p = 5; p <= 6; ++p) {
        const uint32_t qg0 = ptq1_0_trit_step_iadd3(vlo2[0][0], vhi2[0][0]);
        const uint32_t qg1 = ptq1_0_trit_step_iadd3(vlo2[0][1], vhi2[0][1]);
        const uint32_t qg2 = ptq1_0_trit_step_iadd3(vlo2[0][0], vhi2[0][0]);
        const uint32_t qg3 = ptq1_0_trit_step_iadd3(vlo2[0][1], vhi2[0][1]);
        const uint32_t qu0 = ptq1_0_trit_step_iadd3(vlo2[1][0], vhi2[1][0]);
        const uint32_t qu1 = ptq1_0_trit_step_iadd3(vlo2[1][1], vhi2[1][1]);
        const uint32_t qu2 = ptq1_0_trit_step_iadd3(vlo2[1][0], vhi2[1][0]);
        const uint32_t qu3 = ptq1_0_trit_step_iadd3(vlo2[1][1], vhi2[1][1]);
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int4 u = __ldg(q8_base + rkb[j] * 8 + p);
            sumi_g[j] = dp4a_us(qg0, u.x, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg1, u.y, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg2, u.z, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg3, u.w, sumi_g[j]);
            sumi_u[j] = dp4a_us(qu0, u.x, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu1, u.y, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu2, u.z, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu3, u.w, sumi_u[j]);
        }
    }

    uint32_t ql0[2], ql1[2], ql2[2], ql3[2];
    float d_row[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        ql0[i] = ptq1_0_trit_last_iadd3(vlo2[i][0], vhi2[i][0]);
        ql1[i] = ptq1_0_trit_last_iadd3(vlo2[i][1], vhi2[i][1]);
        const uint32_t w6 = load_w(bq[i], 6);
        d_row[i] = __half2float(__ushort_as_half((unsigned short)(w6 >> 16)));
        uint32_t v = __byte_perm(w6, 0, 0x4140);
        const uint32_t w0 = mul3_iadd3(v); v = w0 & 0x00FF00FFu;
        const uint32_t w1 = mul3_iadd3(v); v = w1 & 0x00FF00FFu;
        ql2[i] = __byte_perm(w0, w1, 0x7531);
        const uint32_t w2 = mul3_iadd3(v); v = w2 & 0x00FF00FFu;
        const uint32_t w3 = mul3_iadd3(v);
        ql3[i] = __byte_perm(w2, w3, 0x7531);
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int4 u7 = __ldg(q8_base + rkb[j] * 8 + 7);
        const float2 db = __ldg(db_base + rkb[j]);
        sumi_g[j] = dp4a_us(ql0[0], u7.x, sumi_g[j]);
        sumi_g[j] = dp4a_us(ql1[0], u7.y, sumi_g[j]);
        sumi_g[j] = dp4a_us(ql2[0], u7.z, sumi_g[j]);
        sumi_g[j] = dp4a_us(ql3[0], u7.w, sumi_g[j]);
        sumi_u[j] = dp4a_us(ql0[1], u7.x, sumi_u[j]);
        sumi_u[j] = dp4a_us(ql1[1], u7.y, sumi_u[j]);
        sumi_u[j] = dp4a_us(ql2[1], u7.z, sumi_u[j]);
        sumi_u[j] = dp4a_us(ql3[1], u7.w, sumi_u[j]);
        sg[j] = __fmaf_rn(d_row[0], __fmaf_rn(db.x, (float)sumi_g[j], db.y), sg[j]);
        su[j] = __fmaf_rn(d_row[1], __fmaf_rn(db.x, (float)sumi_u[j], db.y), su[j]);
    }
}

template <int N, int SUBW, bool USE_LDG>
__device__ __forceinline__ void moe_ptq1_0_w13_grouped_run_n(
    const block_ptq1_0 * __restrict__ bq_g,
    const int4 * __restrict__ q8_base,
    const float2 * __restrict__ db_base,
    const int32_t * __restrict__ sorted_slot_ids,
    __nv_bfloat16 * __restrict__ inter_out,
    const int start,
    const int slane,
    const int row,
    const int bpr_H,
    const int K_top,
    const int I,
    const float gate_cap,
    const float up_cap
) {
    int rkb[N];
    float sg[N], su[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int s = sorted_slot_ids[start + j];
        rkb[j] = (s / K_top) * bpr_H + slane;
        sg[j] = 0.0f;
        su[j] = 0.0f;
    }
    const block_ptq1_0 * bqp = bq_g;
#pragma unroll 1
    for (int kb = slane; kb < bpr_H; kb += SUBW) {
        ptq1_0_decode_1blk_dot2_n<N, USE_LDG>(bqp, bqp + bpr_H, q8_base, db_base, rkb, sg, su);
        bqp += SUBW;
#pragma unroll
        for (int j = 0; j < N; ++j) rkb[j] += SUBW;
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
#pragma unroll
        for (int off = SUBW >> 1; off > 0; off >>= 1) {
            sg[j] += __shfl_xor_sync(0xFFFFFFFF, sg[j], off, SUBW);
            su[j] += __shfl_xor_sync(0xFFFFFFFF, su[j], off, SUBW);
        }
        if (slane == 0) {
            const int s = sorted_slot_ids[start + j];
            inter_out[(int64_t)s * I + row] = __float2bfloat16(eval_swiglu(sg[j], su[j], gate_cap, up_cap));
        }
    }
}

// Zero-SMEM, zero-spill grouped-expert w13 + softcapped SwiGLU kernel (M = 2..8, MAX_N in {2, 4}).
template <int MAX_N, int BLK, int SUBW, int MIN_BLKS, bool USE_LDG = false>
__launch_bounds__(BLK, MIN_BLKS)
__global__ void moe_ptq1_0_w13_grouped_bf16_kernel(
    const block_ptq1_0 * __restrict__ w13_bank,     // [E, 2*I, bpr_H]
    const uint8_t * __restrict__ q8_in,             // [M, bpr_H] decode Q8_128
    const int32_t * __restrict__ sorted_slot_ids,   // [T]
    const int32_t * __restrict__ tile_expert,       // [max_tiles]
    const int32_t * __restrict__ tile_start,        // [max_tiles]
    const int32_t * __restrict__ tile_len,          // [max_tiles]
    __nv_bfloat16 * __restrict__ inter_out,         // [T, I]
    const int bpr_H,
    const int M,
    const int K_top,
    const int I,
    const float gate_cap,
    const float up_cap
) {
    const int tile_idx = blockIdx.y;
    const int e = tile_expert[tile_idx];
    if (e < 0) return;

    constexpr int SUBS = BLK / SUBW;
    const int sub = threadIdx.x / SUBW;
    const int slane = threadIdx.x & (SUBW - 1);
    const int row = blockIdx.x * SUBS + sub;
    if (row >= I) return;

    const int start = tile_start[tile_idx];
    const int len = tile_len[tile_idx];

    const int64_t expert_stride = (int64_t)(2 * I) * bpr_H;
    const block_ptq1_0 * bq_g = w13_bank + (int64_t)e * expert_stride + (int64_t)(2 * row) * bpr_H + slane;
    const int4 * q8_base = reinterpret_cast<const int4 *>(q8_in);
    const float2 * db_base = reinterpret_cast<const float2 *>(q8_in + (int64_t)M * bpr_H * 128);

    if (len == 1) {
        moe_ptq1_0_w13_grouped_run_n<1, SUBW, USE_LDG>(bq_g, q8_base, db_base, sorted_slot_ids, inter_out, start, slane, row, bpr_H, K_top, I, gate_cap, up_cap);
    } else if constexpr (MAX_N == 2) {
        moe_ptq1_0_w13_grouped_run_n<2, SUBW, USE_LDG>(bq_g, q8_base, db_base, sorted_slot_ids, inter_out, start, slane, row, bpr_H, K_top, I, gate_cap, up_cap);
    } else {
        if (len == 2)      moe_ptq1_0_w13_grouped_run_n<2, SUBW, USE_LDG>(bq_g, q8_base, db_base, sorted_slot_ids, inter_out, start, slane, row, bpr_H, K_top, I, gate_cap, up_cap);
        else if (len == 3) moe_ptq1_0_w13_grouped_run_n<3, SUBW, USE_LDG>(bq_g, q8_base, db_base, sorted_slot_ids, inter_out, start, slane, row, bpr_H, K_top, I, gate_cap, up_cap);
        else               moe_ptq1_0_w13_grouped_run_n<4, SUBW, USE_LDG>(bq_g, q8_base, db_base, sorted_slot_ids, inter_out, start, slane, row, bpr_H, K_top, I, gate_cap, up_cap);
    }
}

template <int N, int GROUPS_PER_CTA, int SUBW, bool USE_LDG>
__device__ __forceinline__ void moe_ptq1_0_w2_grouped_run_n(
    const block_ptq1_0 * __restrict__ bq0_init,
    const block_ptq1_0 * __restrict__ bq1_init,
    const int4 * __restrict__ q8_base,
    const float2 * __restrict__ db_base,
    const int32_t * __restrict__ sorted_slot_ids,
    __nv_bfloat16 * __restrict__ down_slot,
    float (&sm_acc0)[GROUPS_PER_CTA][SUBW],
    float (&sm_acc1)[GROUPS_PER_CTA][SUBW],
    const int start,
    const int g_loc,
    const int slane,
    const int row0,
    const int bpr_I,
    const int H
) {
    int rkb[N];
    float s0[N], s1[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int s = sorted_slot_ids[start + j];
        rkb[j] = s * bpr_I + slane;
        s0[j] = 0.0f;
        s1[j] = 0.0f;
    }
    if (row0 < H) {
        const block_ptq1_0 * bq0 = bq0_init;
        const block_ptq1_0 * bq1 = bq1_init;
#pragma unroll 1
        for (int kb = slane; kb < bpr_I; kb += SUBW) {
            ptq1_0_decode_1blk_dot2_n<N, USE_LDG>(bq0, bq1, q8_base, db_base, rkb, s0, s1);
            bq0 += SUBW;
            bq1 += SUBW;
#pragma unroll
            for (int j = 0; j < N; ++j) rkb[j] += SUBW;
        }
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
        sm_acc0[g_loc][slane] = s0[j];
        sm_acc1[g_loc][slane] = s1[j];
        __syncthreads();
        if (threadIdx.x < GROUPS_PER_CTA) {
            const int r0 = (blockIdx.x * GROUPS_PER_CTA + threadIdx.x) * 2;
            if (r0 < H) {
                float t0 = 0.0f, t1 = 0.0f;
#pragma unroll
                for (int s = 0; s < SUBW; ++s) {
                    t0 += sm_acc0[threadIdx.x][s];
                    t1 += sm_acc1[threadIdx.x][s];
                }
                const int slot = sorted_slot_ids[start + j];
                down_slot[(int64_t)slot * H + r0] = __float2bfloat16(t0);
                if (r0 + 1 < H) down_slot[(int64_t)slot * H + r0 + 1] = __float2bfloat16(t1);
            }
        }
        if (j + 1 < N) __syncthreads();
    }
}

// Zero-spill grouped-expert w2 kernel (M = 2..8, MAX_N in {2, 4}, 2 rows/sub-group via dot2, exact SUBW=3 divisor of bpr_I=9).
template <int MAX_N, int GROUPS_PER_CTA, int SUBW, int MIN_BLKS, bool USE_LDG = false>
__launch_bounds__(GROUPS_PER_CTA * SUBW, MIN_BLKS)
__global__ void moe_ptq1_0_w2_grouped_div_kernel(
    const block_ptq1_0 * __restrict__ w2_bank,      // [E, H, bpr_I]
    const uint8_t * __restrict__ q8_inter,          // [T, bpr_I] decode Q8_128
    const int32_t * __restrict__ sorted_slot_ids,   // [T]
    const int32_t * __restrict__ tile_expert,       // [max_tiles]
    const int32_t * __restrict__ tile_start,        // [max_tiles]
    const int32_t * __restrict__ tile_len,          // [max_tiles]
    __nv_bfloat16 * __restrict__ down_slot,         // [T, H]
    const int bpr_I,
    const int T,
    const int H
) {
    const int tile_idx = blockIdx.y;
    const int e = tile_expert[tile_idx];
    if (e < 0) return;

    __shared__ float sm_acc0[GROUPS_PER_CTA][SUBW];
    __shared__ float sm_acc1[GROUPS_PER_CTA][SUBW];

    const int g_loc = threadIdx.x / SUBW;
    const int slane = threadIdx.x - g_loc * SUBW;
    const int row0 = (blockIdx.x * GROUPS_PER_CTA + g_loc) * 2;
    const int start = tile_start[tile_idx];
    const int len = tile_len[tile_idx];

    const int64_t expert_stride = (int64_t)H * bpr_I;
    const block_ptq1_0 * bq0_init = w2_bank + (int64_t)e * expert_stride + (int64_t)row0 * bpr_I + slane;
    const block_ptq1_0 * bq1_init = (row0 + 1 < H) ? (bq0_init + bpr_I) : bq0_init;
    const int4 * q8_base = reinterpret_cast<const int4 *>(q8_inter);
    const float2 * db_base = reinterpret_cast<const float2 *>(q8_inter + (int64_t)T * bpr_I * 128);

    if (len == 1) {
        moe_ptq1_0_w2_grouped_run_n<1, GROUPS_PER_CTA, SUBW, USE_LDG>(bq0_init, bq1_init, q8_base, db_base, sorted_slot_ids, down_slot, sm_acc0, sm_acc1, start, g_loc, slane, row0, bpr_I, H);
    } else if constexpr (MAX_N == 2) {
        moe_ptq1_0_w2_grouped_run_n<2, GROUPS_PER_CTA, SUBW, USE_LDG>(bq0_init, bq1_init, q8_base, db_base, sorted_slot_ids, down_slot, sm_acc0, sm_acc1, start, g_loc, slane, row0, bpr_I, H);
    } else {
        if (len == 2)      moe_ptq1_0_w2_grouped_run_n<2, GROUPS_PER_CTA, SUBW, USE_LDG>(bq0_init, bq1_init, q8_base, db_base, sorted_slot_ids, down_slot, sm_acc0, sm_acc1, start, g_loc, slane, row0, bpr_I, H);
        else if (len == 3) moe_ptq1_0_w2_grouped_run_n<3, GROUPS_PER_CTA, SUBW, USE_LDG>(bq0_init, bq1_init, q8_base, db_base, sorted_slot_ids, down_slot, sm_acc0, sm_acc1, start, g_loc, slane, row0, bpr_I, H);
        else               moe_ptq1_0_w2_grouped_run_n<4, GROUPS_PER_CTA, SUBW, USE_LDG>(bq0_init, bq1_init, q8_base, db_base, sorted_slot_ids, down_slot, sm_acc0, sm_acc1, start, g_loc, slane, row0, bpr_I, H);
    }
}

// Pass 1A (high-occupancy split): w13 + softcapped SwiGLU -> BF16 [M*K_top, I]
// Grid: ((I + SUBS - 1) / SUBS, M * K_top), BLK = 64, SUBW in {2, 4, 8}.
template <int BLK, int SUBW, int MIN_BLKS, bool USE_LDG = false>
__launch_bounds__(BLK, MIN_BLKS)
__global__ void moe_ptq1_0_w13_decode_bf16_kernel(
    const block_ptq1_0 * __restrict__ w13_bank, // [E, 2*I, bpr_H]
    const uint8_t * __restrict__ q8_in,         // [M, bpr_H] decode Q8_128
    const int32_t * __restrict__ topk_ids,      // [M * K_top]
    __nv_bfloat16 * __restrict__ inter_out,     // [M * K_top, I]
    const int bpr_H,
    const int M,
    const int K_top,
    const int I,
    const float gate_cap,
    const float up_cap
) {
    constexpr int SUBS = BLK / SUBW;
    const int sub = threadIdx.x / SUBW;
    const int slane = threadIdx.x & (SUBW - 1);
    const int row = blockIdx.x * SUBS + sub;
    if (row >= I) return;

    const int slot = blockIdx.y;
    const int m = slot / K_top;
    const int e = topk_ids[slot];
    if (e < 0) return;

    const int64_t expert_stride = (int64_t)(2 * I) * bpr_H;
    const block_ptq1_0 * bq_g = w13_bank + (int64_t)e * expert_stride + (int64_t)(2 * row) * bpr_H + slane;
    const int4 * yp = reinterpret_cast<const int4 *>(q8_in) + ((int64_t)m * bpr_H + slane) * 8;
    const float2 * dbp = reinterpret_cast<const float2 *>(q8_in + (int64_t)M * bpr_H * 128) + (int64_t)m * bpr_H + slane;

    float sg = 0.0f, su = 0.0f;
#pragma unroll 1
    for (int kb = slane; kb < bpr_H; kb += SUBW) {
        ptq1_0_decode_1blk_dot2<USE_LDG>(bq_g, bq_g + bpr_H, yp, __ldg(dbp), sg, su);
        bq_g += SUBW;
        yp += SUBW * 8;
        dbp += SUBW;
    }

#pragma unroll
    for (int off = SUBW >> 1; off > 0; off >>= 1) {
        sg += __shfl_xor_sync(0xFFFFFFFF, sg, off, SUBW);
        su += __shfl_xor_sync(0xFFFFFFFF, su, off, SUBW);
    }

    if (slane == 0) {
        inter_out[(int64_t)slot * I + row] = __float2bfloat16(eval_swiglu(sg, su, gate_cap, up_cap));
    }
}

// Pass 1B (fully fused): w13 + softcapped SwiGLU + optional FWHT-128 + Q8_128 quantize
// -> writes q8_inter directly (zero BF16 intermediate, zero extra kernel launch!).
// Grid: (bpr_I, M * K_top), BLK = 256 (64 sub-warps of SUBW=4, 2 output channels/sub-warp).
template <bool USE_FWHT, bool HAS_SIGNS>
__launch_bounds__(256, 4)
__global__ void moe_ptq1_0_w13_decode_fused_q8_kernel(
    const block_ptq1_0 * __restrict__ w13_bank, // [E, 2*I, bpr_H]
    const uint8_t * __restrict__ q8_in,         // [M, bpr_H] decode Q8_128
    const int32_t * __restrict__ topk_ids,      // [M * K_top]
    const float * __restrict__ signs_down,      // optional [I]
    uint8_t * __restrict__ q8_inter,            // [M * K_top, bpr_I] decode Q8_128
    const int bpr_H,
    const int bpr_I,
    const int M,
    const int K_top,
    const int I,
    const float gate_cap,
    const float up_cap
) {
    constexpr int SUBW = 4;
    constexpr int SUBS = 256 / SUBW; // 64
    __shared__ float sm_act[QK_PTQ1_0];

    const int kb_out = blockIdx.x;
    const int slot = blockIdx.y;
    const int m = slot / K_top;
    const int e = topk_ids[slot];
    if (e < 0) return;
    const int sub = threadIdx.x / SUBW;
    const int slane = threadIdx.x & (SUBW - 1);

    const int64_t expert_stride = (int64_t)(2 * I) * bpr_H;
    const block_ptq1_0 * w_e = w13_bank + (int64_t)e * expert_stride;
    const int4 * yp0 = reinterpret_cast<const int4 *>(q8_in) + ((int64_t)m * bpr_H + slane) * 8;
    const float2 * dbp0 = reinterpret_cast<const float2 *>(q8_in + (int64_t)M * bpr_H * 128) + (int64_t)m * bpr_H + slane;

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int local_r = sub + p * SUBS; // 0..127
        const int row = kb_out * QK_PTQ1_0 + local_r;
        const block_ptq1_0 * bq_g = w_e + (int64_t)(2 * row) * bpr_H + slane;
        const int4 * yp = yp0;
        const float2 * dbp = dbp0;
        float sg = 0.0f, su = 0.0f;
#pragma unroll 1
        for (int kb = slane; kb < bpr_H; kb += SUBW) {
            ptq1_0_decode_1blk_dot2(bq_g, bq_g + bpr_H, yp, __ldg(dbp), sg, su);
            bq_g += SUBW;
            yp += SUBW * 8;
            dbp += SUBW;
        }
        sg += __shfl_xor_sync(0xFFFFFFFF, sg, 2, SUBW);
        sg += __shfl_xor_sync(0xFFFFFFFF, sg, 1, SUBW);
        su += __shfl_xor_sync(0xFFFFFFFF, su, 2, SUBW);
        su += __shfl_xor_sync(0xFFFFFFFF, su, 1, SUBW);
        if (slane == 0) {
            sm_act[local_r] = eval_swiglu(sg, su, gate_cap, up_cap);
        }
    }
    __syncthreads();

    if (threadIdx.x < WARP_SIZE) {
        const int lane = threadIdx.x;
        float x0 = sm_act[  0 + lane];
        float x1 = sm_act[ 32 + lane];
        float x2 = sm_act[ 64 + lane];
        float x3 = sm_act[ 96 + lane];
        if constexpr (USE_FWHT && HAS_SIGNS) {
            const float * sgn = signs_down + kb_out * QK_PTQ1_0;
            x0 *= sgn[  0 + lane];
            x1 *= sgn[ 32 + lane];
            x2 *= sgn[ 64 + lane];
            x3 *= sgn[ 96 + lane];
        }
        quantize_store_q8_128_moe_warp<false, USE_FWHT>(
            x0, x1, x2, x3, q8_inter, bpr_I, kb_out, M * K_top, slot, lane
        );
    }
}

// Pass 1C (exact non-power-of-2 divisor, e.g. SUBW=9 for bpr=18 -> 2 exact iters, 0 idle lanes;
// or SUBW=6 -> 3 exact iters): 1 expert per CTA, <=64 regs/thread, 1 SMEM reduction at epilogue.
template <int ROWS_PER_CTA, int SUBW, int MIN_BLKS>
__launch_bounds__(ROWS_PER_CTA * SUBW, MIN_BLKS)
__global__ void moe_ptq1_0_w13_decode_div_kernel(
    const block_ptq1_0 * __restrict__ w13_bank, // [E, 2*I, bpr_H]
    const uint8_t * __restrict__ q8_in,         // [M, bpr_H] decode Q8_128
    const int32_t * __restrict__ topk_ids,      // [M * K_top]
    __nv_bfloat16 * __restrict__ inter_out,     // [M * K_top, I]
    const int bpr_H,
    const int M,
    const int K_top,
    const int I,
    const float gate_cap,
    const float up_cap
) {
    __shared__ float sm_g[ROWS_PER_CTA][SUBW];
    __shared__ float sm_u[ROWS_PER_CTA][SUBW];

    const int r_loc = threadIdx.x / SUBW;
    const int slane = threadIdx.x - r_loc * SUBW;
    const int row = blockIdx.x * ROWS_PER_CTA + r_loc;
    const int slot = blockIdx.y;
    const int m = slot / K_top;
    const int e = topk_ids[slot];
    if (e < 0) return;

    float sg = 0.0f, su = 0.0f;
    if (row < I) {
        const int64_t expert_stride = (int64_t)(2 * I) * bpr_H;
        const block_ptq1_0 * bq_g = w13_bank + (int64_t)e * expert_stride + (int64_t)(2 * row) * bpr_H + slane;
        const int4 * yp = reinterpret_cast<const int4 *>(q8_in) + ((int64_t)m * bpr_H + slane) * 8;
        const float2 * dbp = reinterpret_cast<const float2 *>(q8_in + (int64_t)M * bpr_H * 128) + (int64_t)m * bpr_H + slane;
#pragma unroll 1
        for (int kb = slane; kb < bpr_H; kb += SUBW) {
            ptq1_0_decode_1blk_dot2(bq_g, bq_g + bpr_H, yp, __ldg(dbp), sg, su);
            bq_g += SUBW;
            yp += SUBW * 8;
            dbp += SUBW;
        }
    }
    sm_g[r_loc][slane] = sg;
    sm_u[r_loc][slane] = su;
    __syncthreads();

    if (threadIdx.x < ROWS_PER_CTA) {
        const int r = blockIdx.x * ROWS_PER_CTA + threadIdx.x;
        if (r < I) {
            float gtot = 0.0f, utot = 0.0f;
#pragma unroll
            for (int s = 0; s < SUBW; ++s) {
                gtot += sm_g[threadIdx.x][s];
                utot += sm_u[threadIdx.x][s];
            }
            inter_out[(int64_t)slot * I + r] = __float2bfloat16(eval_swiglu(gtot, utot, gate_cap, up_cap));
        }
    }
}

// Pass 2 (1-expert-per-CTA exact divisor, ROWS2=2 rows/sub-group via dot2 -> 2x ILP & 2x fewer q8 loads!):
// All warps in a CTA read the SAME expert e -> 100% coalesced DRAM access. Writes down_slot[M*K_top, H] (L2 hot).
template <int GROUPS_PER_CTA, int SUBW, int MIN_BLKS, bool USE_LDG = false>
__launch_bounds__(GROUPS_PER_CTA * SUBW, MIN_BLKS)
__global__ void moe_ptq1_0_w2_decode_split_div_kernel(
    const block_ptq1_0 * __restrict__ w2_bank,  // [E, H, bpr_I]
    const uint8_t * __restrict__ q8_inter,      // [M * K_top, bpr_I] decode Q8_128
    const int32_t * __restrict__ topk_ids,      // [M * K_top]
    __nv_bfloat16 * __restrict__ down_slot,     // [M * K_top, H]
    const int bpr_I,
    const int M,
    const int K_top,
    const int H
) {
    __shared__ float sm_acc0[GROUPS_PER_CTA][SUBW];
    __shared__ float sm_acc1[GROUPS_PER_CTA][SUBW];

    const int g_loc = threadIdx.x / SUBW;
    const int slane = threadIdx.x - g_loc * SUBW;
    const int row0 = (blockIdx.x * GROUPS_PER_CTA + g_loc) * 2;
    const int slot = blockIdx.y;
    const int e = topk_ids[slot];
    if (e < 0) return;

    float s0 = 0.0f, s1 = 0.0f;
    if (row0 < H) {
        const int64_t expert_stride = (int64_t)H * bpr_I;
        const block_ptq1_0 * bq0 = w2_bank + (int64_t)e * expert_stride + (int64_t)row0 * bpr_I + slane;
        const block_ptq1_0 * bq1 = (row0 + 1 < H) ? (bq0 + bpr_I) : bq0;
        const int4 * yp = reinterpret_cast<const int4 *>(q8_inter) + ((int64_t)slot * bpr_I + slane) * 8;
        const float2 * dbp = reinterpret_cast<const float2 *>(q8_inter + (int64_t)M * K_top * bpr_I * 128) + (int64_t)slot * bpr_I + slane;
#pragma unroll 1
        for (int kb = slane; kb < bpr_I; kb += SUBW) {
            ptq1_0_decode_1blk_dot2<USE_LDG>(bq0, bq1, yp, __ldg(dbp), s0, s1);
            bq0 += SUBW;
            bq1 += SUBW;
            yp += SUBW * 8;
            dbp += SUBW;
        }
    }
    if constexpr (SUBW == 1) {
        if (row0 < H) {
            down_slot[(int64_t)slot * H + row0] = __float2bfloat16(s0);
            if (row0 + 1 < H) down_slot[(int64_t)slot * H + row0 + 1] = __float2bfloat16(s1);
        }
        return;
    }
    sm_acc0[g_loc][slane] = s0;
    sm_acc1[g_loc][slane] = s1;
    __syncthreads();

    if (threadIdx.x < GROUPS_PER_CTA) {
        const int r0 = (blockIdx.x * GROUPS_PER_CTA + threadIdx.x) * 2;
        if (r0 < H) {
            float t0 = 0.0f, t1 = 0.0f;
#pragma unroll
            for (int s = 0; s < SUBW; ++s) {
                t0 += sm_acc0[threadIdx.x][s];
                t1 += sm_acc1[threadIdx.x][s];
            }
            down_slot[(int64_t)slot * H + r0] = __float2bfloat16(t0);
            if (r0 + 1 < H) down_slot[(int64_t)slot * H + r0 + 1] = __float2bfloat16(t1);
        }
    }
}

// Zero-SMEM SUBW=1 w2 decode (1 thread = 2 rows via dot2, 9 exact iters on bpr=9, 0 shuffles, 0 barriers!)
template <int BLK, int MIN_BLKS, bool USE_LDG>
__launch_bounds__(BLK, MIN_BLKS)
__global__ void moe_ptq1_0_w2_decode_split_subw1_kernel(
    const block_ptq1_0 * __restrict__ w2_bank,  // [E, H, bpr_I]
    const uint8_t * __restrict__ q8_inter,      // [M * K_top, bpr_I] decode Q8_128
    const int32_t * __restrict__ topk_ids,      // [M * K_top]
    __nv_bfloat16 * __restrict__ down_slot,     // [M * K_top, H]
    const int bpr_I,
    const int M,
    const int K_top,
    const int H
) {
    const int row0 = (blockIdx.x * BLK + threadIdx.x) * 2;
    if (row0 >= H) return;
    const int slot = blockIdx.y;
    const int e = topk_ids[slot];
    if (e < 0) return;
    const int64_t expert_stride = (int64_t)H * bpr_I;
    const block_ptq1_0 * bq0 = w2_bank + (int64_t)e * expert_stride + (int64_t)row0 * bpr_I;
    const block_ptq1_0 * bq1 = (row0 + 1 < H) ? (bq0 + bpr_I) : bq0;
    const int4 * yp = reinterpret_cast<const int4 *>(q8_inter) + (int64_t)slot * bpr_I * 8;
    const float2 * dbp = reinterpret_cast<const float2 *>(q8_inter + (int64_t)M * K_top * bpr_I * 128) + (int64_t)slot * bpr_I;
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll 1
    for (int kb = 0; kb < bpr_I; ++kb) {
        ptq1_0_decode_1blk_dot2<USE_LDG>(bq0, bq1, yp, __ldg(dbp), s0, s1);
        bq0 += 1;
        bq1 += 1;
        yp += 8;
        dbp += 1;
    }
    down_slot[(int64_t)slot * H + row0] = __float2bfloat16(s0);
    if (row0 + 1 < H) down_slot[(int64_t)slot * H + row0 + 1] = __float2bfloat16(s1);
}

// Pass 2 (fused K_top loop inside 1-expert-at-a-time CTA, 2 rows/sub-group via dot2, zero intermediate write!):
template <int GROUPS_PER_CTA, int SUBW, int MIN_BLKS>
__launch_bounds__(GROUPS_PER_CTA * SUBW, MIN_BLKS)
__global__ void moe_ptq1_0_w2_decode_seqk_div_kernel(
    const block_ptq1_0 * __restrict__ w2_bank,  // [E, H, bpr_I]
    const uint8_t * __restrict__ q8_inter,      // [M * K_top, bpr_I] decode Q8_128
    const int32_t * __restrict__ topk_ids,      // [M, K_top]
    const float * __restrict__ topk_weights,    // [M, K_top]
    __nv_bfloat16 * __restrict__ out,           // [M, H]
    const int bpr_I,
    const int M,
    const int K_top,
    const int H
) {
    __shared__ float sm_acc0[GROUPS_PER_CTA][SUBW];
    __shared__ float sm_acc1[GROUPS_PER_CTA][SUBW];

    const int g_loc = threadIdx.x / SUBW;
    const int slane = threadIdx.x - g_loc * SUBW;
    const int row0 = (blockIdx.x * GROUPS_PER_CTA + g_loc) * 2;
    const int m = blockIdx.y;

    const int64_t expert_stride = (int64_t)H * bpr_I;
    const int4 * y_base = reinterpret_cast<const int4 *>(q8_inter);
    const float2 * db_base = reinterpret_cast<const float2 *>(q8_inter + (int64_t)M * K_top * bpr_I * 128);

    float wsum0 = 0.0f, wsum1 = 0.0f;
    if (row0 < H) {
        for (int k = 0; k < K_top; ++k) {
            const int slot = m * K_top + k;
            const int e = topk_ids[slot];
            if (e < 0) continue;
            const float wt = topk_weights[slot];
            const block_ptq1_0 * bq0 = w2_bank + (int64_t)e * expert_stride + (int64_t)row0 * bpr_I + slane;
            const block_ptq1_0 * bq1 = (row0 + 1 < H) ? (bq0 + bpr_I) : bq0;
            const int4 * yp = y_base + ((int64_t)slot * bpr_I + slane) * 8;
            const float2 * dbp = db_base + (int64_t)slot * bpr_I + slane;
            float p0 = 0.0f, p1 = 0.0f;
#pragma unroll 1
            for (int kb = slane; kb < bpr_I; kb += SUBW) {
                ptq1_0_decode_1blk_dot2(bq0, bq1, yp, __ldg(dbp), p0, p1);
                bq0 += SUBW;
                bq1 += SUBW;
                yp += SUBW * 8;
                dbp += SUBW;
            }
            wsum0 = __fmaf_rn(wt, p0, wsum0);
            wsum1 = __fmaf_rn(wt, p1, wsum1);
        }
    }
    sm_acc0[g_loc][slane] = wsum0;
    sm_acc1[g_loc][slane] = wsum1;
    __syncthreads();

    if (threadIdx.x < GROUPS_PER_CTA) {
        const int r0 = (blockIdx.x * GROUPS_PER_CTA + threadIdx.x) * 2;
        if (r0 < H) {
            float t0 = 0.0f, t1 = 0.0f;
#pragma unroll
            for (int s = 0; s < SUBW; ++s) {
                t0 += sm_acc0[threadIdx.x][s];
                t1 += sm_acc1[threadIdx.x][s];
            }
            out[(int64_t)m * H + r0] = __float2bfloat16(t0);
            if (r0 + 1 < H) out[(int64_t)m * H + r0 + 1] = __float2bfloat16(t1);
        }
    }
}

// Pass 2 (legacy mixed-k reduce kernel kept for comparison)
template <int ROWS_PER_CTA, int K_PAR, int SUBW, int MIN_BLKS>
__launch_bounds__(ROWS_PER_CTA * K_PAR * SUBW, MIN_BLKS)
__global__ void moe_ptq1_0_w2_decode_reduce_kernel(
    const block_ptq1_0 * __restrict__ w2_bank,  // [E, H, bpr_I]
    const uint8_t * __restrict__ q8_inter,      // [M * K_top, bpr_I] decode Q8_128
    const int32_t * __restrict__ topk_ids,      // [M, K_top]
    const float * __restrict__ topk_weights,    // [M, K_top]
    __nv_bfloat16 * __restrict__ out,           // [M, H]
    const int bpr_I,
    const int M,
    const int K_top,
    const int H
) {
    __shared__ float sm_acc[ROWS_PER_CTA][K_PAR];

    const int slane = threadIdx.x & (SUBW - 1);
    const int sub_id = threadIdx.x / SUBW;
    const int k_tid = sub_id % K_PAR;
    const int r_loc = sub_id / K_PAR;
    const int row = blockIdx.x * ROWS_PER_CTA + r_loc;
    const int m = blockIdx.y;

    const int64_t expert_stride = (int64_t)H * bpr_I;
    const int4 * y_base = reinterpret_cast<const int4 *>(q8_inter);
    const float2 * db_base = reinterpret_cast<const float2 *>(q8_inter + (int64_t)M * K_top * bpr_I * 128);

    float row_partial = 0.0f;
    if (row < H) {
        for (int k = k_tid; k < K_top; k += K_PAR) {
            const int slot = m * K_top + k;
            const int e = topk_ids[slot];
            if (e < 0) continue;
            const float wt = topk_weights[slot];
            const block_ptq1_0 * bq = w2_bank + (int64_t)e * expert_stride + (int64_t)row * bpr_I + slane;
            const int4 * yp = y_base + ((int64_t)slot * bpr_I + slane) * 8;
            const float2 * dbp = db_base + (int64_t)slot * bpr_I + slane;

            float sum = 0.0f;
#pragma unroll 1
            for (int kb = slane; kb < bpr_I; kb += SUBW) {
                sum += ptq1_0_decode_1blk_dot(bq, yp, __ldg(dbp));
                bq += SUBW;
                yp += SUBW * 8;
                dbp += SUBW;
            }
#pragma unroll
            for (int off = SUBW >> 1; off > 0; off >>= 1) {
                sum += __shfl_xor_sync(0xFFFFFFFF, sum, off, SUBW);
            }
            if (slane == 0) {
                row_partial = __fmaf_rn(wt, sum, row_partial);
            }
        }
    }
    if (slane == 0) {
        sm_acc[r_loc][k_tid] = row_partial;
    }
    __syncthreads();

    if (threadIdx.x < ROWS_PER_CTA) {
        const int r = blockIdx.x * ROWS_PER_CTA + threadIdx.x;
        if (r < H) {
            float total = 0.0f;
#pragma unroll
            for (int k = 0; k < K_PAR; ++k) {
                total += sm_acc[threadIdx.x][k];
            }
            out[(int64_t)m * H + r] = __float2bfloat16(total);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Prefill Grouped-MoE INT8 Tensor Core PTQ1_0 Kernels (M > 8, ANY bpr!)
// ---------------------------------------------------------------------------
// Single-CTA GPU routing sort + tile-table builder (CUDA-graph-safe, E <= 256).
__launch_bounds__(256, 1)
__global__ void moe_build_tile_table_kernel(
    const int32_t * __restrict__ topk_ids, // [T]
    int32_t * __restrict__ sorted_slot_ids, // [T]
    int32_t * __restrict__ tile_expert,     // [max_tiles]
    int32_t * __restrict__ tile_start,      // [max_tiles]
    int32_t * __restrict__ tile_len,        // [max_tiles]
    const int T,
    const int E,
    const int BM,
    const int max_tiles
) {
    __shared__ int32_t sm_counts[256];
    __shared__ int32_t sm_offsets[257];
    __shared__ int32_t sm_tile_offsets[257];
    __shared__ int32_t sm_write_ptr[256];

    const int th = threadIdx.x;
    if (th < E) sm_counts[th] = 0;
    __syncthreads();

    for (int t = th; t < T; t += 256) {
        const int e = topk_ids[t];
        if (e >= 0 && e < E) atomicAdd(&sm_counts[e], 1);
    }
    __syncthreads();

    if (th == 0) {
        int off = 0;
        int toff = 0;
        for (int e = 0; e < E; ++e) {
            const int c = sm_counts[e];
            sm_offsets[e] = off;
            sm_write_ptr[e] = off;
            sm_tile_offsets[e] = toff;
            off += c;
            toff += (c + BM - 1) / BM;
        }
        sm_offsets[E] = off;
        sm_tile_offsets[E] = toff;
    }
    __syncthreads();

    const int num_tiles = sm_tile_offsets[E];
    if (th < E) {
        const int c = sm_counts[th];
        const int nt = (c + BM - 1) / BM;
        const int t0 = sm_tile_offsets[th];
        const int s0 = sm_offsets[th];
        for (int ti = 0; ti < nt; ++ti) {
            const int len = min(BM, c - ti * BM);
            tile_expert[t0 + ti] = th;
            tile_start[t0 + ti] = s0 + ti * BM;
            tile_len[t0 + ti] = len;
        }
    }
    for (int t = num_tiles + th; t < max_tiles; t += 256) {
        tile_expert[t] = -1;
        tile_start[t] = 0;
        tile_len[t] = 0;
    }

    for (int t = th; t < T; t += 256) {
        const int e = topk_ids[t];
        if (e >= 0 && e < E) {
            const int pos = atomicAdd(&sm_write_ptr[e], 1);
            sorted_slot_ids[pos] = t;
        }
    }
}

// 1-block (128 K-elements) SM87 INT8 Tensor Core helper for NT n-tiles (NT=2 for BM=16, NT=4 for BM=32).
// Works for ANY bpr (no bpr % 4 == 0 restriction!).
template <int NT>
__device__ __forceinline__ void ptq1_0_tc128_do_1blk_nt(
    const uint32_t * __restrict__ sm_lo,
    const uint32_t * __restrict__ sm_hi,
    const uint4 (* __restrict__ sm_b)[9],
    const float2 * __restrict__ sm_db,
    const int gid,
    const int tid,
    const int col_base,
    float (&acc)[NT][4]
) {
    const uint32_t pk_lo = sm_lo[tid];
    const uint32_t pk_hi = sm_hi[tid];
    uint32_t vlo_lo = __byte_perm(pk_lo, 0, 0x4140), vhi_lo = __byte_perm(pk_lo, 0, 0x4342);
    uint32_t vlo_hi = __byte_perm(pk_hi, 0, 0x4140), vhi_hi = __byte_perm(pk_hi, 0, 0x4342);

    int c[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        c[nt][0] = 0; c[nt][1] = 0; c[nt][2] = 0; c[nt][3] = 0;
    }

    uint4 b03[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        b03[nt] = sm_b[col_base + nt * 8 + gid][tid * 2 + 0];
    }

    // Sub-block 0 (planes 0, 1)
    {
        const uint32_t a0 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        const uint32_t a1 = ptq1_0_trit_step(vlo_hi, vhi_hi);
        const uint32_t a2 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        const uint32_t a3 = ptq1_0_trit_step(vlo_hi, vhi_hi);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b03[nt].x, b03[nt].y);
        }
    }
    // Sub-block 1 (planes 2, 3)
    {
        const uint32_t a0 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        const uint32_t a1 = ptq1_0_trit_step(vlo_hi, vhi_hi);
        const uint32_t a2 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        const uint32_t a3 = ptq1_0_trit_step(vlo_hi, vhi_hi);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b03[nt].z, b03[nt].w);
        }
    }

    uint4 b47[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        b47[nt] = sm_b[col_base + nt * 8 + gid][tid * 2 + 1];
    }

    const uint32_t pk2 = (tid < 2) ? sm_lo[4 + (tid & 1)] : sm_hi[4 + (tid & 1)];
    uint32_t vlo2 = __byte_perm(pk2, 0, 0x4140), vhi2 = __byte_perm(pk2, 0, 0x4342);

    // Sub-block 2 (planes 4, 5)
    {
        const uint32_t a0 = ptq1_0_trit_last(vlo_lo, vhi_lo);
        const uint32_t a1 = ptq1_0_trit_last(vlo_hi, vhi_hi);
        const uint32_t s0 = ptq1_0_trit_step(vlo2, vhi2);
        const uint32_t s1 = ptq1_0_trit_step(vlo2, vhi2);
        const uint32_t sh_s1 = __shfl_xor_sync(0xFFFFFFFF, s1, 2);
        const uint32_t sh_s0 = __shfl_xor_sync(0xFFFFFFFF, s0, 2);
        const uint32_t a2 = (tid < 2) ? s0 : sh_s1;
        const uint32_t a3 = (tid < 2) ? sh_s0 : s1;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b47[nt].x, b47[nt].y);
        }
    }
    // Sub-block 3 (planes 6, 7 + qh + scales)
    {
        const uint32_t s2 = ptq1_0_trit_step(vlo2, vhi2);
        const uint32_t s3 = ptq1_0_trit_step(vlo2, vhi2);
        const uint32_t sh_s3 = __shfl_xor_sync(0xFFFFFFFF, s3, 2);
        const uint32_t sh_s2 = __shfl_xor_sync(0xFFFFFFFF, s2, 2);
        const uint32_t a0 = (tid < 2) ? s2 : sh_s3;
        const uint32_t a1 = (tid < 2) ? sh_s2 : s3;
        const uint32_t s4 = ptq1_0_trit_last(vlo2, vhi2);
        const uint32_t sh_s4 = __shfl_xor_sync(0xFFFFFFFF, s4, 2);

        const uint32_t w6_lo = sm_lo[6];
        const uint32_t w6_hi = sm_hi[6];
        const uint32_t w6_my = (tid & 1) ? w6_hi : w6_lo;
        uint32_t v = __byte_perm(w6_my, 0, 0x4140);
        const uint32_t w0 = v + (v << 1); v = w0 & 0x00FF00FFu;
        const uint32_t w1 = v + (v << 1); v = w1 & 0x00FF00FFu;
        const uint32_t qh0 = __byte_perm(w0, w1, 0x7531);
        const uint32_t w2 = v + (v << 1); v = w2 & 0x00FF00FFu;
        const uint32_t w3 = v + (v << 1);
        const uint32_t qh1 = __byte_perm(w2, w3, 0x7531);
        const uint32_t sh_qh1 = __shfl_xor_sync(0xFFFFFFFF, qh1, 1);
        const uint32_t sh_qh0 = __shfl_xor_sync(0xFFFFFFFF, qh0, 1);
        const uint32_t qh_lo = (tid == 2) ? qh0 : sh_qh1;
        const uint32_t qh_hi = (tid == 2) ? sh_qh0 : qh1;

        const uint32_t a2 = (tid < 2) ? s4 : qh_lo;
        const uint32_t a3 = (tid < 2) ? sh_s4 : qh_hi;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b47[nt].z, b47[nt].w);
        }

        const uint32_t d_pk = __byte_perm(w6_lo, w6_hi, 0x7632);
        const float2 d_lh = __half22float2(*reinterpret_cast<const __half2 *>(&d_pk));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float2 db_c0 = sm_db[col_base + nt * 8 + 2 * tid + 0];
            const float2 db_c1 = sm_db[col_base + nt * 8 + 2 * tid + 1];
            acc[nt][0] = __fmaf_rn(d_lh.x, __fmaf_rn(db_c0.x, (float)c[nt][0], db_c0.y), acc[nt][0]);
            acc[nt][1] = __fmaf_rn(d_lh.x, __fmaf_rn(db_c1.x, (float)c[nt][1], db_c1.y), acc[nt][1]);
            acc[nt][2] = __fmaf_rn(d_lh.y, __fmaf_rn(db_c0.x, (float)c[nt][2], db_c0.y), acc[nt][2]);
            acc[nt][3] = __fmaf_rn(d_lh.y, __fmaf_rn(db_c1.x, (float)c[nt][3], db_c1.y), acc[nt][3]);
        }
    }
}

// Grouped-MoE SM87 INT8 Tensor Core PTQ1_0 kernel (4 warps = 128 threads, BN=64 raw rows, BM=16 or 32).
// Keeping 1 col-warp per CTA (NT=2 for BM=16, NT=4 for BM=32) decodes each PTQ1_0 weight block ONCE across
// all BM tokens, halving INT32 trit-unpack work at BM=32.
// - HAS_GATE=true  (Pass 1): gathers from q8_in_tc[kb, slot/K_top], applies softcapped SwiGLU,
//                            writes coalesced inter_sorted[sorted_pos, r].
// - HAS_GATE=false (Pass 2): loads contiguous q8_inter_tc[kb, sorted_pos],
//                            scatters to down_slot[slot_id, h].
// Grid: (max_tiles, (raw_N + 63) / 64). Uses 4-byte cp.async.ca on weights -> ANY bpr supported!
template <int BM, bool HAS_GATE>
__launch_bounds__(128, (BM == 32) ? 3 : 6)
__global__ void moe_ptq1_0_tc128_gemm_kernel(
    const block_ptq1_0 * __restrict__ w_bank, // [E, raw_N, bpr]
    const uint8_t * __restrict__ q8_tc,       // [bpr, num_y_rows, 128] + float2[bpr, num_y_rows]
    const int32_t * __restrict__ sorted_slot_ids,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    __nv_bfloat16 * __restrict__ dst,
    const int bpr,
    const int num_y_rows,
    const int K_top,
    const int N, // I when HAS_GATE, H when !HAS_GATE
    const float gate_cap,
    const float up_cap
) {
    constexpr int NT = BM / 8;
    const int tile_idx = blockIdx.x;
    const int e = tile_expert[tile_idx];
    if (e < 0) return;

    const int raw_N = HAS_GATE ? (2 * N) : N;
    const int raw_row0 = blockIdx.y * 64;
    if (raw_row0 >= raw_N) return;

    const int start = tile_start[tile_idx];
    const int len = tile_len[tile_idx];
    const int th = threadIdx.x;
    const int warp = th >> 5;
    const int lane = th & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    // 8.25 KiB (BM=16) or 13.0 KiB (BM=32) static SMEM -> 0 bank conflicts on sm_w (stride 7) & sm_b (stride 9).
    __shared__ __align__(16) uint32_t sm_w[2][64][7];
    __shared__ __align__(16) uint4    sm_b[2][BM][9];
    __shared__ __align__(16) float2   sm_db[2][BM];
    __shared__ int32_t sm_slots[BM];
    __shared__ int32_t sm_yrow[BM];

    if (th < BM) {
        const int slot = (th < len) ? sorted_slot_ids[start + th] : 0;
        sm_slots[th] = slot;
        sm_yrow[th] = (th < len) ? (HAS_GATE ? (slot / K_top) : (start + th)) : 0;
    }
    __syncthreads();

    const block_ptq1_0 * vx_e = w_bank + (int64_t)e * raw_N * bpr;
    const uint4 * y_tc_base = reinterpret_cast<const uint4 *>(q8_tc);
    const float2 * y_db_base = reinterpret_cast<const float2 *>(q8_tc + (int64_t)bpr * num_y_rows * 128);

    int wr[4], wu[4];
    const uint32_t * wgp[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = th + k * 128;
        if (idx < 448) {
            const int r = idx / 7;
            const int u = idx - r * 7;
            const int gr = (raw_row0 + r < raw_N) ? (raw_row0 + r) : (raw_N - 1);
            wr[k] = r;
            wu[k] = u;
            wgp[k] = reinterpret_cast<const uint32_t *>(vx_e + (int64_t)gr * bpr) + u;
        } else {
            wr[k] = 0; wu[k] = 0; wgp[k] = nullptr;
        }
    }

    const int b_row0 = th >> 3;
    const int b_col = th & 7;
    const int yr0 = sm_yrow[b_row0];
    const int yr1 = (BM == 32) ? sm_yrow[b_row0 + 16] : 0;
    const int yr_db = (th < BM) ? sm_yrow[th] : 0;

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (wgp[k] != nullptr) cp_async_ca_4(&sm_w[0][wr[k]][wu[k]], wgp[k]);
    }
    cp_async_cg_16(&sm_b[0][b_row0][b_col], y_tc_base + (int64_t)yr0 * 8 + b_col);
    if constexpr (BM == 32) {
        cp_async_cg_16(&sm_b[0][b_row0 + 16][b_col], y_tc_base + (int64_t)yr1 * 8 + b_col);
    }
    cp_async_commit();
    if (th < BM) {
        sm_db[0][th] = __ldg(y_db_base + yr_db);
    }
    cp_async_wait<0>();
    __syncthreads();

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row_lo = warp * 16 + gid;
    const int w_row_hi = w_row_lo + 8;

#pragma unroll 1
    for (int kb = 0; kb < bpr; ++kb) {
        const int st = kb & 1;
        const int nst = st ^ 1;
        if (kb + 1 < bpr) {
            const int kb_u32 = (kb + 1) * 7;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (wgp[k] != nullptr) cp_async_ca_4(&sm_w[nst][wr[k]][wu[k]], wgp[k] + kb_u32);
            }
            const uint4 * y_next = y_tc_base + (int64_t)(kb + 1) * num_y_rows * 8;
            cp_async_cg_16(&sm_b[nst][b_row0][b_col], y_next + (int64_t)yr0 * 8 + b_col);
            if constexpr (BM == 32) {
                cp_async_cg_16(&sm_b[nst][b_row0 + 16][b_col], y_next + (int64_t)yr1 * 8 + b_col);
            }
            cp_async_commit();
            if (th < BM) {
                sm_db[nst][th] = __ldg(y_db_base + (int64_t)(kb + 1) * num_y_rows + yr_db);
            }
        }

        ptq1_0_tc128_do_1blk_nt<NT>(
            sm_w[st][w_row_lo], sm_w[st][w_row_hi], sm_b[st], sm_db[st], gid, tid, 0, acc
        );

        if (kb + 1 < bpr) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    if constexpr (HAS_GATE) {
        const int out_lo = (raw_row0 + w_row_lo) >> 1;
        const int out_hi = (raw_row0 + w_row_hi) >> 1;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float u0 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][0], 4);
            const float u1 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][1], 4);
            const float u2 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][2], 4);
            const float u3 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][3], 4);
            if ((gid & 1) == 0) {
                const int col0 = nt * 8 + 2 * tid;
                const int col1 = col0 + 1;
                if (col0 < len && out_lo < N)
                    dst[(int64_t)(start + col0) * N + out_lo] = __float2bfloat16(eval_swiglu(acc[nt][0], u0, gate_cap, up_cap));
                if (col1 < len && out_lo < N)
                    dst[(int64_t)(start + col1) * N + out_lo] = __float2bfloat16(eval_swiglu(acc[nt][1], u1, gate_cap, up_cap));
                if (col0 < len && out_hi < N)
                    dst[(int64_t)(start + col0) * N + out_hi] = __float2bfloat16(eval_swiglu(acc[nt][2], u2, gate_cap, up_cap));
                if (col1 < len && out_hi < N)
                    dst[(int64_t)(start + col1) * N + out_hi] = __float2bfloat16(eval_swiglu(acc[nt][3], u3, gate_cap, up_cap));
            }
        }
    } else {
        const int out_lo = raw_row0 + w_row_lo;
        const int out_hi = raw_row0 + w_row_hi;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int col0 = nt * 8 + 2 * tid;
            const int col1 = col0 + 1;
            const int slot0 = (col0 < len) ? sm_slots[col0] : -1;
            const int slot1 = (col1 < len) ? sm_slots[col1] : -1;
            if (slot0 >= 0 && out_lo < N) dst[(int64_t)slot0 * N + out_lo] = __float2bfloat16(acc[nt][0]);
            if (slot1 >= 0 && out_lo < N) dst[(int64_t)slot1 * N + out_lo] = __float2bfloat16(acc[nt][1]);
            if (slot0 >= 0 && out_hi < N) dst[(int64_t)slot0 * N + out_hi] = __float2bfloat16(acc[nt][2]);
            if (slot1 >= 0 && out_hi < N) dst[(int64_t)slot1 * N + out_hi] = __float2bfloat16(acc[nt][3]);
        }
    }
}


template <int THREADS, int SLAB_ROWS>
__device__ __forceinline__ void load_ptq1_0_slab_async(
    uint32_t * __restrict__ sm_slab,
    const block_ptq1_0 * __restrict__ vx_e,
    const int slab_row0,
    const int raw_N,
    const int bpr,
    const int th
) {
    const block_ptq1_0 * g_slab = vx_e + (int64_t)slab_row0 * bpr;
    if ((slab_row0 + SLAB_ROWS <= raw_N) && ((reinterpret_cast<uintptr_t>(g_slab) & 15u) == 0u)) {
        const int n_u4 = (SLAB_ROWS * bpr * 7) >> 2;
        const uint4 * g_u4 = reinterpret_cast<const uint4 *>(g_slab);
        uint4 * s_u4 = reinterpret_cast<uint4 *>(sm_slab);
        for (int i = th; i < n_u4; i += THREADS) {
            cp_async_cg_16(s_u4 + i, g_u4 + i);
        }
    } else {
        const int total_u32 = SLAB_ROWS * bpr * 7;
        const int row_u32 = bpr * 7;
        for (int idx = th; idx < total_u32; idx += THREADS) {
            const int r = idx / row_u32;
            const int rem = idx - r * row_u32;
            const int gr = (slab_row0 + r < raw_N) ? (slab_row0 + r) : (raw_N - 1);
            const uint32_t * gp = reinterpret_cast<const uint32_t *>(vx_e + (int64_t)gr * bpr) + rem;
            cp_async_ca_4(sm_slab + idx, gp);
        }
    }
}

template <int NT>
__device__ __forceinline__ void ptq1_0_tc128_do_1blk_ldg_streamed(
    const uint32_t * __restrict__ sm_lo,
    const uint32_t * __restrict__ sm_hi,
    const uint4 * __restrict__ y_kb,
    const float2 * __restrict__ db_kb,
    const int (&yr_b)[NT],
    const int (&yr_d0)[NT],
    const int (&yr_d1)[NT],
    const int tid,
    float (&acc)[NT][4]
) {
    const uint32_t pk_lo = sm_lo[tid];
    const uint32_t pk_hi = sm_hi[tid];
    uint32_t vlo_lo = __byte_perm(pk_lo, 0, 0x4140), vhi_lo = __byte_perm(pk_lo, 0, 0x4342);
    uint32_t vlo_hi = __byte_perm(pk_hi, 0, 0x4140), vhi_hi = __byte_perm(pk_hi, 0, 0x4342);

    int c[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        c[nt][0] = 0; c[nt][1] = 0; c[nt][2] = 0; c[nt][3] = 0;
    }

    {
        uint4 b03[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            b03[nt] = __ldg(y_kb + (int64_t)yr_b[nt] * 8 + tid * 2 + 0);
        }
        {
            const uint32_t a0 = ptq1_0_trit_step(vlo_lo, vhi_lo);
            const uint32_t a1 = ptq1_0_trit_step(vlo_hi, vhi_hi);
            const uint32_t a2 = ptq1_0_trit_step(vlo_lo, vhi_lo);
            const uint32_t a3 = ptq1_0_trit_step(vlo_hi, vhi_hi);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b03[nt].x, b03[nt].y);
            }
        }
        {
            const uint32_t a0 = ptq1_0_trit_step(vlo_lo, vhi_lo);
            const uint32_t a1 = ptq1_0_trit_step(vlo_hi, vhi_hi);
            const uint32_t a2 = ptq1_0_trit_step(vlo_lo, vhi_lo);
            const uint32_t a3 = ptq1_0_trit_step(vlo_hi, vhi_hi);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b03[nt].z, b03[nt].w);
            }
        }
    }

    uint4 b47[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        b47[nt] = __ldg(y_kb + (int64_t)yr_b[nt] * 8 + tid * 2 + 1);
    }

    const uint32_t pk2 = (tid < 2) ? sm_lo[4 + (tid & 1)] : sm_hi[4 + (tid & 1)];
    uint32_t vlo2 = __byte_perm(pk2, 0, 0x4140), vhi2 = __byte_perm(pk2, 0, 0x4342);

    {
        const uint32_t a0 = ptq1_0_trit_last(vlo_lo, vhi_lo);
        const uint32_t a1 = ptq1_0_trit_last(vlo_hi, vhi_hi);
        const uint32_t s0 = ptq1_0_trit_step(vlo2, vhi2);
        const uint32_t s1 = ptq1_0_trit_step(vlo2, vhi2);
        const uint32_t sh_s1 = __shfl_xor_sync(0xFFFFFFFF, s1, 2);
        const uint32_t sh_s0 = __shfl_xor_sync(0xFFFFFFFF, s0, 2);
        const uint32_t a2 = (tid < 2) ? s0 : sh_s1;
        const uint32_t a3 = (tid < 2) ? sh_s0 : s1;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b47[nt].x, b47[nt].y);
        }
    }
    {
        const uint32_t s2 = ptq1_0_trit_step(vlo2, vhi2);
        const uint32_t s3 = ptq1_0_trit_step(vlo2, vhi2);
        const uint32_t sh_s3 = __shfl_xor_sync(0xFFFFFFFF, s3, 2);
        const uint32_t sh_s2 = __shfl_xor_sync(0xFFFFFFFF, s2, 2);
        const uint32_t a0 = (tid < 2) ? s2 : sh_s3;
        const uint32_t a1 = (tid < 2) ? sh_s2 : s3;
        const uint32_t s4 = ptq1_0_trit_last(vlo2, vhi2);
        const uint32_t sh_s4 = __shfl_xor_sync(0xFFFFFFFF, s4, 2);

        const uint32_t w6_lo = sm_lo[6];
        const uint32_t w6_hi = sm_hi[6];
        const uint32_t w6_my = (tid & 1) ? w6_hi : w6_lo;
        uint32_t v = __byte_perm(w6_my, 0, 0x4140);
        const uint32_t w0 = v + (v << 1); v = w0 & 0x00FF00FFu;
        const uint32_t w1 = v + (v << 1); v = w1 & 0x00FF00FFu;
        const uint32_t qh0 = __byte_perm(w0, w1, 0x7531);
        const uint32_t w2 = v + (v << 1); v = w2 & 0x00FF00FFu;
        const uint32_t w3 = v + (v << 1);
        const uint32_t qh1 = __byte_perm(w2, w3, 0x7531);
        const uint32_t sh_qh1 = __shfl_xor_sync(0xFFFFFFFF, qh1, 1);
        const uint32_t sh_qh0 = __shfl_xor_sync(0xFFFFFFFF, qh0, 1);
        const uint32_t qh_lo = (tid == 2) ? qh0 : sh_qh1;
        const uint32_t qh_hi = (tid == 2) ? sh_qh0 : qh1;

        const uint32_t a2 = (tid < 2) ? s4 : qh_lo;
        const uint32_t a3 = (tid < 2) ? sh_s4 : qh_hi;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b47[nt].z, b47[nt].w);
        }

        const uint32_t d_pk = __byte_perm(w6_lo, w6_hi, 0x7632);
        const float2 d_lh = __half22float2(*reinterpret_cast<const __half2 *>(&d_pk));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float2 db0 = __ldg(db_kb + yr_d0[nt]);
            const float2 db1 = __ldg(db_kb + yr_d1[nt]);
            acc[nt][0] = __fmaf_rn(d_lh.x, __fmaf_rn(db0.x, (float)c[nt][0], db0.y), acc[nt][0]);
            acc[nt][1] = __fmaf_rn(d_lh.x, __fmaf_rn(db1.x, (float)c[nt][1], db1.y), acc[nt][1]);
            acc[nt][2] = __fmaf_rn(d_lh.y, __fmaf_rn(db0.x, (float)c[nt][2], db0.y), acc[nt][2]);
            acc[nt][3] = __fmaf_rn(d_lh.y, __fmaf_rn(db1.x, (float)c[nt][3], db1.y), acc[nt][3]);
        }
    }
}

template <int NT>
__device__ __forceinline__ void ptq1_0_tc128_do_1blk_smem_streamed(
    const uint32_t * __restrict__ sm_lo,
    const uint32_t * __restrict__ sm_hi,
    const uint4 (* __restrict__ sm_b)[9],
    const float2 * __restrict__ sm_db,
    const int gid,
    const int tid,
    float (&acc)[NT][4]
) {
    const uint32_t pk_lo = sm_lo[tid];
    const uint32_t pk_hi = sm_hi[tid];
    uint32_t vlo_lo = __byte_perm(pk_lo, 0, 0x4140), vhi_lo = __byte_perm(pk_lo, 0, 0x4342);
    uint32_t vlo_hi = __byte_perm(pk_hi, 0, 0x4140), vhi_hi = __byte_perm(pk_hi, 0, 0x4342);

    int c[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        c[nt][0] = 0; c[nt][1] = 0; c[nt][2] = 0; c[nt][3] = 0;
    }

    {
        uint4 b03[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            b03[nt] = sm_b[nt * 8 + gid][tid * 2 + 0];
        }
        {
            const uint32_t a0 = ptq1_0_trit_step(vlo_lo, vhi_lo);
            const uint32_t a1 = ptq1_0_trit_step(vlo_hi, vhi_hi);
            const uint32_t a2 = ptq1_0_trit_step(vlo_lo, vhi_lo);
            const uint32_t a3 = ptq1_0_trit_step(vlo_hi, vhi_hi);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b03[nt].x, b03[nt].y);
            }
        }
        {
            const uint32_t a0 = ptq1_0_trit_step(vlo_lo, vhi_lo);
            const uint32_t a1 = ptq1_0_trit_step(vlo_hi, vhi_hi);
            const uint32_t a2 = ptq1_0_trit_step(vlo_lo, vhi_lo);
            const uint32_t a3 = ptq1_0_trit_step(vlo_hi, vhi_hi);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b03[nt].z, b03[nt].w);
            }
        }
    }

    uint4 b47[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        b47[nt] = sm_b[nt * 8 + gid][tid * 2 + 1];
    }

    const uint32_t pk2 = (tid < 2) ? sm_lo[4 + (tid & 1)] : sm_hi[4 + (tid & 1)];
    uint32_t vlo2 = __byte_perm(pk2, 0, 0x4140), vhi2 = __byte_perm(pk2, 0, 0x4342);

    {
        const uint32_t a0 = ptq1_0_trit_last(vlo_lo, vhi_lo);
        const uint32_t a1 = ptq1_0_trit_last(vlo_hi, vhi_hi);
        const uint32_t s0 = ptq1_0_trit_step(vlo2, vhi2);
        const uint32_t s1 = ptq1_0_trit_step(vlo2, vhi2);
        const uint32_t sh_s1 = __shfl_xor_sync(0xFFFFFFFF, s1, 2);
        const uint32_t sh_s0 = __shfl_xor_sync(0xFFFFFFFF, s0, 2);
        const uint32_t a2 = (tid < 2) ? s0 : sh_s1;
        const uint32_t a3 = (tid < 2) ? sh_s0 : s1;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b47[nt].x, b47[nt].y);
        }
    }
    {
        const uint32_t s2 = ptq1_0_trit_step(vlo2, vhi2);
        const uint32_t s3 = ptq1_0_trit_step(vlo2, vhi2);
        const uint32_t sh_s3 = __shfl_xor_sync(0xFFFFFFFF, s3, 2);
        const uint32_t sh_s2 = __shfl_xor_sync(0xFFFFFFFF, s2, 2);
        const uint32_t a0 = (tid < 2) ? s2 : sh_s3;
        const uint32_t a1 = (tid < 2) ? sh_s2 : s3;
        const uint32_t s4 = ptq1_0_trit_last(vlo2, vhi2);
        const uint32_t sh_s4 = __shfl_xor_sync(0xFFFFFFFF, s4, 2);

        const uint32_t w6_lo = sm_lo[6];
        const uint32_t w6_hi = sm_hi[6];
        const uint32_t w6_my = (tid & 1) ? w6_hi : w6_lo;
        uint32_t v = __byte_perm(w6_my, 0, 0x4140);
        const uint32_t w0 = v + (v << 1); v = w0 & 0x00FF00FFu;
        const uint32_t w1 = v + (v << 1); v = w1 & 0x00FF00FFu;
        const uint32_t qh0 = __byte_perm(w0, w1, 0x7531);
        const uint32_t w2 = v + (v << 1); v = w2 & 0x00FF00FFu;
        const uint32_t w3 = v + (v << 1);
        const uint32_t qh1 = __byte_perm(w2, w3, 0x7531);
        const uint32_t sh_qh1 = __shfl_xor_sync(0xFFFFFFFF, qh1, 1);
        const uint32_t sh_qh0 = __shfl_xor_sync(0xFFFFFFFF, qh0, 1);
        const uint32_t qh_lo = (tid == 2) ? qh0 : sh_qh1;
        const uint32_t qh_hi = (tid == 2) ? sh_qh0 : qh1;

        const uint32_t a2 = (tid < 2) ? s4 : qh_lo;
        const uint32_t a3 = (tid < 2) ? sh_s4 : qh_hi;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b47[nt].z, b47[nt].w);
        }

        const uint32_t d_pk = __byte_perm(w6_lo, w6_hi, 0x7632);
        const float2 d_lh = __half22float2(*reinterpret_cast<const __half2 *>(&d_pk));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float2 db0 = sm_db[nt * 8 + 2 * tid + 0];
            const float2 db1 = sm_db[nt * 8 + 2 * tid + 1];
            acc[nt][0] = __fmaf_rn(d_lh.x, __fmaf_rn(db0.x, (float)c[nt][0], db0.y), acc[nt][0]);
            acc[nt][1] = __fmaf_rn(d_lh.x, __fmaf_rn(db1.x, (float)c[nt][1], db1.y), acc[nt][1]);
            acc[nt][2] = __fmaf_rn(d_lh.y, __fmaf_rn(db0.x, (float)c[nt][2], db0.y), acc[nt][2]);
            acc[nt][3] = __fmaf_rn(d_lh.y, __fmaf_rn(db1.x, (float)c[nt][3], db1.y), acc[nt][3]);
        }
    }
}

// Zero-repack coalesced 16B cp.async.cg slab-loading w13 prefill kernel (BN=64, 0 sm_b SMEM, 0 inner barriers).
template <int BM, int BN, int MIN_BLKS>
__launch_bounds__((BN / 16) * 32, MIN_BLKS)
__global__ void moe_ptq1_0_slab_w13_kernel(
    const block_ptq1_0 * __restrict__ w_bank,
    const uint8_t * __restrict__ q8_tc,
    const int32_t * __restrict__ sorted_slot_ids,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    __nv_bfloat16 * __restrict__ dst,
    const int bpr,
    const int num_y_rows,
    const int K_top,
    const int N,
    const float gate_cap,
    const float up_cap
) {
    constexpr int WARPS_N = BN / 16;
    constexpr int THREADS = WARPS_N * 32;
    constexpr int NT = BM / 8;

    const int row_blk  = blockIdx.x;
    const int tile_idx = blockIdx.y;
    const int e = tile_expert[tile_idx];
    if (e < 0) return;

    const int raw_N = 2 * N;
    const int raw_row0 = row_blk * BN;
    if (raw_row0 >= raw_N) return;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint32_t * sm_slab = reinterpret_cast<uint32_t *>(smem_raw);
    __shared__ int32_t sm_yrow[BM];

    const int start = tile_start[tile_idx];
    const int len = tile_len[tile_idx];
    const int th = threadIdx.x;
    const int warp_n = th >> 5;
    const int lane = th & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    if (th < BM) {
        const int slot = (th < len) ? sorted_slot_ids[start + th] : 0;
        sm_yrow[th] = (th < len) ? (slot / K_top) : 0;
    }

    const block_ptq1_0 * vx_e = w_bank + (int64_t)e * raw_N * bpr;
    load_ptq1_0_slab_async<THREADS, BN>(sm_slab, vx_e, raw_row0, raw_N, bpr, th);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const uint4 * y_tc_base = reinterpret_cast<const uint4 *>(q8_tc);
    const float2 * y_db_base = reinterpret_cast<const float2 *>(q8_tc + (int64_t)bpr * num_y_rows * 128);

    int yr_b[NT], yr_d0[NT], yr_d1[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        yr_b[nt]  = sm_yrow[nt * 8 + gid];
        yr_d0[nt] = sm_yrow[nt * 8 + 2 * tid + 0];
        yr_d1[nt] = sm_yrow[nt * 8 + 2 * tid + 1];
    }

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row_lo = warp_n * 16 + gid;
    const int w_row_hi = w_row_lo + 8;

#pragma unroll 1
    for (int kb = 0; kb < bpr; ++kb) {
        const uint4 * y_kb = y_tc_base + (int64_t)kb * num_y_rows * 8;
        const float2 * db_kb = y_db_base + (int64_t)kb * num_y_rows;
        ptq1_0_tc128_do_1blk_ldg_streamed<NT>(
            sm_slab + (w_row_lo * bpr + kb) * 7,
            sm_slab + (w_row_hi * bpr + kb) * 7,
            y_kb, db_kb, yr_b, yr_d0, yr_d1, tid, acc
        );
    }

    const int out_lo = (raw_row0 + w_row_lo) >> 1;
    const int out_hi = (raw_row0 + w_row_hi) >> 1;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const float u0 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][0], 4);
        const float u1 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][1], 4);
        const float u2 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][2], 4);
        const float u3 = __shfl_xor_sync(0xFFFFFFFF, acc[nt][3], 4);
        if ((gid & 1) == 0) {
            const int col0 = nt * 8 + 2 * tid;
            const int col1 = col0 + 1;
            if (col0 < len && out_lo < N)
                dst[(int64_t)(start + col0) * N + out_lo] = __float2bfloat16(eval_swiglu(acc[nt][0], u0, gate_cap, up_cap));
            if (col1 < len && out_lo < N)
                dst[(int64_t)(start + col1) * N + out_lo] = __float2bfloat16(eval_swiglu(acc[nt][1], u1, gate_cap, up_cap));
            if (col0 < len && out_hi < N)
                dst[(int64_t)(start + col0) * N + out_hi] = __float2bfloat16(eval_swiglu(acc[nt][2], u2, gate_cap, up_cap));
            if (col1 < len && out_hi < N)
                dst[(int64_t)(start + col1) * N + out_hi] = __float2bfloat16(eval_swiglu(acc[nt][3], u3, gate_cap, up_cap));
        }
    }
}

// Zero-repack coalesced 16B cp.async.cg slab-loading + bulk conflict-free sm_b w2 prefill kernel (ROW_INNER=true -> L2 hot q8_inter_tc!).
template <int BM, int BN, int CHUNK_KB, int MIN_BLKS>
__launch_bounds__((BN / 16) * 32, MIN_BLKS)
__global__ void moe_ptq1_0_slab_w2_bulk_kernel(
    const block_ptq1_0 * __restrict__ w_bank,
    const uint8_t * __restrict__ q8_tc,
    const int32_t * __restrict__ sorted_slot_ids,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    __nv_bfloat16 * __restrict__ dst,
    const int bpr,
    const int num_y_rows,
    const int N
) {
    constexpr int WARPS_N = BN / 16;
    constexpr int THREADS = WARPS_N * 32;
    constexpr int NT = BM / 8;

    const int row_blk  = blockIdx.x;
    const int tile_idx = blockIdx.y;
    const int e = tile_expert[tile_idx];
    if (e < 0) return;

    const int raw_N = N;
    const int raw_row0 = row_blk * BN;
    if (raw_row0 >= raw_N) return;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint32_t * sm_slab = reinterpret_cast<uint32_t *>(smem_raw);
    __shared__ __align__(16) uint4  sm_b_chunk[CHUNK_KB][BM][9];
    __shared__ __align__(16) float2 sm_db_chunk[CHUNK_KB][BM];
    __shared__ int32_t sm_slots[BM];
    __shared__ int32_t sm_yrow[BM];

    const int start = tile_start[tile_idx];
    const int len = tile_len[tile_idx];
    const int th = threadIdx.x;
    const int warp_n = th >> 5;
    const int lane = th & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    if (th < BM) {
        const int slot = (th < len) ? sorted_slot_ids[start + th] : -1;
        sm_slots[th] = slot;
        sm_yrow[th] = (th < len) ? (start + th) : 0;
    }
    __syncthreads();

    const block_ptq1_0 * vx_e = w_bank + (int64_t)e * raw_N * bpr;
    const uint4 * y_tc_base = reinterpret_cast<const uint4 *>(q8_tc);
    const float2 * y_db_base = reinterpret_cast<const float2 *>(q8_tc + (int64_t)bpr * num_y_rows * 128);

    load_ptq1_0_slab_async<THREADS, BN>(sm_slab, vx_e, raw_row0, raw_N, bpr, th);
    const int c0_kb = min(CHUNK_KB, bpr);
    for (int idx = th; idx < c0_kb * BM * 8; idx += THREADS) {
        const int ck = idx / (BM * 8);
        const int rem = idx - ck * (BM * 8);
        const int br = rem >> 3;
        const int bc = rem & 7;
        cp_async_cg_16(&sm_b_chunk[ck][br][bc], y_tc_base + ((int64_t)ck * num_y_rows + sm_yrow[br]) * 8 + bc);
    }
    cp_async_commit();
    for (int idx = th; idx < c0_kb * BM; idx += THREADS) {
        const int ck = idx / BM;
        const int br = idx - ck * BM;
        sm_db_chunk[ck][br] = __ldg(y_db_base + (int64_t)ck * num_y_rows + sm_yrow[br]);
    }
    cp_async_wait<0>();
    __syncthreads();

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row_lo = warp_n * 16 + gid;
    const int w_row_hi = w_row_lo + 8;

    for (int kb0 = 0; kb0 < bpr; kb0 += CHUNK_KB) {
        if (kb0 > 0) {
            __syncthreads();
            const int cur_c = min(CHUNK_KB, bpr - kb0);
            for (int idx = th; idx < cur_c * BM * 8; idx += THREADS) {
                const int ck = idx / (BM * 8);
                const int rem = idx - ck * (BM * 8);
                const int br = rem >> 3;
                const int bc = rem & 7;
                cp_async_cg_16(&sm_b_chunk[ck][br][bc], y_tc_base + ((int64_t)(kb0 + ck) * num_y_rows + sm_yrow[br]) * 8 + bc);
            }
            cp_async_commit();
            for (int idx = th; idx < cur_c * BM; idx += THREADS) {
                const int ck = idx / BM;
                const int br = idx - ck * BM;
                sm_db_chunk[ck][br] = __ldg(y_db_base + (int64_t)(kb0 + ck) * num_y_rows + sm_yrow[br]);
            }
            cp_async_wait<0>();
            __syncthreads();
        }
        const int cur_c = min(CHUNK_KB, bpr - kb0);
#pragma unroll 1
        for (int ck = 0; ck < cur_c; ++ck) {
            const int kb = kb0 + ck;
            ptq1_0_tc128_do_1blk_smem_streamed<NT>(
                sm_slab + (w_row_lo * bpr + kb) * 7,
                sm_slab + (w_row_hi * bpr + kb) * 7,
                sm_b_chunk[ck], sm_db_chunk[ck], gid, tid, acc
            );
        }
    }

    const int out_lo = raw_row0 + w_row_lo;
    const int out_hi = raw_row0 + w_row_hi;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int col0 = nt * 8 + 2 * tid;
        const int col1 = col0 + 1;
        const int slot0 = (col0 < len) ? sm_slots[col0] : -1;
        const int slot1 = (col1 < len) ? sm_slots[col1] : -1;
        if (slot0 >= 0 && out_lo < N) dst[(int64_t)slot0 * N + out_lo] = __float2bfloat16(acc[nt][0]);
        if (slot1 >= 0 && out_lo < N) dst[(int64_t)slot1 * N + out_lo] = __float2bfloat16(acc[nt][1]);
        if (slot0 >= 0 && out_hi < N) dst[(int64_t)slot0 * N + out_hi] = __float2bfloat16(acc[nt][2]);
        if (slot1 >= 0 && out_hi < N) dst[(int64_t)slot1 * N + out_hi] = __float2bfloat16(acc[nt][3]);
    }
}

// Deterministic FP32 weighted Top-K reduction for prefill:
//   out[m, h] = sum_{k=0..K_top-1} topk_weights[m, k] * down_slot[m * K_top + k, h]
__launch_bounds__(256, 4)
__global__ void moe_weighted_reduce_bf16_kernel(
    const __nv_bfloat16 * __restrict__ down_slot, // [M, K_top, H]
    const int32_t * __restrict__ topk_ids,        // [M, K_top] (<0 => skip slot)
    const float * __restrict__ topk_weights,      // [M, K_top]
    __nv_bfloat16 * __restrict__ out,             // [M, H]
    const int M,
    const int K_top,
    const int H
) {
    const int h = blockIdx.x * 256 + threadIdx.x;
    const int m = blockIdx.y;
    if (h >= H || m >= M) return;

    float acc = 0.0f;
    const __nv_bfloat16 * base = down_slot + (int64_t)m * K_top * H + h;
    const int32_t * iptr = topk_ids + (int64_t)m * K_top;
    const float * wptr = topk_weights + (int64_t)m * K_top;
#pragma unroll 8
    for (int k = 0; k < K_top; ++k) {
        if (iptr[k] >= 0) {
            acc = __fmaf_rn(wptr[k], __bfloat162float(base[(int64_t)k * H]), acc);
        }
    }
    out[(int64_t)m * H + h] = __float2bfloat16(acc);
}

// ---------------------------------------------------------------------------
// Host dispatch helpers
// ---------------------------------------------------------------------------
void launch_quantize_q8_128_moe(
    const __nv_bfloat16 * x,
    const float * signs,
    uint8_t * vy,
    int bpr,
    int num_rows,
    bool tc_layout,
    bool use_fwht,
    cudaStream_t stream,
    const int32_t * d_active_m = nullptr,
    int row_mult = 1
) {
    dim3 grid((unsigned)((bpr + 3) / 4), (unsigned)num_rows);
    const bool has_signs = (signs != nullptr);
    if (tc_layout) {
        if (!use_fwht) {
            quantize_q8_128_moe_kernel<true, false, false><<<grid, 128, 0, stream>>>(x, nullptr, vy, bpr, num_rows, d_active_m, row_mult);
        } else if (has_signs) {
            quantize_q8_128_moe_kernel<true, true, true><<<grid, 128, 0, stream>>>(x, signs, vy, bpr, num_rows, d_active_m, row_mult);
        } else {
            quantize_q8_128_moe_kernel<true, true, false><<<grid, 128, 0, stream>>>(x, nullptr, vy, bpr, num_rows, d_active_m, row_mult);
        }
    } else {
        if (!use_fwht) {
            quantize_q8_128_moe_kernel<false, false, false><<<grid, 128, 0, stream>>>(x, nullptr, vy, bpr, num_rows, d_active_m, row_mult);
        } else if (has_signs) {
            quantize_q8_128_moe_kernel<false, true, true><<<grid, 128, 0, stream>>>(x, signs, vy, bpr, num_rows, d_active_m, row_mult);
        } else {
            quantize_q8_128_moe_kernel<false, true, false><<<grid, 128, 0, stream>>>(x, nullptr, vy, bpr, num_rows, d_active_m, row_mult);
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 3.5 Graft: V3 Adaptive 16/32 Tile Builder + V4 FP32 Zero/Cast + MaxShared
// ---------------------------------------------------------------------------
__launch_bounds__(256, 1)
__global__ void moe_build_adaptive_tile_table_16_32_kernel(
    const int32_t * __restrict__ topk_ids,
    int32_t * __restrict__ sorted_slot_ids,
    int32_t * __restrict__ t16_expert, int32_t * __restrict__ t16_start, int32_t * __restrict__ t16_len,
    int32_t * __restrict__ t32_expert, int32_t * __restrict__ t32_start, int32_t * __restrict__ t32_len,
    const int T,
    const int E,
    const int max_t16,
    const int max_t32
) {
    __shared__ int32_t sm_counts[256];
    __shared__ int32_t sm_write_ptr[256];
    __shared__ int32_t sm_n16, sm_n32;

    const int th = threadIdx.x;
    if (th < E) sm_counts[th] = 0;
    __syncthreads();

    for (int t = th; t < T; t += 256) {
        const int e = topk_ids[t];
        if (e >= 0 && e < E) atomicAdd(&sm_counts[e], 1);
    }
    __syncthreads();

    if (th == 0) {
        int off = 0;
        int n16 = 0, n32 = 0;
        for (int e = 0; e < E; ++e) {
            const int c = sm_counts[e];
            sm_write_ptr[e] = off;
            int cur = off;
            int rem = c;
            while (rem > 16 && n32 < max_t32) {
                const int len = (rem >= 32) ? 32 : rem;
                t32_expert[n32] = e;
                t32_start[n32]  = cur;
                t32_len[n32]    = len;
                ++n32;
                cur += len;
                rem -= len;
            }
            while (rem > 0 && n16 < max_t16) {
                const int len = (rem >= 16) ? 16 : rem;
                t16_expert[n16] = e;
                t16_start[n16]  = cur;
                t16_len[n16]    = len;
                ++n16;
                cur += len;
                rem -= len;
            }
            off += c;
        }
        sm_n16 = n16;
        sm_n32 = n32;
    }
    __syncthreads();

    const int n16 = sm_n16;
    const int n32 = sm_n32;
    for (int i = n16 + th; i < max_t16; i += 256) { t16_expert[i] = -1; t16_start[i] = 0; t16_len[i] = 0; }
    for (int i = n32 + th; i < max_t32; i += 256) { t32_expert[i] = -1; t32_start[i] = 0; t32_len[i] = 0; }

    for (int t = th; t < T; t += 256) {
        const int e = topk_ids[t];
        if (e >= 0 && e < E) {
            const int pos = atomicAdd(&sm_write_ptr[e], 1);
            sorted_slot_ids[pos] = t;
        }
    }
}


// Lean 3-bucket adaptive 16/32/64 tile builder for chunk >= 256:
//   rem > 32 -> t64 (len = min(rem, 64), <= T/33 tiles)
//   rem > 16 -> t32 (len = rem,          <= min(E, T/17) tiles)
//   rem > 0  -> t16 (len = rem,          <= min(E, T) tiles)
// Keeps total grid-Y at M=512 (T=4096, E=128) to 380 vs 368 for 16/32 while
// eliminating duplicate weight reads for experts with 33..64 routed tokens.
__launch_bounds__(256, 1)
__global__ void moe_build_adaptive_tile_table_16_32_64_kernel(
    const int32_t * __restrict__ topk_ids,
    int32_t * __restrict__ sorted_slot_ids,
    int32_t * __restrict__ t16_expert, int32_t * __restrict__ t16_start, int32_t * __restrict__ t16_len,
    int32_t * __restrict__ t32_expert, int32_t * __restrict__ t32_start, int32_t * __restrict__ t32_len,
    int32_t * __restrict__ t64_expert, int32_t * __restrict__ t64_start, int32_t * __restrict__ t64_len,
    const int T, const int E,
    const int max_t16, const int max_t32, const int max_t64
) {
    __shared__ int32_t sm_counts[256];
    __shared__ int32_t sm_write_ptr[256];
    __shared__ int32_t sm_n16, sm_n32, sm_n64;

    const int th = threadIdx.x;
    if (th < E) sm_counts[th] = 0;
    __syncthreads();

    for (int t = th; t < T; t += 256) {
        const int e = topk_ids[t];
        if (e >= 0 && e < E) atomicAdd(&sm_counts[e], 1);
    }
    __syncthreads();

    if (th == 0) {
        int off = 0;
        int n16 = 0, n32 = 0, n64 = 0;
        for (int e = 0; e < E; ++e) {
            const int c = sm_counts[e];
            sm_write_ptr[e] = off;
            int cur = off;
            int rem = c;
            while (rem > 32 && n64 < max_t64) {
                const int len = (rem >= 64) ? 64 : rem;
                t64_expert[n64] = e; t64_start[n64] = cur; t64_len[n64] = len;
                ++n64; cur += len; rem -= len;
            }
            while (rem > 16 && n32 < max_t32) {
                const int len = (rem >= 32) ? 32 : rem;
                t32_expert[n32] = e; t32_start[n32] = cur; t32_len[n32] = len;
                ++n32; cur += len; rem -= len;
            }
            while (rem > 0 && n16 < max_t16) {
                const int len = (rem >= 16) ? 16 : rem;
                t16_expert[n16] = e; t16_start[n16] = cur; t16_len[n16] = len;
                ++n16; cur += len; rem -= len;
            }
            off += c;
        }
        sm_n16 = n16; sm_n32 = n32; sm_n64 = n64;
    }
    __syncthreads();

    const int n16 = sm_n16, n32 = sm_n32, n64 = sm_n64;
    for (int i = n16 + th; i < max_t16; i += 256) { t16_expert[i] = -1; t16_start[i] = 0; t16_len[i] = 0; }
    for (int i = n32 + th; i < max_t32; i += 256) { t32_expert[i] = -1; t32_start[i] = 0; t32_len[i] = 0; }
    for (int i = n64 + th; i < max_t64; i += 256) { t64_expert[i] = -1; t64_start[i] = 0; t64_len[i] = 0; }

    for (int t = th; t < T; t += 256) {
        const int e = topk_ids[t];
        if (e >= 0 && e < E) {
            const int pos = atomicAdd(&sm_write_ptr[e], 1);
            sorted_slot_ids[pos] = t;
        }
    }
}

__launch_bounds__(256, 4)
__global__ void moe_zero_fp32_kernel(
    float * __restrict__ buf, const int64_t n_elems,
    const int32_t * __restrict__ d_active_m = nullptr, const int H = 0
) {
    const int64_t eff_elems = (d_active_m != nullptr && H > 0)
        ? min(n_elems, (int64_t)max(0, d_active_m[0]) * H) : n_elems;
    const int64_t vec_n = eff_elems >> 2;
    const int64_t idx = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (idx < vec_n) {
        reinterpret_cast<float4 *>(buf)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        const int64_t rem_i = (vec_n << 2) + (idx - vec_n);
        if (rem_i < eff_elems) buf[rem_i] = 0.0f;
    }
}

__launch_bounds__(256, 4)
__global__ void moe_fp32_to_bf16_kernel(
    const float * __restrict__ accum_fp32,
    __nv_bfloat16 * __restrict__ out_bf16,
    const int64_t n_elems,
    const int32_t * __restrict__ d_active_m = nullptr, const int H = 0
) {
    const int64_t eff_elems = (d_active_m != nullptr && H > 0)
        ? min(n_elems, (int64_t)max(0, d_active_m[0]) * H) : n_elems;
    const int64_t vec_n = eff_elems >> 2;
    const int64_t idx = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (idx < vec_n) {
        const float4 v = reinterpret_cast<const float4 *>(accum_fp32)[idx];
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        reinterpret_cast<uint2 *>(out_bf16)[idx] = make_uint2(
            *reinterpret_cast<uint32_t *>(&b0),
            *reinterpret_cast<uint32_t *>(&b1)
        );
    } else {
        const int64_t rem_i = (vec_n << 2) + (idx - vec_n);
        if (rem_i < eff_elems) out_bf16[rem_i] = __float2bfloat16(accum_fp32[rem_i]);
    }
}

static void ensure_slab_max_shared() {
    static bool done = false;
    if (done) return;
    auto set_max = [](const void * fn) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    };
    set_max((const void *)moe_ptq1_0_slab_w13_kernel<16, 64, 6>);
    set_max((const void *)moe_ptq1_0_slab_w13_kernel<32, 64, 4>);
    set_max((const void *)moe_ptq1_0_slab_w2_bulk_kernel<16, 64, 6, 3>);
    set_max((const void *)moe_ptq1_0_slab_w2_bulk_kernel<32, 64, 3, 3>);
    done = true;
}

} // namespace

// ---------------------------------------------------------------------------
// PyTorch Extension Entrypoints
// ---------------------------------------------------------------------------
void fwht_128_bf16(
    torch::Tensor src,
    c10::optional<torch::Tensor> signs_opt,
    bool inverse,
    torch::Tensor dst
) {
    TORCH_CHECK(src.is_cuda() && src.dtype() == torch::kBFloat16 && src.is_contiguous());
    TORCH_CHECK(dst.is_cuda() && dst.dtype() == torch::kBFloat16 && dst.is_contiguous());
    const int64_t K = src.size(-1);
    TORCH_CHECK(K % QK_PTQ1_0 == 0 && src.numel() == dst.numel());
    const int bpr = (int)(K / QK_PTQ1_0);
    const int64_t n_rows = src.numel() / K;
    const float * signs = nullptr;
    if (signs_opt.has_value() && signs_opt->defined()) {
        TORCH_CHECK(signs_opt->is_cuda() && signs_opt->dtype() == torch::kFloat32 && signs_opt->numel() == K);
        signs = signs_opt->contiguous().data_ptr<float>();
    }
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t total_blks = n_rows * bpr;
    const int grid = (int)((total_blks + 3) / 4);
    const auto * sptr = reinterpret_cast<const __nv_bfloat16 *>(src.data_ptr());
    auto * dptr = reinterpret_cast<__nv_bfloat16 *>(dst.data_ptr());
    if (signs) {
        if (inverse) fwht_128_bf16_kernel<true, true><<<grid, 128, 0, stream>>>(sptr, dptr, signs, n_rows, bpr);
        else         fwht_128_bf16_kernel<true, false><<<grid, 128, 0, stream>>>(sptr, dptr, signs, n_rows, bpr);
    } else {
        fwht_128_bf16_kernel<false, false><<<grid, 128, 0, stream>>>(sptr, dptr, nullptr, n_rows, bpr);
    }
}

void pack_ptq1_0_from_trits(torch::Tensor trits, torch::Tensor scales, torch::Tensor out_ptq1) {
    TORCH_CHECK(trits.is_cuda() && trits.dtype() == torch::kInt8 && trits.is_contiguous());
    TORCH_CHECK(scales.is_cuda() && scales.dtype() == torch::kFloat16 && scales.is_contiguous());
    TORCH_CHECK(out_ptq1.is_cuda() && out_ptq1.dtype() == torch::kUInt8 && out_ptq1.is_contiguous());
    TORCH_CHECK(trits.numel() % QK_PTQ1_0 == 0);
    const int64_t nb = trits.numel() / QK_PTQ1_0;
    TORCH_CHECK(scales.numel() == nb && out_ptq1.numel() == nb * 28);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int grid = (int)((nb + 3) / 4);
    pack_ptq1_0_from_trits_kernel<<<grid, 128, 0, stream>>>(
        trits.data_ptr<int8_t>(),
        reinterpret_cast<const __half *>(scales.data_ptr()),
        reinterpret_cast<block_ptq1_0 *>(out_ptq1.data_ptr()),
        nb
    );
}

void quantize_pack_ptq1_0_bf16(
    torch::Tensor w_bf16,
    bool use_fwht128,
    c10::optional<torch::Tensor> signs_opt,
    torch::Tensor out_ptq1
) {
    TORCH_CHECK(w_bf16.is_cuda() && w_bf16.dtype() == torch::kBFloat16 && w_bf16.is_contiguous());
    TORCH_CHECK(out_ptq1.is_cuda() && out_ptq1.dtype() == torch::kUInt8 && out_ptq1.is_contiguous());
    const int64_t K = w_bf16.size(-1);
    TORCH_CHECK(K % QK_PTQ1_0 == 0);
    const int bpr = (int)(K / QK_PTQ1_0);
    const int64_t n_rows = w_bf16.numel() / K;
    const int64_t nb = n_rows * bpr;
    TORCH_CHECK(out_ptq1.numel() == nb * 28);
    const float * signs = nullptr;
    if (use_fwht128 && signs_opt.has_value() && signs_opt->defined()) {
        TORCH_CHECK(signs_opt->is_cuda() && signs_opt->dtype() == torch::kFloat32 && signs_opt->numel() == K);
        signs = signs_opt->contiguous().data_ptr<float>();
    }
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int grid = (int)((nb + 3) / 4);
    const auto * sptr = reinterpret_cast<const __nv_bfloat16 *>(w_bf16.data_ptr());
    auto * optr = reinterpret_cast<block_ptq1_0 *>(out_ptq1.data_ptr());
    if (!use_fwht128) {
        quantize_pack_ptq1_0_bf16_kernel<false, false><<<grid, 128, 0, stream>>>(sptr, nullptr, optr, n_rows, bpr);
    } else if (signs) {
        quantize_pack_ptq1_0_bf16_kernel<true, true><<<grid, 128, 0, stream>>>(sptr, signs, optr, n_rows, bpr);
    } else {
        quantize_pack_ptq1_0_bf16_kernel<true, false><<<grid, 128, 0, stream>>>(sptr, nullptr, optr, n_rows, bpr);
    }
}

void dequantize_ptq1_0_bf16(torch::Tensor w_ptq1, torch::Tensor out_bf16) {
    TORCH_CHECK(w_ptq1.is_cuda() && w_ptq1.dtype() == torch::kUInt8 && w_ptq1.is_contiguous());
    TORCH_CHECK(out_bf16.is_cuda() && out_bf16.dtype() == torch::kBFloat16 && out_bf16.is_contiguous());
    TORCH_CHECK(w_ptq1.numel() % 28 == 0);
    const int64_t nb = w_ptq1.numel() / 28;
    TORCH_CHECK(out_bf16.numel() == nb * QK_PTQ1_0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int grid = (int)((nb + 31) / 32);
    dequantize_ptq1_0_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const block_ptq1_0 *>(w_ptq1.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out_bf16.data_ptr()),
        nb
    );
}

void moe_ptq1_0_decode_bf16(
    torch::Tensor x,
    torch::Tensor w13_bank,
    torch::Tensor w2_bank,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    c10::optional<torch::Tensor> signs_in_opt,
    c10::optional<torch::Tensor> signs_down_opt,
    bool use_fwht128,
    double gate_softcap,
    double up_softcap,
    int64_t w13_mode,   // 0=subw4, 1=subw8, 2=fused_q8, 3=subw6(BLK=96), 4=subw9(BLK=288)
    int64_t w2_mode,    // 4=mixed4, 8=mixed8, 3=split_subw3, 9=split_subw9, 10=seqk_subw9, 11=seqk_subw3
    torch::Tensor q8_in,
    torch::Tensor inter_bf16,
    torch::Tensor q8_inter,
    torch::Tensor down_slot,
    torch::Tensor out,
    bool skip_quant_in = false
) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
    TORCH_CHECK(w13_bank.is_cuda() && w13_bank.dtype() == torch::kUInt8 && w13_bank.is_contiguous());
    TORCH_CHECK(w2_bank.is_cuda() && w2_bank.dtype() == torch::kUInt8 && w2_bank.is_contiguous());
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dtype() == torch::kInt32 && topk_ids.is_contiguous());
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.dtype() == torch::kFloat32 && topk_weights.is_contiguous());
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.is_contiguous());

    const int M = (int)x.size(0);
    const int H = (int)x.size(1);
    if (M == 0) return;
    const int K_top = (int)topk_ids.size(1);
    const int E = (int)w13_bank.size(0);
    const int I = (int)(w13_bank.size(1) / 2);
    TORCH_CHECK(H % QK_PTQ1_0 == 0 && I % QK_PTQ1_0 == 0);
    const int bpr_H = H / QK_PTQ1_0;
    const int bpr_I = I / QK_PTQ1_0;
    TORCH_CHECK(w13_bank.size(2) == bpr_H * 28);
    TORCH_CHECK(w2_bank.size(0) == E && w2_bank.size(1) == H && w2_bank.size(2) == bpr_I * 28);

    const float * signs_in = (use_fwht128 && signs_in_opt.has_value() && signs_in_opt->defined())
        ? signs_in_opt->contiguous().data_ptr<float>() : nullptr;
    const float * signs_down = (use_fwht128 && signs_down_opt.has_value() && signs_down_opt->defined())
        ? signs_down_opt->contiguous().data_ptr<float>() : nullptr;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const auto * x_ptr = reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr());
    const auto * w13_ptr = reinterpret_cast<const block_ptq1_0 *>(w13_bank.data_ptr());
    const auto * w2_ptr = reinterpret_cast<const block_ptq1_0 *>(w2_bank.data_ptr());
    const int32_t * ids_ptr = topk_ids.data_ptr<int32_t>();
    const float * wts_ptr = topk_weights.data_ptr<float>();
    uint8_t * q8_in_ptr = q8_in.data_ptr<uint8_t>();
    uint8_t * q8_inter_ptr = q8_inter.data_ptr<uint8_t>();
    auto * out_ptr = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    const float gcap = (float)gate_softcap;
    const float ucap = (float)up_softcap;

    // 1. Quantize x[M, H] (+ optional warp FWHT-128) -> decode Q8_128 (skip when pre-quantized).
    if (!skip_quant_in) {
        launch_quantize_q8_128_moe(x_ptr, signs_in, q8_in_ptr, bpr_H, M, false, use_fwht128, stream);
    }

    // 2. Pass 1: w13 + softcapped SwiGLU (+ optional fused FWHT-128 + Q8_128).
    if (w13_mode == 2) {
        dim3 grid((unsigned)bpr_I, (unsigned)(M * K_top));
        if (!use_fwht128) {
            moe_ptq1_0_w13_decode_fused_q8_kernel<false, false><<<grid, 256, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, nullptr, q8_inter_ptr, bpr_H, bpr_I, M, K_top, I, gcap, ucap
            );
        } else if (signs_down) {
            moe_ptq1_0_w13_decode_fused_q8_kernel<true, true><<<grid, 256, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, signs_down, q8_inter_ptr, bpr_H, bpr_I, M, K_top, I, gcap, ucap
            );
        } else {
            moe_ptq1_0_w13_decode_fused_q8_kernel<true, false><<<grid, 256, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, nullptr, q8_inter_ptr, bpr_H, bpr_I, M, K_top, I, gcap, ucap
            );
        }
    } else {
        auto * inter_ptr = reinterpret_cast<__nv_bfloat16 *>(inter_bf16.data_ptr());
        if (w13_mode == 6) {
            dim3 grid((unsigned)((I + 31) / 32), (unsigned)(M * K_top));
            moe_ptq1_0_w13_decode_bf16_kernel<64, 2, 16, true><<<grid, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, inter_ptr, bpr_H, M, K_top, I, gcap, ucap
            );
        } else if (w13_mode == 5) {
            dim3 grid((unsigned)((I + 31) / 32), (unsigned)(M * K_top));
            moe_ptq1_0_w13_decode_bf16_kernel<64, 2, 16, false><<<grid, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, inter_ptr, bpr_H, M, K_top, I, gcap, ucap
            );
        } else if (w13_mode == 7) {
            dim3 grid((unsigned)((I + 15) / 16), (unsigned)(M * K_top));
            moe_ptq1_0_w13_decode_bf16_kernel<64, 4, 16, true><<<grid, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, inter_ptr, bpr_H, M, K_top, I, gcap, ucap
            );
        } else if (w13_mode == 4) {
            dim3 grid((unsigned)((I + 31) / 32), (unsigned)(M * K_top));
            moe_ptq1_0_w13_decode_div_kernel<32, 9, 3><<<grid, 288, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, inter_ptr, bpr_H, M, K_top, I, gcap, ucap
            );
        } else if (w13_mode == 3) {
            dim3 grid((unsigned)((I + 15) / 16), (unsigned)(M * K_top));
            moe_ptq1_0_w13_decode_div_kernel<16, 6, 10><<<grid, 96, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, inter_ptr, bpr_H, M, K_top, I, gcap, ucap
            );
        } else if (w13_mode == 1) {
            dim3 grid((unsigned)((I + 7) / 8), (unsigned)(M * K_top));
            moe_ptq1_0_w13_decode_bf16_kernel<64, 8, 16, false><<<grid, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, inter_ptr, bpr_H, M, K_top, I, gcap, ucap
            );
        } else {
            dim3 grid((unsigned)((I + 15) / 16), (unsigned)(M * K_top));
            moe_ptq1_0_w13_decode_bf16_kernel<64, 4, 16, false><<<grid, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, inter_ptr, bpr_H, M, K_top, I, gcap, ucap
            );
        }
        launch_quantize_q8_128_moe(inter_ptr, signs_down, q8_inter_ptr, bpr_I, M * K_top, false, use_fwht128, stream);
    }

    // 3. Pass 2: w2 + deterministic Top-K weighted reduction -> out[M, H].
    if (w2_mode == 1 || w2_mode == 2) {
        auto * down_ptr = reinterpret_cast<__nv_bfloat16 *>(down_slot.data_ptr());
        dim3 grid((unsigned)((H + 127) / 128), (unsigned)(M * K_top));
        if (w2_mode == 1) {
            moe_ptq1_0_w2_decode_split_subw1_kernel<64, 16, true><<<grid, 64, 0, stream>>>(
                w2_ptr, q8_inter_ptr, ids_ptr, down_ptr, bpr_I, M, K_top, H
            );
        } else {
            moe_ptq1_0_w2_decode_split_subw1_kernel<64, 16, false><<<grid, 64, 0, stream>>>(
                w2_ptr, q8_inter_ptr, ids_ptr, down_ptr, bpr_I, M, K_top, H
            );
        }
        dim3 grid_red((unsigned)((H + 255) / 256), (unsigned)M);
        moe_weighted_reduce_bf16_kernel<<<grid_red, 256, 0, stream>>>(
            down_ptr, ids_ptr, wts_ptr, out_ptr, M, K_top, H
        );
    } else if (w2_mode == 13) {
        auto * down_ptr = reinterpret_cast<__nv_bfloat16 *>(down_slot.data_ptr());
        dim3 grid((unsigned)((H + 63) / 64), (unsigned)(M * K_top));
        moe_ptq1_0_w2_decode_split_div_kernel<32, 3, 10, true><<<grid, 96, 0, stream>>>(
            w2_ptr, q8_inter_ptr, ids_ptr, down_ptr, bpr_I, M, K_top, H
        );
        dim3 grid_red((unsigned)((H + 255) / 256), (unsigned)M);
        moe_weighted_reduce_bf16_kernel<<<grid_red, 256, 0, stream>>>(
            down_ptr, ids_ptr, wts_ptr, out_ptr, M, K_top, H
        );
    } else if (w2_mode == 9) {
        auto * down_ptr = reinterpret_cast<__nv_bfloat16 *>(down_slot.data_ptr());
        dim3 grid((unsigned)((H + 63) / 64), (unsigned)(M * K_top));
        moe_ptq1_0_w2_decode_split_div_kernel<32, 9, 3><<<grid, 288, 0, stream>>>(
            w2_ptr, q8_inter_ptr, ids_ptr, down_ptr, bpr_I, M, K_top, H
        );
        dim3 grid_red((unsigned)((H + 255) / 256), (unsigned)M);
        moe_weighted_reduce_bf16_kernel<<<grid_red, 256, 0, stream>>>(
            down_ptr, ids_ptr, wts_ptr, out_ptr, M, K_top, H
        );
    } else if (w2_mode == 3) {
        auto * down_ptr = reinterpret_cast<__nv_bfloat16 *>(down_slot.data_ptr());
        dim3 grid((unsigned)((H + 63) / 64), (unsigned)(M * K_top));
        moe_ptq1_0_w2_decode_split_div_kernel<32, 3, 10><<<grid, 96, 0, stream>>>(
            w2_ptr, q8_inter_ptr, ids_ptr, down_ptr, bpr_I, M, K_top, H
        );
        dim3 grid_red((unsigned)((H + 255) / 256), (unsigned)M);
        moe_weighted_reduce_bf16_kernel<<<grid_red, 256, 0, stream>>>(
            down_ptr, ids_ptr, wts_ptr, out_ptr, M, K_top, H
        );
    } else if (w2_mode == 10) {
        dim3 grid((unsigned)((H + 63) / 64), (unsigned)M);
        moe_ptq1_0_w2_decode_seqk_div_kernel<32, 9, 3><<<grid, 288, 0, stream>>>(
            w2_ptr, q8_inter_ptr, ids_ptr, wts_ptr, out_ptr, bpr_I, M, K_top, H
        );
    } else if (w2_mode == 11) {
        dim3 grid((unsigned)((H + 63) / 64), (unsigned)M);
        moe_ptq1_0_w2_decode_seqk_div_kernel<32, 3, 10><<<grid, 96, 0, stream>>>(
            w2_ptr, q8_inter_ptr, ids_ptr, wts_ptr, out_ptr, bpr_I, M, K_top, H
        );
    } else if (w2_mode == 8) {
        constexpr int ROWS = 2, KPAR = 8, SUBW = 8; // 128 threads
        dim3 grid((unsigned)((H + ROWS - 1) / ROWS), (unsigned)M);
        moe_ptq1_0_w2_decode_reduce_kernel<ROWS, KPAR, SUBW, 8><<<grid, ROWS * KPAR * SUBW, 0, stream>>>(
            w2_ptr, q8_inter_ptr, ids_ptr, wts_ptr, out_ptr, bpr_I, M, K_top, H
        );
    } else {
        constexpr int ROWS = 4, KPAR = 8, SUBW = 4; // 128 threads
        dim3 grid((unsigned)((H + ROWS - 1) / ROWS), (unsigned)M);
        moe_ptq1_0_w2_decode_reduce_kernel<ROWS, KPAR, SUBW, 8><<<grid, ROWS * KPAR * SUBW, 0, stream>>>(
            w2_ptr, q8_inter_ptr, ids_ptr, wts_ptr, out_ptr, bpr_I, M, K_top, H
        );
    }
}

void moe_ptq1_0_prefill_bf16(
    torch::Tensor x,
    torch::Tensor w13_bank,
    torch::Tensor w2_bank,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    c10::optional<torch::Tensor> signs_in_opt,
    c10::optional<torch::Tensor> signs_down_opt,
    bool use_fwht128,
    double gate_softcap,
    double up_softcap,
    int64_t bm, // 16 or 32
    torch::Tensor sorted_slot_ids,
    torch::Tensor tile_expert,
    torch::Tensor tile_start,
    torch::Tensor tile_len,
    torch::Tensor q8_in_tc,
    torch::Tensor inter_sorted,
    torch::Tensor q8_inter_tc,
    torch::Tensor down_slot,
    torch::Tensor out,
    bool skip_quant_in = false
) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
    TORCH_CHECK(w13_bank.is_cuda() && w13_bank.dtype() == torch::kUInt8 && w13_bank.is_contiguous());
    TORCH_CHECK(w2_bank.is_cuda() && w2_bank.dtype() == torch::kUInt8 && w2_bank.is_contiguous());
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dtype() == torch::kInt32 && topk_ids.is_contiguous());
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.dtype() == torch::kFloat32 && topk_weights.is_contiguous());
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.is_contiguous());
    TORCH_CHECK(bm == 16 || bm == 32, "moe_ptq1_0_prefill_bf16 supports bm in {16, 32}");

    const int M = (int)x.size(0);
    const int H = (int)x.size(1);
    if (M == 0) return;
    const int K_top = (int)topk_ids.size(1);
    const int E = (int)w13_bank.size(0);
    const int I = (int)(w13_bank.size(1) / 2);
    TORCH_CHECK(E <= 256 && H % QK_PTQ1_0 == 0 && I % QK_PTQ1_0 == 0);
    const int bpr_H = H / QK_PTQ1_0;
    const int bpr_I = I / QK_PTQ1_0;
    const int T = M * K_top;
    const int max_tiles = (int)tile_expert.size(0);
    const int req_tiles = std::min(T, (T + E * ((int)bm - 1)) / (int)bm);
    TORCH_CHECK(max_tiles >= req_tiles, "tile table too small");

    const float * signs_in = (use_fwht128 && signs_in_opt.has_value() && signs_in_opt->defined())
        ? signs_in_opt->contiguous().data_ptr<float>() : nullptr;
    const float * signs_down = (use_fwht128 && signs_down_opt.has_value() && signs_down_opt->defined())
        ? signs_down_opt->contiguous().data_ptr<float>() : nullptr;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const auto * x_ptr = reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr());
    const auto * w13_ptr = reinterpret_cast<const block_ptq1_0 *>(w13_bank.data_ptr());
    const auto * w2_ptr = reinterpret_cast<const block_ptq1_0 *>(w2_bank.data_ptr());
    const int32_t * ids_ptr = topk_ids.data_ptr<int32_t>();
    const float * wts_ptr = topk_weights.data_ptr<float>();
    int32_t * s_slots = sorted_slot_ids.data_ptr<int32_t>();
    int32_t * t_exp = tile_expert.data_ptr<int32_t>();
    int32_t * t_start = tile_start.data_ptr<int32_t>();
    int32_t * t_len = tile_len.data_ptr<int32_t>();
    uint8_t * q8_in_ptr = q8_in_tc.data_ptr<uint8_t>();
    auto * inter_ptr = reinterpret_cast<__nv_bfloat16 *>(inter_sorted.data_ptr());
    uint8_t * q8_inter_ptr = q8_inter_tc.data_ptr<uint8_t>();
    auto * down_ptr = reinterpret_cast<__nv_bfloat16 *>(down_slot.data_ptr());
    auto * out_ptr = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    const float gcap = (float)gate_softcap;
    const float ucap = (float)up_softcap;

    // 1. Build routing tile table (1 CTA, graph-safe).
    moe_build_tile_table_kernel<<<1, 256, 0, stream>>>(
        ids_ptr, s_slots, t_exp, t_start, t_len, T, E, (int)bm, max_tiles
    );

    // 2. Quantize x[M, H] (+ optional warp FWHT-128) -> TC-packed Q8_128 (skip when pre-quantized).
    if (!skip_quant_in) {
        launch_quantize_q8_128_moe(x_ptr, signs_in, q8_in_ptr, bpr_H, M, true, use_fwht128, stream);
    }

    // 3. Pass 1: Grouped-MoE w13 + softcapped SwiGLU -> inter_sorted[T, I].
    if (bpr_H <= 24) {
        dim3 grid1_ri((unsigned)((2 * I + 63) / 64), (unsigned)max_tiles);
        const size_t smem1 = (size_t)64 * (size_t)bpr_H * 28;
        if (bm == 16) {
            moe_ptq1_0_slab_w13_kernel<16, 64, 6><<<grid1_ri, 128, smem1, stream>>>(
                w13_ptr, q8_in_ptr, s_slots, t_exp, t_start, t_len, inter_ptr,
                bpr_H, M, K_top, I, gcap, ucap
            );
        } else {
            moe_ptq1_0_slab_w13_kernel<32, 64, 4><<<grid1_ri, 128, smem1, stream>>>(
                w13_ptr, q8_in_ptr, s_slots, t_exp, t_start, t_len, inter_ptr,
                bpr_H, M, K_top, I, gcap, ucap
            );
        }
    } else {
        dim3 grid1((unsigned)max_tiles, (unsigned)((2 * I + 63) / 64));
        if (bm == 16) {
            moe_ptq1_0_tc128_gemm_kernel<16, true><<<grid1, 128, 0, stream>>>(
                w13_ptr, q8_in_ptr, s_slots, t_exp, t_start, t_len, inter_ptr,
                bpr_H, M, K_top, I, gcap, ucap
            );
        } else {
            moe_ptq1_0_tc128_gemm_kernel<32, true><<<grid1, 128, 0, stream>>>(
                w13_ptr, q8_in_ptr, s_slots, t_exp, t_start, t_len, inter_ptr,
                bpr_H, M, K_top, I, gcap, ucap
            );
        }
    }

    // 4. Quantize inter_sorted[T, I] (+ optional warp FWHT-128) -> TC-packed Q8_128.
    launch_quantize_q8_128_moe(inter_ptr, signs_down, q8_inter_ptr, bpr_I, T, true, use_fwht128, stream);

    // 5. Pass 2: Grouped-MoE w2 -> down_slot[T, H].
    if (bpr_I <= 16) {
        dim3 grid2_ri((unsigned)((H + 63) / 64), (unsigned)max_tiles);
        const size_t smem2 = (size_t)64 * (size_t)bpr_I * 28;
        if (bm == 16) {
            moe_ptq1_0_slab_w2_bulk_kernel<16, 64, 6, 3><<<grid2_ri, 128, smem2, stream>>>(
                w2_ptr, q8_inter_ptr, s_slots, t_exp, t_start, t_len, down_ptr,
                bpr_I, T, H
            );
        } else {
            moe_ptq1_0_slab_w2_bulk_kernel<32, 64, 3, 3><<<grid2_ri, 128, smem2, stream>>>(
                w2_ptr, q8_inter_ptr, s_slots, t_exp, t_start, t_len, down_ptr,
                bpr_I, T, H
            );
        }
    } else {
        dim3 grid2((unsigned)max_tiles, (unsigned)((H + 63) / 64));
        if (bm == 16) {
            moe_ptq1_0_tc128_gemm_kernel<16, false><<<grid2, 128, 0, stream>>>(
                w2_ptr, q8_inter_ptr, s_slots, t_exp, t_start, t_len, down_ptr,
                bpr_I, T, K_top, H, gcap, ucap
            );
        } else {
            moe_ptq1_0_tc128_gemm_kernel<32, false><<<grid2, 128, 0, stream>>>(
                w2_ptr, q8_inter_ptr, s_slots, t_exp, t_start, t_len, down_ptr,
                bpr_I, T, K_top, H, gcap, ucap
            );
        }
    }

    // 6. Deterministic weighted Top-K reduction -> out[M, H].
    dim3 grid_red((unsigned)((H + 255) / 256), (unsigned)M);
    moe_weighted_reduce_bf16_kernel<<<grid_red, 256, 0, stream>>>(
        down_ptr, ids_ptr, wts_ptr, out_ptr, M, K_top, H
    );
}

// Phase 3.5 surgical graft onto Base_P1 contiguous-slab prefill kernels:
//   mode_flags bitmask:
//     bit 0 (1): PreferredSharedMemoryCarveout = MaxShared (100 KiB SMEM on SM87)
//     bit 1 (2): V3 Adaptive 16/32 tile bucketing (1..16 -> BM=16, 17+ -> BM=32)
//     bit 2 (4): V4 Fused FP32 atomicAdd epilogue (eliminates down_slot[T, H] I/O & VRAM)
void moe_ptq1_0_prefill_v35_bf16(
    torch::Tensor x,
    torch::Tensor w13_bank,
    torch::Tensor w2_bank,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    c10::optional<torch::Tensor> signs_in_opt,
    c10::optional<torch::Tensor> signs_down_opt,
    bool use_fwht128,
    double gate_softcap,
    double up_softcap,
    int64_t bm,
    int64_t mode_flags,
    torch::Tensor sorted_slot_ids,
    torch::Tensor t16_expert,
    torch::Tensor t16_start,
    torch::Tensor t16_len,
    torch::Tensor t32_expert,
    torch::Tensor t32_start,
    torch::Tensor t32_len,
    torch::Tensor q8_in_tc,
    torch::Tensor inter_sorted,
    torch::Tensor q8_inter_tc,
    torch::Tensor reduce_buf,
    torch::Tensor out,
    bool skip_quant_in = false
) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
    TORCH_CHECK(w13_bank.is_cuda() && w13_bank.dtype() == torch::kUInt8 && w13_bank.is_contiguous());
    TORCH_CHECK(w2_bank.is_cuda() && w2_bank.dtype() == torch::kUInt8 && w2_bank.is_contiguous());
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dtype() == torch::kInt32 && topk_ids.is_contiguous());
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.dtype() == torch::kFloat32 && topk_weights.is_contiguous());
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.is_contiguous());

    const int M = (int)x.size(0);
    const int H = (int)x.size(1);
    if (M == 0) return;
    const int K_top = (int)topk_ids.size(1);
    const int E = (int)w13_bank.size(0);
    const int I = (int)(w13_bank.size(1) / 2);
    const int bpr_H = H / QK_PTQ1_0;
    const int bpr_I = I / QK_PTQ1_0;
    const int T = M * K_top;
    TORCH_CHECK(E <= 256 && H % QK_PTQ1_0 == 0 && I % QK_PTQ1_0 == 0);
    TORCH_CHECK(bpr_H <= 24 && bpr_I <= 16, "moe_ptq1_0_prefill_v35_bf16 requires slab-compatible bpr_H<=24, bpr_I<=16");

    const bool use_max_shared = (mode_flags & 1) != 0;
    const bool use_adaptive   = (mode_flags & 2) != 0;
    TORCH_CHECK((mode_flags & 4) == 0, "V4 atomic reduce is only supported on B4b_10 layout");
    if (use_max_shared) ensure_slab_max_shared();

    const int max_t16 = (int)t16_expert.size(0);
    const int max_t32 = (int)t32_expert.size(0);
    if (use_adaptive) {
        TORCH_CHECK(max_t16 >= std::min(E, T), "t16 table too small");
        TORCH_CHECK(max_t32 >= std::max(1, T / 17), "t32 table too small");
    } else {
        TORCH_CHECK(bm == 16 || bm == 32, "fixed mode requires bm in {16, 32}");
        const int req = std::min(T, (T + E * ((int)bm - 1)) / (int)bm);
        TORCH_CHECK(((bm == 16) ? max_t16 : max_t32) >= req, "fixed tile table too small");
    }
    TORCH_CHECK(reduce_buf.is_cuda() && reduce_buf.dtype() == torch::kBFloat16 && reduce_buf.is_contiguous());
    TORCH_CHECK(reduce_buf.numel() >= (int64_t)T * H, "down_slot buffer too small");

    const float * signs_in = (use_fwht128 && signs_in_opt.has_value() && signs_in_opt->defined())
        ? signs_in_opt->contiguous().data_ptr<float>() : nullptr;
    const float * signs_down = (use_fwht128 && signs_down_opt.has_value() && signs_down_opt->defined())
        ? signs_down_opt->contiguous().data_ptr<float>() : nullptr;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const auto * x_ptr = reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr());
    const auto * w13_ptr = reinterpret_cast<const block_ptq1_0 *>(w13_bank.data_ptr());
    const auto * w2_ptr = reinterpret_cast<const block_ptq1_0 *>(w2_bank.data_ptr());
    const int32_t * ids_ptr = topk_ids.data_ptr<int32_t>();
    const float * wts_ptr = topk_weights.data_ptr<float>();
    int32_t * s_slots = sorted_slot_ids.data_ptr<int32_t>();
    int32_t * t16_e = t16_expert.data_ptr<int32_t>();
    int32_t * t16_s = t16_start.data_ptr<int32_t>();
    int32_t * t16_l = t16_len.data_ptr<int32_t>();
    int32_t * t32_e = t32_expert.data_ptr<int32_t>();
    int32_t * t32_s = t32_start.data_ptr<int32_t>();
    int32_t * t32_l = t32_len.data_ptr<int32_t>();
    uint8_t * q8_in_ptr = q8_in_tc.data_ptr<uint8_t>();
    auto * inter_ptr = reinterpret_cast<__nv_bfloat16 *>(inter_sorted.data_ptr());
    uint8_t * q8_inter_ptr = q8_inter_tc.data_ptr<uint8_t>();
    auto * out_ptr = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    const float gcap = (float)gate_softcap;
    const float ucap = (float)up_softcap;

    // 1. Build tile table(s)
    if (use_adaptive) {
        moe_build_adaptive_tile_table_16_32_kernel<<<1, 256, 0, stream>>>(
            ids_ptr, s_slots, t16_e, t16_s, t16_l, t32_e, t32_s, t32_l,
            T, E, max_t16, max_t32
        );
    } else if (bm == 16) {
        moe_build_tile_table_kernel<<<1, 256, 0, stream>>>(
            ids_ptr, s_slots, t16_e, t16_s, t16_l, T, E, 16, max_t16
        );
    } else {
        moe_build_tile_table_kernel<<<1, 256, 0, stream>>>(
            ids_ptr, s_slots, t32_e, t32_s, t32_l, T, E, 32, max_t32
        );
    }

    // 2. Quantize x[M, H] -> TC-packed Q8_128
    if (!skip_quant_in) {
        launch_quantize_q8_128_moe(x_ptr, signs_in, q8_in_ptr, bpr_H, M, true, use_fwht128, stream);
    }

    // 3. Pass 1: Base_P1 contiguous-slab w13 + softcapped SwiGLU -> inter_sorted[T, I]
    const size_t smem1 = (size_t)64 * (size_t)bpr_H * 28;
    const unsigned grid1_x = (unsigned)((2 * I + 63) / 64);
    if (use_adaptive || bm == 32) {
        dim3 grid1_32(grid1_x, (unsigned)max_t32);
        moe_ptq1_0_slab_w13_kernel<32, 64, 4><<<grid1_32, 128, smem1, stream>>>(
            w13_ptr, q8_in_ptr, s_slots, t32_e, t32_s, t32_l, inter_ptr,
            bpr_H, M, K_top, I, gcap, ucap
        );
    }
    if (use_adaptive || bm == 16) {
        dim3 grid1_16(grid1_x, (unsigned)max_t16);
        moe_ptq1_0_slab_w13_kernel<16, 64, 6><<<grid1_16, 128, smem1, stream>>>(
            w13_ptr, q8_in_ptr, s_slots, t16_e, t16_s, t16_l, inter_ptr,
            bpr_H, M, K_top, I, gcap, ucap
        );
    }

    // 4. Quantize inter_sorted[T, I] -> TC-packed Q8_128
    launch_quantize_q8_128_moe(inter_ptr, signs_down, q8_inter_ptr, bpr_I, T, true, use_fwht128, stream);

    // 5. Pass 2: Base_P1 contiguous-slab w2 + deterministic weighted Top-K reduce
    const size_t smem2 = (size_t)64 * (size_t)bpr_I * 28;
    const unsigned grid2_x = (unsigned)((H + 63) / 64);
    auto * down_ptr = reinterpret_cast<__nv_bfloat16 *>(reduce_buf.data_ptr());
    if (use_adaptive || bm == 32) {
        dim3 grid2_32(grid2_x, (unsigned)max_t32);
        moe_ptq1_0_slab_w2_bulk_kernel<32, 64, 3, 3><<<grid2_32, 128, smem2, stream>>>(
            w2_ptr, q8_inter_ptr, s_slots, t32_e, t32_s, t32_l, down_ptr,
            bpr_I, T, H
        );
    }
    if (use_adaptive || bm == 16) {
        dim3 grid2_16(grid2_x, (unsigned)max_t16);
        moe_ptq1_0_slab_w2_bulk_kernel<16, 64, 6, 3><<<grid2_16, 128, smem2, stream>>>(
            w2_ptr, q8_inter_ptr, s_slots, t16_e, t16_s, t16_l, down_ptr,
            bpr_I, T, H
        );
    }
    dim3 grid_red((unsigned)((H + 255) / 256), (unsigned)M);
    moe_weighted_reduce_bf16_kernel<<<grid_red, 256, 0, stream>>>(
        down_ptr, ids_ptr, wts_ptr, out_ptr, M, K_top, H
    );
}


// ===========================================================================
// v3.4 SM87 Production Kernels (Principle 14 clean, original engineering):
//   1. B5a 4-warp Blelloch/shuffle tile table builder (2.7x faster, bit-exact)
//   2. Zero-expansion B4b_10 export-time GPU repacker (+0 B VRAM)
//   3. B4b_10 Decode kernels (per-M silicon winners: M=1 i75, M=2 i100 tight_reg
//      32w/SM or i0 low-power, M=3 i50, M=6 w13:8B/w2:10B i100, M=4/5/7/8 & W=8 i0)
//   4. B4b_10 Zero-LUT Fast Prefill (B4b10_imad_hoist: 0 B LUT SMEM, hoisted
//      db0/db1 + b47 LDGs, 0.0 bit-exact vs stock B0_prefill)
// ===========================================================================
namespace v34_b4b10 {

constexpr int B4_CHUNK_U4 = 104; // 3*32 uint4 (1536B) + 32 uint32 (128B) = 1664B

__device__ __forceinline__ uint32_t mul3_imad(const uint32_t v) {
    uint32_t w;
    asm("mad.lo.u32 %0, %1, 3, 0;" : "=r"(w) : "r"(v));
    return w;
}

template <bool USE_IMAD>
__device__ __forceinline__ uint32_t mul3_pipe(const uint32_t v) {
    if constexpr (USE_IMAD) return mul3_imad(v);
    else                    return mul3_iadd3(v);
}

template <int IMAD_PCT>
constexpr bool imad_for_idx(const int idx) {
    if constexpr (IMAD_PCT <= 0)   return false;
    if constexpr (IMAD_PCT >= 100) return true;
    return (idx & 3) != 0; // IMAD_PCT == 75
}

template <bool USE_IMAD>
__device__ __forceinline__ uint32_t trit_step_pipe(uint32_t & vlo, uint32_t & vhi) {
    const uint32_t wlo = mul3_pipe<USE_IMAD>(vlo);
    const uint32_t whi = mul3_pipe<USE_IMAD>(vhi);
    vlo = wlo & 0x00FF00FFu;
    vhi = whi & 0x00FF00FFu;
    return __byte_perm(wlo, whi, 0x7531);
}

template <bool USE_IMAD>
__device__ __forceinline__ uint32_t trit_last_pipe(const uint32_t vlo, const uint32_t vhi) {
    const uint32_t wlo = mul3_pipe<USE_IMAD>(vlo);
    const uint32_t whi = mul3_pipe<USE_IMAD>(vhi);
    return __byte_perm(wlo, whi, 0x7531);
}

__device__ __forceinline__ void init_b4b_lut_cta(uint32_t (&sm_lut)[256]) {
    for (int b = threadIdx.x; b < 256; b += blockDim.x) {
        uint32_t v = (uint32_t)b;
        uint32_t w0 = v * 3u; v = w0 & 0xFFu;
        uint32_t w1 = v * 3u; uint32_t u0 = (w1 >> 8) & 3u; v = w1 & 0xFFu;
        uint32_t w2 = v * 3u; uint32_t u1 = (w2 >> 8) & 3u; v = w2 & 0xFFu;
        uint32_t w3 = v * 3u; uint32_t u2 = (w3 >> 8) & 3u; v = w3 & 0xFFu;
        uint32_t w4 = v * 3u; uint32_t u3 = (w4 >> 8) & 3u;
        sm_lut[b] = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
    }
}

template <bool USE_IMAD>
__device__ __forceinline__ uint32_t b4b_carry4(const uint32_t pk) {
    const uint32_t vlo = __byte_perm(pk, 0, 0x4140);
    const uint32_t vhi = __byte_perm(pk, 0, 0x4342);
    return trit_last_pipe<USE_IMAD>(vlo, vhi);
}

__device__ __forceinline__ uint32_t b4b_carry4_stock(const uint32_t pk) {
    const uint32_t vlo = __byte_perm(pk, 0, 0x4140);
    const uint32_t vhi = __byte_perm(pk, 0, 0x4342);
    return ptq1_0_trit_last(vlo, vhi);
}

__device__ __forceinline__ void decode_2bytes_4consec_imad(
    uint32_t v, uint32_t & a_lo, uint32_t & a_hi
) {
    const uint32_t w0 = mul3_imad(v); v = w0 & 0x00FF00FFu;
    const uint32_t w1 = mul3_imad(v); v = w1 & 0x00FF00FFu;
    const uint32_t w2 = mul3_imad(v); v = w2 & 0x00FF00FFu;
    const uint32_t w3 = mul3_imad(v); v = w3 & 0x00FF00FFu;
    const uint32_t w4 = mul3_imad(v);
    const uint32_t p12 = __byte_perm(w1, w2, 0x7351);
    const uint32_t p34 = __byte_perm(w3, w4, 0x7351);
    a_lo = __byte_perm(p12, p34, 0x5410);
    a_hi = __byte_perm(p12, p34, 0x7632);
}

// ---------------------------------------------------------------------------
// 1. B5a 4-Warp Blelloch / Shuffle Tile Table Builder (E <= 128)
// ---------------------------------------------------------------------------
__device__ __forceinline__ int warp_inclusive_scan(int v, const int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}

__launch_bounds__(128, 1)
__global__ void b5a_build_tile_table_fast_kernel(
    const int32_t * __restrict__ topk_ids,
    int32_t * __restrict__ sorted_slot_ids,
    int32_t * __restrict__ tile_expert,
    int32_t * __restrict__ tile_start,
    int32_t * __restrict__ tile_len,
    const int T, const int E, const int BM, const int max_tiles
) {
    __shared__ int32_t sm_counts[128];
    __shared__ int32_t sm_write_ptr[128];
    __shared__ int32_t sm_warp_c[4];
    __shared__ int32_t sm_warp_nt[4];
    __shared__ int32_t sm_total_tiles;

    const int th = threadIdx.x;
    const int wid = th >> 5;
    const int lane = th & 31;

    sm_counts[th] = 0;
    __syncthreads();

    const int active_T = T;

    for (int t = th; t < active_T; t += 128) {
        const int e = topk_ids[t];
        if (static_cast<uint32_t>(e) < static_cast<uint32_t>(E)) {
            atomicAdd(&sm_counts[e], 1);
        }
    }
    __syncthreads();

    const int c = (th < E) ? sm_counts[th] : 0;
    const int nt = (c + BM - 1) / BM;
    const int sc_w = warp_inclusive_scan(c, lane);
    const int snt_w = warp_inclusive_scan(nt, lane);
    if (lane == 31) {
        sm_warp_c[wid] = sc_w;
        sm_warp_nt[wid] = snt_w;
    }
    __syncthreads();

    if (wid == 0) {
        int wc = (lane < 4) ? sm_warp_c[lane] : 0;
        int wnt = (lane < 4) ? sm_warp_nt[lane] : 0;
        int wc_in = wc, wnt_in = wnt;
#pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            const int n1 = __shfl_up_sync(0xFFFFFFFFu, wc, off);
            const int n2 = __shfl_up_sync(0xFFFFFFFFu, wnt, off);
            if (lane >= off) { wc += n1; wnt += n2; }
        }
        if (lane < 4) {
            sm_warp_c[lane] = wc - wc_in;
            sm_warp_nt[lane] = wnt - wnt_in;
        }
        if (lane == 3) sm_total_tiles = wnt;
    }
    __syncthreads();

    const int s0 = (sc_w - c) + sm_warp_c[wid];
    const int t0 = (snt_w - nt) + sm_warp_nt[wid];
    if (th < E) sm_write_ptr[th] = s0;
    __syncthreads();

    const int num_tiles = sm_total_tiles;
    if (th < E) {
        for (int ti = 0; ti < nt; ++ti) {
            const int len = min(BM, c - ti * BM);
            tile_expert[t0 + ti] = th;
            tile_start[t0 + ti] = s0 + ti * BM;
            tile_len[t0 + ti] = len;
        }
    }
    for (int t = num_tiles + th; t < max_tiles; t += 128) {
        tile_expert[t] = -1;
        tile_start[t] = 0;
        tile_len[t] = 0;
    }

    for (int t = th; t < active_T; t += 128) {
        const int e = topk_ids[t];
        if (static_cast<uint32_t>(e) < static_cast<uint32_t>(E)) {
            const int pos = atomicAdd(&sm_write_ptr[e], 1);
            sorted_slot_ids[pos] = t;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Zero-Expansion Export-Time GPU Repacker (B4b_10: +0 B VRAM)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void decode_block_trits(const block_ptq1_0 & blk, uint8_t (&u)[128]) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        uint32_t v = blk.qs[j];
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            uint32_t w = v * 3u;
            u[j + t * 16] = (uint8_t)((w >> 8) & 3u);
            v = w & 0xFFu;
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t v = blk.qs[16 + j];
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            uint32_t w = v * 3u;
            u[80 + j + t * 8] = (uint8_t)((w >> 8) & 3u);
            v = w & 0xFFu;
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint32_t v = blk.qh[j];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint32_t w = v * 3u;
            u[120 + j + t * 2] = (uint8_t)((w >> 8) & 3u);
            v = w & 0xFFu;
        }
    }
}

__device__ __forceinline__ void encode_b4b10_26bytes(const block_ptq1_0 & src, uint8_t (&dst)[26]) {
    uint8_t u[128];
    decode_block_trits(src, u);
#pragma unroll
    for (int i = 0; i < 16; ++i) dst[i] = src.qs[i];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t c = u[112 + k];
        const int base = 80 + 4 * k;
        const uint32_t s = c * 81u + u[base] * 27u + u[base + 1] * 9u + u[base + 2] * 3u + u[base + 3];
        dst[16 + k] = (uint8_t)((s * 256u + 242u) / 243u);
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int base = 120 + 4 * k;
        const uint32_t s = u[base] * 27u + u[base + 1] * 9u + u[base + 2] * 3u + u[base + 3];
        dst[24 + k] = (uint8_t)((s * 256u + 242u) / 243u);
    }
}

template <int SUBW>
__launch_bounds__(128, 4)
__global__ void repack_b4b10_kernel(
    const block_ptq1_0 * __restrict__ src_bank,
    uint8_t * __restrict__ dst_q26,
    uint32_t * __restrict__ dst_scales,
    const int E, const int n_pairs, const int bpr
) {
    constexpr int PAIRS_PER_WARP = 32 / SUBW;
    const int num_wtiles = n_pairs / PAIRS_PER_WARP;
    const int iters = bpr / SUBW;

    const int lane = threadIdx.x & 31;
    const int warp_global = (blockIdx.x * 4) + (threadIdx.x >> 5);
    const int64_t total_chunks = (int64_t)E * num_wtiles * iters;
    if (warp_global >= total_chunks) return;

    const int it = warp_global % iters;
    const int rem = warp_global / iters;
    const int wtile = rem % num_wtiles;
    const int e = rem / num_wtiles;

    const int sub = lane / SUBW;
    const int slane = lane - sub * SUBW;
    const int rp = wtile * PAIRS_PER_WARP + sub;
    const int kb = it * SUBW + slane;

    const int64_t exp_stride = (int64_t)(2 * n_pairs) * bpr;
    const block_ptq1_0 b0 = src_bank[(int64_t)e * exp_stride + (int64_t)(2 * rp + 0) * bpr + kb];
    const block_ptq1_0 b1 = src_bank[(int64_t)e * exp_stride + (int64_t)(2 * rp + 1) * bpr + kb];

    uint8_t p0[26], p1[26];
    encode_b4b10_26bytes(b0, p0);
    encode_b4b10_26bytes(b1, p1);

    uint8_t * chunk_base = dst_q26 + (int64_t)warp_global * (B4_CHUNK_U4 * 16);
    uint4 * w0_dst = reinterpret_cast<uint4 *>(chunk_base + 0);
    uint4 * w1_dst = reinterpret_cast<uint4 *>(chunk_base + 512);
    uint4 * w2_dst = reinterpret_cast<uint4 *>(chunk_base + 1024);
    uint32_t * w3_dst = reinterpret_cast<uint32_t *>(chunk_base + 1536);

    uint4 v0, v1, v2;
    memcpy(&v0, p0, 16);
    memcpy(&v1, p1, 16);
    uint32_t tmp2[4];
    memcpy(&tmp2[0], p0 + 16, 8);
    memcpy(&tmp2[2], p1 + 16, 8);
    v2 = make_uint4(tmp2[0], tmp2[1], tmp2[2], tmp2[3]);

    const uint32_t v3 = (uint32_t)p0[24] | ((uint32_t)p0[25] << 8)
                      | ((uint32_t)p1[24] << 16) | ((uint32_t)p1[25] << 24);
    const uint32_t sc = (uint32_t)__half_as_ushort(b0.d) | ((uint32_t)__half_as_ushort(b1.d) << 16);

    w0_dst[lane] = v0;
    w1_dst[lane] = v1;
    w2_dst[lane] = v2;
    w3_dst[lane] = v3;
    dst_scales[(int64_t)warp_global * 32 + lane] = sc;
}

// ---------------------------------------------------------------------------
// 3. B4b_10 Decode Kernels (Exact SM87 Silicon Winners)
// ---------------------------------------------------------------------------
template <int N, int IMAD_PCT>
__device__ __forceinline__ void b4b10_dot2_n_core(
    const uint8_t * __restrict__ chunk_base,
    const uint32_t * __restrict__ sc_base,
    const uint32_t * __restrict__ sm_lut,
    const int4 * __restrict__ q8_base,
    const float2 * __restrict__ db_base,
    const int (&rkb)[N],
    float (&sg)[N],
    float (&su)[N],
    const int lane
) {
    const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(chunk_base + 0) + lane);
    const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(chunk_base + 512) + lane);
    const uint4 w2 = __ldg(reinterpret_cast<const uint4 *>(chunk_base + 1024) + lane);
    const uint32_t w3 = __ldg(reinterpret_cast<const uint32_t *>(chunk_base + 1536) + lane);
    const uint32_t sc = __ldg(sc_base + lane);
    const float d0 = __half2float(__ushort_as_half((unsigned short)(sc & 0xFFFFu)));
    const float d1 = __half2float(__ushort_as_half((unsigned short)(sc >> 16)));

    int sumi_g[N], sumi_u[N];
#pragma unroll
    for (int j = 0; j < N; ++j) { sumi_g[j] = 0; sumi_u[j] = 0; }

    uint32_t vlo[2][4], vhi[2][4];
    const uint32_t p0[4] = {w0.x, w0.y, w0.z, w0.w};
    const uint32_t p1[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        vlo[0][g] = __byte_perm(p0[g], 0, 0x4140);
        vhi[0][g] = __byte_perm(p0[g], 0, 0x4342);
        vlo[1][g] = __byte_perm(p1[g], 0, 0x4140);
        vhi[1][g] = __byte_perm(p1[g], 0, 0x4342);
    }
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        const uint32_t qg0 = (t < 4) ? trit_step_pipe<imad_for_idx<IMAD_PCT>(0)>(vlo[0][0], vhi[0][0]) : trit_last_pipe<imad_for_idx<IMAD_PCT>(0)>(vlo[0][0], vhi[0][0]);
        const uint32_t qg1 = (t < 4) ? trit_step_pipe<imad_for_idx<IMAD_PCT>(1)>(vlo[0][1], vhi[0][1]) : trit_last_pipe<imad_for_idx<IMAD_PCT>(1)>(vlo[0][1], vhi[0][1]);
        const uint32_t qg2 = (t < 4) ? trit_step_pipe<imad_for_idx<IMAD_PCT>(2)>(vlo[0][2], vhi[0][2]) : trit_last_pipe<imad_for_idx<IMAD_PCT>(2)>(vlo[0][2], vhi[0][2]);
        const uint32_t qg3 = (t < 4) ? trit_step_pipe<imad_for_idx<IMAD_PCT>(3)>(vlo[0][3], vhi[0][3]) : trit_last_pipe<imad_for_idx<IMAD_PCT>(3)>(vlo[0][3], vhi[0][3]);
        const uint32_t qu0 = (t < 4) ? trit_step_pipe<imad_for_idx<IMAD_PCT>(4)>(vlo[1][0], vhi[1][0]) : trit_last_pipe<imad_for_idx<IMAD_PCT>(4)>(vlo[1][0], vhi[1][0]);
        const uint32_t qu1 = (t < 4) ? trit_step_pipe<imad_for_idx<IMAD_PCT>(5)>(vlo[1][1], vhi[1][1]) : trit_last_pipe<imad_for_idx<IMAD_PCT>(5)>(vlo[1][1], vhi[1][1]);
        const uint32_t qu2 = (t < 4) ? trit_step_pipe<imad_for_idx<IMAD_PCT>(6)>(vlo[1][2], vhi[1][2]) : trit_last_pipe<imad_for_idx<IMAD_PCT>(6)>(vlo[1][2], vhi[1][2]);
        const uint32_t qu3 = (t < 4) ? trit_step_pipe<imad_for_idx<IMAD_PCT>(7)>(vlo[1][3], vhi[1][3]) : trit_last_pipe<imad_for_idx<IMAD_PCT>(7)>(vlo[1][3], vhi[1][3]);
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int4 u = __ldg(q8_base + rkb[j] * 8 + t);
            sumi_g[j] = dp4a_us(qg0, u.x, sumi_g[j]); sumi_g[j] = dp4a_us(qg1, u.y, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg2, u.z, sumi_g[j]); sumi_g[j] = dp4a_us(qg3, u.w, sumi_g[j]);
            sumi_u[j] = dp4a_us(qu0, u.x, sumi_u[j]); sumi_u[j] = dp4a_us(qu1, u.y, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu2, u.z, sumi_u[j]); sumi_u[j] = dp4a_us(qu3, u.w, sumi_u[j]);
        }
    }

    // Plane 5
    {
        const uint32_t qg0 = sm_lut[w2.x & 0xFFu], qg1 = sm_lut[(w2.x >> 8) & 0xFFu];
        const uint32_t qg2 = sm_lut[(w2.x >> 16) & 0xFFu], qg3 = sm_lut[w2.x >> 24];
        const uint32_t qu0 = sm_lut[w2.z & 0xFFu], qu1 = sm_lut[(w2.z >> 8) & 0xFFu];
        const uint32_t qu2 = sm_lut[(w2.z >> 16) & 0xFFu], qu3 = sm_lut[w2.z >> 24];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int4 u5 = __ldg(q8_base + rkb[j] * 8 + 5);
            sumi_g[j] = dp4a_us(qg0, u5.x, sumi_g[j]); sumi_g[j] = dp4a_us(qg1, u5.y, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg2, u5.z, sumi_g[j]); sumi_g[j] = dp4a_us(qg3, u5.w, sumi_g[j]);
            sumi_u[j] = dp4a_us(qu0, u5.x, sumi_u[j]); sumi_u[j] = dp4a_us(qu1, u5.y, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu2, u5.z, sumi_u[j]); sumi_u[j] = dp4a_us(qu3, u5.w, sumi_u[j]);
        }
    }

    // Plane 6
    {
        const uint32_t qg0 = sm_lut[w2.y & 0xFFu], qg1 = sm_lut[(w2.y >> 8) & 0xFFu];
        const uint32_t qg2 = sm_lut[(w2.y >> 16) & 0xFFu], qg3 = sm_lut[w2.y >> 24];
        const uint32_t qu0 = sm_lut[w2.w & 0xFFu], qu1 = sm_lut[(w2.w >> 8) & 0xFFu];
        const uint32_t qu2 = sm_lut[(w2.w >> 16) & 0xFFu], qu3 = sm_lut[w2.w >> 24];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int4 u6 = __ldg(q8_base + rkb[j] * 8 + 6);
            sumi_g[j] = dp4a_us(qg0, u6.x, sumi_g[j]); sumi_g[j] = dp4a_us(qg1, u6.y, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg2, u6.z, sumi_g[j]); sumi_g[j] = dp4a_us(qg3, u6.w, sumi_g[j]);
            sumi_u[j] = dp4a_us(qu0, u6.x, sumi_u[j]); sumi_u[j] = dp4a_us(qu1, u6.y, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu2, u6.z, sumi_u[j]); sumi_u[j] = dp4a_us(qu3, u6.w, sumi_u[j]);
        }
    }

    // Plane 7
    {
        const uint32_t qg0 = b4b_carry4<imad_for_idx<IMAD_PCT>(0)>(w2.x);
        const uint32_t qg1 = b4b_carry4<imad_for_idx<IMAD_PCT>(1)>(w2.y);
        const uint32_t qu0 = b4b_carry4<imad_for_idx<IMAD_PCT>(2)>(w2.z);
        const uint32_t qu1 = b4b_carry4<imad_for_idx<IMAD_PCT>(3)>(w2.w);
        const uint32_t qg2 = sm_lut[w3 & 0xFFu];
        const uint32_t qg3 = sm_lut[(w3 >> 8) & 0xFFu];
        const uint32_t qu2 = sm_lut[(w3 >> 16) & 0xFFu];
        const uint32_t qu3 = sm_lut[w3 >> 24];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int4 u7 = __ldg(q8_base + rkb[j] * 8 + 7);
            const float2 db = __ldg(db_base + rkb[j]);
            sumi_g[j] = dp4a_us(qg0, u7.x, sumi_g[j]); sumi_g[j] = dp4a_us(qg1, u7.y, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg2, u7.z, sumi_g[j]); sumi_g[j] = dp4a_us(qg3, u7.w, sumi_g[j]);
            sumi_u[j] = dp4a_us(qu0, u7.x, sumi_u[j]); sumi_u[j] = dp4a_us(qu1, u7.y, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu2, u7.z, sumi_u[j]); sumi_u[j] = dp4a_us(qu3, u7.w, sumi_u[j]);
            sg[j] = __fmaf_rn(d0, __fmaf_rn(db.x, (float)sumi_g[j], db.y), sg[j]);
            su[j] = __fmaf_rn(d1, __fmaf_rn(db.x, (float)sumi_u[j], db.y), su[j]);
        }
    }
}

template <int N, int IMAD_PCT, bool IS_GROUPED>
__device__ __forceinline__ void b4b10_w13_run_n(
    const uint8_t * __restrict__ q26_base,
    const uint32_t * __restrict__ sc_base,
    const uint32_t * __restrict__ sm_lut,
    const int4 * __restrict__ q8_base,
    const float2 * __restrict__ db_base,
    const int32_t * __restrict__ sorted_slot_ids,
    __nv_bfloat16 * __restrict__ inter_out,
    const int start_or_slot, const int lane, const int row,
    const int bpr_H, const int K_top, const int I,
    const float gate_cap, const float up_cap
) {
    const int slane = lane & 1;
    const int iters = bpr_H >> 1;
    int rkb[N];
    float sg[N], su[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int s = IS_GROUPED ? sorted_slot_ids[start_or_slot + j] : start_or_slot;
        rkb[j] = (s / K_top) * bpr_H + slane;
        sg[j] = 0.0f; su[j] = 0.0f;
    }
    const uint8_t * qp = q26_base;
    const uint32_t * sp = sc_base;
#pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        b4b10_dot2_n_core<N, IMAD_PCT>(qp, sp, sm_lut, q8_base, db_base, rkb, sg, su, lane);
        qp += B4_CHUNK_U4 * 16;
        sp += 32;
#pragma unroll
        for (int j = 0; j < N; ++j) rkb[j] += 2;
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
        sg[j] += __shfl_xor_sync(0xFFFFFFFFu, sg[j], 1, 2);
        su[j] += __shfl_xor_sync(0xFFFFFFFFu, su[j], 1, 2);
        if (slane == 0) {
            const int s = IS_GROUPED ? sorted_slot_ids[start_or_slot + j] : start_or_slot;
            inter_out[(int64_t)s * I + row] = __float2bfloat16(eval_swiglu(sg[j], su[j], gate_cap, up_cap));
        }
    }
}

template <int MAX_N, int IMAD_PCT, bool IS_GROUPED, int MIN_BLKS>
__launch_bounds__(64, MIN_BLKS)
__global__ void b4b10_w13_kernel(
    const uint8_t * __restrict__ w13_q26,
    const uint32_t * __restrict__ w13_scales,
    const uint8_t * __restrict__ q8_in,
    const int32_t * __restrict__ topk_ids,
    const int32_t * __restrict__ sorted_slot_ids,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    __nv_bfloat16 * __restrict__ inter_out,
    const int bpr_H, const int M, const int K_top, const int I, const int E,
    const float gate_cap, const float up_cap
) {
    const int e = IS_GROUPED ? tile_expert[blockIdx.y] : topk_ids[blockIdx.y];
    if (static_cast<uint32_t>(e) >= static_cast<uint32_t>(E)) return;

    __shared__ uint32_t sm_lut[256];
    init_b4b_lut_cta(sm_lut);
    __syncthreads();

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wtile = blockIdx.x * 2 + wid;
    const int num_wtiles = I >> 4;
    if (wtile >= num_wtiles) return;

    const int row = wtile * 16 + (lane >> 1);
    const int iters = bpr_H >> 1;
    const int64_t chunk_idx0 = ((int64_t)e * num_wtiles + wtile) * iters;
    const uint8_t * q26_base = w13_q26 + chunk_idx0 * (B4_CHUNK_U4 * 16);
    const uint32_t * sc_base = w13_scales + chunk_idx0 * 32;
    const int4 * q8_base = reinterpret_cast<const int4 *>(q8_in);
    const float2 * db_base = reinterpret_cast<const float2 *>(q8_in + (int64_t)M * bpr_H * 128);

    if constexpr (!IS_GROUPED) {
        b4b10_w13_run_n<1, IMAD_PCT, false>(q26_base, sc_base, sm_lut, q8_base, db_base, nullptr, inter_out,
            blockIdx.y, lane, row, bpr_H, K_top, I, gate_cap, up_cap);
    } else {
        const int start = tile_start[blockIdx.y];
        const int len = tile_len[blockIdx.y];
        if (len == 1)      b4b10_w13_run_n<1, IMAD_PCT, true>(q26_base, sc_base, sm_lut, q8_base, db_base, sorted_slot_ids, inter_out, start, lane, row, bpr_H, K_top, I, gate_cap, up_cap);
        else if constexpr (MAX_N == 2) b4b10_w13_run_n<2, IMAD_PCT, true>(q26_base, sc_base, sm_lut, q8_base, db_base, sorted_slot_ids, inter_out, start, lane, row, bpr_H, K_top, I, gate_cap, up_cap);
        else {
            if (len == 2)      b4b10_w13_run_n<2, IMAD_PCT, true>(q26_base, sc_base, sm_lut, q8_base, db_base, sorted_slot_ids, inter_out, start, lane, row, bpr_H, K_top, I, gate_cap, up_cap);
            else if (len == 3) b4b10_w13_run_n<3, IMAD_PCT, true>(q26_base, sc_base, sm_lut, q8_base, db_base, sorted_slot_ids, inter_out, start, lane, row, bpr_H, K_top, I, gate_cap, up_cap);
            else               b4b10_w13_run_n<4, IMAD_PCT, true>(q26_base, sc_base, sm_lut, q8_base, db_base, sorted_slot_ids, inter_out, start, lane, row, bpr_H, K_top, I, gate_cap, up_cap);
        }
    }
}

template <int N, int IMAD_PCT, bool IS_GROUPED>
__device__ __forceinline__ void b4b10_w2_run_n(
    const uint8_t * __restrict__ q26_base,
    const uint32_t * __restrict__ sc_base,
    const uint32_t * __restrict__ sm_lut,
    const int4 * __restrict__ q8_base,
    const float2 * __restrict__ db_base,
    const int32_t * __restrict__ sorted_slot_ids,
    __nv_bfloat16 * __restrict__ down_slot,
    const int start_or_slot, const int lane, const int row0, const int bpr_I, const int H
) {
    int rkb[N];
    float s0[N], s1[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int s = IS_GROUPED ? sorted_slot_ids[start_or_slot + j] : start_or_slot;
        rkb[j] = s * bpr_I;
        s0[j] = 0.0f; s1[j] = 0.0f;
    }
    const uint8_t * qp = q26_base;
    const uint32_t * sp = sc_base;
#pragma unroll 1
    for (int kb = 0; kb < bpr_I; ++kb) {
        b4b10_dot2_n_core<N, IMAD_PCT>(qp, sp, sm_lut, q8_base, db_base, rkb, s0, s1, lane);
        qp += B4_CHUNK_U4 * 16;
        sp += 32;
#pragma unroll
        for (int j = 0; j < N; ++j) rkb[j] += 1;
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int s = IS_GROUPED ? sorted_slot_ids[start_or_slot + j] : start_or_slot;
        down_slot[(int64_t)s * H + row0] = __float2bfloat16(s0[j]);
        down_slot[(int64_t)s * H + row0 + 1] = __float2bfloat16(s1[j]);
    }
}

template <int MAX_N, int IMAD_PCT, bool IS_GROUPED, int MIN_BLKS>
__launch_bounds__(64, MIN_BLKS)
__global__ void b4b10_w2_kernel(
    const uint8_t * __restrict__ w2_q26,
    const uint32_t * __restrict__ w2_scales,
    const uint8_t * __restrict__ q8_inter,
    const int32_t * __restrict__ topk_ids,
    const int32_t * __restrict__ sorted_slot_ids,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    __nv_bfloat16 * __restrict__ down_slot,
    const int bpr_I, const int T, const int H, const int E
) {
    const int e = IS_GROUPED ? tile_expert[blockIdx.y] : topk_ids[blockIdx.y];
    if (static_cast<uint32_t>(e) >= static_cast<uint32_t>(E)) return;

    __shared__ uint32_t sm_lut[256];
    init_b4b_lut_cta(sm_lut);
    __syncthreads();

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wtile = blockIdx.x * 2 + wid;
    const int num_wtiles = H >> 6;
    if (wtile >= num_wtiles) return;

    const int row0 = (wtile * 32 + lane) * 2;
    const int64_t chunk_idx0 = ((int64_t)e * num_wtiles + wtile) * bpr_I;
    const uint8_t * q26_base = w2_q26 + chunk_idx0 * (B4_CHUNK_U4 * 16);
    const uint32_t * sc_base = w2_scales + chunk_idx0 * 32;
    const int4 * q8_base = reinterpret_cast<const int4 *>(q8_inter);
    const float2 * db_base = reinterpret_cast<const float2 *>(q8_inter + (int64_t)T * bpr_I * 128);

    if constexpr (!IS_GROUPED) {
        b4b10_w2_run_n<1, IMAD_PCT, false>(q26_base, sc_base, sm_lut, q8_base, db_base, nullptr, down_slot,
            blockIdx.y, lane, row0, bpr_I, H);
    } else {
        const int start = tile_start[blockIdx.y];
        const int len = tile_len[blockIdx.y];
        if (len == 1)      b4b10_w2_run_n<1, IMAD_PCT, true>(q26_base, sc_base, sm_lut, q8_base, db_base, sorted_slot_ids, down_slot, start, lane, row0, bpr_I, H);
        else if constexpr (MAX_N == 2) b4b10_w2_run_n<2, IMAD_PCT, true>(q26_base, sc_base, sm_lut, q8_base, db_base, sorted_slot_ids, down_slot, start, lane, row0, bpr_I, H);
        else {
            if (len == 2)      b4b10_w2_run_n<2, IMAD_PCT, true>(q26_base, sc_base, sm_lut, q8_base, db_base, sorted_slot_ids, down_slot, start, lane, row0, bpr_I, H);
            else if (len == 3) b4b10_w2_run_n<3, IMAD_PCT, true>(q26_base, sc_base, sm_lut, q8_base, db_base, sorted_slot_ids, down_slot, start, lane, row0, bpr_I, H);
            else               b4b10_w2_run_n<4, IMAD_PCT, true>(q26_base, sc_base, sm_lut, q8_base, db_base, sorted_slot_ids, down_slot, start, lane, row0, bpr_I, H);
        }
    }
}

// ---------------------------------------------------------------------------
// 3b. v9.0 Unified Adaptive Verify Kernels (M=3..8, BM=8, ZERO tile splits,
//     0 B SASS spills, bit-exact deterministic reduce):
//     - len in {1, 2}: streaming ld.global.cs dp4a (IMAD=75%/100%)
//     - len in {3..8}: warp-local coalesced LDG.128 -> SMEM (__syncwarp only,
//       zero K-loop __syncthreads) + sm_lut[256] + mma.m16n8k32.s8
//       reading standard decode Q8_128 layout directly from L1/L2!
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint4 b4b10_ld_cs_u4(const uint4 * p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t b4b10_ld_cs_u32(const uint32_t * p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

template <int N, int IMAD_PCT>
__device__ __forceinline__ void b4b10_dot2_n_cs_core(
    const uint8_t * __restrict__ chunk_base,
    const uint32_t * __restrict__ sc_base,
    const uint32_t * __restrict__ sm_lut,
    const int4 * __restrict__ q8_base,
    const float2 * __restrict__ db_base,
    const int (&rkb)[N],
    float (&sg)[N],
    float (&su)[N],
    const int lane
) {
    const uint4 w0 = b4b10_ld_cs_u4(reinterpret_cast<const uint4 *>(chunk_base + 0) + lane);
    const uint4 w1 = b4b10_ld_cs_u4(reinterpret_cast<const uint4 *>(chunk_base + 512) + lane);
    const uint4 w2 = b4b10_ld_cs_u4(reinterpret_cast<const uint4 *>(chunk_base + 1024) + lane);
    const uint32_t w3 = b4b10_ld_cs_u32(reinterpret_cast<const uint32_t *>(chunk_base + 1536) + lane);
    const uint32_t sc = b4b10_ld_cs_u32(sc_base + lane);
    const float d0 = __half2float(__ushort_as_half((unsigned short)(sc & 0xFFFFu)));
    const float d1 = __half2float(__ushort_as_half((unsigned short)(sc >> 16)));

    int sumi_g[N], sumi_u[N];
#pragma unroll
    for (int j = 0; j < N; ++j) { sumi_g[j] = 0; sumi_u[j] = 0; }

    uint32_t vlo[2][4], vhi[2][4];
    const uint32_t p0[4] = {w0.x, w0.y, w0.z, w0.w};
    const uint32_t p1[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        vlo[0][g] = __byte_perm(p0[g], 0, 0x4140);
        vhi[0][g] = __byte_perm(p0[g], 0, 0x4342);
        vlo[1][g] = __byte_perm(p1[g], 0, 0x4140);
        vhi[1][g] = __byte_perm(p1[g], 0, 0x4342);
    }
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        const uint32_t qg0 = (t < 4) ? trit_step_pipe<imad_for_idx<IMAD_PCT>(0)>(vlo[0][0], vhi[0][0]) : trit_last_pipe<imad_for_idx<IMAD_PCT>(0)>(vlo[0][0], vhi[0][0]);
        const uint32_t qg1 = (t < 4) ? trit_step_pipe<imad_for_idx<IMAD_PCT>(1)>(vlo[0][1], vhi[0][1]) : trit_last_pipe<imad_for_idx<IMAD_PCT>(1)>(vlo[0][1], vhi[0][1]);
        const uint32_t qg2 = (t < 4) ? trit_step_pipe<imad_for_idx<IMAD_PCT>(2)>(vlo[0][2], vhi[0][2]) : trit_last_pipe<imad_for_idx<IMAD_PCT>(2)>(vlo[0][2], vhi[0][2]);
        const uint32_t qg3 = (t < 4) ? trit_step_pipe<imad_for_idx<IMAD_PCT>(3)>(vlo[0][3], vhi[0][3]) : trit_last_pipe<imad_for_idx<IMAD_PCT>(3)>(vlo[0][3], vhi[0][3]);
        const uint32_t qu0 = (t < 4) ? trit_step_pipe<imad_for_idx<IMAD_PCT>(4)>(vlo[1][0], vhi[1][0]) : trit_last_pipe<imad_for_idx<IMAD_PCT>(4)>(vlo[1][0], vhi[1][0]);
        const uint32_t qu1 = (t < 4) ? trit_step_pipe<imad_for_idx<IMAD_PCT>(5)>(vlo[1][1], vhi[1][1]) : trit_last_pipe<imad_for_idx<IMAD_PCT>(5)>(vlo[1][1], vhi[1][1]);
        const uint32_t qu2 = (t < 4) ? trit_step_pipe<imad_for_idx<IMAD_PCT>(6)>(vlo[1][2], vhi[1][2]) : trit_last_pipe<imad_for_idx<IMAD_PCT>(6)>(vlo[1][2], vhi[1][2]);
        const uint32_t qu3 = (t < 4) ? trit_step_pipe<imad_for_idx<IMAD_PCT>(7)>(vlo[1][3], vhi[1][3]) : trit_last_pipe<imad_for_idx<IMAD_PCT>(7)>(vlo[1][3], vhi[1][3]);
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int4 u = __ldg(q8_base + rkb[j] * 8 + t);
            sumi_g[j] = dp4a_us(qg0, u.x, sumi_g[j]); sumi_g[j] = dp4a_us(qg1, u.y, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg2, u.z, sumi_g[j]); sumi_g[j] = dp4a_us(qg3, u.w, sumi_g[j]);
            sumi_u[j] = dp4a_us(qu0, u.x, sumi_u[j]); sumi_u[j] = dp4a_us(qu1, u.y, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu2, u.z, sumi_u[j]); sumi_u[j] = dp4a_us(qu3, u.w, sumi_u[j]);
        }
    }
    {
        const uint32_t qg0 = sm_lut[w2.x & 0xFFu], qg1 = sm_lut[(w2.x >> 8) & 0xFFu];
        const uint32_t qg2 = sm_lut[(w2.x >> 16) & 0xFFu], qg3 = sm_lut[w2.x >> 24];
        const uint32_t qu0 = sm_lut[w2.z & 0xFFu], qu1 = sm_lut[(w2.z >> 8) & 0xFFu];
        const uint32_t qu2 = sm_lut[(w2.z >> 16) & 0xFFu], qu3 = sm_lut[w2.z >> 24];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int4 u5 = __ldg(q8_base + rkb[j] * 8 + 5);
            sumi_g[j] = dp4a_us(qg0, u5.x, sumi_g[j]); sumi_g[j] = dp4a_us(qg1, u5.y, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg2, u5.z, sumi_g[j]); sumi_g[j] = dp4a_us(qg3, u5.w, sumi_g[j]);
            sumi_u[j] = dp4a_us(qu0, u5.x, sumi_u[j]); sumi_u[j] = dp4a_us(qu1, u5.y, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu2, u5.z, sumi_u[j]); sumi_u[j] = dp4a_us(qu3, u5.w, sumi_u[j]);
        }
    }
    {
        const uint32_t qg0 = sm_lut[w2.y & 0xFFu], qg1 = sm_lut[(w2.y >> 8) & 0xFFu];
        const uint32_t qg2 = sm_lut[(w2.y >> 16) & 0xFFu], qg3 = sm_lut[w2.y >> 24];
        const uint32_t qu0 = sm_lut[w2.w & 0xFFu], qu1 = sm_lut[(w2.w >> 8) & 0xFFu];
        const uint32_t qu2 = sm_lut[(w2.w >> 16) & 0xFFu], qu3 = sm_lut[w2.w >> 24];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int4 u6 = __ldg(q8_base + rkb[j] * 8 + 6);
            sumi_g[j] = dp4a_us(qg0, u6.x, sumi_g[j]); sumi_g[j] = dp4a_us(qg1, u6.y, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg2, u6.z, sumi_g[j]); sumi_g[j] = dp4a_us(qg3, u6.w, sumi_g[j]);
            sumi_u[j] = dp4a_us(qu0, u6.x, sumi_u[j]); sumi_u[j] = dp4a_us(qu1, u6.y, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu2, u6.z, sumi_u[j]); sumi_u[j] = dp4a_us(qu3, u6.w, sumi_u[j]);
        }
    }
    {
        const uint32_t qg0 = b4b_carry4<imad_for_idx<IMAD_PCT>(0)>(w2.x);
        const uint32_t qg1 = b4b_carry4<imad_for_idx<IMAD_PCT>(1)>(w2.y);
        const uint32_t qu0 = b4b_carry4<imad_for_idx<IMAD_PCT>(2)>(w2.z);
        const uint32_t qu1 = b4b_carry4<imad_for_idx<IMAD_PCT>(3)>(w2.w);
        const uint32_t qg2 = sm_lut[w3 & 0xFFu], qg3 = sm_lut[(w3 >> 8) & 0xFFu];
        const uint32_t qu2 = sm_lut[(w3 >> 16) & 0xFFu], qu3 = sm_lut[w3 >> 24];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int4 u7 = __ldg(q8_base + rkb[j] * 8 + 7);
            const float2 db = __ldg(db_base + rkb[j]);
            sumi_g[j] = dp4a_us(qg0, u7.x, sumi_g[j]); sumi_g[j] = dp4a_us(qg1, u7.y, sumi_g[j]);
            sumi_g[j] = dp4a_us(qg2, u7.z, sumi_g[j]); sumi_g[j] = dp4a_us(qg3, u7.w, sumi_g[j]);
            sumi_u[j] = dp4a_us(qu0, u7.x, sumi_u[j]); sumi_u[j] = dp4a_us(qu1, u7.y, sumi_u[j]);
            sumi_u[j] = dp4a_us(qu2, u7.z, sumi_u[j]); sumi_u[j] = dp4a_us(qu3, u7.w, sumi_u[j]);
            sg[j] = __fmaf_rn(d0, __fmaf_rn(db.x, (float)sumi_g[j], db.y), sg[j]);
            su[j] = __fmaf_rn(d1, __fmaf_rn(db.x, (float)sumi_u[j], db.y), su[j]);
        }
    }
}

__device__ __forceinline__ void b4b10_load_b_dec(
    const uint32_t * __restrict__ q8_u32,
    const float2 * __restrict__ db_base,
    const int yrow_gid, const int yrow_c0, const int yrow_c1,
    const int bpr, const int kb, const int tid,
    uint4 & b03, uint4 & b47, float2 & db0, float2 & db1
) {
    const uint32_t * yb = q8_u32 + ((int64_t)yrow_gid * bpr + kb) * 32 + tid;
    b03 = make_uint4(__ldg(yb + 0), __ldg(yb + 4), __ldg(yb + 8), __ldg(yb + 12));
    b47 = make_uint4(__ldg(yb + 16), __ldg(yb + 20), __ldg(yb + 24), __ldg(yb + 28));
    db0 = __ldg(db_base + (int64_t)yrow_c0 * bpr + kb);
    db1 = __ldg(db_base + (int64_t)yrow_c1 * bpr + kb);
}

__device__ __forceinline__ void b4b10_tc_lut_1sub(
    const uint8_t * __restrict__ sm_chunk,
    const uint32_t * __restrict__ sm_sc,
    const uint32_t * __restrict__ sm_lut,
    const uint4 b03, const uint4 b47,
    const float2 db0, const float2 db1,
    const int clane_lo, const int clane_hi, const int is_up, const int tid,
    float (&acc)[4]
) {
    const int cl_w = is_up ? (clane_lo ^ 1) : clane_lo;
    const int ch_w = is_up ? (clane_hi ^ 1) : clane_hi;
    const uint32_t * w01 = reinterpret_cast<const uint32_t *>(sm_chunk + (is_up ? 512 : 0));
    const uint32_t pk_lo = w01[cl_w * 4 + tid];
    const uint32_t pk_hi = w01[ch_w * 4 + tid];
    uint32_t vlo_lo = __byte_perm(pk_lo, 0, 0x4140), vhi_lo = __byte_perm(pk_lo, 0, 0x4342);
    uint32_t vlo_hi = __byte_perm(pk_hi, 0, 0x4140), vhi_hi = __byte_perm(pk_hi, 0, 0x4342);

    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    {
        const uint32_t a0 = trit_step_pipe<true>(vlo_lo, vhi_lo);
        const uint32_t a1 = trit_step_pipe<true>(vlo_hi, vhi_hi);
        const uint32_t a2 = trit_step_pipe<true>(vlo_lo, vhi_lo);
        const uint32_t a3 = trit_step_pipe<true>(vlo_hi, vhi_hi);
        mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b03.x, b03.y);
    }
    {
        const uint32_t a0 = trit_step_pipe<true>(vlo_lo, vhi_lo);
        const uint32_t a1 = trit_step_pipe<true>(vlo_hi, vhi_hi);
        const uint32_t a2 = trit_step_pipe<true>(vlo_lo, vhi_lo);
        const uint32_t a3 = trit_step_pipe<true>(vlo_hi, vhi_hi);
        mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b03.z, b03.w);
    }
    const uint2 w2_lo = *reinterpret_cast<const uint2 *>(sm_chunk + 1024 + clane_lo * 16 + is_up * 8);
    const uint2 w2_hi = *reinterpret_cast<const uint2 *>(sm_chunk + 1024 + clane_hi * 16 + is_up * 8);
    const uint32_t sh = (uint32_t)tid << 3;
    {
        const uint32_t a0 = trit_last_pipe<true>(vlo_lo, vhi_lo);
        const uint32_t a1 = trit_last_pipe<true>(vlo_hi, vhi_hi);
        const uint32_t a2 = sm_lut[(w2_lo.x >> sh) & 0xFFu];
        const uint32_t a3 = sm_lut[(w2_hi.x >> sh) & 0xFFu];
        mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b47.x, b47.y);
    }
    {
        const uint32_t a0 = sm_lut[(w2_lo.y >> sh) & 0xFFu];
        const uint32_t a1 = sm_lut[(w2_hi.y >> sh) & 0xFFu];
        uint32_t a2, a3;
        if (tid < 2) {
            a2 = b4b_carry4<true>((tid == 0) ? w2_lo.x : w2_lo.y);
            a3 = b4b_carry4<true>((tid == 0) ? w2_hi.x : w2_hi.y);
        } else {
            const uint32_t w3_lo = *reinterpret_cast<const uint32_t *>(sm_chunk + 1536 + clane_lo * 4);
            const uint32_t w3_hi = *reinterpret_cast<const uint32_t *>(sm_chunk + 1536 + clane_hi * 4);
            const uint32_t b7_sh = (uint32_t)(is_up * 16 + (tid & 1) * 8);
            a2 = sm_lut[(w3_lo >> b7_sh) & 0xFFu];
            a3 = sm_lut[(w3_hi >> b7_sh) & 0xFFu];
        }
        mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b47.z, b47.w);
    }
    const uint32_t sc_lo = sm_sc[clane_lo], sc_hi = sm_sc[clane_hi];
    const uint32_t d_pk = is_up ? __byte_perm(sc_lo, sc_hi, 0x7632) : __byte_perm(sc_lo, sc_hi, 0x5410);
    const float2 d = __half22float2(*reinterpret_cast<const __half2 *>(&d_pk));
    acc[0] = __fmaf_rn(d.x, __fmaf_rn(db0.x, (float)c0, db0.y), acc[0]);
    acc[1] = __fmaf_rn(d.x, __fmaf_rn(db1.x, (float)c1, db1.y), acc[1]);
    acc[2] = __fmaf_rn(d.y, __fmaf_rn(db0.x, (float)c2, db0.y), acc[2]);
    acc[3] = __fmaf_rn(d.y, __fmaf_rn(db1.x, (float)c3, db1.y), acc[3]);
}

template <int MIN_BLKS>
__launch_bounds__(64, MIN_BLKS)
__global__ void b4b10_w13_v9_unified_kernel(
    const uint8_t * __restrict__ w13_q26,
    const uint32_t * __restrict__ w13_scales,
    const uint8_t * __restrict__ q8_in,
    const int32_t * __restrict__ sorted_slot_ids,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    __nv_bfloat16 * __restrict__ inter_out,
    const int bpr_H, const int M, const int K_top, const int I, const int E,
    const float gate_cap, const float up_cap
) {
    const int e = tile_expert[blockIdx.y];
    if (static_cast<uint32_t>(e) >= static_cast<uint32_t>(E)) return;
    const int len = tile_len[blockIdx.y];
    if (len <= 0) return;

    __shared__ uint32_t sm_lut[256];
    __shared__ __align__(16) uint4 sm_q26[2][B4_CHUNK_U4];
    __shared__ __align__(16) uint32_t sm_sc[2][32];
    init_b4b_lut_cta(sm_lut);
    __syncthreads();

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wtile = blockIdx.x * 2 + wid;
    const int num_wtiles = I >> 4;
    if (wtile >= num_wtiles) return;

    const int start = tile_start[blockIdx.y];
    const int iters = bpr_H >> 1;
    const int64_t chunk_idx0 = ((int64_t)e * num_wtiles + wtile) * iters;
    const uint8_t * qp = w13_q26 + chunk_idx0 * (B4_CHUNK_U4 * 16);
    const uint32_t * sp = w13_scales + chunk_idx0 * 32;

    if (len <= 2) {
        const int slane = lane & 1;
        const int row = wtile * 16 + (lane >> 1);
        const int4 * q8_base = reinterpret_cast<const int4 *>(q8_in);
        const float2 * db_base = reinterpret_cast<const float2 *>(q8_in + (int64_t)M * bpr_H * 128);
        if (len == 1) {
            const int s0 = sorted_slot_ids[start];
            int rkb[1] = {(s0 / K_top) * bpr_H + slane};
            float sg[1] = {0.0f}, su[1] = {0.0f};
#pragma unroll 1
            for (int it = 0; it < iters; ++it) {
                b4b10_dot2_n_cs_core<1, 75>(qp, sp, sm_lut, q8_base, db_base, rkb, sg, su, lane);
                qp += B4_CHUNK_U4 * 16; sp += 32; rkb[0] += 2;
            }
            sg[0] += __shfl_xor_sync(0xFFFFFFFFu, sg[0], 1, 2);
            su[0] += __shfl_xor_sync(0xFFFFFFFFu, su[0], 1, 2);
            if (slane == 0) {
                inter_out[(int64_t)s0 * I + row] = __float2bfloat16(eval_swiglu(sg[0], su[0], gate_cap, up_cap));
            }
        } else {
            const int s0 = sorted_slot_ids[start];
            const int s1 = sorted_slot_ids[start + 1];
            int rkb[2] = {(s0 / K_top) * bpr_H + slane, (s1 / K_top) * bpr_H + slane};
            float sg[2] = {0.0f, 0.0f}, su[2] = {0.0f, 0.0f};
#pragma unroll 1
            for (int it = 0; it < iters; ++it) {
                b4b10_dot2_n_cs_core<2, 100>(qp, sp, sm_lut, q8_base, db_base, rkb, sg, su, lane);
                qp += B4_CHUNK_U4 * 16; sp += 32; rkb[0] += 2; rkb[1] += 2;
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                sg[j] += __shfl_xor_sync(0xFFFFFFFFu, sg[j], 1, 2);
                su[j] += __shfl_xor_sync(0xFFFFFFFFu, su[j], 1, 2);
                if (slane == 0) {
                    const int sj = (j == 0) ? s0 : s1;
                    inter_out[(int64_t)sj * I + row] = __float2bfloat16(eval_swiglu(sg[j], su[j], gate_cap, up_cap));
                }
            }
        }
        return;
    }

    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int yrow_gid = (gid < len) ? (sorted_slot_ids[start + gid] / K_top) : 0;
    const int yrow_c0  = (2 * tid < len) ? (sorted_slot_ids[start + 2 * tid] / K_top) : 0;
    const int yrow_c1  = (2 * tid + 1 < len) ? (sorted_slot_ids[start + 2 * tid + 1] / K_top) : 0;
    const uint32_t * q8_u32 = reinterpret_cast<const uint32_t *>(q8_in);
    const float2 * db_base = reinterpret_cast<const float2 *>(q8_in + (int64_t)M * bpr_H * 128);
    const int is_up = gid & 1;
    const int p0_lo = (gid >> 1), p0_hi = p0_lo + 4;
    const int p1_lo = 8 + (gid >> 1), p1_hi = p1_lo + 4;

    uint4 * my_q = sm_q26[wid];
    uint32_t * my_s = sm_sc[wid];
    const uint8_t * my_qb = reinterpret_cast<const uint8_t *>(my_q);
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        my_q[0 + lane] = b4b10_ld_cs_u4(reinterpret_cast<const uint4 *>(qp + 0) + lane);
        my_q[32 + (lane ^ 1)] = b4b10_ld_cs_u4(reinterpret_cast<const uint4 *>(qp + 512) + lane);
        my_q[64 + lane] = b4b10_ld_cs_u4(reinterpret_cast<const uint4 *>(qp + 1024) + lane);
        reinterpret_cast<uint32_t *>(my_q + 96)[lane] = b4b10_ld_cs_u32(reinterpret_cast<const uint32_t *>(qp + 1536) + lane);
        my_s[lane] = b4b10_ld_cs_u32(sp + lane);
        __syncwarp();

        uint4 b03, b47;
        float2 db0, db1;
        b4b10_load_b_dec(q8_u32, db_base, yrow_gid, yrow_c0, yrow_c1, bpr_H, it * 2 + 0, tid, b03, b47, db0, db1);
        b4b10_tc_lut_1sub(my_qb, my_s, sm_lut, b03, b47, db0, db1, p0_lo * 2, p0_hi * 2, is_up, tid, acc0);
        b4b10_tc_lut_1sub(my_qb, my_s, sm_lut, b03, b47, db0, db1, p1_lo * 2, p1_hi * 2, is_up, tid, acc1);

        b4b10_load_b_dec(q8_u32, db_base, yrow_gid, yrow_c0, yrow_c1, bpr_H, it * 2 + 1, tid, b03, b47, db0, db1);
        b4b10_tc_lut_1sub(my_qb, my_s, sm_lut, b03, b47, db0, db1, p0_lo * 2 + 1, p0_hi * 2 + 1, is_up, tid, acc0);
        b4b10_tc_lut_1sub(my_qb, my_s, sm_lut, b03, b47, db0, db1, p1_lo * 2 + 1, p1_hi * 2 + 1, is_up, tid, acc1);
        __syncwarp();
        qp += B4_CHUNK_U4 * 16;
        sp += 32;
    }

    const int col0 = 2 * tid, col1 = col0 + 1;
    const int s0 = (col0 < len) ? sorted_slot_ids[start + col0] : -1;
    const int s1 = (col1 < len) ? sorted_slot_ids[start + col1] : -1;
    auto emit = [&](float (&acc)[4], int sub_off) {
        const int out_lo = wtile * 16 + ((sub_off + gid) >> 1);
        const int out_hi = wtile * 16 + ((sub_off + gid + 8) >> 1);
        const float u0 = __shfl_xor_sync(0xFFFFFFFFu, acc[0], 4);
        const float u1 = __shfl_xor_sync(0xFFFFFFFFu, acc[1], 4);
        const float u2 = __shfl_xor_sync(0xFFFFFFFFu, acc[2], 4);
        const float u3 = __shfl_xor_sync(0xFFFFFFFFu, acc[3], 4);
        if ((gid & 1) == 0) {
            if (s0 >= 0 && out_lo < I) inter_out[(int64_t)s0 * I + out_lo] = __float2bfloat16(eval_swiglu(acc[0], u0, gate_cap, up_cap));
            if (s0 >= 0 && out_hi < I) inter_out[(int64_t)s0 * I + out_hi] = __float2bfloat16(eval_swiglu(acc[2], u2, gate_cap, up_cap));
            if (s1 >= 0 && out_lo < I) inter_out[(int64_t)s1 * I + out_lo] = __float2bfloat16(eval_swiglu(acc[1], u1, gate_cap, up_cap));
            if (s1 >= 0 && out_hi < I) inter_out[(int64_t)s1 * I + out_hi] = __float2bfloat16(eval_swiglu(acc[3], u3, gate_cap, up_cap));
        }
    };
    emit(acc0, 0);
    emit(acc1, 16);
}

template <int MIN_BLKS>
__launch_bounds__(64, MIN_BLKS)
__global__ void b4b10_w2_v9_unified_kernel(
    const uint8_t * __restrict__ w2_q26,
    const uint32_t * __restrict__ w2_scales,
    const uint8_t * __restrict__ q8_inter,
    const int32_t * __restrict__ sorted_slot_ids,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    __nv_bfloat16 * __restrict__ down_slot,
    const int bpr_I, const int T, const int H, const int E
) {
    const int e = tile_expert[blockIdx.y];
    if (static_cast<uint32_t>(e) >= static_cast<uint32_t>(E)) return;
    const int len = tile_len[blockIdx.y];
    if (len <= 0) return;

    __shared__ uint32_t sm_lut[256];
    __shared__ __align__(16) uint4 sm_q26[2][B4_CHUNK_U4];
    __shared__ __align__(16) uint32_t sm_sc[2][32];
    init_b4b_lut_cta(sm_lut);
    __syncthreads();

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wtile = blockIdx.x * 2 + wid;
    const int num_wtiles = H >> 6;
    if (wtile >= num_wtiles) return;

    const int start = tile_start[blockIdx.y];
    const int64_t chunk_idx0 = ((int64_t)e * num_wtiles + wtile) * bpr_I;
    const uint8_t * qp = w2_q26 + chunk_idx0 * (B4_CHUNK_U4 * 16);
    const uint32_t * sp = w2_scales + chunk_idx0 * 32;

    if (len <= 2) {
        const int row0 = (wtile * 32 + lane) * 2;
        const int4 * q8_base = reinterpret_cast<const int4 *>(q8_inter);
        const float2 * db_base = reinterpret_cast<const float2 *>(q8_inter + (int64_t)T * bpr_I * 128);
        if (len == 1) {
            const int slot0 = sorted_slot_ids[start];
            int rkb[1] = {slot0 * bpr_I};
            float s0[1] = {0.0f}, s1[1] = {0.0f};
#pragma unroll 1
            for (int kb = 0; kb < bpr_I; ++kb) {
                b4b10_dot2_n_cs_core<1, 75>(qp, sp, sm_lut, q8_base, db_base, rkb, s0, s1, lane);
                qp += B4_CHUNK_U4 * 16; sp += 32; rkb[0] += 1;
            }
            down_slot[(int64_t)slot0 * H + row0] = __float2bfloat16(s0[0]);
            down_slot[(int64_t)slot0 * H + row0 + 1] = __float2bfloat16(s1[0]);
        } else {
            const int slot0 = sorted_slot_ids[start];
            const int slot1 = sorted_slot_ids[start + 1];
            int rkb[2] = {slot0 * bpr_I, slot1 * bpr_I};
            float s0[2] = {0.0f, 0.0f}, s1[2] = {0.0f, 0.0f};
#pragma unroll 1
            for (int kb = 0; kb < bpr_I; ++kb) {
                b4b10_dot2_n_cs_core<2, 100>(qp, sp, sm_lut, q8_base, db_base, rkb, s0, s1, lane);
                qp += B4_CHUNK_U4 * 16; sp += 32; rkb[0] += 1; rkb[1] += 1;
            }
            down_slot[(int64_t)slot0 * H + row0] = __float2bfloat16(s0[0]);
            down_slot[(int64_t)slot0 * H + row0 + 1] = __float2bfloat16(s1[0]);
            down_slot[(int64_t)slot1 * H + row0] = __float2bfloat16(s0[1]);
            down_slot[(int64_t)slot1 * H + row0 + 1] = __float2bfloat16(s1[1]);
        }
        return;
    }

    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int yrow_gid = (gid < len) ? sorted_slot_ids[start + gid] : 0;
    const int yrow_c0  = (2 * tid < len) ? sorted_slot_ids[start + 2 * tid] : 0;
    const int yrow_c1  = (2 * tid + 1 < len) ? sorted_slot_ids[start + 2 * tid + 1] : 0;
    const uint32_t * q8_u32 = reinterpret_cast<const uint32_t *>(q8_inter);
    const float2 * db_base = reinterpret_cast<const float2 *>(q8_inter + (int64_t)T * bpr_I * 128);
    const int is_up = gid & 1;

    uint4 * my_q = sm_q26[wid];
    uint32_t * my_s = sm_sc[wid];
    const uint8_t * my_qb = reinterpret_cast<const uint8_t *>(my_q);
    float acc[4][4];
#pragma unroll
    for (int s = 0; s < 4; ++s) { acc[s][0] = 0.0f; acc[s][1] = 0.0f; acc[s][2] = 0.0f; acc[s][3] = 0.0f; }

#pragma unroll 1
    for (int kb = 0; kb < bpr_I; ++kb) {
        my_q[0 + lane] = b4b10_ld_cs_u4(reinterpret_cast<const uint4 *>(qp + 0) + lane);
        my_q[32 + (lane ^ 1)] = b4b10_ld_cs_u4(reinterpret_cast<const uint4 *>(qp + 512) + lane);
        my_q[64 + lane] = b4b10_ld_cs_u4(reinterpret_cast<const uint4 *>(qp + 1024) + lane);
        reinterpret_cast<uint32_t *>(my_q + 96)[lane] = b4b10_ld_cs_u32(reinterpret_cast<const uint32_t *>(qp + 1536) + lane);
        my_s[lane] = b4b10_ld_cs_u32(sp + lane);
        __syncwarp();

        uint4 b03, b47;
        float2 db0, db1;
        b4b10_load_b_dec(q8_u32, db_base, yrow_gid, yrow_c0, yrow_c1, bpr_I, kb, tid, b03, b47, db0, db1);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int cl = s * 8 + (gid >> 1);
            b4b10_tc_lut_1sub(my_qb, my_s, sm_lut, b03, b47, db0, db1, cl, cl + 4, is_up, tid, acc[s]);
        }
        __syncwarp();
        qp += B4_CHUNK_U4 * 16;
        sp += 32;
    }

    const int col0 = 2 * tid, col1 = col0 + 1;
    const int s0 = (col0 < len) ? sorted_slot_ids[start + col0] : -1;
    const int s1 = (col1 < len) ? sorted_slot_ids[start + col1] : -1;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int out_lo = wtile * 64 + s * 16 + gid;
        const int out_hi = out_lo + 8;
        if (s0 >= 0 && out_lo < H) down_slot[(int64_t)s0 * H + out_lo] = __float2bfloat16(acc[s][0]);
        if (s0 >= 0 && out_hi < H) down_slot[(int64_t)s0 * H + out_hi] = __float2bfloat16(acc[s][2]);
        if (s1 >= 0 && out_lo < H) down_slot[(int64_t)s1 * H + out_lo] = __float2bfloat16(acc[s][1]);
        if (s1 >= 0 && out_hi < H) down_slot[(int64_t)s1 * H + out_hi] = __float2bfloat16(acc[s][3]);
    }
}

// ---------------------------------------------------------------------------
// 4. B4b_10 Zero-LUT Fast Prefill (Step 1 Winner: B4b10_imad_hoist)
// ---------------------------------------------------------------------------
template <int NT>
__device__ __forceinline__ void b4b10_imad_hoist_tc128_do_1blk(
    const uint8_t * __restrict__ sm_chunk,
    const uint32_t * __restrict__ sm_sc,
    const uint4 (* __restrict__ sm_b)[9],
    const float2 * __restrict__ sm_db,
    const int clane_lo, const int clane_hi, const int is_up,
    const int gid, const int tid, float (&acc)[NT][4]
) {
    const uint32_t * w01_base = reinterpret_cast<const uint32_t *>(sm_chunk + (is_up ? 512 : 0));
    const uint32_t pk_lo = w01_base[clane_lo * 4 + tid];
    const uint32_t pk_hi = w01_base[clane_hi * 4 + tid];
    uint32_t vlo_lo = __byte_perm(pk_lo, 0, 0x4140), vhi_lo = __byte_perm(pk_lo, 0, 0x4342);
    uint32_t vlo_hi = __byte_perm(pk_hi, 0, 0x4140), vhi_hi = __byte_perm(pk_hi, 0, 0x4342);

    uint4 b03[NT];
    uint4 b47[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        b03[nt] = sm_b[nt * 8 + gid][tid * 2 + 0];
        b47[nt] = sm_b[nt * 8 + gid][tid * 2 + 1];
    }

    int c[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) { c[nt][0] = 0; c[nt][1] = 0; c[nt][2] = 0; c[nt][3] = 0; }

    {
        const uint32_t a0 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        const uint32_t a1 = ptq1_0_trit_step(vlo_hi, vhi_hi);
        const uint32_t a2 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        const uint32_t a3 = ptq1_0_trit_step(vlo_hi, vhi_hi);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b03[nt].x, b03[nt].y);
    }
    {
        const uint32_t a0 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        const uint32_t a1 = ptq1_0_trit_step(vlo_hi, vhi_hi);
        const uint32_t a2 = ptq1_0_trit_step(vlo_lo, vhi_lo);
        const uint32_t a3 = ptq1_0_trit_step(vlo_hi, vhi_hi);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b03[nt].z, b03[nt].w);
    }

    const uint2 w2_lo = *reinterpret_cast<const uint2 *>(sm_chunk + 1024 + clane_lo * 16 + is_up * 8);
    const uint2 w2_hi = *reinterpret_cast<const uint2 *>(sm_chunk + 1024 + clane_hi * 16 + is_up * 8);
    const uint32_t sh = (uint32_t)tid << 3;

    {
        const uint32_t a0 = ptq1_0_trit_last(vlo_lo, vhi_lo);
        const uint32_t a1 = ptq1_0_trit_last(vlo_hi, vhi_hi);
        const uint32_t v5 = ((w2_lo.x >> sh) & 0xFFu) | (((w2_hi.x >> sh) & 0xFFu) << 16);
        uint32_t a2, a3;
        decode_2bytes_4consec_imad(v5, a2, a3);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b47[nt].x, b47[nt].y);
    }
    {
        const uint32_t v6 = ((w2_lo.y >> sh) & 0xFFu) | (((w2_hi.y >> sh) & 0xFFu) << 16);
        uint32_t a0, a1;
        decode_2bytes_4consec_imad(v6, a0, a1);

        uint32_t a2, a3;
        if (tid < 2) {
            const uint32_t w2c_lo = (tid == 0) ? w2_lo.x : w2_lo.y;
            const uint32_t w2c_hi = (tid == 0) ? w2_hi.x : w2_hi.y;
            a2 = b4b_carry4_stock(w2c_lo);
            a3 = b4b_carry4_stock(w2c_hi);
        } else {
            const uint8_t b7_lo = sm_chunk[1536 + clane_lo * 4 + is_up * 2 + (tid - 2)];
            const uint8_t b7_hi = sm_chunk[1536 + clane_hi * 4 + is_up * 2 + (tid - 2)];
            decode_2bytes_4consec_imad((uint32_t)b7_lo | ((uint32_t)b7_hi << 16), a2, a3);
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b47[nt].z, b47[nt].w);

        const uint32_t sc_lo = sm_sc[clane_lo];
        const uint32_t sc_hi = sm_sc[clane_hi];
        const uint32_t d_pk = is_up ? __byte_perm(sc_lo, sc_hi, 0x7632) : __byte_perm(sc_lo, sc_hi, 0x5410);
        const float2 d_lh = __half22float2(*reinterpret_cast<const __half2 *>(&d_pk));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float2 db0 = sm_db[nt * 8 + 2 * tid + 0];
            const float2 db1 = sm_db[nt * 8 + 2 * tid + 1];
            acc[nt][0] = __fmaf_rn(d_lh.x, __fmaf_rn(db0.x, (float)c[nt][0], db0.y), acc[nt][0]);
            acc[nt][1] = __fmaf_rn(d_lh.x, __fmaf_rn(db1.x, (float)c[nt][1], db1.y), acc[nt][1]);
            acc[nt][2] = __fmaf_rn(d_lh.y, __fmaf_rn(db0.x, (float)c[nt][2], db0.y), acc[nt][2]);
            acc[nt][3] = __fmaf_rn(d_lh.y, __fmaf_rn(db1.x, (float)c[nt][3], db1.y), acc[nt][3]);
        }
    }
}

template <int BM, int BN, int CHUNK_KB, int MIN_BLKS>
__launch_bounds__((BN / 16) * 32, MIN_BLKS)
__global__ void b4b10_slab_w2_bulk_kernel(
    const uint8_t * __restrict__ w2_q26,
    const uint32_t * __restrict__ w2_scales,
    const uint8_t * __restrict__ q8_tc,
    const int32_t * __restrict__ sorted_slot_ids,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    const float * __restrict__ topk_weights,
    float * __restrict__ out_fp32,
    const int bpr, const int num_y_rows, const int K_top, const int N,
    const int32_t * __restrict__ d_active_m = nullptr
) {
    if constexpr (BM > 16) {
        if (d_active_m != nullptr && d_active_m[0] <= (BM >> 1)) return;
    }
    constexpr int THREADS = (BN / 16) * 32;
    constexpr int NT = BM / 8;

    const int row_blk = blockIdx.x;
    const int tile_idx = blockIdx.y;
    const int e = tile_expert[tile_idx];
    if (e < 0) return;

    const int num_wtiles = N >> 6;
    if (row_blk >= num_wtiles) return;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint8_t * sm_q26 = smem_raw;
    uint32_t * sm_sc = reinterpret_cast<uint32_t *>(smem_raw + (size_t)bpr * (B4_CHUNK_U4 * 16));
    __shared__ __align__(16) uint4  sm_b_chunk[CHUNK_KB][BM][9];
    __shared__ __align__(16) float2 sm_db_chunk[CHUNK_KB][BM];
    __shared__ int32_t sm_slots[BM];
    __shared__ int32_t sm_yrow[BM];
    __shared__ float sm_wts[BM];

    const int start = tile_start[tile_idx];
    const int len = tile_len[tile_idx];
    const int th = threadIdx.x;
    const int warp_n = th >> 5;
    const int lane = th & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    if (th < BM) {
        const int slot = (th < len) ? sorted_slot_ids[start + th] : -1;
        sm_slots[th] = slot;
        sm_yrow[th] = (th < len) ? (start + th) : 0;
        sm_wts[th] = (slot >= 0) ? topk_weights[slot] : 0.0f;
    }
    __syncthreads();

    const int64_t chunk0 = ((int64_t)e * num_wtiles + row_blk) * bpr;
    const uint4 * g_q26 = reinterpret_cast<const uint4 *>(w2_q26 + chunk0 * (B4_CHUNK_U4 * 16));
    uint4 * s_q26 = reinterpret_cast<uint4 *>(sm_q26);
    const int n_q26_u4 = bpr * B4_CHUNK_U4;
    for (int i = th; i < n_q26_u4; i += THREADS) cp_async_cg_16(s_q26 + i, g_q26 + i);

    const uint4 * g_sc = reinterpret_cast<const uint4 *>(w2_scales + chunk0 * 32);
    uint4 * s_sc = reinterpret_cast<uint4 *>(sm_sc);
    const int n_sc_u4 = bpr * 8;
    for (int i = th; i < n_sc_u4; i += THREADS) cp_async_cg_16(s_sc + i, g_sc + i);

    const uint4 * y_tc_base = reinterpret_cast<const uint4 *>(q8_tc);
    const float2 * y_db_base = reinterpret_cast<const float2 *>(q8_tc + (int64_t)bpr * num_y_rows * 128);

    const int c0_kb = min(CHUNK_KB, bpr);
    for (int idx = th; idx < c0_kb * BM * 8; idx += THREADS) {
        const int ck = idx / (BM * 8);
        const int rem = idx - ck * (BM * 8);
        const int br = rem >> 3;
        const int bc = rem & 7;
        cp_async_cg_16(&sm_b_chunk[ck][br][bc], y_tc_base + ((int64_t)ck * num_y_rows + sm_yrow[br]) * 8 + bc);
    }
    cp_async_commit();
    for (int idx = th; idx < c0_kb * BM; idx += THREADS) {
        const int ck = idx / BM;
        const int br = idx - ck * BM;
        sm_db_chunk[ck][br] = __ldg(y_db_base + (int64_t)ck * num_y_rows + sm_yrow[br]);
    }
    cp_async_wait<0>();
    __syncthreads();

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f; }

    const int is_up = gid & 1;
    const int clane_lo = warp_n * 8 + (gid >> 1);
    const int clane_hi = clane_lo + 4;

    auto run_w2_kloop = [&]<int ACT_NT>() {
        constexpr int ACT_BM = ACT_NT * 8;
        float (&acc_sub)[ACT_NT][4] = *reinterpret_cast<float (*)[ACT_NT][4]>(acc);
        for (int kb0 = 0; kb0 < bpr; kb0 += CHUNK_KB) {
            if (kb0 > 0) {
                __syncthreads();
                const int cur_c = min(CHUNK_KB, bpr - kb0);
                for (int idx = th; idx < cur_c * ACT_BM * 8; idx += THREADS) {
                    const int ck = idx / (ACT_BM * 8);
                    const int rem = idx - ck * (ACT_BM * 8);
                    const int br = rem >> 3;
                    const int bc = rem & 7;
                    cp_async_cg_16(&sm_b_chunk[ck][br][bc], y_tc_base + ((int64_t)(kb0 + ck) * num_y_rows + sm_yrow[br]) * 8 + bc);
                }
                cp_async_commit();
                for (int idx = th; idx < cur_c * ACT_BM; idx += THREADS) {
                    const int ck = idx / ACT_BM;
                    const int br = idx - ck * ACT_BM;
                    sm_db_chunk[ck][br] = __ldg(y_db_base + (int64_t)(kb0 + ck) * num_y_rows + sm_yrow[br]);
                }
                cp_async_wait<0>();
                __syncthreads();
            }
            const int cur_c = min(CHUNK_KB, bpr - kb0);
#pragma unroll 1
            for (int ck = 0; ck < cur_c; ++ck) {
                const int kb = kb0 + ck;
                b4b10_imad_hoist_tc128_do_1blk<ACT_NT>(
                    sm_q26 + kb * (B4_CHUNK_U4 * 16), sm_sc + kb * 32,
                    sm_b_chunk[ck], sm_db_chunk[ck],
                    clane_lo, clane_hi, is_up, gid, tid, acc_sub);
            }
        }
    };
    if constexpr (BM == 64) {
        if (len <= 48) {
            run_w2_kloop.template operator()<6>();
        } else {
            run_w2_kloop.template operator()<8>();
        }
    } else {
        run_w2_kloop.template operator()<NT>();
    }

    const int raw_row0 = row_blk * BN;
    const int out_lo = raw_row0 + warp_n * 16 + gid;
    const int out_hi = out_lo + 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int col0 = nt * 8 + 2 * tid;
        const int col1 = col0 + 1;
        const int slot0 = (col0 < len) ? sm_slots[col0] : -1;
        const int slot1 = (col1 < len) ? sm_slots[col1] : -1;
        if (slot0 >= 0) {
            const int tok0 = slot0 / K_top;
            const float w0 = sm_wts[col0];
            if (out_lo < N) atomicAdd(&out_fp32[(int64_t)tok0 * N + out_lo], w0 * acc[nt][0]);
            if (out_hi < N) atomicAdd(&out_fp32[(int64_t)tok0 * N + out_hi], w0 * acc[nt][2]);
        }
        if (slot1 >= 0) {
            const int tok1 = slot1 / K_top;
            const float w1 = sm_wts[col1];
            if (out_lo < N) atomicAdd(&out_fp32[(int64_t)tok1 * N + out_lo], w1 * acc[nt][1]);
            if (out_hi < N) atomicAdd(&out_fp32[(int64_t)tok1 * N + out_hi], w1 * acc[nt][3]);
        }
    }
}

void ensure_b4b10_prefill_max_shared() {
    static bool done = false;
    if (done) return;
    auto sm = [](const void * fn) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);
    };
    sm((const void *)b4b10_slab_w2_bulk_kernel<16, 64, 6, 3>);
    sm((const void *)b4b10_slab_w2_bulk_kernel<32, 64, 3, 3>);
    sm((const void *)b4b10_slab_w2_bulk_kernel<64, 64, 2, 2>);
    done = true;
}

} // namespace v34_b4b10

namespace v35_moe_prod {

using v34_b4b10::B4_CHUNK_U4;
using v34_b4b10::mul3_imad;


__device__ __forceinline__ void cp_async_ca_8(void * smem_ptr, const void * gmem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void decode_2bytes_4consec_v35(
    uint32_t v, uint32_t & a_lo, uint32_t & a_hi, uint32_t & w0_out
) {
    const uint32_t w0 = mul3_imad(v);
    w0_out = w0;
    v = w0 & 0x00FF00FFu;
    const uint32_t w1 = mul3_imad(v); v = w1 & 0x00FF00FFu;
    const uint32_t w2 = mul3_imad(v); v = w2 & 0x00FF00FFu;
    const uint32_t w3 = mul3_imad(v); v = w3 & 0x00FF00FFu;
    const uint32_t w4 = mul3_imad(v);
    const uint32_t p12 = __byte_perm(w1, w2, 0x7351);
    const uint32_t p34 = __byte_perm(w3, w4, 0x7351);
    a_lo = __byte_perm(p12, p34, 0x5410);
    a_hi = __byte_perm(p12, p34, 0x7632);
}

__device__ __forceinline__ void decode_2bytes_b7_v35(
    uint32_t v, uint32_t & a_lo, uint32_t & a_hi
) {
    v = mul3_imad(v) & 0x00FF00FFu;
    const uint32_t w1 = mul3_imad(v); v = w1 & 0x00FF00FFu;
    const uint32_t w2 = mul3_imad(v); v = w2 & 0x00FF00FFu;
    const uint32_t w3 = mul3_imad(v); v = w3 & 0x00FF00FFu;
    const uint32_t w4 = mul3_imad(v);
    const uint32_t p12 = __byte_perm(w1, w2, 0x7351);
    const uint32_t p34 = __byte_perm(w3, w4, 0x7351);
    a_lo = __byte_perm(p12, p34, 0x5410);
    a_hi = __byte_perm(p12, p34, 0x7632);
}

template <int NT, int W1_XOR>
__device__ __forceinline__ void b4b10_v35_tc128_do_1blk(
    const uint8_t * __restrict__ sm_chunk,
    const uint32_t * __restrict__ sm_sc,
    const uint4 (* __restrict__ sm_b)[8],
    const float2 * __restrict__ sm_db,
    const int clane_lo, const int clane_hi, const int is_up,
    const int gid, const int tid, float (&acc)[NT][4]
) {
    const int clane_lo_w = (W1_XOR != 0 && is_up) ? (clane_lo ^ W1_XOR) : clane_lo;
    const int clane_hi_w = (W1_XOR != 0 && is_up) ? (clane_hi ^ W1_XOR) : clane_hi;
    const uint32_t * w01_base = reinterpret_cast<const uint32_t *>(sm_chunk + (is_up ? 512 : 0));
    const uint32_t pk_lo = w01_base[clane_lo_w * 4 + tid];
    const uint32_t pk_hi = w01_base[clane_hi_w * 4 + tid];
    uint32_t vlo_lo = __byte_perm(pk_lo, 0, 0x4140), vhi_lo = __byte_perm(pk_lo, 0, 0x4342);
    uint32_t vlo_hi = __byte_perm(pk_hi, 0, 0x4140), vhi_hi = __byte_perm(pk_hi, 0, 0x4342);

    int c[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) { c[nt][0] = 0; c[nt][1] = 0; c[nt][2] = 0; c[nt][3] = 0; }

    {
        uint4 b03[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int br = nt * 8 + gid;
            b03[nt] = sm_b[br][(tid * 2 + 0) ^ (br & 7)];
        }
        {
            const uint32_t a0 = ptq1_0_trit_step_iadd3(vlo_lo, vhi_lo);
            const uint32_t a1 = ptq1_0_trit_step_iadd3(vlo_hi, vhi_hi);
            const uint32_t a2 = ptq1_0_trit_step_iadd3(vlo_lo, vhi_lo);
            const uint32_t a3 = ptq1_0_trit_step_iadd3(vlo_hi, vhi_hi);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b03[nt].x, b03[nt].y);
        }
        {
            const uint32_t a0 = ptq1_0_trit_step_iadd3(vlo_lo, vhi_lo);
            const uint32_t a1 = ptq1_0_trit_step_iadd3(vlo_hi, vhi_hi);
            const uint32_t a2 = ptq1_0_trit_step_iadd3(vlo_lo, vhi_lo);
            const uint32_t a3 = ptq1_0_trit_step_iadd3(vlo_hi, vhi_hi);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b03[nt].z, b03[nt].w);
        }
    }

    uint4 b47[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int br = nt * 8 + gid;
        b47[nt] = sm_b[br][(tid * 2 + 1) ^ (br & 7)];
    }

    const uint2 w2_lo = *reinterpret_cast<const uint2 *>(sm_chunk + 1024 + clane_lo * 16 + is_up * 8);
    const uint2 w2_hi = *reinterpret_cast<const uint2 *>(sm_chunk + 1024 + clane_hi * 16 + is_up * 8);
    const uint32_t sh = (uint32_t)tid << 3;

    uint32_t w0_v5, w0_v6;
    {
        const uint32_t a0 = ptq1_0_trit_last_iadd3(vlo_lo, vhi_lo);
        const uint32_t a1 = ptq1_0_trit_last_iadd3(vlo_hi, vhi_hi);
        const uint32_t v5 = ((w2_lo.x >> sh) & 0xFFu) | (((w2_hi.x >> sh) & 0xFFu) << 16);
        uint32_t a2, a3;
        decode_2bytes_4consec_v35(v5, a2, a3, w0_v5);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b47[nt].x, b47[nt].y);
    }
    {
        const uint32_t v6 = ((w2_lo.y >> sh) & 0xFFu) | (((w2_hi.y >> sh) & 0xFFu) << 16);
        uint32_t a0, a1;
        decode_2bytes_4consec_v35(v6, a0, a1, w0_v6);

        // Zero-IMAD, branchless carry gather reusing w0_v5 and w0_v6 across tid=0..3
        const uint32_t c56 = __byte_perm(w0_v5, w0_v6, 0x7531);
        const uint32_t p1 = __shfl_xor_sync(0xFFFFFFFFu, c56, 1);
        const uint32_t half_c = (tid & 1) ? __byte_perm(p1, c56, 0x7362) : __byte_perm(c56, p1, 0x5140);
        const uint32_t p2 = __shfl_xor_sync(0xFFFFFFFFu, half_c, 2);
        const uint32_t carry_lo = __byte_perm(half_c, p2, 0x5410);
        const uint32_t carry_hi = __byte_perm(half_c, p2, 0x7632);

        const uint32_t w3_lo = *reinterpret_cast<const uint32_t *>(sm_chunk + 1536 + clane_lo * 4);
        const uint32_t w3_hi = *reinterpret_cast<const uint32_t *>(sm_chunk + 1536 + clane_hi * 4);
        const uint32_t b7_sh = (uint32_t)(is_up * 16 + (tid & 1) * 8);
        const uint32_t v7 = ((w3_lo >> b7_sh) & 0xFFu) | (((w3_hi >> b7_sh) & 0xFFu) << 16);
        uint32_t b7_lo_d, b7_hi_d;
        decode_2bytes_b7_v35(v7, b7_lo_d, b7_hi_d);

        const uint32_t a2 = (tid < 2) ? carry_lo : b7_lo_d;
        const uint32_t a3 = (tid < 2) ? carry_hi : b7_hi_d;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) mma_m16n8k32_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b47[nt].z, b47[nt].w);

        const uint32_t sc_lo = sm_sc[clane_lo];
        const uint32_t sc_hi = sm_sc[clane_hi];
        const uint32_t d_pk = is_up ? __byte_perm(sc_lo, sc_hi, 0x7632) : __byte_perm(sc_lo, sc_hi, 0x5410);
        const float2 d_lh = __half22float2(*reinterpret_cast<const __half2 *>(&d_pk));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float2 db0 = sm_db[nt * 8 + 2 * tid + 0];
            const float2 db1 = sm_db[nt * 8 + 2 * tid + 1];
            acc[nt][0] = __fmaf_rn(d_lh.x, __fmaf_rn(db0.x, (float)c[nt][0], db0.y), acc[nt][0]);
            acc[nt][1] = __fmaf_rn(d_lh.x, __fmaf_rn(db1.x, (float)c[nt][1], db1.y), acc[nt][1]);
            acc[nt][2] = __fmaf_rn(d_lh.y, __fmaf_rn(db0.x, (float)c[nt][2], db0.y), acc[nt][2]);
            acc[nt][3] = __fmaf_rn(d_lh.y, __fmaf_rn(db1.x, (float)c[nt][3], db1.y), acc[nt][3]);
        }
    }
}

// Helper: copy 1..2 weight chunks of a single `it` into SMEM with w1 XOR-1 bank-conflict swizzle
template <int THREADS, int W1_XOR>
__device__ __forceinline__ void stage_w13_it_async(
    uint4 * __restrict__ s_q26_st,     // [2 * B4_CHUNK_U4]
    uint4 * __restrict__ s_sc_st,      // [2 * 8]
    const uint8_t * __restrict__ w13_q26,
    const uint32_t * __restrict__ w13_scales,
    const int64_t chunk0, const int iters, const int wt_cnt, const int it, const int th
) {
    const int64_t c0 = chunk0 + it;
    const uint4 * g0 = reinterpret_cast<const uint4 *>(w13_q26 + c0 * (B4_CHUNK_U4 * 16));
    const uint4 * g1 = reinterpret_cast<const uint4 *>(w13_q26 + (c0 + (wt_cnt > 1 ? iters : 0)) * (B4_CHUNK_U4 * 16));
    const int total_u4 = wt_cnt * B4_CHUNK_U4;
    for (int idx = th; idx < total_u4; idx += THREADS) {
        const int wt = (idx >= B4_CHUNK_U4) ? 1 : 0;
        const int u = idx - wt * B4_CHUNK_U4;
        const int u_dst = (W1_XOR != 0 && u >= 32 && u < 64) ? (u ^ W1_XOR) : u;
        const uint4 * src_p = (wt == 0) ? (g0 + u) : (g1 + u);
        cp_async_cg_16(s_q26_st + wt * B4_CHUNK_U4 + u_dst, src_p);
    }
    if (th < wt_cnt * 8) {
        const int wt = th >> 3;
        const int u = th & 7;
        const int64_t ci = c0 + wt * iters;
        const uint4 * gsc = reinterpret_cast<const uint4 *>(w13_scales + ci * 32);
        cp_async_cg_16(s_sc_st + th, gsc + u);
    }
}

template <int THREADS, int BM>
__device__ __forceinline__ void stage_b_kb_async(
    uint4 (* __restrict__ sm_b_st)[8],
    float2 * __restrict__ sm_db_st,
    const uint4 * __restrict__ y_tc_base,
    const float2 * __restrict__ y_db_base,
    const int32_t * __restrict__ sm_yrow,
    const int kb, const int num_y_rows, const int th
) {
    const int64_t kb_y = (int64_t)kb * num_y_rows;
#pragma unroll
    for (int idx = th; idx < BM * 8; idx += THREADS) {
        const int br = idx >> 3;
        const int bc = idx & 7;
        cp_async_cg_16(&sm_b_st[br][bc ^ (br & 7)], y_tc_base + (kb_y + sm_yrow[br]) * 8 + bc);
    }
    if (th < BM) {
        cp_async_ca_8(&sm_db_st[th], y_db_base + kb_y + sm_yrow[th]);
    }
}

// ---------------------------------------------------------------------------
// 1. Double-buffered weights + 2-stage XOR-swizzled sm_b w13 kernel
//    SMEM: 16,000 B (BM=32) | 11,584 B (BM=16)
// ---------------------------------------------------------------------------
template <int BM, int BN, int MIN_BLKS>
__launch_bounds__((BN / 16) * 32, MIN_BLKS)
__global__ void b4b10_v35_db_w13_kernel(
    const uint8_t * __restrict__ w13_q26,
    const uint32_t * __restrict__ w13_scales,
    const uint8_t * __restrict__ q8_tc,
    const int32_t * __restrict__ sorted_slot_ids,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    __nv_bfloat16 * __restrict__ dst,
    const int bpr, const int num_y_rows, const int K_top, const int N,
    const float gate_cap, const float up_cap,
    const int32_t * __restrict__ d_active_m = nullptr
) {
    if constexpr (BM > 16) {
        if (d_active_m != nullptr && d_active_m[0] <= (BM >> 1)) return;
    }
    constexpr int THREADS = (BN / 16) * 32;
    constexpr int NT = BM / 8;

    const int row_blk = blockIdx.x;
    const int tile_idx = blockIdx.y;
    const int e = tile_expert[tile_idx];
    if (e < 0) return;
    const int len = tile_len[tile_idx];
    if (len <= 0) return;

    const int num_wtiles = N >> 4;
    const int wtile0 = row_blk * 2;
    if (wtile0 >= num_wtiles) return;

    const int iters = bpr >> 1;
    const int wt_cnt = (wtile0 + 1 < num_wtiles) ? 2 : 1;

    __shared__ __align__(16) uint4  sm_q26[2][2 * B4_CHUNK_U4];
    __shared__ __align__(16) uint4  sm_sc[2][16];
    __shared__ __align__(16) uint4  sm_b_buf[2][BM][8];
    __shared__ __align__(16) float2 sm_db_buf[2][BM];
    __shared__ int32_t sm_yrow[BM];

    const int start = tile_start[tile_idx];
    const int th = threadIdx.x;
    const int warp_n = th >> 5;
    const int lane = th & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    if (th < BM) {
        const int slot = (th < len) ? sorted_slot_ids[start + th] : 0;
        sm_yrow[th] = (th < len) ? (slot / K_top) : 0;
    }
    __syncthreads();

    const int64_t chunk0 = ((int64_t)e * num_wtiles + wtile0) * iters;
    const uint4 * y_tc_base = reinterpret_cast<const uint4 *>(q8_tc);
    const float2 * y_db_base = reinterpret_cast<const float2 *>(q8_tc + (int64_t)bpr * num_y_rows * 128);

    // Preload stage 0
    stage_w13_it_async<THREADS, 1>(sm_q26[0], sm_sc[0], w13_q26, w13_scales, chunk0, iters, wt_cnt, 0, th);
    stage_b_kb_async<THREADS, BM>(sm_b_buf[0], sm_db_buf[0], y_tc_base, y_db_base, sm_yrow, 0, num_y_rows, th);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const int wt_loc = (warp_n >> 1 < wt_cnt) ? (warp_n >> 1) : 0;
    const int half_wt = warp_n & 1;
    const int is_up = gid & 1;
    const int pair_lo = half_wt * 8 + (gid >> 1);
    const int pair_hi = pair_lo + 4;

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f; }

    auto run_w13_kloop = [&]<int ACT_NT>() {
        float (&acc_sub)[ACT_NT][4] = *reinterpret_cast<float (*)[ACT_NT][4]>(acc);
#pragma unroll 1
        for (int it = 0; it < iters; ++it) {
            const int wst = it & 1;
            const int nwst = wst ^ 1;
            const uint8_t * w_ptr = reinterpret_cast<const uint8_t *>(sm_q26[wst] + wt_loc * B4_CHUNK_U4);
            const uint32_t * sc_ptr = reinterpret_cast<const uint32_t *>(sm_sc[wst] + wt_loc * 8);

            // Half 0 (kb = 2*it): prefetch b(2*it+1) + w(it+1) overlapped with slane=0 compute
            stage_b_kb_async<THREADS, ACT_NT * 8>(
                reinterpret_cast<uint4 (*)[8]>(sm_b_buf[1]), sm_db_buf[1],
                y_tc_base, y_db_base, sm_yrow, it * 2 + 1, num_y_rows, th);
            if (it + 1 < iters) {
                stage_w13_it_async<THREADS, 1>(sm_q26[nwst], sm_sc[nwst], w13_q26, w13_scales, chunk0, iters, wt_cnt, it + 1, th);
            }
            cp_async_commit();
            b4b10_v35_tc128_do_1blk<ACT_NT, 1>(
                w_ptr, sc_ptr, sm_b_buf[0], sm_db_buf[0], pair_lo * 2, pair_hi * 2, is_up, gid, tid, acc_sub);
            cp_async_wait<0>();
            __syncthreads();

            // Half 1 (kb = 2*it+1): prefetch b(2*it+2) overlapped with slane=1 compute
            if (it + 1 < iters) {
                stage_b_kb_async<THREADS, ACT_NT * 8>(
                    reinterpret_cast<uint4 (*)[8]>(sm_b_buf[0]), sm_db_buf[0],
                    y_tc_base, y_db_base, sm_yrow, it * 2 + 2, num_y_rows, th);
                cp_async_commit();
            }
            b4b10_v35_tc128_do_1blk<ACT_NT, 1>(
                w_ptr, sc_ptr, sm_b_buf[1], sm_db_buf[1], pair_lo * 2 + 1, pair_hi * 2 + 1, is_up, gid, tid, acc_sub);
            if (it + 1 < iters) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }
    };
    if constexpr (BM == 64) {
        if (len <= 48) {
            run_w13_kloop.template operator()<6>();
        } else {
            run_w13_kloop.template operator()<8>();
        }
    } else {
        run_w13_kloop.template operator()<NT>();
    }

    const int raw_row0 = row_blk * BN;
    const int w_row_lo = warp_n * 16 + gid;
    const int w_row_hi = w_row_lo + 8;
    const int out_lo = (raw_row0 + w_row_lo) >> 1;
    const int out_hi = (raw_row0 + w_row_hi) >> 1;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const float u0 = __shfl_xor_sync(0xFFFFFFFFu, acc[nt][0], 4);
        const float u1 = __shfl_xor_sync(0xFFFFFFFFu, acc[nt][1], 4);
        const float u2 = __shfl_xor_sync(0xFFFFFFFFu, acc[nt][2], 4);
        const float u3 = __shfl_xor_sync(0xFFFFFFFFu, acc[nt][3], 4);
        if ((gid & 1) == 0) {
            const int col0 = nt * 8 + 2 * tid;
            const int col1 = col0 + 1;
            if (col0 < len && out_lo < N) dst[(int64_t)(start + col0) * N + out_lo] = __float2bfloat16(eval_swiglu(acc[nt][0], u0, gate_cap, up_cap));
            if (col1 < len && out_lo < N) dst[(int64_t)(start + col1) * N + out_lo] = __float2bfloat16(eval_swiglu(acc[nt][1], u1, gate_cap, up_cap));
            if (col0 < len && out_hi < N) dst[(int64_t)(start + col0) * N + out_hi] = __float2bfloat16(eval_swiglu(acc[nt][2], u2, gate_cap, up_cap));
            if (col1 < len && out_hi < N) dst[(int64_t)(start + col1) * N + out_hi] = __float2bfloat16(eval_swiglu(acc[nt][3], u3, gate_cap, up_cap));
        }
    }
}


static inline void ensure_v35_db_w13_max_shared() {
    static bool done = false;
    if (done) return;
    cudaFuncSetAttribute(
        (const void *)b4b10_v35_db_w13_kernel<32, 64, 4>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared
    );
    cudaFuncSetAttribute(
        (const void *)b4b10_v35_db_w13_kernel<16, 64, 6>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared
    );
    cudaFuncSetAttribute(
        (const void *)b4b10_v35_db_w13_kernel<64, 64, 2>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared
    );
    done = true;
}

} // namespace v35_moe_prod

namespace v6_moe {
using namespace v34_b4b10;
using namespace v35_moe_prod;

template <int W1_XOR>
__device__ __forceinline__ void unpack_k01(
    const uint8_t * __restrict__ sm_chunk,
    const int clane_lo, const int clane_hi, const int is_up, const int tid,
    uint32_t & vlo_lo, uint32_t & vhi_lo, uint32_t & vlo_hi, uint32_t & vhi_hi,
    uint4 & ak0, uint4 & ak1
) {
    const int clane_lo_w = (W1_XOR != 0 && is_up) ? (clane_lo ^ W1_XOR) : clane_lo;
    const int clane_hi_w = (W1_XOR != 0 && is_up) ? (clane_hi ^ W1_XOR) : clane_hi;
    const uint32_t * w01_base = reinterpret_cast<const uint32_t *>(sm_chunk + (is_up ? 512 : 0));
    const uint32_t pk_lo = w01_base[clane_lo_w * 4 + tid];
    const uint32_t pk_hi = w01_base[clane_hi_w * 4 + tid];
    vlo_lo = __byte_perm(pk_lo, 0, 0x4140); vhi_lo = __byte_perm(pk_lo, 0, 0x4342);
    vlo_hi = __byte_perm(pk_hi, 0, 0x4140); vhi_hi = __byte_perm(pk_hi, 0, 0x4342);
    ak0.x = ptq1_0_trit_step_iadd3(vlo_lo, vhi_lo); ak0.y = ptq1_0_trit_step_iadd3(vlo_hi, vhi_hi);
    ak0.z = ptq1_0_trit_step_iadd3(vlo_lo, vhi_lo); ak0.w = ptq1_0_trit_step_iadd3(vlo_hi, vhi_hi);
    ak1.x = ptq1_0_trit_step_iadd3(vlo_lo, vhi_lo); ak1.y = ptq1_0_trit_step_iadd3(vlo_hi, vhi_hi);
    ak1.z = ptq1_0_trit_step_iadd3(vlo_lo, vhi_lo); ak1.w = ptq1_0_trit_step_iadd3(vlo_hi, vhi_hi);
}

__device__ __forceinline__ void unpack_k23(
    const uint8_t * __restrict__ sm_chunk,
    const int clane_lo, const int clane_hi, const int is_up, const int tid,
    const uint32_t vlo_lo, const uint32_t vhi_lo, const uint32_t vlo_hi, const uint32_t vhi_hi,
    uint4 & ak2, uint4 & ak3
) {
    const uint2 w2_lo = *reinterpret_cast<const uint2 *>(sm_chunk + 1024 + clane_lo * 16 + is_up * 8);
    const uint2 w2_hi = *reinterpret_cast<const uint2 *>(sm_chunk + 1024 + clane_hi * 16 + is_up * 8);
    const uint32_t sh = (uint32_t)tid << 3;
    uint32_t w0_v5, w0_v6;
    ak2.x = ptq1_0_trit_last_iadd3(vlo_lo, vhi_lo);
    ak2.y = ptq1_0_trit_last_iadd3(vlo_hi, vhi_hi);
    const uint32_t v5 = ((w2_lo.x >> sh) & 0xFFu) | (((w2_hi.x >> sh) & 0xFFu) << 16);
    decode_2bytes_4consec_v35(v5, ak2.z, ak2.w, w0_v5);
    const uint32_t v6 = ((w2_lo.y >> sh) & 0xFFu) | (((w2_hi.y >> sh) & 0xFFu) << 16);
    decode_2bytes_4consec_v35(v6, ak3.x, ak3.y, w0_v6);
    const uint32_t c56 = __byte_perm(w0_v5, w0_v6, 0x7531);
    const uint32_t p1 = __shfl_xor_sync(0xFFFFFFFFu, c56, 1);
    const uint32_t half_c = (tid & 1) ? __byte_perm(p1, c56, 0x7362) : __byte_perm(c56, p1, 0x5140);
    const uint32_t p2 = __shfl_xor_sync(0xFFFFFFFFu, half_c, 2);
    const uint32_t carry_lo = __byte_perm(half_c, p2, 0x5410);
    const uint32_t carry_hi = __byte_perm(half_c, p2, 0x7632);
    const uint32_t w3_lo = *reinterpret_cast<const uint32_t *>(sm_chunk + 1536 + clane_lo * 4);
    const uint32_t w3_hi = *reinterpret_cast<const uint32_t *>(sm_chunk + 1536 + clane_hi * 4);
    const uint32_t b7_sh = (uint32_t)(is_up * 16 + (tid & 1) * 8);
    const uint32_t v7 = ((w3_lo >> b7_sh) & 0xFFu) | (((w3_hi >> b7_sh) & 0xFFu) << 16);
    uint32_t b7_lo_d, b7_hi_d;
    decode_2bytes_b7_v35(v7, b7_lo_d, b7_hi_d);
    ak3.z = (tid < 2) ? carry_lo : b7_lo_d;
    ak3.w = (tid < 2) ? carry_hi : b7_hi_d;
}

template <int NT, int W1_XOR>
__device__ __forceinline__ void do_1blk_2n(
    const uint8_t * __restrict__ sm_chunk0, const uint32_t * __restrict__ sm_sc0,
    const int clane_lo0, const int clane_hi0,
    const uint8_t * __restrict__ sm_chunk1, const uint32_t * __restrict__ sm_sc1,
    const int clane_lo1, const int clane_hi1,
    const uint4 (* __restrict__ sm_b)[8], const float2 * __restrict__ sm_db,
    const int is_up, const int gid, const int tid,
    float (&acc0)[NT][4], float (&acc1)[NT][4]
) {
    uint32_t vlo_lo0, vhi_lo0, vlo_hi0, vhi_hi0;
    uint32_t vlo_lo1, vhi_lo1, vlo_hi1, vhi_hi1;
    uint4 a0_k0, a0_k1, a1_k0, a1_k1;
    unpack_k01<W1_XOR>(sm_chunk0, clane_lo0, clane_hi0, is_up, tid, vlo_lo0, vhi_lo0, vlo_hi0, vhi_hi0, a0_k0, a0_k1);
    unpack_k01<W1_XOR>(sm_chunk1, clane_lo1, clane_hi1, is_up, tid, vlo_lo1, vhi_lo1, vlo_hi1, vhi_hi1, a1_k0, a1_k1);
    int c0[NT][4], c1[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        c0[nt][0] = c0[nt][1] = c0[nt][2] = c0[nt][3] = 0;
        c1[nt][0] = c1[nt][1] = c1[nt][2] = c1[nt][3] = 0;
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int br = nt * 8 + gid;
        const uint4 b = sm_b[br][(tid * 2 + 0) ^ (br & 7)];
        mma_m16n8k32_s8(c0[nt][0], c0[nt][1], c0[nt][2], c0[nt][3], a0_k0.x, a0_k0.y, a0_k0.z, a0_k0.w, b.x, b.y);
        mma_m16n8k32_s8(c1[nt][0], c1[nt][1], c1[nt][2], c1[nt][3], a1_k0.x, a1_k0.y, a1_k0.z, a1_k0.w, b.x, b.y);
        mma_m16n8k32_s8(c0[nt][0], c0[nt][1], c0[nt][2], c0[nt][3], a0_k1.x, a0_k1.y, a0_k1.z, a0_k1.w, b.z, b.w);
        mma_m16n8k32_s8(c1[nt][0], c1[nt][1], c1[nt][2], c1[nt][3], a1_k1.x, a1_k1.y, a1_k1.z, a1_k1.w, b.z, b.w);
    }
    uint4 a0_k2, a0_k3, a1_k2, a1_k3;
    unpack_k23(sm_chunk0, clane_lo0, clane_hi0, is_up, tid, vlo_lo0, vhi_lo0, vlo_hi0, vhi_hi0, a0_k2, a0_k3);
    unpack_k23(sm_chunk1, clane_lo1, clane_hi1, is_up, tid, vlo_lo1, vhi_lo1, vlo_hi1, vhi_hi1, a1_k2, a1_k3);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int br = nt * 8 + gid;
        const uint4 b = sm_b[br][(tid * 2 + 1) ^ (br & 7)];
        mma_m16n8k32_s8(c0[nt][0], c0[nt][1], c0[nt][2], c0[nt][3], a0_k2.x, a0_k2.y, a0_k2.z, a0_k2.w, b.x, b.y);
        mma_m16n8k32_s8(c1[nt][0], c1[nt][1], c1[nt][2], c1[nt][3], a1_k2.x, a1_k2.y, a1_k2.z, a1_k2.w, b.x, b.y);
        mma_m16n8k32_s8(c0[nt][0], c0[nt][1], c0[nt][2], c0[nt][3], a0_k3.x, a0_k3.y, a0_k3.z, a0_k3.w, b.z, b.w);
        mma_m16n8k32_s8(c1[nt][0], c1[nt][1], c1[nt][2], c1[nt][3], a1_k3.x, a1_k3.y, a1_k3.z, a1_k3.w, b.z, b.w);
    }
    const uint32_t sc0_lo = sm_sc0[clane_lo0], sc0_hi = sm_sc0[clane_hi0];
    const uint32_t d0_pk = is_up ? __byte_perm(sc0_lo, sc0_hi, 0x7632) : __byte_perm(sc0_lo, sc0_hi, 0x5410);
    const float2 d0 = __half22float2(*reinterpret_cast<const __half2 *>(&d0_pk));
    const uint32_t sc1_lo = sm_sc1[clane_lo1], sc1_hi = sm_sc1[clane_hi1];
    const uint32_t d1_pk = is_up ? __byte_perm(sc1_lo, sc1_hi, 0x7632) : __byte_perm(sc1_lo, sc1_hi, 0x5410);
    const float2 d1 = __half22float2(*reinterpret_cast<const __half2 *>(&d1_pk));
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const float2 db0 = sm_db[nt * 8 + 2 * tid + 0];
        const float2 db1 = sm_db[nt * 8 + 2 * tid + 1];
        acc0[nt][0] = __fmaf_rn(d0.x, __fmaf_rn(db0.x, (float)c0[nt][0], db0.y), acc0[nt][0]);
        acc0[nt][1] = __fmaf_rn(d0.x, __fmaf_rn(db1.x, (float)c0[nt][1], db1.y), acc0[nt][1]);
        acc0[nt][2] = __fmaf_rn(d0.y, __fmaf_rn(db0.x, (float)c0[nt][2], db0.y), acc0[nt][2]);
        acc0[nt][3] = __fmaf_rn(d0.y, __fmaf_rn(db1.x, (float)c0[nt][3], db1.y), acc0[nt][3]);
        acc1[nt][0] = __fmaf_rn(d1.x, __fmaf_rn(db0.x, (float)c1[nt][0], db0.y), acc1[nt][0]);
        acc1[nt][1] = __fmaf_rn(d1.x, __fmaf_rn(db1.x, (float)c1[nt][1], db1.y), acc1[nt][1]);
        acc1[nt][2] = __fmaf_rn(d1.y, __fmaf_rn(db0.x, (float)c1[nt][2], db0.y), acc1[nt][2]);
        acc1[nt][3] = __fmaf_rn(d1.y, __fmaf_rn(db1.x, (float)c1[nt][3], db1.y), acc1[nt][3]);
    }
}

template <int THREADS, int W1_XOR>
__device__ __forceinline__ void stage_w13_nwt_async(
    uint4 * __restrict__ s_q26_st, uint4 * __restrict__ s_sc_st,
    const uint8_t * __restrict__ w13_q26, const uint32_t * __restrict__ w13_scales,
    const int64_t chunk0, const int iters, const int wt_cnt, const int it, const int th
) {
    const int64_t c0 = chunk0 + it;
    const int total_u4 = wt_cnt * B4_CHUNK_U4;
#pragma unroll
    for (int idx = th; idx < total_u4; idx += THREADS) {
        const int wt = idx / B4_CHUNK_U4;
        const int u  = idx - wt * B4_CHUNK_U4;
        const int u_dst = (W1_XOR != 0 && u >= 32 && u < 64) ? (u ^ W1_XOR) : u;
        cp_async_cg_16(s_q26_st + wt * B4_CHUNK_U4 + u_dst,
            reinterpret_cast<const uint4 *>(w13_q26 + (c0 + (int64_t)wt * iters) * (B4_CHUNK_U4 * 16)) + u);
    }
    if (th < wt_cnt * 8) {
        const int wt = th >> 3, u = th & 7;
        cp_async_cg_16(s_sc_st + th, reinterpret_cast<const uint4 *>(w13_scales + (c0 + (int64_t)wt * iters) * 32) + u);
    }
}

// 4-warp 2-pass BN=128+128 Fused W13 + Paired-Row SwiGLU + FWHT-128 + Q8_128 (BM in {32, 64}, static-K, ACT_NT fast-path, 0 spills, 2 CTAs/SM!)
template <int BM, int MIN_BLKS, int STATIC_BPR = 0>
__launch_bounds__(128, MIN_BLKS)
__global__ void b4b10_v6_w13_2pass_fused_kernel(
    const uint8_t * __restrict__ w13_q26, const uint32_t * __restrict__ w13_scales,
    const uint8_t * __restrict__ q8_tc, const int32_t * __restrict__ sorted_slot_ids,
    const int32_t * __restrict__ tile_expert, const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len, const float * __restrict__ signs_down,
    uint8_t * __restrict__ q8_inter,
    const int bpr, const int num_y_rows, const int K_top, const int N, const int T_total,
    const float gate_cap, const float up_cap,
    const int32_t * __restrict__ d_active_m = nullptr
) {
    if constexpr (BM > 16) {
        if (d_active_m != nullptr && d_active_m[0] <= (BM >> 1)) return;
    }
    constexpr int THREADS = 128, NT = BM / 8;
    const int kb_out = blockIdx.x, tile_idx = blockIdx.y;
    const int e = tile_expert[tile_idx];
    if (e < 0) return;
    const int len = tile_len[tile_idx];
    if (len <= 0) return;
    const int num_wtiles = N >> 4, bpr_I = N >> 7, wtile_base = kb_out * 8;
    if (wtile_base >= num_wtiles) return;
    const int bpr_eff = (STATIC_BPR > 0) ? STATIC_BPR : bpr;
    const int iters = bpr_eff >> 1;

    constexpr int SM_STRIDE = 68; // +4 BF16 pad eliminates 4-way SMEM bank conflict on paired-row SwiGLU store
    __shared__ __align__(16) __nv_bfloat16 sm_inter_lo[BM][SM_STRIDE];
    __shared__ union {
        struct {
            __align__(16) uint4  q26[2][4 * B4_CHUNK_U4];
            __align__(16) uint4  sc[2][32];
            __align__(16) uint4  b[2][BM][8];
            __align__(16) float2 db[2][BM];
            int32_t yrow[BM];
        } gemm;
        __align__(16) __nv_bfloat16 inter_hi[BM][SM_STRIDE];
    } sm;

    const int start = tile_start[tile_idx];
    const int th = threadIdx.x, warp_n = th >> 5, lane = th & 31, gid = lane >> 2, tid = lane & 3;
    if (th < BM) {
        const int slot = (th < len) ? sorted_slot_ids[start + th] : 0;
        sm.gemm.yrow[th] = (th < len) ? (slot / K_top) : 0;
    }
    __syncthreads();

    const uint4 * y_tc_base = reinterpret_cast<const uint4 *>(q8_tc);
    const float2 * y_db_base = reinterpret_cast<const float2 *>(q8_tc + (int64_t)bpr_eff * num_y_rows * 128);
    const int is_up = gid & 1;
    const int p0_lo = (gid >> 1), p0_hi = p0_lo + 4;
    const int p1_lo = 8 + (gid >> 1), p1_hi = p1_lo + 4;

    auto run_half_nt = [&]<int ACT_NT>(int half_idx, __nv_bfloat16 * dst_sm) {
        const int wtile0 = wtile_base + half_idx * 4;
        // Inkling-2-Mini (I % 128 == 0 -> num_wtiles % 8 == 0) always has 4 full weight tiles per half.
        const int wt_cnt = (STATIC_BPR > 0) ? 4 : min(4, num_wtiles - wtile0);
        if (wt_cnt <= 0) return;
        const int64_t chunk0 = ((int64_t)e * num_wtiles + wtile0) * iters;
        const int wt_loc = (STATIC_BPR > 0) ? warp_n : ((warp_n < wt_cnt) ? warp_n : 0);

        stage_w13_nwt_async<THREADS, 1>(sm.gemm.q26[0], sm.gemm.sc[0], w13_q26, w13_scales, chunk0, iters, wt_cnt, 0, th);
        stage_b_kb_async<THREADS, ACT_NT * 8>(
            reinterpret_cast<uint4 (*)[8]>(sm.gemm.b[0]), sm.gemm.db[0],
            y_tc_base, y_db_base, sm.gemm.yrow, 0, num_y_rows, th);
        cp_async_commit(); cp_async_wait<0>(); __syncthreads();

        float acc0[ACT_NT][4], acc1[ACT_NT][4];
#pragma unroll
        for (int nt = 0; nt < ACT_NT; ++nt) {
            acc0[nt][0] = acc0[nt][1] = acc0[nt][2] = acc0[nt][3] = 0.0f;
            acc1[nt][0] = acc1[nt][1] = acc1[nt][2] = acc1[nt][3] = 0.0f;
        }
#pragma unroll 1
        for (int it = 0; it < iters; ++it) {
            const int wst = it & 1, nwst = wst ^ 1;
            const uint8_t * w_ptr = reinterpret_cast<const uint8_t *>(sm.gemm.q26[wst] + wt_loc * B4_CHUNK_U4);
            const uint32_t * sc_ptr = reinterpret_cast<const uint32_t *>(sm.gemm.sc[wst] + wt_loc * 8);
            stage_b_kb_async<THREADS, ACT_NT * 8>(
                reinterpret_cast<uint4 (*)[8]>(sm.gemm.b[1]), sm.gemm.db[1],
                y_tc_base, y_db_base, sm.gemm.yrow, it * 2 + 1, num_y_rows, th);
            if (it + 1 < iters) stage_w13_nwt_async<THREADS, 1>(sm.gemm.q26[nwst], sm.gemm.sc[nwst], w13_q26, w13_scales, chunk0, iters, wt_cnt, it + 1, th);
            cp_async_commit();
            do_1blk_2n<ACT_NT, 1>(w_ptr, sc_ptr, p0_lo * 2, p0_hi * 2, w_ptr, sc_ptr, p1_lo * 2, p1_hi * 2, sm.gemm.b[0], sm.gemm.db[0], is_up, gid, tid, acc0, acc1);
            cp_async_wait<0>(); __syncthreads();
            if (it + 1 < iters) {
                stage_b_kb_async<THREADS, ACT_NT * 8>(
                    reinterpret_cast<uint4 (*)[8]>(sm.gemm.b[0]), sm.gemm.db[0],
                    y_tc_base, y_db_base, sm.gemm.yrow, it * 2 + 2, num_y_rows, th);
                cp_async_commit();
            }
            do_1blk_2n<ACT_NT, 1>(w_ptr, sc_ptr, p0_lo * 2 + 1, p0_hi * 2 + 1, w_ptr, sc_ptr, p1_lo * 2 + 1, p1_hi * 2 + 1, sm.gemm.b[1], sm.gemm.db[1], is_up, gid, tid, acc0, acc1);
            if (it + 1 < iters) { cp_async_wait<0>(); __syncthreads(); }
        }
        __syncthreads();
        if (warp_n < wt_cnt) {
            const int base_col = warp_n * 16;
            // Paired-row SwiGLU: even gid computes r0, odd gid computes r1 concurrently (2x throughput, 2 shuffles vs 4).
            auto emit_sm = [&](float (&acc)[ACT_NT][4], int sub_off) {
                const int c_lo = base_col + ((sub_off + gid) >> 1);
                const int c_hi = base_col + ((sub_off + gid + 8) >> 1);
#pragma unroll
                for (int nt = 0; nt < ACT_NT; ++nt) {
                    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, is_up ? acc[nt][0] : acc[nt][1], 4);
                    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, is_up ? acc[nt][2] : acc[nt][3], 4);
                    const float g_lo = is_up ? p0 : acc[nt][0];
                    const float u_lo = is_up ? acc[nt][1] : p0;
                    const float g_hi = is_up ? p2 : acc[nt][2];
                    const float u_hi = is_up ? acc[nt][3] : p2;
                    const int r = nt * 8 + 2 * tid + is_up;
                    if (r < len) {
                        dst_sm[r * SM_STRIDE + c_lo] = __float2bfloat16(eval_swiglu(g_lo, u_lo, gate_cap, up_cap));
                        dst_sm[r * SM_STRIDE + c_hi] = __float2bfloat16(eval_swiglu(g_hi, u_hi, gate_cap, up_cap));
                    }
                }
            };
            emit_sm(acc0, 0);
            emit_sm(acc1, 16);
        }
        __syncthreads();
    };

    if constexpr (BM == 64) {
        if (len <= 48) {
            run_half_nt.template operator()<6>(0, &sm_inter_lo[0][0]);
            run_half_nt.template operator()<6>(1, &sm.inter_hi[0][0]);
        } else {
            run_half_nt.template operator()<8>(0, &sm_inter_lo[0][0]);
            run_half_nt.template operator()<8>(1, &sm.inter_hi[0][0]);
        }
    } else if constexpr (BM == 32) {
        if (len <= 24) {
            run_half_nt.template operator()<3>(0, &sm_inter_lo[0][0]);
            run_half_nt.template operator()<3>(1, &sm.inter_hi[0][0]);
        } else {
            run_half_nt.template operator()<4>(0, &sm_inter_lo[0][0]);
            run_half_nt.template operator()<4>(1, &sm.inter_hi[0][0]);
        }
    } else {
        run_half_nt.template operator()<NT>(0, &sm_inter_lo[0][0]);
        run_half_nt.template operator()<NT>(1, &sm.inter_hi[0][0]);
    }

    const float * sgn = signs_down + kb_out * 128;
    const float sg0 = __ldg(sgn +   0 + lane);
    const float sg1 = __ldg(sgn +  32 + lane);
    const float sg2 = __ldg(sgn +  64 + lane);
    const float sg3 = __ldg(sgn +  96 + lane);
    for (int r = warp_n; r < len; r += 4) {
        const float x0 = __bfloat162float(sm_inter_lo[r][  0 + lane]) * sg0;
        const float x1 = __bfloat162float(sm_inter_lo[r][ 32 + lane]) * sg1;
        const float x2 = __bfloat162float(sm.inter_hi[r][  0 + lane]) * sg2;
        const float x3 = __bfloat162float(sm.inter_hi[r][ 32 + lane]) * sg3;
        quantize_store_q8_128_moe_warp<true, true>(x0, x1, x2, x3, q8_inter, bpr_I, kb_out, T_total, start + r, lane);
    }
}

// 8-warp BN=256 Fused W13 + Paired-Row SwiGLU + FWHT-128 + Q8_128 (BM=16, static-K, 0 spills, 2 CTAs/SM!)
template <int BM, int MIN_BLKS, int STATIC_BPR = 0>
__launch_bounds__(256, MIN_BLKS)
__global__ void b4b10_v6_w13_8w_fused_kernel(
    const uint8_t * __restrict__ w13_q26, const uint32_t * __restrict__ w13_scales,
    const uint8_t * __restrict__ q8_tc, const int32_t * __restrict__ sorted_slot_ids,
    const int32_t * __restrict__ tile_expert, const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len, const float * __restrict__ signs_down,
    uint8_t * __restrict__ q8_inter,
    const int bpr, const int num_y_rows, const int K_top, const int N, const int T_total,
    const float gate_cap, const float up_cap,
    const int32_t * __restrict__ d_active_m = nullptr
) {
    if constexpr (BM > 16) {
        if (d_active_m != nullptr && d_active_m[0] <= (BM >> 1)) return;
    }
    constexpr int THREADS = 256, NT = BM / 8;
    const int kb_out = blockIdx.x, tile_idx = blockIdx.y;
    const int e = tile_expert[tile_idx];
    if (e < 0) return;
    const int len = tile_len[tile_idx];
    if (len <= 0) return;
    const int num_wtiles = N >> 4, bpr_I = N >> 7, wtile0 = kb_out * 8;
    if (wtile0 >= num_wtiles) return;
    const int bpr_eff = (STATIC_BPR > 0) ? STATIC_BPR : bpr;
    const int iters = bpr_eff >> 1, wt_cnt = min(8, num_wtiles - wtile0);

    __shared__ union {
        struct {
            __align__(16) uint4  q26[2][8 * B4_CHUNK_U4];
            __align__(16) uint4  sc[2][64];
            __align__(16) uint4  b[2][BM][8];
            __align__(16) float2 db[2][BM];
            int32_t yrow[BM];
        } gemm;
        __align__(16) __nv_bfloat16 inter[BM][128];
    } sm;

    const int start = tile_start[tile_idx];
    const int th = threadIdx.x, warp_n = th >> 5, lane = th & 31, gid = lane >> 2, tid = lane & 3;
    if (th < BM) {
        const int slot = (th < len) ? sorted_slot_ids[start + th] : 0;
        sm.gemm.yrow[th] = (th < len) ? (slot / K_top) : 0;
    }
    __syncthreads();

    const int64_t chunk0 = ((int64_t)e * num_wtiles + wtile0) * iters;
    const uint4 * y_tc_base = reinterpret_cast<const uint4 *>(q8_tc);
    const float2 * y_db_base = reinterpret_cast<const float2 *>(q8_tc + (int64_t)bpr_eff * num_y_rows * 128);
    stage_w13_nwt_async<THREADS, 1>(sm.gemm.q26[0], sm.gemm.sc[0], w13_q26, w13_scales, chunk0, iters, wt_cnt, 0, th);

    const int wt_loc = (warp_n < wt_cnt) ? warp_n : 0;
    const int is_up = gid & 1, p0_lo = (gid >> 1), p0_hi = p0_lo + 4, p1_lo = 8 + (gid >> 1), p1_hi = p1_lo + 4;
    float acc0[NT][4], acc1[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc0[nt][0] = acc0[nt][1] = acc0[nt][2] = acc0[nt][3] = 0.0f;
        acc1[nt][0] = acc1[nt][1] = acc1[nt][2] = acc1[nt][3] = 0.0f;
    }
    auto run_w13_8w = [&]<int ACT_NT>() {
        float (&a0)[ACT_NT][4] = *reinterpret_cast<float (*)[ACT_NT][4]>(acc0);
        float (&a1)[ACT_NT][4] = *reinterpret_cast<float (*)[ACT_NT][4]>(acc1);
        stage_b_kb_async<THREADS, ACT_NT * 8>(
            reinterpret_cast<uint4 (*)[8]>(sm.gemm.b[0]), sm.gemm.db[0],
            y_tc_base, y_db_base, sm.gemm.yrow, 0, num_y_rows, th);
        cp_async_commit(); cp_async_wait<0>(); __syncthreads();
#pragma unroll 1
        for (int it = 0; it < iters; ++it) {
            const int wst = it & 1, nwst = wst ^ 1;
            const uint8_t * w_ptr = reinterpret_cast<const uint8_t *>(sm.gemm.q26[wst] + wt_loc * B4_CHUNK_U4);
            const uint32_t * sc_ptr = reinterpret_cast<const uint32_t *>(sm.gemm.sc[wst] + wt_loc * 8);
            stage_b_kb_async<THREADS, ACT_NT * 8>(
                reinterpret_cast<uint4 (*)[8]>(sm.gemm.b[1]), sm.gemm.db[1],
                y_tc_base, y_db_base, sm.gemm.yrow, it * 2 + 1, num_y_rows, th);
            if (it + 1 < iters) stage_w13_nwt_async<THREADS, 1>(sm.gemm.q26[nwst], sm.gemm.sc[nwst], w13_q26, w13_scales, chunk0, iters, wt_cnt, it + 1, th);
            cp_async_commit();
            do_1blk_2n<ACT_NT, 1>(w_ptr, sc_ptr, p0_lo * 2, p0_hi * 2, w_ptr, sc_ptr, p1_lo * 2, p1_hi * 2, sm.gemm.b[0], sm.gemm.db[0], is_up, gid, tid, a0, a1);
            cp_async_wait<0>(); __syncthreads();
            if (it + 1 < iters) {
                stage_b_kb_async<THREADS, ACT_NT * 8>(
                    reinterpret_cast<uint4 (*)[8]>(sm.gemm.b[0]), sm.gemm.db[0],
                    y_tc_base, y_db_base, sm.gemm.yrow, it * 2 + 2, num_y_rows, th);
                cp_async_commit();
            }
            do_1blk_2n<ACT_NT, 1>(w_ptr, sc_ptr, p0_lo * 2 + 1, p0_hi * 2 + 1, w_ptr, sc_ptr, p1_lo * 2 + 1, p1_hi * 2 + 1, sm.gemm.b[1], sm.gemm.db[1], is_up, gid, tid, a0, a1);
            if (it + 1 < iters) { cp_async_wait<0>(); __syncthreads(); }
        }
    };
    if constexpr (BM == 64) {
        if (len <= 48) run_w13_8w.template operator()<6>();
        else           run_w13_8w.template operator()<8>();
    } else if constexpr (BM == 32) {
        if (len <= 24) run_w13_8w.template operator()<3>();
        else           run_w13_8w.template operator()<4>();
    } else if constexpr (BM == 16) {
        // 81% of t16 tiles have len<=8: halve MMAs + sm_b staging + scale FMAs (0 spills!)
        if (len <= 8)  run_w13_8w.template operator()<1>();
        else           run_w13_8w.template operator()<2>();
    } else {
        run_w13_8w.template operator()<NT>();
    }
    __syncthreads();
    if (warp_n < wt_cnt) {
        const int base_col = warp_n * 16;
        auto emit_sm = [&](float (&acc)[NT][4], int sub_off) {
            const int c_lo = base_col + ((sub_off + gid) >> 1), c_hi = base_col + ((sub_off + gid + 8) >> 1);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const float p0 = __shfl_xor_sync(0xFFFFFFFFu, is_up ? acc[nt][0] : acc[nt][1], 4);
                const float p2 = __shfl_xor_sync(0xFFFFFFFFu, is_up ? acc[nt][2] : acc[nt][3], 4);
                const float g_lo = is_up ? p0 : acc[nt][0];
                const float u_lo = is_up ? acc[nt][1] : p0;
                const float g_hi = is_up ? p2 : acc[nt][2];
                const float u_hi = is_up ? acc[nt][3] : p2;
                const int r = nt * 8 + 2 * tid + is_up;
                if (r < len) {
                    sm.inter[r][c_lo] = __float2bfloat16(eval_swiglu(g_lo, u_lo, gate_cap, up_cap));
                    sm.inter[r][c_hi] = __float2bfloat16(eval_swiglu(g_hi, u_hi, gate_cap, up_cap));
                }
            }
        };
        emit_sm(acc0, 0); emit_sm(acc1, 16);
    }
    __syncthreads();
    const float * sgn = signs_down + kb_out * 128;
    const float sg0 = __ldg(sgn + 0 + lane), sg1 = __ldg(sgn + 32 + lane), sg2 = __ldg(sgn + 64 + lane), sg3 = __ldg(sgn + 96 + lane);
    for (int r = warp_n; r < len; r += 8) {
        quantize_store_q8_128_moe_warp<true, true>(
            __bfloat162float(sm.inter[r][0 + lane]) * sg0, __bfloat162float(sm.inter[r][32 + lane]) * sg1,
            __bfloat162float(sm.inter[r][64 + lane]) * sg2, __bfloat162float(sm.inter[r][96 + lane]) * sg3,
            q8_inter, bpr_I, kb_out, T_total, start + r, lane);
    }
}

// 4-warp BN=128 Dual-Slab W2 (BM in {32, 64}, static-K, ACT_NT fast-path, 0 spills, 2 CTAs/SM!)
template <int BM, int STATIC_BPR = 0>
__launch_bounds__(128, 2)
__global__ void b4b10_v6_slab_w2_bn128_kernel(
    const uint8_t * __restrict__ w2_q26, const uint32_t * __restrict__ w2_scales,
    const uint8_t * __restrict__ q8_tc, const int32_t * __restrict__ sorted_slot_ids,
    const int32_t * __restrict__ tile_expert, const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len, const float * __restrict__ topk_weights,
    float * __restrict__ out_fp32,
    const int bpr, const int num_y_rows, const int K_top, const int N,
    const int32_t * __restrict__ d_active_m = nullptr
) {
    if (d_active_m != nullptr && d_active_m[0] <= (BM >> 1)) return;
    constexpr int THREADS = 128, NT = BM / 8;
    const int row_blk = blockIdx.x, tile_idx = blockIdx.y;
    const int e = tile_expert[tile_idx];
    if (e < 0) return;
    const int len = tile_len[tile_idx];
    if (len <= 0) return;
    const int num_wtiles = N >> 6, rb0 = row_blk * 2;
    if (rb0 >= num_wtiles) return;
    const int rb_cnt = (rb0 + 1 < num_wtiles) ? 2 : 1;
    const int bpr_eff = (STATIC_BPR > 0) ? STATIC_BPR : bpr;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    const size_t q26_slab_b = (size_t)bpr_eff * (B4_CHUNK_U4 * 16);
    const size_t sc_slab_b  = (size_t)bpr_eff * 128;
    uint8_t  * sm_q26_0 = smem_raw;
    uint8_t  * sm_q26_1 = smem_raw + q26_slab_b;
    uint32_t * sm_sc_0  = reinterpret_cast<uint32_t *>(smem_raw + 2 * q26_slab_b);
    uint32_t * sm_sc_1  = reinterpret_cast<uint32_t *>(smem_raw + 2 * q26_slab_b + sc_slab_b);

    __shared__ __align__(16) uint4  sm_b[2][BM][8];
    __shared__ __align__(16) float2 sm_db[2][BM];
    __shared__ int32_t sm_slots[BM];
    __shared__ float   sm_wts[BM];

    const int start = tile_start[tile_idx];
    const int th = threadIdx.x, warp_n = th >> 5, lane = th & 31, gid = lane >> 2, tid = lane & 3;
    if (th < BM) {
        const int slot = (th < len) ? sorted_slot_ids[start + th] : -1;
        sm_slots[th] = slot;
        sm_wts[th] = (slot >= 0) ? topk_weights[slot] : 0.0f;
    }

    const int64_t chunk0 = ((int64_t)e * num_wtiles + rb0) * bpr_eff;
    const int n_q26_u4 = bpr_eff * B4_CHUNK_U4;
    const uint4 * g0 = reinterpret_cast<const uint4 *>(w2_q26 + chunk0 * (B4_CHUNK_U4 * 16));
    const uint4 * g1 = reinterpret_cast<const uint4 *>(w2_q26 + (chunk0 + (rb_cnt > 1 ? bpr_eff : 0)) * (B4_CHUNK_U4 * 16));
    for (int i = th; i < n_q26_u4; i += THREADS) {
        cp_async_cg_16(reinterpret_cast<uint4 *>(sm_q26_0) + i, g0 + i);
        if (rb_cnt > 1) cp_async_cg_16(reinterpret_cast<uint4 *>(sm_q26_1) + i, g1 + i);
    }
    const int n_sc_u4 = bpr_eff * 8;
    const uint4 * gs0 = reinterpret_cast<const uint4 *>(w2_scales + chunk0 * 32);
    const uint4 * gs1 = reinterpret_cast<const uint4 *>(w2_scales + (chunk0 + (rb_cnt > 1 ? bpr_eff : 0)) * 32);
    for (int i = th; i < n_sc_u4; i += THREADS) {
        cp_async_cg_16(reinterpret_cast<uint4 *>(sm_sc_0) + i, gs0 + i);
        if (rb_cnt > 1) cp_async_cg_16(reinterpret_cast<uint4 *>(sm_sc_1) + i, gs1 + i);
    }

    const uint4 * y_tc_base = reinterpret_cast<const uint4 *>(q8_tc);
    const float2 * y_db_base = reinterpret_cast<const float2 *>(q8_tc + (int64_t)bpr_eff * num_y_rows * 128);
    auto stage_b_w2 = [&]<int ACT_BM>(int st, int kb) {
        const int64_t kb_y = (int64_t)kb * num_y_rows;
#pragma unroll
        for (int idx = th; idx < ACT_BM * 8; idx += THREADS) {
            const int br = idx >> 3, bc = idx & 7;
            const int yr = (br < len) ? (start + br) : 0;
            cp_async_cg_16(&sm_b[st][br][bc ^ (br & 7)], y_tc_base + (kb_y + yr) * 8 + bc);
        }
        if (th < ACT_BM) {
            const int yr = (th < len) ? (start + th) : 0;
            cp_async_ca_8(&sm_db[st][th], y_db_base + kb_y + yr);
        }
        cp_async_commit();
    };

    stage_b_w2.template operator()<BM>(0, 0);
    cp_async_wait<0>();
    __syncthreads();

    float acc0[NT][4], acc1[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc0[nt][0] = acc0[nt][1] = acc0[nt][2] = acc0[nt][3] = 0.0f;
        acc1[nt][0] = acc1[nt][1] = acc1[nt][2] = acc1[nt][3] = 0.0f;
    }

    const int is_up = gid & 1, clane_lo = warp_n * 8 + (gid >> 1), clane_hi = clane_lo + 4;
    auto run_w2 = [&]<int ACT_NT>() {
        float (&a0)[ACT_NT][4] = *reinterpret_cast<float (*)[ACT_NT][4]>(acc0);
        float (&a1)[ACT_NT][4] = *reinterpret_cast<float (*)[ACT_NT][4]>(acc1);
#pragma unroll 1
        for (int kb = 0; kb < bpr_eff; ++kb) {
            const int st = kb & 1;
            if (kb + 1 < bpr_eff) stage_b_w2.template operator()<ACT_NT * 8>(st ^ 1, kb + 1);
            const size_t q_off = (size_t)kb * (B4_CHUNK_U4 * 16);
            const size_t s_off = (size_t)kb * 32;
            do_1blk_2n<ACT_NT, 0>(
                sm_q26_0 + q_off, sm_sc_0 + s_off, clane_lo, clane_hi,
                (rb_cnt > 1 ? sm_q26_1 : sm_q26_0) + q_off, (rb_cnt > 1 ? sm_sc_1 : sm_sc_0) + s_off, clane_lo, clane_hi,
                sm_b[st], sm_db[st], is_up, gid, tid, a0, a1);
            if (kb + 1 < bpr_eff) { cp_async_wait<0>(); __syncthreads(); }
        }
    };
    if constexpr (BM == 64) {
        if (len <= 48) run_w2.template operator()<6>();
        else           run_w2.template operator()<8>();
    } else if constexpr (BM == 32) {
        if (len <= 24) run_w2.template operator()<3>();
        else           run_w2.template operator()<4>();
    } else {
        run_w2.template operator()<NT>();
    }

    auto emit = [&](float (&acc)[NT][4], int rb) {
        const int out_lo = rb * 64 + warp_n * 16 + gid, out_hi = out_lo + 8;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int col0 = nt * 8 + 2 * tid, col1 = col0 + 1;
            const int slot0 = (col0 < len) ? sm_slots[col0] : -1;
            const int slot1 = (col1 < len) ? sm_slots[col1] : -1;
            if (slot0 >= 0) {
                const int tok0 = slot0 / K_top; const float w0 = sm_wts[col0];
                if (out_lo < N) atomicAdd(&out_fp32[(int64_t)tok0 * N + out_lo], w0 * acc[nt][0]);
                if (out_hi < N) atomicAdd(&out_fp32[(int64_t)tok0 * N + out_hi], w0 * acc[nt][2]);
            }
            if (slot1 >= 0) {
                const int tok1 = slot1 / K_top; const float w1 = sm_wts[col1];
                if (out_lo < N) atomicAdd(&out_fp32[(int64_t)tok1 * N + out_lo], w1 * acc[nt][1]);
                if (out_hi < N) atomicAdd(&out_fp32[(int64_t)tok1 * N + out_hi], w1 * acc[nt][3]);
            }
        }
    };
    emit(acc0, rb0);
    if (rb_cnt > 1) emit(acc1, rb0 + 1);
}

// 4-warp Double-Buffered W2 t16 (8,064 B static SMEM, 83 regs, 0 spills, 4 CTAs/SM, static-K, ACT_NT=1 for len<=8 -> -7.1ms!)
template <int STATIC_BPR = 0>
__launch_bounds__(128, 4)
__global__ void b4b10_v6_w2_t16_db_kernel(
    const uint8_t * __restrict__ w2_q26, const uint32_t * __restrict__ w2_scales,
    const uint8_t * __restrict__ q8_tc, const int32_t * __restrict__ sorted_slot_ids,
    const int32_t * __restrict__ tile_expert, const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len, const float * __restrict__ topk_weights,
    float * __restrict__ out_fp32,
    const int bpr, const int num_y_rows, const int K_top, const int N
) {
    const int row_blk = blockIdx.x, tile_idx = blockIdx.y;
    const int e = tile_expert[tile_idx];
    if (e < 0) return;
    const int len = tile_len[tile_idx];
    if (len <= 0) return;
    const int num_wtiles = N >> 6;
    if (row_blk >= num_wtiles) return;
    const int bpr_eff = (STATIC_BPR > 0) ? STATIC_BPR : bpr;

    __shared__ __align__(16) uint4  sm_q26[2][B4_CHUNK_U4];
    __shared__ __align__(16) uint4  sm_sc[2][8];
    __shared__ __align__(16) uint4  sm_b[2][16][8];
    __shared__ __align__(16) float2 sm_db[2][16];
    __shared__ int32_t sm_slots[16];
    __shared__ float   sm_wts[16];

    const int start = tile_start[tile_idx];
    const int th = threadIdx.x, warp_n = th >> 5, lane = th & 31, gid = lane >> 2, tid = lane & 3;
    if (th < 16) {
        const int slot = (th < len) ? sorted_slot_ids[start + th] : -1;
        sm_slots[th] = slot;
        sm_wts[th] = (slot >= 0) ? topk_weights[slot] : 0.0f;
    }

    const int64_t chunk0 = ((int64_t)e * num_wtiles + row_blk) * bpr_eff;
    const uint4 * g_q26 = reinterpret_cast<const uint4 *>(w2_q26 + chunk0 * (B4_CHUNK_U4 * 16));
    const uint4 * g_sc  = reinterpret_cast<const uint4 *>(w2_scales + chunk0 * 32);
    const uint4 * y_tc_base = reinterpret_cast<const uint4 *>(q8_tc);
    const float2 * y_db_base = reinterpret_cast<const float2 *>(q8_tc + (int64_t)bpr_eff * num_y_rows * 128);

    auto stage_kb = [&]<int ACT_BM>(int st, int kb) {
        if (th < B4_CHUNK_U4) cp_async_cg_16(&sm_q26[st][th], g_q26 + kb * B4_CHUNK_U4 + th);
        if (th < 8)           cp_async_cg_16(&sm_sc[st][th],  g_sc  + kb * 8 + th);
        const int64_t kb_y = (int64_t)kb * num_y_rows;
#pragma unroll
        for (int idx = th; idx < ACT_BM * 8; idx += 128) {
            const int br = idx >> 3, bc = idx & 7;
            const int yr = (br < len) ? (start + br) : 0;
            cp_async_cg_16(&sm_b[st][br][bc ^ (br & 7)], y_tc_base + (kb_y + yr) * 8 + bc);
        }
        if (th < ACT_BM) {
            const int yr = (th < len) ? (start + th) : 0;
            cp_async_ca_8(&sm_db[st][th], y_db_base + kb_y + yr);
        }
        cp_async_commit();
    };

    float acc[2][4];
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;
    const int is_up = gid & 1, clane_lo = warp_n * 8 + (gid >> 1), clane_hi = clane_lo + 4;

    auto run_loop = [&]<int ACT_NT>() {
        float (&a)[ACT_NT][4] = *reinterpret_cast<float (*)[ACT_NT][4]>(acc);
        stage_kb.template operator()<ACT_NT * 8>(0, 0);
        cp_async_wait<0>(); __syncthreads();
#pragma unroll 1
        for (int kb = 0; kb < bpr_eff; ++kb) {
            const int st = kb & 1;
            if (kb + 1 < bpr_eff) stage_kb.template operator()<ACT_NT * 8>(st ^ 1, kb + 1);
            v35_moe_prod::b4b10_v35_tc128_do_1blk<ACT_NT, 0>(
                reinterpret_cast<const uint8_t *>(sm_q26[st]),
                reinterpret_cast<const uint32_t *>(sm_sc[st]),
                sm_b[st], sm_db[st], clane_lo, clane_hi, is_up, gid, tid, a);
            if (kb + 1 < bpr_eff) { cp_async_wait<0>(); __syncthreads(); }
        }
    };
    if (len <= 8) run_loop.template operator()<1>();
    else          run_loop.template operator()<2>();

    const int out_lo = row_blk * 64 + warp_n * 16 + gid, out_hi = out_lo + 8;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col0 = nt * 8 + 2 * tid, col1 = col0 + 1;
        const int slot0 = (col0 < len) ? sm_slots[col0] : -1;
        const int slot1 = (col1 < len) ? sm_slots[col1] : -1;
        if (slot0 >= 0) {
            const int tok0 = slot0 / K_top; const float w0 = sm_wts[col0];
            if (out_lo < N) atomicAdd(&out_fp32[(int64_t)tok0 * N + out_lo], w0 * acc[nt][0]);
            if (out_hi < N) atomicAdd(&out_fp32[(int64_t)tok0 * N + out_hi], w0 * acc[nt][2]);
        }
        if (slot1 >= 0) {
            const int tok1 = slot1 / K_top; const float w1 = sm_wts[col1];
            if (out_lo < N) atomicAdd(&out_fp32[(int64_t)tok1 * N + out_lo], w1 * acc[nt][1]);
            if (out_hi < N) atomicAdd(&out_fp32[(int64_t)tok1 * N + out_hi], w1 * acc[nt][3]);
        }
    }
}

static inline void ensure_v6_moe_max_shared() {
    static bool done = false;
    if (done) return;
    auto cfg = [](const void * fn, int dyn_smem = 0) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        if (dyn_smem > 0) {
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem);
        }
    };
    cfg((const void *)b4b10_v6_w13_2pass_fused_kernel<64, 2, 0>);
    cfg((const void *)b4b10_v6_w13_2pass_fused_kernel<32, 2, 0>);
    cfg((const void *)b4b10_v6_w13_8w_fused_kernel<16, 2, 0>);
    cfg((const void *)b4b10_v6_w13_2pass_fused_kernel<64, 2, 18>);
    cfg((const void *)b4b10_v6_w13_2pass_fused_kernel<32, 2, 18>);
    cfg((const void *)b4b10_v6_w13_8w_fused_kernel<16, 2, 18>);
    cfg((const void *)b4b10_v6_slab_w2_bn128_kernel<64, 0>, 40960);
    cfg((const void *)b4b10_v6_slab_w2_bn128_kernel<32, 0>, 40960);
    cfg((const void *)b4b10_v6_slab_w2_bn128_kernel<64, 9>, 40960);
    cfg((const void *)b4b10_v6_slab_w2_bn128_kernel<32, 9>, 40960);
    done = true;
}

} // namespace v6_moe


void repack_b4_w13_into(
    torch::Tensor w13_bank,
    torch::Tensor dst_q26,
    torch::Tensor dst_scales,
    int64_t layout_mode
) {
    TORCH_CHECK(layout_mode == 1, "Only layout_mode=1 (B4b_10) supported in production");
    TORCH_CHECK(w13_bank.is_cuda() && dst_q26.is_cuda() && dst_scales.is_cuda());
    const int E = (int)w13_bank.size(0);
    const int I = (int)(w13_bank.size(1) / 2);
    const int bpr_H = (int)(w13_bank.size(2) / 28);
    TORCH_CHECK((I % 16) == 0 && (bpr_H % 2) == 0);
    const int num_wtiles = I / 16;
    const int iters = bpr_H / 2;
    const int64_t total_chunks = (int64_t)E * num_wtiles * iters;
    TORCH_CHECK(dst_q26.nbytes() == total_chunks * (v34_b4b10::B4_CHUNK_U4 * 16));
    TORCH_CHECK(dst_scales.nbytes() == total_chunks * 128);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const unsigned grid_x = (unsigned)((total_chunks + 3) / 4);
    v34_b4b10::repack_b4b10_kernel<2><<<grid_x, 128, 0, stream>>>(
        reinterpret_cast<const block_ptq1_0 *>(w13_bank.data_ptr()),
        dst_q26.data_ptr<uint8_t>(),
        reinterpret_cast<uint32_t *>(dst_scales.data_ptr()),
        E, I, bpr_H
    );
}

void repack_b4_w2_into(
    torch::Tensor w2_bank,
    torch::Tensor dst_q26,
    torch::Tensor dst_scales,
    int64_t layout_mode
) {
    TORCH_CHECK(layout_mode == 1, "Only layout_mode=1 (B4b_10) supported in production");
    TORCH_CHECK(w2_bank.is_cuda() && dst_q26.is_cuda() && dst_scales.is_cuda());
    const int E = (int)w2_bank.size(0);
    const int H = (int)w2_bank.size(1);
    const int bpr_I = (int)(w2_bank.size(2) / 28);
    TORCH_CHECK((H % 64) == 0);
    const int num_wtiles = H / 64;
    const int64_t total_chunks = (int64_t)E * num_wtiles * bpr_I;
    TORCH_CHECK(dst_q26.nbytes() == total_chunks * (v34_b4b10::B4_CHUNK_U4 * 16));
    TORCH_CHECK(dst_scales.nbytes() == total_chunks * 128);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const unsigned grid_x = (unsigned)((total_chunks + 3) / 4);
    v34_b4b10::repack_b4b10_kernel<1><<<grid_x, 128, 0, stream>>>(
        reinterpret_cast<const block_ptq1_0 *>(w2_bank.data_ptr()),
        dst_q26.data_ptr<uint8_t>(),
        reinterpret_cast<uint32_t *>(dst_scales.data_ptr()),
        E, H / 2, bpr_I
    );
}

void moe_ptq1_0_b4b10_decode_bf16(
    torch::Tensor x,
    torch::Tensor w13_q26, torch::Tensor w13_scales,
    torch::Tensor w2_q26, torch::Tensor w2_scales,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    c10::optional<torch::Tensor> signs_in_opt, c10::optional<torch::Tensor> signs_down_opt,
    bool use_fwht128, double gate_softcap, double up_softcap,
    int64_t m2_imad,
    torch::Tensor sorted_slot_ids, torch::Tensor tile_expert, torch::Tensor tile_start, torch::Tensor tile_len,
    torch::Tensor q8_in, torch::Tensor inter_bf16, torch::Tensor q8_inter,
    torch::Tensor down_slot, torch::Tensor out, bool skip_quant_in
) {
    const int M = (int)x.size(0);
    const int H = (int)x.size(1);
    const int K_top = (int)topk_ids.size(1);
    const int E = (int)w13_q26.size(0);
    const int I = (int)w13_q26.size(1) * 16;
    const int bpr_H = H / QK_PTQ1_0;
    const int bpr_I = I / QK_PTQ1_0;
    const int T = M * K_top;

    const float * signs_in = (use_fwht128 && signs_in_opt.has_value() && signs_in_opt->defined())
        ? signs_in_opt->contiguous().data_ptr<float>() : nullptr;
    const float * signs_down = (use_fwht128 && signs_down_opt.has_value() && signs_down_opt->defined())
        ? signs_down_opt->contiguous().data_ptr<float>() : nullptr;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const auto * x_ptr = reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr());
    const uint8_t * w13_q = w13_q26.data_ptr<uint8_t>();
    const uint32_t * w13_s = reinterpret_cast<const uint32_t *>(w13_scales.data_ptr());
    const uint8_t * w2_q = w2_q26.data_ptr<uint8_t>();
    const uint32_t * w2_s = reinterpret_cast<const uint32_t *>(w2_scales.data_ptr());
    const int32_t * ids_ptr = topk_ids.data_ptr<int32_t>();
    const float * wts_ptr = topk_weights.data_ptr<float>();
    int32_t * s_slots = sorted_slot_ids.data_ptr<int32_t>();
    int32_t * t_exp = tile_expert.data_ptr<int32_t>();
    int32_t * t_start = tile_start.data_ptr<int32_t>();
    int32_t * t_len = tile_len.data_ptr<int32_t>();
    uint8_t * q8_in_ptr = q8_in.data_ptr<uint8_t>();
    auto * inter_ptr = reinterpret_cast<__nv_bfloat16 *>(inter_bf16.data_ptr());
    uint8_t * q8_inter_ptr = q8_inter.data_ptr<uint8_t>();
    auto * down_ptr = reinterpret_cast<__nv_bfloat16 *>(down_slot.data_ptr());
    auto * out_ptr = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    const float gcap = static_cast<float>(gate_softcap);
    const float ucap = static_cast<float>(up_softcap);

    const bool grouped = M > 1;
    const int max_len = (M <= 2) ? 2 : 8;
    const int max_tiles = grouped ? (int)tile_expert.size(0) : T;

    if (grouped) {
        if (E <= 128) {
            v34_b4b10::b5a_build_tile_table_fast_kernel<<<1, 128, 0, stream>>>(
                ids_ptr, s_slots, t_exp, t_start, t_len, T, E, max_len, max_tiles);
        } else {
            moe_build_tile_table_kernel<<<1, 256, 0, stream>>>(
                ids_ptr, s_slots, t_exp, t_start, t_len, T, E, max_len, max_tiles);
        }
    }

    if (!skip_quant_in) {
        launch_quantize_q8_128_moe(x_ptr, signs_in, q8_in_ptr, bpr_H, M, false, use_fwht128, stream);
    }

    dim3 grid1((unsigned)((I + 31) / 32), (unsigned)max_tiles);
    dim3 grid2((unsigned)((H + 127) / 128), (unsigned)max_tiles);

    // Per-M SM87 silicon winners for Inkling widths {1, 2, 4, 8}:
    //   M=1: (10B, IMAD=75%, REG=64)
    //   M=2: m2_imad==0 -> (10B, IMAD=0%, MIN_BLKS=12) else (10B, IMAD=100%, tight_reg MIN_BLKS=16 32w/SM)
    //   M>=3 (W=4/8 verify): (10B, IMAD=0%, MIN_BLKS=8)
    if (!grouped) {
        v34_b4b10::b4b10_w13_kernel<1, 75, false, 16><<<grid1, 64, 0, stream>>>(
            w13_q, w13_s, q8_in_ptr, ids_ptr, nullptr, nullptr, nullptr, nullptr, inter_ptr, bpr_H, M, K_top, I, E, gcap, ucap);
    } else if (M <= 2) {
        if (m2_imad == 0) {
            v34_b4b10::b4b10_w13_kernel<2, 0, true, 12><<<grid1, 64, 0, stream>>>(
                w13_q, w13_s, q8_in_ptr, nullptr, s_slots, t_exp, t_start, t_len, inter_ptr, bpr_H, M, K_top, I, E, gcap, ucap);
        } else {
            v34_b4b10::b4b10_w13_kernel<2, 100, true, 16><<<grid1, 64, 0, stream>>>(
                w13_q, w13_s, q8_in_ptr, nullptr, s_slots, t_exp, t_start, t_len, inter_ptr, bpr_H, M, K_top, I, E, gcap, ucap);
        }
    } else {
        v34_b4b10::b4b10_w13_v9_unified_kernel<12><<<grid1, 64, 0, stream>>>(
            w13_q, w13_s, q8_in_ptr, s_slots, t_exp, t_start, t_len, inter_ptr, bpr_H, M, K_top, I, E, gcap, ucap);
    }

    launch_quantize_q8_128_moe(inter_ptr, signs_down, q8_inter_ptr, bpr_I, T, false, use_fwht128, stream);

    if (!grouped) {
        v34_b4b10::b4b10_w2_kernel<1, 75, false, 16><<<grid2, 64, 0, stream>>>(
            w2_q, w2_s, q8_inter_ptr, ids_ptr, nullptr, nullptr, nullptr, nullptr, down_ptr, bpr_I, T, H, E);
    } else if (M <= 2) {
        if (m2_imad == 0) {
            v34_b4b10::b4b10_w2_kernel<2, 0, true, 12><<<grid2, 64, 0, stream>>>(
                w2_q, w2_s, q8_inter_ptr, nullptr, s_slots, t_exp, t_start, t_len, down_ptr, bpr_I, T, H, E);
        } else {
            v34_b4b10::b4b10_w2_kernel<2, 100, true, 16><<<grid2, 64, 0, stream>>>(
                w2_q, w2_s, q8_inter_ptr, nullptr, s_slots, t_exp, t_start, t_len, down_ptr, bpr_I, T, H, E);
        }
    } else {
        v34_b4b10::b4b10_w2_v9_unified_kernel<10><<<grid2, 64, 0, stream>>>(
            w2_q, w2_s, q8_inter_ptr, s_slots, t_exp, t_start, t_len, down_ptr, bpr_I, T, H, E);
    }

    dim3 grid_red((unsigned)((H + 255) / 256), (unsigned)M);
    moe_weighted_reduce_bf16_kernel<<<grid_red, 256, 0, stream>>>(
        down_ptr, ids_ptr, wts_ptr, out_ptr, M, K_top, H);
}

void moe_ptq1_0_b4b10_prefill_v35_bf16(
    torch::Tensor x,
    torch::Tensor w13_q26, torch::Tensor w13_scales,
    torch::Tensor w2_q26, torch::Tensor w2_scales,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    c10::optional<torch::Tensor> signs_in_opt, c10::optional<torch::Tensor> signs_down_opt,
    bool use_fwht128, double gate_softcap, double up_softcap,
    torch::Tensor sorted_slot_ids,
    torch::Tensor t16_expert, torch::Tensor t16_start, torch::Tensor t16_len,
    torch::Tensor t32_expert, torch::Tensor t32_start, torch::Tensor t32_len,
    torch::Tensor q8_in_tc, torch::Tensor inter_sorted, torch::Tensor q8_inter_tc,
    torch::Tensor down_slot, torch::Tensor out, bool skip_quant_in,
    c10::optional<torch::Tensor> d_active_m_opt = c10::nullopt,
    c10::optional<torch::Tensor> t64_expert_opt = c10::nullopt,
    c10::optional<torch::Tensor> t64_start_opt = c10::nullopt,
    c10::optional<torch::Tensor> t64_len_opt = c10::nullopt
) {
    v34_b4b10::ensure_b4b10_prefill_max_shared();
    v35_moe_prod::ensure_v35_db_w13_max_shared();
    const int32_t * am = (d_active_m_opt.has_value() && d_active_m_opt->defined())
        ? d_active_m_opt->data_ptr<int32_t>() : nullptr;
    const int M = (int)x.size(0);
    const int H = (int)x.size(1);
    const int K_top = (int)topk_ids.size(1);
    const int E = (int)w13_q26.size(0);
    const int I = (int)w13_q26.size(1) * 16;
    const int bpr_H = H / QK_PTQ1_0;
    const int bpr_I = I / QK_PTQ1_0;
    TORCH_CHECK(
        bpr_I <= 16 && (bpr_H % 2) == 0,
        "moe_ptq1_0_b4b10_prefill_v35_bf16 requires bpr_I <= 16 and even bpr_H"
    );
    const int T = M * K_top;
    const int max_t16 = (int)t16_expert.size(0);
    const int max_t32 = (int)t32_expert.size(0);

    const float * signs_in = (use_fwht128 && signs_in_opt.has_value() && signs_in_opt->defined())
        ? signs_in_opt->contiguous().data_ptr<float>() : nullptr;
    const float * signs_down = (use_fwht128 && signs_down_opt.has_value() && signs_down_opt->defined())
        ? signs_down_opt->contiguous().data_ptr<float>() : nullptr;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const auto * x_ptr = reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr());
    const uint8_t * w13_q = w13_q26.data_ptr<uint8_t>();
    const uint32_t * w13_s = reinterpret_cast<const uint32_t *>(w13_scales.data_ptr());
    const uint8_t * w2_q = w2_q26.data_ptr<uint8_t>();
    const uint32_t * w2_s = reinterpret_cast<const uint32_t *>(w2_scales.data_ptr());
    const int32_t * ids_ptr = topk_ids.data_ptr<int32_t>();
    const float * wts_ptr = topk_weights.data_ptr<float>();
    int32_t * s_slots = sorted_slot_ids.data_ptr<int32_t>();
    int32_t * t16_e = t16_expert.data_ptr<int32_t>();
    int32_t * t16_s = t16_start.data_ptr<int32_t>();
    int32_t * t16_l = t16_len.data_ptr<int32_t>();
    int32_t * t32_e = t32_expert.data_ptr<int32_t>();
    int32_t * t32_s = t32_start.data_ptr<int32_t>();
    int32_t * t32_l = t32_len.data_ptr<int32_t>();
    uint8_t * q8_in_ptr = q8_in_tc.data_ptr<uint8_t>();
    auto * inter_ptr = reinterpret_cast<__nv_bfloat16 *>(inter_sorted.data_ptr());
    uint8_t * q8_inter_ptr = q8_inter_tc.data_ptr<uint8_t>();
    float * accum_ptr = down_slot.data_ptr<float>();
    auto * out_ptr = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());

    const bool use_t64 = t64_expert_opt.has_value() && t64_expert_opt->defined()
        && t64_start_opt.has_value() && t64_start_opt->defined()
        && t64_len_opt.has_value() && t64_len_opt->defined();
    int32_t * t64_e = use_t64 ? t64_expert_opt->data_ptr<int32_t>() : nullptr;
    int32_t * t64_s = use_t64 ? t64_start_opt->data_ptr<int32_t>() : nullptr;
    int32_t * t64_l = use_t64 ? t64_len_opt->data_ptr<int32_t>() : nullptr;
    const int max_t64 = use_t64 ? (int)t64_expert_opt->size(0) : 0;

    if (use_t64) {
        moe_build_adaptive_tile_table_16_32_64_kernel<<<1, 256, 0, stream>>>(
            ids_ptr, s_slots,
            t16_e, t16_s, t16_l,
            t32_e, t32_s, t32_l,
            t64_e, t64_s, t64_l,
            T, E, max_t16, max_t32, max_t64);
    } else {
        moe_build_adaptive_tile_table_16_32_kernel<<<1, 256, 0, stream>>>(
            ids_ptr, s_slots, t16_e, t16_s, t16_l, t32_e, t32_s, t32_l, T, E, max_t16, max_t32);
    }
    if (!skip_quant_in) {
        launch_quantize_q8_128_moe(x_ptr, signs_in, q8_in_ptr, bpr_H, M, true, use_fwht128, stream, am, 1);
    }

    const unsigned grid1_x = (unsigned)((2 * I + 63) / 64);
    const size_t smem2 = (size_t)bpr_I * (size_t)(v34_b4b10::B4_CHUNK_U4 * 16 + 128);
    const unsigned grid2_x = (unsigned)((H + 63) / 64);
    const bool use_v6_fused = use_t64 && max_t64 > 0 && use_fwht128 && (signs_down != nullptr) && ((I % 128) == 0) && ((H % 128) == 0) && (bpr_I <= 11);

    if (use_v6_fused) {
        // v14 Fused BN=256 W13 (static-K, 2-pass 4w + ACT_NT fast-path + IADD3 trit unpack + paired-row SwiGLU, 0 spills, bit-exact!)
        v6_moe::ensure_v6_moe_max_shared();
        if (bpr_H == 18) {
            v6_moe::b4b10_v6_w13_2pass_fused_kernel<64, 2, 18><<<dim3((unsigned)bpr_I, (unsigned)max_t64), 128, 0, stream>>>(
                w13_q, w13_s, q8_in_ptr, s_slots, t64_e, t64_s, t64_l, signs_down, q8_inter_ptr, bpr_H, M, K_top, I, T, (float)gate_softcap, (float)up_softcap, am);
            v6_moe::b4b10_v6_w13_2pass_fused_kernel<32, 2, 18><<<dim3((unsigned)bpr_I, (unsigned)max_t32), 128, 0, stream>>>(
                w13_q, w13_s, q8_in_ptr, s_slots, t32_e, t32_s, t32_l, signs_down, q8_inter_ptr, bpr_H, M, K_top, I, T, (float)gate_softcap, (float)up_softcap, am);
            v6_moe::b4b10_v6_w13_8w_fused_kernel<16, 2, 18><<<dim3((unsigned)bpr_I, (unsigned)max_t16), 256, 0, stream>>>(
                w13_q, w13_s, q8_in_ptr, s_slots, t16_e, t16_s, t16_l, signs_down, q8_inter_ptr, bpr_H, M, K_top, I, T, (float)gate_softcap, (float)up_softcap, am);
        } else {
            v6_moe::b4b10_v6_w13_2pass_fused_kernel<64, 2, 0><<<dim3((unsigned)bpr_I, (unsigned)max_t64), 128, 0, stream>>>(
                w13_q, w13_s, q8_in_ptr, s_slots, t64_e, t64_s, t64_l, signs_down, q8_inter_ptr, bpr_H, M, K_top, I, T, (float)gate_softcap, (float)up_softcap, am);
            v6_moe::b4b10_v6_w13_2pass_fused_kernel<32, 2, 0><<<dim3((unsigned)bpr_I, (unsigned)max_t32), 128, 0, stream>>>(
                w13_q, w13_s, q8_in_ptr, s_slots, t32_e, t32_s, t32_l, signs_down, q8_inter_ptr, bpr_H, M, K_top, I, T, (float)gate_softcap, (float)up_softcap, am);
            v6_moe::b4b10_v6_w13_8w_fused_kernel<16, 2, 0><<<dim3((unsigned)bpr_I, (unsigned)max_t16), 256, 0, stream>>>(
                w13_q, w13_s, q8_in_ptr, s_slots, t16_e, t16_s, t16_l, signs_down, q8_inter_ptr, bpr_H, M, K_top, I, T, (float)gate_softcap, (float)up_softcap, am);
        }
    } else {
        // v3.5 DB-W13 + optional BM=64 (dynamic ACT_NT in {6,8}) for chunk >= 256 (0 spills, bit-exact)
        if (use_t64 && max_t64 > 0) {
            v35_moe_prod::b4b10_v35_db_w13_kernel<64, 64, 2><<<dim3(grid1_x, (unsigned)max_t64), 128, 0, stream>>>(
                w13_q, w13_s, q8_in_ptr, s_slots, t64_e, t64_s, t64_l, inter_ptr, bpr_H, M, K_top, I, (float)gate_softcap, (float)up_softcap, am);
        }
        v35_moe_prod::b4b10_v35_db_w13_kernel<32, 64, 4><<<dim3(grid1_x, (unsigned)max_t32), 128, 0, stream>>>(
            w13_q, w13_s, q8_in_ptr, s_slots, t32_e, t32_s, t32_l, inter_ptr, bpr_H, M, K_top, I, (float)gate_softcap, (float)up_softcap, am);
        v35_moe_prod::b4b10_v35_db_w13_kernel<16, 64, 6><<<dim3(grid1_x, (unsigned)max_t16), 128, 0, stream>>>(
            w13_q, w13_s, q8_in_ptr, s_slots, t16_e, t16_s, t16_l, inter_ptr, bpr_H, M, K_top, I, (float)gate_softcap, (float)up_softcap, am);

        launch_quantize_q8_128_moe(inter_ptr, signs_down, q8_inter_ptr, bpr_I, T, true, use_fwht128, stream, am, K_top);
    }

    const int64_t n_elems = (int64_t)M * H;
    const unsigned grid_vec = (unsigned)((((n_elems + 3) / 4) + 255) / 256);
    moe_zero_fp32_kernel<<<grid_vec, 256, 0, stream>>>(accum_ptr, n_elems, am, H);
    if (use_t64 && max_t64 > 0) {
        if (use_v6_fused) {
            const unsigned grid2_128 = (unsigned)((H + 127) / 128);
            if (bpr_I == 9) {
                v6_moe::b4b10_v6_slab_w2_bn128_kernel<64, 9><<<dim3(grid2_128, (unsigned)max_t64), 128, 2 * smem2, stream>>>(
                    w2_q, w2_s, q8_inter_ptr, s_slots, t64_e, t64_s, t64_l, wts_ptr, accum_ptr, bpr_I, T, K_top, H, am);
                v6_moe::b4b10_v6_slab_w2_bn128_kernel<32, 9><<<dim3(grid2_128, (unsigned)max_t32), 128, 2 * smem2, stream>>>(
                    w2_q, w2_s, q8_inter_ptr, s_slots, t32_e, t32_s, t32_l, wts_ptr, accum_ptr, bpr_I, T, K_top, H, am);
            } else {
                v6_moe::b4b10_v6_slab_w2_bn128_kernel<64, 0><<<dim3(grid2_128, (unsigned)max_t64), 128, 2 * smem2, stream>>>(
                    w2_q, w2_s, q8_inter_ptr, s_slots, t64_e, t64_s, t64_l, wts_ptr, accum_ptr, bpr_I, T, K_top, H, am);
                v6_moe::b4b10_v6_slab_w2_bn128_kernel<32, 0><<<dim3(grid2_128, (unsigned)max_t32), 128, 2 * smem2, stream>>>(
                    w2_q, w2_s, q8_inter_ptr, s_slots, t32_e, t32_s, t32_l, wts_ptr, accum_ptr, bpr_I, T, K_top, H, am);
            }
        } else {
            v34_b4b10::b4b10_slab_w2_bulk_kernel<64, 64, 2, 2><<<dim3(grid2_x, (unsigned)max_t64), 128, smem2, stream>>>(
                w2_q, w2_s, q8_inter_ptr, s_slots, t64_e, t64_s, t64_l, wts_ptr, accum_ptr, bpr_I, T, K_top, H, am);
            v34_b4b10::b4b10_slab_w2_bulk_kernel<32, 64, 3, 3><<<dim3(grid2_x, (unsigned)max_t32), 128, smem2, stream>>>(
                w2_q, w2_s, q8_inter_ptr, s_slots, t32_e, t32_s, t32_l, wts_ptr, accum_ptr, bpr_I, T, K_top, H, am);
        }
    } else {
        v34_b4b10::b4b10_slab_w2_bulk_kernel<32, 64, 3, 3><<<dim3(grid2_x, (unsigned)max_t32), 128, smem2, stream>>>(
            w2_q, w2_s, q8_inter_ptr, s_slots, t32_e, t32_s, t32_l, wts_ptr, accum_ptr, bpr_I, T, K_top, H, am);
    }
    if (bpr_I == 9) {
        v6_moe::b4b10_v6_w2_t16_db_kernel<9><<<dim3(grid2_x, (unsigned)max_t16), 128, 0, stream>>>(
            w2_q, w2_s, q8_inter_ptr, s_slots, t16_e, t16_s, t16_l, wts_ptr, accum_ptr, bpr_I, T, K_top, H);
    } else {
        v6_moe::b4b10_v6_w2_t16_db_kernel<0><<<dim3(grid2_x, (unsigned)max_t16), 128, 0, stream>>>(
            w2_q, w2_s, q8_inter_ptr, s_slots, t16_e, t16_s, t16_l, wts_ptr, accum_ptr, bpr_I, T, K_top, H);
    }
    if (out.numel() >= n_elems) {
        moe_fp32_to_bf16_kernel<<<grid_vec, 256, 0, stream>>>(accum_ptr, out_ptr, n_elems, am, H);
    }
}

void moe_ptq1_0_grouped_decode_bf16(
    torch::Tensor x,
    torch::Tensor w13_bank,
    torch::Tensor w2_bank,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    c10::optional<torch::Tensor> signs_in_opt,
    c10::optional<torch::Tensor> signs_down_opt,
    bool use_fwht128,
    double gate_softcap,
    double up_softcap,
    int64_t chunk_mode, // 0 = 5.25 KiB SMEM (chunk=6/3), 1 = 15.75 KiB SMEM (chunk=18/9 full-row)
    torch::Tensor sorted_slot_ids,
    torch::Tensor tile_expert,
    torch::Tensor tile_start,
    torch::Tensor tile_len,
    torch::Tensor q8_in,
    torch::Tensor inter_bf16,
    torch::Tensor q8_inter,
    torch::Tensor down_slot,
    torch::Tensor out,
    bool skip_quant_in = false
) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
    TORCH_CHECK(w13_bank.is_cuda() && w13_bank.dtype() == torch::kUInt8 && w13_bank.is_contiguous());
    TORCH_CHECK(w2_bank.is_cuda() && w2_bank.dtype() == torch::kUInt8 && w2_bank.is_contiguous());
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dtype() == torch::kInt32 && topk_ids.is_contiguous());
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.dtype() == torch::kFloat32 && topk_weights.is_contiguous());
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.is_contiguous());

    const int M = (int)x.size(0);
    const int H = (int)x.size(1);
    if (M == 0) return;
    const int K_top = (int)topk_ids.size(1);
    const int E = (int)w13_bank.size(0);
    const int I = (int)(w13_bank.size(1) / 2);
    TORCH_CHECK(M >= 1 && M <= 8 && E <= 256 && H % QK_PTQ1_0 == 0 && I % QK_PTQ1_0 == 0);
    const int bpr_H = H / QK_PTQ1_0;
    const int bpr_I = I / QK_PTQ1_0;
    const int T = M * K_top;

    const float * signs_in = (use_fwht128 && signs_in_opt.has_value() && signs_in_opt->defined())
        ? signs_in_opt->contiguous().data_ptr<float>() : nullptr;
    const float * signs_down = (use_fwht128 && signs_down_opt.has_value() && signs_down_opt->defined())
        ? signs_down_opt->contiguous().data_ptr<float>() : nullptr;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const auto * x_ptr = reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr());
    const auto * w13_ptr = reinterpret_cast<const block_ptq1_0 *>(w13_bank.data_ptr());
    const auto * w2_ptr = reinterpret_cast<const block_ptq1_0 *>(w2_bank.data_ptr());
    const int32_t * ids_ptr = topk_ids.data_ptr<int32_t>();
    const float * wts_ptr = topk_weights.data_ptr<float>();
    uint8_t * q8_in_ptr = q8_in.data_ptr<uint8_t>();
    auto * inter_ptr = reinterpret_cast<__nv_bfloat16 *>(inter_bf16.data_ptr());
    uint8_t * q8_inter_ptr = q8_inter.data_ptr<uint8_t>();
    auto * down_ptr = reinterpret_cast<__nv_bfloat16 *>(down_slot.data_ptr());
    auto * out_ptr = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    const float gcap = (float)gate_softcap;
    const float ucap = (float)up_softcap;

    const int max_len = (M <= 1) ? 1 : ((M <= 2) ? 2 : 4);
    int max_tiles = T;
    int32_t * s_slots = nullptr;
    int32_t * t_exp = nullptr;
    int32_t * t_start = nullptr;
    int32_t * t_len = nullptr;
    if (M > 1) {
        max_tiles = (int)tile_expert.size(0);
        TORCH_CHECK(max_tiles >= T, "grouped decode tile table needs >= M*K_top entries");
        s_slots = sorted_slot_ids.data_ptr<int32_t>();
        t_exp = tile_expert.data_ptr<int32_t>();
        t_start = tile_start.data_ptr<int32_t>();
        t_len = tile_len.data_ptr<int32_t>();
        if (E <= 128) {
            v34_b4b10::b5a_build_tile_table_fast_kernel<<<1, 128, 0, stream>>>(
                ids_ptr, s_slots, t_exp, t_start, t_len, T, E, max_len, max_tiles
            );
        } else {
            moe_build_tile_table_kernel<<<1, 256, 0, stream>>>(
                ids_ptr, s_slots, t_exp, t_start, t_len, T, E, max_len, max_tiles
            );
        }
    }

    // 1. Quantize x[M, H] (+ optional FWHT-128) -> decode Q8_128 (skip when pre-quantized).
    if (!skip_quant_in) {
        launch_quantize_q8_128_moe(x_ptr, signs_in, q8_in_ptr, bpr_H, M, false, use_fwht128, stream);
    }

    // 2. Pass 1: Zero-SMEM, zero-spill grouped w13 + softcapped SwiGLU -> inter_bf16[T, I].
    dim3 grid1((unsigned)((I + 15) / 16), (unsigned)max_tiles);
    if (M == 1) {
        if (chunk_mode == 1) {
            moe_ptq1_0_w13_decode_bf16_kernel<64, 4, 16, true><<<grid1, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, inter_ptr, bpr_H, M, K_top, I, gcap, ucap);
        } else {
            moe_ptq1_0_w13_decode_bf16_kernel<64, 4, 16, false><<<grid1, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, ids_ptr, inter_ptr, bpr_H, M, K_top, I, gcap, ucap);
        }
    } else if (max_len == 2) {
        if (chunk_mode == 1) {
            moe_ptq1_0_w13_grouped_bf16_kernel<2, 64, 4, 12, true><<<grid1, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, s_slots, t_exp, t_start, t_len, inter_ptr, bpr_H, M, K_top, I, gcap, ucap);
        } else {
            moe_ptq1_0_w13_grouped_bf16_kernel<2, 64, 4, 12, false><<<grid1, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, s_slots, t_exp, t_start, t_len, inter_ptr, bpr_H, M, K_top, I, gcap, ucap);
        }
    } else {
        if (chunk_mode == 1) {
            moe_ptq1_0_w13_grouped_bf16_kernel<4, 64, 4, 8, true><<<grid1, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, s_slots, t_exp, t_start, t_len, inter_ptr, bpr_H, M, K_top, I, gcap, ucap);
        } else {
            moe_ptq1_0_w13_grouped_bf16_kernel<4, 64, 4, 8, false><<<grid1, 64, 0, stream>>>(
                w13_ptr, q8_in_ptr, s_slots, t_exp, t_start, t_len, inter_ptr, bpr_H, M, K_top, I, gcap, ucap);
        }
    }

    // 3. Quantize inter_bf16[T, I] (+ optional FWHT-128) -> decode Q8_128.
    launch_quantize_q8_128_moe(inter_ptr, signs_down, q8_inter_ptr, bpr_I, T, false, use_fwht128, stream);

    // 4. Pass 2: Zero-spill grouped w2 -> down_slot[T, H].
    dim3 grid2((unsigned)((H + 63) / 64), (unsigned)max_tiles);
    if (M == 1) {
        if (chunk_mode == 1) {
            moe_ptq1_0_w2_decode_split_div_kernel<32, 3, 10, true><<<grid2, 96, 0, stream>>>(
                w2_ptr, q8_inter_ptr, ids_ptr, down_ptr, bpr_I, M, K_top, H);
        } else {
            moe_ptq1_0_w2_decode_split_div_kernel<32, 3, 10, false><<<grid2, 96, 0, stream>>>(
                w2_ptr, q8_inter_ptr, ids_ptr, down_ptr, bpr_I, M, K_top, H);
        }
    } else if (max_len == 2) {
        if (chunk_mode == 1) {
            moe_ptq1_0_w2_grouped_div_kernel<2, 32, 3, 8, true><<<grid2, 96, 0, stream>>>(
                w2_ptr, q8_inter_ptr, s_slots, t_exp, t_start, t_len, down_ptr, bpr_I, T, H);
        } else {
            moe_ptq1_0_w2_grouped_div_kernel<2, 32, 3, 8, false><<<grid2, 96, 0, stream>>>(
                w2_ptr, q8_inter_ptr, s_slots, t_exp, t_start, t_len, down_ptr, bpr_I, T, H);
        }
    } else {
        if (chunk_mode == 1) {
            moe_ptq1_0_w2_grouped_div_kernel<4, 32, 3, 6, true><<<grid2, 96, 0, stream>>>(
                w2_ptr, q8_inter_ptr, s_slots, t_exp, t_start, t_len, down_ptr, bpr_I, T, H);
        } else {
            moe_ptq1_0_w2_grouped_div_kernel<4, 32, 3, 6, false><<<grid2, 96, 0, stream>>>(
                w2_ptr, q8_inter_ptr, s_slots, t_exp, t_start, t_len, down_ptr, bpr_I, T, H);
        }
    }

    // 5. Deterministic weighted Top-K reduction -> out[M, H].
    dim3 grid_red((unsigned)((H + 255) / 256), (unsigned)M);
    moe_weighted_reduce_bf16_kernel<<<grid_red, 256, 0, stream>>>(
        down_ptr, ids_ptr, wts_ptr, out_ptr, M, K_top, H
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwht_128_bf16", &fwht_128_bf16, "Warp-level orthogonal FWHT-128 on BF16");
    m.def("pack_ptq1_0_from_trits", &pack_ptq1_0_from_trits, "Pack exact int8 trits + fp16 scales to block_ptq1_0");
    m.def("quantize_pack_ptq1_0_bf16", &quantize_pack_ptq1_0_bf16, "Quantize BF16 (+ optional FWHT-128) to block_ptq1_0");
    m.def("dequantize_ptq1_0_bf16", &dequantize_ptq1_0_bf16, "Dequantize block_ptq1_0 to BF16");
    m.def("moe_ptq1_0_decode_bf16", &moe_ptq1_0_decode_bf16, "Fused SM87 PTQ1_0 MoE decode (M<=4, 28B/128)",
          py::arg("x"), py::arg("w13_bank"), py::arg("w2_bank"), py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("signs_in"), py::arg("signs_down"), py::arg("use_fwht128"), py::arg("gate_softcap"), py::arg("up_softcap"),
          py::arg("w13_mode"), py::arg("w2_mode"), py::arg("q8_in"), py::arg("inter_bf16"), py::arg("q8_inter"),
          py::arg("down_slot"), py::arg("out"), py::arg("skip_quant_in") = false);
    m.def("moe_ptq1_0_grouped_decode_bf16", &moe_ptq1_0_grouped_decode_bf16, "Zero-SMEM grouped SM87 PTQ1_0 MoE decode (M<=8)",
          py::arg("x"), py::arg("w13_bank"), py::arg("w2_bank"), py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("signs_in"), py::arg("signs_down"), py::arg("use_fwht128"), py::arg("gate_softcap"), py::arg("up_softcap"),
          py::arg("chunk_mode"), py::arg("sorted_slot_ids"), py::arg("tile_expert"), py::arg("tile_start"), py::arg("tile_len"),
          py::arg("q8_in"), py::arg("inter_bf16"), py::arg("q8_inter"), py::arg("down_slot"), py::arg("out"),
          py::arg("skip_quant_in") = false);
    m.def("moe_ptq1_0_prefill_bf16", &moe_ptq1_0_prefill_bf16, "Grouped INT8 TC SM87 PTQ1_0 MoE prefill (M>4, BM=16/32)",
          py::arg("x"), py::arg("w13_bank"), py::arg("w2_bank"), py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("signs_in"), py::arg("signs_down"), py::arg("use_fwht128"), py::arg("gate_softcap"), py::arg("up_softcap"),
          py::arg("bm"), py::arg("sorted_slot_ids"), py::arg("tile_expert"), py::arg("tile_start"), py::arg("tile_len"),
          py::arg("q8_in"), py::arg("inter_sorted"), py::arg("q8_inter"), py::arg("down_slot"), py::arg("out"),
          py::arg("skip_quant_in") = false);
    m.def("moe_ptq1_0_prefill_v35_bf16", &moe_ptq1_0_prefill_v35_bf16, "Phase 3.5 slab MoE prefill (+MaxShared/+V3 adapt)",
          py::arg("x"), py::arg("w13_bank"), py::arg("w2_bank"), py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("signs_in"), py::arg("signs_down"), py::arg("use_fwht128"), py::arg("gate_softcap"), py::arg("up_softcap"),
          py::arg("bm"), py::arg("mode_flags"), py::arg("sorted_slot_ids"),
          py::arg("t16_expert"), py::arg("t16_start"), py::arg("t16_len"),
          py::arg("t32_expert"), py::arg("t32_start"), py::arg("t32_len"),
          py::arg("q8_in"), py::arg("inter_sorted"), py::arg("q8_inter"), py::arg("reduce_buf"), py::arg("out"),
          py::arg("skip_quant_in") = false);
    m.def("repack_b4_w13_into", &repack_b4_w13_into, "Zero-expansion B4b_10 repack w13 into preallocated buffers",
          py::arg("w13_bank"), py::arg("dst_q26"), py::arg("dst_scales"), py::arg("layout_mode") = 1);
    m.def("repack_b4_w2_into", &repack_b4_w2_into, "Zero-expansion B4b_10 repack w2 into preallocated buffers",
          py::arg("w2_bank"), py::arg("dst_q26"), py::arg("dst_scales"), py::arg("layout_mode") = 1);
    m.def("moe_ptq1_0_b4b10_decode_bf16", &moe_ptq1_0_b4b10_decode_bf16, "SM87 B4b_10 + B5a Top-K MoE decode/verify (M=1..8)",
          py::arg("x"), py::arg("w13_q26"), py::arg("w13_scales"), py::arg("w2_q26"), py::arg("w2_scales"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("signs_in"), py::arg("signs_down"),
          py::arg("use_fwht128"), py::arg("gate_softcap"), py::arg("up_softcap"), py::arg("m2_imad"),
          py::arg("sorted_slot_ids"), py::arg("tile_expert"), py::arg("tile_start"), py::arg("tile_len"),
          py::arg("q8_in"), py::arg("inter_bf16"), py::arg("q8_inter"), py::arg("down_slot"), py::arg("out"),
          py::arg("skip_quant_in") = false);
    m.def("moe_ptq1_0_b4b10_prefill_v35_bf16", &moe_ptq1_0_b4b10_prefill_v35_bf16, "v3.5 SM87 DB-W13 + V4-Atomic B4b_10 MoE prefill",
          py::arg("x"), py::arg("w13_q26"), py::arg("w13_scales"), py::arg("w2_q26"), py::arg("w2_scales"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("signs_in"), py::arg("signs_down"),
          py::arg("use_fwht128"), py::arg("gate_softcap"), py::arg("up_softcap"),
          py::arg("sorted_slot_ids"),
          py::arg("t16_expert"), py::arg("t16_start"), py::arg("t16_len"),
          py::arg("t32_expert"), py::arg("t32_start"), py::arg("t32_len"),
          py::arg("q8_in"), py::arg("inter_sorted"), py::arg("q8_inter"), py::arg("down_slot"), py::arg("out"),
          py::arg("skip_quant_in") = false,
          py::arg("d_active_m") = c10::nullopt,
          py::arg("t64_expert") = c10::nullopt,
          py::arg("t64_start") = c10::nullopt,
          py::arg("t64_len") = c10::nullopt);
}

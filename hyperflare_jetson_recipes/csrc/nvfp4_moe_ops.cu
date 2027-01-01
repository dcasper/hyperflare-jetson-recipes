// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// SM87 v3 Ultra-Fast Native NVFP4, Q3_B16, and Q2_B16 Top-K MoE kernels for Jetson Orin Nano.
//
// v3 Breakthroughs over v2:
//   1. DECODE (M=1..16):
//      - 1 KB SMEM LUT smem_fp4x2[256] (__half2) + 1 KB smem_fp8[256] (float):
//        replaces ~145 ALU ops/16-weights with 8 LDS.32 + 8 HFMA2 + 1 FMA (8x ALU reduction!)
//      - Exact warp-subdivision:
//          * w13 (H=2304 -> 144 blocks of 16): 16 lanes/row (half-warp!) -> 144/16 = 9.000 EXACT iters,
//            0% tail lane waste, 128B exact cache-line coalesced loads!
//          * w2  (I=1152 ->  72 blocks of 16):  8 lanes/row (quarter-warp!) -> 72/8 = 9.000 EXACT iters,
//            0% tail lane waste, 64B coalesced loads!
//   2. PREFILL (M>16):
//      - Cooperative coalesced uint4 staging of B weights [64 rows x 32 bytes] into SMEM
//        (cache-line efficiency 3.1% -> 100%!)
//      - 1 KB SMEM LUT smem_fp4x2_bf16[256] for 1-cycle FP4x2 -> BF16x2 conversion
//      - BM=32 x BN=64 x BK=64 HMMA m16n8k16 with 2x M-reuse of every B fragment!
//   3. Q3_B16 (3-bit symmetric {-3,-2,-1,0,+1,+2,+3} block-16 FP8 scale, weight_cos=0.981, 425 MiB/layer):
//      - Packed 6 bytes per 16 weights (3 x uint16_t = 48 bits), optimal least-squares alpha!

#include <torch/extension.h>
#include <curand_kernel.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

namespace {

// ============================================================================
// LUT initializers (run cooperatively once per CTA — 256 entries, 1-2 cycles!)
// ============================================================================

__device__ __forceinline__ uint32_t fp4_to_bf16_u16(uint32_t nib) {
    const uint32_t mag  = nib & 7u;
    const uint32_t sign = (nib & 8u) << 12;
    const uint32_t bits = (mag <= 1u) ? (mag * 0x3F00u) : (0x3F00u + (mag << 6));
    return sign | bits;
}

__device__ __forceinline__ uint32_t fp4_to_fp16_u16(uint32_t nib) {
    const uint32_t mag  = nib & 7u;
    const uint32_t sign = (nib & 8u) << 12;
    const uint32_t bits = (mag <= 1u) ? (mag * 0x3800u) : (0x3800u + (mag << 9));
    return sign | bits;
}

__device__ __forceinline__ uint32_t q2_to_fp16_u16(uint32_t q) {
    const uint32_t sign = ((~q) & 2u) << 14;
    const uint32_t mag  = ((q ^ (q >> 1)) & 1u) ? 0x3800u : 0x3E00u;
    return sign | mag;
}

__device__ __forceinline__ uint32_t q2_to_bf16_u16(uint32_t q) {
    const uint32_t sign = ((~q) & 2u) << 14;
    const uint32_t mag  = ((q ^ (q >> 1)) & 1u) ? 0x3F00u : 0x3FC0u;
    return sign | mag;
}

// Q3_B16: 3-bit code q in {0..6} -> {-3, -2, -1, 0, +1, +2, +3} (7 -> 0 safe)
__device__ __forceinline__ uint32_t q3_to_fp16_u16(uint32_t q) {
    // q: 0->-3(0xC200), 1->-2(0xC000), 2->-1(0xBC00), 3->0(0x0000), 4->+1(0x3C00), 5->+2(0x4000), 6->+3(0x4200)
    static constexpr uint16_t kLut[8] = {0xC200, 0xC000, 0xBC00, 0x0000, 0x3C00, 0x4000, 0x4200, 0x0000};
    return kLut[q & 7u];
}

__device__ __forceinline__ uint32_t q3_to_bf16_u16(uint32_t q) {
    // q: 0->-3(0xC040), 1->-2(0xC000), 2->-1(0xBF80), 3->0(0x0000), 4->+1(0x3F80), 5->+2(0x4000), 6->+3(0x4040)
    static constexpr uint16_t kLut[8] = {0xC040, 0xC000, 0xBF80, 0x0000, 0x3F80, 0x4000, 0x4040, 0x0000};
    return kLut[q & 7u];
}

__device__ __forceinline__ float fp8_e4m3_to_f32_alu(uint8_t s) {
    const uint32_t sign = ((uint32_t)(s & 0x80u)) << 24;
    const uint32_t exp  = (s >> 3) & 0xFu;
    const uint32_t man  = s & 0x7u;
    if (exp == 0u) {
        const float mag = (float)man * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    if (exp == 15u && man == 7u) return 0.0f;
    return __uint_as_float(sign | ((exp + 120u) << 23) | (man << 20));
}

__device__ __forceinline__ void init_smem_fp8_lut(float * smem_fp8) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        smem_fp8[i] = fp8_e4m3_to_f32_alu((uint8_t)i);
    }
}

__device__ __forceinline__ void init_smem_fp4x2_half2_lut(__half2 * smem_lut) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        uint32_t packed = fp4_to_fp16_u16(i & 0xFu) | (fp4_to_fp16_u16(i >> 4) << 16);
        smem_lut[i] = *reinterpret_cast<const __half2 *>(&packed);
    }
}

__device__ __forceinline__ void init_smem_fp4x2_bf16_lut(uint32_t * smem_lut) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        smem_lut[i] = fp4_to_bf16_u16(i & 0xFu) | (fp4_to_bf16_u16(i >> 4) << 16);
    }
}

__device__ __forceinline__ void init_smem_q2x2_half2_lut(__half2 * smem_lut) {
    // 16 entries (4 bits = 2 Q2 values)
    if (threadIdx.x < 16) {
        uint32_t packed = q2_to_fp16_u16(threadIdx.x & 3u) | (q2_to_fp16_u16(threadIdx.x >> 2) << 16);
        smem_lut[threadIdx.x] = *reinterpret_cast<const __half2 *>(&packed);
    }
}

__device__ __forceinline__ void init_smem_q3x2_half2_lut(__half2 * smem_lut) {
    // 64 entries (6 bits = 2 Q3 values)
    for (int i = threadIdx.x; i < 64; i += blockDim.x) {
        uint32_t packed = q3_to_fp16_u16(i & 7u) | (q3_to_fp16_u16((i >> 3) & 7u) << 16);
        smem_lut[i] = *reinterpret_cast<const __half2 *>(&packed);
    }
}

__device__ __forceinline__ void init_smem_q3x2_bf16_lut(uint32_t * smem_lut) {
    for (int i = threadIdx.x; i < 64; i += blockDim.x) {
        smem_lut[i] = q3_to_bf16_u16(i & 7u) | (q3_to_bf16_u16((i >> 3) & 7u) << 16);
    }
}

__device__ __forceinline__ float inkling_situ_act(float g, float u, float gcap, float ucap) {
    if (gcap > 0.0f) {
        float g_c = gcap * tanhf(g / gcap);
        float u_c = ucap * tanhf(u / ucap);
        float sig = 1.0f / (1.0f + expf(-g));
        return (g_c * sig) * u_c;
    }
    return (g / (1.0f + expf(-g))) * u;
}

template <int GROUP_LANES>
__device__ __forceinline__ float subwarp_reduce_sum(float v) {
    #pragma unroll
    for (int off = GROUP_LANES >> 1; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off, GROUP_LANES);
    }
    return v;
}

// ============================================================================
// 1. ULTRA-FAST DECODE KERNELS (SMEM LUT + Exact Sub-Warp Subdivision)
//    MODE: 0 = NVFP4, 1 = Q3_B16, 2 = Q2_B16
// ============================================================================


__device__ __forceinline__ float fp8_e4m3_to_f32_fast(uint8_t s) {
    // MoE block-16 scales (w13_s / w2_s) are strictly non-negative FP8 E4M3 (0x00..0x7E).
    const uint32_t exp = ((uint32_t)s >> 3) & 0xFu;
    const uint32_t man = (uint32_t)s & 0x7u;
    const uint32_t f32 = ((exp + 120u) << 23) | (man << 20);
    return (exp == 0u) ? (__uint_as_float(0x3B000000u) * (float)man) : __uint_as_float(f32);
}

// Branchless single-cycle PTX prmt.b32 FP4 (E2M1) x 2 -> FP16x2 register unpack (0 SMEM, 0 shfl!).
__device__ __forceinline__ __half2 fp4_byte_to_half2_prmt(uint32_t b) {
    constexpr uint32_t T0 = 0x3E3C3800u; // {0.0, 0.5, 1.0, 1.5} FP16 high bytes
    constexpr uint32_t T1 = 0x46444240u; // {2.0, 3.0, 4.0, 6.0} FP16 high bytes
    const uint32_t sel = ((b & 0x07u) << 4) | ((b & 0x70u) << 8);
    uint32_t mag;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag) : "r"(T0), "r"(T1), "r"(sel));
    const uint32_t sgn = ((b & 0x08u) << 12) | ((b & 0x80u) << 24);
    const uint32_t pk = mag | sgn;
    return *reinterpret_cast<const __half2 *>(&pk);
}

__device__ __forceinline__ float dot16_prmt_lds128(uint32_t u0, uint32_t u1, const uint4 * __restrict__ x_v2) {
    const uint4 v0 = x_v2[0];
    const uint4 v1 = x_v2[1];
    const __half2 * x0 = reinterpret_cast<const __half2 *>(&v0);
    const __half2 * x1 = reinterpret_cast<const __half2 *>(&v1);
    __half2 h0 = __hmul2(fp4_byte_to_half2_prmt(u0),       x0[0]);
    __half2 h1 = __hmul2(fp4_byte_to_half2_prmt(u0 >> 8),  x0[1]);
    h0 = __hfma2(fp4_byte_to_half2_prmt(u0 >> 16), x0[2], h0);
    h1 = __hfma2(fp4_byte_to_half2_prmt(u0 >> 24), x0[3], h1);
    h0 = __hfma2(fp4_byte_to_half2_prmt(u1),       x1[0], h0);
    h1 = __hfma2(fp4_byte_to_half2_prmt(u1 >> 8),  x1[1], h1);
    h0 = __hfma2(fp4_byte_to_half2_prmt(u1 >> 16), x1[2], h0);
    h1 = __hfma2(fp4_byte_to_half2_prmt(u1 >> 24), x1[3], h1);
    h0 = __hadd2(h0, h1);
    float2 f2 = __half22float2(h0);
    return f2.x + f2.y;
}

template <int MODE>
__device__ __forceinline__ void unpack16_reg_fp16(
    const uint8_t * __restrict__ blk_ptr,
    uint32_t shfl_fp4_u16,
    __half2 wv[8]
) {
    (void)shfl_fp4_u16;
    if constexpr (MODE == 0) {
        const uint2 w = *reinterpret_cast<const uint2 *>(blk_ptr);
        wv[0] = fp4_byte_to_half2_prmt(w.x);
        wv[1] = fp4_byte_to_half2_prmt(w.x >> 8);
        wv[2] = fp4_byte_to_half2_prmt(w.x >> 16);
        wv[3] = fp4_byte_to_half2_prmt(w.x >> 24);
        wv[4] = fp4_byte_to_half2_prmt(w.y);
        wv[5] = fp4_byte_to_half2_prmt(w.y >> 8);
        wv[6] = fp4_byte_to_half2_prmt(w.y >> 16);
        wv[7] = fp4_byte_to_half2_prmt(w.y >> 24);
    } else if constexpr (MODE == 1) {
        const uint16_t * p16 = reinterpret_cast<const uint16_t *>(blk_ptr);
        uint32_t lo = (uint32_t)p16[0] | ((uint32_t)p16[1] << 16);
        uint32_t hi = (uint32_t)p16[2];
        const __half2 sub3 = __floats2half2_rn(-1027.0f, -1027.0f);
        auto pair_q3 = [&](uint32_t bits6) -> __half2 {
            uint32_t pk = 0x64006400u | (bits6 & 7u) | ((bits6 & 0x38u) << 13);
            return __hadd2(*reinterpret_cast<const __half2 *>(&pk), sub3);
        };
        wv[0] = pair_q3( lo        & 0x3Fu);
        wv[1] = pair_q3((lo >>  6) & 0x3Fu);
        wv[2] = pair_q3((lo >> 12) & 0x3Fu);
        wv[3] = pair_q3((lo >> 18) & 0x3Fu);
        wv[4] = pair_q3((lo >> 24) & 0x3Fu);
        wv[5] = pair_q3(((lo >> 30) & 3u) | ((hi & 0xFu) << 2));
        wv[6] = pair_q3((hi >>  4) & 0x3Fu);
        wv[7] = pair_q3((hi >> 10) & 0x3Fu);
    } else {
        // Q2_B16: 2-bit code q in {0..3} -> {-1.5, -0.5, +0.5, +1.5} via 0x6000 (512.0 + 0.5*2*q -> 512+q - 513.5)
        const uint32_t w = *reinterpret_cast<const uint32_t *>(blk_ptr);
        const __half2 sub15 = __floats2half2_rn(-513.5f, -513.5f);
        auto pair_q2 = [&](uint32_t bits4) -> __half2 {
            uint32_t pk = 0x60006000u | ((bits4 & 3u) << 1) | ((bits4 & 0xCu) << 15);
            return __hadd2(*reinterpret_cast<const __half2 *>(&pk), sub15);
        };
        wv[0] = pair_q2( w        & 0xFu);
        wv[1] = pair_q2((w >>  4) & 0xFu);
        wv[2] = pair_q2((w >>  8) & 0xFu);
        wv[3] = pair_q2((w >> 12) & 0xFu);
        wv[4] = pair_q2((w >> 16) & 0xFu);
        wv[5] = pair_q2((w >> 20) & 0xFu);
        wv[6] = pair_q2((w >> 24) & 0xFu);
        wv[7] = pair_q2((w >> 28)       );
    }
}

__device__ __forceinline__ float dot_wv_lds128(const __half2 wv[8], const uint4 * __restrict__ x_v2) {
    const uint4 v0 = x_v2[0];
    const uint4 v1 = x_v2[1];
    const __half2 * x0 = reinterpret_cast<const __half2 *>(&v0);
    const __half2 * x1 = reinterpret_cast<const __half2 *>(&v1);
    __half2 h0 = __hmul2(wv[0], x0[0]);
    __half2 h1 = __hmul2(wv[1], x0[1]);
    h0 = __hfma2(wv[2], x0[2], h0);
    h1 = __hfma2(wv[3], x0[3], h1);
    h0 = __hfma2(wv[4], x1[0], h0);
    h1 = __hfma2(wv[5], x1[1], h1);
    h0 = __hfma2(wv[6], x1[2], h0);
    h1 = __hfma2(wv[7], x1[3], h1);
    h0 = __hadd2(h0, h1);
    float2 f2 = __half22float2(h0);
    return f2.x + f2.y;
}

template <int MODE>
__device__ __forceinline__ float dot16_lut_fp16(
    const uint8_t * __restrict__ blk_ptr,
    uint8_t scale_u8,
    const __half2 * __restrict__ x8,
    const __half2 * __restrict__ smem_w_lut,
    const float * __restrict__ smem_fp8
) {
    (void)smem_w_lut;
    (void)smem_fp8;
    if constexpr (MODE == 0) {
        const uint2 w = *reinterpret_cast<const uint2 *>(blk_ptr);
        return dot16_prmt_lds128(w.x, w.y, reinterpret_cast<const uint4 *>(x8)) * fp8_e4m3_to_f32_fast(scale_u8);
    } else {
        __half2 wv[8];
        unpack16_reg_fp16<MODE>(blk_ptr, 0u, wv);
        return dot_wv_lds128(wv, reinterpret_cast<const uint4 *>(x8)) * fp8_e4m3_to_f32_fast(scale_u8);
    }
}

// Stage 1 w13 decode: Block = 256 threads = 16 half-warps (16 lanes per (gate, up) pair!)
// For H=2304: n_blk = 144 -> 144 / 16 = 9 EXACT iterations per half-warp, 128B coalesced!
template <int MODE>
__global__ void moe_w13_decode_v3_kernel(
    const __nv_bfloat16 * __restrict__ x,
    const uint8_t * __restrict__ w13_q,
    const uint8_t * __restrict__ w13_s,
    const float * __restrict__ w13_outer,
    const int32_t * __restrict__ topk_ids,
    __nv_bfloat16 * __restrict__ inter,
    const int32_t * __restrict__ d_active_m,
    int M, int topk, int H, int I,
    float gate_softcap, float up_softcap
) {
    extern __shared__ uint8_t smem_raw[];
    __half2 * smem_x2  = reinterpret_cast<__half2 *>(smem_raw);                     // H*2 bytes (4608B)
    __half2 * smem_lut = reinterpret_cast<__half2 *>(smem_raw + H * 2);             // 256*4 = 1024B
    float   * smem_fp8 = reinterpret_cast<float   *>(smem_raw + H * 2 + 1024);      // 256*4 = 1024B

    const int slot = blockIdx.y;
    const int tok  = slot / topk;
    if (d_active_m != nullptr && tok >= *d_active_m) return;
    if (tok >= M) return;

    const int e = topk_ids[slot];
    const int hw_id   = threadIdx.x >> 4; // 0..15 (16 half-warps per 256-thread CTA)
    const int hw_lane = threadIdx.x & 15; // 0..15
    const int r       = blockIdx.x * 16 + hw_id;

    // Cooperative SMEM load: LUTs + BF16->FP16 activation row
    init_smem_fp8_lut(smem_fp8);
    if constexpr (MODE == 0)      init_smem_fp4x2_half2_lut(smem_lut);
    else if constexpr (MODE == 1) init_smem_q3x2_half2_lut(smem_lut);
    else                          init_smem_q2x2_half2_lut(smem_lut);

    const int n_vec = H >> 3;
    const uint4 * x_row_v = reinterpret_cast<const uint4 *>(x + (int64_t)tok * H);
    uint4 * smem_v = reinterpret_cast<uint4 *>(smem_x2);
    for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
        uint4 v = x_row_v[i];
        auto b2h = [](uint32_t b) -> uint32_t {
            float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&b));
            __half2 h = __float22half2_rn(f);
            return *reinterpret_cast<const uint32_t *>(&h);
        };
        smem_v[i] = make_uint4(b2h(v.x), b2h(v.y), b2h(v.z), b2h(v.w));
    }
    __syncthreads();

    if (r >= I) return;

    constexpr int BLK_BYTES = (MODE == 0) ? 8 : ((MODE == 1) ? 6 : 4);
    const int n_blk = H >> 4; // 144
    const int64_t row_bytes = (int64_t)n_blk * BLK_BYTES;
    const int64_t row_g = ((int64_t)e * (2 * I) + (2 * r));
    const int64_t row_u = row_g + 1;
    const uint8_t * wg_row = w13_q + row_g * row_bytes;
    const uint8_t * wu_row = w13_q + row_u * row_bytes;
    const uint8_t * sg_row = w13_s + row_g * n_blk;
    const uint8_t * su_row = w13_s + row_u * n_blk;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b = hw_lane; b < n_blk; b += 16) {
        const __half2 * x8 = smem_x2 + (b << 3);
        acc_g += dot16_lut_fp16<MODE>(wg_row + b * BLK_BYTES, sg_row[b], x8, smem_lut, smem_fp8);
        acc_u += dot16_lut_fp16<MODE>(wu_row + b * BLK_BYTES, su_row[b], x8, smem_lut, smem_fp8);
    }
    acc_g = subwarp_reduce_sum<16>(acc_g);
    acc_u = subwarp_reduce_sum<16>(acc_u);

    if (hw_lane == 0) {
        const float os = w13_outer[e];
        inter[(int64_t)slot * I + r] = __float2bfloat16(inkling_situ_act(acc_g * os, acc_u * os, gate_softcap, up_softcap));
    }
}

// Stage 2 w2 decode: Block = 256 threads = 32 quarter-warps (8 lanes per output row!)
// For I=1152: n_blk = 72 -> 72 / 8 = 9 EXACT iterations per quarter-warp, 64B coalesced, ZERO tail waste!
template <int MODE>
__global__ void moe_w2_decode_v3_kernel(
    const __nv_bfloat16 * __restrict__ inter,
    const uint8_t * __restrict__ w2_q,
    const uint8_t * __restrict__ w2_s,
    const float * __restrict__ w2_outer,
    const int32_t * __restrict__ topk_ids,
    const float * __restrict__ topk_weights,
    __nv_bfloat16 * __restrict__ out,
    const int32_t * __restrict__ d_active_m,
    int M, int topk, int H, int I
) {
    extern __shared__ uint8_t smem_raw[];
    __half2 * smem_x2  = reinterpret_cast<__half2 *>(smem_raw);                 // I*2 bytes (2304B)
    __half2 * smem_lut = reinterpret_cast<__half2 *>(smem_raw + I * 2);         // 1024B
    float   * smem_fp8 = reinterpret_cast<float   *>(smem_raw + I * 2 + 1024);  // 1024B

    const int tok = blockIdx.y;
    if (d_active_m != nullptr && tok >= *d_active_m) return;
    if (tok >= M) return;

    init_smem_fp8_lut(smem_fp8);
    if constexpr (MODE == 0)      init_smem_fp4x2_half2_lut(smem_lut);
    else if constexpr (MODE == 1) init_smem_q3x2_half2_lut(smem_lut);
    else                          init_smem_q2x2_half2_lut(smem_lut);

    const int qw_id   = threadIdx.x >> 3; // 0..31 (32 output rows per CTA!)
    const int qw_lane = threadIdx.x & 7;  // 0..7
    const int out_r   = blockIdx.x * 32 + qw_id;
    const int n_vec   = I >> 3;
    const int n_blk   = I >> 4; // 72
    constexpr int BLK_BYTES = (MODE == 0) ? 8 : ((MODE == 1) ? 6 : 4);
    const int64_t row_bytes = (int64_t)n_blk * BLK_BYTES;

    float total_acc = 0.0f;

    for (int ki = 0; ki < topk; ++ki) {
        const uint4 * src_v = reinterpret_cast<const uint4 *>(inter + ((int64_t)tok * topk + ki) * I);
        uint4 * dst_v = reinterpret_cast<uint4 *>(smem_x2);
        for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
            uint4 v = src_v[i];
            auto b2h = [](uint32_t b) -> uint32_t {
                float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&b));
                __half2 h = __float22half2_rn(f);
                return *reinterpret_cast<const uint32_t *>(&h);
            };
            dst_v[i] = make_uint4(b2h(v.x), b2h(v.y), b2h(v.z), b2h(v.w));
        }
        __syncthreads();

        if (out_r < H) {
            const int e = topk_ids[tok * topk + ki];
            const float wt = topk_weights[tok * topk + ki] * w2_outer[e];
            const int64_t row = (int64_t)e * H + out_r;
            const uint8_t * w_row = w2_q + row * row_bytes;
            const uint8_t * s_row = w2_s + row * n_blk;

            float acc = 0.0f;
            for (int b = qw_lane; b < n_blk; b += 8) {
                acc += dot16_lut_fp16<MODE>(w_row + b * BLK_BYTES, s_row[b], smem_x2 + (b << 3), smem_lut, smem_fp8);
            }
            acc = subwarp_reduce_sum<8>(acc);
            if (qw_lane == 0) {
                total_acc = fmaf(acc, wt, total_acc);
            }
        }
        __syncthreads();
    }

    if (out_r < H && qw_lane == 0) {
        out[(int64_t)tok * H + out_r] = __float2bfloat16(total_acc);
    }
}

// ============================================================================
// 1B. v6 ULTRA-FAST DECODE KERNELS (32-weight vectorized loads + 0-conflict
//     warp-shfl NVFP4 + 1-barrier multi-expert w2 SMEM + smem_fp8 LUT!)
// ============================================================================

template <int MODE>
__device__ __forceinline__ float dot32_reg_fp16(
    const uint8_t * __restrict__ pair_ptr,
    uint16_t scales_u16,
    const uint4 * __restrict__ x_v4
) {
    const float s0 = fp8_e4m3_to_f32_fast((uint8_t)(scales_u16 & 0xFFu));
    const float s1 = fp8_e4m3_to_f32_fast((uint8_t)(scales_u16 >> 8));
    if constexpr (MODE == 0) {
        const uint4 w = *reinterpret_cast<const uint4 *>(pair_ptr);
        const float d0 = dot16_prmt_lds128(w.x, w.y, x_v4);
        const float d1 = dot16_prmt_lds128(w.z, w.w, x_v4 + 2);
        return fmaf(d0, s0, d1 * s1);
    } else if constexpr (MODE == 1) {
        // Q3_B16: 3x LDG.E.32 (12 bytes = 32 weights) + zero-bank-conflict ALU 0x6400 unpack!
        const uint32_t * p32 = reinterpret_cast<const uint32_t *>(pair_ptr);
        const uint32_t u0 = p32[0];
        const uint32_t u1 = p32[1];
        const uint32_t u2 = p32[2];
        const uint32_t hi0 = u1 & 0xFFFFu;
        const uint32_t lo1 = (u1 >> 16) | (u2 << 16);
        const uint32_t hi1 = u2 >> 16;
        const __half2 sub3 = __floats2half2_rn(-1027.0f, -1027.0f);
        auto pair_q3 = [&](uint32_t bits6) -> __half2 {
            uint32_t pk = 0x64006400u | (bits6 & 7u) | ((bits6 & 0x38u) << 13);
            return __hadd2(*reinterpret_cast<const __half2 *>(&pk), sub3);
        };
        __half2 wv[8];
        wv[0] = pair_q3( u0        & 0x3Fu);
        wv[1] = pair_q3((u0 >>  6) & 0x3Fu);
        wv[2] = pair_q3((u0 >> 12) & 0x3Fu);
        wv[3] = pair_q3((u0 >> 18) & 0x3Fu);
        wv[4] = pair_q3((u0 >> 24) & 0x3Fu);
        wv[5] = pair_q3(((u0 >> 30) & 3u) | ((hi0 & 0xFu) << 2));
        wv[6] = pair_q3((hi0 >>  4) & 0x3Fu);
        wv[7] = pair_q3((hi0 >> 10) & 0x3Fu);
        float d0 = dot_wv_lds128(wv, x_v4);
        wv[0] = pair_q3( lo1        & 0x3Fu);
        wv[1] = pair_q3((lo1 >>  6) & 0x3Fu);
        wv[2] = pair_q3((lo1 >> 12) & 0x3Fu);
        wv[3] = pair_q3((lo1 >> 18) & 0x3Fu);
        wv[4] = pair_q3((lo1 >> 24) & 0x3Fu);
        wv[5] = pair_q3(((lo1 >> 30) & 3u) | ((hi1 & 0xFu) << 2));
        wv[6] = pair_q3((hi1 >>  4) & 0x3Fu);
        wv[7] = pair_q3((hi1 >> 10) & 0x3Fu);
        float d1 = dot_wv_lds128(wv, x_v4 + 2);
        return fmaf(d0, s0, d1 * s1);
    } else {
        // Q2_B16: 1x LDG.E.64 (8 bytes = 32 weights) + zero-bank-conflict ALU 0x6000 unpack!
        const uint2 w = *reinterpret_cast<const uint2 *>(pair_ptr);
        const __half2 sub15 = __floats2half2_rn(-513.5f, -513.5f);
        auto pair_q2 = [&](uint32_t bits4) -> __half2 {
            uint32_t pk = 0x60006000u | ((bits4 & 3u) << 1) | ((bits4 & 0xCu) << 15);
            return __hadd2(*reinterpret_cast<const __half2 *>(&pk), sub15);
        };
        __half2 wv[8];
        wv[0] = pair_q2( w.x        & 0xFu);
        wv[1] = pair_q2((w.x >>  4) & 0xFu);
        wv[2] = pair_q2((w.x >>  8) & 0xFu);
        wv[3] = pair_q2((w.x >> 12) & 0xFu);
        wv[4] = pair_q2((w.x >> 16) & 0xFu);
        wv[5] = pair_q2((w.x >> 20) & 0xFu);
        wv[6] = pair_q2((w.x >> 24) & 0xFu);
        wv[7] = pair_q2((w.x >> 28)       );
        float d0 = dot_wv_lds128(wv, x_v4);
        wv[0] = pair_q2( w.y        & 0xFu);
        wv[1] = pair_q2((w.y >>  4) & 0xFu);
        wv[2] = pair_q2((w.y >>  8) & 0xFu);
        wv[3] = pair_q2((w.y >> 12) & 0xFu);
        wv[4] = pair_q2((w.y >> 16) & 0xFu);
        wv[5] = pair_q2((w.y >> 20) & 0xFu);
        wv[6] = pair_q2((w.y >> 24) & 0xFu);
        wv[7] = pair_q2((w.y >> 28)       );
        float d1 = dot_wv_lds128(wv, x_v4 + 2);
        return fmaf(d0, s0, d1 * s1);
    }
}

// v6 Stage 1 w13 decode: 256 threads = 32 quarter-warps (8 lanes/row, 32 output rows/CTA!)
template <int MODE>
__global__ void moe_w13_decode_v6_kernel(
    const __nv_bfloat16 * __restrict__ x,
    const uint8_t * __restrict__ w13_q,
    const uint8_t * __restrict__ w13_s,
    const float * __restrict__ w13_outer,
    const int32_t * __restrict__ topk_ids,
    __nv_bfloat16 * __restrict__ inter,
    const int32_t * __restrict__ d_active_m,
    int M, int topk, int H, int I,
    float gate_softcap, float up_softcap
) {
    extern __shared__ uint8_t smem_raw[];
    __half2 * smem_x2  = reinterpret_cast<__half2 *>(smem_raw);                 // H*2 bytes

    const int slot = blockIdx.y;
    const int tok  = slot / topk;
    if (d_active_m != nullptr && tok >= *d_active_m) return;
    if (tok >= M) return;

    const int e = topk_ids[slot];
    const int qw_id   = threadIdx.x >> 3; // 0..31 (32 rows/CTA!)
    const int qw_lane = threadIdx.x & 7;  // 0..7
    const int r       = blockIdx.x * 32 + qw_id;

    const int n_vec = H >> 3;
    const uint4 * x_row_v = reinterpret_cast<const uint4 *>(x + (int64_t)tok * H);
    uint4 * smem_v = reinterpret_cast<uint4 *>(smem_x2);
    for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
        uint4 v = x_row_v[i];
        auto b2h = [](uint32_t b) -> uint32_t {
            float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&b));
            __half2 h = __float22half2_rn(f);
            return *reinterpret_cast<const uint32_t *>(&h);
        };
        smem_v[i] = make_uint4(b2h(v.x), b2h(v.y), b2h(v.z), b2h(v.w));
    }
    __syncthreads();

    if (r >= I) return;

    constexpr int PAIR_BYTES = (MODE == 0) ? 16 : ((MODE == 1) ? 12 : 8);
    const int n_pair = H >> 5; // H/32: 64 for H=2048, 72 for H=2304
    const int64_t row_bytes = (int64_t)n_pair * PAIR_BYTES;
    const int64_t row_g = ((int64_t)e * (2 * I) + (2 * r));
    const int64_t row_u = row_g + 1;
    const uint8_t  * wg_row = w13_q + row_g * row_bytes;
    const uint8_t  * wu_row = w13_q + row_u * row_bytes;
    const uint16_t * sg_row = reinterpret_cast<const uint16_t *>(w13_s + row_g * (n_pair << 1));
    const uint16_t * su_row = reinterpret_cast<const uint16_t *>(w13_s + row_u * (n_pair << 1));
    const uint4    * smem_x4 = reinterpret_cast<const uint4 *>(smem_x2);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    #pragma unroll 4
    for (int bp = qw_lane; bp < n_pair; bp += 8) {
        const uint4 * x_v4 = smem_x4 + (bp << 2);
        acc_g += dot32_reg_fp16<MODE>(wg_row + bp * PAIR_BYTES, sg_row[bp], x_v4);
        acc_u += dot32_reg_fp16<MODE>(wu_row + bp * PAIR_BYTES, su_row[bp], x_v4);
    }
    acc_g = subwarp_reduce_sum<8>(acc_g);
    acc_u = subwarp_reduce_sum<8>(acc_u);

    if (qw_lane == 0) {
        const float os = w13_outer[e];
        inter[(int64_t)slot * I + r] = __float2bfloat16(inkling_situ_act(acc_g * os, acc_u * os, gate_softcap, up_softcap));
    }
}

// v6 Stage 2 w2 decode: loads ALL topk inter vectors ONCE (1 syncthreads total!) + 32-weight loads!
template <int MODE>
__global__ void moe_w2_decode_v6_kernel(
    const __nv_bfloat16 * __restrict__ inter,
    const uint8_t * __restrict__ w2_q,
    const uint8_t * __restrict__ w2_s,
    const float * __restrict__ w2_outer,
    const int32_t * __restrict__ topk_ids,
    const float * __restrict__ topk_weights,
    __nv_bfloat16 * __restrict__ out,
    const int32_t * __restrict__ d_active_m,
    int M, int topk, int H, int I
) {
    extern __shared__ uint8_t smem_raw[];
    __half2 * smem_x2  = reinterpret_cast<__half2 *>(smem_raw);                         // topk * I * 2 bytes
    int32_t * smem_e   = reinterpret_cast<int32_t *>(smem_raw + topk * I * 2);          // 64B (max 16)
    float   * smem_wt  = reinterpret_cast<float   *>(smem_raw + topk * I * 2 + 64);     // 64B

    const int tok = blockIdx.y;
    if (d_active_m != nullptr && tok >= *d_active_m) return;
    if (tok >= M) return;
    if (threadIdx.x < topk) {
        const int e = topk_ids[tok * topk + threadIdx.x];
        smem_e[threadIdx.x] = e;
        smem_wt[threadIdx.x] = topk_weights[tok * topk + threadIdx.x] * w2_outer[e];
    }

    const int total_vec = (topk * I) >> 3;
    const uint4 * src_v = reinterpret_cast<const uint4 *>(inter + (int64_t)tok * topk * I);
    uint4 * dst_v = reinterpret_cast<uint4 *>(smem_x2);
    for (int i = threadIdx.x; i < total_vec; i += blockDim.x) {
        uint4 v = src_v[i];
        auto b2h = [](uint32_t b) -> uint32_t {
            float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&b));
            __half2 h = __float22half2_rn(f);
            return *reinterpret_cast<const uint32_t *>(&h);
        };
        dst_v[i] = make_uint4(b2h(v.x), b2h(v.y), b2h(v.z), b2h(v.w));
    }
    __syncthreads();

    const int qw_id   = threadIdx.x >> 3; // 0..31 (32 output rows/CTA!)
    const int qw_lane = threadIdx.x & 7;  // 0..7
    const int out_r   = blockIdx.x * 32 + qw_id;
    if (out_r >= H) return;

    constexpr int PAIR_BYTES = (MODE == 0) ? 16 : ((MODE == 1) ? 12 : 8);
    const int n_pair = I >> 5; // I/32: 16 for I=512, 36 for I=1152
    const int64_t row_bytes = (int64_t)n_pair * PAIR_BYTES;
    const uint4 * smem_x4_base = reinterpret_cast<const uint4 *>(smem_x2);
    const int x4_stride = n_pair << 2;

    float total_acc = 0.0f;
    for (int ki = 0; ki < topk; ++ki) {
        const int e = smem_e[ki];
        const float wt = smem_wt[ki];
        const int64_t row = (int64_t)e * H + out_r;
        const uint8_t  * w_row = w2_q + row * row_bytes;
        const uint16_t * s_row = reinterpret_cast<const uint16_t *>(w2_s + row * (n_pair << 1));
        const uint4    * x4_ki = smem_x4_base + ki * x4_stride;

        float acc = 0.0f;
        #pragma unroll 2
        for (int bp = qw_lane; bp < n_pair; bp += 8) {
            acc += dot32_reg_fp16<MODE>(w_row + bp * PAIR_BYTES, s_row[bp], x4_ki + (bp << 2));
        }
        acc = subwarp_reduce_sum<8>(acc);
        if (qw_lane == 0) {
            total_acc = fmaf(acc, wt, total_acc);
        }
    }

    if (qw_lane == 0) {
        out[(int64_t)tok * H + out_r] = __float2bfloat16(total_acc);
    }
}

// ============================================================================
// 1C. FUSED QWEN4 GLUE KERNELS (HC norm/mix/combine + Router TopK + SharedExp)
// ============================================================================

__global__ void qwen4_hc_norm_kernel(
    const __nv_bfloat16 * __restrict__ res_hc, // [T, hc, H]
    const __nv_bfloat16 * __restrict__ w_norm, // [hc, H]
    __nv_bfloat16 * __restrict__ out,          // [T, hc*H]
    const int32_t * __restrict__ d_active_m,
    int T, int hc, int H, float eps
) {
    // 1 CTA per (t, c) pair, 256 threads
    const int tc = blockIdx.x;
    const int t = tc / hc;
    if (d_active_m != nullptr && t >= *d_active_m) return;
    const int c = tc % hc;
    const __nv_bfloat16 * xr = res_hc + (int64_t)tc * H;
    const __nv_bfloat16 * wr = w_norm + (int64_t)c * H;
    __nv_bfloat16 * yr = out + (int64_t)tc * H;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    // Warp + CTA reduction
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
    __shared__ float s_warp[8];
    const int wid = threadIdx.x >> 5;
    const int lid = threadIdx.x & 31;
    if (lid == 0) s_warp[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lid < (blockDim.x >> 5)) ? s_warp[lid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lid == 0) s_warp[0] = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    const float rrms = s_warp[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * rrms * __bfloat162float(wr[i]);
        yr[i] = __float2bfloat16(v);
    }
}

__global__ void qwen4_hc_silu_split_kernel(
    const __nv_bfloat16 * __restrict__ lo_inj, // [T, lr + hc]
    __nv_bfloat16 * __restrict__ lo_out,       // [T, lr]
    __nv_bfloat16 * __restrict__ inj_out,      // [T, hc]
    const int32_t * __restrict__ d_active_m,
    int T, int lr, int hc, float inv_hc
) {
    const int t = blockIdx.x;
    if (d_active_m != nullptr && t >= *d_active_m) return;
    const int stride = lr + hc;
    const __nv_bfloat16 * src = lo_inj + (int64_t)t * stride;
    for (int i = threadIdx.x; i < stride; i += blockDim.x) {
        float v = __bfloat162float(src[i]) * inv_hc;
        if (i < lr) {
            lo_out[(int64_t)t * lr + i] = __float2bfloat16(v / (1.0f + expf(-v)));
        } else {
            inj_out[(int64_t)t * hc + (i - lr)] = __float2bfloat16(v);
        }
    }
}

__global__ void qwen4_hc_post_mix_kernel(
    const __nv_bfloat16 * __restrict__ xn_flat, // [T, hc*H]
    const __nv_bfloat16 * __restrict__ gate,    // [T, hc*H]
    __nv_bfloat16 * __restrict__ out,           // [T, H]
    const int32_t * __restrict__ d_active_m,
    int T, int hc, int H
) {
    const int t = blockIdx.y;
    if (d_active_m != nullptr && t >= *d_active_m) return;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H) return;
    const int64_t base = (int64_t)t * hc * H + idx;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const int64_t off = base + (int64_t)c * H;
        float x = __bfloat162float(xn_flat[off]);
        float g = __bfloat162float(gate[off]);
        acc += x / (1.0f + expf(-g));
    }
    out[(int64_t)t * H + idx] = __float2bfloat16(acc * (1.0f / (float)hc));
}

__global__ void qwen4_hc_combine_kernel(
    const __nv_bfloat16 * __restrict__ res_hc, // [T, hc, H]
    const __nv_bfloat16 * __restrict__ blk,    // [T, H]
    const __nv_bfloat16 * __restrict__ inj,    // [T, hc]
    __nv_bfloat16 * __restrict__ out_hc,       // [T, hc, H]
    const int32_t * __restrict__ d_active_m,
    int T, int hc, int H
) {
    const int t = blockIdx.y;
    if (d_active_m != nullptr && t >= *d_active_m) return;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H) return;
    const float b = __bfloat162float(blk[(int64_t)t * H + idx]);
    const int64_t base = (int64_t)t * hc * H + idx;
    for (int c = 0; c < hc; ++c) {
        float w = 2.0f / (1.0f + expf(-__bfloat162float(inj[(int64_t)t * hc + c])));
        const int64_t off = base + (int64_t)c * H;
        out_hc[off] = __float2bfloat16(fmaf(b, w, __bfloat162float(res_hc[off])));
    }
}

// Single-warp softmax + top-8 + renorm for E=256 experts (1 warp per token!)
__global__ void qwen4_router_topk8_kernel(
    const __nv_bfloat16 * __restrict__ logits, // [T, E] (E <= 256)
    float * __restrict__ topk_w,               // [T, 8]
    int32_t * __restrict__ topk_ids,           // [T, 8]
    const int32_t * __restrict__ d_active_m,
    int T, int E
) {
    const int t = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    if (d_active_m != nullptr && t >= *d_active_m) return;
    if (t >= T) return;
    const __nv_bfloat16 * row = logits + (int64_t)t * E;

    float vals[8];
    int   idxs[8];
    float lmax = -1e30f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int e = lane + k * 32;
        if (e < E) {
            vals[k] = __bfloat162float(row[e]);
            idxs[k] = e;
            lmax = fmaxf(lmax, vals[k]);
        } else {
            vals[k] = -1e30f;
            idxs[k] = -1;
        }
    }
    // Warp max
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    // Warp sum(exp)
    float lsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (idxs[k] >= 0) {
            vals[k] = expf(vals[k] - lmax);
            lsum += vals[k];
        } else {
            vals[k] = 0.0f;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, off);
    const float inv_sum = 1.0f / fmaxf(lsum, 1e-12f);
    #pragma unroll
    for (int k = 0; k < 8; ++k) vals[k] *= inv_sum;

    // Iteratively extract top-8 across warp
    float best_w[8];
    int   best_e[8];
    float top_sum = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float lv = -1.0f;
        int   le = -1;
        int   lk = -1;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (vals[k] > lv) { lv = vals[k]; le = idxs[k]; lk = k; }
        }
        float wv = lv;
        int   we = le;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int   oe = __shfl_xor_sync(0xFFFFFFFFu, we, off);
            if (ov > wv || (ov == wv && oe < we)) { wv = ov; we = oe; }
        }
        if (le == we && lk >= 0) vals[lk] = -1.0f;
        best_w[r] = wv;
        best_e[r] = we;
        top_sum += wv;
    }
    if (lane < 8) {
        const float renorm = 1.0f / fmaxf(top_sum, 1e-12f);
        topk_w[(int64_t)t * 8 + lane] = best_w[lane] * renorm;
        topk_ids[(int64_t)t * 8 + lane] = best_e[lane];
    }
}

__global__ void qwen4_swiglu_kernel(
    const __nv_bfloat16 * __restrict__ sh_gu, // [T, 2*I]
    __nv_bfloat16 * __restrict__ out,         // [T, I]
    const int32_t * __restrict__ d_active_m,
    int T, int I
) {
    const int t = blockIdx.y;
    if (d_active_m != nullptr && t >= *d_active_m) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= I) return;
    const __nv_bfloat16 * row = sh_gu + (int64_t)t * (2 * I);
    float g = __bfloat162float(row[i]);
    float u = __bfloat162float(row[I + i]);
    out[(int64_t)t * I + i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
}

__global__ void qwen4_sh_gate_add_kernel(
    const __nv_bfloat16 * __restrict__ cur,         // [T, H]
    const __nv_bfloat16 * __restrict__ sh_gate_inp, // [H]
    const __nv_bfloat16 * __restrict__ sh_out,      // [T, H]
    const __nv_bfloat16 * __restrict__ moe_out,     // [T, H]
    __nv_bfloat16 * __restrict__ ffn_out,           // [T, H]
    const int32_t * __restrict__ d_active_m,
    int T, int H
) {
    const int t = blockIdx.x;
    if (d_active_m != nullptr && t >= *d_active_m) return;
    const __nv_bfloat16 * cr = cur + (int64_t)t * H;
    const __nv_bfloat16 * sr = sh_out + (int64_t)t * H;
    const __nv_bfloat16 * mr = moe_out + (int64_t)t * H;
    __nv_bfloat16 * yr = ffn_out + (int64_t)t * H;

    float dot = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        dot = fmaf(__bfloat162float(cr[i]), __bfloat162float(sh_gate_inp[i]), dot);
    }
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
    __shared__ float s_w[8];
    const int wid = threadIdx.x >> 5;
    const int lid = threadIdx.x & 31;
    if (lid == 0) s_w[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float v = (lid < (blockDim.x >> 5)) ? s_w[lid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lid == 0) s_w[0] = 1.0f / (1.0f + expf(-v));
    }
    __syncthreads();
    const float gate = s_w[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        yr[i] = __float2bfloat16(fmaf(__bfloat162float(sr[i]), gate, __bfloat162float(mr[i])));
    }
}

// ============================================================================
// 2. ULTRA-FAST PREFILL: Cooperative Coalesced B-SMEM + SMEM LUT + BM=32 BK=64 HMMA
// ============================================================================

template <int TILE_M>
__global__ void plan_moe_tiles_kernel(
    const int32_t * __restrict__ topk_ids,
    const int32_t * __restrict__ d_active_m,
    int32_t * __restrict__ sorted_slots,
    int32_t * __restrict__ tile_expert,
    int32_t * __restrict__ tile_start,
    int32_t * __restrict__ tile_len,
    int32_t * __restrict__ d_num_tiles,
    int M, int topk, int E, int max_tiles
) {
    __shared__ int32_t counts[256];
    __shared__ int32_t offsets[256];
    __shared__ int32_t write_pos[256];

    const int tid = threadIdx.x;
    const int active_m = (d_active_m != nullptr) ? min(*d_active_m, M) : M;
    const int n_slots = active_m * topk;

    for (int i = tid; i < E; i += blockDim.x) counts[i] = 0;
    __syncthreads();

    for (int s = tid; s < n_slots; s += blockDim.x) {
        int e = topk_ids[s];
        if (e >= 0 && e < E) atomicAdd(&counts[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0, nt = 0;
        for (int e = 0; e < E; ++e) {
            offsets[e] = acc;
            write_pos[e] = acc;
            int c = counts[e];
            acc += c;
            for (int off = 0; off < c; off += TILE_M) {
                if (nt < max_tiles) {
                    tile_expert[nt] = e;
                    tile_start[nt]  = offsets[e] + off;
                    tile_len[nt]    = min(TILE_M, c - off);
                    nt++;
                }
            }
        }
        d_num_tiles[0] = nt;
    }
    __syncthreads();

    for (int s = tid; s < n_slots; s += blockDim.x) {
        int e = topk_ids[s];
        if (e >= 0 && e < E) {
            int pos = atomicAdd(&write_pos[e], 1);
            sorted_slots[pos] = s;
        }
    }
}

// ============================================================================
// 1b. v4 EXPERT-DEDUPLICATED MULTI-TOKEN VERIFY KERNELS (M = 2..16, TILE_M = 8)
//     Loads each unique active expert weight block ONCE and reuses across all
//     tokens in the speculative batch that routed to that expert!
// ============================================================================

template <int MODE>
__device__ __forceinline__ void unpack16_lut_fp16(
    const uint8_t * __restrict__ blk_ptr,
    const __half2 * __restrict__ smem_w_lut,
    __half2 wv[8]
) {
    if constexpr (MODE == 0) {
        const uint2 w = *reinterpret_cast<const uint2 *>(blk_ptr);
        wv[0] = smem_w_lut[ w.x        & 0xFFu];
        wv[1] = smem_w_lut[(w.x >>  8) & 0xFFu];
        wv[2] = smem_w_lut[(w.x >> 16) & 0xFFu];
        wv[3] = smem_w_lut[(w.x >> 24)        ];
        wv[4] = smem_w_lut[ w.y        & 0xFFu];
        wv[5] = smem_w_lut[(w.y >>  8) & 0xFFu];
        wv[6] = smem_w_lut[(w.y >> 16) & 0xFFu];
        wv[7] = smem_w_lut[(w.y >> 24)        ];
    } else if constexpr (MODE == 1) {
        const uint16_t * p16 = reinterpret_cast<const uint16_t *>(blk_ptr);
        uint32_t lo = (uint32_t)p16[0] | ((uint32_t)p16[1] << 16);
        uint32_t hi = (uint32_t)p16[2];
        wv[0] = smem_w_lut[ lo        & 0x3Fu];
        wv[1] = smem_w_lut[(lo >>  6) & 0x3Fu];
        wv[2] = smem_w_lut[(lo >> 12) & 0x3Fu];
        wv[3] = smem_w_lut[(lo >> 18) & 0x3Fu];
        wv[4] = smem_w_lut[(lo >> 24) & 0x3Fu];
        uint32_t bridge = ((lo >> 30) & 3u) | ((hi & 0xFu) << 2);
        wv[5] = smem_w_lut[bridge];
        wv[6] = smem_w_lut[(hi >>  4) & 0x3Fu];
        wv[7] = smem_w_lut[(hi >> 10) & 0x3Fu];
    } else {
        const uint32_t w = *reinterpret_cast<const uint32_t *>(blk_ptr);
        wv[0] = smem_w_lut[ w        & 0xFu];
        wv[1] = smem_w_lut[(w >>  4) & 0xFu];
        wv[2] = smem_w_lut[(w >>  8) & 0xFu];
        wv[3] = smem_w_lut[(w >> 12) & 0xFu];
        wv[4] = smem_w_lut[(w >> 16) & 0xFu];
        wv[5] = smem_w_lut[(w >> 20) & 0xFu];
        wv[6] = smem_w_lut[(w >> 24) & 0xFu];
        wv[7] = smem_w_lut[(w >> 28)       ];
    }
}

template <int MODE>
__global__ void moe_w13_verify_v4_kernel(
    const __nv_bfloat16 * __restrict__ x,
    const uint8_t * __restrict__ w13_q,
    const uint8_t * __restrict__ w13_s,
    const float * __restrict__ w13_outer,
    const int32_t * __restrict__ sorted_slots,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    const int32_t * __restrict__ d_num_tiles,
    __nv_bfloat16 * __restrict__ inter_sorted,
    int topk, int H, int I,
    float gate_softcap, float up_softcap
) {
    const int t = blockIdx.y;
    if (t >= d_num_tiles[0]) return;
    const int e = tile_expert[t], start = tile_start[t], len = tile_len[t];
    extern __shared__ uint4 smem_x[]; // len * (H/8) uint4s (<= 18432B)
    const int n_vec = H >> 3;
    for (int i = 0; i < len; ++i) {
        const int tok = sorted_slots[start + i] / topk;
        const uint4 * src_v = reinterpret_cast<const uint4 *>(x + (int64_t)tok * H);
        uint4 * dst_v = smem_x + i * n_vec;
        for (int vi = threadIdx.x; vi < n_vec; vi += blockDim.x) {
            uint4 v = src_v[vi];
            auto b2h = [](uint32_t b) -> uint32_t {
                float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&b));
                __half2 h = __float22half2_rn(f);
                return *reinterpret_cast<const uint32_t *>(&h);
            };
            dst_v[vi] = make_uint4(b2h(v.x), b2h(v.y), b2h(v.z), b2h(v.w));
        }
    }
    __syncthreads();

    const int hw_id = threadIdx.x >> 4, hw_lane = threadIdx.x & 15;
    const int r = blockIdx.x * 16 + hw_id;
    if (r >= I) return;

    const uint32_t shfl_fp4 = (MODE == 0) ? fp4_to_fp16_u16(hw_lane) : 0u;
    constexpr int BLK_BYTES = (MODE == 0) ? 8 : ((MODE == 1) ? 6 : 4);
    const int n_blk = H >> 4;
    const int n_blk_pad = (n_blk + 15) & ~15;
    const int64_t row_bytes = (int64_t)n_blk * BLK_BYTES;
    const int64_t row_g = (int64_t)e * (2 * I) + (2 * r);
    const uint8_t * wg_row = w13_q + row_g * row_bytes;
    const uint8_t * wu_row = wg_row + row_bytes;
    const uint8_t * sg_row = w13_s + row_g * n_blk;
    const uint8_t * su_row = sg_row + n_blk;

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    for (int b = hw_lane; b < n_blk_pad; b += 16) {
        __half2 wv[8];
        const int b_safe = (b < n_blk) ? b : 0;
        unpack16_reg_fp16<MODE>(wg_row + b_safe * BLK_BYTES, shfl_fp4, wv);
        if (b < n_blk) {
            const uint4 * x0 = smem_x + (b << 1);
            const float sc_g = fp8_e4m3_to_f32_fast(sg_row[b]);
            ag0 = fmaf(dot_wv_lds128(wv, x0), sc_g, ag0);
            if (len > 1) ag1 = fmaf(dot_wv_lds128(wv, x0 + n_vec), sc_g, ag1);
            if (len > 2) ag2 = fmaf(dot_wv_lds128(wv, x0 + 2 * n_vec), sc_g, ag2);
            if (len > 3) ag3 = fmaf(dot_wv_lds128(wv, x0 + 3 * n_vec), sc_g, ag3);
        }
        unpack16_reg_fp16<MODE>(wu_row + b_safe * BLK_BYTES, shfl_fp4, wv);
        if (b < n_blk) {
            const uint4 * x0 = smem_x + (b << 1);
            const float sc_u = fp8_e4m3_to_f32_fast(su_row[b]);
            au0 = fmaf(dot_wv_lds128(wv, x0), sc_u, au0);
            if (len > 1) au1 = fmaf(dot_wv_lds128(wv, x0 + n_vec), sc_u, au1);
            if (len > 2) au2 = fmaf(dot_wv_lds128(wv, x0 + 2 * n_vec), sc_u, au2);
            if (len > 3) au3 = fmaf(dot_wv_lds128(wv, x0 + 3 * n_vec), sc_u, au3);
        }
    }
    const float os = w13_outer[e];
    auto emit_i = [&](int i, float g, float u) {
        g = subwarp_reduce_sum<16>(g);
        u = subwarp_reduce_sum<16>(u);
        if (hw_lane == 0) {
            inter_sorted[(int64_t)(start + i) * I + r] =
                __float2bfloat16(inkling_situ_act(g * os, u * os, gate_softcap, up_softcap));
        }
    };
    emit_i(0, ag0, au0);
    if (len > 1) emit_i(1, ag1, au1);
    if (len > 2) emit_i(2, ag2, au2);
    if (len > 3) emit_i(3, ag3, au3);
}

template <int MODE>
__global__ void moe_w2_verify_v4_kernel(
    const __nv_bfloat16 * __restrict__ inter_sorted,
    const uint8_t * __restrict__ w2_q,
    const uint8_t * __restrict__ w2_s,
    const float * __restrict__ w2_outer,
    const float * __restrict__ topk_weights,
    const int32_t * __restrict__ sorted_slots,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    const int32_t * __restrict__ d_num_tiles,
    float * __restrict__ out_f32,
    int topk, int H, int I
) {
    const int t = blockIdx.y;
    if (t >= d_num_tiles[0]) return;
    const int e = tile_expert[t], start = tile_start[t], len = tile_len[t];
    extern __shared__ uint4 smem_x[]; // len * (I/8) uint4s (<= 9216B)
    const int n_vec = I >> 3;
    for (int i = 0; i < len; ++i) {
        const uint4 * src_v = reinterpret_cast<const uint4 *>(inter_sorted + (int64_t)(start + i) * I);
        uint4 * dst_v = smem_x + i * n_vec;
        for (int vi = threadIdx.x; vi < n_vec; vi += blockDim.x) {
            uint4 v = src_v[vi];
            auto b2h = [](uint32_t b) -> uint32_t {
                float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&b));
                __half2 h = __float22half2_rn(f);
                return *reinterpret_cast<const uint32_t *>(&h);
            };
            dst_v[vi] = make_uint4(b2h(v.x), b2h(v.y), b2h(v.z), b2h(v.w));
        }
    }
    __syncthreads();

    constexpr int GL = (MODE == 0) ? 16 : 8;
    constexpr int ROWS_PER_CTA = 256 / GL;
    const int sw_id = threadIdx.x / GL, sw_lane = threadIdx.x & (GL - 1);
    const int out_r = blockIdx.x * ROWS_PER_CTA + sw_id;
    if (out_r >= H) return;

    const uint32_t shfl_fp4 = (MODE == 0) ? fp4_to_fp16_u16(sw_lane) : 0u;
    constexpr int BLK_BYTES = (MODE == 0) ? 8 : ((MODE == 1) ? 6 : 4);
    const int n_blk = I >> 4;
    const int n_blk_pad = (n_blk + GL - 1) & ~(GL - 1);
    const int64_t row_bytes = (int64_t)n_blk * BLK_BYTES;
    const int64_t row = (int64_t)e * H + out_r;
    const uint8_t * w_row = w2_q + row * row_bytes;
    const uint8_t * s_row = w2_s + row * n_blk;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int b = sw_lane; b < n_blk_pad; b += GL) {
        __half2 wv[8];
        const int b_safe = (b < n_blk) ? b : 0;
        unpack16_reg_fp16<MODE>(w_row + b_safe * BLK_BYTES, shfl_fp4, wv);
        if (b < n_blk) {
            const uint4 * x0 = smem_x + (b << 1);
            const float sc = fp8_e4m3_to_f32_fast(s_row[b]);
            a0 = fmaf(dot_wv_lds128(wv, x0), sc, a0);
            if (len > 1) a1 = fmaf(dot_wv_lds128(wv, x0 + n_vec), sc, a1);
            if (len > 2) a2 = fmaf(dot_wv_lds128(wv, x0 + 2 * n_vec), sc, a2);
            if (len > 3) a3 = fmaf(dot_wv_lds128(wv, x0 + 3 * n_vec), sc, a3);
        }
    }
    const float os = w2_outer[e];
    auto emit_o = [&](int i, float sum) {
        sum = subwarp_reduce_sum<GL>(sum);
        if (sw_lane == 0) {
            const int slot = sorted_slots[start + i];
            atomicAdd(&out_f32[(int64_t)(slot / topk) * H + out_r], sum * topk_weights[slot] * os);
        }
    };
    emit_o(0, a0);
    if (len > 1) emit_o(1, a1);
    if (len > 2) emit_o(2, a2);
    if (len > 3) emit_o(3, a3);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float & d0, float & d1, float & d2, float & d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}
__device__ __forceinline__ void cp_async_ca_8(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(glob_ptr));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

template <int MODE, int USE_WLUT>
__device__ __forceinline__ void unpack_b_v7(
    const uint8_t * row_q_blk,
    int tid_in_g,
    uint32_t reg_lut,
    const uint32_t * smem_wlut,
    uint32_t & b_0, uint32_t & b_1
) {
    if constexpr (MODE == 0) {
        uint8_t byte0 = row_q_blk[tid_in_g];
        uint8_t byte1 = row_q_blk[tid_in_g + 4];
        uint32_t w00 = __shfl_sync(0xFFFFFFFFu, reg_lut, byte0 & 15u);
        uint32_t w01 = __shfl_sync(0xFFFFFFFFu, reg_lut, byte0 >> 4);
        uint32_t w10 = __shfl_sync(0xFFFFFFFFu, reg_lut, byte1 & 15u);
        uint32_t w11 = __shfl_sync(0xFFFFFFFFu, reg_lut, byte1 >> 4);
        b_0 = w00 | (w01 << 16);
        b_1 = w10 | (w11 << 16);
    } else if constexpr (MODE == 1) {
        const uint16_t * p16 = reinterpret_cast<const uint16_t *>(row_q_blk);
        uint32_t lo = (uint32_t)p16[0] | ((uint32_t)p16[1] << 16);
        uint32_t hi = (uint32_t)p16[2];
        int sh0 = tid_in_g * 6;
        uint32_t p0 = __funnelshift_r(lo, hi, sh0);
        int sh1 = sh0 + 24;
        uint32_t p1 = (tid_in_g < 2) ? __funnelshift_r(lo, hi, sh1) : (hi >> (sh1 - 32));
        if constexpr (USE_WLUT) {
            b_0 = smem_wlut[p0 & 63u];
            b_1 = smem_wlut[p1 & 63u];
        } else {
            uint32_t w00 = __shfl_sync(0xFFFFFFFFu, reg_lut, p0 & 7u);
            uint32_t w01 = __shfl_sync(0xFFFFFFFFu, reg_lut, (p0 >> 3) & 7u);
            uint32_t w10 = __shfl_sync(0xFFFFFFFFu, reg_lut, p1 & 7u);
            uint32_t w11 = __shfl_sync(0xFFFFFFFFu, reg_lut, (p1 >> 3) & 7u);
            b_0 = w00 | (w01 << 16);
            b_1 = w10 | (w11 << 16);
        }
    } else {
        uint32_t q = *reinterpret_cast<const uint32_t *>(row_q_blk);
        int sh = tid_in_g << 2;
        uint32_t w00 = __shfl_sync(0xFFFFFFFFu, reg_lut, (q >> sh) & 3u);
        uint32_t w01 = __shfl_sync(0xFFFFFFFFu, reg_lut, (q >> (sh + 2)) & 3u);
        uint32_t w10 = __shfl_sync(0xFFFFFFFFu, reg_lut, (q >> (sh + 16)) & 3u);
        uint32_t w11 = __shfl_sync(0xFFFFFFFFu, reg_lut, (q >> (sh + 18)) & 3u);
        b_0 = w00 | (w01 << 16);
        b_1 = w10 | (w11 << 16);
    }
}

// v7 Prefill W13: BN=128 (8 warps, 256 threads), BK=128, double-buffered cp.async B/S + double-buffered A,
// bank-conflict-free SMEM stride (80B = 20 banks), SMEM FP8 scale LUT, and Q3x2 SMEM LUT / NVFP4 reg-shuffle!
template <int MODE, int USE_WLUT>
__global__ __launch_bounds__(256, 2)
void moe_w13_hmma_v7_kernel(
    const __nv_bfloat16 * __restrict__ x,
    const uint8_t * __restrict__ w13_q,
    const uint8_t * __restrict__ w13_s,
    const float * __restrict__ w13_outer,
    const int32_t * __restrict__ sorted_slots,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    const int32_t * __restrict__ d_num_tiles,
    __nv_bfloat16 * __restrict__ inter_sorted,
    int topk, int H, int I,
    float gate_softcap, float up_softcap
) {
    const int t_idx = blockIdx.y;
    if (t_idx >= d_num_tiles[0]) return;

    const int e       = tile_expert[t_idx];
    const int t_start = tile_start[t_idx];
    const int t_len   = tile_len[t_idx];
    const int has_m1  = (t_len > 16);
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid_in_g = lane & 3;
    const int cta_n0  = blockIdx.x * 128;
    const int n_base  = cta_n0 + warp_id * 16;
    if (cta_n0 >= 2 * I) return;

    constexpr int BK = 128;
    constexpr int BLK_BYTES = (MODE == 0) ? 8 : ((MODE == 1) ? 6 : 4);
    constexpr int BK_BYTES = (BK / 16) * BLK_BYTES; // 64 (NVFP4), 48 (Q3), 32 (Q2)
    constexpr int BK_STRIDE = (MODE == 2) ? 48 : 80; // 20 banks (NVFP4/Q3) or 12 banks (Q2): bank-conflict-free!
    constexpr int N_U4_PER_ROW = BK_BYTES / 16;
    constexpr int S_BYTES = BK / 16; // 8

    __shared__ uint16_t smem_a[2][32][72];
    __shared__ __align__(16) uint8_t smem_b[2][128][BK_STRIDE];
    __shared__ __align__(16) uint8_t smem_s[2][128][8];
    __shared__ int32_t  smem_tok[32];
    __shared__ float    smem_fp8[128];
    __shared__ uint32_t smem_wlut[USE_WLUT ? 64 : 1];

    if (threadIdx.x < 128) smem_fp8[threadIdx.x] = fp8_e4m3_to_f32_fast((uint8_t)threadIdx.x);
    if constexpr (USE_WLUT) {
        if (threadIdx.x < 64) {
            smem_wlut[threadIdx.x] = q3_to_bf16_u16(threadIdx.x & 7u) | (q3_to_bf16_u16(threadIdx.x >> 3) << 16);
        }
    }
    if (threadIdx.x < 32) {
        smem_tok[threadIdx.x] = (threadIdx.x < t_len) ? (sorted_slots[t_start + threadIdx.x] / topk) : -1;
    }
    __syncthreads();

    uint32_t reg_lut = 0u;
    if constexpr (!USE_WLUT) {
        if constexpr (MODE == 0)      reg_lut = fp4_to_bf16_u16(lane & 15u);
        else if constexpr (MODE == 1) reg_lut = q3_to_bf16_u16(lane & 7u);
        else                          reg_lut = q2_to_bf16_u16(lane & 3u);
    }

    float a00_0 = 0.f, a00_1 = 0.f, a00_2 = 0.f, a00_3 = 0.f;
    float a01_0 = 0.f, a01_1 = 0.f, a01_2 = 0.f, a01_3 = 0.f;
    float a10_0 = 0.f, a10_1 = 0.f, a10_2 = 0.f, a10_3 = 0.f;
    float a11_0 = 0.f, a11_1 = 0.f, a11_2 = 0.f, a11_3 = 0.f;

    const int n_blk = H >> 4;
    const int n_bk  = H / BK;
    const int row_bytes_q = n_blk * BLK_BYTES;
    const int64_t exp_q_base = (int64_t)e * (2 * I) * row_bytes_q;
    const int64_t exp_s_base = (int64_t)e * (2 * I) * n_blk;

    const int loc_b0 = warp_id * 16 + groupID;
    const int loc_b1 = loc_b0 + 8;
    const int loc_c0_0 = warp_id * 16 + tid_in_g * 2;
    const int loc_c0_1 = loc_c0_0 + 1;
    const int loc_c1_0 = loc_c0_0 + 8;
    const int loc_c1_1 = loc_c1_0 + 1;
    const int a_load_limit = has_m1 ? 256 : 128;

    auto issue_bs = [&](int kb, int stage) {
        constexpr int TOTAL_U4 = 128 * N_U4_PER_ROW;
        #pragma unroll
        for (int idx = threadIdx.x; idx < TOTAL_U4; idx += 256) {
            int r_loc = idx / N_U4_PER_ROW;
            int u_idx = idx - r_loc * N_U4_PER_ROW;
            const uint8_t * g_src = w13_q + exp_q_base + (int64_t)(cta_n0 + r_loc) * row_bytes_q + kb * BK_BYTES + (u_idx << 4);
            cp_async_16(&smem_b[stage][r_loc][u_idx << 4], g_src);
        }
        if (threadIdx.x < 128) {
            const uint8_t * gs = w13_s + exp_s_base + (int64_t)(cta_n0 + threadIdx.x) * n_blk + kb * S_BYTES;
            cp_async_ca_8(&smem_s[stage][threadIdx.x][0], gs);
        }
        cp_async_commit();
    };

    issue_bs(0, 0);

    for (int kb = 0; kb < n_bk; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < n_bk) {
            issue_bs(kb + 1, nxt);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k64_global = kb * 2 + sub;
            const int a_buf = sub;
            if (threadIdx.x < a_load_limit) {
                int m = threadIdx.x >> 3;
                int k8 = threadIdx.x & 7;
                int tok = smem_tok[m];
                reinterpret_cast<uint4 *>(smem_a[a_buf][m])[k8] = (tok >= 0)
                    ? reinterpret_cast<const uint4 *>(x + (int64_t)tok * H + (k64_global << 6))[k8]
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const uint32_t s00_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_c0_0])[sub];
            const uint32_t s01_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_c0_1])[sub];
            const uint32_t s10_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_c1_0])[sub];
            const uint32_t s11_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_c1_1])[sub];

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_off = ks << 4;
                const int b_off = (sub * 4 + ks) * BLK_BYTES;
                uint32_t b0_0, b0_1, b1_0, b1_1;
                unpack_b_v7<MODE, USE_WLUT>(smem_b[cur][loc_b0] + b_off, tid_in_g, reg_lut, smem_wlut, b0_0, b0_1);
                unpack_b_v7<MODE, USE_WLUT>(smem_b[cur][loc_b1] + b_off, tid_in_g, reg_lut, smem_wlut, b1_0, b1_1);

                const float sc0_0 = smem_fp8[(s00_4 >> (ks << 3)) & 0x7Fu];
                const float sc0_1 = smem_fp8[(s01_4 >> (ks << 3)) & 0x7Fu];
                const float sc1_0 = smem_fp8[(s10_4 >> (ks << 3)) & 0x7Fu];
                const float sc1_1 = smem_fp8[(s11_4 >> (ks << 3)) & 0x7Fu];

                {
                    uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][groupID][k_off + tid_in_g * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][groupID + 8][k_off + tid_in_g * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][groupID][k_off + tid_in_g * 2 + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][groupID + 8][k_off + tid_in_g * 2 + 8]);

                    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b0_1);
                    a00_0 = fmaf(d0, sc0_0, a00_0); a00_1 = fmaf(d1, sc0_1, a00_1);
                    a00_2 = fmaf(d2, sc0_0, a00_2); a00_3 = fmaf(d3, sc0_1, a00_3);

                    float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
                    mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b1_0, b1_1);
                    a01_0 = fmaf(e0, sc1_0, a01_0); a01_1 = fmaf(e1, sc1_1, a01_1);
                    a01_2 = fmaf(e2, sc1_0, a01_2); a01_3 = fmaf(e3, sc1_1, a01_3);
                }
                if (has_m1) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][16 + groupID][k_off + tid_in_g * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][24 + groupID][k_off + tid_in_g * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][16 + groupID][k_off + tid_in_g * 2 + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][24 + groupID][k_off + tid_in_g * 2 + 8]);

                    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b0_1);
                    a10_0 = fmaf(d0, sc0_0, a10_0); a10_1 = fmaf(d1, sc0_1, a10_1);
                    a10_2 = fmaf(d2, sc0_0, a10_2); a10_3 = fmaf(d3, sc0_1, a10_3);

                    float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
                    mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b1_0, b1_1);
                    a11_0 = fmaf(e0, sc1_0, a11_0); a11_1 = fmaf(e1, sc1_1, a11_1);
                    a11_2 = fmaf(e2, sc1_0, a11_2); a11_3 = fmaf(e3, sc1_1, a11_3);
                }
            }
            if (sub == 1) {
                __syncthreads();
            }
        }
    }

    const float os = w13_outer[e];
    const int r0 = (n_base >> 1) + tid_in_g;
    const int r1 = r0 + 4;
    if (groupID < t_len) {
        inter_sorted[(int64_t)(t_start + groupID) * I + r0] = __float2bfloat16(inkling_situ_act(a00_0 * os, a00_1 * os, gate_softcap, up_softcap));
        inter_sorted[(int64_t)(t_start + groupID) * I + r1] = __float2bfloat16(inkling_situ_act(a01_0 * os, a01_1 * os, gate_softcap, up_softcap));
    }
    if (groupID + 8 < t_len) {
        inter_sorted[(int64_t)(t_start + groupID + 8) * I + r0] = __float2bfloat16(inkling_situ_act(a00_2 * os, a00_3 * os, gate_softcap, up_softcap));
        inter_sorted[(int64_t)(t_start + groupID + 8) * I + r1] = __float2bfloat16(inkling_situ_act(a01_2 * os, a01_3 * os, gate_softcap, up_softcap));
    }
    if (has_m1) {
        if (groupID + 16 < t_len) {
            inter_sorted[(int64_t)(t_start + groupID + 16) * I + r0] = __float2bfloat16(inkling_situ_act(a10_0 * os, a10_1 * os, gate_softcap, up_softcap));
            inter_sorted[(int64_t)(t_start + groupID + 16) * I + r1] = __float2bfloat16(inkling_situ_act(a11_0 * os, a11_1 * os, gate_softcap, up_softcap));
        }
        if (groupID + 24 < t_len) {
            inter_sorted[(int64_t)(t_start + groupID + 24) * I + r0] = __float2bfloat16(inkling_situ_act(a10_2 * os, a10_3 * os, gate_softcap, up_softcap));
            inter_sorted[(int64_t)(t_start + groupID + 24) * I + r1] = __float2bfloat16(inkling_situ_act(a11_2 * os, a11_3 * os, gate_softcap, up_softcap));
        }
    }
}

template <int MODE, int USE_WLUT>
__global__ __launch_bounds__(256, 2)
void moe_w2_hmma_v7_kernel(
    const __nv_bfloat16 * __restrict__ inter_sorted,
    const uint8_t * __restrict__ w2_q,
    const uint8_t * __restrict__ w2_s,
    const float * __restrict__ w2_outer,
    const float * __restrict__ topk_weights,
    const int32_t * __restrict__ sorted_slots,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    const int32_t * __restrict__ d_num_tiles,
    float * __restrict__ out_f32,
    int topk, int H, int I
) {
    const int t_idx = blockIdx.y;
    if (t_idx >= d_num_tiles[0]) return;

    const int e       = tile_expert[t_idx];
    const int t_start = tile_start[t_idx];
    const int t_len   = tile_len[t_idx];
    const int has_m1  = (t_len > 16);
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid_in_g = lane & 3;
    const int cta_n0  = blockIdx.x * 128;
    const int n_base  = cta_n0 + warp_id * 16;
    if (cta_n0 >= H) return;

    constexpr int BK = 128;
    constexpr int BLK_BYTES = (MODE == 0) ? 8 : ((MODE == 1) ? 6 : 4);
    constexpr int BK_BYTES = (BK / 16) * BLK_BYTES;
    constexpr int BK_STRIDE = (MODE == 2) ? 48 : 80;
    constexpr int N_U4_PER_ROW = BK_BYTES / 16;
    constexpr int S_BYTES = BK / 16;

    __shared__ uint16_t smem_a[2][32][72];
    __shared__ __align__(16) uint8_t smem_b[2][128][BK_STRIDE];
    __shared__ __align__(16) uint8_t smem_s[2][128][8];
    __shared__ int32_t  smem_tok[32];
    __shared__ float    smem_wt[32];
    __shared__ float    smem_fp8[128];
    __shared__ uint32_t smem_wlut[USE_WLUT ? 64 : 1];

    if (threadIdx.x < 128) smem_fp8[threadIdx.x] = fp8_e4m3_to_f32_fast((uint8_t)threadIdx.x);
    if constexpr (USE_WLUT) {
        if (threadIdx.x < 64) {
            smem_wlut[threadIdx.x] = q3_to_bf16_u16(threadIdx.x & 7u) | (q3_to_bf16_u16(threadIdx.x >> 3) << 16);
        }
    }
    if (threadIdx.x < 32) {
        if (threadIdx.x < t_len) {
            int slot = sorted_slots[t_start + threadIdx.x];
            smem_tok[threadIdx.x] = slot / topk;
            smem_wt[threadIdx.x]  = topk_weights[slot] * w2_outer[e];
        } else {
            smem_tok[threadIdx.x] = -1;
            smem_wt[threadIdx.x]  = 0.0f;
        }
    }
    __syncthreads();

    uint32_t reg_lut = 0u;
    if constexpr (!USE_WLUT) {
        if constexpr (MODE == 0)      reg_lut = fp4_to_bf16_u16(lane & 15u);
        else if constexpr (MODE == 1) reg_lut = q3_to_bf16_u16(lane & 7u);
        else                          reg_lut = q2_to_bf16_u16(lane & 3u);
    }

    float a00_0 = 0.f, a00_1 = 0.f, a00_2 = 0.f, a00_3 = 0.f;
    float a01_0 = 0.f, a01_1 = 0.f, a01_2 = 0.f, a01_3 = 0.f;
    float a10_0 = 0.f, a10_1 = 0.f, a10_2 = 0.f, a10_3 = 0.f;
    float a11_0 = 0.f, a11_1 = 0.f, a11_2 = 0.f, a11_3 = 0.f;

    const int n_blk = I >> 4;
    const int n_bk  = I / BK;
    const int row_bytes_q = n_blk * BLK_BYTES;
    const int64_t exp_q_base = (int64_t)e * H * row_bytes_q;
    const int64_t exp_s_base = (int64_t)e * H * n_blk;

    const int loc_b0 = warp_id * 16 + groupID;
    const int loc_b1 = loc_b0 + 8;
    const int loc_c0_0 = warp_id * 16 + tid_in_g * 2;
    const int loc_c0_1 = loc_c0_0 + 1;
    const int loc_c1_0 = loc_c0_0 + 8;
    const int loc_c1_1 = loc_c1_0 + 1;
    const int row_c0_0 = n_base + tid_in_g * 2;
    const int row_c0_1 = row_c0_0 + 1;
    const int row_c1_0 = row_c0_0 + 8;
    const int row_c1_1 = row_c1_0 + 1;
    const int a_load_limit = has_m1 ? 256 : 128;

    auto issue_bs = [&](int kb, int stage) {
        constexpr int TOTAL_U4 = 128 * N_U4_PER_ROW;
        #pragma unroll
        for (int idx = threadIdx.x; idx < TOTAL_U4; idx += 256) {
            int r_loc = idx / N_U4_PER_ROW;
            int u_idx = idx - r_loc * N_U4_PER_ROW;
            const uint8_t * g_src = w2_q + exp_q_base + (int64_t)(cta_n0 + r_loc) * row_bytes_q + kb * BK_BYTES + (u_idx << 4);
            cp_async_16(&smem_b[stage][r_loc][u_idx << 4], g_src);
        }
        if (threadIdx.x < 128) {
            const uint8_t * gs = w2_s + exp_s_base + (int64_t)(cta_n0 + threadIdx.x) * n_blk + kb * S_BYTES;
            cp_async_ca_8(&smem_s[stage][threadIdx.x][0], gs);
        }
        cp_async_commit();
    };

    issue_bs(0, 0);

    for (int kb = 0; kb < n_bk; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < n_bk) {
            issue_bs(kb + 1, nxt);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k64_global = kb * 2 + sub;
            const int a_buf = sub;
            if (threadIdx.x < a_load_limit) {
                int m = threadIdx.x >> 3;
                int k8 = threadIdx.x & 7;
                reinterpret_cast<uint4 *>(smem_a[a_buf][m])[k8] = (m < t_len)
                    ? reinterpret_cast<const uint4 *>(inter_sorted + (int64_t)(t_start + m) * I + (k64_global << 6))[k8]
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const uint32_t s00_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_c0_0])[sub];
            const uint32_t s01_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_c0_1])[sub];
            const uint32_t s10_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_c1_0])[sub];
            const uint32_t s11_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_c1_1])[sub];

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_off = ks << 4;
                const int b_off = (sub * 4 + ks) * BLK_BYTES;
                uint32_t b0_0, b0_1, b1_0, b1_1;
                unpack_b_v7<MODE, USE_WLUT>(smem_b[cur][loc_b0] + b_off, tid_in_g, reg_lut, smem_wlut, b0_0, b0_1);
                unpack_b_v7<MODE, USE_WLUT>(smem_b[cur][loc_b1] + b_off, tid_in_g, reg_lut, smem_wlut, b1_0, b1_1);

                const float sc0_0 = smem_fp8[(s00_4 >> (ks << 3)) & 0x7Fu];
                const float sc0_1 = smem_fp8[(s01_4 >> (ks << 3)) & 0x7Fu];
                const float sc1_0 = smem_fp8[(s10_4 >> (ks << 3)) & 0x7Fu];
                const float sc1_1 = smem_fp8[(s11_4 >> (ks << 3)) & 0x7Fu];

                {
                    uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][groupID][k_off + tid_in_g * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][groupID + 8][k_off + tid_in_g * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][groupID][k_off + tid_in_g * 2 + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][groupID + 8][k_off + tid_in_g * 2 + 8]);

                    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b0_1);
                    a00_0 = fmaf(d0, sc0_0, a00_0); a00_1 = fmaf(d1, sc0_1, a00_1);
                    a00_2 = fmaf(d2, sc0_0, a00_2); a00_3 = fmaf(d3, sc0_1, a00_3);

                    float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
                    mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b1_0, b1_1);
                    a01_0 = fmaf(e0, sc1_0, a01_0); a01_1 = fmaf(e1, sc1_1, a01_1);
                    a01_2 = fmaf(e2, sc1_0, a01_2); a01_3 = fmaf(e3, sc1_1, a01_3);
                }
                if (has_m1) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][16 + groupID][k_off + tid_in_g * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][24 + groupID][k_off + tid_in_g * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][16 + groupID][k_off + tid_in_g * 2 + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][24 + groupID][k_off + tid_in_g * 2 + 8]);

                    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b0_1);
                    a10_0 = fmaf(d0, sc0_0, a10_0); a10_1 = fmaf(d1, sc0_1, a10_1);
                    a10_2 = fmaf(d2, sc0_0, a10_2); a10_3 = fmaf(d3, sc0_1, a10_3);

                    float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
                    mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b1_0, b1_1);
                    a11_0 = fmaf(e0, sc1_0, a11_0); a11_1 = fmaf(e1, sc1_1, a11_1);
                    a11_2 = fmaf(e2, sc1_0, a11_2); a11_3 = fmaf(e3, sc1_1, a11_3);
                }
            }
            if (sub == 1) {
                __syncthreads();
            }
        }
    }

    auto flush_row = [&](int m_local, float v00, float v01, float v10, float v11) {
        if (m_local < t_len) {
            int tok = smem_tok[m_local];
            float wt = smem_wt[m_local];
            float * dst = out_f32 + (int64_t)tok * H;
            atomicAdd(&dst[row_c0_0], v00 * wt);
            atomicAdd(&dst[row_c0_1], v01 * wt);
            atomicAdd(&dst[row_c1_0], v10 * wt);
            atomicAdd(&dst[row_c1_1], v11 * wt);
        }
    };
    flush_row(groupID,      a00_0, a00_1, a01_0, a01_1);
    flush_row(groupID + 8,  a00_2, a00_3, a01_2, a01_3);
    if (has_m1) {
        flush_row(groupID + 16, a10_0, a10_1, a11_0, a11_1);
        flush_row(groupID + 24, a10_2, a10_3, a11_2, a11_3);
    }
}


// ============================================================================
// v8 NVFP4 Prefill (prmt.b32 FP4->FP16 + pre-MMA half2 scale + f32.f16.f16.f32!)
// Eliminates all 8x __shfl_sync and 16x per-k16 scalar fmaf -> ~1.8-2.0x faster, ~77 regs!
// ============================================================================
__device__ __forceinline__ void mma_m16n8k16_f16_f32_v8(
    float & c0, float & c1, float & c2, float & c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    // Native BF16 inputs (full +-3.4e38 range, zero FP16 overflow!) + FP32 accum
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint4 bf16x8_to_fp16x8_v8(uint4 v) {
    return v; // Keep A in native BF16!
}

__device__ __forceinline__ uint32_t half2_to_bf16x2_u32_v8(__half2 h) {
    float2 f = __half22float2(h);
    __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t *>(&b);
}

__global__ __launch_bounds__(256, 2)
void moe_w13_hmma_v8_bm32_kernel(
    const __nv_bfloat16 * __restrict__ x,
    const uint8_t * __restrict__ w13_q,
    const uint8_t * __restrict__ w13_s,
    const float * __restrict__ w13_outer,
    const int32_t * __restrict__ sorted_slots,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    const int32_t * __restrict__ d_num_tiles,
    __nv_bfloat16 * __restrict__ inter_sorted,
    int topk, int H, int I,
    float gate_softcap, float up_softcap
) {
    const int t_idx = blockIdx.y;
    if (t_idx >= d_num_tiles[0]) return;
    const int e       = tile_expert[t_idx];
    const int t_start = tile_start[t_idx];
    const int t_len   = tile_len[t_idx];
    const int has_m1  = (t_len > 16);
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid_in_g = lane & 3;
    const int cta_n0  = blockIdx.x * 128;
    const int n_base  = cta_n0 + warp_id * 16;
    if (cta_n0 >= 2 * I) return;

    constexpr int BK = 128;
    constexpr int BK_BYTES = 64;
    constexpr int BK_STRIDE = 80;
    constexpr int S_BYTES = 8;

    __shared__ uint16_t smem_a[2][32][72];
    __shared__ __align__(16) uint8_t smem_b[2][128][BK_STRIDE];
    __shared__ __align__(16) uint8_t smem_s[2][128][8];
    __shared__ int32_t smem_tok[32];
    __shared__ __half  smem_fp8_h[128];

    if (threadIdx.x < 128) smem_fp8_h[threadIdx.x] = __float2half_rn(fp8_e4m3_to_f32_fast((uint8_t)threadIdx.x));
    if (threadIdx.x < 32) {
        smem_tok[threadIdx.x] = (threadIdx.x < t_len) ? (sorted_slots[t_start + threadIdx.x] / topk) : -1;
    }
    __syncthreads();

    float a00_0=0.f, a00_1=0.f, a00_2=0.f, a00_3=0.f;
    float a01_0=0.f, a01_1=0.f, a01_2=0.f, a01_3=0.f;
    float a10_0=0.f, a10_1=0.f, a10_2=0.f, a10_3=0.f;
    float a11_0=0.f, a11_1=0.f, a11_2=0.f, a11_3=0.f;

    const int n_blk = H >> 4;
    const int n_bk  = H / BK;
    const int row_bytes_q = n_blk * 8;
    const int64_t exp_q_base = (int64_t)e * (2 * I) * row_bytes_q;
    const int64_t exp_s_base = (int64_t)e * (2 * I) * n_blk;

    const int loc_b0 = warp_id * 16 + groupID;
    const int loc_b1 = loc_b0 + 8;
    const int a_load_limit = has_m1 ? 256 : 128;

    auto issue_bs = [&](int kb, int stage) {
        #pragma unroll
        for (int idx = threadIdx.x; idx < 128 * 4; idx += 256) {
            int r_loc = idx >> 2;
            int u_idx = idx & 3;
            cp_async_16(&smem_b[stage][r_loc][u_idx << 4],
                        w13_q + exp_q_base + (int64_t)(cta_n0 + r_loc) * row_bytes_q + kb * BK_BYTES + (u_idx << 4));
        }
        if (threadIdx.x < 128) {
            cp_async_ca_8(&smem_s[stage][threadIdx.x][0],
                          w13_s + exp_s_base + (int64_t)(cta_n0 + threadIdx.x) * n_blk + kb * S_BYTES);
        }
        cp_async_commit();
    };

    issue_bs(0, 0);

    for (int kb = 0; kb < n_bk; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < n_bk) {
            issue_bs(kb + 1, nxt);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k64_global = kb * 2 + sub;
            const int a_buf = sub;
            if (threadIdx.x < a_load_limit) {
                int m = threadIdx.x >> 3;
                int k8 = threadIdx.x & 7;
                int tok = smem_tok[m];
                uint4 raw = (tok >= 0)
                    ? reinterpret_cast<const uint4 *>(x + (int64_t)tok * H + (k64_global << 6))[k8]
                    : make_uint4(0u, 0u, 0u, 0u);
                reinterpret_cast<uint4 *>(smem_a[a_buf][m])[k8] = bf16x8_to_fp16x8_v8(raw);
            }
            __syncthreads();

            const uint32_t s_b0_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_b0])[sub];
            const uint32_t s_b1_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_b1])[sub];

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_off = ks << 4;
                const int b_off = (sub * 4 + ks) * 8;
                const uint8_t * p0 = smem_b[cur][loc_b0] + b_off;
                const uint8_t * p1 = smem_b[cur][loc_b1] + b_off;
                __half2 sc0 = __half2half2(smem_fp8_h[(s_b0_4 >> (ks << 3)) & 0x7Fu]);
                __half2 sc1 = __half2half2(smem_fp8_h[(s_b1_4 >> (ks << 3)) & 0x7Fu]);

                __half2 h00 = __hmul2(fp4_byte_to_half2_prmt(p0[tid_in_g]),     sc0);
                __half2 h01 = __hmul2(fp4_byte_to_half2_prmt(p0[tid_in_g + 4]), sc0);
                __half2 h10 = __hmul2(fp4_byte_to_half2_prmt(p1[tid_in_g]),     sc1);
                __half2 h11 = __hmul2(fp4_byte_to_half2_prmt(p1[tid_in_g + 4]), sc1);
                uint32_t b0_0 = half2_to_bf16x2_u32_v8(h00);
                uint32_t b0_1 = half2_to_bf16x2_u32_v8(h01);
                uint32_t b1_0 = half2_to_bf16x2_u32_v8(h10);
                uint32_t b1_1 = half2_to_bf16x2_u32_v8(h11);

                {
                    uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][groupID][k_off + tid_in_g * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][groupID + 8][k_off + tid_in_g * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][groupID][k_off + tid_in_g * 2 + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][groupID + 8][k_off + tid_in_g * 2 + 8]);
                    mma_m16n8k16_f16_f32_v8(a00_0, a00_1, a00_2, a00_3, a0, a1, a2, a3, b0_0, b0_1);
                    mma_m16n8k16_f16_f32_v8(a01_0, a01_1, a01_2, a01_3, a0, a1, a2, a3, b1_0, b1_1);
                }
                if (has_m1) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][16 + groupID][k_off + tid_in_g * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][24 + groupID][k_off + tid_in_g * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][16 + groupID][k_off + tid_in_g * 2 + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][24 + groupID][k_off + tid_in_g * 2 + 8]);
                    mma_m16n8k16_f16_f32_v8(a10_0, a10_1, a10_2, a10_3, a0, a1, a2, a3, b0_0, b0_1);
                    mma_m16n8k16_f16_f32_v8(a11_0, a11_1, a11_2, a11_3, a0, a1, a2, a3, b1_0, b1_1);
                }
            }
            if (sub == 1) __syncthreads();
        }
    }

    const float os = w13_outer[e];
    const int r0 = (n_base >> 1) + tid_in_g;
    const int r1 = r0 + 4;
    if (groupID < t_len) {
        inter_sorted[(int64_t)(t_start + groupID) * I + r0] = __float2bfloat16(inkling_situ_act(a00_0 * os, a00_1 * os, gate_softcap, up_softcap));
        inter_sorted[(int64_t)(t_start + groupID) * I + r1] = __float2bfloat16(inkling_situ_act(a01_0 * os, a01_1 * os, gate_softcap, up_softcap));
    }
    if (groupID + 8 < t_len) {
        inter_sorted[(int64_t)(t_start + groupID + 8) * I + r0] = __float2bfloat16(inkling_situ_act(a00_2 * os, a00_3 * os, gate_softcap, up_softcap));
        inter_sorted[(int64_t)(t_start + groupID + 8) * I + r1] = __float2bfloat16(inkling_situ_act(a01_2 * os, a01_3 * os, gate_softcap, up_softcap));
    }
    if (has_m1) {
        if (groupID + 16 < t_len) {
            inter_sorted[(int64_t)(t_start + groupID + 16) * I + r0] = __float2bfloat16(inkling_situ_act(a10_0 * os, a10_1 * os, gate_softcap, up_softcap));
            inter_sorted[(int64_t)(t_start + groupID + 16) * I + r1] = __float2bfloat16(inkling_situ_act(a11_0 * os, a11_1 * os, gate_softcap, up_softcap));
        }
        if (groupID + 24 < t_len) {
            inter_sorted[(int64_t)(t_start + groupID + 24) * I + r0] = __float2bfloat16(inkling_situ_act(a10_2 * os, a10_3 * os, gate_softcap, up_softcap));
            inter_sorted[(int64_t)(t_start + groupID + 24) * I + r1] = __float2bfloat16(inkling_situ_act(a11_2 * os, a11_3 * os, gate_softcap, up_softcap));
        }
    }
}

__global__ __launch_bounds__(256, 2)
void moe_w2_hmma_v8_bm32_kernel(
    const __nv_bfloat16 * __restrict__ inter_sorted,
    const uint8_t * __restrict__ w2_q,
    const uint8_t * __restrict__ w2_s,
    const float * __restrict__ w2_outer,
    const float * __restrict__ topk_weights,
    const int32_t * __restrict__ sorted_slots,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    const int32_t * __restrict__ d_num_tiles,
    float * __restrict__ out_f32,
    int topk, int H, int I
) {
    const int t_idx = blockIdx.y;
    if (t_idx >= d_num_tiles[0]) return;
    const int e       = tile_expert[t_idx];
    const int t_start = tile_start[t_idx];
    const int t_len   = tile_len[t_idx];
    const int has_m1  = (t_len > 16);
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid_in_g = lane & 3;
    const int cta_n0  = blockIdx.x * 128;
    const int n_base  = cta_n0 + warp_id * 16;
    if (cta_n0 >= H) return;

    constexpr int BK = 128;
    constexpr int BK_BYTES = 64;
    constexpr int BK_STRIDE = 80;
    constexpr int S_BYTES = 8;

    __shared__ uint16_t smem_a[2][32][72];
    __shared__ __align__(16) uint8_t smem_b[2][128][BK_STRIDE];
    __shared__ __align__(16) uint8_t smem_s[2][128][8];
    __shared__ int32_t smem_tok[32];
    __shared__ float   smem_wt[32];
    __shared__ __half  smem_fp8_h[128];

    if (threadIdx.x < 128) smem_fp8_h[threadIdx.x] = __float2half_rn(fp8_e4m3_to_f32_fast((uint8_t)threadIdx.x));
    if (threadIdx.x < 32) {
        if (threadIdx.x < t_len) {
            int slot = sorted_slots[t_start + threadIdx.x];
            smem_tok[threadIdx.x] = slot / topk;
            smem_wt[threadIdx.x]  = topk_weights[slot] * w2_outer[e];
        } else {
            smem_tok[threadIdx.x] = -1;
            smem_wt[threadIdx.x]  = 0.0f;
        }
    }
    __syncthreads();

    float a00_0=0.f, a00_1=0.f, a00_2=0.f, a00_3=0.f;
    float a01_0=0.f, a01_1=0.f, a01_2=0.f, a01_3=0.f;
    float a10_0=0.f, a10_1=0.f, a10_2=0.f, a10_3=0.f;
    float a11_0=0.f, a11_1=0.f, a11_2=0.f, a11_3=0.f;

    const int n_blk = I >> 4;
    const int n_bk  = I / BK;
    const int row_bytes_q = n_blk * 8;
    const int64_t exp_q_base = (int64_t)e * H * row_bytes_q;
    const int64_t exp_s_base = (int64_t)e * H * n_blk;

    const int loc_b0 = warp_id * 16 + groupID;
    const int loc_b1 = loc_b0 + 8;
    const int row_c0_0 = n_base + tid_in_g * 2;
    const int row_c0_1 = row_c0_0 + 1;
    const int row_c1_0 = row_c0_0 + 8;
    const int row_c1_1 = row_c1_0 + 1;
    const int a_load_limit = has_m1 ? 256 : 128;

    auto issue_bs = [&](int kb, int stage) {
        #pragma unroll
        for (int idx = threadIdx.x; idx < 128 * 4; idx += 256) {
            int r_loc = idx >> 2;
            int u_idx = idx & 3;
            cp_async_16(&smem_b[stage][r_loc][u_idx << 4],
                        w2_q + exp_q_base + (int64_t)(cta_n0 + r_loc) * row_bytes_q + kb * BK_BYTES + (u_idx << 4));
        }
        if (threadIdx.x < 128) {
            cp_async_ca_8(&smem_s[stage][threadIdx.x][0],
                          w2_s + exp_s_base + (int64_t)(cta_n0 + threadIdx.x) * n_blk + kb * S_BYTES);
        }
        cp_async_commit();
    };

    issue_bs(0, 0);

    for (int kb = 0; kb < n_bk; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < n_bk) {
            issue_bs(kb + 1, nxt);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k64_global = kb * 2 + sub;
            const int a_buf = sub;
            if (threadIdx.x < a_load_limit) {
                int m = threadIdx.x >> 3;
                int k8 = threadIdx.x & 7;
                uint4 raw = (m < t_len)
                    ? reinterpret_cast<const uint4 *>(inter_sorted + (int64_t)(t_start + m) * I + (k64_global << 6))[k8]
                    : make_uint4(0u, 0u, 0u, 0u);
                reinterpret_cast<uint4 *>(smem_a[a_buf][m])[k8] = bf16x8_to_fp16x8_v8(raw);
            }
            __syncthreads();

            const uint32_t s_b0_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_b0])[sub];
            const uint32_t s_b1_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_b1])[sub];

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_off = ks << 4;
                const int b_off = (sub * 4 + ks) * 8;
                const uint8_t * p0 = smem_b[cur][loc_b0] + b_off;
                const uint8_t * p1 = smem_b[cur][loc_b1] + b_off;
                __half2 sc0 = __half2half2(smem_fp8_h[(s_b0_4 >> (ks << 3)) & 0x7Fu]);
                __half2 sc1 = __half2half2(smem_fp8_h[(s_b1_4 >> (ks << 3)) & 0x7Fu]);

                __half2 h00 = __hmul2(fp4_byte_to_half2_prmt(p0[tid_in_g]),     sc0);
                __half2 h01 = __hmul2(fp4_byte_to_half2_prmt(p0[tid_in_g + 4]), sc0);
                __half2 h10 = __hmul2(fp4_byte_to_half2_prmt(p1[tid_in_g]),     sc1);
                __half2 h11 = __hmul2(fp4_byte_to_half2_prmt(p1[tid_in_g + 4]), sc1);
                uint32_t b0_0 = half2_to_bf16x2_u32_v8(h00);
                uint32_t b0_1 = half2_to_bf16x2_u32_v8(h01);
                uint32_t b1_0 = half2_to_bf16x2_u32_v8(h10);
                uint32_t b1_1 = half2_to_bf16x2_u32_v8(h11);

                {
                    uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][groupID][k_off + tid_in_g * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][groupID + 8][k_off + tid_in_g * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][groupID][k_off + tid_in_g * 2 + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][groupID + 8][k_off + tid_in_g * 2 + 8]);
                    mma_m16n8k16_f16_f32_v8(a00_0, a00_1, a00_2, a00_3, a0, a1, a2, a3, b0_0, b0_1);
                    mma_m16n8k16_f16_f32_v8(a01_0, a01_1, a01_2, a01_3, a0, a1, a2, a3, b1_0, b1_1);
                }
                if (has_m1) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][16 + groupID][k_off + tid_in_g * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][24 + groupID][k_off + tid_in_g * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][16 + groupID][k_off + tid_in_g * 2 + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[a_buf][24 + groupID][k_off + tid_in_g * 2 + 8]);
                    mma_m16n8k16_f16_f32_v8(a10_0, a10_1, a10_2, a10_3, a0, a1, a2, a3, b0_0, b0_1);
                    mma_m16n8k16_f16_f32_v8(a11_0, a11_1, a11_2, a11_3, a0, a1, a2, a3, b1_0, b1_1);
                }
            }
            if (sub == 1) __syncthreads();
        }
    }

    auto flush_row = [&](int m_local, float v00, float v01, float v10, float v11) {
        if (m_local < t_len) {
            int tok = smem_tok[m_local];
            float wt = smem_wt[m_local];
            float * dst = out_f32 + (int64_t)tok * H;
            atomicAdd(&dst[row_c0_0], v00 * wt);
            atomicAdd(&dst[row_c0_1], v01 * wt);
            atomicAdd(&dst[row_c1_0], v10 * wt);
            atomicAdd(&dst[row_c1_1], v11 * wt);
        }
    };
    flush_row(groupID,      a00_0, a00_1, a01_0, a01_1);
    flush_row(groupID + 8,  a00_2, a00_3, a01_2, a01_3);
    if (has_m1) {
        flush_row(groupID + 16, a10_0, a10_1, a11_0, a11_1);
        flush_row(groupID + 24, a10_2, a10_3, a11_2, a11_3);
    }
}

__global__ __launch_bounds__(256, 2)
void moe_w13_hmma_v8_bm64_kernel(
    const __nv_bfloat16 * __restrict__ x,
    const uint8_t * __restrict__ w13_q,
    const uint8_t * __restrict__ w13_s,
    const float * __restrict__ w13_outer,
    const int32_t * __restrict__ sorted_slots,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    const int32_t * __restrict__ d_num_tiles,
    __nv_bfloat16 * __restrict__ inter_sorted,
    int topk, int H, int I,
    float gate_softcap, float up_softcap
) {
    const int t_idx = blockIdx.y;
    if (t_idx >= d_num_tiles[0]) return;
    const int e       = tile_expert[t_idx];
    const int t_start = tile_start[t_idx];
    const int t_len   = tile_len[t_idx];
    const int n_mtiles = (t_len + 15) >> 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid_in_g = lane & 3;
    const int cta_n0  = blockIdx.x * 128;
    const int n_base  = cta_n0 + warp_id * 16;
    if (cta_n0 >= 2 * I) return;

    constexpr int BK = 128;
    constexpr int BK_BYTES = 64;
    constexpr int BK_STRIDE = 80;
    constexpr int S_BYTES = 8;

    __shared__ uint16_t smem_a[64][72];
    __shared__ __align__(16) uint8_t smem_b[2][128][BK_STRIDE];
    __shared__ __align__(16) uint8_t smem_s[2][128][8];
    __shared__ int32_t smem_tok[64];
    __shared__ __half  smem_fp8_h[128];

    if (threadIdx.x < 128) smem_fp8_h[threadIdx.x] = __float2half_rn(fp8_e4m3_to_f32_fast((uint8_t)threadIdx.x));
    if (threadIdx.x < 64) {
        smem_tok[threadIdx.x] = (threadIdx.x < t_len) ? (sorted_slots[t_start + threadIdx.x] / topk) : -1;
    }
    __syncthreads();

    float acc0[4][4] = {};
    float acc1[4][4] = {};

    const int n_blk = H >> 4;
    const int n_bk  = H / BK;
    const int row_bytes_q = n_blk * 8;
    const int64_t exp_q_base = (int64_t)e * (2 * I) * row_bytes_q;
    const int64_t exp_s_base = (int64_t)e * (2 * I) * n_blk;

    const int loc_b0 = warp_id * 16 + groupID;
    const int loc_b1 = loc_b0 + 8;

    auto issue_bs = [&](int kb, int stage) {
        #pragma unroll
        for (int idx = threadIdx.x; idx < 128 * 4; idx += 256) {
            int r_loc = idx >> 2;
            int u_idx = idx & 3;
            cp_async_16(&smem_b[stage][r_loc][u_idx << 4],
                        w13_q + exp_q_base + (int64_t)(cta_n0 + r_loc) * row_bytes_q + kb * BK_BYTES + (u_idx << 4));
        }
        if (threadIdx.x < 128) {
            cp_async_ca_8(&smem_s[stage][threadIdx.x][0],
                          w13_s + exp_s_base + (int64_t)(cta_n0 + threadIdx.x) * n_blk + kb * S_BYTES);
        }
        cp_async_commit();
    };

    issue_bs(0, 0);

    for (int kb = 0; kb < n_bk; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < n_bk) {
            issue_bs(kb + 1, nxt);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k64_global = kb * 2 + sub;
            const int total_u4 = n_mtiles * 128;
            for (int idx = threadIdx.x; idx < total_u4; idx += 256) {
                int m = idx >> 3;
                int k8 = idx & 7;
                int tok = smem_tok[m];
                uint4 raw = (tok >= 0)
                    ? reinterpret_cast<const uint4 *>(x + (int64_t)tok * H + (k64_global << 6))[k8]
                    : make_uint4(0u, 0u, 0u, 0u);
                reinterpret_cast<uint4 *>(smem_a[m])[k8] = bf16x8_to_fp16x8_v8(raw);
            }
            __syncthreads();

            const uint32_t s_b0_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_b0])[sub];
            const uint32_t s_b1_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_b1])[sub];

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_off = ks << 4;
                const int b_off = (sub * 4 + ks) * 8;
                const uint8_t * p0 = smem_b[cur][loc_b0] + b_off;
                const uint8_t * p1 = smem_b[cur][loc_b1] + b_off;
                __half2 sc0 = __half2half2(smem_fp8_h[(s_b0_4 >> (ks << 3)) & 0x7Fu]);
                __half2 sc1 = __half2half2(smem_fp8_h[(s_b1_4 >> (ks << 3)) & 0x7Fu]);

                __half2 h00 = __hmul2(fp4_byte_to_half2_prmt(p0[tid_in_g]),     sc0);
                __half2 h01 = __hmul2(fp4_byte_to_half2_prmt(p0[tid_in_g + 4]), sc0);
                __half2 h10 = __hmul2(fp4_byte_to_half2_prmt(p1[tid_in_g]),     sc1);
                __half2 h11 = __hmul2(fp4_byte_to_half2_prmt(p1[tid_in_g + 4]), sc1);
                uint32_t b0_0 = half2_to_bf16x2_u32_v8(h00);
                uint32_t b0_1 = half2_to_bf16x2_u32_v8(h01);
                uint32_t b1_0 = half2_to_bf16x2_u32_v8(h10);
                uint32_t b1_1 = half2_to_bf16x2_u32_v8(h11);

                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (mt < n_mtiles) {
                        int mr = mt * 16 + groupID;
                        uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[mr][k_off + tid_in_g * 2]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[mr + 8][k_off + tid_in_g * 2]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[mr][k_off + tid_in_g * 2 + 8]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[mr + 8][k_off + tid_in_g * 2 + 8]);
                        mma_m16n8k16_f16_f32_v8(acc0[mt][0], acc0[mt][1], acc0[mt][2], acc0[mt][3], a0, a1, a2, a3, b0_0, b0_1);
                        mma_m16n8k16_f16_f32_v8(acc1[mt][0], acc1[mt][1], acc1[mt][2], acc1[mt][3], a0, a1, a2, a3, b1_0, b1_1);
                    }
                }
            }
            __syncthreads();
        }
    }

    const float os = w13_outer[e];
    const int r0 = (n_base >> 1) + tid_in_g;
    const int r1 = r0 + 4;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (mt < n_mtiles) {
            int m0 = mt * 16 + groupID;
            if (m0 < t_len) {
                inter_sorted[(int64_t)(t_start + m0) * I + r0] = __float2bfloat16(inkling_situ_act(acc0[mt][0] * os, acc0[mt][1] * os, gate_softcap, up_softcap));
                inter_sorted[(int64_t)(t_start + m0) * I + r1] = __float2bfloat16(inkling_situ_act(acc1[mt][0] * os, acc1[mt][1] * os, gate_softcap, up_softcap));
            }
            if (m0 + 8 < t_len) {
                inter_sorted[(int64_t)(t_start + m0 + 8) * I + r0] = __float2bfloat16(inkling_situ_act(acc0[mt][2] * os, acc0[mt][3] * os, gate_softcap, up_softcap));
                inter_sorted[(int64_t)(t_start + m0 + 8) * I + r1] = __float2bfloat16(inkling_situ_act(acc1[mt][2] * os, acc1[mt][3] * os, gate_softcap, up_softcap));
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void moe_w2_hmma_v8_bm64_kernel(
    const __nv_bfloat16 * __restrict__ inter_sorted,
    const uint8_t * __restrict__ w2_q,
    const uint8_t * __restrict__ w2_s,
    const float * __restrict__ w2_outer,
    const float * __restrict__ topk_weights,
    const int32_t * __restrict__ sorted_slots,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    const int32_t * __restrict__ d_num_tiles,
    float * __restrict__ out_f32,
    int topk, int H, int I
) {
    const int t_idx = blockIdx.y;
    if (t_idx >= d_num_tiles[0]) return;
    const int e       = tile_expert[t_idx];
    const int t_start = tile_start[t_idx];
    const int t_len   = tile_len[t_idx];
    const int n_mtiles = (t_len + 15) >> 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid_in_g = lane & 3;
    const int cta_n0  = blockIdx.x * 128;
    const int n_base  = cta_n0 + warp_id * 16;
    if (cta_n0 >= H) return;

    constexpr int BK = 128;
    constexpr int BK_BYTES = 64;
    constexpr int BK_STRIDE = 80;
    constexpr int S_BYTES = 8;

    __shared__ uint16_t smem_a[64][72];
    __shared__ __align__(16) uint8_t smem_b[2][128][BK_STRIDE];
    __shared__ __align__(16) uint8_t smem_s[2][128][8];
    __shared__ int32_t smem_tok[64];
    __shared__ float   smem_wt[64];
    __shared__ __half  smem_fp8_h[128];

    if (threadIdx.x < 128) smem_fp8_h[threadIdx.x] = __float2half_rn(fp8_e4m3_to_f32_fast((uint8_t)threadIdx.x));
    if (threadIdx.x < 64) {
        if (threadIdx.x < t_len) {
            int slot = sorted_slots[t_start + threadIdx.x];
            smem_tok[threadIdx.x] = slot / topk;
            smem_wt[threadIdx.x]  = topk_weights[slot] * w2_outer[e];
        } else {
            smem_tok[threadIdx.x] = -1;
            smem_wt[threadIdx.x]  = 0.0f;
        }
    }
    __syncthreads();

    float acc0[4][4] = {};
    float acc1[4][4] = {};

    const int n_blk = I >> 4;
    const int n_bk  = I / BK;
    const int row_bytes_q = n_blk * 8;
    const int64_t exp_q_base = (int64_t)e * H * row_bytes_q;
    const int64_t exp_s_base = (int64_t)e * H * n_blk;

    const int loc_b0 = warp_id * 16 + groupID;
    const int loc_b1 = loc_b0 + 8;
    const int row_c0_0 = n_base + tid_in_g * 2;
    const int row_c0_1 = row_c0_0 + 1;
    const int row_c1_0 = row_c0_0 + 8;
    const int row_c1_1 = row_c1_0 + 1;

    auto issue_bs = [&](int kb, int stage) {
        #pragma unroll
        for (int idx = threadIdx.x; idx < 128 * 4; idx += 256) {
            int r_loc = idx >> 2;
            int u_idx = idx & 3;
            cp_async_16(&smem_b[stage][r_loc][u_idx << 4],
                        w2_q + exp_q_base + (int64_t)(cta_n0 + r_loc) * row_bytes_q + kb * BK_BYTES + (u_idx << 4));
        }
        if (threadIdx.x < 128) {
            cp_async_ca_8(&smem_s[stage][threadIdx.x][0],
                          w2_s + exp_s_base + (int64_t)(cta_n0 + threadIdx.x) * n_blk + kb * S_BYTES);
        }
        cp_async_commit();
    };

    issue_bs(0, 0);

    for (int kb = 0; kb < n_bk; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < n_bk) {
            issue_bs(kb + 1, nxt);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k64_global = kb * 2 + sub;
            const int total_u4 = n_mtiles * 128;
            for (int idx = threadIdx.x; idx < total_u4; idx += 256) {
                int m = idx >> 3;
                int k8 = idx & 7;
                uint4 raw = (m < t_len)
                    ? reinterpret_cast<const uint4 *>(inter_sorted + (int64_t)(t_start + m) * I + (k64_global << 6))[k8]
                    : make_uint4(0u, 0u, 0u, 0u);
                reinterpret_cast<uint4 *>(smem_a[m])[k8] = bf16x8_to_fp16x8_v8(raw);
            }
            __syncthreads();

            const uint32_t s_b0_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_b0])[sub];
            const uint32_t s_b1_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_b1])[sub];

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_off = ks << 4;
                const int b_off = (sub * 4 + ks) * 8;
                const uint8_t * p0 = smem_b[cur][loc_b0] + b_off;
                const uint8_t * p1 = smem_b[cur][loc_b1] + b_off;
                __half2 sc0 = __half2half2(smem_fp8_h[(s_b0_4 >> (ks << 3)) & 0x7Fu]);
                __half2 sc1 = __half2half2(smem_fp8_h[(s_b1_4 >> (ks << 3)) & 0x7Fu]);

                __half2 h00 = __hmul2(fp4_byte_to_half2_prmt(p0[tid_in_g]),     sc0);
                __half2 h01 = __hmul2(fp4_byte_to_half2_prmt(p0[tid_in_g + 4]), sc0);
                __half2 h10 = __hmul2(fp4_byte_to_half2_prmt(p1[tid_in_g]),     sc1);
                __half2 h11 = __hmul2(fp4_byte_to_half2_prmt(p1[tid_in_g + 4]), sc1);
                uint32_t b0_0 = half2_to_bf16x2_u32_v8(h00);
                uint32_t b0_1 = half2_to_bf16x2_u32_v8(h01);
                uint32_t b1_0 = half2_to_bf16x2_u32_v8(h10);
                uint32_t b1_1 = half2_to_bf16x2_u32_v8(h11);

                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (mt < n_mtiles) {
                        int mr = mt * 16 + groupID;
                        uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[mr][k_off + tid_in_g * 2]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[mr + 8][k_off + tid_in_g * 2]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[mr][k_off + tid_in_g * 2 + 8]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[mr + 8][k_off + tid_in_g * 2 + 8]);
                        mma_m16n8k16_f16_f32_v8(acc0[mt][0], acc0[mt][1], acc0[mt][2], acc0[mt][3], a0, a1, a2, a3, b0_0, b0_1);
                        mma_m16n8k16_f16_f32_v8(acc1[mt][0], acc1[mt][1], acc1[mt][2], acc1[mt][3], a0, a1, a2, a3, b1_0, b1_1);
                    }
                }
            }
            __syncthreads();
        }
    }

    auto flush_row = [&](int m_local, float v00, float v01, float v10, float v11) {
        if (m_local < t_len) {
            int tok = smem_tok[m_local];
            float wt = smem_wt[m_local];
            float * dst = out_f32 + (int64_t)tok * H;
            atomicAdd(&dst[row_c0_0], v00 * wt);
            atomicAdd(&dst[row_c0_1], v01 * wt);
            atomicAdd(&dst[row_c1_0], v10 * wt);
            atomicAdd(&dst[row_c1_1], v11 * wt);
        }
    };
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (mt < n_mtiles) {
            int m0 = mt * 16 + groupID;
            flush_row(m0,     acc0[mt][0], acc0[mt][1], acc1[mt][0], acc1[mt][1]);
            flush_row(m0 + 8, acc0[mt][2], acc0[mt][3], acc1[mt][2], acc1[mt][3]);
        }
    }
}

// Register-only warp-shuffle unpack (ZERO SMEM LUT, ZERO bank conflicts!)
template <int MODE>
__device__ __forceinline__ void unpack_b_reg(
    const uint8_t * row_q_blk,
    int tid_in_g,
    uint32_t reg_lut,
    uint32_t & b_0, uint32_t & b_1
) {
    if constexpr (MODE == 0) {
        uint8_t byte0 = row_q_blk[tid_in_g];
        uint8_t byte1 = row_q_blk[tid_in_g + 4];
        uint32_t w00 = __shfl_sync(0xFFFFFFFFu, reg_lut, byte0 & 15u);
        uint32_t w01 = __shfl_sync(0xFFFFFFFFu, reg_lut, byte0 >> 4);
        uint32_t w10 = __shfl_sync(0xFFFFFFFFu, reg_lut, byte1 & 15u);
        uint32_t w11 = __shfl_sync(0xFFFFFFFFu, reg_lut, byte1 >> 4);
        b_0 = w00 | (w01 << 16);
        b_1 = w10 | (w11 << 16);
    } else if constexpr (MODE == 1) {
        const uint16_t * p16 = reinterpret_cast<const uint16_t *>(row_q_blk);
        uint64_t bits = (uint64_t)p16[0] | ((uint64_t)p16[1] << 16) | ((uint64_t)p16[2] << 32);
        int sh0 = tid_in_g * 6;
        uint32_t p0 = (uint32_t)(bits >> sh0);
        uint32_t p1 = (uint32_t)(bits >> (sh0 + 24));
        uint32_t w00 = __shfl_sync(0xFFFFFFFFu, reg_lut, p0 & 7u);
        uint32_t w01 = __shfl_sync(0xFFFFFFFFu, reg_lut, (p0 >> 3) & 7u);
        uint32_t w10 = __shfl_sync(0xFFFFFFFFu, reg_lut, p1 & 7u);
        uint32_t w11 = __shfl_sync(0xFFFFFFFFu, reg_lut, (p1 >> 3) & 7u);
        b_0 = w00 | (w01 << 16);
        b_1 = w10 | (w11 << 16);
    } else {
        uint32_t q = *reinterpret_cast<const uint32_t *>(row_q_blk);
        int sh = tid_in_g << 2;
        uint32_t w00 = __shfl_sync(0xFFFFFFFFu, reg_lut, (q >> sh) & 3u);
        uint32_t w01 = __shfl_sync(0xFFFFFFFFu, reg_lut, (q >> (sh + 2)) & 3u);
        uint32_t w10 = __shfl_sync(0xFFFFFFFFu, reg_lut, (q >> (sh + 16)) & 3u);
        uint32_t w11 = __shfl_sync(0xFFFFFFFFu, reg_lut, (q >> (sh + 18)) & 3u);
        b_0 = w00 | (w01 << 16);
        b_1 = w10 | (w11 << 16);
    }
}

// v6 Prefill W13: Double-buffered cp.async.cg coalesced BK=256/128 B/S + warp-shuffle register LUT
template <int MODE, int BK>
__global__ void moe_w13_hmma_v6_kernel(
    const __nv_bfloat16 * __restrict__ x,
    const uint8_t * __restrict__ w13_q,
    const uint8_t * __restrict__ w13_s,
    const float * __restrict__ w13_outer,
    const int32_t * __restrict__ sorted_slots,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    const int32_t * __restrict__ d_num_tiles,
    __nv_bfloat16 * __restrict__ inter_sorted,
    int topk, int H, int I,
    float gate_softcap, float up_softcap
) {
    const int t_idx = blockIdx.y;
    if (t_idx >= d_num_tiles[0]) return;

    const int e       = tile_expert[t_idx];
    const int t_start = tile_start[t_idx];
    const int t_len   = tile_len[t_idx];
    const int has_m1  = (t_len > 16);
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid_in_g = lane & 3;
    const int cta_n0  = blockIdx.x * 64;
    const int n_base  = cta_n0 + warp_id * 16;
    if (cta_n0 >= 2 * I) return;

    constexpr int BLK_BYTES = (MODE == 0) ? 8 : ((MODE == 1) ? 6 : 4);
    constexpr int N_K16_PER_BK = BK / 16;
    constexpr int BK_BYTES = N_K16_PER_BK * BLK_BYTES;
    constexpr int BK_STRIDE = (BK_BYTES + 15) & ~15;
    constexpr int N_U4_PER_ROW = BK_BYTES / 16;
    constexpr int S_BYTES = N_K16_PER_BK;

    __shared__ uint16_t smem_a[32][72];
    __shared__ __align__(16) uint8_t smem_b[2][64][BK_STRIDE];
    __shared__ __align__(16) uint8_t smem_s[2][64][16];
    __shared__ int32_t  smem_tok[32];

    if (threadIdx.x < 32) {
        smem_tok[threadIdx.x] = (threadIdx.x < t_len) ? (sorted_slots[t_start + threadIdx.x] / topk) : -1;
    }
    __syncthreads();

    uint32_t reg_lut = 0u;
    if constexpr (MODE == 0)      reg_lut = fp4_to_bf16_u16(lane & 15u);
    else if constexpr (MODE == 1) reg_lut = q3_to_bf16_u16(lane & 7u);
    else                          reg_lut = q2_to_bf16_u16(lane & 3u);

    float a00_0 = 0.f, a00_1 = 0.f, a00_2 = 0.f, a00_3 = 0.f;
    float a01_0 = 0.f, a01_1 = 0.f, a01_2 = 0.f, a01_3 = 0.f;
    float a10_0 = 0.f, a10_1 = 0.f, a10_2 = 0.f, a10_3 = 0.f;
    float a11_0 = 0.f, a11_1 = 0.f, a11_2 = 0.f, a11_3 = 0.f;

    const int n_blk = H >> 4;
    const int n_bk  = H / BK;
    const int row_bytes_q = n_blk * BLK_BYTES;
    const int64_t exp_q_base = (int64_t)e * (2 * I) * row_bytes_q;
    const int64_t exp_s_base = (int64_t)e * (2 * I) * n_blk;

    const int loc_b0 = warp_id * 16 + groupID;
    const int loc_b1 = loc_b0 + 8;
    const int loc_c0_0 = warp_id * 16 + tid_in_g * 2;
    const int loc_c0_1 = loc_c0_0 + 1;
    const int loc_c1_0 = loc_c0_0 + 8;
    const int loc_c1_1 = loc_c1_0 + 1;
    const int a_load_limit = has_m1 ? 256 : 128;

    auto issue_bs = [&](int kb, int stage) {
        constexpr int TOTAL_U4 = 64 * N_U4_PER_ROW;
        #pragma unroll
        for (int idx = threadIdx.x; idx < TOTAL_U4; idx += 128) {
            int r_loc = idx / N_U4_PER_ROW;
            int u_idx = idx - r_loc * N_U4_PER_ROW;
            const uint8_t * g_src = w13_q + exp_q_base + (int64_t)(cta_n0 + r_loc) * row_bytes_q + kb * BK_BYTES + (u_idx << 4);
            cp_async_16(&smem_b[stage][r_loc][u_idx << 4], g_src);
        }
        if (threadIdx.x < 64) {
            const uint8_t * gs = w13_s + exp_s_base + (int64_t)(cta_n0 + threadIdx.x) * n_blk + kb * S_BYTES;
            if constexpr (S_BYTES == 16) {
                cp_async_16(&smem_s[stage][threadIdx.x][0], gs);
            } else {
                *reinterpret_cast<uint64_t *>(smem_s[stage][threadIdx.x]) = *reinterpret_cast<const uint64_t *>(gs);
            }
        }
        cp_async_commit();
    };

    issue_bs(0, 0);

    for (int kb = 0; kb < n_bk; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < n_bk) {
            issue_bs(kb + 1, nxt);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }

        constexpr int N_SUB64 = BK / 64;
        #pragma unroll
        for (int sub = 0; sub < N_SUB64; ++sub) {
            const int k64_global = kb * N_SUB64 + sub;
            for (int idx = threadIdx.x; idx < a_load_limit; idx += 128) {
                int m = idx >> 3;
                int k8 = idx & 7;
                int tok = smem_tok[m];
                reinterpret_cast<uint4 *>(smem_a[m])[k8] = (tok >= 0)
                    ? reinterpret_cast<const uint4 *>(x + (int64_t)tok * H + (k64_global << 6))[k8]
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const uint32_t s00_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_c0_0])[sub];
            const uint32_t s01_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_c0_1])[sub];
            const uint32_t s10_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_c1_0])[sub];
            const uint32_t s11_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_c1_1])[sub];

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_off = ks << 4;
                const int b_off = (sub * 4 + ks) * BLK_BYTES;
                uint32_t b0_0, b0_1, b1_0, b1_1;
                unpack_b_reg<MODE>(smem_b[cur][loc_b0] + b_off, tid_in_g, reg_lut, b0_0, b0_1);
                unpack_b_reg<MODE>(smem_b[cur][loc_b1] + b_off, tid_in_g, reg_lut, b1_0, b1_1);

                const float sc0_0 = fp8_e4m3_to_f32_fast((s00_4 >> (ks << 3)) & 0xFFu);
                const float sc0_1 = fp8_e4m3_to_f32_fast((s01_4 >> (ks << 3)) & 0xFFu);
                const float sc1_0 = fp8_e4m3_to_f32_fast((s10_4 >> (ks << 3)) & 0xFFu);
                const float sc1_1 = fp8_e4m3_to_f32_fast((s11_4 >> (ks << 3)) & 0xFFu);

                {
                    uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[groupID][k_off + tid_in_g * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[groupID + 8][k_off + tid_in_g * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[groupID][k_off + tid_in_g * 2 + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[groupID + 8][k_off + tid_in_g * 2 + 8]);

                    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b0_1);
                    a00_0 = fmaf(d0, sc0_0, a00_0); a00_1 = fmaf(d1, sc0_1, a00_1);
                    a00_2 = fmaf(d2, sc0_0, a00_2); a00_3 = fmaf(d3, sc0_1, a00_3);

                    float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
                    mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b1_0, b1_1);
                    a01_0 = fmaf(e0, sc1_0, a01_0); a01_1 = fmaf(e1, sc1_1, a01_1);
                    a01_2 = fmaf(e2, sc1_0, a01_2); a01_3 = fmaf(e3, sc1_1, a01_3);
                }
                if (has_m1) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[16 + groupID][k_off + tid_in_g * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[24 + groupID][k_off + tid_in_g * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[16 + groupID][k_off + tid_in_g * 2 + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[24 + groupID][k_off + tid_in_g * 2 + 8]);

                    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b0_1);
                    a10_0 = fmaf(d0, sc0_0, a10_0); a10_1 = fmaf(d1, sc0_1, a10_1);
                    a10_2 = fmaf(d2, sc0_0, a10_2); a10_3 = fmaf(d3, sc0_1, a10_3);

                    float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
                    mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b1_0, b1_1);
                    a11_0 = fmaf(e0, sc1_0, a11_0); a11_1 = fmaf(e1, sc1_1, a11_1);
                    a11_2 = fmaf(e2, sc1_0, a11_2); a11_3 = fmaf(e3, sc1_1, a11_3);
                }
            }
            __syncthreads();
        }
    }

    const float os = w13_outer[e];
    const int r0 = (n_base >> 1) + tid_in_g;
    const int r1 = r0 + 4;
    if (groupID < t_len) {
        inter_sorted[(int64_t)(t_start + groupID) * I + r0] = __float2bfloat16(inkling_situ_act(a00_0 * os, a00_1 * os, gate_softcap, up_softcap));
        inter_sorted[(int64_t)(t_start + groupID) * I + r1] = __float2bfloat16(inkling_situ_act(a01_0 * os, a01_1 * os, gate_softcap, up_softcap));
    }
    if (groupID + 8 < t_len) {
        inter_sorted[(int64_t)(t_start + groupID + 8) * I + r0] = __float2bfloat16(inkling_situ_act(a00_2 * os, a00_3 * os, gate_softcap, up_softcap));
        inter_sorted[(int64_t)(t_start + groupID + 8) * I + r1] = __float2bfloat16(inkling_situ_act(a01_2 * os, a01_3 * os, gate_softcap, up_softcap));
    }
    if (has_m1) {
        if (groupID + 16 < t_len) {
            inter_sorted[(int64_t)(t_start + groupID + 16) * I + r0] = __float2bfloat16(inkling_situ_act(a10_0 * os, a10_1 * os, gate_softcap, up_softcap));
            inter_sorted[(int64_t)(t_start + groupID + 16) * I + r1] = __float2bfloat16(inkling_situ_act(a11_0 * os, a11_1 * os, gate_softcap, up_softcap));
        }
        if (groupID + 24 < t_len) {
            inter_sorted[(int64_t)(t_start + groupID + 24) * I + r0] = __float2bfloat16(inkling_situ_act(a10_2 * os, a10_3 * os, gate_softcap, up_softcap));
            inter_sorted[(int64_t)(t_start + groupID + 24) * I + r1] = __float2bfloat16(inkling_situ_act(a11_2 * os, a11_3 * os, gate_softcap, up_softcap));
        }
    }
}

template <int MODE, int BK>
__global__ void moe_w2_hmma_v6_kernel(
    const __nv_bfloat16 * __restrict__ inter_sorted,
    const uint8_t * __restrict__ w2_q,
    const uint8_t * __restrict__ w2_s,
    const float * __restrict__ w2_outer,
    const float * __restrict__ topk_weights,
    const int32_t * __restrict__ sorted_slots,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    const int32_t * __restrict__ d_num_tiles,
    float * __restrict__ out_f32,
    int topk, int H, int I
) {
    const int t_idx = blockIdx.y;
    if (t_idx >= d_num_tiles[0]) return;

    const int e       = tile_expert[t_idx];
    const int t_start = tile_start[t_idx];
    const int t_len   = tile_len[t_idx];
    const int has_m1  = (t_len > 16);
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid_in_g = lane & 3;
    const int cta_n0  = blockIdx.x * 64;
    const int n_base  = cta_n0 + warp_id * 16;
    if (cta_n0 >= H) return;

    constexpr int BLK_BYTES = (MODE == 0) ? 8 : ((MODE == 1) ? 6 : 4);
    constexpr int N_K16_PER_BK = BK / 16;
    constexpr int BK_BYTES = N_K16_PER_BK * BLK_BYTES;
    constexpr int BK_STRIDE = (BK_BYTES + 15) & ~15;
    constexpr int N_U4_PER_ROW = BK_BYTES / 16;
    constexpr int S_BYTES = N_K16_PER_BK;

    __shared__ uint16_t smem_a[32][72];
    __shared__ __align__(16) uint8_t smem_b[2][64][BK_STRIDE];
    __shared__ __align__(16) uint8_t smem_s[2][64][16];
    __shared__ int32_t  smem_tok[32];
    __shared__ float    smem_wt[32];

    if (threadIdx.x < 32) {
        if (threadIdx.x < t_len) {
            int slot = sorted_slots[t_start + threadIdx.x];
            smem_tok[threadIdx.x] = slot / topk;
            smem_wt[threadIdx.x]  = topk_weights[slot] * w2_outer[e];
        } else {
            smem_tok[threadIdx.x] = -1;
            smem_wt[threadIdx.x]  = 0.0f;
        }
    }
    __syncthreads();

    uint32_t reg_lut = 0u;
    if constexpr (MODE == 0)      reg_lut = fp4_to_bf16_u16(lane & 15u);
    else if constexpr (MODE == 1) reg_lut = q3_to_bf16_u16(lane & 7u);
    else                          reg_lut = q2_to_bf16_u16(lane & 3u);

    float a00_0 = 0.f, a00_1 = 0.f, a00_2 = 0.f, a00_3 = 0.f;
    float a01_0 = 0.f, a01_1 = 0.f, a01_2 = 0.f, a01_3 = 0.f;
    float a10_0 = 0.f, a10_1 = 0.f, a10_2 = 0.f, a10_3 = 0.f;
    float a11_0 = 0.f, a11_1 = 0.f, a11_2 = 0.f, a11_3 = 0.f;

    const int n_blk = I >> 4;
    const int n_bk  = I / BK;
    const int row_bytes_q = n_blk * BLK_BYTES;
    const int64_t exp_q_base = (int64_t)e * H * row_bytes_q;
    const int64_t exp_s_base = (int64_t)e * H * n_blk;

    const int loc_b0 = warp_id * 16 + groupID;
    const int loc_b1 = loc_b0 + 8;
    const int loc_c0_0 = warp_id * 16 + tid_in_g * 2;
    const int loc_c0_1 = loc_c0_0 + 1;
    const int loc_c1_0 = loc_c0_0 + 8;
    const int loc_c1_1 = loc_c1_0 + 1;
    const int row_c0_0 = n_base + tid_in_g * 2;
    const int row_c0_1 = row_c0_0 + 1;
    const int row_c1_0 = row_c0_0 + 8;
    const int row_c1_1 = row_c1_0 + 1;
    const int a_load_limit = has_m1 ? 256 : 128;

    auto issue_bs = [&](int kb, int stage) {
        constexpr int TOTAL_U4 = 64 * N_U4_PER_ROW;
        #pragma unroll
        for (int idx = threadIdx.x; idx < TOTAL_U4; idx += 128) {
            int r_loc = idx / N_U4_PER_ROW;
            int u_idx = idx - r_loc * N_U4_PER_ROW;
            const uint8_t * g_src = w2_q + exp_q_base + (int64_t)(cta_n0 + r_loc) * row_bytes_q + kb * BK_BYTES + (u_idx << 4);
            cp_async_16(&smem_b[stage][r_loc][u_idx << 4], g_src);
        }
        if (threadIdx.x < 64) {
            const uint8_t * gs = w2_s + exp_s_base + (int64_t)(cta_n0 + threadIdx.x) * n_blk + kb * S_BYTES;
            if constexpr (S_BYTES == 16) {
                cp_async_16(&smem_s[stage][threadIdx.x][0], gs);
            } else {
                *reinterpret_cast<uint64_t *>(smem_s[stage][threadIdx.x]) = *reinterpret_cast<const uint64_t *>(gs);
            }
        }
        cp_async_commit();
    };

    issue_bs(0, 0);

    for (int kb = 0; kb < n_bk; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < n_bk) {
            issue_bs(kb + 1, nxt);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }

        constexpr int N_SUB64 = BK / 64;
        #pragma unroll
        for (int sub = 0; sub < N_SUB64; ++sub) {
            const int k64_global = kb * N_SUB64 + sub;
            for (int idx = threadIdx.x; idx < a_load_limit; idx += 128) {
                int m = idx >> 3;
                int k8 = idx & 7;
                reinterpret_cast<uint4 *>(smem_a[m])[k8] = (m < t_len)
                    ? reinterpret_cast<const uint4 *>(inter_sorted + (int64_t)(t_start + m) * I + (k64_global << 6))[k8]
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const uint32_t s00_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_c0_0])[sub];
            const uint32_t s01_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_c0_1])[sub];
            const uint32_t s10_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_c1_0])[sub];
            const uint32_t s11_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_c1_1])[sub];

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_off = ks << 4;
                const int b_off = (sub * 4 + ks) * BLK_BYTES;
                uint32_t b0_0, b0_1, b1_0, b1_1;
                unpack_b_reg<MODE>(smem_b[cur][loc_b0] + b_off, tid_in_g, reg_lut, b0_0, b0_1);
                unpack_b_reg<MODE>(smem_b[cur][loc_b1] + b_off, tid_in_g, reg_lut, b1_0, b1_1);

                const float sc0_0 = fp8_e4m3_to_f32_fast((s00_4 >> (ks << 3)) & 0xFFu);
                const float sc0_1 = fp8_e4m3_to_f32_fast((s01_4 >> (ks << 3)) & 0xFFu);
                const float sc1_0 = fp8_e4m3_to_f32_fast((s10_4 >> (ks << 3)) & 0xFFu);
                const float sc1_1 = fp8_e4m3_to_f32_fast((s11_4 >> (ks << 3)) & 0xFFu);

                {
                    uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[groupID][k_off + tid_in_g * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[groupID + 8][k_off + tid_in_g * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[groupID][k_off + tid_in_g * 2 + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[groupID + 8][k_off + tid_in_g * 2 + 8]);

                    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b0_1);
                    a00_0 = fmaf(d0, sc0_0, a00_0); a00_1 = fmaf(d1, sc0_1, a00_1);
                    a00_2 = fmaf(d2, sc0_0, a00_2); a00_3 = fmaf(d3, sc0_1, a00_3);

                    float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
                    mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b1_0, b1_1);
                    a01_0 = fmaf(e0, sc1_0, a01_0); a01_1 = fmaf(e1, sc1_1, a01_1);
                    a01_2 = fmaf(e2, sc1_0, a01_2); a01_3 = fmaf(e3, sc1_1, a01_3);
                }
                if (has_m1) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[16 + groupID][k_off + tid_in_g * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[24 + groupID][k_off + tid_in_g * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[16 + groupID][k_off + tid_in_g * 2 + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[24 + groupID][k_off + tid_in_g * 2 + 8]);

                    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b0_1);
                    a10_0 = fmaf(d0, sc0_0, a10_0); a10_1 = fmaf(d1, sc0_1, a10_1);
                    a10_2 = fmaf(d2, sc0_0, a10_2); a10_3 = fmaf(d3, sc0_1, a10_3);

                    float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
                    mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b1_0, b1_1);
                    a11_0 = fmaf(e0, sc1_0, a11_0); a11_1 = fmaf(e1, sc1_1, a11_1);
                    a11_2 = fmaf(e2, sc1_0, a11_2); a11_3 = fmaf(e3, sc1_1, a11_3);
                }
            }
            __syncthreads();
        }
    }

    auto flush_row = [&](int m_local, float v00, float v01, float v10, float v11) {
        if (m_local < t_len) {
            int tok = smem_tok[m_local];
            float wt = smem_wt[m_local];
            float * dst = out_f32 + (int64_t)tok * H;
            atomicAdd(&dst[row_c0_0], v00 * wt);
            atomicAdd(&dst[row_c0_1], v01 * wt);
            atomicAdd(&dst[row_c1_0], v10 * wt);
            atomicAdd(&dst[row_c1_1], v11 * wt);
        }
    };
    flush_row(groupID,      a00_0, a00_1, a01_0, a01_1);
    flush_row(groupID + 8,  a00_2, a00_3, a01_2, a01_3);
    if (has_m1) {
        flush_row(groupID + 16, a10_0, a10_1, a11_0, a11_1);
        flush_row(groupID + 24, a10_2, a10_3, a11_2, a11_3);
    }
}

// Helper to unpack 2 BF16x2 (4 weights: k=tid_in_g*2..+1 and +8..+9) from staged SMEM row
template <int MODE>
__device__ __forceinline__ void unpack_b_from_smem(
    const uint8_t * row_q_k64,
    int ks, int tid_in_g,
    const uint32_t * smem_lut,
    uint32_t & b_0, uint32_t & b_1
) {
    if constexpr (MODE == 0) {
        const uint8_t * p = row_q_k64 + (ks << 3);
        b_0 = smem_lut[p[tid_in_g]];
        b_1 = smem_lut[p[tid_in_g + 4]];
    } else if constexpr (MODE == 1) {
        // 6 bytes per 16 weights -> load 48 bits for this ks block
        const uint16_t * p16 = reinterpret_cast<const uint16_t *>(row_q_k64 + ks * 6);
        uint64_t bits = (uint64_t)p16[0] | ((uint64_t)p16[1] << 16) | ((uint64_t)p16[2] << 32);
        int sh0 = tid_in_g * 6;
        int sh1 = (tid_in_g + 4) * 6;
        b_0 = smem_lut[(bits >> sh0) & 0x3Fu];
        b_1 = smem_lut[(bits >> sh1) & 0x3Fu];
    } else {
        uint32_t q = *reinterpret_cast<const uint32_t *>(row_q_k64 + (ks << 2));
        int sh = tid_in_g << 2;
        b_0 = smem_lut[(q >> sh) & 0xFu];
        b_1 = smem_lut[(q >> (sh + 16)) & 0xFu];
    }
}

template <int MODE>
__global__ void moe_w13_hmma_v3_kernel(
    const __nv_bfloat16 * __restrict__ x,
    const uint8_t * __restrict__ w13_q,
    const uint8_t * __restrict__ w13_s,
    const float * __restrict__ w13_outer,
    const int32_t * __restrict__ sorted_slots,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    const int32_t * __restrict__ d_num_tiles,
    __nv_bfloat16 * __restrict__ inter_sorted,
    int topk, int H, int I,
    float gate_softcap, float up_softcap
) {
    const int t_idx = blockIdx.y;
    if (t_idx >= d_num_tiles[0]) return;

    const int e       = tile_expert[t_idx];
    const int t_start = tile_start[t_idx];
    const int t_len   = tile_len[t_idx];
    const int has_m1  = (t_len > 16);
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid_in_g = lane & 3;
    const int cta_n0  = blockIdx.x * 64;
    const int n_base  = cta_n0 + warp_id * 16;
    if (cta_n0 >= 2 * I) return;

    constexpr int K64_BYTES = (MODE == 0) ? 32 : ((MODE == 1) ? 24 : 16);
    __shared__ uint16_t smem_a[32][64];          // 4096 B
    __shared__ uint8_t  smem_b[64][32];          // 2048 B (up to 32B/row for NVFP4!)
    __shared__ uint32_t smem_s[64];              // 256 B (4 FP8 scales packed as uint32_t per row)
    __shared__ uint32_t smem_lut[256];           // 1024 B
    __shared__ float    smem_fp8[256];           // 1024 B
    __shared__ int32_t  smem_tok[32];            // 128 B

    init_smem_fp8_lut(smem_fp8);
    if constexpr (MODE == 0)      init_smem_fp4x2_bf16_lut(smem_lut);
    else if constexpr (MODE == 1) init_smem_q3x2_bf16_lut(smem_lut);
    else {
        if (threadIdx.x < 16) smem_lut[threadIdx.x] = q2_to_bf16_u16(threadIdx.x & 3u) | (q2_to_bf16_u16(threadIdx.x >> 2) << 16);
    }
    if (threadIdx.x < 32) {
        smem_tok[threadIdx.x] = (threadIdx.x < t_len) ? (sorted_slots[t_start + threadIdx.x] / topk) : -1;
    }
    __syncthreads();

    float a00_0 = 0.f, a00_1 = 0.f, a00_2 = 0.f, a00_3 = 0.f;
    float a01_0 = 0.f, a01_1 = 0.f, a01_2 = 0.f, a01_3 = 0.f;
    float a10_0 = 0.f, a10_1 = 0.f, a10_2 = 0.f, a10_3 = 0.f;
    float a11_0 = 0.f, a11_1 = 0.f, a11_2 = 0.f, a11_3 = 0.f;

    const int n_blk = H >> 4;
    const int n_k64 = H >> 6;
    const int row_bytes_q = n_k64 * K64_BYTES;
    const int64_t exp_q_base = (int64_t)e * (2 * I) * row_bytes_q;
    const int64_t exp_s_base = (int64_t)e * (2 * I) * n_blk;

    const int loc_b0 = warp_id * 16 + groupID;
    const int loc_b1 = loc_b0 + 8;
    const int loc_c0_0 = warp_id * 16 + tid_in_g * 2;
    const int loc_c0_1 = loc_c0_0 + 1;
    const int loc_c1_0 = loc_c0_0 + 8;
    const int loc_c1_1 = loc_c1_0 + 1;

    for (int k64 = 0; k64 < n_k64; ++k64) {
        // 1. Cooperative coalesced A[32, 64] load (256 uint4 -> 2 per thread)
        #pragma unroll
        for (int idx = threadIdx.x; idx < 256; idx += 128) {
            int m = idx >> 3;
            int k8 = idx & 7;
            int tok = smem_tok[m];
            reinterpret_cast<uint4 *>(smem_a[m])[k8] = (tok >= 0)
                ? reinterpret_cast<const uint4 *>(x + (int64_t)tok * H + (k64 << 6))[k8]
                : make_uint4(0u, 0u, 0u, 0u);
        }

        // 2. Cooperative coalesced B[64 rows x K64_BYTES] + Scales[64] load into SMEM!
        if constexpr (MODE == 0) {
            // 64 rows x 32 bytes = 128 uint4 -> EXACTLY 1 uint4 per thread!
            int r_loc = threadIdx.x >> 1;      // 0..63
            int half  = threadIdx.x & 1;       // 0..1 (x16B)
            const uint8_t * g_src = w13_q + exp_q_base + (int64_t)(cta_n0 + r_loc) * row_bytes_q + (k64 << 5);
            reinterpret_cast<uint4 *>(smem_b[r_loc])[half] = reinterpret_cast<const uint4 *>(g_src)[half];
        } else if constexpr (MODE == 1) {
            // 64 rows x 24 bytes = 192 uint64_t (or 384 uint32_t -> 3 per thread!)
            #pragma unroll
            for (int idx = threadIdx.x; idx < 384; idx += 128) {
                int r_loc = idx / 6;
                int w_idx = idx - r_loc * 6;
                const uint32_t * g_src = reinterpret_cast<const uint32_t *>(w13_q + exp_q_base + (int64_t)(cta_n0 + r_loc) * row_bytes_q + k64 * 24);
                reinterpret_cast<uint32_t *>(smem_b[r_loc])[w_idx] = g_src[w_idx];
            }
        } else {
            // 64 rows x 16 bytes = 64 uint4 -> first 64 threads load 1 uint4 each!
            if (threadIdx.x < 64) {
                const uint8_t * g_src = w13_q + exp_q_base + (int64_t)(cta_n0 + threadIdx.x) * row_bytes_q + (k64 << 4);
                *reinterpret_cast<uint4 *>(smem_b[threadIdx.x]) = *reinterpret_cast<const uint4 *>(g_src);
            }
        }
        if (threadIdx.x < 64) {
            smem_s[threadIdx.x] = reinterpret_cast<const uint32_t *>(w13_s + exp_s_base + (int64_t)(cta_n0 + threadIdx.x) * n_blk)[k64];
        }
        __syncthreads();

        const uint32_t s00_4 = smem_s[loc_c0_0];
        const uint32_t s01_4 = smem_s[loc_c0_1];
        const uint32_t s10_4 = smem_s[loc_c1_0];
        const uint32_t s11_4 = smem_s[loc_c1_1];

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = ks << 4;
            uint32_t b0_0, b0_1, b1_0, b1_1;
            unpack_b_from_smem<MODE>(smem_b[loc_b0], ks, tid_in_g, smem_lut, b0_0, b0_1);
            unpack_b_from_smem<MODE>(smem_b[loc_b1], ks, tid_in_g, smem_lut, b1_0, b1_1);

            const float sc0_0 = smem_fp8[(s00_4 >> (ks << 3)) & 0xFFu];
            const float sc0_1 = smem_fp8[(s01_4 >> (ks << 3)) & 0xFFu];
            const float sc1_0 = smem_fp8[(s10_4 >> (ks << 3)) & 0xFFu];
            const float sc1_1 = smem_fp8[(s11_4 >> (ks << 3)) & 0xFFu];

            {
                uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[groupID][k_off + tid_in_g * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[groupID + 8][k_off + tid_in_g * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[groupID][k_off + tid_in_g * 2 + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[groupID + 8][k_off + tid_in_g * 2 + 8]);

                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b0_1);
                a00_0 = fmaf(d0, sc0_0, a00_0); a00_1 = fmaf(d1, sc0_1, a00_1);
                a00_2 = fmaf(d2, sc0_0, a00_2); a00_3 = fmaf(d3, sc0_1, a00_3);

                float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
                mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b1_0, b1_1);
                a01_0 = fmaf(e0, sc1_0, a01_0); a01_1 = fmaf(e1, sc1_1, a01_1);
                a01_2 = fmaf(e2, sc1_0, a01_2); a01_3 = fmaf(e3, sc1_1, a01_3);
            }
            if (has_m1) {
                uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[16 + groupID][k_off + tid_in_g * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[24 + groupID][k_off + tid_in_g * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[16 + groupID][k_off + tid_in_g * 2 + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[24 + groupID][k_off + tid_in_g * 2 + 8]);

                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b0_1);
                a10_0 = fmaf(d0, sc0_0, a10_0); a10_1 = fmaf(d1, sc0_1, a10_1);
                a10_2 = fmaf(d2, sc0_0, a10_2); a10_3 = fmaf(d3, sc0_1, a10_3);

                float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
                mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b1_0, b1_1);
                a11_0 = fmaf(e0, sc1_0, a11_0); a11_1 = fmaf(e1, sc1_1, a11_1);
                a11_2 = fmaf(e2, sc1_0, a11_2); a11_3 = fmaf(e3, sc1_1, a11_3);
            }
        }
        __syncthreads();
    }

    const float os = w13_outer[e];
    const int r0 = (n_base >> 1) + tid_in_g;
    const int r1 = r0 + 4;
    if (groupID < t_len) {
        inter_sorted[(int64_t)(t_start + groupID) * I + r0] = __float2bfloat16(inkling_situ_act(a00_0 * os, a00_1 * os, gate_softcap, up_softcap));
        inter_sorted[(int64_t)(t_start + groupID) * I + r1] = __float2bfloat16(inkling_situ_act(a01_0 * os, a01_1 * os, gate_softcap, up_softcap));
    }
    if (groupID + 8 < t_len) {
        inter_sorted[(int64_t)(t_start + groupID + 8) * I + r0] = __float2bfloat16(inkling_situ_act(a00_2 * os, a00_3 * os, gate_softcap, up_softcap));
        inter_sorted[(int64_t)(t_start + groupID + 8) * I + r1] = __float2bfloat16(inkling_situ_act(a01_2 * os, a01_3 * os, gate_softcap, up_softcap));
    }
    if (has_m1) {
        if (groupID + 16 < t_len) {
            inter_sorted[(int64_t)(t_start + groupID + 16) * I + r0] = __float2bfloat16(inkling_situ_act(a10_0 * os, a10_1 * os, gate_softcap, up_softcap));
            inter_sorted[(int64_t)(t_start + groupID + 16) * I + r1] = __float2bfloat16(inkling_situ_act(a11_0 * os, a11_1 * os, gate_softcap, up_softcap));
        }
        if (groupID + 24 < t_len) {
            inter_sorted[(int64_t)(t_start + groupID + 24) * I + r0] = __float2bfloat16(inkling_situ_act(a10_2 * os, a10_3 * os, gate_softcap, up_softcap));
            inter_sorted[(int64_t)(t_start + groupID + 24) * I + r1] = __float2bfloat16(inkling_situ_act(a11_2 * os, a11_3 * os, gate_softcap, up_softcap));
        }
    }
}

template <int MODE>
__global__ void moe_w2_hmma_v3_kernel(
    const __nv_bfloat16 * __restrict__ inter_sorted,
    const uint8_t * __restrict__ w2_q,
    const uint8_t * __restrict__ w2_s,
    const float * __restrict__ w2_outer,
    const float * __restrict__ topk_weights,
    const int32_t * __restrict__ sorted_slots,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_start,
    const int32_t * __restrict__ tile_len,
    const int32_t * __restrict__ d_num_tiles,
    float * __restrict__ out_f32,
    int topk, int H, int I
) {
    const int t_idx = blockIdx.y;
    if (t_idx >= d_num_tiles[0]) return;

    const int e       = tile_expert[t_idx];
    const int t_start = tile_start[t_idx];
    const int t_len   = tile_len[t_idx];
    const int has_m1  = (t_len > 16);
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tid_in_g = lane & 3;
    const int cta_n0  = blockIdx.x * 64;
    const int n_base  = cta_n0 + warp_id * 16;
    if (cta_n0 >= H) return;

    constexpr int K64_BYTES = (MODE == 0) ? 32 : ((MODE == 1) ? 24 : 16);
    __shared__ uint16_t smem_a[32][64];
    __shared__ uint8_t  smem_b[64][32];
    __shared__ uint32_t smem_s[64];
    __shared__ uint32_t smem_lut[256];
    __shared__ float    smem_fp8[256];
    __shared__ int32_t  smem_tok[32];
    __shared__ float    smem_wt[32];

    init_smem_fp8_lut(smem_fp8);
    if constexpr (MODE == 0)      init_smem_fp4x2_bf16_lut(smem_lut);
    else if constexpr (MODE == 1) init_smem_q3x2_bf16_lut(smem_lut);
    else {
        if (threadIdx.x < 16) smem_lut[threadIdx.x] = q2_to_bf16_u16(threadIdx.x & 3u) | (q2_to_bf16_u16(threadIdx.x >> 2) << 16);
    }
    if (threadIdx.x < 32) {
        if (threadIdx.x < t_len) {
            int slot = sorted_slots[t_start + threadIdx.x];
            smem_tok[threadIdx.x] = slot / topk;
            smem_wt[threadIdx.x]  = topk_weights[slot] * w2_outer[e];
        } else {
            smem_tok[threadIdx.x] = -1;
            smem_wt[threadIdx.x]  = 0.0f;
        }
    }
    __syncthreads();

    float a00_0 = 0.f, a00_1 = 0.f, a00_2 = 0.f, a00_3 = 0.f;
    float a01_0 = 0.f, a01_1 = 0.f, a01_2 = 0.f, a01_3 = 0.f;
    float a10_0 = 0.f, a10_1 = 0.f, a10_2 = 0.f, a10_3 = 0.f;
    float a11_0 = 0.f, a11_1 = 0.f, a11_2 = 0.f, a11_3 = 0.f;

    const int n_blk = I >> 4;
    const int n_k64 = I >> 6;
    const int row_bytes_q = n_k64 * K64_BYTES;
    const int64_t exp_q_base = (int64_t)e * H * row_bytes_q;
    const int64_t exp_s_base = (int64_t)e * H * n_blk;

    const int loc_b0 = warp_id * 16 + groupID;
    const int loc_b1 = loc_b0 + 8;
    const int loc_c0_0 = warp_id * 16 + tid_in_g * 2;
    const int loc_c0_1 = loc_c0_0 + 1;
    const int loc_c1_0 = loc_c0_0 + 8;
    const int loc_c1_1 = loc_c1_0 + 1;
    const int row_c0_0 = n_base + tid_in_g * 2;
    const int row_c0_1 = row_c0_0 + 1;
    const int row_c1_0 = row_c0_0 + 8;
    const int row_c1_1 = row_c1_0 + 1;

    for (int k64 = 0; k64 < n_k64; ++k64) {
        #pragma unroll
        for (int idx = threadIdx.x; idx < 256; idx += 128) {
            int m = idx >> 3;
            int k8 = idx & 7;
            reinterpret_cast<uint4 *>(smem_a[m])[k8] = (m < t_len)
                ? reinterpret_cast<const uint4 *>(inter_sorted + (int64_t)(t_start + m) * I + (k64 << 6))[k8]
                : make_uint4(0u, 0u, 0u, 0u);
        }

        if constexpr (MODE == 0) {
            int r_loc = threadIdx.x >> 1;
            int half  = threadIdx.x & 1;
            const uint8_t * g_src = w2_q + exp_q_base + (int64_t)(cta_n0 + r_loc) * row_bytes_q + (k64 << 5);
            reinterpret_cast<uint4 *>(smem_b[r_loc])[half] = reinterpret_cast<const uint4 *>(g_src)[half];
        } else if constexpr (MODE == 1) {
            #pragma unroll
            for (int idx = threadIdx.x; idx < 384; idx += 128) {
                int r_loc = idx / 6;
                int w_idx = idx - r_loc * 6;
                const uint32_t * g_src = reinterpret_cast<const uint32_t *>(w2_q + exp_q_base + (int64_t)(cta_n0 + r_loc) * row_bytes_q + k64 * 24);
                reinterpret_cast<uint32_t *>(smem_b[r_loc])[w_idx] = g_src[w_idx];
            }
        } else {
            if (threadIdx.x < 64) {
                const uint8_t * g_src = w2_q + exp_q_base + (int64_t)(cta_n0 + threadIdx.x) * row_bytes_q + (k64 << 4);
                *reinterpret_cast<uint4 *>(smem_b[threadIdx.x]) = *reinterpret_cast<const uint4 *>(g_src);
            }
        }
        if (threadIdx.x < 64) {
            smem_s[threadIdx.x] = reinterpret_cast<const uint32_t *>(w2_s + exp_s_base + (int64_t)(cta_n0 + threadIdx.x) * n_blk)[k64];
        }
        __syncthreads();

        const uint32_t s00_4 = smem_s[loc_c0_0];
        const uint32_t s01_4 = smem_s[loc_c0_1];
        const uint32_t s10_4 = smem_s[loc_c1_0];
        const uint32_t s11_4 = smem_s[loc_c1_1];

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = ks << 4;
            uint32_t b0_0, b0_1, b1_0, b1_1;
            unpack_b_from_smem<MODE>(smem_b[loc_b0], ks, tid_in_g, smem_lut, b0_0, b0_1);
            unpack_b_from_smem<MODE>(smem_b[loc_b1], ks, tid_in_g, smem_lut, b1_0, b1_1);

            const float sc0_0 = smem_fp8[(s00_4 >> (ks << 3)) & 0xFFu];
            const float sc0_1 = smem_fp8[(s01_4 >> (ks << 3)) & 0xFFu];
            const float sc1_0 = smem_fp8[(s10_4 >> (ks << 3)) & 0xFFu];
            const float sc1_1 = smem_fp8[(s11_4 >> (ks << 3)) & 0xFFu];

            {
                uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[groupID][k_off + tid_in_g * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[groupID + 8][k_off + tid_in_g * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[groupID][k_off + tid_in_g * 2 + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[groupID + 8][k_off + tid_in_g * 2 + 8]);

                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b0_1);
                a00_0 = fmaf(d0, sc0_0, a00_0); a00_1 = fmaf(d1, sc0_1, a00_1);
                a00_2 = fmaf(d2, sc0_0, a00_2); a00_3 = fmaf(d3, sc0_1, a00_3);

                float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
                mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b1_0, b1_1);
                a01_0 = fmaf(e0, sc1_0, a01_0); a01_1 = fmaf(e1, sc1_1, a01_1);
                a01_2 = fmaf(e2, sc1_0, a01_2); a01_3 = fmaf(e3, sc1_1, a01_3);
            }
            if (has_m1) {
                uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[16 + groupID][k_off + tid_in_g * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[24 + groupID][k_off + tid_in_g * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[16 + groupID][k_off + tid_in_g * 2 + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[24 + groupID][k_off + tid_in_g * 2 + 8]);

                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b0_1);
                a10_0 = fmaf(d0, sc0_0, a10_0); a10_1 = fmaf(d1, sc0_1, a10_1);
                a10_2 = fmaf(d2, sc0_0, a10_2); a10_3 = fmaf(d3, sc0_1, a10_3);

                float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
                mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b1_0, b1_1);
                a11_0 = fmaf(e0, sc1_0, a11_0); a11_1 = fmaf(e1, sc1_1, a11_1);
                a11_2 = fmaf(e2, sc1_0, a11_2); a11_3 = fmaf(e3, sc1_1, a11_3);
            }
        }
        __syncthreads();
    }

    auto flush_row = [&](int m_local, float v00, float v01, float v10, float v11) {
        if (m_local < t_len) {
            int tok = smem_tok[m_local];
            float wt = smem_wt[m_local];
            float * dst = out_f32 + (int64_t)tok * H;
            atomicAdd(&dst[row_c0_0], v00 * wt);
            atomicAdd(&dst[row_c0_1], v01 * wt);
            atomicAdd(&dst[row_c1_0], v10 * wt);
            atomicAdd(&dst[row_c1_1], v11 * wt);
        }
    };
    flush_row(groupID,      a00_0, a00_1, a01_0, a01_1);
    flush_row(groupID + 8,  a00_2, a00_3, a01_2, a01_3);
    if (has_m1) {
        flush_row(groupID + 16, a10_0, a10_1, a11_0, a11_1);
        flush_row(groupID + 24, a10_2, a10_3, a11_2, a11_3);
    }
}

__global__ void f32_to_bf16_zero_kernel(
    float * __restrict__ src_f32,
    __nv_bfloat16 * __restrict__ dst_bf16,
    const int32_t * __restrict__ d_active_m,
    int M, int H
) {
    int active_m = (d_active_m != nullptr) ? min(*d_active_m, M) : M;
    int total = active_m * H;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        dst_bf16[i] = __float2bfloat16(src_f32[i]);
        src_f32[i] = 0.0f;
    }
}

// ============================================================================
// 3. ONLINE GPU CONVERTERS: MXFP8->NVFP4, NVFP4->Q3_B16, NVFP4->Q2_B16
// ============================================================================

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_pos(float val) {
    if (val <= 0.0f) return 0;
    if (val >= 448.0f) return 0x7E;
    uint32_t bits = __float_as_uint(val);
    int exp = (int)((bits >> 23) & 0xFF) - 127;
    uint32_t man = bits & 0x7FFFFFu;
    if (exp < -6) {
        int m = __float2int_rn(val * 512.0f);
        if (m <= 0) return 0;
        if (m >= 8) return 0x08;
        return (uint8_t)m;
    }
    int f8_exp = exp + 7;
    uint32_t round_bit = (man >> 19) & 1u;
    uint32_t sticky = (man & 0x7FFFFu) != 0u;
    uint32_t m3 = (man >> 20) + (round_bit & (sticky | ((man >> 20) & 1u)));
    if (m3 == 8u) { m3 = 0u; f8_exp++; }
    if (f8_exp >= 15 && m3 >= 7u) return 0x7E;
    return (uint8_t)((f8_exp << 3) | m3);
}

__device__ __forceinline__ uint8_t f32_to_fp4_e2m1(float val) {
    uint8_t sign = (val < 0.0f) ? 8u : 0u;
    float a = fabsf(val);
    uint8_t code = (a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) + (a >= 1.75f)
                 + (a >= 2.50f) + (a >= 3.50f) + (a >= 5.00f);
    return sign | code;
}

__global__ void mxfp8_to_nvfp4_expert_kernel(
    const uint8_t * __restrict__ src_fp8,
    const uint8_t * __restrict__ src_ue8m0,
    float outer_scale,
    uint8_t * __restrict__ dst_q,
    uint8_t * __restrict__ dst_s,
    int N, int K
) {
    int blk_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_blk = K >> 4;
    if (blk_idx >= N * n_blk) return;

    int row = blk_idx / n_blk;
    int kb  = blk_idx - row * n_blk;
    uint8_t ue = src_ue8m0[row * (K >> 5) + (kb >> 1)];
    float mx_sc = (ue == 0) ? 0.0f : ldexpf(1.0f, (int)ue - 127);

    float vals[16];
    float amax = 0.0f;
    const uint8_t * p = src_fp8 + (int64_t)row * K + (kb << 4);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = fp8_e4m3_to_f32_alu(p[i]) * mx_sc;
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    float target_sc = (outer_scale > 0.0f) ? (amax / (6.0f * outer_scale)) : 0.0f;
    uint8_t sc_u8 = f32_to_fp8_e4m3_pos(target_sc);
    dst_s[blk_idx] = sc_u8;
    float eff_sc = fp8_e4m3_to_f32_alu(sc_u8) * outer_scale;
    float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;

    uint8_t * out_q = dst_q + (int64_t)row * (K >> 1) + (kb << 3);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_q[i] = f32_to_fp4_e2m1(vals[2 * i] * inv_sc) | (f32_to_fp4_e2m1(vals[2 * i + 1] * inv_sc) << 4);
    }
}

__global__ void nvfp4_to_q3_b16_kernel(
    const uint8_t * __restrict__ src_q,
    const uint8_t * __restrict__ src_s,
    uint8_t * __restrict__ dst_q, // [total_blks * 6]
    uint8_t * __restrict__ dst_s,
    int total_blks
) {
    int blk_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (blk_idx >= total_blks) return;

    float sc_in = fp8_e4m3_to_f32_alu(src_s[blk_idx]);
    const uint8_t * p = src_q + (int64_t)blk_idx * 8;
    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t b = p[i];
        float v0 = __uint_as_float(fp4_to_bf16_u16(b & 0xFu) << 16) * sc_in;
        float v1 = __uint_as_float(fp4_to_bf16_u16(b >> 4)   << 16) * sc_in;
        vals[2 * i] = v0; vals[2 * i + 1] = v1;
        amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
    }
    // Step 1: initial scale = amax / 3.0 -> optimal least-squares alpha
    float s0 = amax / 3.0f;
    float inv0 = (s0 > 1e-12f) ? (1.0f / s0) : 0.0f;
    float num = 0.0f, den = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float qf = fminf(3.0f, fmaxf(-3.0f, roundf(vals[i] * inv0)));
        num = fmaf(vals[i], qf, num);
        den = fmaf(qf, qf, den);
    }
    float alpha = (den > 1e-12f) ? fmaxf(num / den, 0.0f) : 0.0f;
    uint8_t sc_out = f32_to_fp8_e4m3_pos(alpha);
    dst_s[blk_idx] = sc_out;
    float eff = fp8_e4m3_to_f32_alu(sc_out);
    float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;

    uint64_t packed = 0ULL;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int qi = __float2int_rn(fminf(3.0f, fmaxf(-3.0f, vals[i] * inv))) + 3; // 0..6
        packed |= ((uint64_t)(qi & 7) << (3 * i));
    }
    uint16_t * out16 = reinterpret_cast<uint16_t *>(dst_q + (int64_t)blk_idx * 6);
    out16[0] = (uint16_t)(packed & 0xFFFFu);
    out16[1] = (uint16_t)((packed >> 16) & 0xFFFFu);
    out16[2] = (uint16_t)((packed >> 32) & 0xFFFFu);
}

__global__ void nvfp4_to_q2_b16_kernel(
    const uint8_t * __restrict__ src_q,
    const uint8_t * __restrict__ src_s,
    uint8_t * __restrict__ dst_q,
    uint8_t * __restrict__ dst_s,
    int total_blks
) {
    int blk_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (blk_idx >= total_blks) return;

    float sc_in = fp8_e4m3_to_f32_alu(src_s[blk_idx]);
    const uint8_t * p = src_q + (int64_t)blk_idx * 8;
    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t b = p[i];
        float v0 = __uint_as_float(fp4_to_bf16_u16(b & 0xFu) << 16) * sc_in;
        float v1 = __uint_as_float(fp4_to_bf16_u16(b >> 4)   << 16) * sc_in;
        vals[2 * i] = v0; vals[2 * i + 1] = v1;
        amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
    }
    float s0 = amax / 1.75f;
    float inv0 = (s0 > 1e-12f) ? (1.0f / s0) : 0.0f;
    float num = 0.0f, den = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float x = vals[i] * inv0;
        uint32_t q = (x >= -1.0f) + (x >= 0.0f) + (x >= 1.0f);
        float qv = (float)q - 1.5f;
        num = fmaf(vals[i], qv, num);
        den = fmaf(qv, qv, den);
    }
    float alpha = (den > 1e-12f) ? fmaxf(num / den, 0.0f) : 0.0f;
    uint8_t sc_out = f32_to_fp8_e4m3_pos(alpha);
    dst_s[blk_idx] = sc_out;
    float eff = fp8_e4m3_to_f32_alu(sc_out);
    float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;

    uint32_t packed = 0u;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float x = vals[i] * inv;
        uint32_t q = (x >= -1.0f) + (x >= 0.0f) + (x >= 1.0f);
        packed |= (q << (2 * i));
    }
    reinterpret_cast<uint32_t *>(dst_q)[blk_idx] = packed;
}


// ============================================================================
// v9_FP16 NVFP4 Prefill: 128B-coalesced BK=256 + Weight-Stationary Expert Loop
//   + single-prmt FP4->FP16 + FP16 MMA + 2x smem_a (zero extra workspace RAM!)
// Beats v8 across M=128..1024 (M=256: 13.2->10.5ms, M=512: 15.9->13.4ms, M=1024: 30.0->20.9ms)
// ============================================================================
__device__ __forceinline__ void mma_m16n8k16_f16_v9(
    float & c0, float & c1, float & c2, float & c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void cp_async_16_cg_v9(void * dst, const void * src) {
    uint32_t s = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src));
}

__device__ __forceinline__ void cp_async_ca_16_v9(void * dst, const void * src) {
    uint32_t s = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src));
}

__global__ void plan_moe_experts_ws_v9_kernel(
    const int32_t * __restrict__ topk_ids,
    const int32_t * __restrict__ d_active_m,
    int32_t * __restrict__ sorted_slots,
    int32_t * __restrict__ exp_id,
    int32_t * __restrict__ exp_start,
    int32_t * __restrict__ exp_len,
    int32_t * __restrict__ d_num_exp,
    int M, int topk, int E, int max_tiles
) {
    __shared__ int32_t cnt[256];
    __shared__ int32_t off[256];
    int tid = threadIdx.x;
    int active_m = (d_active_m != nullptr) ? min(M, max(0, d_active_m[0])) : M;
    if (tid < E) cnt[tid] = 0;
    __syncthreads();
    int total = active_m * topk;
    for (int i = tid; i < total; i += blockDim.x) {
        int e = topk_ids[i];
        if ((unsigned)e < (unsigned)E) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int cur = 0, ne = 0;
        for (int e = 0; e < E; ++e) {
            off[e] = cur;
            int c = cnt[e];
            if (c > 0 && ne < max_tiles) {
                exp_id[ne] = e;
                exp_start[ne] = cur;
                exp_len[ne] = c;
                ne++;
                cur += c;
            }
            cnt[e] = 0;
        }
        d_num_exp[0] = ne;
    }
    __syncthreads();
    for (int i = tid; i < total; i += blockDim.x) {
        int e = topk_ids[i];
        if ((unsigned)e < (unsigned)E) {
            int pos = off[e] + atomicAdd(&cnt[e], 1);
            sorted_slots[pos] = i;
        }
    }
}

__global__ void bf16_to_fp16_clamp_v9_kernel(
    const __nv_bfloat16 * __restrict__ src,
    __half * __restrict__ dst,
    const int32_t * __restrict__ d_active_m,
    int M, int H
) {
    int active_m = (d_active_m != nullptr) ? min(M, max(0, d_active_m[0])) : M;
    int n8 = (active_m * H) >> 3;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n8; i += gridDim.x * 256) {
        uint4 v = reinterpret_cast<const uint4 *>(src)[i];
        auto c = [](uint32_t b) -> uint32_t {
            float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&b));
            f.x = fmaxf(-65504.0f, fminf(65504.0f, f.x));
            f.y = fmaxf(-65504.0f, fminf(65504.0f, f.y));
            __half2 h = __float22half2_rn(f);
            return *reinterpret_cast<const uint32_t *>(&h);
        };
        reinterpret_cast<uint4 *>(dst)[i] = make_uint4(c(v.x), c(v.y), c(v.z), c(v.w));
    }
}

__global__ __launch_bounds__(128, 3)
void moe_w13_hmma_v9_fp16_kernel(
    const __half * __restrict__ x_fp16,
    const uint8_t * __restrict__ w13_q,
    const uint8_t * __restrict__ w13_s,
    const float * __restrict__ w13_outer,
    const int32_t * __restrict__ sorted_slots,
    const int32_t * __restrict__ exp_id,
    const int32_t * __restrict__ exp_start,
    const int32_t * __restrict__ exp_len,
    const int32_t * __restrict__ d_num_exp,
    __half * __restrict__ inter_fp16,
    int topk, int H, int I,
    float gate_softcap, float up_softcap
) {
    const int u = blockIdx.y;
    if (u >= d_num_exp[0]) return;
    const int e = exp_id[u], e_start = exp_start[u], e_len = exp_len[u];
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int groupID = lane >> 2, tid_in_g = lane & 3;
    const int cta_n0 = blockIdx.x * 64, n_base = cta_n0 + warp_id * 16;
    if (cta_n0 >= 2 * I) return;

    __shared__ uint16_t smem_a[2][32][72];
    __shared__ __align__(16) uint8_t smem_b[2][64][144];
    __shared__ __align__(16) uint8_t smem_s[2][64][16];
    __shared__ int32_t smem_tok[32];
    __shared__ __half  smem_fp8_h[128];

    smem_fp8_h[threadIdx.x] = __float2half_rn(fp8_e4m3_to_f32_fast((uint8_t)threadIdx.x));
    __syncthreads();

    const int n_blk = H >> 4, n_bk = H >> 8;
    const int row_bytes_q = n_blk * 8;
    const int64_t exp_q_base = (int64_t)e * (2 * I) * row_bytes_q;
    const int64_t exp_s_base = (int64_t)e * (2 * I) * n_blk;
    const int loc_b0 = warp_id * 16 + groupID, loc_b1 = loc_b0 + 8;
    const float os = w13_outer[e];

    auto issue_bs = [&](int kb, int stage) {
        const int u_idx = threadIdx.x & 7, r0 = threadIdx.x >> 3;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int r_loc = r0 + p * 16;
            cp_async_16_cg_v9(&smem_b[stage][r_loc][u_idx << 4],
                              w13_q + exp_q_base + (int64_t)(cta_n0 + r_loc) * row_bytes_q + (kb << 7) + (u_idx << 4));
        }
        if (threadIdx.x < 64) {
            cp_async_ca_16_v9(&smem_s[stage][threadIdx.x][0],
                              w13_s + exp_s_base + (int64_t)(cta_n0 + threadIdx.x) * n_blk + (kb << 4));
        }
        cp_async_commit();
    };

    for (int m_off = 0; m_off < e_len; m_off += 32) {
        const int t_len = min(32, e_len - m_off);
        const int has_m1 = (t_len > 16);
        if (threadIdx.x < 32) {
            smem_tok[threadIdx.x] = (threadIdx.x < t_len) ? (sorted_slots[e_start + m_off + threadIdx.x] / topk) : -1;
        }
        __syncthreads();

        float a00_0=0.f, a00_1=0.f, a00_2=0.f, a00_3=0.f;
        float a01_0=0.f, a01_1=0.f, a01_2=0.f, a01_3=0.f;
        float a10_0=0.f, a10_1=0.f, a10_2=0.f, a10_3=0.f;
        float a11_0=0.f, a11_1=0.f, a11_2=0.f, a11_3=0.f;

        issue_bs(0, 0);
        for (int kb = 0; kb < n_bk; ++kb) {
            const int cur = kb & 1, nxt = cur ^ 1;
            if (kb + 1 < n_bk) { issue_bs(kb + 1, nxt); cp_async_wait<1>(); }
            else { cp_async_wait<0>(); }

            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int k64_global = (kb << 2) + sub;
                const int ab = sub & 1;
                {
                    int m = threadIdx.x >> 3, k8 = threadIdx.x & 7;
                    int tok = smem_tok[m];
                    reinterpret_cast<uint4 *>(smem_a[ab][m])[k8] = (tok >= 0)
                        ? reinterpret_cast<const uint4 *>(x_fp16 + (int64_t)tok * H + (k64_global << 6))[k8]
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                if (has_m1) {
                    int m = 16 + (threadIdx.x >> 3), k8 = threadIdx.x & 7;
                    int tok = smem_tok[m];
                    reinterpret_cast<uint4 *>(smem_a[ab][m])[k8] = (tok >= 0)
                        ? reinterpret_cast<const uint4 *>(x_fp16 + (int64_t)tok * H + (k64_global << 6))[k8]
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();

                const uint32_t s_b0_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_b0])[sub];
                const uint32_t s_b1_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_b1])[sub];

                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int k_off = ks << 4;
                    const int b_off = (sub * 4 + ks) << 3;
                    const uint8_t * p0 = smem_b[cur][loc_b0] + b_off;
                    const uint8_t * p1 = smem_b[cur][loc_b1] + b_off;
                    __half2 sc0 = __half2half2(smem_fp8_h[(s_b0_4 >> (ks << 3)) & 0x7Fu]);
                    __half2 sc1 = __half2half2(smem_fp8_h[(s_b1_4 >> (ks << 3)) & 0x7Fu]);
                    __half2 h00 = __hmul2(fp4_byte_to_half2_prmt(p0[tid_in_g]),     sc0);
                    __half2 h01 = __hmul2(fp4_byte_to_half2_prmt(p0[tid_in_g + 4]), sc0);
                    __half2 h10 = __hmul2(fp4_byte_to_half2_prmt(p1[tid_in_g]),     sc1);
                    __half2 h11 = __hmul2(fp4_byte_to_half2_prmt(p1[tid_in_g + 4]), sc1);
                    uint32_t b0_0 = *reinterpret_cast<const uint32_t *>(&h00), b0_1 = *reinterpret_cast<const uint32_t *>(&h01);
                    uint32_t b1_0 = *reinterpret_cast<const uint32_t *>(&h10), b1_1 = *reinterpret_cast<const uint32_t *>(&h11);
                    {
                        uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[ab][groupID][k_off + tid_in_g * 2]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[ab][groupID + 8][k_off + tid_in_g * 2]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[ab][groupID][k_off + tid_in_g * 2 + 8]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[ab][groupID + 8][k_off + tid_in_g * 2 + 8]);
                        mma_m16n8k16_f16_v9(a00_0, a00_1, a00_2, a00_3, a0, a1, a2, a3, b0_0, b0_1);
                        mma_m16n8k16_f16_v9(a01_0, a01_1, a01_2, a01_3, a0, a1, a2, a3, b1_0, b1_1);
                    }
                    if (has_m1) {
                        uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[ab][16 + groupID][k_off + tid_in_g * 2]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[ab][24 + groupID][k_off + tid_in_g * 2]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[ab][16 + groupID][k_off + tid_in_g * 2 + 8]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[ab][24 + groupID][k_off + tid_in_g * 2 + 8]);
                        mma_m16n8k16_f16_v9(a10_0, a10_1, a10_2, a10_3, a0, a1, a2, a3, b0_0, b0_1);
                        mma_m16n8k16_f16_v9(a11_0, a11_1, a11_2, a11_3, a0, a1, a2, a3, b1_0, b1_1);
                    }
                }
            }
            __syncthreads();
        }
        auto clamp_h = [&](float g, float u_v) -> __half {
            float v = inkling_situ_act(g * os, u_v * os, gate_softcap, up_softcap);
            return __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v)));
        };
        const int r0 = (n_base >> 1) + tid_in_g, r1 = r0 + 4;
        const int ts = e_start + m_off;
        if (groupID < t_len) {
            inter_fp16[(int64_t)(ts + groupID) * I + r0] = clamp_h(a00_0, a00_1);
            inter_fp16[(int64_t)(ts + groupID) * I + r1] = clamp_h(a01_0, a01_1);
        }
        if (groupID + 8 < t_len) {
            inter_fp16[(int64_t)(ts + groupID + 8) * I + r0] = clamp_h(a00_2, a00_3);
            inter_fp16[(int64_t)(ts + groupID + 8) * I + r1] = clamp_h(a01_2, a01_3);
        }
        if (has_m1) {
            if (groupID + 16 < t_len) {
                inter_fp16[(int64_t)(ts + groupID + 16) * I + r0] = clamp_h(a10_0, a10_1);
                inter_fp16[(int64_t)(ts + groupID + 16) * I + r1] = clamp_h(a11_0, a11_1);
            }
            if (groupID + 24 < t_len) {
                inter_fp16[(int64_t)(ts + groupID + 24) * I + r0] = clamp_h(a10_2, a10_3);
                inter_fp16[(int64_t)(ts + groupID + 24) * I + r1] = clamp_h(a11_2, a11_3);
            }
        }
    }
}

__global__ __launch_bounds__(128, 3)
void moe_w2_hmma_v9_fp16_kernel(
    const __half * __restrict__ inter_fp16,
    const uint8_t * __restrict__ w2_q,
    const uint8_t * __restrict__ w2_s,
    const float * __restrict__ w2_outer,
    const float * __restrict__ topk_weights,
    const int32_t * __restrict__ sorted_slots,
    const int32_t * __restrict__ exp_id,
    const int32_t * __restrict__ exp_start,
    const int32_t * __restrict__ exp_len,
    const int32_t * __restrict__ d_num_exp,
    float * __restrict__ out_f32,
    int topk, int H, int I
) {
    const int u = blockIdx.y;
    if (u >= d_num_exp[0]) return;
    const int e = exp_id[u], e_start = exp_start[u], e_len = exp_len[u];
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int groupID = lane >> 2, tid_in_g = lane & 3;
    const int cta_n0 = blockIdx.x * 64, n_base = cta_n0 + warp_id * 16;
    if (cta_n0 >= H) return;

    __shared__ uint16_t smem_a[2][32][72];
    __shared__ __align__(16) uint8_t smem_b[2][64][144];
    __shared__ __align__(16) uint8_t smem_s[2][64][16];
    __shared__ int32_t smem_tok[32];
    __shared__ float   smem_wt[32];
    __shared__ __half  smem_fp8_h[128];

    smem_fp8_h[threadIdx.x] = __float2half_rn(fp8_e4m3_to_f32_fast((uint8_t)threadIdx.x));
    __syncthreads();

    const int n_blk = I >> 4, n_bk = I >> 8;
    const int row_bytes_q = n_blk * 8;
    const int64_t exp_q_base = (int64_t)e * H * row_bytes_q;
    const int64_t exp_s_base = (int64_t)e * H * n_blk;
    const int loc_b0 = warp_id * 16 + groupID, loc_b1 = loc_b0 + 8;
    const float os = w2_outer[e];

    auto issue_bs = [&](int kb, int stage) {
        const int u_idx = threadIdx.x & 7, r0 = threadIdx.x >> 3;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int r_loc = r0 + p * 16;
            cp_async_16_cg_v9(&smem_b[stage][r_loc][u_idx << 4],
                              w2_q + exp_q_base + (int64_t)(cta_n0 + r_loc) * row_bytes_q + (kb << 7) + (u_idx << 4));
        }
        if (threadIdx.x < 64) {
            cp_async_ca_16_v9(&smem_s[stage][threadIdx.x][0],
                              w2_s + exp_s_base + (int64_t)(cta_n0 + threadIdx.x) * n_blk + (kb << 4));
        }
        cp_async_commit();
    };

    const int row_c0_0 = n_base + tid_in_g * 2, row_c0_1 = row_c0_0 + 1;
    const int row_c1_0 = row_c0_0 + 8, row_c1_1 = row_c0_1 + 8;

    for (int m_off = 0; m_off < e_len; m_off += 32) {
        const int t_len = min(32, e_len - m_off);
        const int has_m1 = (t_len > 16);
        if (threadIdx.x < 32) {
            if (threadIdx.x < t_len) {
                int slot = sorted_slots[e_start + m_off + threadIdx.x];
                smem_tok[threadIdx.x] = slot / topk;
                smem_wt[threadIdx.x] = topk_weights[slot] * os;
            } else { smem_tok[threadIdx.x] = -1; smem_wt[threadIdx.x] = 0.f; }
        }
        __syncthreads();

        float a00_0=0.f, a00_1=0.f, a00_2=0.f, a00_3=0.f;
        float a01_0=0.f, a01_1=0.f, a01_2=0.f, a01_3=0.f;
        float a10_0=0.f, a10_1=0.f, a10_2=0.f, a10_3=0.f;
        float a11_0=0.f, a11_1=0.f, a11_2=0.f, a11_3=0.f;

        issue_bs(0, 0);
        for (int kb = 0; kb < n_bk; ++kb) {
            const int cur = kb & 1, nxt = cur ^ 1;
            if (kb + 1 < n_bk) { issue_bs(kb + 1, nxt); cp_async_wait<1>(); }
            else { cp_async_wait<0>(); }

            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int k64_global = (kb << 2) + sub;
                const int ab = sub & 1;
                {
                    int m = threadIdx.x >> 3, k8 = threadIdx.x & 7;
                    reinterpret_cast<uint4 *>(smem_a[ab][m])[k8] = (m < t_len)
                        ? reinterpret_cast<const uint4 *>(inter_fp16 + (int64_t)(e_start + m_off + m) * I + (k64_global << 6))[k8]
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                if (has_m1) {
                    int m = 16 + (threadIdx.x >> 3), k8 = threadIdx.x & 7;
                    reinterpret_cast<uint4 *>(smem_a[ab][m])[k8] = (m < t_len)
                        ? reinterpret_cast<const uint4 *>(inter_fp16 + (int64_t)(e_start + m_off + m) * I + (k64_global << 6))[k8]
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();

                const uint32_t s_b0_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_b0])[sub];
                const uint32_t s_b1_4 = reinterpret_cast<const uint32_t *>(smem_s[cur][loc_b1])[sub];

                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int k_off = ks << 4;
                    const int b_off = (sub * 4 + ks) << 3;
                    const uint8_t * p0 = smem_b[cur][loc_b0] + b_off;
                    const uint8_t * p1 = smem_b[cur][loc_b1] + b_off;
                    __half2 sc0 = __half2half2(smem_fp8_h[(s_b0_4 >> (ks << 3)) & 0x7Fu]);
                    __half2 sc1 = __half2half2(smem_fp8_h[(s_b1_4 >> (ks << 3)) & 0x7Fu]);
                    __half2 h00 = __hmul2(fp4_byte_to_half2_prmt(p0[tid_in_g]),     sc0);
                    __half2 h01 = __hmul2(fp4_byte_to_half2_prmt(p0[tid_in_g + 4]), sc0);
                    __half2 h10 = __hmul2(fp4_byte_to_half2_prmt(p1[tid_in_g]),     sc1);
                    __half2 h11 = __hmul2(fp4_byte_to_half2_prmt(p1[tid_in_g + 4]), sc1);
                    uint32_t b0_0 = *reinterpret_cast<const uint32_t *>(&h00), b0_1 = *reinterpret_cast<const uint32_t *>(&h01);
                    uint32_t b1_0 = *reinterpret_cast<const uint32_t *>(&h10), b1_1 = *reinterpret_cast<const uint32_t *>(&h11);
                    {
                        uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[ab][groupID][k_off + tid_in_g * 2]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[ab][groupID + 8][k_off + tid_in_g * 2]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[ab][groupID][k_off + tid_in_g * 2 + 8]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[ab][groupID + 8][k_off + tid_in_g * 2 + 8]);
                        mma_m16n8k16_f16_v9(a00_0, a00_1, a00_2, a00_3, a0, a1, a2, a3, b0_0, b0_1);
                        mma_m16n8k16_f16_v9(a01_0, a01_1, a01_2, a01_3, a0, a1, a2, a3, b1_0, b1_1);
                    }
                    if (has_m1) {
                        uint32_t a0 = *reinterpret_cast<const uint32_t *>(&smem_a[ab][16 + groupID][k_off + tid_in_g * 2]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t *>(&smem_a[ab][24 + groupID][k_off + tid_in_g * 2]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t *>(&smem_a[ab][16 + groupID][k_off + tid_in_g * 2 + 8]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t *>(&smem_a[ab][24 + groupID][k_off + tid_in_g * 2 + 8]);
                        mma_m16n8k16_f16_v9(a10_0, a10_1, a10_2, a10_3, a0, a1, a2, a3, b0_0, b0_1);
                        mma_m16n8k16_f16_v9(a11_0, a11_1, a11_2, a11_3, a0, a1, a2, a3, b1_0, b1_1);
                    }
                }
            }
            __syncthreads();
        }
        auto flush = [&](int ml, float v00, float v01, float v10, float v11) {
            if (ml < t_len) {
                int tok = smem_tok[ml]; float wt = smem_wt[ml];
                float * dst = out_f32 + (int64_t)tok * H;
                atomicAdd(&dst[row_c0_0], v00 * wt); atomicAdd(&dst[row_c0_1], v01 * wt);
                atomicAdd(&dst[row_c1_0], v10 * wt); atomicAdd(&dst[row_c1_1], v11 * wt);
            }
        };
        flush(groupID, a00_0, a00_1, a01_0, a01_1);
        flush(groupID + 8, a00_2, a00_3, a01_2, a01_3);
        if (has_m1) {
            flush(groupID + 16, a10_0, a10_1, a11_0, a11_1);
            flush(groupID + 24, a10_2, a10_3, a11_2, a11_3);
        }
    }
}

// ============================================================================
// Host Entry Points
// ============================================================================

template <int MODE>
void launch_decode_v3(
    torch::Tensor x,
    torch::Tensor w13_q, torch::Tensor w13_s, torch::Tensor w13_outer,
    torch::Tensor w2_q,  torch::Tensor w2_s,  torch::Tensor w2_outer,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    double gate_softcap, double up_softcap,
    torch::Tensor inter_buf, torch::Tensor out,
    c10::optional<torch::Tensor> d_active_m
) {
    const int M = (int)x.size(0);
    const int H = (int)x.size(1);
    const int topk = (int)topk_ids.size(1);
    const int I = (int)(w13_q.size(1) / 2);
    const int32_t * active_ptr = d_active_m.has_value() ? d_active_m->data_ptr<int32_t>() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    if ((H & 31) == 0 && (I & 31) == 0 && topk <= 16 && (topk * I * 2 + 256) <= 48000) {
        dim3 g1((I + 31) / 32, M * topk);
        moe_w13_decode_v6_kernel<MODE><<<g1, 256, H * 2, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
            w13_q.data_ptr<uint8_t>(), w13_s.data_ptr<uint8_t>(), w13_outer.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16 *>(inter_buf.data_ptr()),
            active_ptr, M, topk, H, I, (float)gate_softcap, (float)up_softcap
        );

        dim3 g2((H + 31) / 32, M);
        moe_w2_decode_v6_kernel<MODE><<<g2, 256, topk * I * 2 + 128, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(inter_buf.data_ptr()),
            w2_q.data_ptr<uint8_t>(), w2_s.data_ptr<uint8_t>(), w2_outer.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
            active_ptr, M, topk, H, I
        );
        return;
    }

    dim3 g1((I + 15) / 16, M * topk);
    moe_w13_decode_v3_kernel<MODE><<<g1, 256, H * 2 + 2048, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
        w13_q.data_ptr<uint8_t>(), w13_s.data_ptr<uint8_t>(), w13_outer.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16 *>(inter_buf.data_ptr()),
        active_ptr, M, topk, H, I, (float)gate_softcap, (float)up_softcap
    );

    dim3 g2((H + 31) / 32, M);
    moe_w2_decode_v3_kernel<MODE><<<g2, 256, I * 2 + 2048, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(inter_buf.data_ptr()),
        w2_q.data_ptr<uint8_t>(), w2_s.data_ptr<uint8_t>(), w2_outer.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        active_ptr, M, topk, H, I
    );
}

template <int MODE>
void launch_prefill_v3(
    torch::Tensor x,
    torch::Tensor w13_q, torch::Tensor w13_s, torch::Tensor w13_outer,
    torch::Tensor w2_q,  torch::Tensor w2_s,  torch::Tensor w2_outer,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    double gate_softcap, double up_softcap,
    torch::Tensor sorted_slots,
    torch::Tensor tile_expert, torch::Tensor tile_start, torch::Tensor tile_len,
    torch::Tensor d_num_tiles,
    torch::Tensor inter_sorted,
    torch::Tensor out_f32,
    torch::Tensor out,
    c10::optional<torch::Tensor> d_active_m
) {
    const int M = (int)x.size(0);
    const int H = (int)x.size(1);
    const int E = (int)w13_q.size(0);
    const int topk = (int)topk_ids.size(1);
    const int I = (int)(w13_q.size(1) / 2);
    const int max_tiles = (int)tile_expert.size(0);
    const int32_t * active_ptr = d_active_m.has_value() ? d_active_m->data_ptr<int32_t>() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    if constexpr (MODE == 0) {
        if ((H & 255) == 0 && (I & 255) == 0 && E <= 256 && M >= 64) {
            plan_moe_experts_ws_v9_kernel<<<1, 256, 0, stream>>>(
                topk_ids.data_ptr<int32_t>(), active_ptr,
                sorted_slots.data_ptr<int32_t>(),
                tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
                d_num_tiles.data_ptr<int32_t>(),
                M, topk, E, max_tiles
            );
            __half * x_fp16_ptr = reinterpret_cast<__half *>(out.data_ptr());
            __half * inter_fp16_ptr = reinterpret_cast<__half *>(inter_sorted.data_ptr());
            int conv_blocks = min(256, ((M * H) / 8 + 255) / 256);
            bf16_to_fp16_clamp_v9_kernel<<<conv_blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
                x_fp16_ptr, active_ptr, M, H
            );
            const int grid_e = min(max_tiles, min(E, M * topk));
            dim3 g1((2 * I) / 64, grid_e);
            moe_w13_hmma_v9_fp16_kernel<<<g1, 128, 0, stream>>>(
                x_fp16_ptr,
                w13_q.data_ptr<uint8_t>(), w13_s.data_ptr<uint8_t>(), w13_outer.data_ptr<float>(),
                sorted_slots.data_ptr<int32_t>(),
                tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
                d_num_tiles.data_ptr<int32_t>(),
                inter_fp16_ptr,
                topk, H, I, (float)gate_softcap, (float)up_softcap
            );
            dim3 g2(H / 64, grid_e);
            moe_w2_hmma_v9_fp16_kernel<<<g2, 128, 0, stream>>>(
                inter_fp16_ptr,
                w2_q.data_ptr<uint8_t>(), w2_s.data_ptr<uint8_t>(), w2_outer.data_ptr<float>(),
                topk_weights.data_ptr<float>(),
                sorted_slots.data_ptr<int32_t>(),
                tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
                d_num_tiles.data_ptr<int32_t>(),
                out_f32.data_ptr<float>(),
                topk, H, I
            );
            int blocks = min(256, (M * H + 255) / 256);
            f32_to_bf16_zero_kernel<<<blocks, 256, 0, stream>>>(
                out_f32.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
                active_ptr, M, H
            );
            return;
        }
        if ((H & 127) == 0 && (I & 127) == 0 && ((2 * I) & 127) == 0) {
            if (M > 512) {
                plan_moe_tiles_kernel<64><<<1, 256, 0, stream>>>(
                    topk_ids.data_ptr<int32_t>(), active_ptr,
                    sorted_slots.data_ptr<int32_t>(),
                    tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
                    d_num_tiles.data_ptr<int32_t>(),
                    M, topk, E, max_tiles
                );
                const int grid_tiles64 = min(max_tiles, min(E, M * topk) + (M * topk) / 64 + 1);
                dim3 g1((2 * I) / 128, grid_tiles64);
                moe_w13_hmma_v8_bm64_kernel<<<g1, 256, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
                    w13_q.data_ptr<uint8_t>(), w13_s.data_ptr<uint8_t>(), w13_outer.data_ptr<float>(),
                    sorted_slots.data_ptr<int32_t>(),
                    tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
                    d_num_tiles.data_ptr<int32_t>(),
                    reinterpret_cast<__nv_bfloat16 *>(inter_sorted.data_ptr()),
                    topk, H, I, (float)gate_softcap, (float)up_softcap
                );
                dim3 g2(H / 128, grid_tiles64);
                moe_w2_hmma_v8_bm64_kernel<<<g2, 256, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16 *>(inter_sorted.data_ptr()),
                    w2_q.data_ptr<uint8_t>(), w2_s.data_ptr<uint8_t>(), w2_outer.data_ptr<float>(),
                    topk_weights.data_ptr<float>(),
                    sorted_slots.data_ptr<int32_t>(),
                    tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
                    d_num_tiles.data_ptr<int32_t>(),
                    out_f32.data_ptr<float>(),
                    topk, H, I
                );
            } else {
                plan_moe_tiles_kernel<32><<<1, 256, 0, stream>>>(
                    topk_ids.data_ptr<int32_t>(), active_ptr,
                    sorted_slots.data_ptr<int32_t>(),
                    tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
                    d_num_tiles.data_ptr<int32_t>(),
                    M, topk, E, max_tiles
                );
                const int grid_tiles32 = min(max_tiles, min(E, M * topk) + (M * topk) / 32 + 1);
                dim3 g1((2 * I) / 128, grid_tiles32);
                moe_w13_hmma_v8_bm32_kernel<<<g1, 256, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
                    w13_q.data_ptr<uint8_t>(), w13_s.data_ptr<uint8_t>(), w13_outer.data_ptr<float>(),
                    sorted_slots.data_ptr<int32_t>(),
                    tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
                    d_num_tiles.data_ptr<int32_t>(),
                    reinterpret_cast<__nv_bfloat16 *>(inter_sorted.data_ptr()),
                    topk, H, I, (float)gate_softcap, (float)up_softcap
                );
                dim3 g2(H / 128, grid_tiles32);
                moe_w2_hmma_v8_bm32_kernel<<<g2, 256, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16 *>(inter_sorted.data_ptr()),
                    w2_q.data_ptr<uint8_t>(), w2_s.data_ptr<uint8_t>(), w2_outer.data_ptr<float>(),
                    topk_weights.data_ptr<float>(),
                    sorted_slots.data_ptr<int32_t>(),
                    tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
                    d_num_tiles.data_ptr<int32_t>(),
                    out_f32.data_ptr<float>(),
                    topk, H, I
                );
            }
            int blocks = min(256, (M * H + 255) / 256);
            f32_to_bf16_zero_kernel<<<blocks, 256, 0, stream>>>(
                out_f32.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
                active_ptr, M, H
            );
            return;
        }
    }
    plan_moe_tiles_kernel<32><<<1, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(), active_ptr,
        sorted_slots.data_ptr<int32_t>(),
        tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
        d_num_tiles.data_ptr<int32_t>(),
        M, topk, E, max_tiles
    );

    const int grid_tiles = min(max_tiles, min(E, M * topk) + (M * topk) / 32 + 1);
    constexpr int V7_WLUT = (MODE == 1) ? 1 : 0;
    if ((H & 127) == 0 && ((2 * I) & 127) == 0) {
        dim3 g1((2 * I) / 128, grid_tiles);
        moe_w13_hmma_v7_kernel<MODE, V7_WLUT><<<g1, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
            w13_q.data_ptr<uint8_t>(), w13_s.data_ptr<uint8_t>(), w13_outer.data_ptr<float>(),
            sorted_slots.data_ptr<int32_t>(),
            tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
            d_num_tiles.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16 *>(inter_sorted.data_ptr()),
            topk, H, I, (float)gate_softcap, (float)up_softcap
        );
    } else if ((H & 255) == 0) {
        dim3 g1((2 * I + 63) / 64, grid_tiles);
        moe_w13_hmma_v6_kernel<MODE, 256><<<g1, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
            w13_q.data_ptr<uint8_t>(), w13_s.data_ptr<uint8_t>(), w13_outer.data_ptr<float>(),
            sorted_slots.data_ptr<int32_t>(),
            tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
            d_num_tiles.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16 *>(inter_sorted.data_ptr()),
            topk, H, I, (float)gate_softcap, (float)up_softcap
        );
    } else if ((H & 127) == 0) {
        dim3 g1((2 * I + 63) / 64, grid_tiles);
        moe_w13_hmma_v6_kernel<MODE, 128><<<g1, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
            w13_q.data_ptr<uint8_t>(), w13_s.data_ptr<uint8_t>(), w13_outer.data_ptr<float>(),
            sorted_slots.data_ptr<int32_t>(),
            tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
            d_num_tiles.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16 *>(inter_sorted.data_ptr()),
            topk, H, I, (float)gate_softcap, (float)up_softcap
        );
    } else {
        dim3 g1((2 * I + 63) / 64, grid_tiles);
        moe_w13_hmma_v3_kernel<MODE><<<g1, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
            w13_q.data_ptr<uint8_t>(), w13_s.data_ptr<uint8_t>(), w13_outer.data_ptr<float>(),
            sorted_slots.data_ptr<int32_t>(),
            tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
            d_num_tiles.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16 *>(inter_sorted.data_ptr()),
            topk, H, I, (float)gate_softcap, (float)up_softcap
        );
    }

    if ((I & 127) == 0 && (H & 127) == 0) {
        dim3 g2(H / 128, grid_tiles);
        moe_w2_hmma_v7_kernel<MODE, V7_WLUT><<<g2, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(inter_sorted.data_ptr()),
            w2_q.data_ptr<uint8_t>(), w2_s.data_ptr<uint8_t>(), w2_outer.data_ptr<float>(),
            topk_weights.data_ptr<float>(),
            sorted_slots.data_ptr<int32_t>(),
            tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
            d_num_tiles.data_ptr<int32_t>(),
            out_f32.data_ptr<float>(),
            topk, H, I
        );
    } else if ((I & 255) == 0) {
        dim3 g2((H + 63) / 64, grid_tiles);
        moe_w2_hmma_v6_kernel<MODE, 256><<<g2, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(inter_sorted.data_ptr()),
            w2_q.data_ptr<uint8_t>(), w2_s.data_ptr<uint8_t>(), w2_outer.data_ptr<float>(),
            topk_weights.data_ptr<float>(),
            sorted_slots.data_ptr<int32_t>(),
            tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
            d_num_tiles.data_ptr<int32_t>(),
            out_f32.data_ptr<float>(),
            topk, H, I
        );
    } else if ((I & 127) == 0) {
        dim3 g2((H + 63) / 64, grid_tiles);
        moe_w2_hmma_v6_kernel<MODE, 128><<<g2, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(inter_sorted.data_ptr()),
            w2_q.data_ptr<uint8_t>(), w2_s.data_ptr<uint8_t>(), w2_outer.data_ptr<float>(),
            topk_weights.data_ptr<float>(),
            sorted_slots.data_ptr<int32_t>(),
            tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
            d_num_tiles.data_ptr<int32_t>(),
            out_f32.data_ptr<float>(),
            topk, H, I
        );
    } else {
        dim3 g2((H + 63) / 64, grid_tiles);
        moe_w2_hmma_v3_kernel<MODE><<<g2, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(inter_sorted.data_ptr()),
            w2_q.data_ptr<uint8_t>(), w2_s.data_ptr<uint8_t>(), w2_outer.data_ptr<float>(),
            topk_weights.data_ptr<float>(),
            sorted_slots.data_ptr<int32_t>(),
            tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
            d_num_tiles.data_ptr<int32_t>(),
            out_f32.data_ptr<float>(),
            topk, H, I
        );
    }

    int blocks = min(256, (M * H + 255) / 256);
    f32_to_bf16_zero_kernel<<<blocks, 256, 0, stream>>>(
        out_f32.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        active_ptr, M, H
    );
}


template <int MODE>
void launch_verify_v4(
    torch::Tensor x,
    torch::Tensor w13_q, torch::Tensor w13_s, torch::Tensor w13_outer,
    torch::Tensor w2_q,  torch::Tensor w2_s,  torch::Tensor w2_outer,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    double gate_softcap, double up_softcap,
    torch::Tensor sorted_slots,
    torch::Tensor tile_expert, torch::Tensor tile_start, torch::Tensor tile_len,
    torch::Tensor d_num_tiles,
    torch::Tensor inter_sorted,
    torch::Tensor out_f32,
    torch::Tensor out,
    c10::optional<torch::Tensor> d_active_m
) {
    const int M = (int)x.size(0);
    const int H = (int)x.size(1);
    const int E = (int)w13_q.size(0);
    const int topk = (int)topk_ids.size(1);
    const int I = (int)(w13_q.size(1) / 2);
    const int max_tiles = min((int)tile_expert.size(0), min(E, M * topk) + (M * topk) / 4 + 1);
    const int32_t * active_ptr = d_active_m.has_value() ? d_active_m->data_ptr<int32_t>() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    plan_moe_tiles_kernel<4><<<1, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(), active_ptr,
        sorted_slots.data_ptr<int32_t>(),
        tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
        d_num_tiles.data_ptr<int32_t>(),
        M, topk, E, max_tiles
    );

    const int smem_w13 = min(M, 4) * H * 2;
    dim3 g1((I + 15) / 16, max_tiles);
    moe_w13_verify_v4_kernel<MODE><<<g1, 256, smem_w13, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
        w13_q.data_ptr<uint8_t>(), w13_s.data_ptr<uint8_t>(), w13_outer.data_ptr<float>(),
        sorted_slots.data_ptr<int32_t>(),
        tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
        d_num_tiles.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16 *>(inter_sorted.data_ptr()),
        topk, H, I, (float)gate_softcap, (float)up_softcap
    );

    const int smem_w2 = min(M, 4) * I * 2;
    constexpr int W2_ROWS = (MODE == 0) ? 16 : 32;
    dim3 g2((H + W2_ROWS - 1) / W2_ROWS, max_tiles);
    moe_w2_verify_v4_kernel<MODE><<<g2, 256, smem_w2, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(inter_sorted.data_ptr()),
        w2_q.data_ptr<uint8_t>(), w2_s.data_ptr<uint8_t>(), w2_outer.data_ptr<float>(),
        topk_weights.data_ptr<float>(),
        sorted_slots.data_ptr<int32_t>(),
        tile_expert.data_ptr<int32_t>(), tile_start.data_ptr<int32_t>(), tile_len.data_ptr<int32_t>(),
        d_num_tiles.data_ptr<int32_t>(),
        out_f32.data_ptr<float>(),
        topk, H, I
    );

    int blocks = min(256, (M * H + 255) / 256);
    f32_to_bf16_zero_kernel<<<blocks, 256, 0, stream>>>(
        out_f32.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        active_ptr, M, H
    );
}

void mxfp8_to_nvfp4_expert(torch::Tensor src_fp8, torch::Tensor src_ue8m0, double outer_scale, torch::Tensor dst_q, torch::Tensor dst_s) {
    int total_blks = (int)src_fp8.size(0) * ((int)src_fp8.size(1) >> 4);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    mxfp8_to_nvfp4_expert_kernel<<<(total_blks + 255) / 256, 256, 0, stream>>>(
        src_fp8.data_ptr<uint8_t>(), src_ue8m0.data_ptr<uint8_t>(), (float)outer_scale,
        dst_q.data_ptr<uint8_t>(), dst_s.data_ptr<uint8_t>(), (int)src_fp8.size(0), (int)src_fp8.size(1)
    );
}

void nvfp4_to_q3_b16(torch::Tensor src_q, torch::Tensor src_s, torch::Tensor dst_q, torch::Tensor dst_s) {
    int total_blks = (int)src_s.numel();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    nvfp4_to_q3_b16_kernel<<<(total_blks + 255) / 256, 256, 0, stream>>>(
        src_q.data_ptr<uint8_t>(), src_s.data_ptr<uint8_t>(),
        dst_q.data_ptr<uint8_t>(), dst_s.data_ptr<uint8_t>(), total_blks
    );
}

void nvfp4_to_q2_b16(torch::Tensor src_q, torch::Tensor src_s, torch::Tensor dst_q, torch::Tensor dst_s) {
    int total_blks = (int)src_s.numel();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    nvfp4_to_q2_b16_kernel<<<(total_blks + 255) / 256, 256, 0, stream>>>(
        src_q.data_ptr<uint8_t>(), src_s.data_ptr<uint8_t>(),
        dst_q.data_ptr<uint8_t>(), dst_s.data_ptr<uint8_t>(), total_blks
    );
}

__global__ void qwen4_hc_pack_fp8_kernel(
    const __nv_bfloat16* __restrict__ res_hc,  // [T, hc, H]
    uint8_t* __restrict__ pkt,                 // [T, hc*H + hc*4] (8208 B/row for hc=4, H=2048)
    const int32_t * __restrict__ d_active_m,
    int T, int hc, int H
) {
    const int t = blockIdx.x;
    if (d_active_m != nullptr && t >= *d_active_m) return;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const __nv_bfloat16* src = res_hc + ((int64_t)t * hc + s) * H;

    float local_max = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(src[i])));
    }
    // Warp reduce
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    __shared__ float smax[8];
    const int wid = tid >> 5;
    if ((tid & 31) == 0) smax[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (tid < 8) ? smax[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        }
        if (tid == 0) smax[0] = fmaxf(v * (1.0f / 448.0f), 1e-12f);
    }
    __syncthreads();
    const float scale = smax[0];
    const float inv_scale = 1.0f / scale;

    const int64_t stride = ((int64_t)hc * H + (int64_t)hc * 4 + 15) & ~int64_t(15);
    uint8_t* row = pkt + (int64_t)t * stride;
    if (tid == 0) {
        reinterpret_cast<float*>(row + (int64_t)hc * H)[s] = scale;
    }
    uint8_t* dst = row + (int64_t)s * H;
    for (int i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(src[i]) * inv_scale;
        dst[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
    }
}

__global__ void qwen4_hc_unpack_fp8_kernel(
    const uint8_t* __restrict__ pkt,           // [T, hc*H + hc*4]
    __nv_bfloat16* __restrict__ out,           // [T, hc, H]
    const int32_t * __restrict__ d_active_m,
    int T, int hc, int H
) {
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    __nv_bfloat16* dst = out + ((int64_t)t * hc + s) * H;
    if (d_active_m != nullptr && t >= *d_active_m) {
        const __nv_bfloat16 z = __float2bfloat16(0.0f);
        for (int i = tid; i < H; i += blockDim.x) dst[i] = z;
        return;
    }
    const int64_t stride = ((int64_t)hc * H + (int64_t)hc * 4 + 15) & ~int64_t(15);
    const uint8_t* row = pkt + (int64_t)t * stride;
    const float scale = reinterpret_cast<const float*>(row + (int64_t)hc * H)[s];
    const uint8_t* src = row + (int64_t)s * H;
    for (int i = tid; i < H; i += blockDim.x) {
        __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(src[i]), __NV_E4M3);
        float v = __half2float(__half(hr)) * scale;
        dst[i] = __float2bfloat16(v);
    }
}

} // namespace

torch::Tensor qwen4_hc_pack_fp8(torch::Tensor res_hc, c10::optional<torch::Tensor> d_active_m) {
    const int T = (int)res_hc.size(0), hc = (int)res_hc.size(1), H = (int)res_hc.size(2);
    const int64_t stride = ((int64_t)hc * H + (int64_t)hc * 4 + 15) & ~int64_t(15);
    auto pkt = torch::empty({T, stride}, res_hc.options().dtype(torch::kUInt8));
    const int32_t * ap = d_active_m.has_value() ? d_active_m->data_ptr<int32_t>() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 g(T, hc);
    qwen4_hc_pack_fp8_kernel<<<g, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(res_hc.data_ptr()),
        pkt.data_ptr<uint8_t>(), ap, T, hc, H);
    return pkt;
}

torch::Tensor qwen4_hc_unpack_fp8(torch::Tensor pkt, int64_t hc, int64_t H, c10::optional<torch::Tensor> d_active_m) {
    const int T = (int)pkt.size(0);
    auto out = torch::empty({T, hc, H}, pkt.options().dtype(torch::kBFloat16));
    const int32_t * ap = d_active_m.has_value() ? d_active_m->data_ptr<int32_t>() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 g(T, (int)hc);
    qwen4_hc_unpack_fp8_kernel<<<g, 256, 0, stream>>>(
        pkt.data_ptr<uint8_t>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), ap, T, (int)hc, (int)H);
    return out;
}

torch::Tensor qwen4_hc_norm_bf16(torch::Tensor res_hc, torch::Tensor w_norm, double eps, c10::optional<torch::Tensor> d_active_m) {
    const int T = (int)res_hc.size(0), hc = (int)res_hc.size(1), H = (int)res_hc.size(2);
    auto out = torch::empty({T, hc * H}, res_hc.options());
    const int32_t * ap = d_active_m.has_value() ? d_active_m->data_ptr<int32_t>() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    qwen4_hc_norm_kernel<<<T * hc, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(res_hc.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(w_norm.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        ap, T, hc, H, (float)eps);
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> qwen4_hc_silu_split_bf16(torch::Tensor lo_inj, int64_t lr, int64_t hc, c10::optional<torch::Tensor> d_active_m) {
    const int T = (int)lo_inj.size(0);
    auto lo = torch::empty({T, lr}, lo_inj.options());
    auto inj = torch::empty({T, hc}, lo_inj.options());
    const int32_t * ap = d_active_m.has_value() ? d_active_m->data_ptr<int32_t>() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    qwen4_hc_silu_split_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(lo_inj.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(lo.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(inj.data_ptr()),
        ap, T, (int)lr, (int)hc, 1.0f / (float)hc);
    return {lo, inj};
}

torch::Tensor qwen4_hc_post_mix_bf16(torch::Tensor xn_flat, torch::Tensor gate, int64_t hc, c10::optional<torch::Tensor> d_active_m) {
    const int T = (int)xn_flat.size(0), H = (int)(xn_flat.size(1) / hc);
    auto out = torch::empty({T, H}, xn_flat.options());
    const int32_t * ap = d_active_m.has_value() ? d_active_m->data_ptr<int32_t>() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 g((H + 255) / 256, T);
    qwen4_hc_post_mix_kernel<<<g, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(xn_flat.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(gate.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        ap, T, (int)hc, H);
    return out;
}

torch::Tensor qwen4_hc_combine_bf16(torch::Tensor res_hc, torch::Tensor blk, torch::Tensor inj, c10::optional<torch::Tensor> d_active_m) {
    const int T = (int)res_hc.size(0), hc = (int)res_hc.size(1), H = (int)res_hc.size(2);
    auto out = torch::empty_like(res_hc);
    const int32_t * ap = d_active_m.has_value() ? d_active_m->data_ptr<int32_t>() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 g((H + 255) / 256, T);
    qwen4_hc_combine_kernel<<<g, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(res_hc.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(blk.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(inj.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        ap, T, hc, H);
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> qwen4_router_topk8_f32(torch::Tensor logits, c10::optional<torch::Tensor> d_active_m) {
    const int T = (int)logits.size(0), E = (int)logits.size(1);
    auto w = torch::empty({T, 8}, logits.options().dtype(torch::kFloat32));
    auto ids = torch::empty({T, 8}, logits.options().dtype(torch::kInt32));
    const int32_t * ap = d_active_m.has_value() ? d_active_m->data_ptr<int32_t>() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    qwen4_router_topk8_kernel<<<T, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(logits.data_ptr()),
        w.data_ptr<float>(), ids.data_ptr<int32_t>(), ap, T, E);
    return {w, ids};
}

torch::Tensor qwen4_swiglu_bf16(torch::Tensor sh_gu, c10::optional<torch::Tensor> d_active_m) {
    const int T = (int)sh_gu.size(0), I = (int)(sh_gu.size(1) / 2);
    auto out = torch::empty({T, I}, sh_gu.options());
    const int32_t * ap = d_active_m.has_value() ? d_active_m->data_ptr<int32_t>() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 g((I + 255) / 256, T);
    qwen4_swiglu_kernel<<<g, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(sh_gu.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), ap, T, I);
    return out;
}

torch::Tensor qwen4_sh_gate_add_bf16(torch::Tensor cur, torch::Tensor sh_gate_inp, torch::Tensor sh_out, torch::Tensor moe_out, c10::optional<torch::Tensor> d_active_m) {
    const int T = (int)cur.size(0), H = (int)cur.size(1);
    auto out = torch::empty_like(moe_out);
    const int32_t * ap = d_active_m.has_value() ? d_active_m->data_ptr<int32_t>() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    qwen4_sh_gate_add_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(cur.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(sh_gate_inp.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(sh_out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(moe_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), ap, T, H);
    return out;
}

__global__ void qwen4_gdn_norm_sigmoid_kernel(
    const __nv_bfloat16 * __restrict__ raw_out,  // [T, nv, D]
    const __nv_bfloat16 * __restrict__ z,        // [T, nv * D]
    const float * __restrict__ w_norm,           // [D] f32
    __nv_bfloat16 * __restrict__ out,            // [T, nv * D]
    const int32_t * __restrict__ d_active_m,
    int total_rows, int nv, int D, float eps
) {
    const int row = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (row >= total_rows) return;
    if (d_active_m != nullptr && (row / nv) >= *d_active_m) return;
    const int lane = threadIdx.x & 31;
    const __nv_bfloat16 * xr = raw_out + (int64_t)row * D;
    const __nv_bfloat16 * zr = z + (int64_t)row * D;
    __nv_bfloat16 * yr = out + (int64_t)row * D;

    float sumsq = 0.0f;
    for (int d = lane; d < D; d += 32) {
        float v = __bfloat162float(xr[d]);
        sumsq = fmaf(v, v, sumsq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sumsq += __shfl_xor_sync(0xFFFFFFFFu, sumsq, off);
    }
    const float inv = rsqrtf(sumsq / (float)D + eps);
    for (int d = lane; d < D; d += 32) {
        float v = __bfloat162float(xr[d]) * inv * w_norm[d];
        float zv = __bfloat162float(zr[d]);
        float sig = 1.0f / (1.0f + expf(-zv));
        yr[d] = __float2bfloat16(v * sig);
    }
}

torch::Tensor qwen4_gdn_norm_sigmoid_bf16(torch::Tensor raw_out, torch::Tensor z, torch::Tensor w_norm, double eps, c10::optional<torch::Tensor> d_active_m) {
    const int T = (int)raw_out.size(0);
    const int nv = (int)raw_out.size(1);
    const int D = (int)raw_out.size(2);
    const int total_rows = T * nv;
    auto out = torch::empty({T, nv * D}, raw_out.options());
    const int32_t * ap = d_active_m.has_value() ? d_active_m->data_ptr<int32_t>() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const int blocks = (total_rows + 7) / 8;
    qwen4_gdn_norm_sigmoid_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(raw_out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(z.data_ptr()),
        w_norm.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        ap, total_rows, nv, D, (float)eps);
    return out;
}

// Guarded BF16 small-M GEMV (M <= 8, K % 8 == 0): streams each weight row ONCE across M tokens,
// and skips 100% of DRAM reads in <2us when *d_active_m <= 0!
template <int M_FIXED>
__global__ void qwen4_bf16_linear_small_m_kernel(
    const __nv_bfloat16 * __restrict__ x,  // [M, K]
    const __nv_bfloat16 * __restrict__ w,  // [N, K]
    __nv_bfloat16 * __restrict__ out,      // [M, N]
    const int32_t * __restrict__ d_active_m,
    int N, int K
) {
    const int active_m = (d_active_m != nullptr) ? *d_active_m : M_FIXED;
    if (active_m <= 0) return;

    extern __shared__ uint4 smem_x[];
    const int n_vec = K >> 3; // 8 BF16 per uint4
    const uint4 * x_v = reinterpret_cast<const uint4 *>(x);
    const int total_vec = M_FIXED * n_vec;
    for (int i = threadIdx.x; i < total_vec; i += blockDim.x) {
        smem_x[i] = x_v[i];
    }
    __syncthreads();

    const int hw_id   = threadIdx.x >> 4; // 0..15 (16 output rows/CTA)
    const int hw_lane = threadIdx.x & 15; // 0..15 (16 lanes/row, 256B coalesced)
    const int r = blockIdx.x * 16 + hw_id;
    if (r >= N) return;

    const uint4 * w_row = reinterpret_cast<const uint4 *>(w + (int64_t)r * K);
    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    for (int k = hw_lane; k < n_vec; k += 16) {
        const uint4 wv = w_row[k];
        const __nv_bfloat162 * wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
        float2 wf0 = __bfloat1622float2(wb[0]);
        float2 wf1 = __bfloat1622float2(wb[1]);
        float2 wf2 = __bfloat1622float2(wb[2]);
        float2 wf3 = __bfloat1622float2(wb[3]);
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            const uint4 xv = smem_x[m * n_vec + k];
            const __nv_bfloat162 * xb = reinterpret_cast<const __nv_bfloat162 *>(&xv);
            float2 xf0 = __bfloat1622float2(xb[0]);
            float2 xf1 = __bfloat1622float2(xb[1]);
            float2 xf2 = __bfloat1622float2(xb[2]);
            float2 xf3 = __bfloat1622float2(xb[3]);
            acc[m] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc[m]));
            acc[m] = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc[m]));
            acc[m] = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc[m]));
            acc[m] = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc[m]));
        }
    }
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        float v = subwarp_reduce_sum<16>(acc[m]);
        if (hw_lane == 0 && m < active_m) {
            out[(int64_t)m * N + r] = __float2bfloat16(v);
        }
    }
}

torch::Tensor qwen4_bf16_linear_small_m(torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> d_active_m) {
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)w.size(0);
    TORCH_CHECK(M >= 1 && M <= 8 && (K & 7) == 0 && M * K * 2 <= 48000);
    auto out = torch::empty({M, N}, x.options());
    const int32_t * ap = d_active_m.has_value() ? d_active_m->data_ptr<int32_t>() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const int grid = (N + 15) / 16;
    const size_t smem = (size_t)M * (size_t)K * 2;
    const auto * xp = reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr());
    const auto * wp = reinterpret_cast<const __nv_bfloat16 *>(w.data_ptr());
    auto * op = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
    switch (M) {
        case 1: qwen4_bf16_linear_small_m_kernel<1><<<grid, 256, smem, stream>>>(xp, wp, op, ap, N, K); break;
        case 2: qwen4_bf16_linear_small_m_kernel<2><<<grid, 256, smem, stream>>>(xp, wp, op, ap, N, K); break;
        case 3: qwen4_bf16_linear_small_m_kernel<3><<<grid, 256, smem, stream>>>(xp, wp, op, ap, N, K); break;
        case 4: qwen4_bf16_linear_small_m_kernel<4><<<grid, 256, smem, stream>>>(xp, wp, op, ap, N, K); break;
        case 5: qwen4_bf16_linear_small_m_kernel<5><<<grid, 256, smem, stream>>>(xp, wp, op, ap, N, K); break;
        case 6: qwen4_bf16_linear_small_m_kernel<6><<<grid, 256, smem, stream>>>(xp, wp, op, ap, N, K); break;
        case 7: qwen4_bf16_linear_small_m_kernel<7><<<grid, 256, smem, stream>>>(xp, wp, op, ap, N, K); break;
        case 8: qwen4_bf16_linear_small_m_kernel<8><<<grid, 256, smem, stream>>>(xp, wp, op, ap, N, K); break;
    }
    return out;
}


// ============================================================================
// 5. Q4_0 SHORTLIST LM_HEAD LOGITS (~12us for K_cand=64 vs 5.2ms full 248K!)
//    + ZERO-COPY FUSED SPLIT-VERIFY GDN CHUNK KERNELS (-99 MiB DRAM/round!)
// ============================================================================

__global__ void qwen4_q4_0_shortlist_logits_kernel(
    const uint4 * __restrict__ qs,             // [V, nb32] aligned Q4_0 blocks (16B/32w)
    const __half * __restrict__ scales,        // [V, nb32] FP16 block scales
    const __nv_bfloat16 * __restrict__ x,      // [M, K]
    const int32_t * __restrict__ cand_ids,     // [M, K_cand]
    float * __restrict__ out,                  // [M, K_cand]
    const int32_t * __restrict__ d_active_m,
    int M, int K_cand, int K, int V
) {
    const int tok = blockIdx.y;
    if (d_active_m != nullptr && tok >= *d_active_m) return;
    if (tok >= M) return;

    const int nb32 = K >> 5;
    // Match Q4Linear (quantize_q8_32_v2_bf16 + q4_0_mmvq_bf16) bit-for-bit in smem:
    // sm_qlo[nb32] (uint4), sm_qhi[nb32] (uint4), sm_db[nb32] (float2) => 40B * nb32.
    extern __shared__ uint8_t smem_sl_raw[];
    uint4 * sm_qlo = reinterpret_cast<uint4 *>(smem_sl_raw);
    uint4 * sm_qhi = sm_qlo + nb32;
    float2 * sm_db = reinterpret_cast<float2 *>(sm_qhi + nb32);

    const uint4 * x_u4 = reinterpret_cast<const uint4 *>(x + (int64_t)tok * K);
    for (int sb = threadIdx.x; sb < nb32; sb += blockDim.x) {
        float f[32];
        float amax = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint4 v_u4 = __ldg(x_u4 + sb * 4 + g);
            const __nv_bfloat162 * bp = reinterpret_cast<const __nv_bfloat162 *>(&v_u4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 p = __bfloat1622float2(bp[i]);
                f[g * 8 + 2 * i + 0] = p.x;
                f[g * 8 + 2 * i + 1] = p.y;
                amax = fmaxf(amax, fmaxf(fabsf(p.x), fabsf(p.y)));
            }
        }
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax == 0.0f) ? 0.0f : (127.0f / amax);
        int sum_q = 0;
        uint32_t words[8];
        #pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            int q0 = max(-127, min(127, __float2int_rn(f[wi * 4 + 0] * inv_d)));
            int q1 = max(-127, min(127, __float2int_rn(f[wi * 4 + 1] * inv_d)));
            int q2 = max(-127, min(127, __float2int_rn(f[wi * 4 + 2] * inv_d)));
            int q3 = max(-127, min(127, __float2int_rn(f[wi * 4 + 3] * inv_d)));
            sum_q += q0 + q1 + q2 + q3;
            words[wi] = ((uint32_t)(uint8_t)(int8_t)q0)
                      | (((uint32_t)(uint8_t)(int8_t)q1) << 8)
                      | (((uint32_t)(uint8_t)(int8_t)q2) << 16)
                      | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
        }
        sm_qlo[sb] = make_uint4(words[0], words[1], words[2], words[3]);
        sm_qhi[sb] = make_uint4(words[4], words[5], words[6], words[7]);
        sm_db[sb]  = make_float2(d, -8.0f * d * (float)sum_q);
    }
    __syncthreads();

    const int wid = threadIdx.x >> 5;  // 0..3 (4 candidates/CTA)
    const int lane = threadIdx.x & 31; // 0..31
    const int c = blockIdx.x * 4 + wid;
    if (c >= K_cand) return;

    const int32_t vid = cand_ids[(int64_t)tok * K_cand + c];
    if (vid < 0 || vid >= V) {
        if (lane == 0) out[(int64_t)tok * K_cand + c] = -1e30f;
        return;
    }

    const int64_t row_off = (int64_t)vid * nb32;
    float acc = 0.0f;
    for (int sb = lane; sb < nb32; sb += 32) {
        const uint4 w = __ldg(qs + row_off + sb);
        const float d0 = __half2float(__ldg(scales + row_off + sb));
        const uint4 a0 = sm_qlo[sb];
        const uint4 a1 = sm_qhi[sb];
        const float2 db = sm_db[sb];
        int s0 = 0;
        s0 = __dp4a((int)(w.x & 0x0F0F0F0Fu), (int)a0.x, s0);
        s0 = __dp4a((int)(w.y & 0x0F0F0F0Fu), (int)a0.y, s0);
        s0 = __dp4a((int)(w.z & 0x0F0F0F0Fu), (int)a0.z, s0);
        s0 = __dp4a((int)(w.w & 0x0F0F0F0Fu), (int)a0.w, s0);
        s0 = __dp4a((int)((w.x >> 4) & 0x0F0F0F0Fu), (int)a1.x, s0);
        s0 = __dp4a((int)((w.y >> 4) & 0x0F0F0F0Fu), (int)a1.y, s0);
        s0 = __dp4a((int)((w.z >> 4) & 0x0F0F0F0Fu), (int)a1.z, s0);
        s0 = __dp4a((int)((w.w >> 4) & 0x0F0F0F0Fu), (int)a1.w, s0);
        acc = __fmaf_rn(d0, __fmaf_rn(db.x, (float)s0, db.y), acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        out[(int64_t)tok * K_cand + c] = __bfloat162float(__float2bfloat16(acc));
    }
}

torch::Tensor qwen4_q4_0_shortlist_logits_f32(
    torch::Tensor qs, torch::Tensor scales, torch::Tensor x, torch::Tensor cand_ids,
    int64_t vocab_size, c10::optional<torch::Tensor> d_active_m
) {
    const int M = (int)x.size(0);
    const int K = (int)x.size(1);
    const int K_cand = (int)cand_ids.size(1);
    const int nb32 = K >> 5;
    const size_t smem_bytes = (size_t)nb32 * (2 * sizeof(uint4) + sizeof(float2));
    TORCH_CHECK((K & 31) == 0 && smem_bytes <= 48000);
    auto out = torch::zeros({M, K_cand}, x.options().dtype(torch::kFloat32));
    const int32_t * ap = d_active_m.has_value() ? d_active_m->data_ptr<int32_t>() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 grid((K_cand + 3) / 4, M);
    qwen4_q4_0_shortlist_logits_kernel<<<grid, 128, smem_bytes, stream>>>(
        reinterpret_cast<const uint4 *>(qs.data_ptr()),
        reinterpret_cast<const __half *>(scales.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
        cand_ids.data_ptr<int32_t>(),
        out.data_ptr<float>(),
        ap, M, K_cand, K, (int)vocab_size
    );
    return out;
}

__global__ void qwen4_gdn_spec_chunk_conv_kernel(
    const __nv_bfloat16 * __restrict__ qkv,           // [T, channels]
    const float * __restrict__ conv_w,                // [channels, 4]
    const __nv_bfloat16 * __restrict__ conv_state_in, // [R_in, 3, channels]
    __nv_bfloat16 * __restrict__ conv_state_out,      // optional [B, 3, channels]
    __nv_bfloat16 * __restrict__ out,                 // [T, channels]
    __nv_bfloat16 * __restrict__ rec_x,               // [B, max_w, channels]
    const int * __restrict__ cu_seqlens,
    const int * __restrict__ state_idx_in,
    int64_t stride_qkv_t,
    int64_t stride_cs_in_r,
    int64_t stride_cs_out_r,
    int channels, int max_w, int step_offset
) {
    const int req = blockIdx.y;
    const int idx = (blockIdx.x * 160 + threadIdx.x) * 2;
    if (idx >= channels) return;
    const int q_start = cu_seqlens[req];
    const int q_end   = cu_seqlens[req + 1];
    if (q_end <= q_start) return;
    const int srow = state_idx_in[req];
    if (srow < 0) return;

    const float4 wa = __ldg(reinterpret_cast<const float4 *>(conv_w + (int64_t)idx * 4));
    const float4 wb = __ldg(reinterpret_cast<const float4 *>(conv_w + (int64_t)(idx + 1) * 4));
    const __nv_bfloat16 * cs = conv_state_in + (int64_t)srow * stride_cs_in_r;
    float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(cs + 0 * channels + idx));
    float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(cs + 1 * channels + idx));
    float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(cs + 2 * channels + idx));

    int step = 0;
    for (int tok = q_start; tok < q_end; ++tok) {
        const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162 *>(qkv + (int64_t)tok * stride_qkv_t + idx);
        *reinterpret_cast<__nv_bfloat162 *>(rec_x + ((int64_t)req * max_w + step_offset + step) * channels + idx) = x2;
        const float2 x = __bfloat1622float2(x2);
        float ya = s0.x * wa.x + s1.x * wa.y + s2.x * wa.z + x.x * wa.w;
        float yb = s0.y * wb.x + s1.y * wb.y + s2.y * wb.z + x.y * wb.w;
        ya = ya / (1.0f + __expf(-ya));
        yb = yb / (1.0f + __expf(-yb));
        *reinterpret_cast<__nv_bfloat162 *>(out + (int64_t)tok * channels + idx) = __floats2bfloat162_rn(ya, yb);
        s0 = s1;
        s1 = s2;
        s2 = x;
        step += 1;
    }
    if (conv_state_out != nullptr) {
        __nv_bfloat16 * cso = conv_state_out + (int64_t)req * stride_cs_out_r;
        *reinterpret_cast<__nv_bfloat162 *>(cso + 0 * channels + idx) = __float22bfloat162_rn(s0);
        *reinterpret_cast<__nv_bfloat162 *>(cso + 1 * channels + idx) = __float22bfloat162_rn(s1);
        *reinterpret_cast<__nv_bfloat162 *>(cso + 2 * channels + idx) = __float22bfloat162_rn(s2);
    }
}

__device__ __forceinline__ float gdn_warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__launch_bounds__(256, 2)
__global__ void qwen4_gdn_spec_chunk_recurrent_kernel(
    const __nv_bfloat16 * __restrict__ conv_qkv,
    const __nv_bfloat16 * __restrict__ alpha_p,
    const __nv_bfloat16 * __restrict__ beta_p,
    const float * __restrict__ dt_bias_p,
    const float * __restrict__ ssm_a_p,
    const __nv_bfloat16 * __restrict__ ssm_state_in,
    __nv_bfloat16 * __restrict__ ssm_state_out,
    __nv_bfloat16 * __restrict__ out_p,
    float * __restrict__ rec_k,
    float * __restrict__ rec_delta,
    float * __restrict__ rec_decay,
    const int * __restrict__ cu_seqlens,
    const int * __restrict__ state_idx_in,
    int64_t stride_qkv_t,
    int64_t stride_a_t,
    int64_t stride_b_t,
    int64_t stride_in_r,
    int64_t stride_out_r,
    int64_t stride_st_h,
    int num_k_heads, int num_v_heads,
    int max_w, int step_offset,
    float q_scale, float eps
) {
    const int req = blockIdx.y;
    const int hv  = blockIdx.x;
    const int q_start = cu_seqlens[req];
    const int q_end   = cu_seqlens[req + 1];
    const int W = q_end - q_start;
    if (W <= 0) return;
    const int srow = state_idx_in[req];
    if (srow < 0) return;

    const int tid = threadIdx.x;
    const int tx  = tid & 63;
    const int ty  = tid >> 6;
    const int hk  = hv % num_k_heads;

    __shared__ float sm_q[16][128];
    __shared__ float sm_k[16][128];
    __shared__ float sm_qsq[16][4];
    __shared__ float sm_ksq[16][4];
    __shared__ float sm_dec[16];
    __shared__ float sm_beta[16];
    __shared__ float sm_vp0[4][64];
    __shared__ float sm_vp1[4][64];
    __shared__ float sm_o0[4][64];
    __shared__ float sm_o1[4][64];

    const float dt_b = dt_bias_p[hv];
    const float a_val = ssm_a_p[hv];
    const int k_base = num_k_heads * 128;
    const int v_base = 2 * num_k_heads * 128;

    for (int step = 0; step < W; ++step) {
        const int tok = q_start + step;
        const __nv_bfloat16 * row_qkv = conv_qkv + (int64_t)tok * stride_qkv_t;
        if (tid < 128) {
            float qv = __bfloat162float(__ldg(row_qkv + hk * 128 + tid));
            sm_q[step][tid] = qv;
            float sq = gdn_warp_reduce_sum(qv * qv);
            if ((tid & 31) == 0) sm_qsq[step][tid >> 5] = sq;
        } else {
            int ki = tid - 128;
            float kv = __bfloat162float(__ldg(row_qkv + k_base + hk * 128 + ki));
            sm_k[step][ki] = kv;
            float sq = gdn_warp_reduce_sum(kv * kv);
            if ((ki & 31) == 0) sm_ksq[step][ki >> 5] = sq;
        }
    }
    if (tid < W) {
        const int tok = q_start + tid;
        float ar = __bfloat162float(alpha_p[(int64_t)tok * stride_a_t + hv]);
        float br = __bfloat162float(beta_p[(int64_t)tok * stride_b_t + hv]);
        float xsp = ar + dt_b;
        float sp = (xsp > 20.0f) ? xsp : __logf(1.0f + __expf(xsp));
        float dec = __expf(sp * a_val);
        sm_dec[tid] = dec;
        sm_beta[tid] = 1.0f / (1.0f + __expf(-br));
        rec_decay[((int64_t)req * max_w + step_offset + tid) * num_v_heads + hv] = dec;
    }
    __syncthreads();

    for (int step = 0; step < W; ++step) {
        if (tid < 128) {
            float qinv = rsqrtf(sm_qsq[step][0] + sm_qsq[step][1] + sm_qsq[step][2] + sm_qsq[step][3] + eps) * q_scale;
            sm_q[step][tid] *= qinv;
        } else {
            int ki = tid - 128;
            float kinv = rsqrtf(sm_ksq[step][0] + sm_ksq[step][1] + sm_ksq[step][2] + sm_ksq[step][3] + eps);
            float kn = sm_k[step][ki] * kinv;
            sm_k[step][ki] = kn;
            if (hv < num_k_heads) {
                rec_k[(((int64_t)req * max_w + step_offset + step) * num_k_heads + hk) * 128 + ki] = kn;
            }
        }
    }

    const uint32_t * st_base = reinterpret_cast<const uint32_t *>(
        ssm_state_in + (int64_t)srow * stride_in_r + (int64_t)hv * stride_st_h + (int64_t)(ty * 32) * 128
    ) + tx;
    float h0[32], h1[32];
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        uint32_t raw;
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(raw) : "l"(st_base + k * 64));
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw));
        h0[k] = f.x;
        h1[k] = f.y;
    }
    __syncthreads();

    for (int step = 0; step < W; ++step) {
        const int tok = q_start + step;
        const float decay = sm_dec[step];
        const float beta  = sm_beta[step];
        const float * kp = &sm_k[step][ty * 32];
        const float * qp = &sm_q[step][ty * 32];

        float vp0 = 0.0f, vp1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float kv = kp[k];
            h0[k] *= decay;
            h1[k] *= decay;
            vp0 = __fmaf_rn(h0[k], kv, vp0);
            vp1 = __fmaf_rn(h1[k], kv, vp1);
        }
        sm_vp0[ty][tx] = vp0;
        sm_vp1[ty][tx] = vp1;
        __syncthreads();

        float v_pred0 = sm_vp0[0][tx] + sm_vp0[1][tx] + sm_vp0[2][tx] + sm_vp0[3][tx];
        float v_pred1 = sm_vp1[0][tx] + sm_vp1[1][tx] + sm_vp1[2][tx] + sm_vp1[3][tx];

        const __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162 *>(
            conv_qkv + (int64_t)tok * stride_qkv_t + v_base + hv * 128 + 2 * tx
        );
        float2 vf = __bfloat1622float2(v2);
        float d0 = beta * (vf.x - v_pred0);
        float d1 = beta * (vf.y - v_pred1);

        if (ty == 0) {
            float * rd = rec_delta + (((int64_t)req * max_w + step_offset + step) * num_v_heads + hv) * 128 + 2 * tx;
            rd[0] = d0;
            rd[1] = d1;
        }

        float o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float kv = kp[k];
            float qv = qp[k];
            h0[k] = __fmaf_rn(kv, d0, h0[k]);
            h1[k] = __fmaf_rn(kv, d1, h1[k]);
            o0 = __fmaf_rn(h0[k], qv, o0);
            o1 = __fmaf_rn(h1[k], qv, o1);
        }
        sm_o0[ty][tx] = o0;
        sm_o1[ty][tx] = o1;
        __syncthreads();

        if (ty == 0) {
            float out0 = sm_o0[0][tx] + sm_o0[1][tx] + sm_o0[2][tx] + sm_o0[3][tx];
            float out1 = sm_o1[0][tx] + sm_o1[1][tx] + sm_o1[2][tx] + sm_o1[3][tx];
            *reinterpret_cast<__nv_bfloat162 *>(out_p + ((int64_t)tok * num_v_heads + hv) * 128 + 2 * tx) =
                __floats2bfloat162_rn(out0, out1);
        }
    }

    if (ssm_state_out != nullptr) {
        uint32_t * st_out = reinterpret_cast<uint32_t *>(
            ssm_state_out + (int64_t)req * stride_out_r + (int64_t)hv * stride_st_h + (int64_t)(ty * 32) * 128
        ) + tx;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            __nv_bfloat162 b2 = __floats2bfloat162_rn(h0[k], h1[k]);
            uint32_t raw = *reinterpret_cast<const uint32_t *>(&b2);
            asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(st_out + k * 64), "r"(raw));
        }
    }
}

void qwen4_gdn_spec_chunk_conv_cuda(
    torch::Tensor qkv, torch::Tensor conv_w,
    torch::Tensor conv_state_in, c10::optional<torch::Tensor> conv_state_out,
    torch::Tensor out, torch::Tensor rec_x,
    torch::Tensor cu_seqlens_q, torch::Tensor state_indices_in,
    int64_t layer_slot, int64_t step_offset
) {
    const int B = (int)state_indices_in.size(0);
    const int channels = (int)out.size(1);
    const bool stacked = rec_x.dim() == 4;
    const int max_w = (int)(stacked ? rec_x.size(2) : rec_x.size(1));
    __nv_bfloat16 * rx_ptr = reinterpret_cast<__nv_bfloat16 *>(rec_x.data_ptr())
        + (stacked ? layer_slot * rec_x.stride(0) : 0);
    __nv_bfloat16 * cso_ptr = conv_state_out.has_value()
        ? reinterpret_cast<__nv_bfloat16 *>(conv_state_out->data_ptr())
        : nullptr;
    const int64_t stride_out_r = conv_state_out.has_value() ? conv_state_out->stride(0) : 0;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)((channels + 319) / 320), (unsigned)B);
    qwen4_gdn_spec_chunk_conv_kernel<<<grid, 160, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(qkv.data_ptr()),
        conv_w.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16 *>(conv_state_in.data_ptr()),
        cso_ptr,
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        rx_ptr,
        cu_seqlens_q.data_ptr<int>(),
        state_indices_in.data_ptr<int>(),
        qkv.stride(0), conv_state_in.stride(0), stride_out_r,
        channels, max_w, (int)step_offset
    );
}

void qwen4_gdn_spec_chunk_recurrent_cuda(
    torch::Tensor conv_qkv, torch::Tensor alpha, torch::Tensor beta,
    torch::Tensor dt_bias, torch::Tensor ssm_a,
    torch::Tensor ssm_state_in, c10::optional<torch::Tensor> ssm_state_out,
    torch::Tensor out, torch::Tensor rec_k, torch::Tensor rec_delta, torch::Tensor rec_decay,
    torch::Tensor cu_seqlens_q, torch::Tensor state_indices_in,
    int64_t num_k_heads, int64_t num_v_heads, double q_scale, double eps,
    int64_t layer_slot, int64_t step_offset
) {
    const int B = (int)state_indices_in.size(0);
    const bool stacked = rec_k.dim() == 5;
    const int max_w = (int)(stacked ? rec_k.size(2) : rec_k.size(1));
    float * rk_ptr = rec_k.data_ptr<float>() + (stacked ? layer_slot * rec_k.stride(0) : 0);
    float * rd_ptr = rec_delta.data_ptr<float>() + (stacked ? layer_slot * rec_delta.stride(0) : 0);
    float * ry_ptr = rec_decay.data_ptr<float>() + (stacked ? layer_slot * rec_decay.stride(0) : 0);
    __nv_bfloat16 * sto_ptr = ssm_state_out.has_value()
        ? reinterpret_cast<__nv_bfloat16 *>(ssm_state_out->data_ptr())
        : nullptr;
    const int64_t stride_out_r = ssm_state_out.has_value() ? ssm_state_out->stride(0) : 0;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 grid((unsigned)num_v_heads, (unsigned)B);
    qwen4_gdn_spec_chunk_recurrent_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(conv_qkv.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(alpha.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(beta.data_ptr()),
        dt_bias.data_ptr<float>(),
        ssm_a.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16 *>(ssm_state_in.data_ptr()),
        sto_ptr,
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        rk_ptr, rd_ptr, ry_ptr,
        cu_seqlens_q.data_ptr<int>(),
        state_indices_in.data_ptr<int>(),
        conv_qkv.stride(0), alpha.stride(0), beta.stride(0),
        ssm_state_in.stride(0), stride_out_r, ssm_state_in.stride(1),
        (int)num_k_heads, (int)num_v_heads, max_w, (int)step_offset,
        (float)q_scale, (float)eps
    );
}


// Zero-workspace 2-pass top-63 extractor over V=248320 BF16 logits (~25us, 4 KiB scratch vs 77 MiB CUB!).
__global__ void qwen4_vocab_top63_stage1_kernel(
    const __nv_bfloat16 * __restrict__ logits, // [V]
    float * __restrict__ cand_vals,            // [512] (32 CTAs x 8 warps x 2)
    int32_t * __restrict__ cand_ids,           // [512]
    int V
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float v0 = -1e30f, v1 = -1e30f;
    int32_t i0 = -1, i1 = -1;
    for (int idx = tid; idx < V; idx += stride) {
        float v = __bfloat162float(logits[idx]);
        if (v > v0) {
            v1 = v0; i1 = i0;
            v0 = v;  i0 = idx;
        } else if (v > v1) {
            v1 = v;  i1 = idx;
        }
    }
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int out_base = (blockIdx.x * 8 + wid) * 2;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        float mv = v0;
        int32_t mi = i0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) {
            cand_vals[out_base + k] = mv;
            cand_ids[out_base + k]  = mi;
        }
        if (i0 == mi) { v0 = v1; i0 = i1; v1 = -1e30f; i1 = -1; }
    }
}

__global__ void qwen4_vocab_top63_stage2_kernel(
    const float * __restrict__ cand_vals,  // [512]
    const int32_t * __restrict__ cand_ids, // [512]
    int32_t * __restrict__ out_ids         // [63]
) {
    const int tid = threadIdx.x; // 0..255
    float v0 = cand_vals[tid];
    int32_t i0 = cand_ids[tid];
    float v1 = cand_vals[tid + 256];
    int32_t i1 = cand_ids[tid + 256];
    if (v1 > v0) {
        float tv = v0; v0 = v1; v1 = tv;
        int32_t ti = i0; i0 = i1; i1 = ti;
    }
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    __shared__ float sw_v[8];
    __shared__ int32_t sw_i[8];

    for (int k = 0; k < 63; ++k) {
        float mv = v0;
        int32_t mi = i0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, mv, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) { sw_v[wid] = mv; sw_i[wid] = mi; }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? sw_v[lane] : -1e30f;
            int32_t bi = (lane < 8) ? sw_i[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                sw_i[0] = bi;
                out_ids[k] = bi;
            }
        }
        __syncthreads();
        const int32_t win = sw_i[0];
        if (i0 == win) { v0 = v1; i0 = i1; v1 = -1e30f; i1 = -1; }
    }
}

void qwen4_vocab_top63_i32(
    torch::Tensor logits, torch::Tensor scratch_vals, torch::Tensor scratch_ids, torch::Tensor out_ids
) {
    const int V = (int)logits.numel();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    qwen4_vocab_top63_stage1_kernel<<<32, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(logits.data_ptr()),
        scratch_vals.data_ptr<float>(),
        scratch_ids.data_ptr<int32_t>(),
        V
    );
    qwen4_vocab_top63_stage2_kernel<<<1, 256, 0, stream>>>(
        scratch_vals.data_ptr<float>(),
        scratch_ids.data_ptr<int32_t>(),
        out_ids.data_ptr<int32_t>()
    );
}


__global__ void qwen4_shortlist_early_reject_kernel(
    const float * __restrict__ sl_logits,    // [2, K_cand]
    const int32_t * __restrict__ cand_ids,   // [2, K_cand]
    const float * __restrict__ p_draft,      // [2]
    const bool * __restrict__ valid_draft,   // [2]
    const int64_t * __restrict__ seed_bits,  // [1]
    const int64_t * __restrict__ rng_offset, // [1]
    const float * __restrict__ params,       // [6]: temp, top_p, min_p, rep, pres, freq
    const int32_t * __restrict__ top_k_p,    // [1]
    const int32_t * __restrict__ grammar_p,  // [1]
    const int32_t * __restrict__ t_len_p,    // [1]
    const int32_t * __restrict__ alive_in,   // [1]
    int32_t * __restrict__ alive_out,        // [1]
    int mc, int K_cand, int ci, float margin
) {
    if (threadIdx.x != 0) return;

    if (*alive_in <= 0 || *t_len_p <= mc * ci + mc) {
        *alive_out = 0;
        return;
    }

    const float temp  = params[0];
    const float top_p = params[1];
    const float min_p = params[2];
    const float rep   = params[3];
    const float pres  = params[4];
    const float freq  = params[5];
    const int32_t top_k = *top_k_p;
    const int32_t gram  = *grammar_p;

    const bool neutral_pen = (rep == 1.0f) && (pres == 0.0f) && (freq == 0.0f) && (gram == 0);
    if (!neutral_pen) {
        *alive_out = 1;
        return;
    }

    const bool is_greedy = (temp <= 1e-3f);
    const bool can_stoch = (!is_greedy) && (temp > 0.0f) && (top_p > 0.0f) && (min_p == 0.0f);

    float u_pair[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (can_stoch) {
        curandStatePhilox4_32_10_t st;
        curand_init(
            static_cast<unsigned long long>(seed_bits[0]),
            0ULL,
            static_cast<unsigned long long>(rng_offset[0]),
            &st
        );
        for (int p = 0; p < mc * ci; ++p) {
            (void)curand_uniform(&st);
        }
        for (int t = 0; t < mc; ++t) {
            u_pair[t] = curand_uniform(&st);
        }
    }

    const int K = (K_cand > 64) ? 64 : K_cand;
    float w_buf[64];
    bool rejected = false;

    for (int t = 0; t < mc && !rejected; ++t) {
        if (!valid_draft[t]) continue;
        const float * row_l = sl_logits + t * K_cand;
        const int32_t * row_id = cand_ids + t * K_cand;
        const int32_t d_id = row_id[0];
        const float L_d = row_l[0];

        int n_better = 0;
        int n_w = 0;
        w_buf[n_w++] = 1.0f; // draft token itself: exp((L_true[d] - L_true[d])/T) == 1.0

        const float inv_t = can_stoch ? (1.0f / temp) : 0.0f;
        for (int j = 1; j < K; ++j) {
            const int32_t vid = row_id[j];
            if (vid < 0 || vid == d_id) continue;
            // Deduplicate against earlier shortlist rivals (rare, safe O(K) only when needed)
            bool dup = false;
            for (int q = 1; q < j; ++q) {
                if (row_id[q] == vid) { dup = true; break; }
            }
            if (dup) continue;
            const float lj = row_l[j];
            if (lj > L_d + margin) {
                n_better += 1;
            }
            if (can_stoch) {
                float diff = (lj - L_d - margin) * inv_t;
                if (diff > 60.0f) diff = 60.0f;
                if (diff < -60.0f) diff = -60.0f;
                w_buf[n_w++] = __expf(diff);
            }
        }

        // Rule A: Greedy or exact Top-K exclusion
        if (is_greedy && n_better >= 1) {
            rejected = true;
            break;
        }
        if (top_k > 0 && top_k < K && n_better >= top_k) {
            rejected = true;
            break;
        }

        // Rule B: Exact stochastic rejection u_t * p_draft > q_upper
        if (can_stoch) {
            const float pd = p_draft[t];
            if (pd > 0.0f) {
                int k_eff = (top_k > 0 && top_k < n_w) ? top_k : n_w;
                float inv_q_lo = 0.0f;
                if (k_eff >= n_w) {
                    for (int j = 0; j < n_w; ++j) inv_q_lo += w_buf[j];
                } else {
                    // Sum top k_eff values of w_buf (guaranteed <= Z_true_topk / exp(L_true[d]/T))
                    for (int pick = 0; pick < k_eff; ++pick) {
                        int best = pick;
                        float bv = w_buf[pick];
                        for (int j = pick + 1; j < n_w; ++j) {
                            if (w_buf[j] > bv) { bv = w_buf[j]; best = j; }
                        }
                        if (best != pick) {
                            w_buf[best] = w_buf[pick];
                            w_buf[pick] = bv;
                        }
                        inv_q_lo += bv;
                    }
                }
                const float denom = top_p * inv_q_lo;
                const float q_upper = (denom > 1.0f) ? (1.0f / denom) : 1.0f;
                if (q_upper < pd && (u_pair[t] * pd > q_upper + 1e-4f)) {
                    rejected = true;
                    break;
                }
            }
        }
    }

    *alive_out = rejected ? 0 : 1;
}

torch::Tensor qwen4_shortlist_early_reject_i32(
    torch::Tensor sl_logits,
    torch::Tensor cand_ids,
    torch::Tensor p_draft,
    torch::Tensor valid_draft,
    torch::Tensor seed_bits,
    torch::Tensor rng_offset,
    torch::Tensor params,
    torch::Tensor top_k,
    torch::Tensor grammar_en,
    torch::Tensor t_len,
    torch::Tensor alive_in,
    int64_t ci,
    double margin
) {
    auto alive_out = torch::empty({1}, alive_in.options().dtype(torch::kInt32));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    qwen4_shortlist_early_reject_kernel<<<1, 32, 0, stream>>>(
        sl_logits.data_ptr<float>(),
        cand_ids.data_ptr<int32_t>(),
        p_draft.data_ptr<float>(),
        valid_draft.data_ptr<bool>(),
        seed_bits.data_ptr<int64_t>(),
        rng_offset.data_ptr<int64_t>(),
        params.data_ptr<float>(),
        top_k.data_ptr<int32_t>(),
        grammar_en.data_ptr<int32_t>(),
        t_len.data_ptr<int32_t>(),
        alive_in.data_ptr<int32_t>(),
        alive_out.data_ptr<int32_t>(),
        (int)sl_logits.size(0),
        (int)sl_logits.size(1),
        (int)ci,
        (float)margin
    );
    return alive_out;
}


// ============================================================================
// INT8 blk32 PACKED GDN RECURRENT STATE KERNELS (0.80 MiB/layer vs 1.50 MiB, 1.88x smaller!)
// Layout per (row, hv): int8[136, 128] = 17,408 B:
//   bytes [0..16383]:     int8 q[128][128]  (row-major [k, v], symmetric [-127, 127])
//   bytes [16384..17407]: __half scale[4][128] (per-(k_blk32, v) FP16 scale, ZERO syncthreads!)
// ============================================================================

__device__ __forceinline__ void gdn_i8_load_tile(
    const int8_t * __restrict__ head_base, int ty, int tx, float h0[32], float h1[32]
) {
    const __half2 sh = *reinterpret_cast<const __half2 *>(head_base + 16384 + ty * 256 + tx * 4);
    const float2 sf = __half22float2(sh);
    const uint16_t * qp = reinterpret_cast<const uint16_t *>(head_base + (ty * 32) * 128 + tx * 2);
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        uint16_t raw;
        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(raw) : "l"(qp + k * 64));
        const int8_t q0 = static_cast<int8_t>(raw & 0xFFu);
        const int8_t q1 = static_cast<int8_t>(raw >> 8);
        h0[k] = static_cast<float>(q0) * sf.x;
        h1[k] = static_cast<float>(q1) * sf.y;
    }
}

__device__ __forceinline__ void gdn_i8_store_tile(
    int8_t * __restrict__ head_base, int ty, int tx, const float h0[32], const float h1[32]
) {
    float amax0 = 0.0f, amax1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        amax0 = fmaxf(amax0, fabsf(h0[k]));
        amax1 = fmaxf(amax1, fabsf(h1[k]));
    }
    const float sc0 = (amax0 > 0.0f) ? fmaxf(amax0 * (1.0f / 127.0f), 1e-7f) : 0.0f;
    const float sc1 = (amax1 > 0.0f) ? fmaxf(amax1 * (1.0f / 127.0f), 1e-7f) : 0.0f;
    const __half2 sh = __floats2half2_rn(sc0, sc1);
    *reinterpret_cast<__half2 *>(head_base + 16384 + ty * 256 + tx * 4) = sh;
    const float2 sf = __half22float2(sh);
    const float inv0 = (sf.x > 0.0f) ? (1.0f / sf.x) : 0.0f;
    const float inv1 = (sf.y > 0.0f) ? (1.0f / sf.y) : 0.0f;
    uint16_t * qp = reinterpret_cast<uint16_t *>(head_base + (ty * 32) * 128 + tx * 2);
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        int i0 = __float2int_rn(h0[k] * inv0);
        int i1 = __float2int_rn(h1[k] * inv1);
        i0 = max(-127, min(127, i0));
        i1 = max(-127, min(127, i1));
        const uint16_t packed = static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(i0)))
                              | (static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(i1))) << 8);
        asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(qp + k * 64), "h"(packed));
    }
}

__launch_bounds__(256, 2)
__global__ void qwen4_gdn_spec_chunk_recurrent_i8_kernel(
    const __nv_bfloat16 * __restrict__ conv_qkv,
    const __nv_bfloat16 * __restrict__ alpha_p,
    const __nv_bfloat16 * __restrict__ beta_p,
    const float * __restrict__ dt_bias_p,
    const float * __restrict__ ssm_a_p,
    const int8_t * __restrict__ ssm_state_in,
    int8_t * __restrict__ ssm_state_out,
    __nv_bfloat16 * __restrict__ out_p,
    float * __restrict__ rec_k,
    float * __restrict__ rec_delta,
    float * __restrict__ rec_decay,
    const int * __restrict__ cu_seqlens,
    const int * __restrict__ state_idx_in,
    int64_t stride_qkv_t,
    int64_t stride_a_t,
    int64_t stride_b_t,
    int64_t stride_in_r,
    int64_t stride_out_r,
    int64_t stride_st_h,
    int num_k_heads, int num_v_heads,
    int max_w, int step_offset,
    float q_scale, float eps
) {
    const int req = blockIdx.y;
    const int hv  = blockIdx.x;
    const int q_start = cu_seqlens[req];
    const int q_end   = cu_seqlens[req + 1];
    const int W = q_end - q_start;
    if (W <= 0) return;
    const int srow = state_idx_in[req];
    if (srow < 0) return;

    const int tid = threadIdx.x;
    const int tx  = tid & 63;
    const int ty  = tid >> 6;
    const int hk  = hv % num_k_heads;

    __shared__ float sm_q[16][128];
    __shared__ float sm_k[16][128];
    __shared__ float sm_qsq[16][4];
    __shared__ float sm_ksq[16][4];
    __shared__ float sm_dec[16];
    __shared__ float sm_beta[16];
    __shared__ float sm_vp0[4][64];
    __shared__ float sm_vp1[4][64];
    __shared__ float sm_o0[4][64];
    __shared__ float sm_o1[4][64];

    const float dt_b = dt_bias_p[hv];
    const float a_val = ssm_a_p[hv];
    const int k_base = num_k_heads * 128;
    const int v_base = 2 * num_k_heads * 128;

    for (int step = 0; step < W; ++step) {
        const int tok = q_start + step;
        const __nv_bfloat16 * row_qkv = conv_qkv + (int64_t)tok * stride_qkv_t;
        if (tid < 128) {
            float qv = __bfloat162float(__ldg(row_qkv + hk * 128 + tid));
            sm_q[step][tid] = qv;
            float sq = gdn_warp_reduce_sum(qv * qv);
            if ((tid & 31) == 0) sm_qsq[step][tid >> 5] = sq;
        } else {
            int ki = tid - 128;
            float kv = __bfloat162float(__ldg(row_qkv + k_base + hk * 128 + ki));
            sm_k[step][ki] = kv;
            float sq = gdn_warp_reduce_sum(kv * kv);
            if ((ki & 31) == 0) sm_ksq[step][ki >> 5] = sq;
        }
    }
    if (tid < W) {
        const int tok = q_start + tid;
        float ar = __bfloat162float(alpha_p[(int64_t)tok * stride_a_t + hv]);
        float br = __bfloat162float(beta_p[(int64_t)tok * stride_b_t + hv]);
        float xsp = ar + dt_b;
        float sp = (xsp > 20.0f) ? xsp : __logf(1.0f + __expf(xsp));
        float dec = __expf(sp * a_val);
        sm_dec[tid] = dec;
        sm_beta[tid] = 1.0f / (1.0f + __expf(-br));
        rec_decay[((int64_t)req * max_w + step_offset + tid) * num_v_heads + hv] = dec;
    }
    __syncthreads();

    for (int step = 0; step < W; ++step) {
        if (tid < 128) {
            float qinv = rsqrtf(sm_qsq[step][0] + sm_qsq[step][1] + sm_qsq[step][2] + sm_qsq[step][3] + eps) * q_scale;
            sm_q[step][tid] *= qinv;
        } else {
            int ki = tid - 128;
            float kinv = rsqrtf(sm_ksq[step][0] + sm_ksq[step][1] + sm_ksq[step][2] + sm_ksq[step][3] + eps);
            float kn = sm_k[step][ki] * kinv;
            sm_k[step][ki] = kn;
            if (hv < num_k_heads) {
                rec_k[(((int64_t)req * max_w + step_offset + step) * num_k_heads + hk) * 128 + ki] = kn;
            }
        }
    }

    float h0[32], h1[32];
    gdn_i8_load_tile(ssm_state_in + (int64_t)srow * stride_in_r + (int64_t)hv * stride_st_h, ty, tx, h0, h1);
    __syncthreads();

    for (int step = 0; step < W; ++step) {
        const int tok = q_start + step;
        const float decay = sm_dec[step];
        const float beta  = sm_beta[step];
        const float * kp = &sm_k[step][ty * 32];
        const float * qp = &sm_q[step][ty * 32];

        float vp0 = 0.0f, vp1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float kv = kp[k];
            h0[k] *= decay;
            h1[k] *= decay;
            vp0 = __fmaf_rn(h0[k], kv, vp0);
            vp1 = __fmaf_rn(h1[k], kv, vp1);
        }
        sm_vp0[ty][tx] = vp0;
        sm_vp1[ty][tx] = vp1;
        __syncthreads();

        float v_pred0 = sm_vp0[0][tx] + sm_vp0[1][tx] + sm_vp0[2][tx] + sm_vp0[3][tx];
        float v_pred1 = sm_vp1[0][tx] + sm_vp1[1][tx] + sm_vp1[2][tx] + sm_vp1[3][tx];

        const __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162 *>(
            conv_qkv + (int64_t)tok * stride_qkv_t + v_base + hv * 128 + 2 * tx
        );
        float2 vf = __bfloat1622float2(v2);
        float d0 = beta * (vf.x - v_pred0);
        float d1 = beta * (vf.y - v_pred1);

        if (ty == 0) {
            float * rd = rec_delta + (((int64_t)req * max_w + step_offset + step) * num_v_heads + hv) * 128 + 2 * tx;
            rd[0] = d0;
            rd[1] = d1;
        }

        float o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float kv = kp[k];
            float qv = qp[k];
            h0[k] = __fmaf_rn(kv, d0, h0[k]);
            h1[k] = __fmaf_rn(kv, d1, h1[k]);
            o0 = __fmaf_rn(h0[k], qv, o0);
            o1 = __fmaf_rn(h1[k], qv, o1);
        }
        sm_o0[ty][tx] = o0;
        sm_o1[ty][tx] = o1;
        __syncthreads();

        if (ty == 0) {
            float out0 = sm_o0[0][tx] + sm_o0[1][tx] + sm_o0[2][tx] + sm_o0[3][tx];
            float out1 = sm_o1[0][tx] + sm_o1[1][tx] + sm_o1[2][tx] + sm_o1[3][tx];
            *reinterpret_cast<__nv_bfloat162 *>(out_p + ((int64_t)tok * num_v_heads + hv) * 128 + 2 * tx) =
                __floats2bfloat162_rn(out0, out1);
        }
    }

    if (ssm_state_out != nullptr) {
        gdn_i8_store_tile(ssm_state_out + (int64_t)req * stride_out_r + (int64_t)hv * stride_st_h, ty, tx, h0, h1);
    }
}

__launch_bounds__(256, 2)
__global__ void qwen4_gdn_recurrent_i8_kernel(
    const __nv_bfloat16 * __restrict__ conv_qkv,
    const __nv_bfloat16 * __restrict__ alpha_p,
    const __nv_bfloat16 * __restrict__ beta_p,
    const float * __restrict__ dt_bias_p,
    const float * __restrict__ ssm_a_p,
    int8_t * __restrict__ ssm_state,
    __nv_bfloat16 * __restrict__ out_p,
    const int * __restrict__ cu_seqlens,
    const int * __restrict__ state_idx,
    int64_t stride_qkv_t,
    int64_t stride_a_t,
    int64_t stride_b_t,
    int64_t stride_st_r,
    int64_t stride_st_h,
    int num_k_heads, int num_v_heads,
    float q_scale, float eps
) {
    const int req = blockIdx.y;
    const int hv  = blockIdx.x;
    const int q_start = cu_seqlens[req];
    const int q_end   = cu_seqlens[req + 1];
    if (q_end <= q_start) return;
    const int srow = state_idx[req];
    if (srow < 0) return;

    const int tid = threadIdx.x;
    const int tx  = tid & 63;
    const int ty  = tid >> 6;
    const int hk  = hv % num_k_heads;

    __shared__ float sm_q[128];
    __shared__ float sm_k[128];
    __shared__ float sm_qsq[4];
    __shared__ float sm_ksq[4];
    __shared__ float sm_vp0[4][64];
    __shared__ float sm_vp1[4][64];
    __shared__ float sm_o0[4][64];
    __shared__ float sm_o1[4][64];
    __shared__ float sm_dec_b[2];

    const float dt_b = dt_bias_p[hv];
    const float a_val = ssm_a_p[hv];
    const int k_base = num_k_heads * 128;
    const int v_base = 2 * num_k_heads * 128;

    int8_t * head_ptr = ssm_state + (int64_t)srow * stride_st_r + (int64_t)hv * stride_st_h;
    float h0[32], h1[32];
    gdn_i8_load_tile(head_ptr, ty, tx, h0, h1);

    for (int tok = q_start; tok < q_end; ++tok) {
        const __nv_bfloat16 * row_qkv = conv_qkv + (int64_t)tok * stride_qkv_t;
        if (tid < 128) {
            float qv = __bfloat162float(__ldg(row_qkv + hk * 128 + tid));
            sm_q[tid] = qv;
            float sq = gdn_warp_reduce_sum(qv * qv);
            if ((tid & 31) == 0) sm_qsq[tid >> 5] = sq;
        } else {
            int ki = tid - 128;
            float kv = __bfloat162float(__ldg(row_qkv + k_base + hk * 128 + ki));
            sm_k[ki] = kv;
            float sq = gdn_warp_reduce_sum(kv * kv);
            if ((ki & 31) == 0) sm_ksq[ki >> 5] = sq;
        }
        if (tid == 0) {
            float ar = __bfloat162float(alpha_p[(int64_t)tok * stride_a_t + hv]);
            float br = __bfloat162float(beta_p[(int64_t)tok * stride_b_t + hv]);
            float xsp = ar + dt_b;
            float sp = (xsp > 20.0f) ? xsp : __logf(1.0f + __expf(xsp));
            sm_dec_b[0] = __expf(sp * a_val);
            sm_dec_b[1] = 1.0f / (1.0f + __expf(-br));
        }
        __syncthreads();

        if (tid < 128) {
            float qinv = rsqrtf(sm_qsq[0] + sm_qsq[1] + sm_qsq[2] + sm_qsq[3] + eps) * q_scale;
            sm_q[tid] *= qinv;
        } else {
            int ki = tid - 128;
            float kinv = rsqrtf(sm_ksq[0] + sm_ksq[1] + sm_ksq[2] + sm_ksq[3] + eps);
            sm_k[ki] *= kinv;
        }
        __syncthreads();

        const float decay = sm_dec_b[0];
        const float beta  = sm_dec_b[1];
        const float * kp = &sm_k[ty * 32];
        const float * qp = &sm_q[ty * 32];

        float vp0 = 0.0f, vp1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float kv = kp[k];
            h0[k] *= decay;
            h1[k] *= decay;
            vp0 = __fmaf_rn(h0[k], kv, vp0);
            vp1 = __fmaf_rn(h1[k], kv, vp1);
        }
        sm_vp0[ty][tx] = vp0;
        sm_vp1[ty][tx] = vp1;
        __syncthreads();

        float v_pred0 = sm_vp0[0][tx] + sm_vp0[1][tx] + sm_vp0[2][tx] + sm_vp0[3][tx];
        float v_pred1 = sm_vp1[0][tx] + sm_vp1[1][tx] + sm_vp1[2][tx] + sm_vp1[3][tx];

        const __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162 *>(
            row_qkv + v_base + hv * 128 + 2 * tx
        );
        float2 vf = __bfloat1622float2(v2);
        float d0 = beta * (vf.x - v_pred0);
        float d1 = beta * (vf.y - v_pred1);

        float o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float kv = kp[k];
            float qv = qp[k];
            h0[k] = __fmaf_rn(kv, d0, h0[k]);
            h1[k] = __fmaf_rn(kv, d1, h1[k]);
            o0 = __fmaf_rn(h0[k], qv, o0);
            o1 = __fmaf_rn(h1[k], qv, o1);
        }
        sm_o0[ty][tx] = o0;
        sm_o1[ty][tx] = o1;
        __syncthreads();

        if (ty == 0) {
            float out0 = sm_o0[0][tx] + sm_o0[1][tx] + sm_o0[2][tx] + sm_o0[3][tx];
            float out1 = sm_o1[0][tx] + sm_o1[1][tx] + sm_o1[2][tx] + sm_o1[3][tx];
            *reinterpret_cast<__nv_bfloat162 *>(out_p + ((int64_t)tok * num_v_heads + hv) * 128 + 2 * tx) =
                __floats2bfloat162_rn(out0, out1);
        }
        __syncthreads();
    }

    gdn_i8_store_tile(head_ptr, ty, tx, h0, h1);
}

__launch_bounds__(256, 2)
__global__ void qwen4_gdn_commit_recurrent_all_i8_kernel(
    uint8_t * __restrict__ backing,
    const float * __restrict__ rec_k,     // [L, B, W, num_k_heads, 128]
    const float * __restrict__ rec_delta, // [L, B, W, num_v_heads, 128]
    const float * __restrict__ rec_decay, // [L, B, W, num_v_heads]
    const int * __restrict__ state_idx,
    const int * __restrict__ counts,
    int64_t rec_base_off,
    int64_t rec_layer_stride,
    int64_t row_bytes,
    int num_k_heads, int num_v_heads,
    int B, int max_w
) {
    const int layer = blockIdx.z;
    const int req   = blockIdx.y;
    const int hv    = blockIdx.x;
    const int cnt   = counts[req];
    if (cnt <= 0) return;
    const int srow = state_idx[req];
    if (srow < 0) return;

    const int tid = threadIdx.x;
    const int tx  = tid & 63;
    const int ty  = tid >> 6;
    const int hk  = hv % num_k_heads;

    int8_t * head_ptr = reinterpret_cast<int8_t *>(
        backing + (int64_t)srow * row_bytes + rec_base_off + (int64_t)layer * rec_layer_stride + (int64_t)hv * (136 * 128)
    );
    float h0[32], h1[32];
    gdn_i8_load_tile(head_ptr, ty, tx, h0, h1);

    for (int t = 0; t < cnt; ++t) {
        const float decay = rec_decay[(((int64_t)layer * B + req) * max_w + t) * num_v_heads + hv];
        const float * kp = rec_k + ((((int64_t)layer * B + req) * max_w + t) * num_k_heads + hk) * 128 + ty * 32;
        const float * dp = rec_delta + ((((int64_t)layer * B + req) * max_w + t) * num_v_heads + hv) * 128 + 2 * tx;
        const float d0 = dp[0];
        const float d1 = dp[1];
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float kv = kp[k];
            h0[k] = __fmaf_rn(kv, d0, h0[k] * decay);
            h1[k] = __fmaf_rn(kv, d1, h1[k] * decay);
        }
    }

    gdn_i8_store_tile(head_ptr, ty, tx, h0, h1);
}

void qwen4_gdn_spec_chunk_recurrent_i8_cuda(
    torch::Tensor conv_qkv, torch::Tensor alpha, torch::Tensor beta,
    torch::Tensor dt_bias, torch::Tensor ssm_a,
    torch::Tensor ssm_state_in, c10::optional<torch::Tensor> ssm_state_out,
    torch::Tensor out, torch::Tensor rec_k, torch::Tensor rec_delta, torch::Tensor rec_decay,
    torch::Tensor cu_seqlens, torch::Tensor state_idx_in,
    int64_t num_k_heads, int64_t num_v_heads,
    double q_scale, double eps,
    int64_t layer_slot, int64_t step_offset
) {
    const int B = (int)state_idx_in.size(0);
    const int max_w = (int)rec_decay.size(2);
    const int64_t k_slot_off = layer_slot * rec_k.stride(0);
    const int64_t d_slot_off = layer_slot * rec_delta.stride(0);
    const int64_t y_slot_off = layer_slot * rec_decay.stride(0);
    int8_t * s_out_ptr = ssm_state_out.has_value() ? ssm_state_out->data_ptr<int8_t>() : nullptr;
    const int64_t stride_out_r = ssm_state_out.has_value() ? ssm_state_out->stride(0) : 0;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 grid((int)num_v_heads, B);
    qwen4_gdn_spec_chunk_recurrent_i8_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(conv_qkv.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(alpha.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(beta.data_ptr()),
        dt_bias.data_ptr<float>(),
        ssm_a.data_ptr<float>(),
        ssm_state_in.data_ptr<int8_t>(),
        s_out_ptr,
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        rec_k.data_ptr<float>() + k_slot_off,
        rec_delta.data_ptr<float>() + d_slot_off,
        rec_decay.data_ptr<float>() + y_slot_off,
        cu_seqlens.data_ptr<int32_t>(),
        state_idx_in.data_ptr<int32_t>(),
        conv_qkv.stride(0), alpha.stride(0), beta.stride(0),
        ssm_state_in.stride(0), stride_out_r, ssm_state_in.stride(1),
        (int)num_k_heads, (int)num_v_heads, max_w, (int)step_offset,
        (float)q_scale, (float)eps
    );
}


__global__ void qwen4_gdn_prenorm_prefill_kernel(
    const __nv_bfloat16 * __restrict__ conv_qkv,
    const __nv_bfloat16 * __restrict__ alpha_p,
    const __nv_bfloat16 * __restrict__ beta_p,
    const float * __restrict__ dt_bias_p,
    const float * __restrict__ ssm_a_p,
    const int * __restrict__ cu_seqlens,
    const int * __restrict__ state_idx,
    float * __restrict__ q_norm,
    float * __restrict__ k_norm,
    float * __restrict__ dec_out,
    float * __restrict__ bet_out,
    int64_t stride_qkv_t,
    int64_t stride_a_t,
    int64_t stride_b_t,
    int nk, int nv, float q_scale, float eps
) {
    const int q_start = cu_seqlens[0];
    const int q_end   = cu_seqlens[1];
    if (state_idx[0] < 0) return;
    const int tok = blockIdx.x;
    if (tok < q_start || tok >= q_end) return;
    const int by  = blockIdx.y;
    const int tid = threadIdx.x;
    if (by < nk) {
        const __nv_bfloat16 * row = conv_qkv + (int64_t)tok * stride_qkv_t;
        const int is_k = tid >> 5;
        const int lane = tid & 31;
        const int k0 = lane << 2;
        const __nv_bfloat16 * src = row + (is_k ? (nk * 128 + by * 128) : (by * 128)) + k0;
        const uint2 u = *reinterpret_cast<const uint2 *>(src);
        const __nv_bfloat162 * b2 = reinterpret_cast<const __nv_bfloat162 *>(&u);
        float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
        float sq = f0.x*f0.x + f0.y*f0.y + f1.x*f1.x + f1.y*f1.y;
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
        float inv = rsqrtf(sq + eps) * (is_k ? 1.0f : q_scale);
        float4 o = make_float4(f0.x*inv, f0.y*inv, f1.x*inv, f1.y*inv);
        float * dst = (is_k ? k_norm : q_norm) + ((int64_t)tok * nk + by) * 128 + k0;
        *reinterpret_cast<float4 *>(dst) = o;
    } else if (tid < nv) {
        float ar = __bfloat162float(alpha_p[(int64_t)tok * stride_a_t + tid]);
        float br = __bfloat162float(beta_p[(int64_t)tok * stride_b_t + tid]);
        float xsp = ar + dt_bias_p[tid];
        float sp = (xsp > 20.0f) ? xsp : __logf(1.0f + __expf(xsp));
        dec_out[(int64_t)tok * nv + tid] = __expf(sp * ssm_a_p[tid]);
        bet_out[(int64_t)tok * nv + tid] = 1.0f / (1.0f + __expf(-br));
    }
}

__global__ void qwen4_gdn_recurrent_i8_prefill_v3_kernel(
    const __nv_bfloat16 * __restrict__ conv_qkv,
    const float * __restrict__ q_norm,
    const float * __restrict__ k_norm,
    const float * __restrict__ dec_in,
    const float * __restrict__ bet_in,
    int8_t * __restrict__ ssm_state,
    __nv_bfloat16 * __restrict__ out_p,
    const int * __restrict__ cu_seqlens,
    const int * __restrict__ state_idx,
    int64_t stride_qkv_t,
    int64_t stride_st_r,
    int64_t stride_st_h,
    int nk, int nv
) {
    const int q_start = cu_seqlens[0];
    const int q_end   = cu_seqlens[1];
    if (q_end <= q_start) return;
    const int srow = state_idx[0];
    if (srow < 0) return;

    const int hv = blockIdx.x;
    const int vh = blockIdx.y; // 0 or 1
    const int tid = threadIdx.x;
    const int tx = tid & 31;  // 0..31 -> 2 V-cols: v0 = vh*64 + 2*tx
    const int ty = tid >> 5;  // 0..3  -> 32 K-elems: k = ty*32..ty*32+31
    const int hk = hv % nk;
    const int v0 = vh * 64 + 2 * tx;
    const int v_base = 2 * nk * 128 + hv * 128 + v0;

    __shared__ float sm_q[2][128];
    __shared__ float sm_k[2][128];
    __shared__ float sm_vp0[4][32];
    __shared__ float sm_vp1[4][32];
    __shared__ float sm_o0[4][32];
    __shared__ float sm_o1[4][32];

    int8_t * head_ptr = ssm_state + (int64_t)srow * stride_st_r + (int64_t)hv * stride_st_h;
    const __half * sc_ptr = reinterpret_cast<const __half *>(head_ptr + 16384);
    const float sc0 = __half2float(sc_ptr[ty * 128 + v0]);
    const float sc1 = __half2float(sc_ptr[ty * 128 + v0 + 1]);
    float h0[32], h1[32];
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        int kk = ty * 32 + k;
        h0[k] = (float)head_ptr[kk * 128 + v0] * sc0;
        h1[k] = (float)head_ptr[kk * 128 + v0 + 1] * sc1;
    }

    // Preload q_start into buffer 0
    {
        const int64_t qk_off0 = ((int64_t)q_start * nk + hk) * 128;
        sm_q[0][tid] = q_norm[qk_off0 + tid];
        sm_k[0][tid] = k_norm[qk_off0 + tid];
        __syncthreads();
    }

    for (int tok = q_start; tok < q_end; ++tok) {
        const int cur = (tok - q_start) & 1;
        const int nxt = cur ^ 1;
        const float decay = dec_in[(int64_t)tok * nv + hv];
        const float beta  = bet_in[(int64_t)tok * nv + hv];
        const float * kp = &sm_k[cur][ty * 32];
        const float * qp = &sm_q[cur][ty * 32];

        float vp0 = 0.0f, vp1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float kv = kp[k];
            h0[k] *= decay;
            h1[k] *= decay;
            vp0 = __fmaf_rn(h0[k], kv, vp0);
            vp1 = __fmaf_rn(h1[k], kv, vp1);
        }
        sm_vp0[ty][tx] = vp0;
        sm_vp1[ty][tx] = vp1;
        if (tok + 1 < q_end) {
            const int64_t qk_n = ((int64_t)(tok + 1) * nk + hk) * 128;
            sm_q[nxt][tid] = q_norm[qk_n + tid];
            sm_k[nxt][tid] = k_norm[qk_n + tid];
        }
        __syncthreads();

        float v_pred0 = sm_vp0[0][tx] + sm_vp0[1][tx] + sm_vp0[2][tx] + sm_vp0[3][tx];
        float v_pred1 = sm_vp1[0][tx] + sm_vp1[1][tx] + sm_vp1[2][tx] + sm_vp1[3][tx];
        const __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162 *>(
            conv_qkv + (int64_t)tok * stride_qkv_t + v_base
        );
        float2 vf = __bfloat1622float2(v2);
        float d0 = beta * (vf.x - v_pred0);
        float d1 = beta * (vf.y - v_pred1);

        float o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float kv = kp[k];
            float qv = qp[k];
            h0[k] = __fmaf_rn(d0, kv, h0[k]);
            h1[k] = __fmaf_rn(d1, kv, h1[k]);
            o0 = __fmaf_rn(h0[k], qv, o0);
            o1 = __fmaf_rn(h1[k], qv, o1);
        }
        sm_o0[ty][tx] = o0;
        sm_o1[ty][tx] = o1;
        __syncthreads();
        if (ty == 0) {
            float oy0 = sm_o0[0][tx] + sm_o0[1][tx] + sm_o0[2][tx] + sm_o0[3][tx];
            float oy1 = sm_o1[0][tx] + sm_o1[1][tx] + sm_o1[2][tx] + sm_o1[3][tx];
            *reinterpret_cast<__nv_bfloat162 *>(out_p + ((int64_t)tok * nv + hv) * 128 + v0) =
                __floats2bfloat162_rn(oy0, oy1);
        }
    }

    // Store INT8 blk32 back
    __half * sc_out = reinterpret_cast<__half *>(head_ptr + 16384);
    float amax0 = 0.0f, amax1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        amax0 = fmaxf(amax0, fabsf(h0[k]));
        amax1 = fmaxf(amax1, fabsf(h1[k]));
    }
    __half s0_h = __float2half_rn((amax0 > 1e-12f) ? (amax0 * (1.0f / 127.0f)) : 0.0f);
    __half s1_h = __float2half_rn((amax1 > 1e-12f) ? (amax1 * (1.0f / 127.0f)) : 0.0f);
    float inv0 = (__half2float(s0_h) > 0.0f) ? (1.0f / __half2float(s0_h)) : 0.0f;
    float inv1 = (__half2float(s1_h) > 0.0f) ? (1.0f / __half2float(s1_h)) : 0.0f;
    sc_out[ty * 128 + v0]     = s0_h;
    sc_out[ty * 128 + v0 + 1] = s1_h;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        int kk = ty * 32 + k;
        head_ptr[kk * 128 + v0]     = (int8_t)__float2int_rn(fminf(fmaxf(h0[k] * inv0, -127.0f), 127.0f));
        head_ptr[kk * 128 + v0 + 1] = (int8_t)__float2int_rn(fminf(fmaxf(h1[k] * inv1, -127.0f), 127.0f));
    }
}


__global__ void qwen4_gdn_recurrent_bf16_prefill_v3_kernel(
    const __nv_bfloat16 * __restrict__ conv_qkv,
    const float * __restrict__ q_norm,
    const float * __restrict__ k_norm,
    const float * __restrict__ dec_in,
    const float * __restrict__ bet_in,
    __nv_bfloat16 * __restrict__ ssm_state,
    __nv_bfloat16 * __restrict__ out_p,
    const int * __restrict__ cu_seqlens,
    const int * __restrict__ state_idx,
    int64_t stride_qkv_t,
    int64_t stride_st_r,
    int64_t stride_st_h,
    int nk, int nv
) {
    const int q_start = cu_seqlens[0];
    const int q_end   = cu_seqlens[1];
    if (q_end <= q_start) return;
    const int srow = state_idx[0];
    if (srow < 0) return;

    const int hv = blockIdx.x;
    const int vh = blockIdx.y; // 0 or 1
    const int tid = threadIdx.x;
    const int tx = tid & 31;  // 0..31 -> 2 V-cols: v0 = vh*64 + 2*tx
    const int ty = tid >> 5;  // 0..3  -> 32 K-elems: k = ty*32..ty*32+31
    const int hk = hv % nk;
    const int v0 = vh * 64 + 2 * tx;
    const int v_base = 2 * nk * 128 + hv * 128 + v0;

    __shared__ float sm_q[2][128];
    __shared__ float sm_k[2][128];
    __shared__ float sm_vp0[4][32];
    __shared__ float sm_vp1[4][32];
    __shared__ float sm_o0[4][32];
    __shared__ float sm_o1[4][32];

    __nv_bfloat16 * head_ptr = ssm_state + (int64_t)srow * stride_st_r + (int64_t)hv * stride_st_h;
    uint32_t * st_base = reinterpret_cast<uint32_t *>(head_ptr + (int64_t)(ty * 32) * 128 + v0);
    float h0[32], h1[32];
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        uint32_t raw;
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(raw) : "l"(st_base + k * 64));
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw));
        h0[k] = f.x;
        h1[k] = f.y;
    }

    // Preload q_start into buffer 0
    {
        const int64_t qk_off0 = ((int64_t)q_start * nk + hk) * 128;
        sm_q[0][tid] = q_norm[qk_off0 + tid];
        sm_k[0][tid] = k_norm[qk_off0 + tid];
        __syncthreads();
    }

    for (int tok = q_start; tok < q_end; ++tok) {
        const int cur = (tok - q_start) & 1;
        const int nxt = cur ^ 1;
        const float decay = dec_in[(int64_t)tok * nv + hv];
        const float beta  = bet_in[(int64_t)tok * nv + hv];
        const float * kp = &sm_k[cur][ty * 32];
        const float * qp = &sm_q[cur][ty * 32];

        float vp0 = 0.0f, vp1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float kv = kp[k];
            h0[k] *= decay;
            h1[k] *= decay;
            vp0 = __fmaf_rn(h0[k], kv, vp0);
            vp1 = __fmaf_rn(h1[k], kv, vp1);
        }
        sm_vp0[ty][tx] = vp0;
        sm_vp1[ty][tx] = vp1;
        if (tok + 1 < q_end) {
            const int64_t qk_n = ((int64_t)(tok + 1) * nk + hk) * 128;
            sm_q[nxt][tid] = q_norm[qk_n + tid];
            sm_k[nxt][tid] = k_norm[qk_n + tid];
        }
        __syncthreads();

        float v_pred0 = sm_vp0[0][tx] + sm_vp0[1][tx] + sm_vp0[2][tx] + sm_vp0[3][tx];
        float v_pred1 = sm_vp1[0][tx] + sm_vp1[1][tx] + sm_vp1[2][tx] + sm_vp1[3][tx];
        const __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162 *>(
            conv_qkv + (int64_t)tok * stride_qkv_t + v_base
        );
        float2 vf = __bfloat1622float2(v2);
        float d0 = beta * (vf.x - v_pred0);
        float d1 = beta * (vf.y - v_pred1);

        float o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float kv = kp[k];
            float qv = qp[k];
            h0[k] = __fmaf_rn(d0, kv, h0[k]);
            h1[k] = __fmaf_rn(d1, kv, h1[k]);
            o0 = __fmaf_rn(h0[k], qv, o0);
            o1 = __fmaf_rn(h1[k], qv, o1);
        }
        sm_o0[ty][tx] = o0;
        sm_o1[ty][tx] = o1;
        __syncthreads();
        if (ty == 0) {
            float oy0 = sm_o0[0][tx] + sm_o0[1][tx] + sm_o0[2][tx] + sm_o0[3][tx];
            float oy1 = sm_o1[0][tx] + sm_o1[1][tx] + sm_o1[2][tx] + sm_o1[3][tx];
            *reinterpret_cast<__nv_bfloat162 *>(out_p + ((int64_t)tok * nv + hv) * 128 + v0) =
                __floats2bfloat162_rn(oy0, oy1);
        }
    }

    // Store BF16 state back with streaming cache hint
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        __nv_bfloat162 b2 = __floats2bfloat162_rn(h0[k], h1[k]);
        uint32_t raw = *reinterpret_cast<const uint32_t *>(&b2);
        asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(st_base + k * 64), "r"(raw));
    }
}

void qwen4_gdn_recurrent_bf16_prefill_cuda(
    torch::Tensor conv_qkv, torch::Tensor alpha, torch::Tensor beta,
    torch::Tensor dt_bias, torch::Tensor ssm_a,
    torch::Tensor ssm_state, torch::Tensor out,
    torch::Tensor cu_seqlens, torch::Tensor state_idx,
    torch::Tensor qn, torch::Tensor kn,
    torch::Tensor dec, torch::Tensor bet,
    int64_t num_k_heads, int64_t num_v_heads,
    double q_scale, double eps
) {
    const int M = (int)conv_qkv.size(0);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 gp(M, (int)num_k_heads + 1);
    qwen4_gdn_prenorm_prefill_kernel<<<gp, 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(conv_qkv.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(alpha.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(beta.data_ptr()),
        dt_bias.data_ptr<float>(),
        ssm_a.data_ptr<float>(),
        cu_seqlens.data_ptr<int32_t>(),
        state_idx.data_ptr<int32_t>(),
        qn.data_ptr<float>(), kn.data_ptr<float>(),
        dec.data_ptr<float>(), bet.data_ptr<float>(),
        conv_qkv.stride(0), alpha.stride(0), beta.stride(0),
        (int)num_k_heads, (int)num_v_heads, (float)q_scale, (float)eps
    );
    dim3 gg((int)num_v_heads, 2);
    qwen4_gdn_recurrent_bf16_prefill_v3_kernel<<<gg, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(conv_qkv.data_ptr()),
        qn.data_ptr<float>(), kn.data_ptr<float>(),
        dec.data_ptr<float>(), bet.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 *>(ssm_state.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        cu_seqlens.data_ptr<int32_t>(),
        state_idx.data_ptr<int32_t>(),
        conv_qkv.stride(0), ssm_state.stride(0), ssm_state.stride(1),
        (int)num_k_heads, (int)num_v_heads
    );
}

void qwen4_gdn_recurrent_i8_cuda(
    torch::Tensor conv_qkv, torch::Tensor alpha, torch::Tensor beta,
    torch::Tensor dt_bias, torch::Tensor ssm_a,
    torch::Tensor ssm_state, torch::Tensor out,
    torch::Tensor cu_seqlens, torch::Tensor state_idx,
    int64_t num_k_heads, int64_t num_v_heads,
    double q_scale, double eps
) {
    const int B = (int)state_idx.size(0);
    const int M = (int)conv_qkv.size(0);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    if (B == 1 && M >= 64) {
        auto fopts = conv_qkv.options().dtype(torch::kFloat32);
        auto qn = torch::empty({M, num_k_heads, 128}, fopts);
        auto kn = torch::empty({M, num_k_heads, 128}, fopts);
        auto dec = torch::empty({M, num_v_heads}, fopts);
        auto bet = torch::empty({M, num_v_heads}, fopts);
        dim3 gp(M, (int)num_k_heads + 1);
        qwen4_gdn_prenorm_prefill_kernel<<<gp, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(conv_qkv.data_ptr()),
            reinterpret_cast<const __nv_bfloat16 *>(alpha.data_ptr()),
            reinterpret_cast<const __nv_bfloat16 *>(beta.data_ptr()),
            dt_bias.data_ptr<float>(),
            ssm_a.data_ptr<float>(),
            cu_seqlens.data_ptr<int32_t>(),
            state_idx.data_ptr<int32_t>(),
            qn.data_ptr<float>(), kn.data_ptr<float>(),
            dec.data_ptr<float>(), bet.data_ptr<float>(),
            conv_qkv.stride(0), alpha.stride(0), beta.stride(0),
            (int)num_k_heads, (int)num_v_heads, (float)q_scale, (float)eps
        );
        dim3 gg((int)num_v_heads, 2);
        qwen4_gdn_recurrent_i8_prefill_v3_kernel<<<gg, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(conv_qkv.data_ptr()),
            qn.data_ptr<float>(), kn.data_ptr<float>(),
            dec.data_ptr<float>(), bet.data_ptr<float>(),
            ssm_state.data_ptr<int8_t>(),
            reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
            cu_seqlens.data_ptr<int32_t>(),
            state_idx.data_ptr<int32_t>(),
            conv_qkv.stride(0), ssm_state.stride(0), ssm_state.stride(1),
            (int)num_k_heads, (int)num_v_heads
        );
        return;
    }
    dim3 grid((int)num_v_heads, B);
    qwen4_gdn_recurrent_i8_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(conv_qkv.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(alpha.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(beta.data_ptr()),
        dt_bias.data_ptr<float>(),
        ssm_a.data_ptr<float>(),
        ssm_state.data_ptr<int8_t>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
        cu_seqlens.data_ptr<int32_t>(),
        state_idx.data_ptr<int32_t>(),
        conv_qkv.stride(0), alpha.stride(0), beta.stride(0),
        ssm_state.stride(0), ssm_state.stride(1),
        (int)num_k_heads, (int)num_v_heads, (float)q_scale, (float)eps
    );
}

void qwen4_gdn_commit_recurrent_all_i8_cuda(
    torch::Tensor backing,
    torch::Tensor rec_k, torch::Tensor rec_delta, torch::Tensor rec_decay,
    torch::Tensor state_idx, torch::Tensor counts,
    int64_t rec_base_off, int64_t rec_layer_stride, int64_t row_bytes,
    int64_t num_layers, int64_t num_k_heads, int64_t num_v_heads
) {
    const int B = (int)state_idx.size(0);
    const int max_w = (int)rec_decay.size(2);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 grid((int)num_v_heads, B, (int)num_layers);
    qwen4_gdn_commit_recurrent_all_i8_kernel<<<grid, 256, 0, stream>>>(
        backing.data_ptr<uint8_t>(),
        rec_k.data_ptr<float>(),
        rec_delta.data_ptr<float>(),
        rec_decay.data_ptr<float>(),
        state_idx.data_ptr<int32_t>(),
        counts.data_ptr<int32_t>(),
        rec_base_off, rec_layer_stride, row_bytes,
        (int)num_k_heads, (int)num_v_heads, B, max_w
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("moe_nvfp4_decode_bf16",  &launch_decode_v3<0>,  "SM87 v3 NVFP4 MoE decode",
          py::arg("x"), py::arg("w13_q"), py::arg("w13_s"), py::arg("w13_outer"),
          py::arg("w2_q"), py::arg("w2_s"), py::arg("w2_outer"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("gate_softcap"), py::arg("up_softcap"),
          py::arg("inter_buf"), py::arg("out"), py::arg("d_active_m") = c10::nullopt);
    m.def("moe_nvfp4_prefill_bf16", &launch_prefill_v3<0>, "SM87 v3 NVFP4 MoE prefill",
          py::arg("x"), py::arg("w13_q"), py::arg("w13_s"), py::arg("w13_outer"),
          py::arg("w2_q"), py::arg("w2_s"), py::arg("w2_outer"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("gate_softcap"), py::arg("up_softcap"),
          py::arg("sorted_slots"), py::arg("tile_expert"), py::arg("tile_start"), py::arg("tile_len"),
          py::arg("d_num_tiles"), py::arg("inter_sorted"), py::arg("out_f32"), py::arg("out"), py::arg("d_active_m") = c10::nullopt);
    m.def("moe_q3_b16_decode_bf16",  &launch_decode_v3<1>,  "SM87 v3 Q3_B16 MoE decode",
          py::arg("x"), py::arg("w13_q"), py::arg("w13_s"), py::arg("w13_outer"),
          py::arg("w2_q"), py::arg("w2_s"), py::arg("w2_outer"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("gate_softcap"), py::arg("up_softcap"),
          py::arg("inter_buf"), py::arg("out"), py::arg("d_active_m") = c10::nullopt);
    m.def("moe_q3_b16_prefill_bf16", &launch_prefill_v3<1>, "SM87 v3 Q3_B16 MoE prefill",
          py::arg("x"), py::arg("w13_q"), py::arg("w13_s"), py::arg("w13_outer"),
          py::arg("w2_q"), py::arg("w2_s"), py::arg("w2_outer"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("gate_softcap"), py::arg("up_softcap"),
          py::arg("sorted_slots"), py::arg("tile_expert"), py::arg("tile_start"), py::arg("tile_len"),
          py::arg("d_num_tiles"), py::arg("inter_sorted"), py::arg("out_f32"), py::arg("out"), py::arg("d_active_m") = c10::nullopt);
    m.def("moe_q2_b16_decode_bf16",  &launch_decode_v3<2>,  "SM87 v3 Q2_B16 MoE decode",
          py::arg("x"), py::arg("w13_q"), py::arg("w13_s"), py::arg("w13_outer"),
          py::arg("w2_q"), py::arg("w2_s"), py::arg("w2_outer"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("gate_softcap"), py::arg("up_softcap"),
          py::arg("inter_buf"), py::arg("out"), py::arg("d_active_m") = c10::nullopt);
    m.def("moe_q2_b16_prefill_bf16", &launch_prefill_v3<2>, "SM87 v3 Q2_B16 MoE prefill",
          py::arg("x"), py::arg("w13_q"), py::arg("w13_s"), py::arg("w13_outer"),
          py::arg("w2_q"), py::arg("w2_s"), py::arg("w2_outer"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("gate_softcap"), py::arg("up_softcap"),
          py::arg("sorted_slots"), py::arg("tile_expert"), py::arg("tile_start"), py::arg("tile_len"),
          py::arg("d_num_tiles"), py::arg("inter_sorted"), py::arg("out_f32"), py::arg("out"), py::arg("d_active_m") = c10::nullopt);
    m.def("moe_nvfp4_verify_bf16",  &launch_verify_v4<0>,  "SM87 v4 NVFP4 grouped verify",
          py::arg("x"), py::arg("w13_q"), py::arg("w13_s"), py::arg("w13_outer"),
          py::arg("w2_q"), py::arg("w2_s"), py::arg("w2_outer"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("gate_softcap"), py::arg("up_softcap"),
          py::arg("sorted_slots"), py::arg("tile_expert"), py::arg("tile_start"), py::arg("tile_len"),
          py::arg("d_num_tiles"), py::arg("inter_sorted"), py::arg("out_f32"), py::arg("out"), py::arg("d_active_m") = c10::nullopt);
    m.def("moe_q3_b16_verify_bf16", &launch_verify_v4<1>,  "SM87 v4 Q3_B16 grouped verify",
          py::arg("x"), py::arg("w13_q"), py::arg("w13_s"), py::arg("w13_outer"),
          py::arg("w2_q"), py::arg("w2_s"), py::arg("w2_outer"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("gate_softcap"), py::arg("up_softcap"),
          py::arg("sorted_slots"), py::arg("tile_expert"), py::arg("tile_start"), py::arg("tile_len"),
          py::arg("d_num_tiles"), py::arg("inter_sorted"), py::arg("out_f32"), py::arg("out"), py::arg("d_active_m") = c10::nullopt);
    m.def("moe_q2_b16_verify_bf16", &launch_verify_v4<2>,  "SM87 v4 Q2_B16 grouped verify",
          py::arg("x"), py::arg("w13_q"), py::arg("w13_s"), py::arg("w13_outer"),
          py::arg("w2_q"), py::arg("w2_s"), py::arg("w2_outer"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("gate_softcap"), py::arg("up_softcap"),
          py::arg("sorted_slots"), py::arg("tile_expert"), py::arg("tile_start"), py::arg("tile_len"),
          py::arg("d_num_tiles"), py::arg("inter_sorted"), py::arg("out_f32"), py::arg("out"), py::arg("d_active_m") = c10::nullopt);
    m.def("mxfp8_to_nvfp4_expert", &mxfp8_to_nvfp4_expert, "Convert MXFP8 expert to NVFP4 on GPU");
    m.def("nvfp4_to_q3_b16", &nvfp4_to_q3_b16, "Convert NVFP4 tensor to Q3_B16 on GPU");
    m.def("nvfp4_to_q2_b16", &nvfp4_to_q2_b16, "Convert NVFP4 tensor to Q2_B16 on GPU");
    m.def("qwen4_hc_norm_bf16", &qwen4_hc_norm_bf16, "Fused Qwen4 grouped HC RMSNorm",
          py::arg("res_hc"), py::arg("w_norm"), py::arg("eps"), py::arg("d_active_m") = c10::nullopt);
    m.def("qwen4_hc_silu_split_bf16", &qwen4_hc_silu_split_bf16, "Fused Qwen4 HC scale + SiLU + inject split",
          py::arg("lo_inj"), py::arg("lr"), py::arg("hc"), py::arg("d_active_m") = c10::nullopt);
    m.def("qwen4_hc_post_mix_bf16", &qwen4_hc_post_mix_bf16, "Fused Qwen4 HC sigmoid gate + stream mean",
          py::arg("xn_flat"), py::arg("gate"), py::arg("hc"), py::arg("d_active_m") = c10::nullopt);
    m.def("qwen4_hc_combine_bf16", &qwen4_hc_combine_bf16, "Fused Qwen4 HC residual combine",
          py::arg("res_hc"), py::arg("blk"), py::arg("inj"), py::arg("d_active_m") = c10::nullopt);
    m.def("qwen4_router_topk8_f32", &qwen4_router_topk8_f32, "Fused single-warp softmax + top-8 + renorm",
          py::arg("logits"), py::arg("d_active_m") = c10::nullopt);
    m.def("qwen4_swiglu_bf16", &qwen4_swiglu_bf16, "Fused Qwen4 SwiGLU",
          py::arg("sh_gu"), py::arg("d_active_m") = c10::nullopt);
    m.def("qwen4_sh_gate_add_bf16", &qwen4_sh_gate_add_bf16, "Fused Qwen4 shared expert sigmoid gate + add",
          py::arg("cur"), py::arg("sh_gate_inp"), py::arg("sh_out"), py::arg("moe_out"), py::arg("d_active_m") = c10::nullopt);
    m.def("qwen4_hc_pack_fp8", &qwen4_hc_pack_fp8, "Fused Qwen4 per-stream FP8 E4M3 PP hop pack (2x wire compression)",
          py::arg("res_hc"), py::arg("d_active_m") = c10::nullopt);
    m.def("qwen4_hc_unpack_fp8", &qwen4_hc_unpack_fp8, "Fused Qwen4 per-stream FP8 E4M3 PP hop unpack",
          py::arg("pkt"), py::arg("hc"), py::arg("H"), py::arg("d_active_m") = c10::nullopt);
    m.def("qwen4_gdn_norm_sigmoid_bf16", &qwen4_gdn_norm_sigmoid_bf16, "Fused Qwen4 GDN per-head RMSNorm + sigmoid(z) gate",
          py::arg("raw_out"), py::arg("z"), py::arg("w_norm"), py::arg("eps"), py::arg("d_active_m") = c10::nullopt);
    m.def("qwen4_bf16_linear_small_m", &qwen4_bf16_linear_small_m, "Guarded BF16 small-M GEMV (M<=8, d_active_m early exit)",
          py::arg("x"), py::arg("w"), py::arg("d_active_m") = c10::nullopt);
    m.def("qwen4_q4_0_shortlist_logits_f32", &qwen4_q4_0_shortlist_logits_f32, "Q4_0 shortlist row-gather GEMV for ~12us Early-Reject",
          py::arg("qs"), py::arg("scales"), py::arg("x"), py::arg("cand_ids"), py::arg("vocab_size"), py::arg("d_active_m") = c10::nullopt);
    m.def("qwen4_gdn_spec_chunk_conv_cuda", &qwen4_gdn_spec_chunk_conv_cuda, "Fused Split-Verify GDN conv1d with direct spec offset + state carry");
    m.def("qwen4_gdn_spec_chunk_recurrent_cuda", &qwen4_gdn_spec_chunk_recurrent_cuda, "Fused Split-Verify GDN recurrence with direct spec offset + state carry");
    m.def("qwen4_vocab_top63_i32", &qwen4_vocab_top63_i32, "Zero-workspace 2-pass top-63 over vocab logits (~25us, 4 KiB scratch)");
    m.def("qwen4_shortlist_early_reject_i32", &qwen4_shortlist_early_reject_i32, "Fused greedy+stochastic exact shortlist early-reject kernel (~3us)");
    m.def("qwen4_gdn_spec_chunk_recurrent_i8_cuda", &qwen4_gdn_spec_chunk_recurrent_i8_cuda, "INT8 blk32 Split-Verify GDN recurrence (1.88x smaller state)");
    m.def("qwen4_gdn_recurrent_i8_cuda", &qwen4_gdn_recurrent_i8_cuda, "INT8 blk32 in-place GDN recurrence (decode + prefill)");
    m.def("qwen4_gdn_recurrent_bf16_prefill_cuda", &qwen4_gdn_recurrent_bf16_prefill_cuda, "2-CTA BF16 GDN prefill recurrence (3.2ms/layer)");
    m.def("qwen4_gdn_commit_recurrent_all_i8_cuda", &qwen4_gdn_commit_recurrent_all_i8_cuda, "Batched INT8 blk32 speculative GDN commit across all layers");
}

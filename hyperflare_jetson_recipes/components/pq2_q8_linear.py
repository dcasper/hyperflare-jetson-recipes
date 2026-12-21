# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 CUDA wrappers for PQ2_0, Q8_0, FWHT-4096, and DFlash2 KV ops."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import torch
from torch.utils.cpp_extension import load as load_cpp_extension

from ignition.preparation.persistent import persistent_empty

from .ptq1_0_linear import PTQ1Workspace, op_fused_fwht_1024_q8_pt_bf16, op_fwht_1024_bf16
from .vit_q2q4 import op_vit_bias_add_inplace_bf16


@lru_cache(maxsize=1)
def _pq2_q8_ext():
    src = Path(__file__).resolve().parents[1] / "csrc" / "pq2_q8_ops.cu"
    return load_cpp_extension(
        name="hyperflare_pq2_q8_cuda",
        sources=[str(src)],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )


def q8_128_pq2_bytes(M: int, K: int) -> int:
    """Byte size of unified Q8_128 activation buffer for PQ2_0 (M=1..16)."""
    cpad = M if (M & 1) else (M + 1)
    return (K // 128) * cpad * 144


def q8_32_bytes(M: int, K: int) -> int:
    """Byte size of unified Q8_32 activation buffer for Q8_0 (M=1..16)."""
    cpad = M if (M & 1) else (M + 1)
    return (K // 32) * cpad * 40


@torch.library.custom_op("bonsai9b::fwht_4096_bf16", mutates_args=("dst",))
def op_fwht_4096_bf16(src: torch.Tensor, signs: torch.Tensor | None, inverse: bool, dst: torch.Tensor) -> None:
    _pq2_q8_ext().fwht_4096_bf16(src, signs, inverse, dst)


@torch.library.custom_op("bonsai9b::quantize_q8_128_pq2_bf16", mutates_args=("out_q8",))
def op_quantize_q8_128_pq2_bf16(x: torch.Tensor, out_q8: torch.Tensor) -> None:
    _pq2_q8_ext().quantize_q8_128_pq2_bf16(x, out_q8)


@torch.library.custom_op("bonsai9b::fused_fwht_4096_q8_128_bf16", mutates_args=("out_q8",))
def op_fused_fwht_4096_q8_128_bf16(src: torch.Tensor, signs: torch.Tensor | None, out_q8: torch.Tensor) -> None:
    _pq2_q8_ext().fused_fwht_4096_q8_128_bf16(src, signs, out_q8)


@torch.library.custom_op("bonsai9b::fused_norm_fwht_4096_q8_128_bf16", mutates_args=("out_q8",))
def op_fused_norm_fwht_4096_q8_128_bf16(
    hidden: torch.Tensor, rrms_in: torch.Tensor, norm_w: torch.Tensor,
    signs: torch.Tensor | None, out_q8: torch.Tensor,
) -> None:
    _pq2_q8_ext().fused_norm_fwht_4096_q8_128_bf16(hidden, rrms_in, norm_w, signs, out_q8)


@torch.library.custom_op("bonsai9b::fused_gdn_norm_gate_perm_fwht_4096_q8_128", mutates_args=("out_q8",))
def op_fused_gdn_norm_gate_perm_fwht_4096_q8_128(
    gdn_out: torch.Tensor, z: torch.Tensor, ssm_norm_w: torch.Tensor, signs: torch.Tensor | None,
    out_q8: torch.Tensor, eps: float, num_v_heads: int, num_k_heads: int, permute_grouped: bool,
) -> None:
    _pq2_q8_ext().fused_gdn_norm_gate_perm_fwht_4096_q8_128(
        gdn_out, z, ssm_norm_w, signs, out_q8, eps, num_v_heads, num_k_heads, permute_grouped,
    )


@torch.library.custom_op("bonsai9b::fused_attn_sigmoid_gate_fwht_4096_q8_128", mutates_args=("out_q8",))
def op_fused_attn_sigmoid_gate_fwht_4096_q8_128(
    attn_out: torch.Tensor, gate: torch.Tensor, signs: torch.Tensor | None, out_q8: torch.Tensor,
) -> None:
    _pq2_q8_ext().fused_attn_sigmoid_gate_fwht_4096_q8_128(attn_out, gate, signs, out_q8)


@torch.library.custom_op("bonsai9b::pq2_mmvq_bf16", mutates_args=("out",))
def op_pq2_mmvq_bf16(qs: torch.Tensor, scales: torch.Tensor, q8: torch.Tensor, out: torch.Tensor, K: int) -> None:
    _pq2_q8_ext().pq2_mmvq_bf16(qs, scales, q8, out, K)


@torch.library.custom_op("bonsai9b::pq2_mmvq_swiglu_packed_bf16", mutates_args=("out",))
def op_pq2_mmvq_swiglu_packed_bf16(
    up_gate_qs: torch.Tensor, up_gate_scales: torch.Tensor, q8: torch.Tensor, out: torch.Tensor, K: int,
) -> None:
    _pq2_q8_ext().pq2_mmvq_swiglu_packed_bf16(up_gate_qs, up_gate_scales, q8, out, K)


@torch.library.custom_op("bonsai9b::pq2_dequant_bf16", mutates_args=("out",))
def op_pq2_dequant_bf16(qs: torch.Tensor, scales: torch.Tensor, out: torch.Tensor) -> None:
    _pq2_q8_ext().pq2_dequant_bf16(qs, scales, out)


@torch.library.custom_op("bonsai9b::pq2_embedding_bf16", mutates_args=("out",))
def op_pq2_embedding_bf16(
    qs: torch.Tensor, scales: torch.Tensor, ids: torch.Tensor, out: torch.Tensor, vocab_size: int,
) -> None:
    _pq2_q8_ext().pq2_embedding_bf16(qs, scales, ids, out, vocab_size)


@torch.library.custom_op("bonsai9b::quantize_q8_32_bf16", mutates_args=("out_q8",))
def op_quantize_q8_32_bf16(x: torch.Tensor, out_q8: torch.Tensor) -> None:
    _pq2_q8_ext().quantize_q8_32_bf16(x, out_q8)


@torch.library.custom_op("bonsai9b::q8_0_mmvq_bf16", mutates_args=("out",))
def op_q8_0_mmvq_bf16(qs: torch.Tensor, scales: torch.Tensor, q8: torch.Tensor, out: torch.Tensor, K: int) -> None:
    _pq2_q8_ext().q8_0_mmvq_bf16(qs, scales, q8, out, K)


@torch.library.custom_op("bonsai9b::q8_0_mmvq_swiglu_packed_bf16", mutates_args=("out",))
def op_q8_0_mmvq_swiglu_packed_bf16(
    up_gate_qs: torch.Tensor, up_gate_scales: torch.Tensor, q8: torch.Tensor, out: torch.Tensor, K: int,
) -> None:
    _pq2_q8_ext().q8_0_mmvq_swiglu_packed_bf16(up_gate_qs, up_gate_scales, q8, out, K)


@torch.library.custom_op("bonsai9b::q8_0_dequant_bf16", mutates_args=("out",))
def op_q8_0_dequant_bf16(qs: torch.Tensor, scales: torch.Tensor, out: torch.Tensor) -> None:
    _pq2_q8_ext().q8_0_dequant_bf16(qs, scales, out)


@torch.library.custom_op("bonsai9b::q8_0_embedding_bf16", mutates_args=("out",))
def op_q8_0_embedding_bf16(
    qs: torch.Tensor, scales: torch.Tensor, ids: torch.Tensor, out: torch.Tensor, vocab_size: int,
) -> None:
    _pq2_q8_ext().q8_0_embedding_bf16(qs, scales, ids, out, vocab_size)


@torch.library.custom_op("bonsai9b::fused_dflash_context_kv_write_packed_fp8", mutates_args=("kv_cache_u8",))
def op_fused_dflash_context_kv_write_packed_fp8(
    kv_all: torch.Tensor, k_norm_all: torch.Tensor,
    cos_buf: torch.Tensor, sin_buf: torch.Tensor, slots: torch.Tensor,
    kv_cache_u8: torch.Tensor, num_layers: int, num_kv_heads: int, page_size: int, eps: float,
) -> None:
    _pq2_q8_ext().fused_dflash_context_kv_write_packed_fp8(
        kv_all, k_norm_all, cos_buf, sin_buf, slots, kv_cache_u8, num_layers, num_kv_heads, page_size, eps,
    )


@torch.library.custom_op("bonsai9b::fused_dflash_qkv_norm_rope_bf16", mutates_args=("q_out", "k_out", "v_out"))
def op_fused_dflash_qkv_norm_rope_bf16(
    qkv_all: torch.Tensor, q_norm_w: torch.Tensor, k_norm_w: torch.Tensor,
    cos_buf: torch.Tensor, sin_buf: torch.Tensor,
    q_out: torch.Tensor, k_out: torch.Tensor, v_out: torch.Tensor,
    num_heads: int, num_kv_heads: int, eps: float,
) -> None:
    _pq2_q8_ext().fused_dflash_qkv_norm_rope_bf16(
        qkv_all, q_norm_w, k_norm_w, cos_buf, sin_buf, q_out, k_out, v_out, num_heads, num_kv_heads, eps,
    )


@torch.library.custom_op("bonsai9b::quantize_q8_32_q4_bf16", mutates_args=("out_q8",))
def op_quantize_q8_32_q4_bf16(x: torch.Tensor, out_q8: torch.Tensor) -> None:
    _pq2_q8_ext().quantize_q8_32_q4_bf16(x, out_q8)


@torch.library.custom_op("bonsai9b::quantize_q8_32_q4_3x_bf16", mutates_args=("vy0", "vy1", "vy2"))
def op_quantize_q8_32_q4_3x_bf16(
    x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor,
    vy0: torch.Tensor, vy1: torch.Tensor, vy2: torch.Tensor,
) -> None:
    _pq2_q8_ext().quantize_q8_32_q4_3x_bf16(x0, x1, x2, vy0, vy1, vy2)


@torch.library.custom_op("bonsai9b::q4_0_mmvq_bf16", mutates_args=("out",))
def op_q4_0_mmvq_bf16(qs: torch.Tensor, scales: torch.Tensor, q8: torch.Tensor, out: torch.Tensor, K: int) -> None:
    _pq2_q8_ext().q4_0_mmvq_bf16(qs, scales, q8, out, K)


@torch.library.custom_op("bonsai9b::q4_0_mmvq_3out_bf16", mutates_args=("out_q", "out_k", "out_v"))
def op_q4_0_mmvq_3out_bf16(
    qs_q: torch.Tensor, sc_q: torch.Tensor, vy_q: torch.Tensor, out_q: torch.Tensor,
    qs_k: torch.Tensor, sc_k: torch.Tensor, vy_k: torch.Tensor, out_k: torch.Tensor,
    qs_v: torch.Tensor, sc_v: torch.Tensor, vy_v: torch.Tensor, out_v: torch.Tensor,
    K: int,
) -> None:
    _pq2_q8_ext().q4_0_mmvq_3out_bf16(
        qs_q, sc_q, vy_q, out_q,
        qs_k, sc_k, vy_k, out_k,
        qs_v, sc_v, vy_v, out_v,
        K,
    )


@torch.library.custom_op("bonsai9b::q4_0_mmvq_softcap_fp32", mutates_args=("out_fp32",))
def op_q4_0_mmvq_softcap_fp32(
    qs: torch.Tensor, scales: torch.Tensor, q8: torch.Tensor, out_fp32: torch.Tensor, K: int, softcap: float,
) -> None:
    _pq2_q8_ext().q4_0_mmvq_softcap_fp32(qs, scales, q8, out_fp32, K, softcap)


@torch.library.custom_op("bonsai9b::q4_0_folded_head_add_softcap_fp32", mutates_args=("out_fp32",))
def op_q4_0_folded_head_add_softcap_fp32(
    qs: torch.Tensor, scales: torch.Tensor,
    latent: torch.Tensor, bias: torch.Tensor, base_logits: torch.Tensor,
    out_fp32: torch.Tensor, softcap: float,
    d_keep: torch.Tensor | None = None,
) -> None:
    _pq2_q8_ext().q4_0_folded_head_add_softcap_fp32(qs, scales, latent, bias, base_logits, out_fp32, softcap, d_keep)


@torch.library.custom_op(
    "bonsai9b::q4_0_folded_head_top64_fp32",
    mutates_args=("out_fp32", "scratch_i32", "cand_keys", "cand_vals", "out_scores", "out_ids"),
)
def op_q4_0_folded_head_top64_fp32(
    qs: torch.Tensor, scales: torch.Tensor,
    latent: torch.Tensor, bias: torch.Tensor, base_logits: torch.Tensor,
    out_fp32: torch.Tensor, scratch_i32: torch.Tensor,
    cand_keys: torch.Tensor, cand_vals: torch.Tensor,
    out_scores: torch.Tensor, out_ids: torch.Tensor,
    softcap: float,
    d_keep: torch.Tensor | None = None,
) -> None:
    _pq2_q8_ext().q4_0_folded_head_top64_fp32(
        qs, scales, latent, bias, base_logits,
        out_fp32, scratch_i32, cand_keys, cand_vals, out_scores, out_ids, softcap, d_keep,
    )


@torch.library.custom_op("bonsai9b::q4_0_mmvq_swiglu_packed_bf16", mutates_args=("out",))
def op_q4_0_mmvq_swiglu_packed_bf16(
    up_gate_qs: torch.Tensor, up_gate_scales: torch.Tensor, q8: torch.Tensor, out: torch.Tensor, K: int,
) -> None:
    _pq2_q8_ext().q4_0_mmvq_swiglu_packed_bf16(up_gate_qs, up_gate_scales, q8, out, K)


@torch.library.custom_op("bonsai9b::q4_0_tc_gemm_bf16", mutates_args=("out",))
def op_q4_0_tc_gemm_bf16(
    qs: torch.Tensor,
    scales: torch.Tensor,
    q8: torch.Tensor,
    out: torch.Tensor,
    bias: torch.Tensor | None,
    K: int,
) -> None:
    _pq2_q8_ext().q4_0_tc_gemm_bf16(qs, scales, q8, out, bias, K)


@torch.library.custom_op("bonsai9b::q4_0_hmma_bf16", mutates_args=("out",))
def op_q4_0_hmma_bf16(
    qs: torch.Tensor,
    scales: torch.Tensor,
    x: torch.Tensor,
    out: torch.Tensor,
    bias: torch.Tensor | None,
    K: int,
    d_active_m: torch.Tensor | None = None,
) -> None:
    _pq2_q8_ext().q4_0_hmma_bf16(qs, scales, x, out, bias, K, d_active_m)


@torch.library.custom_op("bonsai9b::q4_0_dequant_bf16", mutates_args=("out",))
def op_q4_0_dequant_bf16(qs: torch.Tensor, scales: torch.Tensor, out: torch.Tensor) -> None:
    _pq2_q8_ext().q4_0_dequant_bf16(qs, scales, out)


@torch.library.custom_op("bonsai9b::q4_0_embedding_bf16", mutates_args=("out",))
def op_q4_0_embedding_bf16(
    qs: torch.Tensor, scales: torch.Tensor, ids: torch.Tensor, out: torch.Tensor, vocab_size: int,
) -> None:
    _pq2_q8_ext().q4_0_embedding_bf16(qs, scales, ids, out, vocab_size)


@torch.library.custom_op("bonsai9b::q4_0_gpu_cache_lookup", mutates_args=("cold_ids", "hit_slots"))
def op_q4_0_gpu_cache_lookup(
    ids: torch.Tensor,
    cache_tags: torch.Tensor,
    cold_ids: torch.Tensor,
    hit_slots: torch.Tensor,
    vocab_size: int,
    num_sets: int,
) -> None:
    _pq2_q8_ext().q4_0_gpu_cache_lookup(ids, cache_tags, cold_ids, hit_slots, vocab_size, num_sets)


@torch.library.custom_op("bonsai9b::q4_0_hybrid_embed_dequant_bf16", mutates_args=("out",))
def op_q4_0_hybrid_embed_dequant_bf16(
    cache_qs: torch.Tensor,
    cache_scales: torch.Tensor,
    staged_qs: torch.Tensor,
    staged_scales: torch.Tensor,
    hit_slots: torch.Tensor,
    cold_ids: torch.Tensor,
    out: torch.Tensor,
    cache_slots: int,
) -> None:
    _pq2_q8_ext().q4_0_hybrid_embed_dequant_bf16(
        cache_qs, cache_scales, staged_qs, staged_scales, hit_slots, cold_ids, out, cache_slots,
    )


@torch.library.custom_op("bonsai9b::q4_0_gpu_cache_insert", mutates_args=("cache_qs", "cache_scales", "cache_tags", "cache_rr"))
def op_q4_0_gpu_cache_insert(
    cold_ids: torch.Tensor,
    staged_qs: torch.Tensor,
    staged_scales: torch.Tensor,
    cache_qs: torch.Tensor,
    cache_scales: torch.Tensor,
    cache_tags: torch.Tensor,
    cache_rr: torch.Tensor,
    n: int,
    hidden_size: int,
    num_sets: int,
) -> None:
    _pq2_q8_ext().q4_0_gpu_cache_insert(
        cold_ids, staged_qs, staged_scales, cache_qs, cache_scales, cache_tags, cache_rr,
        n, hidden_size, num_sets,
    )


@torch.library.custom_op("bonsai9b::fused_dflash_block_attn_merge_bf16", mutates_args=("out",))
def op_fused_dflash_block_attn_merge_bf16(
    q: torch.Tensor, k_blk: torch.Tensor, v_blk: torch.Tensor,
    o_ctx: torch.Tensor, lse_ctx_log2: torch.Tensor, ctx_seqlens: torch.Tensor,
    out: torch.Tensor, blk: int,
) -> None:
    _pq2_q8_ext().fused_dflash_block_attn_merge_bf16(
        q, k_blk, v_blk, o_ctx, lse_ctx_log2, ctx_seqlens, out, blk,
    )


def fwht_4096(
    x: torch.Tensor,
    signs: torch.Tensor | None,
    *,
    inverse: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(x)
    op_fwht_4096_bf16(x.contiguous(), signs, inverse, out)
    return out


def pq2_embedding(
    qs: torch.Tensor,
    scales: torch.Tensor,
    ids: torch.Tensor,
    *,
    vocab_size: int,
    hidden_size: int,
    signs: torch.Tensor | None = None,
) -> torch.Tensor:
    out = torch.empty((ids.numel(), hidden_size), dtype=torch.bfloat16, device=qs.device)
    op_pq2_embedding_bf16(qs, scales, ids.contiguous(), out, vocab_size)
    if signs is not None:
        fwht_4096(out, signs, inverse=True, out=out)
    return out


def q8_0_embedding(
    qs: torch.Tensor,
    scales: torch.Tensor,
    ids: torch.Tensor,
    *,
    vocab_size: int,
    hidden_size: int,
) -> torch.Tensor:
    flat_ids = ids.reshape(-1).contiguous()
    out = torch.empty((flat_ids.numel(), hidden_size), dtype=torch.bfloat16, device=qs.device)
    op_q8_0_embedding_bf16(qs, scales, flat_ids, out, vocab_size)
    return out.view(*ids.shape, hidden_size)


def q4_0_embedding(
    qs: torch.Tensor,
    scales: torch.Tensor,
    ids: torch.Tensor,
    *,
    vocab_size: int,
    hidden_size: int,
) -> torch.Tensor:
    flat_ids = ids.reshape(-1).contiguous()
    out = torch.empty((flat_ids.numel(), hidden_size), dtype=torch.bfloat16, device=qs.device)
    op_q4_0_embedding_bf16(qs, scales, flat_ids, out, vocab_size)
    return out.view(*ids.shape, hidden_size)


def _sync_default_stream_if_needed(device: torch.device) -> None:
    """Serialize non-blocking stream writes after CoreStorage DeviceRegion.grow()'s stream-0 memset."""
    cur = torch.cuda.current_stream(device)
    default = torch.cuda.default_stream(device)
    if cur != default:
        cur.wait_stream(default)


def repack_pq2_0_persistent(w_pq2_gpu: torch.Tensor, out_features: int, in_features: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack GGUF PQ2_0 GPU bytes into persistent 16B-aligned (qs, scales)."""
    nb = out_features * (in_features // 128)
    qs = persistent_empty((nb * 8,), torch.int32, w_pq2_gpu.device)
    scales = persistent_empty((nb,), torch.float16, w_pq2_gpu.device)
    _sync_default_stream_if_needed(w_pq2_gpu.device)
    _pq2_q8_ext().repack_pq2_0_aligned(w_pq2_gpu, qs, scales)
    return qs, scales


def repack_q8_0_persistent(w_q8_gpu: torch.Tensor, out_features: int, in_features: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack GGUF Q8_0 GPU bytes into persistent 16B-aligned (qs, scales)."""
    nb32 = out_features * (in_features // 32)
    qs = persistent_empty((nb32 * 8,), torch.int32, w_q8_gpu.device)
    scales = persistent_empty((nb32,), torch.float16, w_q8_gpu.device)
    _sync_default_stream_if_needed(w_q8_gpu.device)
    _pq2_q8_ext().repack_q8_0_aligned(w_q8_gpu, qs, scales)
    return qs, scales


def quantize_q4_0_from_q8_0_persistent(w_q8_gpu: torch.Tensor, out_features: int, in_features: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize GGUF Q8_0 GPU bytes directly into persistent 16B-aligned Q4_0 (qs, scales)."""
    nb32 = out_features * (in_features // 32)
    qs = persistent_empty((nb32 * 4,), torch.int32, w_q8_gpu.device)
    scales = persistent_empty((nb32,), torch.float16, w_q8_gpu.device)
    _sync_default_stream_if_needed(w_q8_gpu.device)
    _pq2_q8_ext().quantize_q4_0_from_q8_0_aligned(w_q8_gpu, qs, scales)
    return qs, scales


class PQ2Linear:
    """Aligned PQ2_0 linear with FWHT-4096: MMVQ/INT8-TC for M<=16, chunked dequant+cuBLAS for M>16."""

    def __init__(
        self,
        qs: torch.Tensor,
        scales: torch.Tensor,
        out_features: int,
        in_features: int,
        *,
        signs: torch.Tensor | None,
        workspace: PTQ1Workspace,
        gdn_v_perm: tuple[int, int, int] | None = None,
    ):
        self.qs = qs
        self.scales = scales
        self.out_features = out_features
        self.in_features = in_features
        self.signs = signs
        self.workspace = workspace
        self.gdn_v_perm = gdn_v_perm

    def __call__(
        self,
        x: torch.Tensor,
        *,
        pre_rotated_q8: torch.Tensor | None = None,
        pre_rotated_bf16: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        M = x.shape[0]
        K = self.in_features
        N = self.out_features

        if M <= 16 or (K % 512 == 0 and K >= 512):
            if out is None:
                out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            if pre_rotated_q8 is not None:
                q8 = pre_rotated_q8
            else:
                src = x
                if self.gdn_v_perm is not None:
                    rep, nk, hd = self.gdn_v_perm
                    src = src.view(M, rep, nk, hd).transpose(1, 2).contiguous().view(M, K)
                q8 = torch.empty((q8_128_pq2_bytes(M, K),), dtype=torch.uint8, device=x.device)
                if self.signs is not None:
                    op_fused_fwht_4096_q8_128_bf16(src.contiguous(), self.signs, q8)
                else:
                    op_quantize_q8_128_pq2_bf16(src.contiguous(), q8)
            op_pq2_mmvq_bf16(self.qs, self.scales, q8, out, K)
            return out

        if pre_rotated_bf16 is not None:
            src = pre_rotated_bf16
        else:
            src = x
            if self.gdn_v_perm is not None:
                rep, nk, hd = self.gdn_v_perm
                src = src.view(M, rep, nk, hd).transpose(1, 2).contiguous().view(M, K)
            if self.signs is not None:
                rot = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
                op_fwht_4096_bf16(src.contiguous(), self.signs, False, rot)
                src = rot

        max_elems = self.workspace.max_dequant_elems
        chunk_rows = max(64, (max_elems // K) & ~63)
        if chunk_rows >= N:
            w_bf16 = torch.empty((N, K), dtype=torch.bfloat16, device=x.device)
            op_pq2_dequant_bf16(self.qs, self.scales, w_bf16)
            return torch.mm(src, w_bf16.t())
        bpr = K // 128
        w_bf16 = torch.empty((min(chunk_rows, N), K), dtype=torch.bfloat16, device=x.device)
        chunks = []
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            rows = end - start
            w_view = w_bf16[:rows]
            op_pq2_dequant_bf16(self.qs[start * bpr * 8 : end * bpr * 8], self.scales[start * bpr : end * bpr], w_view)
            chunks.append(torch.mm(src, w_view.t()))
        return torch.cat(chunks, dim=1)


class PQ2SwiGLU:
    """Fused row-interleaved PQ2_0 SwiGLU (up row 2r, gate row 2r+1) for M<=16, chunked dequant for M>16."""

    def __init__(
        self,
        up_gate_qs: torch.Tensor,
        up_gate_scales: torch.Tensor,
        out_features: int,
        in_features: int,
        *,
        signs: torch.Tensor | None,
        workspace: PTQ1Workspace,
    ):
        self.up_gate_qs = up_gate_qs
        self.up_gate_scales = up_gate_scales
        self.out_features = out_features
        self.in_features = in_features
        self.signs = signs
        self.workspace = workspace

    def __call__(
        self,
        x: torch.Tensor,
        *,
        pre_rotated_q8: torch.Tensor | None = None,
        pre_rotated_bf16: torch.Tensor | None = None,
    ) -> torch.Tensor:
        M = x.shape[0]
        K = self.in_features
        N = self.out_features

        if M <= 16 or (K % 512 == 0 and K >= 512):
            out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            q8 = pre_rotated_q8
            if q8 is None:
                q8 = torch.empty((q8_128_pq2_bytes(M, K),), dtype=torch.uint8, device=x.device)
                if self.signs is not None:
                    op_fused_fwht_4096_q8_128_bf16(x.contiguous(), self.signs, q8)
                else:
                    op_quantize_q8_128_pq2_bf16(x.contiguous(), q8)
            op_pq2_mmvq_swiglu_packed_bf16(self.up_gate_qs, self.up_gate_scales, q8, out, K)
            return out

        src = pre_rotated_bf16
        if src is None:
            if self.signs is not None:
                rot = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
                op_fwht_4096_bf16(x.contiguous(), self.signs, False, rot)
                src = rot
            else:
                src = x

        max_elems = self.workspace.max_dequant_elems
        chunk_rows = max(32, (max_elems // (2 * K)) & ~31)
        bpr = K // 128
        w_bf16 = torch.empty((2 * min(chunk_rows, N), K), dtype=torch.bfloat16, device=x.device)
        chunks = []
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            rows = end - start
            w_view = w_bf16[: 2 * rows]
            op_pq2_dequant_bf16(
                self.up_gate_qs[start * 2 * bpr * 8 : end * 2 * bpr * 8],
                self.up_gate_scales[start * 2 * bpr : end * 2 * bpr],
                w_view,
            )
            ug = torch.mm(src, w_view.t()).view(M, rows, 2)
            chunks.append(torch.nn.functional.silu(ug[:, :, 1]) * ug[:, :, 0])
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)


class Q8Linear:
    """Aligned Q8_0 linear: MMVQ/INT8-TC for M<=16, chunked dequant+cuBLAS for M>16."""

    def __init__(
        self,
        qs: torch.Tensor,
        scales: torch.Tensor,
        out_features: int,
        in_features: int,
        *,
        workspace: PTQ1Workspace,
        bias: torch.Tensor | None = None,
    ):
        self.qs = qs
        self.scales = scales
        self.out_features = out_features
        self.in_features = in_features
        self.workspace = workspace
        self.bias = bias

    def __call__(self, x: torch.Tensor, *, pre_q8: torch.Tensor | None = None) -> torch.Tensor:
        M = x.shape[0]
        K = self.in_features
        N = self.out_features
        if M <= 16:
            out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            q8 = pre_q8
            if q8 is None:
                q8 = torch.empty((q8_32_bytes(M, K),), dtype=torch.uint8, device=x.device)
                op_quantize_q8_32_bf16(x.contiguous(), q8)
            op_q8_0_mmvq_bf16(self.qs, self.scales, q8, out, K)
            if self.bias is not None:
                out = out + self.bias
            return out

        max_elems = self.workspace.max_dequant_elems
        chunk_rows = max(64, (max_elems // K) & ~63)
        if chunk_rows >= N:
            w_bf16 = torch.empty((N, K), dtype=torch.bfloat16, device=x.device)
            op_q8_0_dequant_bf16(self.qs, self.scales, w_bf16)
            out = torch.mm(x, w_bf16.t())
            if self.bias is not None:
                op_vit_bias_add_inplace_bf16(out, self.bias)
            return out
        nb32 = K // 32
        w_bf16 = torch.empty((min(chunk_rows, N), K), dtype=torch.bfloat16, device=x.device)
        chunks = []
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            rows = end - start
            w_view = w_bf16[:rows]
            op_q8_0_dequant_bf16(self.qs[start * nb32 * 8 : end * nb32 * 8], self.scales[start * nb32 : end * nb32], w_view)
            chunks.append(torch.mm(x, w_view.t()))
        out = torch.cat(chunks, dim=1)
        if self.bias is not None:
            out.add_(self.bias)
        return out


class Q8SwiGLU:
    """Fused row-interleaved Q8_0 SwiGLU (up row 2r, gate row 2r+1) for M<=16, chunked dequant for M>16."""

    def __init__(
        self,
        up_gate_qs: torch.Tensor,
        up_gate_scales: torch.Tensor,
        out_features: int,
        in_features: int,
        *,
        workspace: PTQ1Workspace,
    ):
        self.up_gate_qs = up_gate_qs
        self.up_gate_scales = up_gate_scales
        self.out_features = out_features
        self.in_features = in_features
        self.workspace = workspace

    def __call__(self, x: torch.Tensor, *, pre_q8: torch.Tensor | None = None) -> torch.Tensor:
        M = x.shape[0]
        K = self.in_features
        N = self.out_features
        if M <= 16:
            out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            q8 = pre_q8
            if q8 is None:
                q8 = torch.empty((q8_32_bytes(M, K),), dtype=torch.uint8, device=x.device)
                op_quantize_q8_32_bf16(x.contiguous(), q8)
            op_q8_0_mmvq_swiglu_packed_bf16(self.up_gate_qs, self.up_gate_scales, q8, out, K)
            return out

        max_elems = self.workspace.max_dequant_elems
        chunk_rows = max(32, (max_elems // (2 * K)) & ~31)
        nb32 = K // 32
        w_bf16 = torch.empty((2 * min(chunk_rows, N), K), dtype=torch.bfloat16, device=x.device)
        chunks = []
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            rows = end - start
            w_view = w_bf16[: 2 * rows]
            op_q8_0_dequant_bf16(
                self.up_gate_qs[start * 2 * nb32 * 8 : end * 2 * nb32 * 8],
                self.up_gate_scales[start * 2 * nb32 : end * 2 * nb32],
                w_view,
            )
            ug = torch.mm(x, w_view.t()).view(M, rows, 2)
            chunks.append(torch.nn.functional.silu(ug[:, :, 1]) * ug[:, :, 0])
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)


class Q4Linear:
    """Aligned Q4_0 linear: MMVQ/INT8-TC for M<=16, chunked dequant+cuBLAS (or opt-in HMMA/TC) for M>16."""

    def __init__(
        self,
        qs: torch.Tensor,
        scales: torch.Tensor,
        out_features: int,
        in_features: int,
        *,
        workspace: PTQ1Workspace,
        bias: torch.Tensor | None = None,
        use_hmma_prefill: bool = False,
    ):
        self.qs = qs
        self.scales = scales
        self.out_features = out_features
        self.in_features = in_features
        self.workspace = workspace
        self.bias = bias
        self.use_hmma_prefill = bool(use_hmma_prefill)

    def __call__(
        self,
        x: torch.Tensor | None,
        *,
        pre_q8: torch.Tensor | None = None,
        pre_q8_tc: torch.Tensor | None = None,
        num_rows: int | None = None,
        d_active_m: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q8 = pre_q8 if pre_q8 is not None else pre_q8_tc
        if x is None:
            assert q8 is not None and num_rows is not None, "num_rows and pre_q8/pre_q8_tc are required when x is None"
        M = int(num_rows) if num_rows is not None else int(x.shape[0])
        device = q8.device if q8 is not None else x.device
        K = self.in_features
        N = self.out_features
        if self.use_hmma_prefill:
            # v7/v11 Zero-Waste: 128x128 1x8w st2 mb2 GROUP_M=2 hits 8.6-8.95 TF across all M>=128 shapes,
            # beating q8_32+TC by 11.6ms at M=128 and dequant+cuBLAS by 30-40ms at M=768 with d_active_m early-exit!
            if q8 is None and M >= 128 and K <= 3072:
                assert x is not None
                out = torch.empty((M, N), dtype=torch.bfloat16, device=device)
                op_q4_0_hmma_bf16(self.qs, self.scales, x.contiguous(), out, self.bias, K, d_active_m)
                return out
            if q8 is None:
                assert x is not None
                q8 = torch.empty((q8_32_bytes(M, K),), dtype=torch.uint8, device=device)
                op_quantize_q8_32_q4_bf16(x.contiguous(), q8)
            out = torch.empty((M, N), dtype=torch.bfloat16, device=device)
            if M <= 16:
                op_q4_0_mmvq_bf16(self.qs, self.scales, q8, out, K)
                if self.bias is not None:
                    out = out + self.bias
                return out
            op_q4_0_tc_gemm_bf16(self.qs, self.scales, q8, out, self.bias, K)
            return out

        if M <= 16:
            if q8 is None:
                assert x is not None
                q8 = torch.empty((q8_32_bytes(M, K),), dtype=torch.uint8, device=device)
                op_quantize_q8_32_q4_bf16(x.contiguous(), q8)
            out = torch.empty((M, N), dtype=torch.bfloat16, device=device)
            op_q4_0_mmvq_bf16(self.qs, self.scales, q8, out, K)
            if self.bias is not None:
                out = out + self.bias
            return out

        assert x is not None
        max_elems = self.workspace.max_dequant_elems
        chunk_rows = max(64, (max_elems // K) & ~63)
        if chunk_rows >= N:
            w_bf16 = torch.empty((N, K), dtype=torch.bfloat16, device=device)
            op_q4_0_dequant_bf16(self.qs, self.scales, w_bf16)
            out = torch.mm(x, w_bf16.t())
            if self.bias is not None:
                op_vit_bias_add_inplace_bf16(out, self.bias)
            return out
        nb32 = K // 32
        w_bf16 = torch.empty((min(chunk_rows, N), K), dtype=torch.bfloat16, device=device)
        chunks = []
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            rows = end - start
            w_view = w_bf16[:rows]
            op_q4_0_dequant_bf16(self.qs[start * nb32 * 4 : end * nb32 * 4], self.scales[start * nb32 : end * nb32], w_view)
            chunks.append(torch.mm(x, w_view.t()))
        out = torch.cat(chunks, dim=1)
        if self.bias is not None:
            out.add_(self.bias)
        return out



class Q4SwiGLU:
    """Fused row-interleaved Q4_0 SwiGLU (up row 2r, gate row 2r+1) for M<=16, chunked dequant for M>16."""

    def __init__(
        self,
        up_gate_qs: torch.Tensor,
        up_gate_scales: torch.Tensor,
        out_features: int,
        in_features: int,
        *,
        workspace: PTQ1Workspace,
    ):
        self.up_gate_qs = up_gate_qs
        self.up_gate_scales = up_gate_scales
        self.out_features = out_features
        self.in_features = in_features
        self.workspace = workspace

    def __call__(self, x: torch.Tensor, *, pre_q8: torch.Tensor | None = None) -> torch.Tensor:
        M = x.shape[0]
        K = self.in_features
        N = self.out_features
        if M <= 16:
            out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            q8 = pre_q8
            if q8 is None:
                q8 = torch.empty((q8_32_bytes(M, K),), dtype=torch.uint8, device=x.device)
                op_quantize_q8_32_q4_bf16(x.contiguous(), q8)
            op_q4_0_mmvq_swiglu_packed_bf16(self.up_gate_qs, self.up_gate_scales, q8, out, K)
            return out

        max_elems = self.workspace.max_dequant_elems
        chunk_rows = max(32, (max_elems // (2 * K)) & ~31)
        nb32 = K // 32
        w_bf16 = torch.empty((2 * min(chunk_rows, N), K), dtype=torch.bfloat16, device=x.device)
        chunks = []
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            rows = end - start
            w_view = w_bf16[: 2 * rows]
            op_q4_0_dequant_bf16(
                self.up_gate_qs[start * 2 * nb32 * 4 : end * 2 * nb32 * 4],
                self.up_gate_scales[start * 2 * nb32 : end * 2 * nb32],
                w_view,
            )
            ug = torch.mm(x, w_view.t()).view(M, rows, 2)
            chunks.append(torch.nn.functional.silu(ug[:, :, 1]) * ug[:, :, 0])
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)


@torch.library.custom_op("bonsai9b::q2_s128_mmvq_bf16", mutates_args=("out",))
def op_q2_s128_mmvq_bf16(qs: torch.Tensor, scales: torch.Tensor, q8: torch.Tensor, out: torch.Tensor, K: int) -> None:
    _pq2_q8_ext().q2_s128_mmvq_bf16(qs, scales, q8, out, K)


@torch.library.custom_op("bonsai9b::q2_s128_mmvq_swiglu_packed_bf16", mutates_args=("out",))
def op_q2_s128_mmvq_swiglu_packed_bf16(
    up_gate_qs: torch.Tensor, up_gate_scales: torch.Tensor, q8: torch.Tensor, out: torch.Tensor, K: int,
) -> None:
    _pq2_q8_ext().q2_s128_mmvq_swiglu_packed_bf16(up_gate_qs, up_gate_scales, q8, out, K)


@torch.library.custom_op("bonsai9b::q2_s128_dequant_bf16", mutates_args=("out",))
def op_q2_s128_dequant_bf16(qs: torch.Tensor, scales: torch.Tensor, out: torch.Tensor) -> None:
    _pq2_q8_ext().q2_s128_dequant_bf16(qs, scales, out)


def quantize_q2_s128_fwht1024_persistent(w_bf16_gpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate BF16 weights [N, K] (K % 1024 == 0) with FWHT-1024 and quantize to 2-bit Q2_S128."""
    N, K = w_bf16_gpu.shape
    if K % 1024 != 0:
        raise ValueError(f"Q2_S128 FWHT-1024 requires K divisible by 1024, got {K}")
    bpr = K // 128
    nb = N * bpr
    qs = persistent_empty((nb * 8,), torch.int32, w_bf16_gpu.device)
    scales = persistent_empty((nb,), torch.float16, w_bf16_gpu.device)
    chunk = 2048
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        rows = end - start
        w_src = w_bf16_gpu[start:end].contiguous()
        w_rot = torch.empty_like(w_src)
        op_fwht_1024_bf16(w_src, None, False, w_rot)
        wg = w_rot.float().view(rows, bpr, 128)
        d = wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8) * 0.9957
        for _ in range(4):
            q = torch.clamp(torch.round(wg / d + 1.5), 0.0, 3.0)
            lvl = q - 1.5
            d = ((wg * lvl).sum(dim=-1, keepdim=True) / (lvl * lvl).sum(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_min(1e-8)
        d_fp16 = d.squeeze(-1).to(torch.float16).contiguous()
        d_ref = d_fp16.float().unsqueeze(-1).clamp_min(1e-8)
        q_u8 = torch.clamp(torch.round(wg / d_ref + 1.5), 0.0, 3.0).to(torch.uint8).contiguous()
        scales[start * bpr : end * bpr].copy_(d_fp16.reshape(-1))
        _pq2_q8_ext().pack_q2_s128(q_u8, qs[start * bpr * 8 : end * bpr * 8])
        del w_src, w_rot, wg, d, q, lvl, d_fp16, d_ref, q_u8
    return qs, scales


def quantize_q2_s128_fwht1024_swiglu_persistent(
    w_up_bf16: torch.Tensor,
    w_gate_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleave (up row 2r, gate row 2r+1) and quantize with FWHT-1024 to 2-bit Q2_S128."""
    if w_up_bf16.shape != w_gate_bf16.shape:
        raise ValueError(f"Mismatched SwiGLU shapes: {w_up_bf16.shape} vs {w_gate_bf16.shape}")
    N, K = w_up_bf16.shape
    if K % 1024 != 0:
        raise ValueError(f"Q2_S128 FWHT-1024 requires K divisible by 1024, got {K}")
    bpr = K // 128
    nb = 2 * N * bpr
    qs = persistent_empty((nb * 8,), torch.int32, w_up_bf16.device)
    scales = persistent_empty((nb,), torch.float16, w_up_bf16.device)
    chunk = 1024
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        rows = end - start
        pair = torch.stack((w_up_bf16[start:end], w_gate_bf16[start:end]), dim=1).reshape(2 * rows, K).contiguous()
        w_rot = torch.empty_like(pair)
        op_fwht_1024_bf16(pair, None, False, w_rot)
        wg = w_rot.float().view(2 * rows, bpr, 128)
        d = wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8) * 0.9957
        for _ in range(4):
            q = torch.clamp(torch.round(wg / d + 1.5), 0.0, 3.0)
            lvl = q - 1.5
            d = ((wg * lvl).sum(dim=-1, keepdim=True) / (lvl * lvl).sum(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_min(1e-8)
        d_fp16 = d.squeeze(-1).to(torch.float16).contiguous()
        d_ref = d_fp16.float().unsqueeze(-1).clamp_min(1e-8)
        q_u8 = torch.clamp(torch.round(wg / d_ref + 1.5), 0.0, 3.0).to(torch.uint8).contiguous()
        scales[start * 2 * bpr : end * 2 * bpr].copy_(d_fp16.reshape(-1))
        _pq2_q8_ext().pack_q2_s128(q_u8, qs[start * 2 * bpr * 8 : end * 2 * bpr * 8])
        del pair, w_rot, wg, d, q, lvl, d_fp16, d_ref, q_u8
    return qs, scales


class Q2S128Linear:
    """Aligned 2-bit symmetric 4-level (Q2_S128) linear with FWHT-1024: MMVQ/INT8-TC for M<=16, dequant+cuBLAS for M>16."""

    def __init__(
        self,
        qs: torch.Tensor,
        scales: torch.Tensor,
        out_features: int,
        in_features: int,
        *,
        workspace: PTQ1Workspace,
    ):
        self.qs = qs
        self.scales = scales
        self.out_features = out_features
        self.in_features = in_features
        self.workspace = workspace

    def __call__(self, x: torch.Tensor, *, pre_rotated_q8: torch.Tensor | None = None) -> torch.Tensor:
        M = x.shape[0]
        K = self.in_features
        N = self.out_features

        if M <= 16:
            out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            q8 = pre_rotated_q8
            if q8 is None:
                q8 = torch.empty((q8_128_pq2_bytes(M, K),), dtype=torch.uint8, device=x.device)
                op_fused_fwht_1024_q8_pt_bf16(x.contiguous(), None, q8)
            op_q2_s128_mmvq_bf16(self.qs, self.scales, q8, out, K)
            return out

        rot = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
        op_fwht_1024_bf16(x.contiguous(), None, False, rot)
        max_elems = self.workspace.max_dequant_elems
        chunk_rows = max(64, (max_elems // K) & ~63)
        if chunk_rows >= N:
            w_bf16 = torch.empty((N, K), dtype=torch.bfloat16, device=x.device)
            op_q2_s128_dequant_bf16(self.qs, self.scales, w_bf16)
            return torch.mm(rot, w_bf16.t())
        bpr = K // 128
        w_bf16 = torch.empty((min(chunk_rows, N), K), dtype=torch.bfloat16, device=x.device)
        chunks = []
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            rows = end - start
            w_view = w_bf16[:rows]
            op_q2_s128_dequant_bf16(self.qs[start * bpr * 8 : end * bpr * 8], self.scales[start * bpr : end * bpr], w_view)
            chunks.append(torch.mm(rot, w_view.t()))
        return torch.cat(chunks, dim=1)


class Q2S128SwiGLU:
    """Fused row-interleaved Q2_S128 SwiGLU (up row 2r, gate row 2r+1) with FWHT-1024."""

    def __init__(
        self,
        up_gate_qs: torch.Tensor,
        up_gate_scales: torch.Tensor,
        out_features: int,
        in_features: int,
        *,
        workspace: PTQ1Workspace,
    ):
        self.up_gate_qs = up_gate_qs
        self.up_gate_scales = up_gate_scales
        self.out_features = out_features
        self.in_features = in_features
        self.workspace = workspace

    def __call__(self, x: torch.Tensor, *, pre_rotated_q8: torch.Tensor | None = None) -> torch.Tensor:
        M = x.shape[0]
        K = self.in_features
        N = self.out_features

        if M <= 16:
            out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            q8 = pre_rotated_q8
            if q8 is None:
                q8 = torch.empty((q8_128_pq2_bytes(M, K),), dtype=torch.uint8, device=x.device)
                op_fused_fwht_1024_q8_pt_bf16(x.contiguous(), None, q8)
            op_q2_s128_mmvq_swiglu_packed_bf16(self.up_gate_qs, self.up_gate_scales, q8, out, K)
            return out

        rot = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
        op_fwht_1024_bf16(x.contiguous(), None, False, rot)
        max_elems = self.workspace.max_dequant_elems
        chunk_rows = max(32, (max_elems // (2 * K)) & ~31)
        bpr = K // 128
        w_bf16 = torch.empty((2 * min(chunk_rows, N), K), dtype=torch.bfloat16, device=x.device)
        chunks = []
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            rows = end - start
            w_view = w_bf16[: 2 * rows]
            op_q2_s128_dequant_bf16(
                self.up_gate_qs[start * 2 * bpr * 8 : end * 2 * bpr * 8],
                self.up_gate_scales[start * 2 * bpr : end * 2 * bpr],
                w_view,
            )
            ug = torch.mm(rot, w_view.t()).view(M, rows, 2)
            chunks.append(torch.nn.functional.silu(ug[:, :, 1]) * ug[:, :, 0])
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)

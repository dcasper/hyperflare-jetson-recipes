# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PyTorch custom_op wrappers for SM87 Inkling-2-Mini CUDA kernels."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import torch
from torch.utils.cpp_extension import load as load_cpp_extension

from ignition.preparation.persistent import persistent_empty


@lru_cache(maxsize=1)
def _inkling2_ext():
    import importlib.util, os
    name = "hyperflare_inkling2_sm87_cuda"
    for root in (
        os.environ.get("TORCH_EXTENSIONS_DIR"),
        os.path.expanduser("~/.cache/torch_extensions"),
        "/home/david/.cache/torch_extensions",
    ):
        if not root:
            continue
        for cand in (
            Path(root) / name / f"{name}.so",
            *Path(root).glob(f"*/{name}/{name}.so"),
        ):
            if cand.is_file():
                spec = importlib.util.spec_from_file_location(name, str(cand))
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    return mod
    src = Path(__file__).resolve().parents[1] / "csrc" / "inkling2_sm87_ops.cu"
    return load_cpp_extension(
        name="hyperflare_inkling2_sm87_cuda",
        sources=[str(src)],
        extra_include_paths=[str(src.parent)],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )


def _sync_default_stream_if_needed(device: torch.device) -> None:
    cur = torch.cuda.current_stream(device)
    default = torch.cuda.default_stream(device)
    if cur != default:
        cur.wait_stream(default)


def quantize_bf16_to_q4_0_persistent(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a 2D BF16 weight [N, K] into persistent 16B-aligned Q4_0 (qs, scales)."""
    if w_bf16.dtype != torch.bfloat16 or w_bf16.ndim != 2 or (w_bf16.shape[1] % 32) != 0:
        raise ValueError(f"Q4_0 packing requires 2D BF16 with K % 32 == 0, got {tuple(w_bf16.shape)} {w_bf16.dtype}")
    N, K = w_bf16.shape
    nb32 = N * (K // 32)
    device = w_bf16.device
    qs = persistent_empty((nb32 * 4,), torch.int32, device)
    scales = persistent_empty((nb32,), torch.float16, device)
    _sync_default_stream_if_needed(device)
    _inkling2_ext().quantize_bf16_to_q4_0(w_bf16.contiguous(), qs, scales)
    return qs, scales


@torch.library.custom_op("inkling2::residual_mix", mutates_args=("outs",))
def op_residual_mix(
    sources: list[torch.Tensor],
    addend: torch.Tensor | None,
    queries: torch.Tensor,
    norms: list[torch.Tensor],
    outs: list[torch.Tensor],
    eps: float,
    d_active_m: torch.Tensor | None = None,
) -> None:
    _inkling2_ext().inkling2_residual_mix(sources, addend, queries, norms, outs, eps, d_active_m)


@torch.library.custom_op("inkling2::cross_pass_prepare", mutates_args=("n0", "n1", "diff"))
def op_cross_pass_prepare(
    s0: torch.Tensor, s1: torch.Tensor,
    n0: torch.Tensor, n1: torch.Tensor, diff: torch.Tensor, eps: float,
) -> None:
    _inkling2_ext().inkling2_cross_pass_prepare(s0, s1, n0, n1, diff, eps)


@torch.library.custom_op("inkling2::norm_cat_cross_pass", mutates_args=("out_cat",))
def op_norm_cat_cross_pass(
    hidden: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor, probs: torch.Tensor,
    out_cat: torch.Tensor, stream_idx: int, num_streams: int, eps: float,
    d_active_m: torch.Tensor | None = None,
) -> None:
    _inkling2_ext().inkling2_norm_cat_cross_pass(hidden, n0, n1, probs, out_cat, stream_idx, num_streams, eps, d_active_m)


@torch.library.custom_op("inkling2::gate_mix_rmsnorm", mutates_args=("out",))
def op_gate_mix_rmsnorm(
    hidden: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor, probs: torch.Tensor,
    forget_gain: torch.Tensor, norm_w: torch.Tensor, out: torch.Tensor,
    stream_idx: int, num_streams: int, eps: float,
    d_active_m: torch.Tensor | None = None,
) -> None:
    _inkling2_ext().inkling2_gate_mix_rmsnorm(
        hidden, n0, n1, probs, forget_gain, norm_w, out, stream_idx, num_streams, eps, d_active_m,
    )


@torch.library.custom_op("inkling2::norm_cat_cross_pass_3x", mutates_args=("out_q", "out_k", "out_v"))
def op_norm_cat_cross_pass_3x(
    hidden: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor, probs: torch.Tensor,
    out_q: torch.Tensor, out_k: torch.Tensor, out_v: torch.Tensor,
    base_stream_idx: int, num_streams: int, eps: float,
    d_active_m: torch.Tensor | None = None,
) -> None:
    _inkling2_ext().inkling2_norm_cat_cross_pass_3x(
        hidden, n0, n1, probs, out_q, out_k, out_v, base_stream_idx, num_streams, eps, d_active_m
    )


@torch.library.custom_op("inkling2::gate_mix_rmsnorm_3x", mutates_args=("out_q", "out_k", "out_v"))
def op_gate_mix_rmsnorm_3x(
    hidden: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor, probs: torch.Tensor,
    fg_q: torch.Tensor, fg_k: torch.Tensor, fg_v: torch.Tensor, norm_w: torch.Tensor,
    out_q: torch.Tensor, out_k: torch.Tensor, out_v: torch.Tensor,
    base_stream_idx: int, num_streams: int, eps: float,
    d_active_m: torch.Tensor | None = None,
) -> None:
    _inkling2_ext().inkling2_gate_mix_rmsnorm_3x(
        hidden, n0, n1, probs, fg_q, fg_k, fg_v, norm_w, out_q, out_k, out_v, base_stream_idx, num_streams, eps, d_active_m
    )


@torch.library.custom_op("inkling2::fused_sigmoid_gate_quantize_q8_32", mutates_args=("out_q8",))
def op_fused_sigmoid_gate_quantize_q8_32(
    x: torch.Tensor, qg: torch.Tensor, out_q8: torch.Tensor, round_bf16_inter: bool = False,
) -> None:
    _inkling2_ext().inkling2_fused_sigmoid_gate_quantize_q8_32(x, qg, out_q8, round_bf16_inter)


@torch.library.custom_op("inkling2::fused_gate_mix_rmsnorm_fwht128_q8_128", mutates_args=("out_bf16", "out_q8"))
def op_fused_gate_mix_rmsnorm_fwht128_q8_128(
    hidden: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor, probs: torch.Tensor,
    forget_gain: torch.Tensor, norm_w: torch.Tensor, signs: torch.Tensor | None,
    out_bf16: torch.Tensor, out_q8: torch.Tensor,
    stream_idx: int, num_streams: int, eps: float, tc_layout: bool, use_fwht: bool,
    d_active_m: torch.Tensor | None = None,
) -> None:
    _inkling2_ext().inkling2_fused_gate_mix_rmsnorm_fwht128_q8_128(
        hidden, n0, n1, probs, forget_gain, norm_w, signs, out_bf16, out_q8,
        stream_idx, num_streams, eps, tc_layout, use_fwht, d_active_m
    )


@torch.library.custom_op("inkling2::sconv_static_pair", mutates_args=("hist0", "out0", "hist1", "out1"))
def op_sconv_static_pair(
    x0: torch.Tensor, w0: torch.Tensor, hist0: torch.Tensor, out0: torch.Tensor,
    x1: torch.Tensor, w1: torch.Tensor, hist1: torch.Tensor, out1: torch.Tensor,
    state_rows: torch.Tensor, starts: torch.Tensor, lengths: torch.Tensor,
    cu_seqlens_q: torch.Tensor, commit: bool,
) -> None:
    _inkling2_ext().inkling2_sconv_static_pair(
        x0, w0, hist0, out0, x1, w1, hist1, out1, state_rows, starts, lengths, cu_seqlens_q, commit
    )


@torch.library.custom_op("inkling2::sconv_static", mutates_args=("history", "out"))
def op_sconv_static(
    x: torch.Tensor, weight: torch.Tensor, history: torch.Tensor,
    state_rows: torch.Tensor, starts: torch.Tensor, lengths: torch.Tensor, cu_seqlens_q: torch.Tensor,
    out: torch.Tensor, commit: bool,
) -> None:
    _inkling2_ext().inkling2_sconv_static(
        x, weight, history, state_rows, starts, lengths, cu_seqlens_q, out, commit,
    )


@torch.library.custom_op("inkling2::sconv_dynamic", mutates_args=("history", "out"))
def op_sconv_dynamic(
    x: torch.Tensor, static_w: torch.Tensor, dynamic_w: torch.Tensor, history: torch.Tensor,
    state_rows: torch.Tensor, starts: torch.Tensor, lengths: torch.Tensor, cu_seqlens_q: torch.Tensor,
    out: torch.Tensor, kv_heads: int, head_dim: int, commit: bool,
) -> None:
    _inkling2_ext().inkling2_sconv_dynamic(
        x, static_w, dynamic_w, history, state_rows, starts, lengths, cu_seqlens_q,
        out, kv_heads, head_dim, commit,
    )


@torch.library.custom_op("inkling2::sconv_commit", mutates_args=("history",))
def op_sconv_commit(
    x: torch.Tensor, history: torch.Tensor,
    state_rows: torch.Tensor, starts: torch.Tensor, lengths: torch.Tensor, cu_seqlens_q: torch.Tensor,
) -> None:
    _inkling2_ext().inkling2_sconv_commit(x, history, state_rows, starts, lengths, cu_seqlens_q)


@torch.library.custom_op("inkling2::qkv_prep_write_fp8", mutates_args=("q_out", "rel_out", "k_cache", "v_cache"))
def op_qkv_prep_write_fp8(
    q_in: torch.Tensor, q_scale: torch.Tensor,
    rel_in: torch.Tensor, rel_scale: torch.Tensor,
    k_in: torch.Tensor, v_in: torch.Tensor,
    q_out: torch.Tensor, rel_out: torch.Tensor,
    k_cache: torch.Tensor, v_cache: torch.Tensor,
    positions: torch.Tensor, req_of_tok: torch.Tensor,
    state_rows: torch.Tensor, page_table: torch.Tensor,
    ring_len: int, qk_threshold: float, rel_threshold: float,
    use_log_scale: bool, log_floor: float, log_alpha: float, eps: float,
) -> None:
    _inkling2_ext().inkling2_qkv_prep_write_fp8(
        q_in, q_scale, rel_in, rel_scale, k_in, v_in, q_out, rel_out,
        k_cache, v_cache, positions, req_of_tok, state_rows, page_table,
        ring_len, qk_threshold, rel_threshold, use_log_scale, log_floor, log_alpha, eps,
    )


@torch.library.custom_op("inkling2::attn_decode_fp8", mutates_args=("partial_o", "partial_ml", "out"))
def op_attn_decode_fp8(
    q: torch.Tensor, rel: torch.Tensor, rpb_rows: torch.Tensor, sinks: torch.Tensor,
    k_cache: torch.Tensor, v_cache: torch.Tensor,
    state_rows: torch.Tensor, starts: torch.Tensor, lengths: torch.Tensor, page_table: torch.Tensor,
    partial_o: torch.Tensor, partial_ml: torch.Tensor, out: torch.Tensor,
    ring_len: int, window_size: int, num_splits: int, qk_scale: float,
) -> None:
    _inkling2_ext().inkling2_attn_decode_fp8(
        q, rel, rpb_rows, sinks, k_cache, v_cache,
        state_rows, starts, lengths, page_table, partial_o, partial_ml, out,
        ring_len, window_size, num_splits, qk_scale,
    )


@torch.library.custom_op("inkling2::attn_prefill_fp8", mutates_args=("out",))
def op_attn_prefill_fp8(
    q: torch.Tensor, rel: torch.Tensor, rpb_rows: torch.Tensor, sinks: torch.Tensor,
    k_cache: torch.Tensor, v_cache: torch.Tensor,
    state_rows: torch.Tensor, starts: torch.Tensor, lengths: torch.Tensor,
    cu_seqlens_q: torch.Tensor, page_table: torch.Tensor,
    out: torch.Tensor, ring_len: int, window_size: int, max_q_len: int, qk_scale: float,
) -> None:
    _inkling2_ext().inkling2_attn_prefill_fp8(
        q, rel, rpb_rows, sinks, k_cache, v_cache,
        state_rows, starts, lengths, cu_seqlens_q, page_table, out,
        ring_len, window_size, max_q_len, qk_scale,
    )


@torch.library.custom_op("inkling2::attn_verify_fp8", mutates_args=("partial_o", "partial_ml", "out"))
def op_attn_verify_fp8(
    q: torch.Tensor, rel: torch.Tensor, rpb_rows: torch.Tensor, sinks: torch.Tensor,
    k_cache: torch.Tensor, v_cache: torch.Tensor,
    state_rows: torch.Tensor, starts: torch.Tensor, lengths: torch.Tensor,
    cu_seqlens_q: torch.Tensor, page_table: torch.Tensor,
    partial_o: torch.Tensor, partial_ml: torch.Tensor, out: torch.Tensor,
    ring_len: int, window_size: int, max_q_len: int, num_splits: int, qk_scale: float,
) -> None:
    _inkling2_ext().inkling2_attn_verify_fp8(
        q, rel, rpb_rows, sinks, k_cache, v_cache,
        state_rows, starts, lengths, cu_seqlens_q, page_table,
        partial_o, partial_ml, out,
        ring_len, window_size, max_q_len, num_splits, qk_scale,
    )


@torch.library.custom_op(
    "inkling2::qkv_prep_write_k4v8",
    mutates_args=("q_out", "rel_out", "k_cache", "ksf_cache", "v_cache"),
)
def op_qkv_prep_write_k4v8(
    q_in: torch.Tensor, q_scale: torch.Tensor,
    rel_in: torch.Tensor, rel_scale: torch.Tensor,
    k_in: torch.Tensor, v_in: torch.Tensor,
    q_out: torch.Tensor, rel_out: torch.Tensor,
    k_cache: torch.Tensor, ksf_cache: torch.Tensor, v_cache: torch.Tensor,
    positions: torch.Tensor, req_of_tok: torch.Tensor,
    state_rows: torch.Tensor, page_table: torch.Tensor,
    ring_len: int,
    qk_threshold: float, rel_threshold: float,
    use_log_scale: bool, log_floor: float, log_alpha: float, eps: float,
) -> None:
    _inkling2_ext().inkling2_qkv_prep_write_k4v8(
        q_in, q_scale, rel_in, rel_scale, k_in, v_in, q_out, rel_out,
        k_cache, ksf_cache, v_cache, positions, req_of_tok, state_rows, page_table,
        ring_len, qk_threshold, rel_threshold, use_log_scale, log_floor, log_alpha, eps,
    )


@torch.library.custom_op("inkling2::attn_prefill_k4v8", mutates_args=("out",))
def op_attn_prefill_k4v8(
    q: torch.Tensor, rel: torch.Tensor, rpb_rows: torch.Tensor, sinks: torch.Tensor,
    k_cache: torch.Tensor, ksf_cache: torch.Tensor, v_cache: torch.Tensor,
    state_rows: torch.Tensor, starts: torch.Tensor, lengths: torch.Tensor,
    cu_seqlens_q: torch.Tensor, page_table: torch.Tensor,
    out: torch.Tensor, ring_len: int, window_size: int, max_q_len: int, qk_scale: float,
) -> None:
    _inkling2_ext().inkling2_attn_prefill_k4v8(
        q, rel, rpb_rows, sinks, k_cache, ksf_cache, v_cache,
        state_rows, starts, lengths, cu_seqlens_q, page_table, out,
        ring_len, window_size, max_q_len, qk_scale,
    )


@torch.library.custom_op("inkling2::attn_verify_k4v8", mutates_args=("partial_o", "partial_ml", "out"))
def op_attn_verify_k4v8(
    q: torch.Tensor, rel: torch.Tensor, rpb_rows: torch.Tensor, sinks: torch.Tensor,
    k_cache: torch.Tensor, ksf_cache: torch.Tensor, v_cache: torch.Tensor,
    state_rows: torch.Tensor, starts: torch.Tensor, lengths: torch.Tensor,
    cu_seqlens_q: torch.Tensor, page_table: torch.Tensor,
    partial_o: torch.Tensor, partial_ml: torch.Tensor, out: torch.Tensor,
    ring_len: int, window_size: int, max_q_len: int, num_splits: int, qk_scale: float,
) -> None:
    _inkling2_ext().inkling2_attn_verify_k4v8(
        q, rel, rpb_rows, sinks, k_cache, ksf_cache, v_cache,
        state_rows, starts, lengths, cu_seqlens_q, page_table,
        partial_o, partial_ml, out,
        ring_len, window_size, max_q_len, num_splits, qk_scale,
    )


@torch.library.custom_op("inkling2::topk8_router", mutates_args=("topk_ids", "topk_weights"))
def op_topk8_router(
    logits: torch.Tensor, bias: torch.Tensor,
    topk_ids: torch.Tensor, topk_weights: torch.Tensor, route_scale: float,
    d_active_m: torch.Tensor | None = None,
) -> None:
    _inkling2_ext().inkling2_topk8_router(logits, bias, topk_ids, topk_weights, route_scale, d_active_m)


@torch.library.custom_op("inkling2::sigmoid_gate_bf16", mutates_args=("out",))
def op_sigmoid_gate_bf16(x: torch.Tensor, gate: torch.Tensor, out: torch.Tensor) -> None:
    _inkling2_ext().inkling2_sigmoid_gate_bf16(x, gate, out)


@torch.library.custom_op("inkling2::softcap_fp32", mutates_args=("dst",))
def op_softcap_fp32(src: torch.Tensor, dst: torch.Tensor, cap: float) -> None:
    _inkling2_ext().inkling2_softcap_fp32(src, dst, cap)


@torch.library.custom_op("inkling2::rmsnorm_bf16", mutates_args=("out",))
def op_rmsnorm_bf16(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, eps: float) -> None:
    _inkling2_ext().inkling2_rmsnorm_bf16(x, weight, out, eps)


@torch.library.custom_op("inkling2::sconv_commit_batched", mutates_args=("history_pool",))
def op_sconv_commit_batched(
    x_all: torch.Tensor, history_pool: torch.Tensor, role_idx: int,
    state_rows: torch.Tensor, starts: torch.Tensor, lengths: torch.Tensor, cu_seqlens_q: torch.Tensor,
) -> None:
    _inkling2_ext().inkling2_sconv_commit_batched(
        x_all, history_pool, role_idx, state_rows, starts, lengths, cu_seqlens_q,
    )


@torch.library.custom_op(
    "inkling2::qkv_prep_write_k4v8_fused",
    mutates_args=("q_out", "rel_out", "k_cache", "ksf_cache", "v_cache"),
)
def op_qkv_prep_write_k4v8_fused(
    qg_in: torch.Tensor, q_scale: torch.Tensor,
    rel_in: torch.Tensor, rel_scale: torch.Tensor,
    k_in: torch.Tensor, v_in: torch.Tensor,
    q_out: torch.Tensor, rel_out: torch.Tensor,
    k_cache: torch.Tensor, ksf_cache: torch.Tensor, v_cache: torch.Tensor,
    positions: torch.Tensor, req_of_tok: torch.Tensor,
    state_rows: torch.Tensor, page_table: torch.Tensor,
    ring_len: int,
    qk_threshold: float, rel_threshold: float,
    use_log_scale: bool, log_floor: float, log_alpha: float, eps: float,
) -> None:
    _inkling2_ext().inkling2_qkv_prep_write_k4v8_fused(
        qg_in, q_scale, rel_in, rel_scale, k_in, v_in, q_out, rel_out,
        k_cache, ksf_cache, v_cache, positions, req_of_tok, state_rows, page_table,
        ring_len, qk_threshold, rel_threshold, use_log_scale, log_floor, log_alpha, eps,
    )


@torch.library.custom_op("inkling2::sigmoid_gate_strided_bf16", mutates_args=("out",))
def op_sigmoid_gate_strided_bf16(
    x: torch.Tensor, qg: torch.Tensor, out: torch.Tensor, d_active_m: torch.Tensor | None = None,
) -> None:
    _inkling2_ext().inkling2_sigmoid_gate_strided_bf16(x, qg, out, d_active_m)


@torch.library.custom_op("inkling2::add2_bf16", mutates_args=("out",))
def op_add2_bf16(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, d_active_m: torch.Tensor | None = None,
) -> None:
    _inkling2_ext().inkling2_add2_bf16(a, b, out, d_active_m)


@torch.library.custom_op("inkling2::add3_bf16", mutates_args=("out",))
def op_add3_bf16(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor, d_active_m: torch.Tensor | None = None,
) -> None:
    _inkling2_ext().inkling2_add3_bf16(a, b, c, out, d_active_m)


@torch.library.custom_op("inkling2::bf16_router_topk8", mutates_args=("topk_ids", "topk_weights"))
def op_bf16_router_topk8(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
    topk_ids: torch.Tensor, topk_weights: torch.Tensor, route_scale: float,
) -> None:
    _inkling2_ext().inkling2_bf16_router_topk8(x, weight, bias, topk_ids, topk_weights, route_scale)


@torch.library.custom_op("inkling2::cross_pass_probs", mutates_args=("probs",))
def op_cross_pass_probs(diff: torch.Tensor, queries_t: torch.Tensor, probs: torch.Tensor) -> None:
    _inkling2_ext().inkling2_cross_pass_probs(diff, queries_t, probs)


@torch.library.custom_op("inkling2::bf16_linear_small_m", mutates_args=("out",))
def op_bf16_linear_small_m(
    x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None, out: torch.Tensor,
) -> None:
    _inkling2_ext().inkling2_bf16_linear_small_m(x, w, bias, out)


@torch.library.custom_op("inkling2::bf16_linear_3x", mutates_args=("y0", "y1", "y2"))
def op_bf16_linear_3x(
    x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor,
    w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
    y0: torch.Tensor, y1: torch.Tensor, y2: torch.Tensor,
) -> None:
    _inkling2_ext().inkling2_bf16_linear_3x(x0, x1, x2, w0, w1, w2, y0, y1, y2)


@torch.library.custom_op("inkling2::bf16_linear_2x", mutates_args=("y0", "y1"))
def op_bf16_linear_2x(
    x0: torch.Tensor, x1: torch.Tensor,
    w0: torch.Tensor, w1: torch.Tensor,
    y0: torch.Tensor, y1: torch.Tensor,
) -> None:
    _inkling2_ext().inkling2_bf16_linear_2x(x0, x1, w0, w1, y0, y1)


@torch.library.custom_op("inkling2::dspark_mix_features", mutates_args=("out",))
def op_dspark_mix_features(
    features: torch.Tensor, alpha_row: torch.Tensor, norm_w: torch.Tensor, out: torch.Tensor, eps: float,
) -> None:
    _inkling2_ext().inkling2_dspark_mix_features(features, alpha_row, norm_w, out, eps)


@torch.library.custom_op("inkling2::dspark_recurrent_gate", mutates_args=("new_state", "latent"))
def op_dspark_recurrent_gate(
    dyn: torch.Tensor, fixed: torch.Tensor, state: torch.Tensor,
    new_state: torch.Tensor, latent: torch.Tensor,
) -> None:
    _inkling2_ext().inkling2_dspark_recurrent_gate(dyn, fixed, state, new_state, latent)


@torch.library.custom_op("inkling2::add_softcap_fp32", mutates_args=("out",))
def op_add_softcap_fp32(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, cap: float) -> None:
    _inkling2_ext().inkling2_add_softcap_fp32(a, b, out, cap)


def bf16_linear(
    x: torch.Tensor, w: torch.Tensor, *, bias: torch.Tensor | None = None, fp32_out: bool = False
) -> torch.Tensor:
    M = int(x.shape[0])
    N = int(w.shape[0])
    if M <= 8:
        out = torch.empty((M, N), dtype=torch.float32 if fp32_out else torch.bfloat16, device=x.device)
        op_bf16_linear_small_m(x.contiguous(), w.contiguous(), bias, out)
        return out
    y = torch.nn.functional.linear(x, w)
    if fp32_out:
        y = y.float()
    if bias is not None:
        y = y + bias
    return y


def bf16_linear_3x(
    x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor,
    w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M = int(x0.shape[0])
    K = int(x0.shape[1])
    N = int(w0.shape[0])
    if M in (1, 2, 4, 8) and (K & 63) == 0 and (N & 15) == 0:
        y0 = torch.empty((M, N), dtype=torch.bfloat16, device=x0.device)
        y1 = torch.empty((M, N), dtype=torch.bfloat16, device=x0.device)
        y2 = torch.empty((M, N), dtype=torch.bfloat16, device=x0.device)
        op_bf16_linear_3x(
            x0.contiguous(), x1.contiguous(), x2.contiguous(),
            w0.contiguous(), w1.contiguous(), w2.contiguous(),
            y0, y1, y2,
        )
        return y0, y1, y2
    return (
        bf16_linear(x0, w0),
        bf16_linear(x1, w1),
        bf16_linear(x2, w2),
    )


def bf16_linear_2x(
    x0: torch.Tensor, x1: torch.Tensor,
    w0: torch.Tensor, w1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    M = int(x0.shape[0])
    K = int(x0.shape[1])
    N = int(w0.shape[0])
    if M in (1, 2, 4, 8) and (K & 7) == 0:
        y0 = torch.empty((M, N), dtype=torch.bfloat16, device=x0.device)
        y1 = torch.empty((M, N), dtype=torch.bfloat16, device=x0.device)
        op_bf16_linear_2x(
            x0.contiguous(), x1.contiguous(),
            w0.contiguous(), w1.contiguous(),
            y0, y1,
        )
        return y0, y1
    return bf16_linear(x0, w0), bf16_linear(x1, w1)


def add2_bf16(
    a: torch.Tensor, b: torch.Tensor, *, d_active_m: torch.Tensor | None = None
) -> torch.Tensor:
    out = torch.empty_like(a)
    op_add2_bf16(a.contiguous(), b.contiguous(), out, d_active_m)
    return out


def add3_bf16(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, *, d_active_m: torch.Tensor | None = None
) -> torch.Tensor:
    out = torch.empty_like(a)
    op_add3_bf16(a.contiguous(), b.contiguous(), c.contiguous(), out, d_active_m)
    return out


def bf16_router_topk8(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    route_scale: float = 8.0,
    *,
    d_active_m: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    T = int(x.shape[0])
    ids = torch.empty((T, 8), dtype=torch.int32, device=x.device)
    wts = torch.empty((T, 8), dtype=torch.float32, device=x.device)
    if T > 16:
        logits = (
            torch.nn.functional.linear(x, weight)
            if weight.dtype == torch.bfloat16
            else torch.nn.functional.linear(x.float(), weight)
        )
        op_topk8_router(logits.contiguous(), bias.contiguous(), ids, wts, float(route_scale), d_active_m)
        return ids, wts
    op_bf16_router_topk8(x.contiguous(), weight.contiguous(), bias.contiguous(), ids, wts, float(route_scale))
    return ids, wts


def rmsnorm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    out = torch.empty_like(x)
    op_rmsnorm_bf16(x.contiguous(), weight.contiguous(), out, float(eps))
    return out


def residual_mix(
    sources: list[torch.Tensor],
    queries: torch.Tensor,
    *,
    norms: list[torch.Tensor] | None = None,
    addend: torch.Tensor | None = None,
    eps: float = 1e-6,
    d_active_m: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    T, H = sources[0].shape
    device = sources[0].device
    n_streams = queries.shape[0]
    norm_list = [] if norms is None else list(norms)
    out_dtype = torch.bfloat16 if norm_list else torch.float32
    outs = [torch.empty((T, H), dtype=out_dtype, device=device) for _ in range(n_streams)]
    op_residual_mix([s.contiguous() for s in sources], addend, queries.contiguous(), norm_list, outs, float(eps), d_active_m)
    return outs


def topk8_router(
    logits: torch.Tensor, bias: torch.Tensor, route_scale: float = 8.0
) -> tuple[torch.Tensor, torch.Tensor]:
    T = logits.shape[0]
    ids = torch.empty((T, 8), dtype=torch.int32, device=logits.device)
    wts = torch.empty((T, 8), dtype=torch.float32, device=logits.device)
    op_topk8_router(logits.contiguous(), bias.contiguous(), ids, wts, float(route_scale))
    return ids, wts

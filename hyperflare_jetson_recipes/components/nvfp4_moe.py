# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 Native NVFP4, Q3_B16 & Q2_B16 Top-K MoE + fused Qwen4 glue ops for Jetson Orin."""

from __future__ import annotations

from functools import lru_cache
import importlib.util
from pathlib import Path
import torch
from torch.utils.cpp_extension import load as load_cpp_extension


@lru_cache(maxsize=1)
def _nvfp4_ext():
    src = Path(__file__).resolve().parents[1] / "csrc" / "nvfp4_moe_ops.cu"
    name = "hyperflare_nvfp4_moe_sm87_cuda"
    # Fast-path: load prebuilt cached .so directly (avoids ninja/nvcc requirement on worker nodes).
    cache_root = Path.home() / ".cache" / "torch_extensions"
    if cache_root.is_dir():
        for so in sorted(cache_root.glob(f"*/{name}/{name}.so"), key=lambda p: p.stat().st_mtime, reverse=True):
            if so.stat().st_mtime >= src.stat().st_mtime:
                spec = importlib.util.spec_from_file_location(name, str(so))
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    return mod
    return load_cpp_extension(
        name=name,
        sources=[str(src)],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-arch=sm_87"],
        verbose=False,
    )


class NVFP4Workspace:
    """Shared CUDA-graph-safe MoE scratch buffers (reused across all layers)."""

    def __init__(
        self,
        device: torch.device,
        *,
        max_tokens: int,
        hidden: int,
        intermediate: int,
        topk: int,
        num_experts: int,
    ):
        self.device = device
        self.max_tokens = int(max_tokens)
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.topk = int(topk)
        self.num_experts = int(num_experts)

        max_slots = self.max_tokens * self.topk
        max_tiles = self.num_experts + (max_slots // 4) + 2

        self.inter_decode = torch.empty(
            (min(self.max_tokens, 16), self.topk, self.intermediate),
            dtype=torch.bfloat16,
            device=device,
        )
        self.sorted_slots = torch.empty((max_slots,), dtype=torch.int32, device=device)
        self.tile_expert = torch.empty((max_tiles,), dtype=torch.int32, device=device)
        self.tile_start = torch.empty((max_tiles,), dtype=torch.int32, device=device)
        self.tile_len = torch.empty((max_tiles,), dtype=torch.int32, device=device)
        self.d_num_tiles = torch.zeros((1,), dtype=torch.int32, device=device)
        self.inter_sorted = torch.empty((max_slots, self.intermediate), dtype=torch.bfloat16, device=device)
        self.out_f32 = torch.zeros((self.max_tokens, self.hidden), dtype=torch.float32, device=device)

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.inter_decode,
            self.sorted_slots,
            self.tile_expert,
            self.tile_start,
            self.tile_len,
            self.d_num_tiles,
            self.inter_sorted,
            self.out_f32,
        )


class NVFP4MoE:
    """Callable Top-K MoE module supporting native NVFP4 (4-bit), Q3_B16 (3-bit), and Q2_B16 (2-bit)."""

    def __init__(
        self,
        w13_q: torch.Tensor,
        w13_s: torch.Tensor,
        w13_outer: torch.Tensor,
        w2_q: torch.Tensor,
        w2_s: torch.Tensor,
        w2_outer: torch.Tensor,
        *,
        hidden_size: int,
        intermediate_size: int,
        gate_softcap: float,
        up_softcap: float,
        workspace: NVFP4Workspace,
        quant_mode: str = "nvfp4",
    ):
        self.w13_q = w13_q
        self.w13_s = w13_s
        self.w13_outer = w13_outer
        self.w2_q = w2_q
        self.w2_s = w2_s
        self.w2_outer = w2_outer
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.gate_softcap = float(gate_softcap)
        self.up_softcap = float(up_softcap)
        self.ws = workspace
        if quant_mode not in ("nvfp4", "q3", "q2"):
            raise ValueError(f"unsupported quant_mode {quant_mode!r}")
        self.quant_mode = quant_mode

    def __call__(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        d_active_m: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ext = _nvfp4_ext()
        M = int(x.shape[0])
        out = torch.empty((M, self.hidden_size), dtype=torch.bfloat16, device=x.device)
        # Use v6c direct vectorized decode for M<=8 when E>=128 (Qwen4 E=256: beats ver_v4 by -10..-15 ms!)
        # and M<=4 for smaller E (Inkling E=64: beats ver_v4 by -3.9 ms at M=4!).
        decode_max_m = 16 if self.ws.num_experts >= 128 else 4
        if M <= decode_max_m:
            if self.quant_mode == "q2":
                fn = ext.moe_q2_b16_decode_bf16
            elif self.quant_mode == "q3":
                fn = ext.moe_q3_b16_decode_bf16
            else:
                fn = ext.moe_nvfp4_decode_bf16
            fn(
                x.contiguous(),
                self.w13_q,
                self.w13_s,
                self.w13_outer,
                self.w2_q,
                self.w2_s,
                self.w2_outer,
                topk_ids.contiguous(),
                topk_weights.contiguous(),
                self.gate_softcap,
                self.up_softcap,
                self.ws.inter_decode[:M],
                out,
                d_active_m,
            )
            return out

        if M <= 16:
            if self.quant_mode == "q2":
                fn = ext.moe_q2_b16_verify_bf16
            elif self.quant_mode == "q3":
                fn = ext.moe_q3_b16_verify_bf16
            else:
                fn = ext.moe_nvfp4_verify_bf16
        elif self.quant_mode == "q2":
            fn = ext.moe_q2_b16_prefill_bf16
        elif self.quant_mode == "q3":
            fn = ext.moe_q3_b16_prefill_bf16
        else:
            fn = ext.moe_nvfp4_prefill_bf16
        fn(
            x.contiguous(),
            self.w13_q,
            self.w13_s,
            self.w13_outer,
            self.w2_q,
            self.w2_s,
            self.w2_outer,
            topk_ids.contiguous(),
            topk_weights.contiguous(),
            self.gate_softcap,
            self.up_softcap,
            self.ws.sorted_slots,
            self.ws.tile_expert,
            self.ws.tile_start,
            self.ws.tile_len,
            self.ws.d_num_tiles,
            self.ws.inter_sorted,
            self.ws.out_f32[:M],
            out,
            d_active_m,
        )
        return out


def mxfp8_to_nvfp4_expert(
    src_fp8: torch.Tensor,
    src_ue8m0: torch.Tensor,
    outer_scale: float,
    dst_q: torch.Tensor,
    dst_s: torch.Tensor,
) -> None:
    _nvfp4_ext().mxfp8_to_nvfp4_expert(src_fp8, src_ue8m0, float(outer_scale), dst_q, dst_s)


def nvfp4_to_q3_b16(
    src_q: torch.Tensor,
    src_s: torch.Tensor,
    dst_q: torch.Tensor,
    dst_s: torch.Tensor,
) -> None:
    _nvfp4_ext().nvfp4_to_q3_b16(src_q, src_s, dst_q, dst_s)


def nvfp4_to_q2_b16(
    src_q: torch.Tensor,
    src_s: torch.Tensor,
    dst_q: torch.Tensor,
    dst_s: torch.Tensor,
) -> None:
    _nvfp4_ext().nvfp4_to_q2_b16(src_q, src_s, dst_q, dst_s)


# ---- Fused Qwen4 Hyper-Connection, Router & Shared-Expert Glue Ops ----

def qwen4_hc_norm_bf16(
    res_hc: torch.Tensor, w_norm: torch.Tensor, eps: float, *, d_active_m: torch.Tensor | None = None,
) -> torch.Tensor:
    return _nvfp4_ext().qwen4_hc_norm_bf16(res_hc.contiguous(), w_norm.contiguous(), float(eps), d_active_m)


def qwen4_hc_silu_split_bf16(
    lo_inj: torch.Tensor, lr: int, hc: int, *, d_active_m: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _nvfp4_ext().qwen4_hc_silu_split_bf16(lo_inj.contiguous(), int(lr), int(hc), d_active_m)


def qwen4_hc_post_mix_bf16(
    xn_flat: torch.Tensor, gate: torch.Tensor, hc: int, *, d_active_m: torch.Tensor | None = None,
) -> torch.Tensor:
    return _nvfp4_ext().qwen4_hc_post_mix_bf16(xn_flat.contiguous(), gate.contiguous(), int(hc), d_active_m)


def qwen4_hc_combine_bf16(
    res_hc: torch.Tensor, blk: torch.Tensor, inj: torch.Tensor, *, d_active_m: torch.Tensor | None = None,
) -> torch.Tensor:
    return _nvfp4_ext().qwen4_hc_combine_bf16(res_hc.contiguous(), blk.contiguous(), inj.contiguous(), d_active_m)


def qwen4_router_topk8_f32(
    logits: torch.Tensor, *, d_active_m: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _nvfp4_ext().qwen4_router_topk8_f32(logits.contiguous(), d_active_m)


def qwen4_swiglu_bf16(
    sh_gu: torch.Tensor, *, d_active_m: torch.Tensor | None = None,
) -> torch.Tensor:
    return _nvfp4_ext().qwen4_swiglu_bf16(sh_gu.contiguous(), d_active_m)


def qwen4_sh_gate_add_bf16(
    cur: torch.Tensor,
    sh_gate_inp: torch.Tensor,
    sh_out: torch.Tensor,
    moe_out: torch.Tensor,
    *,
    d_active_m: torch.Tensor | None = None,
) -> torch.Tensor:
    return _nvfp4_ext().qwen4_sh_gate_add_bf16(
        cur.contiguous(), sh_gate_inp.contiguous(), sh_out.contiguous(), moe_out.contiguous(), d_active_m,
    )


def qwen4_hc_pack_fp8(
    res_hc: torch.Tensor, *, d_active_m: torch.Tensor | None = None,
) -> torch.Tensor:
    return _nvfp4_ext().qwen4_hc_pack_fp8(res_hc.contiguous(), d_active_m)


def qwen4_hc_unpack_fp8(
    pkt: torch.Tensor, hc: int, H: int, *, d_active_m: torch.Tensor | None = None,
) -> torch.Tensor:
    return _nvfp4_ext().qwen4_hc_unpack_fp8(pkt.contiguous(), int(hc), int(H), d_active_m)


def qwen4_gdn_norm_sigmoid_bf16(
    raw_out: torch.Tensor,
    z: torch.Tensor,
    w_norm: torch.Tensor,
    eps: float,
    *,
    d_active_m: torch.Tensor | None = None,
) -> torch.Tensor:
    return _nvfp4_ext().qwen4_gdn_norm_sigmoid_bf16(
        raw_out.contiguous(), z.contiguous(), w_norm.contiguous(), float(eps), d_active_m,
    )


def qwen4_bf16_linear_small_m(
    x: torch.Tensor, w: torch.Tensor, *, d_active_m: torch.Tensor | None = None,
) -> torch.Tensor:
    return _nvfp4_ext().qwen4_bf16_linear_small_m(x.contiguous(), w.contiguous(), d_active_m)


def qwen4_q4_0_shortlist_logits_f32(
    qs: torch.Tensor,
    scales: torch.Tensor,
    x: torch.Tensor,
    cand_ids: torch.Tensor,
    vocab_size: int,
    *,
    d_active_m: torch.Tensor | None = None,
) -> torch.Tensor:
    return _nvfp4_ext().qwen4_q4_0_shortlist_logits_f32(
        qs, scales, x.contiguous(), cand_ids.contiguous(), int(vocab_size), d_active_m,
    )


def qwen4_gdn_spec_chunk_conv_cuda(
    qkv: torch.Tensor,
    conv_w: torch.Tensor,
    conv_state_in: torch.Tensor,
    conv_state_out: torch.Tensor | None,
    out: torch.Tensor,
    rec_x: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    state_indices_in: torch.Tensor,
    layer_slot: int,
    step_offset: int,
) -> None:
    _nvfp4_ext().qwen4_gdn_spec_chunk_conv_cuda(
        qkv, conv_w, conv_state_in, conv_state_out, out, rec_x,
        cu_seqlens_q, state_indices_in, int(layer_slot), int(step_offset),
    )


def qwen4_gdn_spec_chunk_recurrent_cuda(
    conv_qkv: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_a: torch.Tensor,
    ssm_state_in: torch.Tensor,
    ssm_state_out: torch.Tensor | None,
    out: torch.Tensor,
    rec_k: torch.Tensor,
    rec_delta: torch.Tensor,
    rec_decay: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    state_indices_in: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    q_scale: float,
    eps: float,
    layer_slot: int,
    step_offset: int,
) -> None:
    _nvfp4_ext().qwen4_gdn_spec_chunk_recurrent_cuda(
        conv_qkv, alpha, beta, dt_bias, ssm_a, ssm_state_in, ssm_state_out,
        out, rec_k, rec_delta, rec_decay, cu_seqlens_q, state_indices_in,
        int(num_k_heads), int(num_v_heads), float(q_scale), float(eps),
        int(layer_slot), int(step_offset),
    )


def qwen4_vocab_top63_i32(
    logits: torch.Tensor,
    scratch_vals: torch.Tensor,
    scratch_ids: torch.Tensor,
    out_ids: torch.Tensor,
) -> None:
    _nvfp4_ext().qwen4_vocab_top63_i32(logits.contiguous(), scratch_vals, scratch_ids, out_ids)


def qwen4_shortlist_early_reject_i32(
    sl_logits: torch.Tensor,
    cand_ids: torch.Tensor,
    p_draft: torch.Tensor,
    valid_draft: torch.Tensor,
    seed_bits: torch.Tensor,
    rng_offset: torch.Tensor,
    params: torch.Tensor,
    top_k: torch.Tensor,
    grammar_en: torch.Tensor,
    t_len: torch.Tensor,
    alive_in: torch.Tensor,
    ci: int,
    margin: float = 0.40,
) -> torch.Tensor:
    return _nvfp4_ext().qwen4_shortlist_early_reject_i32(
        sl_logits.contiguous(),
        cand_ids.contiguous(),
        p_draft.contiguous(),
        valid_draft.contiguous(),
        seed_bits.contiguous(),
        rng_offset.contiguous(),
        params.contiguous(),
        top_k.contiguous(),
        grammar_en.contiguous(),
        t_len.contiguous(),
        alive_in.contiguous(),
        int(ci),
        float(margin),
    )


def qwen4_gdn_spec_chunk_recurrent_i8_cuda(
    conv_qkv: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_a: torch.Tensor,
    ssm_state_in: torch.Tensor,
    ssm_state_out: torch.Tensor | None,
    out: torch.Tensor,
    rec_k: torch.Tensor,
    rec_delta: torch.Tensor,
    rec_decay: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    state_indices_in: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    q_scale: float,
    eps: float,
    layer_slot: int,
    step_offset: int,
) -> None:
    _nvfp4_ext().qwen4_gdn_spec_chunk_recurrent_i8_cuda(
        conv_qkv, alpha, beta, dt_bias, ssm_a, ssm_state_in, ssm_state_out,
        out, rec_k, rec_delta, rec_decay, cu_seqlens_q, state_indices_in,
        int(num_k_heads), int(num_v_heads), float(q_scale), float(eps),
        int(layer_slot), int(step_offset),
    )


def qwen4_gdn_recurrent_i8_cuda(
    conv_qkv: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_a: torch.Tensor,
    ssm_state: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    state_indices: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    q_scale: float,
    eps: float,
) -> None:
    _nvfp4_ext().qwen4_gdn_recurrent_i8_cuda(
        conv_qkv, alpha, beta, dt_bias, ssm_a, ssm_state, out,
        cu_seqlens_q, state_indices, int(num_k_heads), int(num_v_heads),
        float(q_scale), float(eps),
    )


def qwen4_gdn_recurrent_bf16_prefill_cuda(
    conv_qkv: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_a: torch.Tensor,
    ssm_state: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    state_indices: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    q_scale: float,
    eps: float,
) -> None:
    M = int(conv_qkv.shape[0])
    dev = conv_qkv.device
    qn = torch.empty((M, int(num_k_heads), 128), dtype=torch.float32, device=dev)
    kn = torch.empty((M, int(num_k_heads), 128), dtype=torch.float32, device=dev)
    dec = torch.empty((M, int(num_v_heads)), dtype=torch.float32, device=dev)
    bet = torch.empty((M, int(num_v_heads)), dtype=torch.float32, device=dev)
    _nvfp4_ext().qwen4_gdn_recurrent_bf16_prefill_cuda(
        conv_qkv, alpha, beta, dt_bias, ssm_a, ssm_state, out,
        cu_seqlens_q, state_indices, qn, kn, dec, bet,
        int(num_k_heads), int(num_v_heads), float(q_scale), float(eps),
    )


def qwen4_gdn_commit_recurrent_all_i8_cuda(
    backing: torch.Tensor,
    rec_k: torch.Tensor,
    rec_delta: torch.Tensor,
    rec_decay: torch.Tensor,
    state_indices: torch.Tensor,
    counts: torch.Tensor,
    rec_base_off: int,
    rec_layer_stride: int,
    row_bytes: int,
    num_layers: int,
    num_k_heads: int,
    num_v_heads: int,
) -> None:
    _nvfp4_ext().qwen4_gdn_commit_recurrent_all_i8_cuda(
        backing, rec_k, rec_delta, rec_decay, state_indices, counts,
        int(rec_base_off), int(rec_layer_stride), int(row_bytes),
        int(num_layers), int(num_k_heads), int(num_v_heads),
    )

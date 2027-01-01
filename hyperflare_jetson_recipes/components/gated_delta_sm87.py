# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 CUDA-graph-capturable Gated DeltaNet (causal conv1d + recurrent delta rule)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import triton
import triton.language as tl

from ignition.preparation.persistent import persistent_empty


@dataclass
class GDNSpecRecords:
    """Compact per-token speculative GDN records (avoids full 151 MB/token checkpoints).

    Allocated as four zero-offset contiguous [L, B, W, ...] tensors inside the
    speculative forward so Inductor plans them without view-functionalization
    clones and gdn_commit_all replays all 48 layers in two batched CUDA launches.
    """
    conv_x: torch.Tensor   # [n_gdn, B, W, channels] BF16
    k_norm: torch.Tensor   # [n_gdn, B, W, num_k_heads, head_k_dim] F32
    delta: torch.Tensor    # [n_gdn, B, W, num_v_heads, head_v_dim] F32
    decay: torch.Tensor    # [n_gdn, B, W, num_v_heads] F32
    layer_to_slot: dict[int, int]

    @classmethod
    def allocate(
        cls,
        gdn_layers: tuple[int, ...],
        max_b: int,
        max_w: int,
        channels: int,
        num_k_heads: int,
        num_v_heads: int,
        head_dim: int,
        device: torch.device,
    ) -> GDNSpecRecords:
        n = len(gdn_layers)
        return cls(
            conv_x=torch.empty((n, max_b, max_w, channels), dtype=torch.bfloat16, device=device),
            k_norm=torch.empty((n, max_b, max_w, num_k_heads, head_dim), dtype=torch.float32, device=device),
            delta=torch.empty((n, max_b, max_w, num_v_heads, head_dim), dtype=torch.float32, device=device),
            decay=torch.empty((n, max_b, max_w, num_v_heads), dtype=torch.float32, device=device),
            layer_to_slot={layer_idx: i for i, layer_idx in enumerate(gdn_layers)},
        )


@triton.jit
def _gdn_conv1d_silu_spec_kernel(
    qkv_ptr, conv_w_ptr, conv_state_ptr, out_ptr, rec_x_ptr,
    cu_ptr, state_idx_ptr,
    stride_qkv_t, stride_qkv_c,
    stride_w_c, stride_w_k,
    stride_cs_r, stride_cs_k, stride_cs_c,
    stride_o_t, stride_o_c,
    stride_rx_b, stride_rx_w, stride_rx_c,
    CHANNELS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Read-only on conv_state; records each candidate input into rec_x for accepted-prefix commit.
    req = tl.program_id(0)
    c_blk = tl.program_id(1)
    offs_c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < CHANNELS

    q_start = tl.load(cu_ptr + req)
    q_end = tl.load(cu_ptr + req + 1)
    if q_end <= q_start:
        return
    state_row = tl.load(state_idx_ptr + req)
    if state_row < 0:
        return

    w0 = tl.load(conv_w_ptr + offs_c * stride_w_c + 0 * stride_w_k, mask=mask_c, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + offs_c * stride_w_c + 1 * stride_w_k, mask=mask_c, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + offs_c * stride_w_c + 2 * stride_w_k, mask=mask_c, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + offs_c * stride_w_c + 3 * stride_w_k, mask=mask_c, other=0.0).to(tl.float32)

    s0 = tl.load(conv_state_ptr + state_row * stride_cs_r + 0 * stride_cs_k + offs_c * stride_cs_c, mask=mask_c, other=0.0).to(tl.float32)
    s1 = tl.load(conv_state_ptr + state_row * stride_cs_r + 1 * stride_cs_k + offs_c * stride_cs_c, mask=mask_c, other=0.0).to(tl.float32)
    s2 = tl.load(conv_state_ptr + state_row * stride_cs_r + 2 * stride_cs_k + offs_c * stride_cs_c, mask=mask_c, other=0.0).to(tl.float32)

    step = 0
    for tok in range(q_start, q_end):
        x = tl.load(qkv_ptr + tok * stride_qkv_t + offs_c * stride_qkv_c, mask=mask_c, other=0.0).to(tl.float32)
        tl.store(rec_x_ptr + req * stride_rx_b + step * stride_rx_w + offs_c * stride_rx_c, x.to(tl.bfloat16), mask=mask_c)
        y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3
        y = y * tl.sigmoid(y)
        tl.store(out_ptr + tok * stride_o_t + offs_c * stride_o_c, y.to(tl.bfloat16), mask=mask_c)
        s0 = s1
        s1 = s2
        s2 = x
        step += 1


@triton.jit
def _gdn_recurrent_spec_kernel(
    conv_qkv_ptr, alpha_ptr, beta_ptr, dt_bias_ptr, ssm_a_ptr,
    ssm_state_ptr, out_ptr,
    rec_k_ptr, rec_delta_ptr, rec_decay_ptr,
    cu_ptr, state_idx_ptr,
    stride_qkv_t, stride_qkv_c,
    stride_a_t, stride_a_h,
    stride_b_t, stride_b_h,
    stride_st_r, stride_st_h, stride_st_k, stride_st_v,
    stride_o_t, stride_o_h, stride_o_v,
    stride_rk_b, stride_rk_w, stride_rk_h, stride_rk_k,
    stride_rd_b, stride_rd_w, stride_rd_h, stride_rd_v,
    stride_ry_b, stride_ry_w, stride_ry_h,
    q_scale, eps,
    NUM_K_HEADS: tl.constexpr,
    NUM_V_HEADS: tl.constexpr,
    D_K: tl.constexpr,
    D_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    # Read-only on ssm_state; records (k_norm, delta, decay) per verified token for exact commit replay.
    req = tl.program_id(0)
    hv = tl.program_id(1)
    v_blk = tl.program_id(2)

    q_start = tl.load(cu_ptr + req)
    q_end = tl.load(cu_ptr + req + 1)
    if q_end <= q_start:
        return
    state_row = tl.load(state_idx_ptr + req)
    if state_row < 0:
        return

    hk = hv % NUM_K_HEADS
    offs_k = tl.arange(0, D_K)
    offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)

    dt_b = tl.load(dt_bias_ptr + hv).to(tl.float32)
    a_val = tl.load(ssm_a_ptr + hv).to(tl.float32)

    st_ptrs = (
        ssm_state_ptr
        + state_row * stride_st_r
        + hv * stride_st_h
        + offs_k[:, None] * stride_st_k
        + offs_v[None, :] * stride_st_v
    )
    h = tl.load(st_ptrs).to(tl.float32)

    q_base = hk * D_K
    k_base = NUM_K_HEADS * D_K + hk * D_K
    v_base = 2 * NUM_K_HEADS * D_K + hv * D_V

    step = 0
    for tok in range(q_start, q_end):
        q = tl.load(conv_qkv_ptr + tok * stride_qkv_t + (q_base + offs_k) * stride_qkv_c).to(tl.float32)
        k = tl.load(conv_qkv_ptr + tok * stride_qkv_t + (k_base + offs_k) * stride_qkv_c).to(tl.float32)
        v = tl.load(conv_qkv_ptr + tok * stride_qkv_t + (v_base + offs_v) * stride_qkv_c).to(tl.float32)

        q_inv = tl.rsqrt(tl.sum(q * q, axis=0) + eps).to(tl.float32)
        k_inv = tl.rsqrt(tl.sum(k * k, axis=0) + eps).to(tl.float32)
        q = q * (q_inv * q_scale).to(tl.float32)
        k = (k * k_inv).to(tl.float32)

        alpha_raw = tl.load(alpha_ptr + tok * stride_a_t + hv * stride_a_h).to(tl.float32)
        beta_raw = tl.load(beta_ptr + tok * stride_b_t + hv * stride_b_h).to(tl.float32)
        beta = tl.sigmoid(beta_raw).to(tl.float32)
        x_sp = alpha_raw + dt_b
        sp = tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(x_sp))).to(tl.float32)
        decay = tl.exp(sp * a_val).to(tl.float32)

        h = (h * decay).to(tl.float32)
        v_pred = tl.sum(h * k[:, None], axis=0).to(tl.float32)
        delta = (beta * (v - v_pred)).to(tl.float32)
        h = (h + k[:, None] * delta[None, :]).to(tl.float32)
        o = tl.sum(h * q[:, None], axis=0).to(tl.float32)

        tl.store(out_ptr + tok * stride_o_t + hv * stride_o_h + offs_v * stride_o_v, o.to(tl.bfloat16))
        tl.store(rec_delta_ptr + req * stride_rd_b + step * stride_rd_w + hv * stride_rd_h + offs_v * stride_rd_v, delta)
        if v_blk == 0:
            tl.store(rec_decay_ptr + req * stride_ry_b + step * stride_ry_w + hv * stride_ry_h, decay)
            if hv < NUM_K_HEADS:
                tl.store(rec_k_ptr + req * stride_rk_b + step * stride_rk_w + hk * stride_rk_h + offs_k * stride_rk_k, k)
        step += 1


@triton.jit
def _gdn_commit_conv_kernel(
    conv_state_ptr, rec_x_ptr, state_idx_ptr, counts_ptr,
    stride_cs_r, stride_cs_k, stride_cs_c,
    stride_rx_b, stride_rx_w, stride_rx_c,
    CHANNELS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    req = tl.program_id(0)
    c_blk = tl.program_id(1)
    offs_c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < CHANNELS
    count = tl.load(counts_ptr + req).to(tl.int32)
    if count <= 0:
        return
    state_row = tl.load(state_idx_ptr + req)
    if state_row < 0:
        return
    s0 = tl.load(conv_state_ptr + state_row * stride_cs_r + 0 * stride_cs_k + offs_c * stride_cs_c, mask=mask_c, other=0.0)
    s1 = tl.load(conv_state_ptr + state_row * stride_cs_r + 1 * stride_cs_k + offs_c * stride_cs_c, mask=mask_c, other=0.0)
    s2 = tl.load(conv_state_ptr + state_row * stride_cs_r + 2 * stride_cs_k + offs_c * stride_cs_c, mask=mask_c, other=0.0)
    for t in range(count):
        x = tl.load(rec_x_ptr + req * stride_rx_b + t * stride_rx_w + offs_c * stride_rx_c, mask=mask_c, other=0.0)
        s0 = s1
        s1 = s2
        s2 = x
    tl.store(conv_state_ptr + state_row * stride_cs_r + 0 * stride_cs_k + offs_c * stride_cs_c, s0, mask=mask_c)
    tl.store(conv_state_ptr + state_row * stride_cs_r + 1 * stride_cs_k + offs_c * stride_cs_c, s1, mask=mask_c)
    tl.store(conv_state_ptr + state_row * stride_cs_r + 2 * stride_cs_k + offs_c * stride_cs_c, s2, mask=mask_c)


@triton.jit
def _gdn_commit_recurrent_kernel(
    ssm_state_ptr, rec_k_ptr, rec_delta_ptr, rec_decay_ptr,
    state_idx_ptr, counts_ptr,
    stride_st_r, stride_st_h, stride_st_k, stride_st_v,
    stride_rk_b, stride_rk_w, stride_rk_h, stride_rk_k,
    stride_rd_b, stride_rd_w, stride_rd_h, stride_rd_v,
    stride_ry_b, stride_ry_w, stride_ry_h,
    NUM_K_HEADS: tl.constexpr,
    D_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    req = tl.program_id(0)
    hv = tl.program_id(1)
    v_blk = tl.program_id(2)
    count = tl.load(counts_ptr + req).to(tl.int32)
    if count <= 0:
        return
    state_row = tl.load(state_idx_ptr + req)
    if state_row < 0:
        return
    hk = hv % NUM_K_HEADS
    offs_k = tl.arange(0, D_K)
    offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)
    st_ptrs = (
        ssm_state_ptr
        + state_row * stride_st_r
        + hv * stride_st_h
        + offs_k[:, None] * stride_st_k
        + offs_v[None, :] * stride_st_v
    )
    h = tl.load(st_ptrs).to(tl.float32)
    for t in range(count):
        decay = tl.load(rec_decay_ptr + req * stride_ry_b + t * stride_ry_w + hv * stride_ry_h).to(tl.float32)
        k = tl.load(rec_k_ptr + req * stride_rk_b + t * stride_rk_w + hk * stride_rk_h + offs_k * stride_rk_k).to(tl.float32)
        delta = tl.load(rec_delta_ptr + req * stride_rd_b + t * stride_rd_w + hv * stride_rd_h + offs_v * stride_rd_v).to(tl.float32)
        h = h * decay + k[:, None] * delta[None, :]
    tl.store(st_ptrs, h.to(tl.bfloat16))


@triton.jit
def _gdn_conv1d_silu_kernel(
    qkv_ptr,
    conv_w_ptr,
    conv_state_ptr,
    out_ptr,
    cu_ptr,
    state_idx_ptr,
    stride_qkv_t,
    stride_qkv_c,
    stride_w_c,
    stride_w_k,
    stride_cs_r,
    stride_cs_k,
    stride_cs_c,
    stride_o_t,
    stride_o_c,
    BATCH_SIZE: tl.constexpr,
    CHANNELS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # One CTA per (request, channel block); updates conv_state in place and outputs SiLU(conv1d).
    req = tl.program_id(0)
    c_blk = tl.program_id(1)
    offs_c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < CHANNELS

    q_start = tl.load(cu_ptr + req)
    q_end = tl.load(cu_ptr + req + 1)
    if q_end <= q_start:
        return
    state_row = tl.load(state_idx_ptr + req)
    if state_row < 0:
        return

    w0 = tl.load(conv_w_ptr + offs_c * stride_w_c + 0 * stride_w_k, mask=mask_c, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + offs_c * stride_w_c + 1 * stride_w_k, mask=mask_c, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + offs_c * stride_w_c + 2 * stride_w_k, mask=mask_c, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + offs_c * stride_w_c + 3 * stride_w_k, mask=mask_c, other=0.0).to(tl.float32)

    s0 = tl.load(conv_state_ptr + state_row * stride_cs_r + 0 * stride_cs_k + offs_c * stride_cs_c, mask=mask_c, other=0.0).to(tl.float32)
    s1 = tl.load(conv_state_ptr + state_row * stride_cs_r + 1 * stride_cs_k + offs_c * stride_cs_c, mask=mask_c, other=0.0).to(tl.float32)
    s2 = tl.load(conv_state_ptr + state_row * stride_cs_r + 2 * stride_cs_k + offs_c * stride_cs_c, mask=mask_c, other=0.0).to(tl.float32)

    for tok in range(q_start, q_end):
        x = tl.load(qkv_ptr + tok * stride_qkv_t + offs_c * stride_qkv_c, mask=mask_c, other=0.0).to(tl.float32)
        y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3
        y = y * tl.sigmoid(y)
        tl.store(out_ptr + tok * stride_o_t + offs_c * stride_o_c, y.to(tl.bfloat16), mask=mask_c)
        s0 = s1
        s1 = s2
        s2 = x

    tl.store(conv_state_ptr + state_row * stride_cs_r + 0 * stride_cs_k + offs_c * stride_cs_c, s0.to(tl.bfloat16), mask=mask_c)
    tl.store(conv_state_ptr + state_row * stride_cs_r + 1 * stride_cs_k + offs_c * stride_cs_c, s1.to(tl.bfloat16), mask=mask_c)
    tl.store(conv_state_ptr + state_row * stride_cs_r + 2 * stride_cs_k + offs_c * stride_cs_c, s2.to(tl.bfloat16), mask=mask_c)


@triton.jit
def _gdn_recurrent_kernel(
    conv_qkv_ptr,
    alpha_ptr,
    beta_ptr,
    dt_bias_ptr,
    ssm_a_ptr,
    ssm_state_ptr,
    out_ptr,
    cu_ptr,
    state_idx_ptr,
    stride_qkv_t,
    stride_qkv_c,
    stride_a_t,
    stride_a_h,
    stride_b_t,
    stride_b_h,
    stride_st_r,
    stride_st_h,
    stride_st_k,
    stride_st_v,
    stride_o_t,
    stride_o_h,
    stride_o_v,
    q_scale,
    eps,
    NUM_K_HEADS: tl.constexpr,
    NUM_V_HEADS: tl.constexpr,
    D_K: tl.constexpr,
    D_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    # One CTA per (request, v_head, v_tile).
    # GGUF tiled head mapping: k_head = v_head % NUM_K_HEADS (matches llama.cpp ggml_repeat_4d).
    req = tl.program_id(0)
    hv = tl.program_id(1)
    v_blk = tl.program_id(2)

    q_start = tl.load(cu_ptr + req)
    q_end = tl.load(cu_ptr + req + 1)
    if q_end <= q_start:
        return
    state_row = tl.load(state_idx_ptr + req)
    if state_row < 0:
        return

    hk = hv % NUM_K_HEADS
    offs_k = tl.arange(0, D_K)
    offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)

    dt_b = tl.load(dt_bias_ptr + hv).to(tl.float32)
    a_val = tl.load(ssm_a_ptr + hv).to(tl.float32)

    st_ptrs = (
        ssm_state_ptr
        + state_row * stride_st_r
        + hv * stride_st_h
        + offs_k[:, None] * stride_st_k
        + offs_v[None, :] * stride_st_v
    )
    h = tl.load(st_ptrs).to(tl.float32)

    q_base = hk * D_K
    k_base = NUM_K_HEADS * D_K + hk * D_K
    v_base = 2 * NUM_K_HEADS * D_K + hv * D_V

    for tok in range(q_start, q_end):
        q = tl.load(conv_qkv_ptr + tok * stride_qkv_t + (q_base + offs_k) * stride_qkv_c).to(tl.float32)
        k = tl.load(conv_qkv_ptr + tok * stride_qkv_t + (k_base + offs_k) * stride_qkv_c).to(tl.float32)
        v = tl.load(conv_qkv_ptr + tok * stride_qkv_t + (v_base + offs_v) * stride_qkv_c).to(tl.float32)

        # L2 normalize q and k (matching PrismML llama.cpp qwen35.cpp ggml_l2_norm).
        q_inv = tl.rsqrt(tl.sum(q * q, axis=0) + eps).to(tl.float32)
        k_inv = tl.rsqrt(tl.sum(k * k, axis=0) + eps).to(tl.float32)
        q = q * (q_inv * q_scale).to(tl.float32)
        k = (k * k_inv).to(tl.float32)

        alpha_raw = tl.load(alpha_ptr + tok * stride_a_t + hv * stride_a_h).to(tl.float32)
        beta_raw = tl.load(beta_ptr + tok * stride_b_t + hv * stride_b_h).to(tl.float32)
        beta = tl.sigmoid(beta_raw).to(tl.float32)
        # softplus(alpha + dt_bias) * ssm_a (ssm_a is already negative -exp(A_log) in GGUF)
        x_sp = alpha_raw + dt_b
        sp = tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(x_sp))).to(tl.float32)
        decay = tl.exp(sp * a_val).to(tl.float32)

        # Gated DeltaNet state update:
        #   h <- decay * h
        #   v_pred = k^T @ h
        #   delta = beta * (v - v_pred)
        #   h <- h + k[:, None] * delta[None, :]
        #   out = q^T @ h
        h = (h * decay).to(tl.float32)
        v_pred = tl.sum(h * k[:, None], axis=0).to(tl.float32)
        delta = (beta * (v - v_pred)).to(tl.float32)
        h = (h + k[:, None] * delta[None, :]).to(tl.float32)
        o = tl.sum(h * q[:, None], axis=0).to(tl.float32)

        tl.store(out_ptr + tok * stride_o_t + hv * stride_o_h + offs_v * stride_o_v, o.to(tl.bfloat16))

    tl.store(st_ptrs, h.to(tl.bfloat16))


@torch.library.custom_op("bonsai::gdn_conv1d_silu", mutates_args=("conv_state", "conv_out"))
def _op_gdn_conv1d_silu(
    qkv_mixed: torch.Tensor,
    conv_w: torch.Tensor,
    conv_state: torch.Tensor,
    conv_out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    state_indices: torch.Tensor,
) -> None:
    batch_size = state_indices.shape[0]
    channels = qkv_mixed.shape[1]
    block_c = 128
    _gdn_conv1d_silu_kernel[(batch_size, triton.cdiv(channels, block_c))](
        qkv_mixed, conv_w, conv_state, conv_out, cu_seqlens_q, state_indices,
        qkv_mixed.stride(0), qkv_mixed.stride(1),
        conv_w.stride(0), conv_w.stride(1),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
        conv_out.stride(0), conv_out.stride(1),
        BATCH_SIZE=batch_size,
        CHANNELS=channels,
        BLOCK_C=block_c,
        num_warps=4,
    )


@torch.library.custom_op("bonsai::gdn_recurrent", mutates_args=("ssm_state", "gdn_out"))
def _op_gdn_recurrent(
    conv_out: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_a: torch.Tensor,
    ssm_state: torch.Tensor,
    gdn_out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    state_indices: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float,
) -> None:
    batch_size = state_indices.shape[0]
    block_v = 32
    _gdn_recurrent_kernel[(batch_size, num_v_heads, head_v_dim // block_v)](
        conv_out, alpha, beta, dt_bias, ssm_a, ssm_state, gdn_out,
        cu_seqlens_q, state_indices,
        conv_out.stride(0), conv_out.stride(1),
        alpha.stride(0), alpha.stride(1),
        beta.stride(0), beta.stride(1),
        ssm_state.stride(0), ssm_state.stride(1), ssm_state.stride(2), ssm_state.stride(3),
        gdn_out.stride(0), gdn_out.stride(1), gdn_out.stride(2),
        1.0 / math.sqrt(head_k_dim),
        eps,
        NUM_K_HEADS=num_k_heads,
        NUM_V_HEADS=num_v_heads,
        D_K=head_k_dim,
        D_V=head_v_dim,
        BLOCK_V=block_v,
        num_warps=2,
    )


@torch.library.custom_op("bonsai::gdn_conv1d_silu_spec", mutates_args=("conv_out", "rec_x"))
def _op_gdn_conv1d_silu_spec(
    qkv_mixed: torch.Tensor,
    conv_w: torch.Tensor,
    conv_state: torch.Tensor,
    conv_out: torch.Tensor,
    rec_x: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    state_indices: torch.Tensor,
) -> None:
    batch_size = state_indices.shape[0]
    channels = qkv_mixed.shape[1]
    block_c = 128
    _gdn_conv1d_silu_spec_kernel[(batch_size, triton.cdiv(channels, block_c))](
        qkv_mixed, conv_w, conv_state, conv_out, rec_x, cu_seqlens_q, state_indices,
        qkv_mixed.stride(0), qkv_mixed.stride(1),
        conv_w.stride(0), conv_w.stride(1),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
        conv_out.stride(0), conv_out.stride(1),
        rec_x.stride(0), rec_x.stride(1), rec_x.stride(2),
        CHANNELS=channels,
        BLOCK_C=block_c,
        num_warps=4,
    )


@torch.library.custom_op("bonsai::gdn_recurrent_spec", mutates_args=("gdn_out", "rec_k", "rec_d", "rec_y"))
def _op_gdn_recurrent_spec(
    conv_out: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_a: torch.Tensor,
    ssm_state: torch.Tensor,
    gdn_out: torch.Tensor,
    rec_k: torch.Tensor,
    rec_d: torch.Tensor,
    rec_y: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    state_indices: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float,
) -> None:
    batch_size = state_indices.shape[0]
    block_v = 32
    _gdn_recurrent_spec_kernel[(batch_size, num_v_heads, head_v_dim // block_v)](
        conv_out, alpha, beta, dt_bias, ssm_a, ssm_state, gdn_out,
        rec_k, rec_d, rec_y, cu_seqlens_q, state_indices,
        conv_out.stride(0), conv_out.stride(1),
        alpha.stride(0), alpha.stride(1),
        beta.stride(0), beta.stride(1),
        ssm_state.stride(0), ssm_state.stride(1), ssm_state.stride(2), ssm_state.stride(3),
        gdn_out.stride(0), gdn_out.stride(1), gdn_out.stride(2),
        rec_k.stride(0), rec_k.stride(1), rec_k.stride(2), rec_k.stride(3),
        rec_d.stride(0), rec_d.stride(1), rec_d.stride(2), rec_d.stride(3),
        rec_y.stride(0), rec_y.stride(1), rec_y.stride(2),
        1.0 / math.sqrt(head_k_dim),
        eps,
        NUM_K_HEADS=num_k_heads,
        NUM_V_HEADS=num_v_heads,
        D_K=head_k_dim,
        D_V=head_v_dim,
        BLOCK_V=block_v,
        num_warps=4,
    )


@torch.library.custom_op("bonsai::gdn_commit_conv", mutates_args=("conv_state",))
def _op_gdn_commit_conv(
    conv_state: torch.Tensor,
    rec_x: torch.Tensor,
    state_indices: torch.Tensor,
    emitted_counts: torch.Tensor,
) -> None:
    batch_size = state_indices.shape[0]
    channels = rec_x.shape[-1]
    block_c = 128
    _gdn_commit_conv_kernel[(batch_size, triton.cdiv(channels, block_c))](
        conv_state, rec_x, state_indices, emitted_counts,
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
        rec_x.stride(0), rec_x.stride(1), rec_x.stride(2),
        CHANNELS=channels, BLOCK_C=block_c, num_warps=4,
    )


@torch.library.custom_op("bonsai::gdn_commit_recurrent", mutates_args=("ssm_state",))
def _op_gdn_commit_recurrent(
    ssm_state: torch.Tensor,
    rec_k: torch.Tensor,
    rec_d: torch.Tensor,
    rec_y: torch.Tensor,
    state_indices: torch.Tensor,
    emitted_counts: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int,
) -> None:
    batch_size = state_indices.shape[0]
    block_v = 32
    _gdn_commit_recurrent_kernel[(batch_size, num_v_heads, head_dim // block_v)](
        ssm_state, rec_k, rec_d, rec_y, state_indices, emitted_counts,
        ssm_state.stride(0), ssm_state.stride(1), ssm_state.stride(2), ssm_state.stride(3),
        rec_k.stride(0), rec_k.stride(1), rec_k.stride(2), rec_k.stride(3),
        rec_d.stride(0), rec_d.stride(1), rec_d.stride(2), rec_d.stride(3),
        rec_y.stride(0), rec_y.stride(1), rec_y.stride(2),
        NUM_K_HEADS=num_k_heads, D_K=head_dim, BLOCK_V=block_v, num_warps=4,
    )


def gdn_forward(
    qkv_mixed: torch.Tensor,      # [T, 10240] BF16
    z: torch.Tensor,              # [T, 6144] BF16
    alpha: torch.Tensor,          # [T, 48] BF16/F32
    beta: torch.Tensor,           # [T, 48] BF16/F32
    conv_w: torch.Tensor,         # [10240, 4] F32
    dt_bias: torch.Tensor,        # [48] F32
    ssm_a: torch.Tensor,          # [48] F32
    ssm_norm_w: torch.Tensor,     # [128] F32
    conv_state: torch.Tensor,     # [max_rows, 3, 10240] BF16
    ssm_state: torch.Tensor,      # [max_rows, 48, 128, 128] F32
    cu_seqlens_q: torch.Tensor,   # [B + 1] int32
    state_indices: torch.Tensor,  # [B] int32
    conv_out_buf: torch.Tensor,   # [T, 10240] BF16
    gdn_out_buf: torch.Tensor,    # [T, 48, 128] BF16
    *,
    num_k_heads: int = 16,
    num_v_heads: int = 48,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    eps: float = 1e-6,
    permute_grouped: bool = False,
    spec_records: GDNSpecRecords | None = None,
    layer_index: int = -1,
    out_flat: torch.Tensor | None = None,
    fused_q8_signs: torch.Tensor | None = None,
    return_raw_gdn_out: bool = False,
) -> torch.Tensor:
    from hyperflare_jetson_recipes.components.ptq1_0_linear import (
        op_fused_gdn_norm_gate_perm_bf16,
        op_fused_gdn_norm_gate_perm_fwht_q8,
        op_gdn_conv1d_silu_nonspec_cuda,
        op_gdn_conv1d_silu_spec_cuda,
        op_gdn_recurrent_nonspec_cuda,
        op_gdn_recurrent_spec_cuda,
        q8_128_bytes,
        q8_pt_bytes,
    )

    if spec_records is None:
        if qkv_mixed.shape[1] % 2 == 0 and conv_state.dtype == torch.bfloat16:
            op_gdn_conv1d_silu_nonspec_cuda(qkv_mixed, conv_w, conv_state, conv_out_buf, cu_seqlens_q, state_indices)
        else:
            _op_gdn_conv1d_silu(qkv_mixed, conv_w, conv_state, conv_out_buf, cu_seqlens_q, state_indices)
        if ssm_state.dtype == torch.int8 and head_k_dim == 128 and head_v_dim == 128:
            from hyperflare_jetson_recipes.components.nvfp4_moe import qwen4_gdn_recurrent_i8_cuda
            qwen4_gdn_recurrent_i8_cuda(
                conv_out_buf, alpha, beta, dt_bias, ssm_a, ssm_state, gdn_out_buf,
                cu_seqlens_q, state_indices, num_k_heads, num_v_heads,
                1.0 / math.sqrt(head_k_dim), float(eps),
            )
        elif ssm_state.dtype == torch.bfloat16 and head_k_dim == 128 and head_v_dim == 128 and qkv_mixed.shape[0] <= 8:
            op_gdn_recurrent_nonspec_cuda(
                conv_out_buf, alpha, beta, dt_bias, ssm_a, ssm_state, gdn_out_buf,
                cu_seqlens_q, state_indices, num_k_heads, num_v_heads,
                1.0 / math.sqrt(head_k_dim), float(eps),
            )
        elif ssm_state.dtype == torch.bfloat16 and head_k_dim == 128 and head_v_dim == 128 and state_indices.shape[0] == 1 and qkv_mixed.shape[0] >= 64:
            from hyperflare_jetson_recipes.components.nvfp4_moe import qwen4_gdn_recurrent_bf16_prefill_cuda
            qwen4_gdn_recurrent_bf16_prefill_cuda(
                conv_out_buf, alpha, beta, dt_bias, ssm_a, ssm_state, gdn_out_buf,
                cu_seqlens_q, state_indices, num_k_heads, num_v_heads,
                1.0 / math.sqrt(head_k_dim), float(eps),
            )
        else:
            _op_gdn_recurrent(
                conv_out_buf, alpha, beta, dt_bias, ssm_a, ssm_state, gdn_out_buf,
                cu_seqlens_q, state_indices, num_k_heads, num_v_heads, head_k_dim, head_v_dim, float(eps),
            )
    else:
        slot = spec_records.layer_to_slot[layer_index]
        if qkv_mixed.shape[1] % 2 == 0 and conv_state.dtype == torch.bfloat16:
            op_gdn_conv1d_silu_spec_cuda(
                qkv_mixed, conv_w, conv_state, conv_out_buf, spec_records.conv_x, cu_seqlens_q, state_indices, slot
            )
        else:
            _op_gdn_conv1d_silu_spec(
                qkv_mixed, conv_w, conv_state, conv_out_buf, spec_records.conv_x[slot], cu_seqlens_q, state_indices
            )
        if ssm_state.dtype == torch.int8 and head_k_dim == 128 and head_v_dim == 128:
            from hyperflare_jetson_recipes.components.nvfp4_moe import qwen4_gdn_spec_chunk_recurrent_i8_cuda
            qwen4_gdn_spec_chunk_recurrent_i8_cuda(
                conv_out_buf, alpha, beta, dt_bias, ssm_a, ssm_state, None, gdn_out_buf,
                spec_records.k_norm, spec_records.delta, spec_records.decay,
                cu_seqlens_q, state_indices,
                num_k_heads, num_v_heads, 1.0 / math.sqrt(head_k_dim), float(eps), slot, 0,
            )
        elif ssm_state.dtype == torch.bfloat16 and head_k_dim == 128 and head_v_dim == 128:
            op_gdn_recurrent_spec_cuda(
                conv_out_buf, alpha, beta, dt_bias, ssm_a, ssm_state, gdn_out_buf,
                spec_records.k_norm, spec_records.delta, spec_records.decay,
                cu_seqlens_q, state_indices,
                num_k_heads, num_v_heads, 1.0 / math.sqrt(head_k_dim), float(eps), slot,
            )
        else:
            _op_gdn_recurrent_spec(
                conv_out_buf, alpha, beta, dt_bias, ssm_a, ssm_state, gdn_out_buf,
                spec_records.k_norm[slot], spec_records.delta[slot], spec_records.decay[slot],
                cu_seqlens_q, state_indices,
                num_k_heads, num_v_heads, head_k_dim, head_v_dim, float(eps),
            )

    if return_raw_gdn_out:
        return gdn_out_buf

    if fused_q8_signs is not None and (qkv_mixed.shape[0] <= 8 or (num_v_heads * head_v_dim) % 512 == 0):
        M = qkv_mixed.shape[0]
        K = num_v_heads * head_v_dim
        q8_out = torch.empty((q8_128_bytes(M, K),), dtype=torch.uint8, device=qkv_mixed.device)
        op_fused_gdn_norm_gate_perm_fwht_q8(
            gdn_out_buf, z, ssm_norm_w, fused_q8_signs, q8_out, float(eps),
            num_v_heads, num_k_heads, permute_grouped,
        )
        return q8_out

    if out_flat is None:
        out_flat = torch.empty((qkv_mixed.shape[0], num_v_heads * head_v_dim), dtype=torch.bfloat16, device=qkv_mixed.device)
    op_fused_gdn_norm_gate_perm_bf16(
        gdn_out_buf, z.contiguous(), ssm_norm_w, out_flat, float(eps),
        num_v_heads, num_k_heads, permute_grouped,
    )
    return out_flat


def gdn_commit_all(
    pool,
    spec_records: GDNSpecRecords,
    state_indices: torch.Tensor,
    emitted_counts: torch.Tensor,
    *,
    num_k_heads: int = 16,
    num_v_heads: int = 48,
    head_dim: int = 128,
) -> None:
    """Replay only the accepted prefix [0..emitted_count-1] into every GDN layer's live state."""
    state_indices = state_indices.contiguous()
    emitted_counts = emitted_counts.contiguous()
    from hyperflare_jetson_recipes.components.ptq1_0_linear import (
        op_gdn_commit_conv_all_cuda,
        op_gdn_commit_conv_cuda,
        op_gdn_commit_recurrent_all_cuda,
        op_gdn_commit_recurrent_cuda,
    )

    items = sorted(spec_records.layer_to_slot.items(), key=lambda kv: kv[1])
    num_layers = len(items)
    if num_layers >= 1 and head_dim == 128 and spec_records.conv_x.shape[-1] % 2 == 0:
        conv_regs = [pool.layout.region(f"layer{layer_idx}.convolution") for layer_idx, _ in items]
        rec_regs = [pool.layout.region(f"layer{layer_idx}.recurrent") for layer_idx, _ in items]
        conv0 = conv_regs[0].offset
        rec0 = rec_regs[0].offset
        stride = (conv_regs[1].offset - conv0) if num_layers > 1 else 0
        uniform_offsets = (
            all(r.dtype == torch.bfloat16 for r in conv_regs)
            and all(conv_regs[s].offset == conv0 + s * stride for s in range(num_layers))
            and all(rec_regs[s].offset == rec0 + s * stride for s in range(num_layers))
        )
        if uniform_offsets and all(r.dtype == torch.bfloat16 for r in rec_regs):
            op_gdn_commit_conv_all_cuda(
                pool.backing, spec_records.conv_x, state_indices, emitted_counts,
                conv0, stride, num_layers,
            )
            op_gdn_commit_recurrent_all_cuda(
                pool.backing, spec_records.k_norm, spec_records.delta, spec_records.decay,
                state_indices, emitted_counts, rec0, stride, num_layers, num_k_heads, num_v_heads,
            )
            return
        if uniform_offsets and all(r.dtype == torch.int8 for r in rec_regs):
            from hyperflare_jetson_recipes.components.nvfp4_moe import qwen4_gdn_commit_recurrent_all_i8_cuda
            op_gdn_commit_conv_all_cuda(
                pool.backing, spec_records.conv_x, state_indices, emitted_counts,
                conv0, stride, num_layers,
            )
            qwen4_gdn_commit_recurrent_all_i8_cuda(
                pool.backing, spec_records.k_norm, spec_records.delta, spec_records.decay,
                state_indices, emitted_counts, rec0, stride, int(pool.layout.row_bytes),
                num_layers, num_k_heads, num_v_heads,
            )
            return

    for layer_idx, slot in items:
        conv_state, ssm_state = pool.recurrent(layer_idx)
        rec_x = spec_records.conv_x[slot]
        rec_k = spec_records.k_norm[slot]
        rec_d = spec_records.delta[slot]
        rec_y = spec_records.decay[slot]
        if conv_state.dtype == torch.bfloat16 and rec_x.shape[-1] % 2 == 0:
            op_gdn_commit_conv_cuda(conv_state, rec_x, state_indices, emitted_counts)
        else:
            _op_gdn_commit_conv(conv_state, rec_x, state_indices, emitted_counts)
        if ssm_state.dtype == torch.bfloat16 and head_dim == 128:
            op_gdn_commit_recurrent_cuda(
                ssm_state, rec_k, rec_d, rec_y, state_indices, emitted_counts,
                num_k_heads, num_v_heads,
            )
        else:
            _op_gdn_commit_recurrent(
                ssm_state, rec_k, rec_d, rec_y, state_indices, emitted_counts,
                num_k_heads, num_v_heads, head_dim,
            )

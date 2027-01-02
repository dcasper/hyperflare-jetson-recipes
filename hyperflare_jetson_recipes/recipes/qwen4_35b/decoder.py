# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pipeline-parallel SM87 Qwen4-35B-A3B decoder (Fused HC/Router/SharedExp + GDN + K4V8 FA2 + v6c MoE + PLE)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import torch
import torch.nn.functional as F

from ignition.preparation.persistent import persistent_copy

from hyperflare_jetson_recipes.components.fa2_sm87 import (
    FA2SM87PagedAttention,
    FA2SM87Workspace,
    op_fused_qk_norm_rope_kv_write_packed_k4v8,
)
from hyperflare_jetson_recipes.components.gated_delta_sm87 import GDNSpecRecords, gdn_forward
from hyperflare_jetson_recipes.components.inkling2_sm87 import bf16_linear
from hyperflare_jetson_recipes.components.nvfp4_moe import (
    NVFP4MoE,
    NVFP4Workspace,
    qwen4_bf16_linear_small_m,
    qwen4_gdn_norm_sigmoid_bf16,
    qwen4_gdn_spec_chunk_conv_cuda,
    qwen4_gdn_spec_chunk_recurrent_cuda,
    qwen4_gdn_spec_chunk_recurrent_i8_cuda,
    qwen4_hc_combine_bf16,
    qwen4_hc_norm_bf16,
    qwen4_hc_pack_fp8,
    qwen4_hc_post_mix_bf16,
    qwen4_hc_silu_split_bf16,
    qwen4_hc_unpack_fp8,
    qwen4_router_topk8_f32,
    qwen4_sh_gate_add_bf16,
    qwen4_swiglu_bf16,
)
from hyperflare_jetson_recipes.components.pq2_q8_linear import Q4Linear, q4_0_embedding
from hyperflare_jetson_recipes.components.ptq1_0_linear import (
    PTQ1Workspace,
    op_fused_attn_sigmoid_gate_bf16,
    op_gdn_commit_conv_cuda,
    op_gdn_commit_recurrent_cuda,
)
from hyperflare_jetson_recipes.components.roce_sm87 import SM87PPBridge
from hyperflare_jetson_recipes.components.runtime_helpers import rotary_positions

from .config import PAGE_TOKENS, Qwen4Config, owned_layers, rotary_axes
from .disk_ple import DiskPLEState
from .pool import ShardedQwen4Pool, rank_attn_layers
from .weights import Qwen4LayerWeights, Qwen4Weights


def _rms_norm_grouped(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rrms * weight.float()).to(x.dtype)


def _guarded_bf16_linear(
    x: torch.Tensor, w: torch.Tensor, d_active_m: torch.Tensor | None = None,
) -> torch.Tensor:
    if (
        d_active_m is not None
        and int(x.shape[0]) <= 8
        and (int(x.shape[1]) & 7) == 0
        and int(x.shape[0]) * int(x.shape[1]) * 2 <= 48000
    ):
        return qwen4_bf16_linear_small_m(x, w, d_active_m=d_active_m)
    return bf16_linear(x, w)


@dataclass
class PLEDeferredCommit:
    """Captured per-row PLE histories for deferred rollback-safe commit after speculative verification."""

    layer_index: int
    prev_histories: tuple[torch.Tensor, ...]       # per-batch-row [2 + w] int64
    conv_histories: tuple[torch.Tensor, ...]       # per-batch-row [9 + w, hc*H] bf16
    state_rows: torch.Tensor                       # [B] int64


def commit_ple_deferred(
    pool: ShardedQwen4Pool,
    deferred: PLEDeferredCommit | None,
    emitted_counts: torch.Tensor,
    hist_len: int,
) -> None:
    """Commit only `emitted_counts[bi]` tokens into `ple_prev` and `ple_conv` on Rank 0."""
    if deferred is None:
        return
    ple_prev_all = pool.region(f"layer{deferred.layer_index}.ple_prev")
    ple_conv_all = pool.region(f"layer{deferred.layer_index}.ple_conv")
    device = emitted_counts.device
    prev_offs = torch.arange(2, dtype=torch.int64, device=device)
    conv_offs = torch.arange(hist_len, dtype=torch.int64, device=device)
    for bi in range(len(deferred.prev_histories)):
        row_1d = deferred.state_rows[bi : bi + 1]
        ec = emitted_counts[bi].to(torch.int64).clamp_min(0)
        ext_p1 = deferred.prev_histories[bi]
        max_w = int(ext_p1.shape[0]) - 2
        ec_c = ec.clamp(0, max_w)
        ple_prev_all.index_copy_(0, row_1d, ext_p1[ec_c + prev_offs].unsqueeze(0))
        padded_conv = deferred.conv_histories[bi]
        ple_conv_all.index_copy_(0, row_1d, padded_conv.index_select(0, ec_c + conv_offs).unsqueeze(0))


class _PreparedQwen4Layer:
    def __init__(
        self,
        lw: Qwen4LayerWeights,
        cfg: Qwen4Config,
        q4_ws: PTQ1Workspace,
        nv_ws: NVFP4Workspace,
        local_attn_idx: int,
    ):
        self.w = lw
        self.kind = lw.kind
        self.local_attn_idx = local_attn_idx

        def mk_q4(q):
            return Q4Linear(q.qs, q.scales, q.out_features, q.in_features, workspace=q4_ws, use_hmma_prefill=True)

        self.hc_attn_down_inject = mk_q4(lw.hc_attn_down_inject)
        self.hc_attn_up = mk_q4(lw.hc_attn_up)
        self.hc_ffn_down_inject = mk_q4(lw.hc_ffn_down_inject)
        self.hc_ffn_up = mk_q4(lw.hc_ffn_up)
        self.ple_key = mk_q4(lw.ple_key) if lw.ple_key is not None else None

        if lw.kind == "linear_attention":
            assert lw.wqkv_z is not None and lw.ssm_out is not None
            self.wqkv_z = mk_q4(lw.wqkv_z)
            self.ssm_out = mk_q4(lw.ssm_out)
            self.wqkv_gate = None
            self.attn_out = None
        else:
            assert lw.wqkv_gate is not None and lw.attn_out is not None
            self.wqkv_z = None
            self.ssm_out = None
            self.wqkv_gate = mk_q4(lw.wqkv_gate)
            self.attn_out = mk_q4(lw.attn_out)

        self.moe = NVFP4MoE(
            lw.w13_q, lw.w13_s, lw.w13_outer,
            lw.w2_q, lw.w2_s, lw.w2_outer,
            hidden_size=cfg.hidden,
            intermediate_size=cfg.expert_intermediate,
            gate_softcap=0.0,
            up_softcap=0.0,
            workspace=nv_ws,
            quant_mode=lw.quant_mode,
        )
        self.sh_gate_up = mk_q4(lw.sh_gate_up)
        self.sh_down = mk_q4(lw.sh_down)


def _inject_vision_slice(vision_state, emb: torch.Tensor, s0: int, e0: int) -> None:
    index = vision_state.prefill.vision_token_indices[s0:e0]
    slot = vision_state.feature_slot.long().clamp(0, vision_state.arena.shape[0] - 1)
    indices = index.long().clamp(0, vision_state.arena.shape[1] - 1)
    visual = (
        (index >= 0)
        & (index < vision_state.arena.shape[1])
        & (vision_state.feature_slot >= 0)
        & (vision_state.feature_slot < vision_state.arena.shape[0])
    )
    emb.copy_(torch.where(visual[:, None], vision_state.arena[slot, indices], emb))


class PreparedQwen4Decoder:
    """Pipeline-parallel SM87 Qwen4-35B-A3B decoder (PP=1, PP=2, or PP=3 over SM87PPBridge)."""

    def __init__(
        self,
        weights: Qwen4Weights,
        pool: ShardedQwen4Pool,
        bridge: SM87PPBridge | None,
        *,
        tokens: int,
        rows: int,
        max_pages: int,
        mode: str,
        q4_ws: PTQ1Workspace,
        nv_ws: NVFP4Workspace,
        fi_ws: FA2SM87Workspace,
        device: torch.device,
        disk_ple: DiskPLEState | None = None,
        sequence: torch.Tensor | None = None,
        logits_dtype: torch.dtype = torch.bfloat16,
        dflash_taps: tuple[int, ...] = (),
        vision_state=None,
    ):
        self.weights = weights
        self.config: Qwen4Config = weights.config
        self.pool = pool
        self.bridge = bridge
        self.disk_ple = disk_ple
        self.sequence = sequence
        self.rank = weights.rank
        self.world_size = weights.world_size
        self.tokens = tokens
        self.rows = rows
        self.mode = mode
        self.device = device
        self.logits_dtype = logits_dtype
        self.vision_state = vision_state

        cfg = self.config
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.rope_dim, 2, dtype=torch.float32) / cfg.rope_dim))
        self.inv_freq = persistent_copy(inv_freq.to(device))
        self.rotary_axes = persistent_copy(rotary_axes(cfg.rotary_sections, cfg.rope_dim // 2).to(device))

        self.lm_head = (
            Q4Linear(
                weights.lm_head.qs, weights.lm_head.scales,
                weights.lm_head.out_features, weights.lm_head.in_features,
                workspace=q4_ws, use_hmma_prefill=True,
            )
            if weights.lm_head is not None
            else None
        )

        local_attn = rank_attn_layers(cfg, self.rank, self.world_size, mtp=pool.mtp)
        self.num_local_attn = len(local_attn)
        attn_slot = {il: idx for idx, il in enumerate(local_attn)}

        self.dflash_taps = tuple(sorted(int(t) for t in dflash_taps))
        W = self.world_size
        owned_by_rank = [set(owned_layers(r, W, cfg.layers, mtp=pool.mtp)) for r in range(W)]
        self.rank_local_taps = [tuple(t for t in self.dflash_taps if t in owned_by_rank[r]) for r in range(W)]
        self.rank_out_taps = [sum(len(self.rank_local_taps[k]) for k in range(r + 1)) for r in range(W)]
        self.rank_in_taps = [
            len(self.dflash_taps) if r == 0 else sum(len(self.rank_local_taps[k]) for k in range(r))
            for r in range(W)
        ]
        self.local_taps = self.rank_local_taps[self.rank]
        self.local_tap_slot = {lid: i for i, lid in enumerate(self.local_taps)}
        self.in_taps = self.rank_in_taps[self.rank]
        self.out_taps = self.rank_out_taps[self.rank]

        self.user_pipelined = False
        if (
            self.dflash_taps
            and self.mode == "prefill"
            and self.rows == 1
            and self.tokens >= 1024
            and self.tokens % 512 == 0
            and self.world_size >= 2
            and self.weights.head_on_rank0
        ):
            # FP8 taps: 512 * (8208 + 10272) = 9.02 MiB/hop < 10.0 MiB roce_runtime slot_bytes!
            self.micro_chunk = 512
        elif (
            self.dflash_taps
            and self.mode == "prefill"
            and self.rows == 1
            and self.tokens >= 512
            and self.tokens % 256 == 0
            and self.world_size >= 2
            and self.weights.head_on_rank0
        ):
            self.micro_chunk = 256
        elif (
            self.mode == "prefill"
            and self.rows == 1
            and self.tokens >= 1024
            and self.tokens % 512 == 0
            and self.world_size >= 2
            and self.weights.head_on_rank0
        ):
            self.micro_chunk = 512
        elif (
            self.mode == "verify"
            and self.rows == 1
            and self.tokens in (9, 12)
            and self.world_size == 3
            and self.weights.head_on_rank0
        ):
            # 3x3 (w=9) / 4x3 (w=12) Split-Verify: cuts constant 14L Q4_0 dense passes from 5 -> 3 and hits M=8 lm_head!
            self.micro_chunk = 3
        elif (
            self.mode == "verify"
            and self.rows == 1
            and self.tokens >= 4
            and self.tokens % 2 == 0
            and self.world_size == 3
            and self.weights.head_on_rank0
        ):
            # Intra-round Split-Verify micro-pipelining (2x2 for w=4, 3x2 for w=6, 4x2 for w=8, 5x2 for w=10)
            self.micro_chunk = 2
        elif (
            self.mode == "verify"
            and self.rows == 2
            and self.tokens >= 4
            and self.tokens % 2 == 0
            and self.world_size == 3
            and self.weights.head_on_rank0
        ):
            # User-Pipelined B=2 Split-Verify: chunk 0 = User 0 (w tok), chunk 1 = User 1 (w tok) across 3 PP ranks!
            self.micro_chunk = self.tokens // 2
            self.user_pipelined = True
        else:
            self.micro_chunk = self.tokens

        self.flashinfer_attn = (
            FA2SM87PagedAttention(
                num_qo_heads=cfg.num_heads,
                num_kv_heads=cfg.num_kv_heads,
                head_dim_qk=cfg.head_dim,
                head_dim_vo=cfg.head_dim,
                page_size=PAGE_TOKENS,
                max_tokens=self.micro_chunk,
                batch_size=(1 if self.user_pipelined else rows),
                max_pages=max_pages,
                kv_mode="k4v8_int4",
                workspace=fi_ws,
                window_left=-1,
                sm_scale=1.0 / math.sqrt(cfg.head_dim),
            )
            if self.num_local_attn > 0
            else None
        )

        self.layers = tuple(
            _PreparedQwen4Layer(lw, cfg, q4_ws, nv_ws, attn_slot.get(lw.index, -1))
            for lw in weights.layers
        )

    def _hc_mix(
        self,
        res_hc: torch.Tensor,
        w_norm: torch.Tensor,
        down_inj: Q4Linear,
        up: Q4Linear,
        d_active_m: torch.Tensor | None = None,
    ):
        cfg = self.config
        xn_flat = qwen4_hc_norm_bf16(res_hc, w_norm, cfg.rms_norm_eps, d_active_m=d_active_m)
        lo_inj = down_inj(xn_flat, d_active_m=d_active_m)
        lo, inject = qwen4_hc_silu_split_bf16(lo_inj, cfg.hc_low_rank, cfg.hc_count, d_active_m=d_active_m)
        gate = up(lo, d_active_m=d_active_m)
        mixed = qwen4_hc_post_mix_bf16(xn_flat, gate, cfg.hc_count, d_active_m=d_active_m)
        return mixed, inject

    @staticmethod
    def _tap_fp8_bytes(n_taps: int, H: int) -> int:
        if n_taps <= 0:
            return 0
        return (n_taps * H + n_taps * 4 + 15) & ~15

    @staticmethod
    def _pack_hop_pkt(
        res_hc: torch.Tensor,
        upstream_taps: torch.Tensor | None,
        local_taps: list[torch.Tensor | None] | None,
        d_active_m: torch.Tensor | None = None,
    ) -> torch.Tensor:
        fp8_pkt = qwen4_hc_pack_fp8(res_hc, d_active_m=d_active_m)
        M = int(fp8_pkt.shape[0])
        H = int(res_hc.shape[2])
        tap_tensors: list[torch.Tensor] = []
        if upstream_taps is not None:
            tap_tensors.append(upstream_taps.contiguous().view(M, -1, H))
        if local_taps:
            for t in local_taps:
                assert t is not None
                tap_tensors.append(t.contiguous().view(M, 1, H))
        if not tap_tensors:
            return fp8_pkt
        all_taps = tap_tensors[0] if len(tap_tensors) == 1 else torch.cat(tap_tensors, dim=1).contiguous()
        tap_pkt = qwen4_hc_pack_fp8(all_taps, d_active_m=d_active_m)
        return torch.cat((fp8_pkt, tap_pkt), dim=1).contiguous()

    @staticmethod
    def _unpack_hop_pkt(
        recv_pkt: torch.Tensor,
        fp8_row_bytes: int,
        hc: int,
        H: int,
        n_in_taps: int,
        d_active_m: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if n_in_taps <= 0:
            return qwen4_hc_unpack_fp8(recv_pkt, hc, H, d_active_m=d_active_m), None
        M = int(recv_pkt.shape[0])
        res_hc = qwen4_hc_unpack_fp8(recv_pkt[:, :fp8_row_bytes].contiguous(), hc, H, d_active_m=d_active_m)
        taps_3d = qwen4_hc_unpack_fp8(recv_pkt[:, fp8_row_bytes:].contiguous(), n_in_taps, H, d_active_m=d_active_m)
        taps = taps_3d.reshape(M, n_in_taps * H)
        return res_hc, taps

    def _hc_head_mix(self, res_hc: torch.Tensor, d_active_m: torch.Tensor | None = None) -> torch.Tensor:
        w = self.weights
        cfg = self.config
        assert w.hc_head_norm is not None and w.hc_head_down is not None and w.hc_head_up is not None
        xn_flat = qwen4_hc_norm_bf16(res_hc, w.hc_head_norm, cfg.rms_norm_eps, d_active_m=d_active_m)
        lo = F.silu(_guarded_bf16_linear(xn_flat, w.hc_head_down, d_active_m) * (1.0 / float(cfg.hc_count)))
        gate = _guarded_bf16_linear(lo, w.hc_head_up, d_active_m)
        return qwen4_hc_post_mix_bf16(xn_flat, gate, cfg.hc_count, d_active_m=d_active_m)

    def _hc_combine(
        self, res_hc: torch.Tensor, block_out: torch.Tensor, inject: torch.Tensor,
        d_active_m: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return qwen4_hc_combine_bf16(res_hc, block_out, inject, d_active_m=d_active_m)

    def _apply_ple(
        self,
        pl: _PreparedQwen4Layer,
        res_hc: torch.Tensor,
        emb_bf16: torch.Tensor,
        state_rows_i64: torch.Tensor,
        lengths_i64: torch.Tensor,
        *,
        defer_commit: bool,
        hist_override: torch.Tensor | None = None,
        rows_override: int | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
        cfg = self.config
        lw = pl.w
        assert pl.ple_key is not None and lw.ple_value is not None
        assert lw.ple_norm_key is not None and lw.ple_norm_query is not None
        assert lw.ple_norm_conv is not None and lw.ple_conv1d is not None
        T, hc, H = res_hc.shape
        B = self.rows if rows_override is None else rows_override
        w_per_row = T // B

        key = _rms_norm_grouped(pl.ple_key(emb_bf16).reshape(T, hc, H), lw.ple_norm_key, cfg.rms_norm_eps)
        query = _rms_norm_grouped(res_hc, lw.ple_norm_query, cfg.rms_norm_eps)

        s = (key.float() * query.float()).sum(dim=-1, keepdim=True) * (1.0 / math.sqrt(float(H)))
        mag = torch.sqrt(s.abs().clamp(min=1e-6))
        gate = torch.sigmoid(torch.sign(s) * mag)

        val = bf16_linear(emb_bf16, lw.ple_value)
        gated = (val.float().unsqueeze(1) * gate).to(res_hc.dtype)

        normalized = _rms_norm_grouped(gated, lw.ple_norm_conv, cfg.rms_norm_eps).reshape(T, hc * H)

        ple_conv_state = self.pool.region(f"layer{lw.index}.ple_conv")  # [S, 9, hc*H]
        w_conv = lw.ple_conv1d  # [hc*H, 4] f32
        dil = cfg.ple_ngram_size
        hist = cfg.ple_hist_len

        conv_outs = []
        conv_histories = []
        for bi in range(B):
            row_1d = state_rows_i64[bi : bi + 1]
            norm_b = normalized[bi * w_per_row : (bi + 1) * w_per_row]
            hist_cur = hist_override if (hist_override is not None and B == 1) else ple_conv_state.index_select(0, row_1d).squeeze(0)  # [9, hc*H]
            padded = torch.cat((hist_cur, norm_b), dim=0)                 # [9 + w_per_row, hc*H]
            conv_acc = padded[0:w_per_row].float() * w_conv[:, 0]
            for k in range(1, cfg.ple_conv_kernel):
                off = k * dil
                conv_acc = conv_acc + padded[off : off + w_per_row].float() * w_conv[:, k]
            conv_outs.append(F.silu(conv_acc).to(res_hc.dtype).reshape(w_per_row, hc, H))
            if defer_commit:
                conv_histories.append(padded)
            else:
                lc = lengths_i64[bi].clamp(0, w_per_row)
                idx = lc + torch.arange(hist, dtype=torch.int64, device=self.device)
                ple_conv_state.index_copy_(0, row_1d, padded.index_select(0, idx).unsqueeze(0))

        conv_out = conv_outs[0] if B == 1 else torch.cat(conv_outs, dim=0)
        return res_hc + gated + conv_out, (tuple(conv_histories) if defer_commit else None)

    def _run_layer(
        self,
        pl: _PreparedQwen4Layer,
        res_hc: torch.Tensor,
        *,
        m,
        cu_q_i32: torch.Tensor,
        state_rows_i32: torch.Tensor,
        kv_cache_u8: torch.Tensor | None,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        slots: torch.Tensor | None,
        cache_seqlens: torch.Tensor | None,
        d_active_m: torch.Tensor | None,
        conv_out_buf: torch.Tensor,
        gdn_out_buf: torch.Tensor,
        spec_records: GDNSpecRecords | None = None,
        conv_state_override: torch.Tensor | None = None,
        ssm_state_override: torch.Tensor | None = None,
        spec_step_offset: int = 0,
        spec_is_first_chunk: bool = True,
        spec_is_last_chunk: bool = True,
        tap_out: list[torch.Tensor | None] | None = None,
        page_table_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cfg = self.config
        lw = pl.w
        T = res_hc.shape[0]

        # 1. Attention / GDN block
        cur, attn_inj = self._hc_mix(
            res_hc, lw.hc_attn_norm, pl.hc_attn_down_inject, pl.hc_attn_up, d_active_m=d_active_m,
        )
        if tap_out is not None and lw.index in self.local_tap_slot:
            tap_out[self.local_tap_slot[lw.index]] = cur

        if pl.kind == "linear_attention":
            assert pl.wqkv_z is not None and pl.ssm_out is not None
            assert lw.ssm_beta_alpha is not None and lw.ssm_conv1d is not None
            assert lw.ssm_a is not None and lw.ssm_dt_bias is not None and lw.ssm_norm is not None

            qkvz = pl.wqkv_z(cur, d_active_m=d_active_m)
            conv_ch = cfg.gdn_conv_channels
            qkv_mixed = qkvz[:, :conv_ch].contiguous()
            z = qkvz[:, conv_ch:].contiguous()
            ba = _guarded_bf16_linear(cur, lw.ssm_beta_alpha, d_active_m)
            nv = cfg.ssm_num_v_heads
            beta = ba[:, :nv].contiguous()
            alpha = ba[:, nv:].contiguous()

            if (
                spec_records is not None
                and conv_state_override is not None
                and ssm_state_override is not None
                and (conv_ch & 1) == 0
                and cfg.ssm_head_dim == 128
            ):
                # Zero-copy Split-Verify GDN chunk: reads live pool on chunk 0 (no index_select clone!),
                # writes spec_records directly at spec_step_offset (no sub_rec copy!), and carries updated
                # state directly in registers to conv_state_override/ssm_state_override (no mid-round commit!).
                c_in = self.pool.region(f"layer{lw.index}.convolution") if spec_is_first_chunk else conv_state_override
                s_in = self.pool.region(f"layer{lw.index}.recurrent") if spec_is_first_chunk else ssm_state_override
                slot = spec_records.layer_to_slot[lw.index]
                qwen4_gdn_spec_chunk_conv_cuda(
                    qkv_mixed, lw.ssm_conv1d,
                    c_in, None if spec_is_last_chunk else conv_state_override,
                    conv_out_buf, spec_records.conv_x,
                    cu_q_i32, state_rows_i32,
                    slot, spec_step_offset,
                )
                _gdn_rec_fn = (
                    qwen4_gdn_spec_chunk_recurrent_i8_cuda
                    if s_in.dtype == torch.int8
                    else qwen4_gdn_spec_chunk_recurrent_cuda
                )
                _gdn_rec_fn(
                    conv_out_buf, alpha, beta, lw.ssm_dt_bias, lw.ssm_a,
                    s_in, None if spec_is_last_chunk else ssm_state_override,
                    gdn_out_buf, spec_records.k_norm, spec_records.delta, spec_records.decay,
                    cu_q_i32, state_rows_i32,
                    cfg.ssm_num_k_heads, nv,
                    1.0 / math.sqrt(cfg.ssm_head_dim), float(cfg.rms_norm_eps),
                    slot, spec_step_offset,
                )
                raw_out = gdn_out_buf
            else:
                conv_state = conv_state_override if conv_state_override is not None else self.pool.region(f"layer{lw.index}.convolution")
                ssm_state = ssm_state_override if ssm_state_override is not None else self.pool.region(f"layer{lw.index}.recurrent")
                raw_out = gdn_forward(
                    qkv_mixed, z, alpha, beta,
                    lw.ssm_conv1d, lw.ssm_dt_bias, lw.ssm_a, lw.ssm_norm,
                    conv_state, ssm_state,
                    cu_q_i32, state_rows_i32,
                    conv_out_buf, gdn_out_buf,
                    num_k_heads=cfg.ssm_num_k_heads,
                    num_v_heads=nv,
                    head_k_dim=cfg.ssm_head_dim,
                    head_v_dim=cfg.ssm_head_dim,
                    eps=cfg.rms_norm_eps,
                    permute_grouped=False,
                    spec_records=spec_records,
                    layer_index=lw.index,
                    return_raw_gdn_out=True,
                )
            gated = qwen4_gdn_norm_sigmoid_bf16(raw_out, z, lw.ssm_norm, cfg.rms_norm_eps, d_active_m=d_active_m)
            attn_out = pl.ssm_out(gated, d_active_m=d_active_m)
        else:
            assert pl.wqkv_gate is not None and pl.attn_out is not None
            assert self.flashinfer_attn is not None and kv_cache_u8 is not None
            assert lw.attn_q_norm is not None and lw.attn_k_norm is not None
            assert cos is not None and sin is not None and slots is not None and cache_seqlens is not None

            qkv_all = pl.wqkv_gate(cur, d_active_m=d_active_m)
            q_out = torch.empty((T, cfg.num_heads, cfg.head_dim), dtype=torch.bfloat16, device=self.device)
            gate_out = torch.empty((T, cfg.num_heads * cfg.head_dim), dtype=torch.bfloat16, device=self.device)
            op_fused_qk_norm_rope_kv_write_packed_k4v8(
                qkv_all, lw.attn_q_norm, lw.attn_k_norm, cos, sin, slots,
                q_out, gate_out, kv_cache_u8,
                pl.local_attn_idx, self.num_local_attn,
                PAGE_TOKENS, cfg.num_heads, cfg.num_kv_heads, cfg.rms_norm_eps,
                False,
            )
            attn_out_buf = torch.empty((T, cfg.num_heads, cfg.head_dim), dtype=torch.bfloat16, device=self.device)
            attended = self.flashinfer_attn.run_packed(
                q_out, kv_cache_u8, pl.local_attn_idx, self.num_local_attn,
                page_table_override if page_table_override is not None else m.page_table,
                cache_seqlens, cu_q_i32, attn_out_buf,
                already_planned=True,
            )
            attn_gated = torch.empty((T, cfg.num_heads * cfg.head_dim), dtype=torch.bfloat16, device=self.device)
            op_fused_attn_sigmoid_gate_bf16(attended, gate_out, attn_gated)
            attn_out = pl.attn_out(attn_gated, d_active_m=d_active_m)

        res_hc = self._hc_combine(res_hc, attn_out, attn_inj, d_active_m=d_active_m)

        # 2. MoE + Shared Expert block (fused router + SwiGLU + sh_gate_add!)
        cur, ffn_inj = self._hc_mix(
            res_hc, lw.hc_ffn_norm, pl.hc_ffn_down_inject, pl.hc_ffn_up, d_active_m=d_active_m,
        )

        router_logits = _guarded_bf16_linear(cur, lw.router_w, d_active_m)
        topk_w, topk_ids = qwen4_router_topk8_f32(router_logits, d_active_m=d_active_m)
        moe_out = pl.moe(cur, topk_ids, topk_w, d_active_m=d_active_m)

        sh_gu = pl.sh_gate_up(cur, d_active_m=d_active_m)
        sh_inter = qwen4_swiglu_bf16(sh_gu, d_active_m=d_active_m)
        sh_out = pl.sh_down(sh_inter, d_active_m=d_active_m)
        ffn_out = qwen4_sh_gate_add_bf16(cur, lw.sh_gate_inp, sh_out, moe_out, d_active_m=d_active_m)

        return self._hc_combine(res_hc, ffn_out, ffn_inj, d_active_m=d_active_m)

    def project_logits(
        self, hidden: torch.Tensor, *, d_active_m: torch.Tensor | None = None
    ) -> torch.Tensor:
        assert self.lm_head is not None
        out = self.lm_head(hidden.contiguous(), d_active_m=d_active_m)
        return out if out.dtype == self.logits_dtype else out.to(self.logits_dtype)

    def __call__(
        self,
        m,
        *,
        spec_records: GDNSpecRecords | None = None,
        return_all_hc: bool = False,
        defer_ple_commit: bool = False,
        return_aux_taps: bool = False,
        verify_chunk_fn=None,
        verify_produces_logits: bool = True,
        early_reject_peer: bool = False,
        tap_chunk_fn=None,
        ctx_chunk_fn=None,
    ):
        cfg = self.config
        T, H, hc = self.tokens, cfg.hidden, cfg.hc_count
        B = self.rows
        w_per_row = T // B
        is_prefill = (self.mode == "prefill")
        d_active_m = m.live_counts[:1].to(torch.int32).contiguous() if (is_prefill and B == 1) else None

        cu_q_i32 = m.query_start_loc.to(torch.int32).contiguous()
        state_rows_i32 = m.state_rows.to(torch.int32).contiguous()
        state_rows_i64 = m.state_rows.to(torch.int64)
        positions_i32 = m.positions.to(torch.int32).contiguous()

        kv_cache_u8 = self.pool.page_tensor("trunk_kv") if self.num_local_attn > 0 else None
        cos = sin = slots = cache_seqlens = None
        if self.flashinfer_attn is not None:
            rpos = rotary_positions(m)
            if rpos.ndim == 1:
                freqs = rpos.clamp_min(0).float()[:, None] * self.inv_freq[None, :]
            else:
                rcols = rpos.clamp_min(0).expand(-1, 3) if rpos.shape[1] == 1 else rpos.clamp_min(0)
                freqs = rcols[:, self.rotary_axes].float() * self.inv_freq[None, :]
            cos = freqs.cos().contiguous()
            sin = freqs.sin().contiguous()
            cols = (m.positions.clamp_min(0) // PAGE_TOKENS).clamp(max=m.token_page_table.shape[1] - 1)
            tok_rows = torch.arange(m.positions.numel(), device=self.device)
            tok_pages = m.token_page_table[tok_rows, cols]
            slots = torch.where(
                (m.positions >= 0) & (tok_pages >= 0),
                tok_pages.long() * PAGE_TOKENS + m.positions.remainder(PAGE_TOKENS),
                -1,
            )
            cache_seqlens = torch.where(m.lengths > 0, (m.starts + m.lengths).int(), 0)
            if self.micro_chunk == T:
                self.flashinfer_attn.plan_device(m.page_table, cache_seqlens, m.query_start_loc)

        conv_out_buf = torch.empty((self.micro_chunk, cfg.gdn_conv_channels), dtype=torch.bfloat16, device=self.device)
        gdn_out_buf = torch.empty((self.micro_chunk, cfg.ssm_num_v_heads, cfg.ssm_head_dim), dtype=torch.bfloat16, device=self.device)

        # ---- ASYNC PLE/ENGRAM PUBLISH (overlapped behind Layer 0 on Rank 0; noop on peers) ----
        lengths_i64 = (
            m.live_counts[:1].to(torch.int64)
            if (is_prefill and B == 1)
            else m.lengths[:B].to(torch.int64)
        )
        ple_prev_histories: list[torch.Tensor] = []
        ple_deferred: PLEDeferredCommit | None = None
        if self.disk_ple is not None:
            assert self.sequence is not None
            if self.rank == 0:
                ple_layer = cfg.ple_layers[0]
                ple_prev_all = self.pool.region(f"layer{ple_layer}.ple_prev")
                row_chunks = []
                for bi in range(B):
                    row_1d = state_rows_i64[bi : bi + 1]
                    prev_cur = ple_prev_all.index_select(0, row_1d).squeeze(0)
                    tok_b = m.token_ids[bi * w_per_row : (bi + 1) * w_per_row]
                    pos_b = positions_i32[bi * w_per_row : (bi + 1) * w_per_row]
                    ple_rows_b, ext_p1 = self.disk_ple.compute_row_ids_with_history(tok_b, pos_b, prev_cur)
                    row_chunks.append(ple_rows_b)
                    if defer_ple_commit:
                        ple_prev_histories.append(ext_p1)
                    else:
                        lc = lengths_i64[bi].clamp(0, w_per_row)
                        idx = lc + torch.arange(2, dtype=torch.int64, device=self.device)
                        ple_prev_all.index_copy_(0, row_1d, ext_p1[idx].unsqueeze(0))
                ple_rows_all = row_chunks[0] if B == 1 else torch.cat(row_chunks, dim=0)
                self.disk_ple.publish_rows(ple_rows_all, sequence=self.sequence)
            else:
                self.disk_ple.publish_noop(sequence=self.sequence)

        fp8_row_bytes = hc * H + hc * 4  # 8208 B/tok (16B-aligned, 2.00x smaller than 16384 B BF16!)

        # ---- PIPELINED IN-GRAPH MICRO-CHUNK PREFILL / SPLIT-VERIFY (all ranks compute & transfer in parallel!) ----
        if self.micro_chunk < T:
            assert self.bridge is not None and (B == 1 or self.user_pipelined) and self.weights.head_on_rank0
            M_c = self.micro_chunk
            n_chunks = T // M_c
            zero_i32 = torch.zeros((1,), dtype=torch.int32, device=self.device)

            lc_list: list[torch.Tensor] = []
            cu_q_list: list[torch.Tensor] = []
            cseq_list: list[torch.Tensor] = []
            pt_list: list[torch.Tensor] = []
            sr32_list: list[torch.Tensor] = []
            sr64_list: list[torch.Tensor] = []
            if self.user_pipelined:
                assert B == 2 and n_chunks == 2
                for ci in range(n_chunks):
                    lc_c = m.lengths[ci : ci + 1].to(torch.int32).contiguous()
                    lc_list.append(lc_c)
                    cu_q_list.append(torch.cat((zero_i32, lc_c), dim=0).contiguous())
                    cseq_list.append(
                        torch.where(lc_c > 0, m.starts[ci : ci + 1].to(torch.int32) + lc_c, zero_i32).contiguous()
                    )
                    pt_list.append(m.page_table[ci : ci + 1].contiguous())
                    sr32_list.append(state_rows_i32[ci : ci + 1].contiguous())
                    sr64_list.append(state_rows_i64[ci : ci + 1])
            else:
                total_live = m.live_counts[:1].to(torch.int32).contiguous()
                starts_i32 = m.starts[:1].to(torch.int32)
                for ci in range(n_chunks):
                    s0 = ci * M_c
                    e0 = s0 + M_c
                    lc_c = (total_live - s0).clamp(0, M_c).contiguous()
                    lc_list.append(lc_c)
                    cu_q_list.append(torch.cat((zero_i32, lc_c), dim=0).contiguous())
                    cum_c = total_live.clamp(0, e0)
                    cseq_list.append(torch.where(lc_c > 0, starts_i32 + cum_c, zero_i32).contiguous())
                    pt_list.append(m.page_table)
                    sr32_list.append(state_rows_i32)
                    sr64_list.append(state_rows_i64)

            ple_emb_all: torch.Tensor | None = None
            ple_hist_cur: torch.Tensor | None = None
            ple_padded_parts: list[torch.Tensor] = []
            ple_b2_conv_hists: list[torch.Tensor | None] = [None] * n_chunks
            ple_layer_idx_rec: int = -1

            verify_gdn_tmp: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            gdn_layer_ids = tuple(pl.w.index for pl in self.layers if pl.kind == "linear_attention")
            zero_row_i32 = torch.zeros((1,), dtype=torch.int32, device=self.device)
            if spec_records is not None and gdn_layer_ids and not self.user_pipelined:
                for lid in gdn_layer_ids:
                    _rec_reg = self.pool.region(f"layer{lid}.recurrent")
                    verify_gdn_tmp[lid] = (
                        torch.empty((1, 3, cfg.gdn_conv_channels), dtype=torch.bfloat16, device=self.device),
                        torch.empty((1, *_rec_reg.shape[1:]), dtype=_rec_reg.dtype, device=self.device),
                    )

            in_buf: torch.Tensor | None = None
            in_taps_buf: torch.Tensor | None = None
            finished_hc: list[torch.Tensor | None] = [None] * n_chunks
            finished_h: list[torch.Tensor | None] = [None] * n_chunks
            finished_taps: list[torch.Tensor | None] = [None] * n_chunks
            finished_ctx_kv: list[torch.Tensor | None] = [None] * n_chunks
            finished_live: list[torch.Tensor | None] = [None] * n_chunks
            W = self.world_size
            out_row_bytes = fp8_row_bytes + self._tap_fp8_bytes(self.out_taps, H)
            in_row_bytes = fp8_row_bytes + self._tap_fp8_bytes(self.in_taps, H)
            early_reject = (verify_chunk_fn is not None) or early_reject_peer
            finished_m: list[torch.Tensor | None] = [None] * n_chunks
            finished_logits: list[torch.Tensor | None] = [None] * n_chunks
            overlap_sv_lm_head = (
                self.rank == 0
                and self.lm_head is not None
                and not return_all_hc
                and early_reject
                and verify_chunk_fn is not None
                and not verify_produces_logits
                and W == 3
                and n_chunks >= 3
                and M_c in (2, 3, 4)
            )
            overlap_b2_lm_head = (
                self.rank == 0
                and self.lm_head is not None
                and not return_all_hc
                and self.user_pipelined
                and W == 3
                and n_chunks == 2
            )
            alive = torch.ones((1,), dtype=torch.int32, device=self.device) if early_reject else None
            alive_send_buf = torch.zeros((4,), dtype=torch.int32, device=self.device) if early_reject else None
            alive_recv_buf = torch.zeros((4,), dtype=torch.int32, device=self.device) if early_reject else None
            peers = tuple(r for r in range(1, W))

            use_async_prefill = (is_prefill and not early_reject and W >= 2 and os.environ.get("QWEN4_ASYNC_PREFILL_TCP", "1") == "1")
            stream_sample_h = bool(use_async_prefill and not return_all_hc and B == 1 and int(m.sample_indices.numel()) == 1)
            sampled_h_acc: torch.Tensor | None = (
                torch.zeros((1, H), dtype=torch.bfloat16, device=self.device)
                if (stream_sample_h and self.rank == 0)
                else None
            )
            if use_async_prefill:
                seq_base = self.bridge.snapshot_seq()

                def _run_prefill_chunk(ci_run: int, in_hc: torch.Tensor | None, in_taps: torch.Tensor | None) -> torch.Tensor:
                    nonlocal ple_emb_all, ple_layer_idx_rec, ple_hist_cur
                    s0, e0 = ci_run * M_c, (ci_run + 1) * M_c
                    if self.rank == 0:
                        assert self.weights.embed is not None
                        emb_c = q4_0_embedding(
                            self.weights.embed.qs, self.weights.embed.scales,
                            m.token_ids[s0:e0].to(torch.int32).contiguous(),
                            vocab_size=self.weights.embed.out_features, hidden_size=H,
                        )
                        if self.vision_state is not None:
                            _inject_vision_slice(self.vision_state, emb_c, s0, e0)
                        emb_c = torch.where((positions_i32[s0:e0] >= 0)[:, None], emb_c, 0)
                        cur_res = emb_c.unsqueeze(1).expand(M_c, hc, H).contiguous()
                        del emb_c
                    else:
                        assert in_hc is not None
                        cur_res = in_hc
                    lc_c = lc_list[ci_run]
                    cu_q_c = cu_q_list[ci_run]
                    cseq_c = cseq_list[ci_run]
                    slots_c = None if slots is None else slots[s0:e0].contiguous()
                    cos_c = None if cos is None else cos[s0:e0].contiguous()
                    sin_c = None if sin is None else sin[s0:e0].contiguous()
                    if self.flashinfer_attn is not None:
                        self.flashinfer_attn.plan_device(m.page_table, cseq_c, cu_q_c)
                    local_tap_buf: list[torch.Tensor | None] | None = (
                        [None] * len(self.local_taps) if self.local_taps else None
                    )
                    for pl in self.layers:
                        if self.rank == 0 and self.disk_ple is not None and pl.w.index in cfg.ple_layers and pl.ple_key is not None:
                            if ple_emb_all is None:
                                self.disk_ple.wait_ready()
                                ple_emb_all = torch.where(
                                    (positions_i32 >= 0)[:, None], self.disk_ple.dequant_bf16(T), 0,
                                )
                            cur_res, conv_hists_c = self._apply_ple(
                                pl, cur_res, ple_emb_all[s0:e0].contiguous(),
                                state_rows_i64, lc_c.to(torch.int64),
                                defer_commit=defer_ple_commit,
                                hist_override=ple_hist_cur if defer_ple_commit else None,
                            )
                            if defer_ple_commit and conv_hists_c is not None:
                                padded_c = conv_hists_c[0]
                                ple_layer_idx_rec = pl.w.index
                                if ci_run == 0:
                                    ple_padded_parts.append(padded_c)
                                else:
                                    ple_padded_parts.append(padded_c[cfg.ple_hist_len :])
                                ple_hist_cur = padded_c[M_c : M_c + cfg.ple_hist_len].contiguous()
                        cur_res = self._run_layer(
                            pl, cur_res,
                            m=m, cu_q_i32=cu_q_c, state_rows_i32=state_rows_i32,
                            kv_cache_u8=kv_cache_u8, cos=cos_c, sin=sin_c,
                            slots=slots_c, cache_seqlens=cseq_c,
                            d_active_m=lc_c, conv_out_buf=conv_out_buf, gdn_out_buf=gdn_out_buf,
                            spec_records=spec_records,
                            tap_out=local_tap_buf,
                        )
                    return self._pack_hop_pkt(
                        cur_res, None if self.rank == 0 else in_taps, local_tap_buf,
                        d_active_m=lc_c,
                    )

                def _finish_r0_chunk(ci_recv: int, recv_pkt: torch.Tensor) -> None:
                    nonlocal sampled_h_acc
                    unpacked_hc, unpacked_taps = self._unpack_hop_pkt(
                        recv_pkt, fp8_row_bytes, hc, H, self.in_taps,
                        d_active_m=lc_list[ci_recv],
                    )
                    if return_all_hc:
                        finished_hc[ci_recv] = unpacked_hc
                    elif stream_sample_h:
                        assert sampled_h_acc is not None
                        h_c = self._hc_head_mix(unpacked_hc, d_active_m=lc_list[ci_recv])
                        s_r = ci_recv * M_c
                        sidx = m.sample_indices[0]
                        local_i = (sidx - s_r).clamp(0, M_c - 1)
                        in_c = (sidx >= s_r) & (sidx < s_r + M_c)
                        sampled_h_acc = torch.where(in_c, h_c.index_select(0, local_i.unsqueeze(0)), sampled_h_acc)
                        del h_c
                    else:
                        h_c = self._hc_head_mix(unpacked_hc, d_active_m=lc_list[ci_recv])
                        live_c = (torch.arange(M_c, device=self.device, dtype=torch.int32) < lc_list[ci_recv][0])[:, None]
                        finished_h[ci_recv] = torch.where(live_c, h_c, 0)
                    if tap_chunk_fn is not None and unpacked_taps is not None:
                        tap_chunk_fn(ci_recv, unpacked_taps)
                    else:
                        finished_taps[ci_recv] = unpacked_taps

                if self.rank == 0:
                    dst_next = 1
                    src_last = W - 1
                    r0_recvd = 0
                    for ci in range(n_chunks):
                        send_pkt = _run_prefill_chunk(ci, None, None)
                        self.bridge.post_send_credit(
                            send_pkt, dst_next,
                            d_send_m=lc_list[ci], row_bytes=out_row_bytes,
                            credit_peer=(dst_next if ci >= 2 else -1), credit_delta=2,
                        )
                        del send_pkt
                        if ci >= W:
                            ci_recv = r0_recvd
                            r0_recvd += 1
                            recv_pkt = torch.empty((M_c, in_row_bytes), dtype=torch.uint8, device=self.device)
                            self.bridge.wait_recv_peer(
                                recv_pkt, src_last, seq_base, ci_recv + 1,
                                d_recv_m=lc_list[ci_recv], row_bytes=in_row_bytes,
                            )
                            _finish_r0_chunk(ci_recv, recv_pkt)
                            del recv_pkt
                    # Post credit acks for the final (W-1) chunks so last rank never overwrites
                    # unread recv slots (ci = n_chunks-2, n_chunks-1) before R0 drains them.
                    acks_posted = 0
                    need_acks = max(0, min(W - 1, n_chunks - 2))
                    if r0_recvd >= n_chunks - W and acks_posted < need_acks:
                        self.bridge.post_send_credit(
                            None, -1, credit_peer=dst_next, credit_delta=2,
                        )
                        acks_posted += 1
                    while r0_recvd < n_chunks:
                        ci_recv = r0_recvd
                        r0_recvd += 1
                        recv_pkt = torch.empty((M_c, in_row_bytes), dtype=torch.uint8, device=self.device)
                        self.bridge.wait_recv_peer(
                            recv_pkt, src_last, seq_base, ci_recv + 1,
                            d_recv_m=lc_list[ci_recv], row_bytes=in_row_bytes,
                        )
                        _finish_r0_chunk(ci_recv, recv_pkt)
                        del recv_pkt
                        if acks_posted < need_acks:
                            self.bridge.post_send_credit(
                                None, -1, credit_peer=dst_next, credit_delta=2,
                            )
                            acks_posted += 1
                    # Final drain barrier: notify peers R0 finished all chunks, wait for peer seq sync.
                    self.bridge.post_send_credit(None, -1)
                    final_off = n_chunks + acks_posted + 1
                    for pr in range(1, W):
                        self.bridge.wait_recv_peer(None, pr, seq_base, final_off)
                else:
                    src_prev = self.rank - 1
                    dst_next = (self.rank + 1) % W
                    need_acks = max(0, min(W - 1, n_chunks - 2))
                    for ci in range(n_chunks):
                        recv_pkt = torch.empty((M_c, in_row_bytes), dtype=torch.uint8, device=self.device)
                        self.bridge.wait_recv_peer(
                            recv_pkt, src_prev, seq_base, ci + 1,
                            d_recv_m=lc_list[ci], row_bytes=in_row_bytes,
                        )
                        unpacked_hc, unpacked_taps = self._unpack_hop_pkt(
                            recv_pkt, fp8_row_bytes, hc, H, self.in_taps,
                            d_active_m=lc_list[ci],
                        )
                        del recv_pkt
                        send_pkt = _run_prefill_chunk(ci, unpacked_hc, unpacked_taps)
                        del unpacked_hc, unpacked_taps
                        if self.rank < W - 1:
                            c_peer = dst_next if ci >= 2 else -1
                            c_delta = 2
                        else:
                            c_peer = dst_next if ci >= 2 else -1
                            c_delta = -(W - 1)
                        self.bridge.post_send_credit(
                            send_pkt, dst_next,
                            d_send_m=lc_list[ci], row_bytes=out_row_bytes,
                            credit_peer=c_peer,
                            credit_delta=c_delta,
                        )
                        del send_pkt
                    final_off = n_chunks + need_acks + 1
                    self.bridge.wait_recv_peer(None, 0, seq_base, final_off)
                    sync_peer = (1 + (self.rank % (W - 1))) if W >= 3 else -1
                    for ack_i in range(need_acks + 1):
                        self.bridge.post_send_credit(None, -1)
                        if sync_peer >= 0 and ack_i < need_acks:
                            self.bridge.wait_recv_peer(None, sync_peer, seq_base, n_chunks + 1 + ack_i)

            for step in ([] if use_async_prefill else range(n_chunks + W - 1)):
                ci_run = step - self.rank
                send_pkt: torch.Tensor | None = None
                send_dst = -1
                d_send_m: torch.Tensor | None = None
                if 0 <= ci_run < n_chunks:
                    s0, e0 = ci_run * M_c, (ci_run + 1) * M_c
                    if self.rank == 0:
                        assert self.weights.embed is not None
                        emb_c = q4_0_embedding(
                            self.weights.embed.qs, self.weights.embed.scales,
                            m.token_ids[s0:e0].to(torch.int32).contiguous(),
                            vocab_size=self.weights.embed.out_features, hidden_size=H,
                        )
                        if self.vision_state is not None:
                            _inject_vision_slice(self.vision_state, emb_c, s0, e0)
                        emb_c = torch.where((positions_i32[s0:e0] >= 0)[:, None], emb_c, 0)
                        cur_res = emb_c.unsqueeze(1).expand(M_c, hc, H).contiguous()
                        del emb_c
                    else:
                        cur_res = in_buf
                    assert cur_res is not None
                    if early_reject:
                        assert alive is not None
                        lc_c = torch.where(alive > 0, lc_list[ci_run], zero_i32).contiguous()
                        cu_q_c = torch.cat((zero_i32, lc_c), dim=0).contiguous()
                        cseq_c = torch.where(lc_c > 0, cseq_list[ci_run], zero_i32).contiguous()
                        slots_c = None if slots is None else torch.where(alive > 0, slots[s0:e0], -1).contiguous()
                    else:
                        lc_c = lc_list[ci_run]
                        cu_q_c = cu_q_list[ci_run]
                        cseq_c = cseq_list[ci_run]
                        slots_c = None if slots is None else slots[s0:e0].contiguous()
                    cos_c = None if cos is None else cos[s0:e0].contiguous()
                    sin_c = None if sin is None else sin[s0:e0].contiguous()
                    pt_c = pt_list[ci_run]
                    sr32_c = sr32_list[ci_run]
                    sr64_c = sr64_list[ci_run]
                    if self.flashinfer_attn is not None:
                        self.flashinfer_attn.plan_device(pt_c, cseq_c, cu_q_c)
                    local_tap_buf: list[torch.Tensor | None] | None = (
                        [None] * len(self.local_taps) if self.local_taps else None
                    )
                    sub_rec_c: GDNSpecRecords | None = (
                        GDNSpecRecords.allocate(
                            gdn_layer_ids, 1, M_c, cfg.gdn_conv_channels,
                            cfg.ssm_num_k_heads, cfg.ssm_num_v_heads, cfg.ssm_head_dim, self.device,
                        )
                        if (self.user_pipelined and spec_records is not None and gdn_layer_ids)
                        else None
                    )
                    for pl in self.layers:
                        if self.rank == 0 and self.disk_ple is not None and pl.w.index in cfg.ple_layers and pl.ple_key is not None:
                            if ple_emb_all is None:
                                self.disk_ple.wait_ready()
                                ple_emb_all = torch.where(
                                    (positions_i32 >= 0)[:, None], self.disk_ple.dequant_bf16(T), 0,
                                )
                            cur_res, conv_hists_c = self._apply_ple(
                                pl, cur_res, ple_emb_all[s0:e0].contiguous(),
                                sr64_c, lc_c.to(torch.int64),
                                defer_commit=defer_ple_commit,
                                hist_override=(ple_hist_cur if (defer_ple_commit and not self.user_pipelined) else None),
                                rows_override=1,
                            )
                            if defer_ple_commit and conv_hists_c is not None:
                                padded_c = conv_hists_c[0]  # [hist + M_c, hc*H]
                                ple_layer_idx_rec = pl.w.index
                                if self.user_pipelined:
                                    ple_b2_conv_hists[ci_run] = padded_c.contiguous()
                                else:
                                    if ci_run == 0:
                                        ple_padded_parts.append(padded_c)
                                    else:
                                        ple_padded_parts.append(padded_c[cfg.ple_hist_len :])
                                    ple_hist_cur = padded_c[M_c : M_c + cfg.ple_hist_len].contiguous()
                        c_ov, s_ov = verify_gdn_tmp.get(pl.w.index, (None, None))
                        use_live_row = self.user_pipelined or (ci_run == 0) or (c_ov is None)
                        cur_res = self._run_layer(
                            pl, cur_res,
                            m=m, cu_q_i32=cu_q_c,
                            state_rows_i32=(sr32_c if use_live_row else zero_row_i32),
                            kv_cache_u8=kv_cache_u8, cos=cos_c, sin=sin_c,
                            slots=slots_c, cache_seqlens=cseq_c,
                            d_active_m=lc_c, conv_out_buf=conv_out_buf, gdn_out_buf=gdn_out_buf,
                            spec_records=(sub_rec_c if self.user_pipelined else spec_records),
                            conv_state_override=c_ov,
                            ssm_state_override=s_ov,
                            spec_step_offset=(0 if self.user_pipelined else s0),
                            spec_is_first_chunk=(self.user_pipelined or ci_run == 0),
                            spec_is_last_chunk=(self.user_pipelined or ci_run == n_chunks - 1),
                            tap_out=local_tap_buf,
                            page_table_override=(pt_c if self.user_pipelined else None),
                        )
                    if sub_rec_c is not None and spec_records is not None:
                        spec_records.conv_x[:, ci_run].copy_(sub_rec_c.conv_x[:, 0])
                        spec_records.k_norm[:, ci_run].copy_(sub_rec_c.k_norm[:, 0])
                        spec_records.delta[:, ci_run].copy_(sub_rec_c.delta[:, 0])
                        spec_records.decay[:, ci_run].copy_(sub_rec_c.decay[:, 0])
                        del sub_rec_c
                    send_pkt = self._pack_hop_pkt(
                        cur_res, None if self.rank == 0 else in_taps_buf, local_tap_buf,
                        d_active_m=lc_c,
                    )
                    send_dst = (self.rank + 1) % W
                    d_send_m = lc_c
                    del cur_res, local_tap_buf
                elif overlap_sv_lm_head and self.rank == 0:
                    # Rank 0 drain bubble (idle while R1/R2 finish tail chunks):
                    # overlap lm_head + DFlash-2 ctx_kv projection on already-received chunks at zero wall-clock cost!
                    if step == n_chunks:
                        prefix_n = n_chunks - 2
                        prefix_h = torch.cat([finished_h[k] for k in range(prefix_n)], dim=0).contiguous()  # type: ignore[arg-type]
                        prefix_logits = self.project_logits(prefix_h)
                        for k in range(prefix_n):
                            lc_k = prefix_logits[k * M_c : (k + 1) * M_c]
                            if finished_live[k] is not None:
                                lc_k = torch.where(finished_live[k][:, None], lc_k, 0)
                            finished_logits[k] = lc_k
                        if ctx_chunk_fn is not None and all(finished_taps[k] is not None for k in range(prefix_n)):
                            prefix_taps = (
                                finished_taps[0]
                                if prefix_n == 1
                                else torch.cat([finished_taps[k] for k in range(prefix_n)], dim=0).contiguous()  # type: ignore[arg-type]
                            )
                            prefix_kv = ctx_chunk_fn(prefix_taps)
                            for k in range(prefix_n):
                                finished_ctx_kv[k] = prefix_kv[k * M_c : (k + 1) * M_c]
                    elif step == n_chunks + 1:
                        ci_prev = n_chunks - 2
                        h_prev = finished_h[ci_prev]
                        assert h_prev is not None
                        lg_prev = self.project_logits(h_prev, d_active_m=finished_m[ci_prev])
                        if finished_live[ci_prev] is not None:
                            lg_prev = torch.where(finished_live[ci_prev][:, None], lg_prev, 0)
                        finished_logits[ci_prev] = lg_prev
                        if ctx_chunk_fn is not None and finished_taps[ci_prev] is not None:
                            finished_ctx_kv[ci_prev] = ctx_chunk_fn(finished_taps[ci_prev])
                elif overlap_b2_lm_head and self.rank == 0 and step == n_chunks + 1:
                    # User-Pipelined B=2 Rank 0 drain bubble (step 3, while R2 finishes User 1):
                    # overlap User 0 lm_head + DFlash-2 ctx_kv projection at zero wall-clock cost!
                    h0 = finished_h[0]
                    assert h0 is not None
                    finished_logits[0] = self.project_logits(h0)
                    if ctx_chunk_fn is not None and finished_taps[0] is not None:
                        finished_ctx_kv[0] = ctx_chunk_fn(finished_taps[0])

                src_peer = (self.rank - 1) % W
                ci_recv = step - src_peer
                recv_pkt: torch.Tensor | None = None
                d_recv_m: torch.Tensor | None = None
                if 0 <= ci_recv < n_chunks:
                    recv_pkt = torch.empty((M_c, in_row_bytes), dtype=torch.uint8, device=self.device)
                    if early_reject:
                        assert alive is not None
                        d_recv_m = torch.where(alive > 0, lc_list[ci_recv], zero_i32).contiguous()
                    else:
                        d_recv_m = lc_list[ci_recv]
                else:
                    src_peer = -1

                self.bridge.pipeline_shift(
                    send_pkt, send_dst, recv_pkt, src_peer,
                    d_send_m=d_send_m, d_recv_m=d_recv_m,
                    row_bytes=out_row_bytes, recv_row_bytes=in_row_bytes,
                )
                del send_pkt
                r0_recv_hc: torch.Tensor | None = None
                if recv_pkt is not None:
                    unpacked_hc, unpacked_taps = self._unpack_hop_pkt(
                        recv_pkt, fp8_row_bytes, hc, H, self.in_taps,
                        d_active_m=d_recv_m,
                    )
                    del recv_pkt
                    if self.rank == 0:
                        if early_reject and d_recv_m is not None:
                            finished_m[ci_recv] = d_recv_m
                            finished_live[ci_recv] = (
                                torch.arange(M_c, device=self.device, dtype=torch.int32) < d_recv_m[0]
                            )
                        if return_all_hc:
                            finished_hc[ci_recv] = unpacked_hc
                        else:
                            h_c = self._hc_head_mix(unpacked_hc, d_active_m=d_recv_m)
                            if d_recv_m is not None:
                                live_c = (torch.arange(M_c, device=self.device, dtype=torch.int32) < d_recv_m[0])[:, None]
                                h_c = torch.where(live_c, h_c, 0)
                            finished_h[ci_recv] = h_c
                        r0_recv_hc = unpacked_hc
                        if tap_chunk_fn is not None and unpacked_taps is not None:
                            tap_chunk_fn(ci_recv, unpacked_taps)
                            del unpacked_taps
                        else:
                            finished_taps[ci_recv] = unpacked_taps
                    else:
                        in_buf = unpacked_hc
                        in_taps_buf = unpacked_taps

                if early_reject:
                    ci_recv_r0 = step - (W - 1)
                    if 0 <= ci_recv_r0 < n_chunks:
                        assert alive is not None and alive_send_buf is not None and alive_recv_buf is not None
                        if self.rank == 0:
                            assert verify_chunk_fn is not None and r0_recv_hc is not None
                            alive = verify_chunk_fn(ci_recv_r0, r0_recv_hc, alive)
                        if ci_recv_r0 < n_chunks - 1:
                            if self.rank == 0:
                                alive_send_buf[:1].copy_(alive)
                                self.bridge.send_recv(0, peers, alive_send_buf, None)
                            else:
                                self.bridge.send_recv(0, peers, None, alive_recv_buf)
                                alive = alive_recv_buf[:1].clone()
                del r0_recv_hc

            if self.rank != 0:
                if self.disk_ple is not None:
                    self.disk_ple.wait_ready()
                if return_aux_taps:
                    if defer_ple_commit:
                        return None, None, None, None
                    return None, None, None
                if return_all_hc or defer_ple_commit:
                    return None, None, None, None
                return None, None

            if defer_ple_commit and ple_layer_idx_rec >= 0:
                if self.user_pipelined and all(h is not None for h in ple_b2_conv_hists):
                    ple_deferred = PLEDeferredCommit(
                        layer_index=ple_layer_idx_rec,
                        prev_histories=tuple(ple_prev_histories),
                        conv_histories=tuple(h for h in ple_b2_conv_hists),  # type: ignore[arg-type]
                        state_rows=state_rows_i64,
                    )
                elif ple_padded_parts:
                    ple_deferred = PLEDeferredCommit(
                        layer_index=ple_layer_idx_rec,
                        prev_histories=tuple(ple_prev_histories),
                        conv_histories=(torch.cat(ple_padded_parts, dim=0).contiguous(),),
                        state_rows=state_rows_i64,
                    )
            del verify_gdn_tmp

            assert self.lm_head is not None
            if return_all_hc:
                assert all(c is not None for c in finished_hc)
                cat_hc = torch.cat(finished_hc, dim=0)  # type: ignore[arg-type]
                all_hc = cat_hc.reshape(T, hc * H).contiguous()
                final_h = self._hc_head_mix(cat_hc)
                h_last_overlap = None
                finished_hc.clear()
            elif stream_sample_h:
                assert sampled_h_acc is not None
                all_hc = None
                final_h = None
                h_last_overlap = None
                finished_h.clear()
            else:
                assert all(h is not None for h in finished_h)
                all_hc = None
                final_h = torch.cat([h for h in finished_h], dim=0)  # type: ignore[arg-type]
                h_last_overlap = finished_h[n_chunks - 1] if (overlap_sv_lm_head or overlap_b2_lm_head) else None
                finished_h.clear()
            if self.dflash_taps and tap_chunk_fn is None:
                if ctx_chunk_fn is not None and (overlap_sv_lm_head or overlap_b2_lm_head):
                    for k in range(n_chunks):
                        if finished_ctx_kv[k] is None:
                            assert finished_taps[k] is not None
                            finished_ctx_kv[k] = ctx_chunk_fn(finished_taps[k])
                    aux_taps = torch.cat([kv for kv in finished_ctx_kv], dim=0).contiguous()  # type: ignore[arg-type]
                else:
                    aux_taps = torch.cat([t for t in finished_taps], dim=0).contiguous()  # type: ignore[arg-type]
            else:
                aux_taps = None
            finished_taps.clear()
            finished_ctx_kv.clear()
            sampled_h = sampled_h_acc.contiguous() if stream_sample_h else final_h[m.sample_indices].contiguous()
            if overlap_sv_lm_head:
                ci_last = n_chunks - 1
                h_last = h_last_overlap
                assert h_last is not None
                lg_last = self.project_logits(h_last, d_active_m=finished_m[ci_last])
                if finished_live[ci_last] is not None:
                    lg_last = torch.where(finished_live[ci_last][:, None], lg_last, 0)
                finished_logits[ci_last] = lg_last
                logits = torch.cat([lg for lg in finished_logits], dim=0)[m.sample_indices].contiguous()  # type: ignore[arg-type]
                finished_logits.clear()
            elif overlap_b2_lm_head:
                ci_last = n_chunks - 1
                h_last = h_last_overlap
                assert h_last is not None
                finished_logits[ci_last] = self.project_logits(h_last)
                logits = torch.cat([lg for lg in finished_logits], dim=0)[m.sample_indices].contiguous()  # type: ignore[arg-type]
                finished_logits.clear()
            else:
                logits = None if (verify_chunk_fn is not None and verify_produces_logits) else self.project_logits(sampled_h)
            if logits is not None and early_reject and all(f is not None for f in finished_live):
                row_live = torch.cat([f for f in finished_live], dim=0)[m.sample_indices]  # type: ignore[arg-type]
                logits = logits.clone()
                logits[:, 0] = torch.where(row_live, logits[:, 0], torch.full_like(logits[:, 0], 20.0))
            if return_aux_taps:
                if defer_ple_commit:
                    return sampled_h, logits, aux_taps, ple_deferred
                return sampled_h, logits, aux_taps
            if return_all_hc or defer_ple_commit:
                return sampled_h, logits, all_hc, ple_deferred
            return sampled_h, logits

        # ---- STAGE 0: Embed + Rank 0 layers ----
        res_hc: torch.Tensor | None = None
        upstream_taps: torch.Tensor | None = None
        local_tap_buf: list[torch.Tensor | None] | None = (
            [None] * len(self.local_taps) if self.local_taps else None
        )
        if self.rank == 0:
            assert self.weights.embed is not None
            emb = q4_0_embedding(
                self.weights.embed.qs, self.weights.embed.scales,
                m.token_ids.to(torch.int32),
                vocab_size=self.weights.embed.out_features, hidden_size=H,
            )
            if self.vision_state is not None:
                _inject_vision_slice(self.vision_state, emb, 0, T)
            emb = torch.where((positions_i32 >= 0)[:, None], emb, 0)
            res_hc = emb.unsqueeze(1).expand(T, hc, H).contiguous()
            for pl in self.layers:
                if self.disk_ple is not None and pl.w.index in cfg.ple_layers and pl.ple_key is not None:
                    self.disk_ple.wait_ready()
                    ple_emb = self.disk_ple.dequant_bf16(T)
                    ple_emb = torch.where((positions_i32 >= 0)[:, None], ple_emb, 0)
                    res_hc, conv_hists = self._apply_ple(
                        pl, res_hc, ple_emb, state_rows_i64, lengths_i64, defer_commit=defer_ple_commit,
                    )
                    if defer_ple_commit and conv_hists is not None:
                        ple_deferred = PLEDeferredCommit(
                            layer_index=pl.w.index,
                            prev_histories=tuple(ple_prev_histories),
                            conv_histories=conv_hists,
                            state_rows=state_rows_i64,
                        )
                res_hc = self._run_layer(
                    pl, res_hc,
                    m=m, cu_q_i32=cu_q_i32, state_rows_i32=state_rows_i32,
                    kv_cache_u8=kv_cache_u8, cos=cos, sin=sin,
                    slots=slots, cache_seqlens=cache_seqlens,
                    d_active_m=d_active_m, conv_out_buf=conv_out_buf, gdn_out_buf=gdn_out_buf,
                    spec_records=spec_records,
                    tap_out=local_tap_buf,
                )

        # ---- PIPELINE HOPS across ranks 0 -> 1 -> ... -> last_rank (2x compressed FP8 E4M3 + optional DFlash taps!) ----
        for src in range(self.world_size - 1):
            dst = src + 1
            assert self.bridge is not None
            hop_rb = fp8_row_bytes + self._tap_fp8_bytes(self.rank_out_taps[src], H)
            send_pkt = self._pack_hop_pkt(res_hc, upstream_taps, local_tap_buf) if self.rank == src else None
            recv_pkt = torch.empty((T, hop_rb), dtype=torch.uint8, device=self.device) if self.rank == dst else None
            self.bridge.send_recv(src, dst, send_pkt, recv_pkt, d_active_m=d_active_m, row_bytes=hop_rb)
            del send_pkt
            if self.rank == dst:
                assert recv_pkt is not None
                res_hc, upstream_taps = self._unpack_hop_pkt(recv_pkt, fp8_row_bytes, hc, H, self.in_taps)
                del recv_pkt
                for pl in self.layers:
                    res_hc = self._run_layer(
                        pl, res_hc,
                        m=m, cu_q_i32=cu_q_i32, state_rows_i32=state_rows_i32,
                        kv_cache_u8=kv_cache_u8, cos=cos, sin=sin,
                        slots=slots, cache_seqlens=cache_seqlens,
                        d_active_m=d_active_m, conv_out_buf=conv_out_buf, gdn_out_buf=gdn_out_buf,
                        spec_records=spec_records,
                        tap_out=local_tap_buf,
                    )

        # ---- RETURN HOP TO RANK 0 ----
        last_rank = self.world_size - 1
        final_h: torch.Tensor | None = None
        all_hc: torch.Tensor | None = None
        aux_taps: torch.Tensor | None = None

        if self.weights.head_on_rank0:
            if self.world_size > 1:
                assert self.bridge is not None
                hop_rb = fp8_row_bytes + self._tap_fp8_bytes(self.rank_out_taps[last_rank], H)
                send_pkt = self._pack_hop_pkt(res_hc, upstream_taps, local_tap_buf) if self.rank == last_rank else None
                recv_pkt = torch.empty((T, hop_rb), dtype=torch.uint8, device=self.device) if self.rank == 0 else None
                self.bridge.send_recv(last_rank, 0, send_pkt, recv_pkt, d_active_m=d_active_m, row_bytes=hop_rb)
                del send_pkt
                if self.rank == 0:
                    assert recv_pkt is not None
                    res_hc, aux_taps = self._unpack_hop_pkt(recv_pkt, fp8_row_bytes, hc, H, self.in_taps)
                    all_hc = res_hc.reshape(T, hc * H)
                    del recv_pkt
            else:
                assert res_hc is not None
                all_hc = res_hc.reshape(T, hc * H).contiguous()
                if local_tap_buf:
                    aux_taps = torch.cat([t for t in local_tap_buf], dim=1).contiguous()  # type: ignore[arg-type]

            if self.rank == 0:
                assert res_hc is not None
                final_h = self._hc_head_mix(res_hc)
        else:
            if self.rank == last_rank:
                assert res_hc is not None
                final_h = self._hc_head_mix(res_hc)
                if self.world_size == 1:
                    all_hc = res_hc.reshape(T, hc * H).contiguous()
                del res_hc

            if self.world_size > 1:
                assert self.bridge is not None
                send_h = final_h.contiguous() if self.rank == last_rank else None
                recv_h = torch.empty((T, H), dtype=torch.bfloat16, device=self.device) if self.rank == 0 else None
                self.bridge.send_recv(last_rank, 0, send_h, recv_h, d_active_m=d_active_m, row_bytes=H * 2)
                del send_h
                if self.rank == 0:
                    final_h = recv_h

        if self.rank != 0:
            if self.disk_ple is not None:
                self.disk_ple.wait_ready()
            if return_aux_taps:
                if defer_ple_commit:
                    return None, None, None, None
                return None, None, None
            if return_all_hc or defer_ple_commit:
                return None, None, None, None
            return None, None

        assert final_h is not None and self.lm_head is not None
        sampled_h = final_h[m.sample_indices].contiguous()
        logits = self.project_logits(sampled_h)
        if return_aux_taps:
            if defer_ple_commit:
                return sampled_h, logits, aux_taps, ple_deferred
            return sampled_h, logits, aux_taps
        if return_all_hc or defer_ple_commit:
            return sampled_h, logits, all_hc, ple_deferred
        return sampled_h, logits

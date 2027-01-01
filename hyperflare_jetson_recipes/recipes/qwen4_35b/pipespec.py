# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Production Continuous w=1 PipeSpec CUDA-graph ops for Qwen4-35B-A3B PP=2/3/4 on Jetson SM87.

Architecture:
  - Uses a single `speculative1x1` graph per rank driven by Helios `PipeSpecController`
    via a 128-byte MappedHost `pipe_ctrl` mailbox (`[16]` int64) and a 32-byte MappedHost
    `pipe_outcome` reply (`[4]` int64) on Rank 0.
  - Each rank keeps `world_size + 1` state ring slots + 1 dummy scratch row inside
    `ShardedQwen4Pool` (reusing `pool.backing` for GDN + PLE with O(1) zero-temp row copies).
  - Rank 0 splits its pipeline hop into `bridge.post_send` (non-blocking) -> overlapped
    `blk.40` MTP absorb + 1-step draft (`PreparedDraftDistribution`) in R0's free slack ->
    `bridge.wait_recv` -> `hc_head_mix` + `lm_head` + exact Flare `PreparedSpeculativeDistributions`
    + `PreparedStochasticVerification` (works for both greedy T=0 and stochastic T>0!) +
    `PreparedSpeculativeCommit(width=1)`.
  - After every commit tick, all ranks sync `pool.backing[commit_ring_row] -> pool.backing[req_state_row]`
    so `pool[req_state_row]` is always 100% consistent with `req.consumed_tokens` for snapshots,
    preemption, stop sequences, or immediate flush on speculative miss.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from ignition.components.sampling import RUNNING
from ignition.components.state import StateStorage, gather_rows, save_hidden
from ignition.preparation.persistent import persistent_copy

from hyperflare_jetson_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_jetson_recipes.components.fa2_sm87 import (
    FA2SM87PagedAttention,
    FA2SM87Workspace,
    op_fused_qk_norm_rope_kv_write_packed_k4v8,
)
from hyperflare_jetson_recipes.components.gated_delta_sm87 import gdn_forward
from hyperflare_jetson_recipes.components.inkling2_sm87 import bf16_linear
from hyperflare_jetson_recipes.components.nvfp4_moe import (
    NVFP4Workspace,
    qwen4_gdn_norm_sigmoid_bf16,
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
)
from hyperflare_jetson_recipes.components.roce_sm87 import SM87PPBridge, copy_state_row_cond
from hyperflare_jetson_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeAcceptance,
    SpeculativeRngState,
)

from .config import PAGE_TOKENS, Qwen4Config, rotary_axes
from .decoder import _PreparedQwen4Layer, _rms_norm_grouped
from .disk_ple import DiskPLEState
from .mtp import PreparedQwen4MTP
from .pool import ShardedQwen4Pool, kv_layer_slots, rank_attn_layers
from .weights import Qwen4Weights

PIPE_CTRL_LEN = 16
PIPE_OUTCOME_LEN = 4
PIPE_DRAFT_SLOTS = 4


@dataclass
class PipeSpecState:
    """Per-rank persistent buffers & MappedHost mailboxes for Continuous w=1 PipeSpec."""

    rank: int
    world_size: int
    ring_slots: int               # world_size + 1
    scratch_slot: int             # world_size + 1 (throwaway row in ring_backing)
    ring_backing: torch.Tensor    # [world_size + 2, row_bytes] uint8 (standalone, immune to state_pool VMM resize!)
    ring_storage: StateStorage    # StateStorage view over ring_backing using pool.layout
    ctrl_owner: object
    ctrl: torch.Tensor            # [16] int64 (MappedHost on ALL ranks)
    outcome_owner: object
    outcome: torch.Tensor         # [4] int64 (MappedHost on ALL ranks for wire manifest digest equality!)
    rx_fp8: torch.Tensor          # [1, fp8_row_bytes] uint8 (persistent stage input on peers)
    # Rank 0 persistent MTP chain + draft ring buffers
    chain_hc: torch.Tensor | None       # [1, hc*H] bf16
    abs_tok: torch.Tensor | None        # [1] int64
    abs_hc: torch.Tensor | None         # [1, hc*H] bf16
    abs_pos: torch.Tensor | None        # [1] int64
    draft_toks: torch.Tensor | None     # [4] int64
    draft_probs: torch.Tensor | None    # [4, V] float32
    draft_valid: torch.Tensor | None    # [4] bool

    @classmethod
    def allocate(
        cls,
        cfg: Qwen4Config,
        pool: ShardedQwen4Pool,
        *,
        rank: int,
        world_size: int,
        device: torch.device,
        host_allocator=None,
    ) -> PipeSpecState:
        ring_slots = world_size + 1
        scratch_slot = ring_slots
        total_ring_rows = ring_slots + 1
        fp8_row_bytes = cfg.hc_count * cfg.hidden + cfg.hc_count * 4
        hc_width = cfg.hc_count * cfg.hidden

        ring_backing = torch.zeros((total_ring_rows, pool.layout.row_bytes), dtype=torch.uint8, device=device)
        ring_cap = torch.tensor([total_ring_rows, 0], dtype=torch.int64, device=device)
        ring_storage = StateStorage(ring_backing, pool.layout, ring_cap)

        if host_allocator is not None:
            ctrl_owner = host_allocator("pipe_ctrl", (PIPE_CTRL_LEN,), torch.int64)
            ctrl_owner.host_view.zero_()
            ctrl = ctrl_owner.device_view
            outcome_owner = host_allocator("pipe_outcome", (PIPE_OUTCOME_LEN,), torch.int64)
            outcome_owner.host_view.zero_()
            outcome = outcome_owner.device_view
        else:
            ctrl_owner = torch.zeros((PIPE_CTRL_LEN,), dtype=torch.int64, device=device)
            ctrl = ctrl_owner
            outcome_owner = torch.zeros((PIPE_OUTCOME_LEN,), dtype=torch.int64, device=device)
            outcome = outcome_owner

        rx_fp8 = torch.zeros((1, fp8_row_bytes), dtype=torch.uint8, device=device)

        chain_hc = abs_tok = abs_hc = abs_pos = None
        draft_toks = draft_probs = draft_valid = None
        if rank == 0:
            chain_hc = torch.zeros((1, hc_width), dtype=torch.bfloat16, device=device)
            abs_tok = torch.zeros((1,), dtype=torch.int64, device=device)
            abs_hc = torch.zeros((1, hc_width), dtype=torch.bfloat16, device=device)
            abs_pos = torch.full((1,), -1, dtype=torch.int64, device=device)
            draft_toks = torch.zeros((PIPE_DRAFT_SLOTS,), dtype=torch.int64, device=device)
            draft_probs = torch.zeros((PIPE_DRAFT_SLOTS, cfg.vocab_size), dtype=torch.float32, device=device)
            draft_valid = torch.zeros((PIPE_DRAFT_SLOTS,), dtype=torch.bool, device=device)

        return cls(
            rank=rank,
            world_size=world_size,
            ring_slots=ring_slots,
            scratch_slot=scratch_slot,
            ring_backing=ring_backing,
            ring_storage=ring_storage,
            ctrl_owner=ctrl_owner,
            ctrl=ctrl,
            outcome_owner=outcome_owner,
            outcome=outcome,
            rx_fp8=rx_fp8,
            chain_hc=chain_hc,
            abs_tok=abs_tok,
            abs_hc=abs_hc,
            abs_pos=abs_pos,
            draft_toks=draft_toks,
            draft_probs=draft_probs,
            draft_valid=draft_valid,
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            "pipe_ctrl": self.ctrl,
            "pipe_outcome": self.outcome,
        }

    def scratch_tensors(self) -> list[torch.Tensor]:
        out = [self.ring_backing, self.rx_fp8]
        for t in (self.chain_hc, self.abs_tok, self.abs_hc, self.abs_pos,
                  self.draft_toks, self.draft_probs, self.draft_valid):
            if t is not None:
                out.append(t)
        return out


class _SingleStageRunner:
    """Runs this rank's local Qwen4 layers for a single w=1 token into an FP8-packed output."""

    def __init__(
        self,
        weights: Qwen4Weights,
        pool: ShardedQwen4Pool,
        ring_storage: StateStorage,
        *,
        max_pages: int,
        q4_ws: PTQ1Workspace,
        nv_ws: NVFP4Workspace,
        fi_ws: FA2SM87Workspace,
        device: torch.device,
        disk_ple: DiskPLEState | None = None,
        sequence: torch.Tensor | None = None,
    ):
        self.weights = weights
        self.config: Qwen4Config = weights.config
        self.pool = pool
        self.ring_storage = ring_storage
        self.rank = weights.rank
        self.world_size = weights.world_size
        self.device = device
        self.disk_ple = disk_ple
        self.sequence = sequence

        cfg = self.config
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.rope_dim, 2, dtype=torch.float32) / cfg.rope_dim))
        self.inv_freq = persistent_copy(inv_freq.to(device))
        self.rotary_axes = persistent_copy(rotary_axes(cfg.rotary_sections, cfg.rope_dim // 2).to(device))

        local_attn = rank_attn_layers(cfg, self.rank, self.world_size, mtp=True)
        self.num_local_attn = kv_layer_slots(cfg, world_size=self.world_size, mtp=pool.mtp) if len(local_attn) > 0 else 0
        attn_slot = {il: idx for idx, il in enumerate(local_attn)}

        self.fa2 = (
            FA2SM87PagedAttention(
                num_qo_heads=cfg.num_heads,
                num_kv_heads=cfg.num_kv_heads,
                head_dim_qk=cfg.head_dim,
                head_dim_vo=cfg.head_dim,
                page_size=PAGE_TOKENS,
                max_tokens=1,
                batch_size=1,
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
        self.lm_head = (
            Q4Linear(
                weights.lm_head.qs, weights.lm_head.scales,
                weights.lm_head.out_features, weights.lm_head.in_features,
                workspace=q4_ws, use_hmma_prefill=True,
            )
            if weights.lm_head is not None
            else None
        )

    def _hc_mix(
        self,
        res_hc: torch.Tensor,
        w_norm: torch.Tensor,
        down_inj: Q4Linear,
        up: Q4Linear,
        *,
        live_count: torch.Tensor | None = None,
    ):
        cfg = self.config
        xn_flat = qwen4_hc_norm_bf16(res_hc, w_norm, cfg.rms_norm_eps)
        lo_inj = down_inj(xn_flat, d_active_m=live_count)
        lo, inject = qwen4_hc_silu_split_bf16(lo_inj, cfg.hc_low_rank, cfg.hc_count)
        gate = up(lo, d_active_m=live_count)
        mixed = qwen4_hc_post_mix_bf16(xn_flat, gate, cfg.hc_count)
        return mixed, inject

    def hc_head_mix(self, res_hc: torch.Tensor) -> torch.Tensor:
        w = self.weights
        cfg = self.config
        assert w.hc_head_norm is not None and w.hc_head_down is not None and w.hc_head_up is not None
        xn_flat = qwen4_hc_norm_bf16(res_hc, w.hc_head_norm, cfg.rms_norm_eps)
        lo = torch.nn.functional.silu(bf16_linear(xn_flat, w.hc_head_down) * (1.0 / float(cfg.hc_count)))
        gate = bf16_linear(lo, w.hc_head_up)
        return qwen4_hc_post_mix_bf16(xn_flat, gate, cfg.hc_count)

    def _apply_ple_w1(
        self,
        pl: _PreparedQwen4Layer,
        res_hc: torch.Tensor,
        emb_bf16: torch.Tensor,
        out_row_1d: torch.Tensor,  # [1] int64
        pos_valid: torch.Tensor,   # [1] bool
    ) -> torch.Tensor:
        cfg = self.config
        lw = pl.w
        assert pl.ple_key is not None and lw.ple_value is not None
        assert lw.ple_norm_key is not None and lw.ple_norm_query is not None
        assert lw.ple_norm_conv is not None and lw.ple_conv1d is not None
        hc, H = cfg.hc_count, cfg.hidden

        key = _rms_norm_grouped(pl.ple_key(emb_bf16, d_active_m=pos_valid.to(torch.int32).contiguous()).reshape(1, hc, H), lw.ple_norm_key, cfg.rms_norm_eps)
        query = _rms_norm_grouped(res_hc, lw.ple_norm_query, cfg.rms_norm_eps)
        s = (key.float() * query.float()).sum(dim=-1, keepdim=True) * (1.0 / math.sqrt(float(H)))
        mag = torch.sqrt(s.abs().clamp(min=1e-6))
        gate = torch.sigmoid(torch.sign(s) * mag)
        val = bf16_linear(emb_bf16, lw.ple_value)
        gated = (val.float().unsqueeze(1) * gate).to(res_hc.dtype)
        normalized = _rms_norm_grouped(gated, lw.ple_norm_conv, cfg.rms_norm_eps).reshape(1, hc * H)

        ple_conv_state = self.ring_storage.region(f"layer{lw.index}.ple_conv")  # [S, 9, hc*H]
        w_conv = lw.ple_conv1d
        dil = cfg.ple_ngram_size
        hist = cfg.ple_hist_len

        hist_cur = ple_conv_state.index_select(0, out_row_1d).squeeze(0)  # [9, hc*H]
        padded = torch.cat((hist_cur, normalized), dim=0)  # [10, hc*H]
        conv_acc = padded[0:1].float() * w_conv[:, 0]
        for k in range(1, cfg.ple_conv_kernel):
            off = k * dil
            conv_acc = conv_acc + padded[off : off + 1].float() * w_conv[:, k]
        conv_out = torch.nn.functional.silu(conv_acc).to(res_hc.dtype).reshape(1, hc, H)

        new_hist = torch.where(pos_valid.view(1, 1), padded[1 : 1 + hist], hist_cur)
        ple_conv_state.index_copy_(0, out_row_1d, new_hist.unsqueeze(0))
        return res_hc + gated + conv_out

    def run_stage(
        self,
        *,
        tok_id_i64: torch.Tensor | None,   # [1] int64 on Rank 0
        rx_fp8_u8: torch.Tensor | None,    # [1, fp8_row_bytes] uint8 on Peers
        wave_pos_i64: torch.Tensor,        # [1] int64 (<0 if idle/dummy)
        page_table: torch.Tensor,          # [1, max_blocks] int32
        out_row_i64: torch.Tensor,         # [1] int64 (pool row already copied from in_row)
    ) -> torch.Tensor:
        """Run all owned layers for 1 token and return FP8-packed [1, fp8_row_bytes] uint8."""
        cfg = self.config
        H, hc = cfg.hidden, cfg.hc_count
        dev = self.device

        kv_cache_u8 = self.pool.page_tensor("trunk_kv") if self.num_local_attn > 0 else None
        cols = (wave_pos_i64.clamp_min(0) // PAGE_TOKENS).clamp(max=page_table.shape[1] - 1)
        tok_pages = page_table[0, cols]
        pos_valid = (wave_pos_i64 >= 0) & (tok_pages >= 0)
        active_i32 = pos_valid.to(torch.int32).contiguous()
        out_row_i32 = out_row_i64.to(torch.int32).contiguous()
        cu_q_i32 = torch.cat((
            torch.zeros((1,), dtype=torch.int32, device=dev),
            active_i32,
        )).contiguous()
        cseq_i32 = torch.where(pos_valid, (wave_pos_i64 + 1).to(torch.int32), 0).contiguous()
        page_table_safe = torch.where(page_table >= 0, page_table, 0).contiguous()

        # Publish PLE row IDs BEFORE Layer 0 so Helios Engram overlaps with Layer 0!
        if self.disk_ple is not None:
            assert self.sequence is not None
            if self.rank == 0:
                assert tok_id_i64 is not None
                ple_layer = cfg.ple_layers[0]
                ple_prev_all = self.ring_storage.region(f"layer{ple_layer}.ple_prev")
                prev_cur = ple_prev_all.index_select(0, out_row_i64).squeeze(0)
                ple_pos_i32 = torch.where(pos_valid, wave_pos_i64, -1).to(torch.int32)
                ple_rows, ext_p1 = self.disk_ple.compute_row_ids_with_history(
                    tok_id_i64, ple_pos_i32, prev_cur,
                )
                new_prev = torch.where(pos_valid, ext_p1[1:3], prev_cur)
                ple_prev_all.index_copy_(0, out_row_i64, new_prev.unsqueeze(0))
                self.disk_ple.publish_rows(ple_rows, sequence=self.sequence)
            else:
                self.disk_ple.publish_noop(sequence=self.sequence)

        if self.rank == 0:
            assert self.weights.embed is not None and tok_id_i64 is not None
            emb = q4_0_embedding(
                self.weights.embed.qs, self.weights.embed.scales,
                tok_id_i64.to(torch.int32),
                vocab_size=self.weights.embed.out_features, hidden_size=H,
            )
            emb = torch.where(pos_valid[:, None], emb, 0)
            res_hc = emb.unsqueeze(1).expand(1, hc, H).contiguous()
        else:
            assert rx_fp8_u8 is not None
            res_hc = qwen4_hc_unpack_fp8(rx_fp8_u8, hc, H)

        cos = sin = slots = None
        if self.fa2 is not None:
            freqs = wave_pos_i64.clamp_min(0).float()[:, None] * self.inv_freq[None, :]
            cos = freqs.cos().contiguous()
            sin = freqs.sin().contiguous()
            slots = torch.where(
                pos_valid,
                tok_pages.clamp_min(0).long() * PAGE_TOKENS + wave_pos_i64.clamp_min(0).remainder(PAGE_TOKENS),
                -1,
            )
            self.fa2.plan_device(page_table_safe, cseq_i32, cu_q_i32)

        conv_out_buf = torch.empty((1, cfg.gdn_conv_channels), dtype=torch.bfloat16, device=dev)
        gdn_out_buf = torch.empty((1, cfg.ssm_num_v_heads, cfg.ssm_head_dim), dtype=torch.bfloat16, device=dev)

        for pl in self.layers:
            lw = pl.w
            if self.rank == 0 and self.disk_ple is not None and lw.index in cfg.ple_layers and pl.ple_key is not None:
                self.disk_ple.wait_ready()
                ple_emb = torch.where(pos_valid[:, None], self.disk_ple.dequant_bf16(1), 0)
                res_hc = self._apply_ple_w1(pl, res_hc, ple_emb, out_row_i64, pos_valid)

            cur, attn_inj = self._hc_mix(
                res_hc, lw.hc_attn_norm, pl.hc_attn_down_inject, pl.hc_attn_up, live_count=active_i32,
            )
            if pl.kind == "linear_attention":
                assert pl.wqkv_z is not None and pl.ssm_out is not None
                qkvz = pl.wqkv_z(cur, d_active_m=active_i32)
                conv_ch = cfg.gdn_conv_channels
                qkv_mixed = qkvz[:, :conv_ch].contiguous()
                z = qkvz[:, conv_ch:].contiguous()
                ba = bf16_linear(cur, lw.ssm_beta_alpha)
                nv = cfg.ssm_num_v_heads
                beta = ba[:, :nv].contiguous()
                alpha = ba[:, nv:].contiguous()
                conv_state = self.ring_storage.region(f"layer{lw.index}.convolution")
                ssm_state = self.ring_storage.region(f"layer{lw.index}.recurrent")
                raw_out = gdn_forward(
                    qkv_mixed, z, alpha, beta,
                    lw.ssm_conv1d, lw.ssm_dt_bias, lw.ssm_a, lw.ssm_norm,
                    conv_state, ssm_state,
                    cu_q_i32, out_row_i32,
                    conv_out_buf, gdn_out_buf,
                    num_k_heads=cfg.ssm_num_k_heads,
                    num_v_heads=nv,
                    head_k_dim=cfg.ssm_head_dim,
                    head_v_dim=cfg.ssm_head_dim,
                    eps=cfg.rms_norm_eps,
                    permute_grouped=False,
                    spec_records=None,
                    layer_index=lw.index,
                    return_raw_gdn_out=True,
                )
                gated = qwen4_gdn_norm_sigmoid_bf16(raw_out, z, lw.ssm_norm, cfg.rms_norm_eps)
                attn_out = pl.ssm_out(gated, d_active_m=active_i32)
            else:
                assert pl.wqkv_gate is not None and pl.attn_out is not None
                assert self.fa2 is not None and kv_cache_u8 is not None
                qkv_all = pl.wqkv_gate(cur, d_active_m=active_i32)
                q_out = torch.empty((1, cfg.num_heads, cfg.head_dim), dtype=torch.bfloat16, device=dev)
                gate_out = torch.empty((1, cfg.num_heads * cfg.head_dim), dtype=torch.bfloat16, device=dev)
                op_fused_qk_norm_rope_kv_write_packed_k4v8(
                    qkv_all, lw.attn_q_norm, lw.attn_k_norm, cos, sin, slots,
                    q_out, gate_out, kv_cache_u8,
                    pl.local_attn_idx, self.num_local_attn,
                    PAGE_TOKENS, cfg.num_heads, cfg.num_kv_heads, cfg.rms_norm_eps, False,
                )
                attn_out_buf = torch.empty((1, cfg.num_heads, cfg.head_dim), dtype=torch.bfloat16, device=dev)
                attended = self.fa2.run_packed(
                    q_out, kv_cache_u8, pl.local_attn_idx, self.num_local_attn,
                    page_table_safe, cseq_i32, cu_q_i32, attn_out_buf, already_planned=True,
                )
                attn_gated = torch.empty((1, cfg.num_heads * cfg.head_dim), dtype=torch.bfloat16, device=dev)
                op_fused_attn_sigmoid_gate_bf16(attended, gate_out, attn_gated)
                attn_out = pl.attn_out(attn_gated, d_active_m=active_i32)

            res_hc = qwen4_hc_combine_bf16(res_hc, attn_out, attn_inj)

            cur, ffn_inj = self._hc_mix(
                res_hc, lw.hc_ffn_norm, pl.hc_ffn_down_inject, pl.hc_ffn_up, live_count=active_i32,
            )
            router_logits = bf16_linear(cur, lw.router_w)
            topk_w, topk_ids = qwen4_router_topk8_f32(router_logits)
            moe_out = pl.moe(cur, topk_ids, topk_w, d_active_m=active_i32)
            sh_inter = qwen4_swiglu_bf16(pl.sh_gate_up(cur, d_active_m=active_i32))
            sh_out = pl.sh_down(sh_inter, d_active_m=active_i32)
            ffn_out = qwen4_sh_gate_add_bf16(cur, lw.sh_gate_inp, sh_out, moe_out)
            res_hc = qwen4_hc_combine_bf16(res_hc, ffn_out, ffn_inj)

        if self.rank != 0 and self.disk_ple is not None:
            self.disk_ple.wait_ready()
        return qwen4_hc_pack_fp8(res_hc)


class PreparedQwen4PipeSpecTick:
    """Rank-0 Continuous w=1 PipeSpec tick graph (`speculative1x1`)."""

    def __init__(
        self,
        weights: Qwen4Weights,
        pool: ShardedQwen4Pool,
        bridge: SM87PPBridge,
        pipe: PipeSpecState,
        requests,
        inputs,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        max_pages: int,
        q4_ws: PTQ1Workspace,
        nv_ws: NVFP4Workspace,
        fi_ws: FA2SM87Workspace,
        rng: SpeculativeRngState,
        draft_generation: torch.Tensor,
        draft_offset: torch.Tensor,
        device: torch.device,
        session,
        disk_ple: DiskPLEState | None = None,
    ):
        assert weights.rank == 0 and weights.mtp is not None
        self.weights = weights
        self.config: Qwen4Config = weights.config
        self.pool = pool
        self.bridge = bridge
        self.pipe = pipe
        self.requests = requests
        self.inputs = inputs
        self.rng = rng
        self.draft_generation = draft_generation
        self.draft_offset = draft_offset
        self.device = device
        self.fp8_row_bytes = self.config.hc_count * self.config.hidden + self.config.hc_count * 4

        self.stage = _SingleStageRunner(
            weights, pool, pipe.ring_storage, max_pages=max_pages,
            q4_ws=q4_ws, nv_ws=nv_ws, fi_ws=fi_ws, device=device,
            disk_ple=disk_ple, sequence=sequence,
        )
        self.draft = PreparedQwen4MTP(
            weights, pool, tokens=1, rows=1, max_pages=max_pages,
            q4_ws=q4_ws, nv_ws=nv_ws, fi_ws=fi_ws, device=device, cache_only=False,
        )
        self.absorb = PreparedQwen4MTP(
            weights, pool, tokens=1, rows=1, max_pages=max_pages,
            q4_ws=q4_ws, nv_ws=nv_ws, fi_ws=fi_ws, device=device, cache_only=True,
        )

        cfg = self.config
        self.sampling_layouts = {
            "proposal": PreparedDraftDistribution.scratch_layout(1, 1, cfg.vocab_size),
            "target": PreparedSpeculativeDistributions.scratch_layout(1, 1, cfg.vocab_size),
            "verify": PreparedStochasticVerification.scratch_layout(1, 2, cfg.vocab_size),
        }
        scratch = self._sampling_scratch(device)
        args = (requests, inputs.row_slot_ids[:1], inputs.row_generations[:1], inputs.live_rows)

        # Proposal sampler for blk.40 1-step draft
        draft_logits_ex = torch.zeros((1, 1, cfg.vocab_size), dtype=torch.bfloat16, device=device)
        drafts_ex = torch.zeros((1, 1), dtype=torch.int64, device=device)
        seed_ex = torch.zeros((1,), dtype=torch.int64, device=device)
        off_ex = torch.zeros((1,), dtype=torch.int64, device=device)
        samp_ex = torch.zeros((1,), dtype=torch.int64, device=device)
        self.proposal = PreparedDraftDistribution(
            draft_logits_ex, *args, drafts_ex, prefix_offset=0,
            seed=seed_ex, offset=off_ex, sampled=samp_ex,
            workspace=scratch["proposal"],
        )
        self.proposal.prepare()

        # Target distribution (width=1: computes ONLY q_0!) + verification (width=2: verifies 1 in-flight draft against q_0!)
        target_logits_ex = torch.zeros((1, 1, cfg.vocab_size), dtype=torch.bfloat16, device=device)
        self.target_dist = PreparedSpeculativeDistributions(
            target_logits_ex, *args, drafts_ex, workspace=scratch["target"],
        )
        self.target_dist.prepare()

        probs_ex = torch.zeros((1, 1, cfg.vocab_size), dtype=torch.float32, device=device)
        valid_ex = torch.zeros((1, 1), dtype=torch.bool, device=device)
        target_probs2_ex = torch.zeros((1, 2, cfg.vocab_size), dtype=torch.float32, device=device)
        target_valid2_ex = torch.zeros((1, 2), dtype=torch.bool, device=device)
        limits2_ex = torch.full((1,), 2, dtype=torch.int32, device=device)
        self.verify = PreparedStochasticVerification(
            probs_ex, drafts_ex, target_probs2_ex, *args,
            rng=rng, draft_valid=valid_ex, target_valid=target_valid2_ex,
            token_limits=limits2_ex, workspace=scratch["verify"],
        )
        self.verify.prepare()

        # 1-token commit (width=1, dynamic_inputs=True so live_rows=0 on fill ticks is a 100% no-op!)
        acc1_ex = SpeculativeAcceptance.allocate(1, 1, device)
        cands1_ex = torch.zeros((1, 1), dtype=torch.int64, device=device)
        logits1_ex = torch.zeros((1, 1, cfg.vocab_size), dtype=torch.bfloat16, device=device)
        self.commit = PreparedSpeculativeCommit(
            requests, acc1_ex, cands1_ex,
            inputs.row_slot_ids[:1], inputs.row_generations[:1], inputs.live_rows,
            completion, frame, sequence,
            logits=logits1_ex, rng=rng, token_limits=inputs.query_lengths[:1],
            draft_context_lag=1,
        )
        self.commit.prepare()

        self.proposal.functional(session=session)
        self.target_dist.functional(session=session)
        self.verify.functional(session=session)
        self.commit.functional(session=session, dynamic_inputs=True)

    def _sampling_scratch(self, device: torch.device):
        return {
            role: {
                name: torch.empty(shape, dtype=dtype, device=device)
                for name, (shape, dtype) in self.sampling_layouts[role].items()
            }
            for role in self.sampling_layouts
        }

    def __call__(self):
        cfg = self.config
        dev = self.device
        inp, req, pipe = self.inputs, self.requests, self.pipe
        ctrl = pipe.ctrl  # [16] int64 (MappedHost)
        hc, H = cfg.hc_count, cfg.hidden

        slot_i64 = inp.row_slot_ids[:1].long()
        safe = slot_i64.clamp(0, req.capacity - 1)
        gen = inp.row_generations[:1]
        req_state_row = inp.request_state_rows[safe, 0].long()
        page_table = inp.page_tables[safe]
        draft_pt = inp.draft_page_tables[safe]

        # Decode pipe_ctrl words (gated by live_rows > 0 so zero-initialized warmup is a safe no-op!)
        live_ok = inp.live_rows[:1] > 0
        r0_run = (ctrl[0:1] > 0) & live_ok
        wave_pos = torch.where(r0_run, ctrl[1:2], -1)   # [1] int64 (<0 if idle)
        in_ring_row = torch.where(r0_run, ctrl[2:3], -1)
        out_ring_row = torch.where(r0_run, ctrl[3:4], pipe.scratch_slot).clamp(0, pipe.scratch_slot)
        do_send_i32 = torch.where(live_ok, ctrl[4:5], 0).to(torch.int32).contiguous()
        do_recv_i32 = torch.where(live_ok, ctrl[5:6], 0).to(torch.int32).contiguous()
        commit_ring_row = torch.where(live_ok, ctrl[6:7], -1)
        use_pending = (ctrl[7:8] > 0) & live_ok
        do_draft = (ctrl[8:9] > 0) & live_ok
        do_absorb = (ctrl[9:10] > 0) & live_ok
        do_verify = (ctrl[10:11] > 0) & live_ok
        has_next_wave = (ctrl[11:12] > 0) & live_ok
        verify_idx = ctrl[12:13].clamp(0, PIPE_DRAFT_SLOTS - 1)
        draft_idx = ctrl[13:14].clamp(0, PIPE_DRAFT_SLOTS - 1)
        launch_idx = ctrl[14:15].clamp(0, PIPE_DRAFT_SLOTS - 1)
        verify_pos = ctrl[15:16]
        draft_pt_safe = torch.where(draft_pt >= 0, draft_pt, 0).contiguous()

        # 1. O(1) zero-temp ring state copy:
        #    in_ring_row == -2 -> copy from pool.backing[req_state_row] into pipe.ring_backing[out_ring_row]
        #    in_ring_row >= 0  -> copy from pipe.ring_backing[in_ring_row] into pipe.ring_backing[out_ring_row]
        src_from_pool = torch.where(in_ring_row == -2, req_state_row, -1)
        copy_state_row_cond(self.pool.backing, src_from_pool, pipe.ring_backing, out_ring_row)
        src_from_ring = torch.where(in_ring_row >= 0, in_ring_row, -1)
        copy_state_row_cond(pipe.ring_backing, src_from_ring, pipe.ring_backing, out_ring_row)

        # 2. Select launch token & refresh pipe.chain_hc from pool.last_hc on cold/post-miss start
        assert pipe.chain_hc is not None and pipe.draft_toks is not None
        assert pipe.draft_probs is not None and pipe.draft_valid is not None
        assert pipe.abs_tok is not None and pipe.abs_hc is not None and pipe.abs_pos is not None
        assert pipe.outcome is not None

        prev_last_hc = torch.empty((1, hc * H), dtype=torch.bfloat16, device=dev)
        gather_rows(self.pool.last_hc, req_state_row, prev_last_hc)
        cur_chain_hc = torch.where(use_pending[:, None], prev_last_hc, pipe.chain_hc)
        pending_tok = req.pending_token[safe]
        launched_draft_tok = pipe.draft_toks.index_select(0, launch_idx)
        w0_tok = torch.where(use_pending, pending_tok, launched_draft_tok)

        # 3. Run R0 Stage 0 (Embed + PLE + Layers 0..10) & post non-blocking send (R0 -> R1)!
        out_fp8 = self.stage.run_stage(
            tok_id_i64=w0_tok,
            rx_fp8_u8=None,
            wave_pos_i64=wave_pos,
            page_table=page_table,
            out_row_i64=out_ring_row,
        )
        self.bridge.post_send(
            out_fp8, 1 % self.weights.world_size,
            d_send_m=do_send_i32, row_bytes=self.fp8_row_bytes,
        )

        # 4. OVERLAPPED FREE SLACK ON R0 (~2.5 ms while R_{P-1} runs final layers!):
        #    (a) Absorb previous verified (abs_tok, abs_hc, abs_pos) into draft_kv
        abs_pos_eff = torch.where(do_absorb, pipe.abs_pos, -1)
        abs_cu = torch.cat((torch.zeros((1,), dtype=torch.int32, device=dev), do_absorb.to(torch.int32)))
        abs_cseq = torch.where(do_absorb, (pipe.abs_pos + 1).clamp_min(1).to(torch.int32), 0)
        do_absorb_i32 = do_absorb.to(torch.int32).contiguous()
        self.absorb(
            torch.where(do_absorb, pipe.abs_tok, 0),
            pipe.abs_hc,
            abs_pos_eff,
            draft_pt_safe,
            draft_pt_safe,
            abs_cseq,
            abs_cu,
            live_count=do_absorb_i32,
        )

        #    (b) Run blk.40 1-step draft for next wave + PreparedDraftDistribution
        do_draft_i32 = do_draft.to(torch.int32).contiguous()
        draft_pos_eff = torch.where(do_draft, (wave_pos - 1).clamp_min(0), -1)
        d_cu = torch.cat((torch.zeros((1,), dtype=torch.int32, device=dev), do_draft_i32))
        d_cseq = torch.where(do_draft, wave_pos.clamp_min(1).to(torch.int32), 0)
        next_chain_hc, draft_logits = self.draft(
            torch.where(do_draft, w0_tok, 0),
            cur_chain_hc,
            draft_pos_eff,
            draft_pt_safe,
            draft_pt_safe,
            d_cseq,
            d_cu,
            live_count=do_draft_i32,
        )
        pipe.chain_hc.copy_(torch.where(do_draft[:, None], next_chain_hc, cur_chain_hc))

        scratch = self._sampling_scratch(dev)
        base_off = torch.where(self.draft_generation[safe] == req.generation[safe], self.draft_offset[safe], 0)
        seed = req.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
        dummy_hist = torch.zeros((1, 1), dtype=torch.int64, device=dev)
        sampled_draft = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.proposal.run(
            scratch["proposal"],
            draft_logits.view(1, 1, -1),
            candidates=dummy_hist,
            seed=seed,
            offset=base_off,
            sampled=sampled_draft,
        )
        # Write sampled draft (tok, probs, valid) into draft_slots[draft_idx] if do_draft
        old_tok = pipe.draft_toks.index_select(0, draft_idx)
        old_valid = pipe.draft_valid.index_select(0, draft_idx)
        pipe.draft_toks.index_copy_(0, draft_idx, torch.where(do_draft, sampled_draft, old_tok))
        pipe.draft_valid.index_copy_(
            0, draft_idx,
            torch.where(do_draft, scratch["proposal"]["valid"][:, 0], old_valid),
        )
        # Conditional row update of draft_probs[draft_idx]
        old_probs = pipe.draft_probs.index_select(0, draft_idx)
        new_probs = torch.where(do_draft[:, None], scratch["proposal"]["probabilities"][:, 0], old_probs)
        pipe.draft_probs.index_copy_(0, draft_idx, new_probs)

        # Advance per-slot draft RNG offset when do_draft
        slot_ids = torch.arange(req.capacity, device=dev)
        is_owner = do_draft & (slot_ids == safe[0])
        self.draft_offset.copy_(torch.where(is_owner, base_off[0] + 4, self.draft_offset))
        self.draft_generation.copy_(torch.where(is_owner, req.generation, self.draft_generation))

        # 5. Wait for R_{P-1} -> R0 FP8 packet
        recv_fp8 = torch.empty((1, self.fp8_row_bytes), dtype=torch.uint8, device=dev)
        self.bridge.wait_recv(
            recv_fp8, self.weights.world_size - 1,
            d_recv_m=do_recv_i32, row_bytes=self.fp8_row_bytes,
        )

        # 6. Head mix + guarded lm_head + width=1 target_dist + Exact Verification + Commit!
        assert self.stage.lm_head is not None
        live_verify = do_verify.to(torch.int32).contiguous()
        res_hc_ret = qwen4_hc_unpack_fp8(recv_fp8, hc, H)
        real_hc_flat = res_hc_ret.reshape(1, hc * H).contiguous()
        final_h = self.stage.hc_head_mix(res_hc_ret)
        logits_raw = self.stage.lm_head(final_h.contiguous(), d_active_m=live_verify)  # [1, V] bf16
        logits_1 = torch.where(do_verify[:, None], logits_raw, 0)

        ver_draft_tok = pipe.draft_toks.index_select(0, verify_idx).view(1, 1)
        ver_draft_probs = pipe.draft_probs.index_select(0, verify_idx).view(1, 1, cfg.vocab_size)
        ver_draft_valid = (pipe.draft_valid.index_select(0, verify_idx) & has_next_wave).view(1, 1)

        # Compute exact target distribution q_0 (width=1: half softmax work, skipped when do_verify==0!)
        self.target_dist.run(
            scratch["target"],
            logits_1.view(1, 1, cfg.vocab_size),
            candidates=ver_draft_tok,
            live_rows=live_verify,
        )
        t_probs_1 = scratch["target"]["probabilities"]
        t_valid_1 = scratch["target"]["valid"]
        t_probs_2 = torch.cat((t_probs_1, t_probs_1), dim=1)
        t_valid_2 = torch.cat((t_valid_1, t_valid_1), dim=1)
        ver_limits = torch.where(has_next_wave, 2, 1).to(torch.int32)
        ver_out = self.verify.run(
            scratch["verify"],
            ver_draft_probs,
            t_probs_2,
            t_valid_2,
            drafts=ver_draft_tok,
            draft_valid=ver_draft_valid,
            live_rows=live_verify,
            token_limits=ver_limits,
        )

        hit_bool = do_verify & has_next_wave & (ver_out.accepted_drafts > 0)
        emitted_tok_1d = ver_out.token_ids[:, 0]  # [1] int64 (d_{k+1} if hit, else exact residual sample!)

        # Build width=1 SpeculativeAcceptance for PreparedSpeculativeCommit
        acc1 = SpeculativeAcceptance(
            token_ids=emitted_tok_1d.view(1, 1),
            proposed_count=torch.ones((1,), dtype=torch.int32, device=dev),
            accepted_drafts=torch.zeros((1,), dtype=torch.int32, device=dev),
            offered_drafts=torch.zeros((1,), dtype=torch.int32, device=dev),
            valid=ver_out.valid,
            rng_increment=ver_out.rng_increment,
            survival=torch.empty((1, 0), dtype=torch.float32, device=dev),
        )
        cands1 = pending_tok.view(1, 1)
        committed = self.commit(
            logits_1.view(1, 1, cfg.vocab_size),
            acceptance=acc1,
            inputs=cands1,
            slots=inp.row_slot_ids[:1],
            generations=gen,
            live_rows=live_verify,
            token_limits=inp.query_lengths[:1],
        )

        # 7. Sync committed state row (pipe.ring_backing[commit_ring_row] -> pool.backing[req_state_row])
        copy_state_row_cond(pipe.ring_backing, commit_ring_row, self.pool.backing, req_state_row)
        save_hidden(final_h, self.pool.last_hidden, req_state_row, do_verify & (committed.emitted_count > 0))
        save_hidden(real_hc_flat, self.pool.last_hc, req_state_row, do_verify & (committed.emitted_count > 0))

        pipe.abs_tok.copy_(torch.where(do_verify, emitted_tok_1d, pipe.abs_tok))
        pipe.abs_hc.copy_(torch.where(do_verify[:, None], real_hc_flat, pipe.abs_hc))
        pipe.abs_pos.copy_(torch.where(do_verify, verify_pos, pipe.abs_pos))

        # 8. Write MappedHost pipe_outcome: [hit_flag, status, emitted_token, consumed_after]
        status_after = req.status[safe].long()
        consumed_after = req.consumed_tokens[safe].long()
        outcome_vec = torch.stack(
            (hit_bool.long()[0], status_after[0], emitted_tok_1d[0], consumed_after[0]),
            dim=0,
        )
        pipe.outcome.copy_(torch.where(do_verify, outcome_vec, pipe.outcome))


class PreparedQwen4PeerPipeSpecTick:
    """Non-root rank Continuous w=1 PipeSpec tick graph (`speculative1x1`)."""

    def __init__(
        self,
        weights: Qwen4Weights,
        pool: ShardedQwen4Pool,
        bridge: SM87PPBridge,
        pipe: PipeSpecState,
        requests,
        inputs,
        sequence: torch.Tensor,
        *,
        max_pages: int,
        q4_ws: PTQ1Workspace,
        nv_ws: NVFP4Workspace,
        fi_ws: FA2SM87Workspace,
        device: torch.device,
        disk_ple: DiskPLEState | None = None,
    ):
        assert weights.rank != 0
        self.weights = weights
        self.config: Qwen4Config = weights.config
        self.pool = pool
        self.bridge = bridge
        self.pipe = pipe
        self.requests = requests
        self.inputs = inputs
        self.device = device
        self.fp8_row_bytes = self.config.hc_count * self.config.hidden + self.config.hc_count * 4
        self.stage = _SingleStageRunner(
            weights, pool, pipe.ring_storage, max_pages=max_pages,
            q4_ws=q4_ws, nv_ws=nv_ws, fi_ws=fi_ws, device=device,
            disk_ple=disk_ple, sequence=sequence,
        )

    def __call__(self):
        inp, req, pipe = self.inputs, self.requests, self.pipe
        ctrl = pipe.ctrl
        safe = inp.row_slot_ids[:1].long().clamp(0, req.capacity - 1)
        req_state_row = inp.request_state_rows[safe, 0].long()
        page_table = inp.page_tables[safe]

        live_ok = inp.live_rows[:1] > 0
        peer_run = (ctrl[0:1] > 0) & live_ok
        wave_pos = torch.where(peer_run, ctrl[1:2], -1)
        in_ring_row = torch.where(peer_run, ctrl[2:3], -1)
        out_ring_row = torch.where(peer_run, ctrl[3:4], pipe.scratch_slot).clamp(0, pipe.scratch_slot)
        do_send_i32 = torch.where(live_ok, ctrl[4:5], 0).to(torch.int32).contiguous()
        do_recv_i32 = torch.where(live_ok, ctrl[5:6], 0).to(torch.int32).contiguous()
        commit_ring_row = torch.where(live_ok, ctrl[6:7], -1)

        # 1. O(1) zero-temp ring state copy:
        #    in_ring_row == -2 -> copy from pool.backing[req_state_row] into pipe.ring_backing[out_ring_row]
        #    in_ring_row >= 0  -> copy from pipe.ring_backing[in_ring_row] into pipe.ring_backing[out_ring_row]
        src_from_pool = torch.where(in_ring_row == -2, req_state_row, -1)
        copy_state_row_cond(self.pool.backing, src_from_pool, pipe.ring_backing, out_ring_row)
        src_from_ring = torch.where(in_ring_row >= 0, in_ring_row, -1)
        copy_state_row_cond(pipe.ring_backing, src_from_ring, pipe.ring_backing, out_ring_row)

        # 2. Run local stage on persistent pipe.rx_fp8
        out_fp8 = self.stage.run_stage(
            tok_id_i64=None,
            rx_fp8_u8=pipe.rx_fp8,
            wave_pos_i64=wave_pos,
            page_table=page_table,
            out_row_i64=out_ring_row,
        )

        # 3. Full-duplex simultaneous ring shift: send out_fp8 -> (rank+1)%P, recv (rank-1)%P -> pipe.rx_fp8
        next_rx = torch.empty_like(pipe.rx_fp8)
        self.bridge.pipeline_shift(
            out_fp8, (self.weights.rank + 1) % self.weights.world_size,
            next_rx, (self.weights.rank - 1) % self.weights.world_size,
            d_send_m=do_send_i32, d_recv_m=do_recv_i32, row_bytes=self.fp8_row_bytes,
        )
        pipe.rx_fp8.copy_(torch.where(ctrl[5:6].view(1, 1) > 0, next_rx, pipe.rx_fp8))

        # 4. Sync committed state row (pipe.ring_backing[commit_ring_row] -> pool.backing[req_state_row]) + peer request counters
        copy_state_row_cond(pipe.ring_backing, commit_ring_row, self.pool.backing, req_state_row)
        do_commit = (commit_ring_row >= 0) & (inp.live_rows[:1] > 0)
        slot_ids = torch.arange(req.capacity, device=self.device)
        is_owner = do_commit & (slot_ids == safe[0])
        req.consumed_tokens.copy_(torch.where(is_owner, req.consumed_tokens + 1, req.consumed_tokens))
        req.generated_tokens.copy_(torch.where(is_owner, req.generated_tokens + 1, req.generated_tokens))

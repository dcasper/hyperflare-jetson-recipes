# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native Qwen4-35B-A3B MTP (blk.40) drafter and PP speculative rounds on Jetson SM87."""

from __future__ import annotations

import math
import os
import torch
import torch.nn.functional as F

from ignition.components.sampling import ERROR, RUNNING
from ignition.components.state import gather_rows, save_hidden
from ignition.preparation.persistent import persistent_copy

from hyperflare_jetson_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_jetson_recipes.components.fa2_sm87 import (
    FA2SM87PagedAttention,
    FA2SM87Workspace,
    op_fused_qk_norm_rope_kv_write_packed_k4v8,
)
from hyperflare_jetson_recipes.components.gated_delta_sm87 import (
    GDNSpecRecords,
    gdn_commit_all,
)
from hyperflare_jetson_recipes.components.inkling2_sm87 import bf16_linear
from hyperflare_jetson_recipes.components.nvfp4_moe import (
    NVFP4MoE,
    NVFP4Workspace,
    qwen4_hc_combine_bf16,
    qwen4_hc_norm_bf16,
    qwen4_hc_post_mix_bf16,
    qwen4_hc_silu_split_bf16,
    qwen4_q4_0_shortlist_logits_f32,
    qwen4_router_topk8_f32,
    qwen4_shortlist_early_reject_i32,
    qwen4_vocab_top63_i32,
    qwen4_sh_gate_add_bf16,
    qwen4_swiglu_bf16,
)
from hyperflare_jetson_recipes.components.pq2_q8_linear import Q4Linear, q4_0_embedding
from hyperflare_jetson_recipes.components.ptq1_0_linear import (
    PTQ1Workspace,
    op_fused_attn_sigmoid_gate_bf16,
)
from hyperflare_jetson_recipes.components.roce_sm87 import SM87PPBridge
from hyperflare_jetson_recipes.components.runtime_helpers import (
    BatchInputs,
    Metadata,
    PreparedGeneration,
)
from hyperflare_jetson_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    TARGET_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)

from .config import PAGE_TOKENS, Qwen4Config, rotary_axes
from .decoder import PreparedQwen4Decoder, commit_ple_deferred
from .disk_ple import DiskPLEState
from .pool import ShardedQwen4Pool, rank_gdn_layers
from .weights import Qwen4MTPWeights, Qwen4Weights


def _rms_norm_f32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rrms * weight.float()).to(x.dtype)


class PreparedQwen4MTP:
    """Single-layer native Qwen4 MTP block (blk.40) + shared Q4 lm_head on Rank 0."""

    def __init__(
        self,
        weights: Qwen4Weights,
        pool: ShardedQwen4Pool,
        *,
        tokens: int,
        rows: int,
        max_pages: int,
        q4_ws: PTQ1Workspace,
        nv_ws: NVFP4Workspace,
        fi_ws: FA2SM87Workspace,
        device: torch.device,
        cache_only: bool = False,
    ):
        assert weights.mtp is not None and weights.embed is not None and weights.lm_head is not None
        self.weights = weights
        self.mtp: Qwen4MTPWeights = weights.mtp
        self.config: Qwen4Config = weights.config
        self.pool = pool
        self.tokens = tokens
        self.rows = rows
        self.device = device
        self.cache_only = cache_only

        cfg = self.config
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.rope_dim, 2, dtype=torch.float32) / cfg.rope_dim))
        self.inv_freq = persistent_copy(inv_freq.to(device))
        self.rotary_axes = persistent_copy(rotary_axes(cfg.rotary_sections, cfg.rope_dim // 2).to(device))

        def mk_q4(q):
            return Q4Linear(q.qs, q.scales, q.out_features, q.in_features, workspace=q4_ws, use_hmma_prefill=True)

        m = self.mtp
        self.eh_proj = mk_q4(m.eh_proj)
        self.hc_attn_down_inject = mk_q4(m.hc_attn_down_inject)
        self.hc_attn_up = mk_q4(m.hc_attn_up)
        self.attn_kv = mk_q4(m.attn_kv)

        if not cache_only:
            self.attn_q = mk_q4(m.attn_q)
            self.attn_out = mk_q4(m.attn_out)
            self.hc_ffn_down_inject = mk_q4(m.hc_ffn_down_inject)
            self.hc_ffn_up = mk_q4(m.hc_ffn_up)
            self.hc_head_down = mk_q4(m.hc_head_down)
            self.hc_head_up = mk_q4(m.hc_head_up)
            self.moe = NVFP4MoE(
                m.w13_q, m.w13_s, m.w13_outer,
                m.w2_q, m.w2_s, m.w2_outer,
                hidden_size=cfg.hidden,
                intermediate_size=cfg.expert_intermediate,
                gate_softcap=0.0,
                up_softcap=0.0,
                workspace=nv_ws,
                quant_mode=m.quant_mode,
            )
            self.sh_gate_up = mk_q4(m.sh_gate_up)
            self.sh_down = mk_q4(m.sh_down)
            self.lm_head = mk_q4(weights.lm_head)
            self.flashinfer_attn = FA2SM87PagedAttention(
                num_qo_heads=cfg.num_heads,
                num_kv_heads=cfg.num_kv_heads,
                head_dim_qk=cfg.head_dim,
                head_dim_vo=cfg.head_dim,
                page_size=PAGE_TOKENS,
                max_tokens=tokens,
                batch_size=rows,
                max_pages=max_pages,
                kv_mode="k4v8_int4",
                workspace=fi_ws,
                window_left=-1,
                sm_scale=1.0 / math.sqrt(cfg.head_dim),
            )
        else:
            self.attn_q = self.attn_out = self.hc_ffn_down_inject = self.hc_ffn_up = None
            self.hc_head_down = self.hc_head_up = self.moe = self.sh_gate_up = self.sh_down = None
            self.lm_head = self.flashinfer_attn = None

    def _hc_mix(self, res_hc: torch.Tensor, w_norm: torch.Tensor, down_inj: Q4Linear, up: Q4Linear, d_active_m=None):
        cfg = self.config
        xn_flat = qwen4_hc_norm_bf16(res_hc, w_norm, cfg.rms_norm_eps)
        lo_inj = down_inj(xn_flat, d_active_m=d_active_m)
        lo, inject = qwen4_hc_silu_split_bf16(lo_inj, cfg.hc_low_rank, cfg.hc_count)
        gate = up(lo, d_active_m=d_active_m)
        mixed = qwen4_hc_post_mix_bf16(xn_flat, gate, cfg.hc_count)
        return mixed, inject

    def __call__(
        self,
        token_ids: torch.Tensor,          # [T] int64
        hidden_hc_in: torch.Tensor,       # [T, hc*H] bf16
        positions: torch.Tensor,          # [T] int64 (<0 padded)
        page_table: torch.Tensor,         # [B, max_blocks] int32
        token_page_table: torch.Tensor,   # [T, max_blocks] int32
        cache_seqlens: torch.Tensor,      # [B] int32
        query_start_loc: torch.Tensor,    # [B + 1] int32
        *,
        live_count: torch.Tensor | None = None,
    ):
        cfg = self.config
        m = self.mtp
        dev = self.device
        T, hc, H = self.tokens, cfg.hc_count, cfg.hidden

        assert self.weights.embed is not None
        if self.cache_only and T > 512:
            # Slice cache-only MTP KV absorb into 512-token chunks so q4_ws stays bounded at 512 tokens.
            for s0 in range(0, T, 512):
                e0 = min(s0 + 512, T)
                tc = e0 - s0
                tok_c = token_ids[s0:e0]
                pos_c = positions[s0:e0]
                hc_c = hidden_hc_in[s0:e0]
                tpt_c = token_page_table[s0:e0]
                lc_c = None if live_count is None else (live_count - s0).clamp(0, tc)
                tok_embd = q4_0_embedding(
                    self.weights.embed.qs, self.weights.embed.scales,
                    tok_c.to(torch.int32),
                    vocab_size=self.weights.embed.out_features, hidden_size=H,
                )
                tok_embd = torch.where((pos_c >= 0)[:, None], tok_embd, 0)
                h_norm = _rms_norm_f32(hc_c.contiguous(), m.hnorm, cfg.rms_norm_eps).reshape(tc, hc, H)
                e_norm = _rms_norm_f32(tok_embd, m.enorm, cfg.rms_norm_eps).unsqueeze(1).expand(tc, hc, H)
                eh_in = torch.cat((e_norm, h_norm), dim=-1).reshape(tc * hc, 2 * H).contiguous()
                eh_live = None if lc_c is None else (lc_c * hc)
                res_hc = self.eh_proj(eh_in, d_active_m=eh_live).reshape(tc, hc, H)
                cur, _ = self._hc_mix(
                    res_hc, m.hc_attn_norm, self.hc_attn_down_inject, self.hc_attn_up, d_active_m=lc_c,
                )
                kv_all = self.attn_kv(cur, d_active_m=lc_c)
                freqs = pos_c.clamp_min(0).float()[:, None] * self.inv_freq[None, :]
                cos = freqs.cos().contiguous()
                sin = freqs.sin().contiguous()
                cols = (pos_c.clamp_min(0) // PAGE_TOKENS).clamp(max=tpt_c.shape[1] - 1)
                tok_rows = torch.arange(tc, device=dev)
                tok_pages = tpt_c[tok_rows, cols]
                slots = torch.where(
                    (pos_c >= 0) & (tok_pages >= 0),
                    tok_pages.long() * PAGE_TOKENS + pos_c.remainder(PAGE_TOKENS),
                    -1,
                )
                draft_kv_u8 = self.pool.pages["draft_kv"]
                dummy_q = torch.empty((1,), dtype=torch.bfloat16, device=dev)
                dummy_g = torch.empty((1,), dtype=torch.bfloat16, device=dev)
                op_fused_qk_norm_rope_kv_write_packed_k4v8(
                    kv_all, m.attn_q_norm, m.attn_k_norm, cos, sin, slots,
                    dummy_q, dummy_g, draft_kv_u8,
                    0, 1, PAGE_TOKENS, 0, cfg.num_kv_heads, cfg.rms_norm_eps, False,
                )
            return None

        tok_embd = q4_0_embedding(
            self.weights.embed.qs, self.weights.embed.scales,
            token_ids.to(torch.int32),
            vocab_size=self.weights.embed.out_features, hidden_size=H,
        )
        tok_embd = torch.where((positions >= 0)[:, None], tok_embd, 0)

        # Exact qwen4exp.cpp graph_mtp:
        #   h_norm: single RMSNorm across full [T, hc*H] -> reshape [T, hc, H]
        #   e_norm: RMSNorm across [T, H] -> expand [T, hc, H]
        #   eh_in = cat([e_norm, h_norm], dim=-1) -> [T*hc, 2*H] -> eh_proj -> [T, hc, H]
        h_norm = _rms_norm_f32(hidden_hc_in.contiguous(), m.hnorm, cfg.rms_norm_eps).reshape(T, hc, H)
        e_norm = _rms_norm_f32(tok_embd, m.enorm, cfg.rms_norm_eps).unsqueeze(1).expand(T, hc, H)
        eh_in = torch.cat((e_norm, h_norm), dim=-1).reshape(T * hc, 2 * H).contiguous()
        eh_live = None if live_count is None else (live_count * hc)
        res_hc = self.eh_proj(eh_in, d_active_m=eh_live).reshape(T, hc, H)

        cur, attn_inj = self._hc_mix(
            res_hc, m.hc_attn_norm, self.hc_attn_down_inject, self.hc_attn_up, d_active_m=live_count,
        )
        kv_all = self.attn_kv(cur, d_active_m=live_count)

        freqs = positions.clamp_min(0).float()[:, None] * self.inv_freq[None, :]
        cos = freqs.cos().contiguous()
        sin = freqs.sin().contiguous()

        cols = (positions.clamp_min(0) // PAGE_TOKENS).clamp(max=token_page_table.shape[1] - 1)
        tok_rows = torch.arange(positions.numel(), device=dev)
        tok_pages = token_page_table[tok_rows, cols]
        slots = torch.where(
            (positions >= 0) & (tok_pages >= 0),
            tok_pages.long() * PAGE_TOKENS + positions.remainder(PAGE_TOKENS),
            -1,
        )

        draft_kv_u8 = self.pool.pages["draft_kv"]
        dummy_q = torch.empty((1,), dtype=torch.bfloat16, device=dev)
        dummy_g = torch.empty((1,), dtype=torch.bfloat16, device=dev)
        op_fused_qk_norm_rope_kv_write_packed_k4v8(
            kv_all, m.attn_q_norm, m.attn_k_norm, cos, sin, slots,
            dummy_q, dummy_g, draft_kv_u8,
            0, 1, PAGE_TOKENS, 0, cfg.num_kv_heads, cfg.rms_norm_eps, False,
        )
        if self.cache_only:
            return None

        assert self.attn_q is not None and self.attn_out is not None and self.flashinfer_attn is not None
        assert self.hc_ffn_down_inject is not None and self.hc_ffn_up is not None
        assert self.hc_head_down is not None and self.hc_head_up is not None
        assert self.moe is not None and self.sh_gate_up is not None and self.sh_down is not None and self.lm_head is not None

        q_all = self.attn_q(cur)
        q_out = torch.empty((T, cfg.num_heads, cfg.head_dim), dtype=torch.bfloat16, device=dev)
        gate_out = torch.empty((T, cfg.num_heads * cfg.head_dim), dtype=torch.bfloat16, device=dev)
        dummy_kv = torch.empty((1,), dtype=torch.uint8, device=dev)
        op_fused_qk_norm_rope_kv_write_packed_k4v8(
            q_all, m.attn_q_norm, m.attn_k_norm, cos, sin, slots,
            q_out, gate_out, dummy_kv,
            0, 1, PAGE_TOKENS, cfg.num_heads, 0, cfg.rms_norm_eps, False,
        )

        attn_out_buf = torch.empty((T, cfg.num_heads, cfg.head_dim), dtype=torch.bfloat16, device=dev)
        attended = self.flashinfer_attn.run_packed(
            q_out, draft_kv_u8, 0, 1, page_table, cache_seqlens,
            query_start_loc, attn_out_buf, already_planned=False,
        )
        attn_gated = torch.empty((T, cfg.num_heads * cfg.head_dim), dtype=torch.bfloat16, device=dev)
        op_fused_attn_sigmoid_gate_bf16(attended, gate_out, attn_gated)
        attn_out = self.attn_out(attn_gated)
        res_hc = qwen4_hc_combine_bf16(res_hc, attn_out, attn_inj)

        cur, ffn_inj = self._hc_mix(res_hc, m.hc_ffn_norm, self.hc_ffn_down_inject, self.hc_ffn_up)
        router_logits = bf16_linear(cur, m.router_w)
        topk_w, topk_ids = qwen4_router_topk8_f32(router_logits)
        moe_out = self.moe(cur, topk_ids, topk_w)
        sh_inter = qwen4_swiglu_bf16(self.sh_gate_up(cur))
        sh_out = self.sh_down(sh_inter)
        ffn_out = qwen4_sh_gate_add_bf16(cur, m.sh_gate_inp, sh_out, moe_out)
        res_hc = qwen4_hc_combine_bf16(res_hc, ffn_out, ffn_inj)

        h_nextn = res_hc.reshape(T, hc * H).contiguous()

        xn_head = qwen4_hc_norm_bf16(res_hc, m.hc_head_norm, cfg.rms_norm_eps)
        lo_head = F.silu(self.hc_head_down(xn_head) * (1.0 / float(hc)))
        gate_head = self.hc_head_up(lo_head)
        head_h = qwen4_hc_post_mix_bf16(xn_head, gate_head, hc)
        logits = self.lm_head(head_h)
        return h_nextn, logits


class PreparedQwen4SpeculativePrefill:
    """Rank-0 target prefill followed by draft-KV absorption of every committed (hc[i], x[i+1]) pair."""

    def __init__(
        self,
        generation: PreparedGeneration,
        absorb: PreparedQwen4MTP,
        inputs: BatchInputs,
        requests,
        pool: ShardedQwen4Pool,
    ):
        self.generation = generation
        self.absorb = absorb
        self.inputs = inputs
        self.requests = requests
        self.pool = pool
        cfg = generation.decoder.config
        self.tokens = generation.batch.tokens
        self.hc_width = cfg.hc_count * cfg.hidden

    def __call__(self):
        b, r = self.inputs, self.requests
        device = b.token_ids.device
        slot = b.row_slot_ids[:1].long().clamp(0, r.capacity - 1)
        before = r.consumed_tokens[slot]
        previous_hc = torch.empty((1, self.hc_width), dtype=torch.bfloat16, device=device)
        gather_rows(self.pool.last_hc, b.request_state_rows[slot, 0], previous_hc)

        metadata = self.generation.batch.begin()
        sample_hidden, logits, all_hc, _ = self.generation.decoder(metadata, return_all_hc=True)
        assert sample_hidden is not None and logits is not None and all_hc is not None
        save_hidden(sample_hidden, self.pool.last_hidden, metadata.state_rows, metadata.lengths > 0)
        sample_hc = all_hc[metadata.sample_indices].contiguous()
        save_hidden(sample_hc, self.pool.last_hc, metadata.state_rows, metadata.lengths > 0)
        self.generation.batch.finish(metadata)
        self.generation.sampling.run(logits)

        # Absorb (hc[i], x[i+1]) at draft positions max(before - 1, 0) .. before + length - 2.
        length = metadata.lengths[0].long()
        skip = (before[0] == 0).long()
        absorb_len = (length - skip).clamp_min(0)
        draft_start = (before[0] - 1).clamp_min(0)
        rows = torch.arange(self.tokens, device=device)
        live = rows < absorb_len
        tok_idx = (rows + skip).clamp_max(self.tokens - 1)
        draft_tokens = torch.where(live, metadata.token_ids[tok_idx], 0)
        draft_hc = all_hc[(tok_idx - 1).clamp_min(0)]
        draft_hc = torch.where(((rows == 0) & (before[0] > 0))[:, None], previous_hc, draft_hc)
        draft_pos = torch.where(live, draft_start + rows, -1)
        draft_pt = torch.where((metadata.lengths > 0)[:, None], b.draft_page_tables[slot], -1)
        draft_tpt = draft_pt.expand(self.tokens, -1)
        draft_cu = torch.stack((torch.zeros((), dtype=torch.int32, device=device), absorb_len.to(torch.int32)))
        draft_seqlens = (draft_start + absorb_len).to(torch.int32).unsqueeze(0)
        self.absorb(
            draft_tokens,
            draft_hc,
            draft_pos,
            draft_pt,
            draft_tpt,
            draft_seqlens,
            draft_cu,
            live_count=absorb_len.to(torch.int32).unsqueeze(0),
        )


class PreparedQwen4MTPRound:
    """Rank-0 PP speculative round: local MTP drafts -> PP target verify -> verify/commit -> broadcast -> commit GDN/PLE -> absorb."""

    def __init__(
        self,
        weights: Qwen4Weights,
        pool: ShardedQwen4Pool,
        bridge: SM87PPBridge,
        requests,
        inputs: BatchInputs,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        batch: int,
        width: int,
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
        self.requests = requests
        self.inputs = inputs
        self.batch = batch
        self.width = width
        self.rng = rng
        self.draft_generation = draft_generation
        self.draft_offset = draft_offset
        self.device = device
        self.gdn_layers = rank_gdn_layers(self.config, 0, weights.world_size, mtp=True)
        cfg = self.config

        self.use_shortlist_er = (os.environ.get("QWEN4_MTP_SHORTLIST_ER", "1") == "1" and batch == 1 and width in (4, 6, 8) and weights.world_size == 3)
        self.target_decoder = PreparedQwen4Decoder(
            weights, pool, bridge,
            tokens=batch * width,
            rows=batch,
            max_pages=max_pages,
            mode="verify" if width > 1 else "decode",
            q4_ws=q4_ws,
            nv_ws=nv_ws,
            fi_ws=fi_ws,
            device=device,
            disk_ple=disk_ple,
            sequence=sequence,
            logits_dtype=torch.bfloat16,
        )
        self.draft = (
            PreparedQwen4MTP(
                weights, pool, tokens=batch, rows=batch, max_pages=max_pages,
                q4_ws=q4_ws, nv_ws=nv_ws, fi_ws=fi_ws, device=device, cache_only=False,
            )
            if width > 1
            else None
        )
        absorb_tokens = batch * (width - 1) if width > 1 else batch
        self.absorb = PreparedQwen4MTP(
            weights, pool, tokens=absorb_tokens, rows=batch, max_pages=max_pages,
            q4_ws=q4_ws, nv_ws=nv_ws, fi_ws=fi_ws, device=device, cache_only=True,
        )

        self.sampling_layouts = {
            "target": PreparedSpeculativeDistributions.scratch_layout(batch, width, cfg.vocab_size),
            "verify": PreparedStochasticVerification.scratch_layout(batch, width, cfg.vocab_size),
        }
        if width > 1:
            self.sampling_layouts["proposal"] = PreparedDraftDistribution.scratch_layout(batch, 1, cfg.vocab_size)

        scratch = self._sampling_scratch(device)
        args = (requests, inputs.row_slot_ids[:batch], inputs.row_generations[:batch], inputs.live_rows)
        drafts_ex = torch.zeros((batch, width - 1), dtype=torch.int64, device=device)
        target_logits_ex = torch.zeros((batch, width, cfg.vocab_size), dtype=torch.bfloat16, device=device)
        self.target_dist = PreparedSpeculativeDistributions(
            target_logits_ex, *args, drafts_ex, workspace=scratch["target"],
        )
        self.target_dist.prepare()

        self.proposals = ()
        if width > 1:
            draft_logits_ex = torch.zeros((batch, 1, cfg.vocab_size), dtype=torch.bfloat16, device=device)
            seed_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
            off_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
            samp_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
            self.proposals = tuple(
                PreparedDraftDistribution(
                    draft_logits_ex, *args, drafts_ex, prefix_offset=i,
                    seed=seed_ex, offset=off_ex, sampled=samp_ex,
                    workspace=scratch["proposal"],
                )
                for i in range(width - 1)
            )
            for prop in self.proposals:
                prop.prepare()

        probs_ex = torch.zeros((batch, width - 1, cfg.vocab_size), dtype=torch.float32, device=device)
        valid_ex = torch.zeros((batch, width - 1), dtype=torch.bool, device=device)
        self.verify = PreparedStochasticVerification(
            probs_ex, drafts_ex, self.target_dist.probabilities, *args,
            rng=rng, draft_valid=valid_ex, target_valid=self.target_dist.valid,
            token_limits=inputs.query_lengths[:batch], workspace=scratch["verify"],
        )
        self.verify.prepare()

        candidates_ex = torch.zeros((batch, width), dtype=torch.int64, device=device)
        self.commit = PreparedSpeculativeCommit(
            requests, self.verify.output, candidates_ex,
            inputs.row_slot_ids[:batch], inputs.row_generations[:batch], inputs.live_rows,
            completion, frame, sequence,
            logits=target_logits_ex, rng=rng, token_limits=inputs.query_lengths[:batch],
            draft_context_lag=1,
        )
        self.commit.prepare()

        self.target_dist.functional(session=session)
        for prop in self.proposals:
            prop.functional(session=session)
        self.verify.functional(session=session)
        self.commit.functional(session=session)

    def _sampling_scratch(self, device: torch.device, roles: tuple[str, ...] | None = None):
        selected = self.sampling_layouts.keys() if roles is None else roles
        return {
            role: {
                name: torch.empty(shape, dtype=dtype, device=device)
                for name, (shape, dtype) in self.sampling_layouts[role].items()
            }
            for role in selected
            if role in self.sampling_layouts
        }

    def __call__(self):
        b, w = self.batch, self.width
        inp, req = self.inputs, self.requests
        cfg = self.config
        hc_width = cfg.hc_count * cfg.hidden
        device = self.device

        row_ids = torch.arange(b, device=device)
        slot_ids = torch.arange(req.capacity, device=device)
        block_ids = torch.arange(inp.page_tables.shape[1], device=device)

        slots = inp.row_slot_ids[:b].long()
        safe = slots.clamp(0, req.capacity - 1)
        limits = inp.query_lengths[:b]
        resident = (row_ids < inp.live_rows) & (slots >= 0) & (slots < req.capacity)
        resident &= inp.row_generations[:b] == req.generation[safe]
        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1
        before = req.consumed_tokens[safe]
        pending = req.pending_token[safe]
        end = before + limits

        valid = ~duplicate & (inp.live_rows <= b) & (limits >= 1) & (limits <= w)
        valid &= (before >= 0) & (end <= inp.page_tables.shape[1] * PAGE_TOKENS)
        pages = inp.page_tables[safe]
        valid &= (
            ((pages >= 0) & (pages < self.pool.memory_capacity[1]))
            | (block_ids >= (end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS)
        ).all(1)
        state_raw = inp.request_state_rows[safe, 0]
        valid &= (state_raw > 0) & (state_raw < self.pool.memory_capacity[0])
        valid &= (pending >= 0) & (pending < cfg.vocab_size)

        present = resident & (req.status[safe] == RUNNING)
        bad = present & ~valid
        bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad[None, :]).any(1)
        req.status.copy_(torch.where(bad_slots, ERROR, req.status))
        req.error_code.copy_(torch.where(bad_slots, 32, req.error_code))

        active = present & valid
        state_rows = torch.where(active, state_raw, 0)

        previous_hc = torch.empty((b, hc_width), dtype=torch.bfloat16, device=device)
        gather_rows(self.pool.last_hc, state_rows, previous_hc)

        base_offset = torch.where(self.draft_generation[safe] == req.generation[safe], self.draft_offset[safe], 0)
        seed = req.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
        drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        probabilities = torch.zeros((b, w - 1, cfg.vocab_size), dtype=torch.float32, device=device)
        valid_draft = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        sampled = torch.zeros_like(before)

        draft_pt = torch.where(active[:, None], inp.draft_page_tables[safe], -1)
        draft_hc = previous_hc
        shortlist_ids = (
            torch.zeros((w - 1, 64), dtype=torch.int32, device=device)
            if self.use_shortlist_er
            else None
        )
        sl_scratch_vals = torch.empty((512,), dtype=torch.float32, device=device) if self.use_shortlist_er else None
        sl_scratch_ids = torch.empty((512,), dtype=torch.int32, device=device) if self.use_shortlist_er else None

        if self.proposals:
            assert self.draft is not None
            proposal_scratch = self._sampling_scratch(device, ("proposal",))["proposal"]
            for i, proposal in enumerate(self.proposals):
                token = pending if i == 0 else drafts[:, i - 1]
                proposing = active & (i < limits - 1)
                write_draft = active if i == 0 else proposing
                d_lengths = write_draft.to(torch.int32)
                d_ends = d_lengths.cumsum(0, dtype=torch.int32)
                d_cu = torch.cat((torch.zeros(1, dtype=torch.int32, device=device), d_ends))
                d_pos = torch.where(write_draft, (before - 1 + i).clamp_min(0), -1)
                d_seqlens = torch.where(write_draft, (before + i).clamp_min(1).to(torch.int32), 0)
                hc_out, draft_logits = self.draft(
                    torch.where(write_draft, token, 0),
                    draft_hc,
                    d_pos,
                    draft_pt,
                    draft_pt,
                    d_seqlens,
                    d_cu,
                )
                draft_hc = hc_out
                proposal.run(
                    proposal_scratch, draft_logits.view(b, 1, -1),
                    candidates=drafts, seed=seed, offset=base_offset + 4 * i, sampled=sampled,
                )
                probabilities[:, i].copy_(proposal_scratch["probabilities"][:, 0])
                drafts[:, i].copy_(sampled)
                valid_draft[:, i].copy_(proposal_scratch["valid"][:, 0] & proposing)
                if shortlist_ids is not None and i < w - 2:
                    assert sl_scratch_vals is not None and sl_scratch_ids is not None
                    shortlist_ids[i, 0].copy_(sampled[0].to(torch.int32))
                    qwen4_vocab_top63_i32(draft_logits[0], sl_scratch_vals, sl_scratch_ids, shortlist_ids[i, 1:])

            match = active[None, :] & (slots[None, :] == slot_ids[:, None])
            matched = match.any(1)
            base = torch.where(match, base_offset[None, :], 0).sum(1)
            self.draft_offset.copy_(torch.where(matched, base + 4 * (w - 1), self.draft_offset))
            self.draft_generation.copy_(torch.where(matched, req.generation, self.draft_generation))

        candidates = torch.cat((pending[:, None], drafts), dim=1)

        # Build row-aligned [b, w] target metadata (exact for both b=1 and b>1 with PLE!).
        t_lengths = torch.where(active, limits, 0).to(torch.int32)
        t_pages = torch.where(active[:, None], pages, -1)
        offsets = torch.arange(b * w, device=device)
        t_req = offsets // w
        t_col = offsets % w
        t_live = t_col < t_lengths[t_req]
        t_pos = torch.where(t_live, before[t_req] + t_col, -1)
        t_toks = torch.where(t_live, candidates.reshape(-1), 0)
        t_cu = torch.arange(b + 1, dtype=torch.int32, device=device) * w
        # Note: for b==1, t_cu = [0, l0] when packed, which matches [0, w] with positions=-1 on padded tail!
        # Use exact packed cu_seqlens [0, l0, l0+l1, ...] when b==1 (identical to row-aligned!) and row-strided for b>1.
        if b == 1:
            t_cu_use = torch.stack((torch.zeros((), dtype=torch.int32, device=device), t_lengths[0]))
            sample_indices = torch.arange(w, dtype=torch.int64, device=device)
            live_counts = torch.cat((t_lengths[:1], inp.live_rows.clamp(0, b).to(torch.int32)))
        else:
            t_cu_use = t_cu
            sample_indices = offsets.to(torch.int64)
            live_counts = torch.cat((t_lengths.sum().unsqueeze(0), inp.live_rows.clamp(0, b).to(torch.int32)))

        target_meta = Metadata(
            token_ids=t_toks,
            sample_indices=sample_indices,
            query_start_loc=t_cu_use,
            state_rows=state_rows,
            starts=before,
            lengths=t_lengths,
            requests=t_req,
            positions=t_pos,
            page_table=t_pages,
            token_page_table=t_pages[t_req],
            live_counts=live_counts,
            max_query_tokens=w,
        )

        spec_records = (
            GDNSpecRecords.allocate(
                self.gdn_layers, b, w, cfg.gdn_conv_channels,
                cfg.ssm_num_k_heads, cfg.ssm_num_v_heads, cfg.ssm_head_dim, device,
            )
            if (w > 1 and self.gdn_layers)
            else None
        )
        if self.use_shortlist_er:
            assert shortlist_ids is not None and self.target_decoder.lm_head is not None
            n_chunks = w // 2
            two_i32 = torch.full((1,), 2, dtype=torch.int32, device=device)
            zero_i32 = torch.zeros((1,), dtype=torch.int32, device=device)
            params0 = req.parameters[safe][0].contiguous()
            top_k_i32 = req.top_k[safe][:1].to(torch.int32).contiguous()
            gram_i32 = req.grammar_enabled[safe][:1].to(torch.int32).contiguous()
            ver_seed = (req.seed.view(torch.int64)[safe] ^ TARGET_RNG_DOMAIN)[:1].contiguous()
            ver_off = torch.where(
                self.rng.generation[safe] == req.generation[safe], self.rng.target_offset[safe], 0
            )[:1].contiguous()
            p_draft_all = probabilities[0].gather(
                1, drafts[0].clamp(0, cfg.vocab_size - 1).unsqueeze(1)
            ).squeeze(1).contiguous()
            lm_qs = self.target_decoder.lm_head.qs
            lm_sc = self.target_decoder.lm_head.scales

            def _verify_chunk_fn(ci: int, chunk_hc: torch.Tensor, alive_i32: torch.Tensor) -> torch.Tensor:
                if ci == n_chunks - 1:
                    return alive_i32
                chunk_live = (alive_i32 > 0) & (t_lengths[:1] > (2 * ci))
                m_guard = torch.where(chunk_live, two_i32, zero_i32)
                chunk_h = self.target_decoder._hc_head_mix(chunk_hc, d_active_m=m_guard)
                c_ids = shortlist_ids[2 * ci : 2 * ci + 2]
                sl_logits = qwen4_q4_0_shortlist_logits_f32(
                    lm_qs, lm_sc, chunk_h, c_ids, cfg.vocab_size, d_active_m=m_guard,
                )
                return qwen4_shortlist_early_reject_i32(
                    sl_logits, c_ids,
                    p_draft_all[2 * ci : 2 * ci + 2],
                    valid_draft[0, 2 * ci : 2 * ci + 2],
                    ver_seed, ver_off, params0, top_k_i32, gram_i32, t_lengths[:1],
                    alive_i32, ci, 0.75,
                )

            sample_hidden, logits, all_hc, ple_deferred = self.target_decoder(
                target_meta,
                spec_records=spec_records,
                return_all_hc=True,
                defer_ple_commit=(w > 1),
                verify_chunk_fn=_verify_chunk_fn,
                verify_produces_logits=False,
            )
            assert sample_hidden is not None and logits is not None and all_hc is not None
            logits_bw = logits.view(b, w, cfg.vocab_size)
        else:
            sample_hidden, logits, all_hc, ple_deferred = self.target_decoder(
                target_meta, spec_records=spec_records, return_all_hc=True, defer_ple_commit=(w > 1),
            )
            assert sample_hidden is not None and logits is not None and all_hc is not None
            logits_bw = logits.view(b, w, cfg.vocab_size)

        scratch = self._sampling_scratch(device, ("target", "verify"))
        self.target_dist.run(scratch["target"], logits_bw, candidates=drafts)
        acceptance = self.verify.run(
            scratch["verify"], probabilities, scratch["target"]["probabilities"],
            scratch["target"]["valid"], drafts=drafts, draft_valid=valid_draft,
        )
        committed = self.commit(logits_bw, acceptance=acceptance, inputs=candidates)

        # Broadcast [emitted_count, status, generated_tokens, 0] (16*b bytes) to all peers
        ctrl = torch.stack(
            (
                committed.emitted_count.to(torch.int32),
                req.status[safe].to(torch.int32),
                req.generated_tokens[safe].to(torch.int32),
                torch.zeros((b,), dtype=torch.int32, device=device),
            ),
            dim=-1,
        ).reshape(-1).contiguous()
        self.bridge.broadcast_from_root(ctrl, None)
        del ctrl

        if spec_records is not None:
            gdn_commit_all(
                self.pool, spec_records, state_rows.to(torch.int32), committed.emitted_count.to(torch.int32),
                num_k_heads=cfg.ssm_num_k_heads, num_v_heads=cfg.ssm_num_v_heads, head_dim=cfg.ssm_head_dim,
            )
            del spec_records
        if ple_deferred is not None:
            commit_ple_deferred(self.pool, ple_deferred, committed.emitted_count, cfg.ple_hist_len)
            del ple_deferred

        hidden_bw = sample_hidden.view(b, w, cfg.hidden)
        hc_bw = all_hc.view(b, w, hc_width)
        last_idx = (committed.emitted_count - 1).clamp_min(0).long()
        selected_hidden = hidden_bw[row_ids, last_idx]
        selected_hc = hc_bw[row_ids, last_idx]
        save_hidden(selected_hidden, self.pool.last_hidden, state_rows, committed.emitted_count > 0)
        save_hidden(selected_hc, self.pool.last_hc, state_rows, committed.emitted_count > 0)

        # Absorb committed (hc, token) pairs into draft_kv (cache_only).
        context_hc = torch.cat((previous_hc[:, None, :], hc_bw[:, :-1, :]), dim=1).reshape(b * w, hc_width)
        if w > 1:
            a_w = w - 1
            a_offsets = torch.arange(b * a_w, device=device)
            a_lengths = (committed.emitted_count - 1).clamp_min(0).to(torch.int32)
            a_ends = a_lengths.cumsum(0, dtype=torch.int32)
            a_starts = a_ends - a_lengths
            a_req = (a_offsets[:, None] >= a_ends[None, :]).sum(1).clamp_max(b - 1)
            a_col = a_offsets - a_starts[a_req]
            a_live = a_offsets < a_ends[-1]
            a_src = (a_req * w + a_col + 1).clamp(0, b * w - 1)
            a_toks = torch.where(a_live, candidates.reshape(-1)[a_src], 0)
            a_hc = context_hc[a_src]
            a_pos = torch.where(a_live, (before[a_req] + a_col).clamp_min(0), -1)
            a_cu = torch.cat((torch.zeros(1, dtype=torch.int32, device=device), a_ends))
            a_seqlens = torch.where(a_lengths > 0, (before + a_lengths).clamp_min(1).to(torch.int32), 0)
            self.absorb(
                a_toks, a_hc, a_pos, draft_pt, draft_pt[a_req], a_seqlens, a_cu,
                live_count=a_ends[-1:],
            )
        else:
            a_lengths = committed.emitted_count.to(torch.int32)
            a_ends = a_lengths.cumsum(0, dtype=torch.int32)
            a_starts = a_ends - a_lengths
            a_req = (offsets[:, None] >= a_ends[None, :]).sum(1).clamp_max(b - 1)
            a_col = offsets - a_starts[a_req]
            a_live = offsets < a_ends[-1]
            a_src = (a_req * w + a_col).clamp(0, b * w - 1)
            a_toks = torch.where(a_live, candidates.reshape(-1)[a_src], 0)
            a_hc = context_hc[a_src]
            a_pos = torch.where(a_live, (before[a_req] - 1 + a_col).clamp_min(0), -1)
            a_cu = torch.cat((torch.zeros(1, dtype=torch.int32, device=device), a_ends))
            a_seqlens = torch.where(a_lengths > 0, (before - 1 + a_lengths).clamp_min(1).to(torch.int32), 0)
            self.absorb(
                a_toks, a_hc, a_pos, draft_pt, draft_pt[a_req], a_seqlens, a_cu,
                live_count=a_ends[-1:],
            )


class PreparedQwen4PeerMTPRound:
    """Non-root rank speculative verify round: runs local PP stage, syncs (emitted, status, generated), commits GDN."""

    def __init__(
        self,
        weights: Qwen4Weights,
        pool: ShardedQwen4Pool,
        bridge: SM87PPBridge,
        requests,
        inputs: BatchInputs,
        sequence: torch.Tensor,
        *,
        batch: int,
        width: int,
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
        self.requests = requests
        self.inputs = inputs
        self.batch = batch
        self.width = width
        self.device = device
        self.gdn_layers = rank_gdn_layers(self.config, weights.rank, weights.world_size, mtp=True)
        self.use_shortlist_er = (os.environ.get("QWEN4_MTP_SHORTLIST_ER", "1") == "1" and batch == 1 and width in (4, 6, 8) and weights.world_size == 3)

        self.target_decoder = PreparedQwen4Decoder(
            weights, pool, bridge,
            tokens=batch * width,
            rows=batch,
            max_pages=max_pages,
            mode="verify" if width > 1 else "decode",
            q4_ws=q4_ws,
            nv_ws=nv_ws,
            fi_ws=fi_ws,
            device=device,
            disk_ple=disk_ple,
            sequence=sequence,
            logits_dtype=torch.bfloat16,
        )

    def __call__(self):
        b, w = self.batch, self.width
        inp, req = self.inputs, self.requests
        cfg = self.config
        device = self.device

        row_ids = torch.arange(b, device=device)
        slot_ids = torch.arange(req.capacity, device=device)
        block_ids = torch.arange(inp.page_tables.shape[1], device=device)

        slots = inp.row_slot_ids[:b].long()
        safe = slots.clamp(0, req.capacity - 1)
        limits = inp.query_lengths[:b]
        resident = (row_ids < inp.live_rows) & (slots >= 0) & (slots < req.capacity)
        resident &= inp.row_generations[:b] == req.generation[safe]
        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1
        before = req.consumed_tokens[safe]
        end = before + limits

        valid = ~duplicate & (inp.live_rows <= b) & (limits >= 1) & (limits <= w)
        valid &= (before >= 0) & (end <= inp.page_tables.shape[1] * PAGE_TOKENS)
        pages = inp.page_tables[safe]
        valid &= (
            ((pages >= 0) & (pages < self.pool.memory_capacity[1]))
            | (block_ids >= (end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS)
        ).all(1)
        state_raw = inp.request_state_rows[safe, 0]
        valid &= (state_raw > 0) & (state_raw < self.pool.memory_capacity[0])

        present = resident & (req.status[safe] == RUNNING)
        active = present & valid
        state_rows = torch.where(active, state_raw, 0)
        t_lengths = torch.where(active, limits, 0).to(torch.int32)
        t_pages = torch.where(active[:, None], pages, -1)

        offsets = torch.arange(b * w, device=device)
        t_req = offsets // w
        t_col = offsets % w
        t_live = t_col < t_lengths[t_req]
        t_pos = torch.where(t_live, before[t_req] + t_col, -1)
        dummy_toks = torch.zeros((b * w,), dtype=torch.int64, device=device)
        if b == 1:
            t_cu_use = torch.stack((torch.zeros((), dtype=torch.int32, device=device), t_lengths[0]))
            sample_indices = torch.arange(w, dtype=torch.int64, device=device)
            live_counts = torch.cat((t_lengths[:1], inp.live_rows.clamp(0, b).to(torch.int32)))
        else:
            t_cu_use = torch.arange(b + 1, dtype=torch.int32, device=device) * w
            sample_indices = offsets.to(torch.int64)
            live_counts = torch.cat((t_lengths.sum().unsqueeze(0), inp.live_rows.clamp(0, b).to(torch.int32)))

        target_meta = Metadata(
            token_ids=dummy_toks,
            sample_indices=sample_indices,
            query_start_loc=t_cu_use,
            state_rows=state_rows,
            starts=before,
            lengths=t_lengths,
            requests=t_req,
            positions=t_pos,
            page_table=t_pages,
            token_page_table=t_pages[t_req],
            live_counts=live_counts,
            max_query_tokens=w,
        )

        spec_records = (
            GDNSpecRecords.allocate(
                self.gdn_layers, b, w, cfg.gdn_conv_channels,
                cfg.ssm_num_k_heads, cfg.ssm_num_v_heads, cfg.ssm_head_dim, device,
            )
            if (w > 1 and self.gdn_layers)
            else None
        )
        self.target_decoder(
            target_meta,
            spec_records=spec_records,
            return_all_hc=True,
            early_reject_peer=self.use_shortlist_er,
        )

        ctrl = torch.empty((4 * b,), dtype=torch.int32, device=device)
        self.bridge.broadcast_from_root(None, ctrl)
        ctrl_2d = ctrl.view(b, 4)
        emitted = ctrl_2d[:, 0].contiguous()
        new_status = ctrl_2d[:, 1].contiguous()
        new_generated = ctrl_2d[:, 2].contiguous()

        match = active[None, :] & (slots[None, :] == slot_ids[:, None])
        matched = match.any(1)
        delta = torch.where(match, emitted.to(torch.int64)[None, :], 0).sum(1)
        status_row = torch.where(match, new_status[None, :], 0).sum(1)
        gen_row = torch.where(match, new_generated.to(torch.int64)[None, :], 0).sum(1)
        req.consumed_tokens.copy_(torch.where(matched, req.consumed_tokens + delta, req.consumed_tokens))
        req.status.copy_(torch.where(matched, status_row, req.status))
        req.generated_tokens.copy_(torch.where(matched, gen_row, req.generated_tokens))

        if spec_records is not None:
            gdn_commit_all(
                self.pool, spec_records, state_rows.to(torch.int32), emitted,
                num_k_heads=cfg.ssm_num_k_heads, num_v_heads=cfg.ssm_num_v_heads, head_dim=cfg.ssm_head_dim,
            )
            del spec_records
        del ctrl

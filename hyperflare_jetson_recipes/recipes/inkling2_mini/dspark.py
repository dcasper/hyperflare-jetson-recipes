# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 Q4_0 DSpark context absorption, 3-layer block-8 drafter + Markov RNN head, and verification rounds."""

from __future__ import annotations

import math
import torch

from ignition.components.sampling import ERROR, RUNNING
from ignition.components.state import gather_rows, save_hidden
from ignition.preparation.persistent import persistent_copy

from hyperflare_jetson_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_jetson_recipes.components.fa2_sm87 import (
    FA2SM87PagedAttention,
    FA2SM87Workspace,
    op_fused_dflash_context_kv_write_packed_k4v8,
)
from hyperflare_jetson_recipes.components.inkling2_sm87 import (
    add2_bf16,
    bf16_linear,
    op_add_softcap_fp32,
    op_dspark_mix_features,
    op_dspark_recurrent_gate,
    rmsnorm_bf16,
)
from hyperflare_jetson_recipes.components.pq2_q8_linear import (
    Q4Linear,
    Q4SwiGLU,
    op_fused_dflash_block_attn_merge_bf16,
    op_fused_dflash_qkv_norm_rope_bf16,
    op_q4_0_folded_head_add_softcap_fp32,
    q4_0_embedding,
)
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace
from hyperflare_jetson_recipes.components.runtime_helpers import (
    Metadata,
    PreparedGeneration,
    SingleTableBatchInputs,
)
from hyperflare_jetson_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)

from .config import DraftConfig, Inkling2MiniConfig, PAGE_TOKENS
from .decoder import PreparedInkling2MiniDecoder, commit_sconv_records
from .pool import ContinuationPool
from .weights import DSparkWeights, Inkling2MiniWeights


def mix_features(features: torch.Tensor, alpha_row: torch.Tensor, norm_w: torch.Tensor, eps: float) -> torch.Tensor:
    """Weighted combination of 4 target hidden taps followed by RMSNorm."""
    out = torch.empty((features.shape[0], features.shape[2]), dtype=torch.bfloat16, device=features.device)
    op_dspark_mix_features(features.contiguous(), alpha_row.contiguous(), norm_w.contiguous(), out, float(eps))
    return out


def recurrent_gate(raw: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact checkpoint BF16 recurrent gate for Inkling-2 DSpark Markov head."""
    new_state = torch.empty_like(state)
    latent = torch.empty_like(state)
    op_dspark_recurrent_gate(raw.contiguous(), torch.zeros_like(raw), state.contiguous(), new_state, latent)
    return new_state, latent


class PreparedDSparkContext:
    """Project accepted target taps into all 3 DSpark layers' K4V8 draft KV and update draft_rnn_context."""

    def __init__(
        self,
        weights: Inkling2MiniWeights,
        pool: ContinuationPool,
        *,
        tokens: int,
        ptq1_ws: PTQ1Workspace,
        device: torch.device,
    ):
        if weights.dspark is None or weights.config.draft is None:
            raise ValueError("PreparedDSparkContext requires loaded DSpark weights")
        self.weights = weights
        self.ds_weights: DSparkWeights = weights.dspark
        self.config: Inkling2MiniConfig = weights.config
        self.dc: DraftConfig = weights.config.draft
        self.pool = pool
        self.tokens = tokens
        self.device = device

        inv_freq = 1.0 / (
            self.dc.rope_theta ** (torch.arange(0, self.dc.head_dim, 2, dtype=torch.float32, device=device) / self.dc.head_dim)
        )
        self.inv_freq = persistent_copy(inv_freq)
        self.ctx_kv_ops = tuple(
            Q4Linear(lw.context_kv.qs, lw.context_kv.scales, lw.context_kv.out_features, lw.context_kv.in_features, workspace=ptq1_ws, use_hmma_prefill=True)
            for lw in self.ds_weights.layers
        )

    def __call__(self, auxiliary: torch.Tensor, counts: torch.Tensor, metadata: Metadata) -> None:
        ds = self.ds_weights
        dc = self.dc
        eps = dc.rms_norm_eps

        positions = metadata.positions
        offset = positions - metadata.starts[metadata.requests]
        count = counts[metadata.requests]
        valid = (positions >= 0) & (offset >= 0) & (offset < count)

        cols = (positions.clamp_min(0) // PAGE_TOKENS).clamp(max=metadata.token_page_table.shape[1] - 1)
        tok_rows = torch.arange(positions.numel(), device=self.device)
        tok_pages = metadata.token_page_table[tok_rows, cols]
        slots = torch.where(
            valid & (tok_pages >= 0),
            tok_pages.long() * PAGE_TOKENS + (positions & (PAGE_TOKENS - 1)),
            -1,
        )

        ang = positions.clamp_min(0).float()[:, None] * self.inv_freq[None, :]
        cos_buf = ang.cos().contiguous()
        sin_buf = ang.sin().contiguous()

        d_active_m = (
            metadata.live_counts[:1].to(torch.int32).contiguous()
            if (auxiliary.shape[0] >= 256 and metadata.lengths.shape[0] == 1)
            else None
        )
        kv_layers = []
        for i, (lw, proj) in enumerate(zip(ds.layers, self.ctx_kv_ops, strict=True)):
            ctx_i = mix_features(auxiliary, ds.alpha[i], lw.dflare_norm, eps)
            kv_layers.append(proj(ctx_i, d_active_m=d_active_m))
        kv_all = torch.cat(kv_layers, dim=-1).contiguous()
        op_fused_dflash_context_kv_write_packed_k4v8(
            kv_all,
            ds.context_k_norms,
            cos_buf,
            sin_buf,
            slots,
            self.pool.pages["draft_kv"],
            dc.num_layers,
            dc.num_kv_heads,
            PAGE_TOKENS,
            float(eps),
            False,
        )

        indices = (metadata.query_start_loc[:-1].long() + counts.long() - 1).clamp(0, auxiliary.shape[0] - 1)
        rnn_ctx = mix_features(auxiliary[indices], ds.alpha[-1], ds.recurrent.context_norm, eps)
        save_hidden(rnn_ctx, self.pool.draft_rnn_context, metadata.state_rows, counts > 0)


class PreparedDSparkDraft:
    """3-layer Q4_0 DSpark non-causal block-8 drafter with split K4V8 paged+block LSE attention."""

    def __init__(
        self,
        weights: Inkling2MiniWeights,
        pool: ContinuationPool,
        *,
        batch: int,
        width: int,
        max_pages: int,
        ptq1_ws: PTQ1Workspace,
        fi_ws: FA2SM87Workspace,
        device: torch.device,
    ):
        if weights.dspark is None or weights.config.draft is None:
            raise ValueError("PreparedDSparkDraft requires loaded DSpark weights")
        dc = weights.config.draft
        if not 1 <= width <= dc.block_size:
            raise ValueError(f"DSpark width {width} must fit within block_size {dc.block_size}")
        self.weights = weights
        self.ds_weights: DSparkWeights = weights.dspark
        self.config: Inkling2MiniConfig = weights.config
        self.dc: DraftConfig = dc
        self.pool = pool
        self.batch = batch
        self.width = width
        self.block_size = dc.block_size
        self.tokens = batch * dc.block_size
        self.device = device

        inv_freq = 1.0 / (
            dc.rope_theta ** (torch.arange(0, dc.head_dim, 2, dtype=torch.float32, device=device) / dc.head_dim)
        )
        self.inv_freq = persistent_copy(inv_freq)

        self.attn_swa = FA2SM87PagedAttention(
            num_qo_heads=dc.num_heads,
            num_kv_heads=dc.num_kv_heads,
            head_dim_qk=dc.head_dim,
            head_dim_vo=dc.head_dim,
            page_size=PAGE_TOKENS,
            max_tokens=self.tokens,
            batch_size=batch,
            max_pages=max_pages,
            kv_mode="k4v8_int4",
            workspace=fi_ws,
            causal=False,
            window_left=max(0, dc.sliding_window - 1 - dc.block_size),
            sm_scale=1.0 / math.sqrt(dc.head_dim),
            disable_split_kv=True,
        )
        self.attn_full = FA2SM87PagedAttention(
            num_qo_heads=dc.num_heads,
            num_kv_heads=dc.num_kv_heads,
            head_dim_qk=dc.head_dim,
            head_dim_vo=dc.head_dim,
            page_size=PAGE_TOKENS,
            max_tokens=self.tokens,
            batch_size=batch,
            max_pages=max_pages,
            kv_mode="k4v8_int4",
            workspace=fi_ws,
            causal=False,
            window_left=-1,
            sm_scale=1.0 / math.sqrt(dc.head_dim),
        )

        self.layer_ops = tuple(
            {
                "w": lw,
                "is_swa": (lw.index in dc.local_layers),
                "qkv": Q4Linear(lw.qkv.qs, lw.qkv.scales, lw.qkv.out_features, lw.qkv.in_features, workspace=ptq1_ws, use_hmma_prefill=True),
                "o_proj": Q4Linear(lw.o_proj.qs, lw.o_proj.scales, lw.o_proj.out_features, lw.o_proj.in_features, workspace=ptq1_ws, use_hmma_prefill=True),
                "mlp_swiglu": Q4SwiGLU(
                    lw.mlp_up_gate.qs, lw.mlp_up_gate.scales,
                    lw.mlp_up_gate.out_features // 2, lw.mlp_up_gate.in_features,
                    workspace=ptq1_ws,
                ),
                "mlp_down": Q4Linear(lw.mlp_down.qs, lw.mlp_down.scales, lw.mlp_down.out_features, lw.mlp_down.in_features, workspace=ptq1_ws, use_hmma_prefill=True),
            }
            for lw in self.ds_weights.layers
        )
        self.lm_head = Q4Linear(
            weights.unembed.qs, weights.unembed.scales,
            weights.unembed.out_features, weights.unembed.in_features,
            workspace=ptq1_ws,
            use_hmma_prefill=True,
        )
        rec = self.ds_weights.recurrent
        self.folded_head = Q4Linear(
            rec.folded_head.qs, rec.folded_head.scales,
            rec.folded_head.out_features, rec.folded_head.in_features,
            workspace=ptq1_ws,
            bias=rec.folded_bias,
            use_hmma_prefill=True,
        )

    def __call__(self, metadata: Metadata) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run 3-layer DSpark block forward and return (base_logits, pos_hidden, rnn_ctx)."""
        cfg = self.config
        dc = self.dc
        w = self.weights
        ds = self.ds_weights
        B = self.batch
        blk = self.block_size
        T = self.tokens
        H = cfg.hidden
        Hq = dc.num_heads
        Hkv = dc.num_kv_heads
        HD = dc.head_dim
        eps = dc.rms_norm_eps

        emb = q4_0_embedding(
            w.embed.qs, w.embed.scales, metadata.token_ids.to(torch.int32),
            vocab_size=w.embed.out_features, hidden_size=H,
        )
        emb = rmsnorm_bf16(emb, w.embed_norm, eps)
        pos_in_blk = torch.arange(T, device=self.device) & (blk - 1)
        hidden = torch.where((pos_in_blk == 0)[:, None], emb, ds.mask_embedding)

        ang = metadata.positions.clamp_min(0).float()[:, None] * self.inv_freq[None, :]
        cos_buf = ang.cos().contiguous()
        sin_buf = ang.sin().contiguous()

        active_b = metadata.lengths > 0
        ctx_seqlens = torch.where(active_b, metadata.starts.clamp_min(0).int(), 0)
        draft_kv_u8 = self.pool.pages["draft_kv"]

        planned_kind: str | None = None
        residual: torch.Tensor | None = None

        for ops in self.layer_ops:
            lw = ops["w"]
            need_kind = "swa" if ops["is_swa"] else "full"
            attn_op = self.attn_swa if ops["is_swa"] else self.attn_full
            if planned_kind != need_kind:
                attn_op.plan_device(metadata.page_table, ctx_seqlens, metadata.query_start_loc)
                planned_kind = need_kind

            if residual is None:
                residual = hidden
                normed = rmsnorm_bf16(hidden, lw.input_layernorm, eps)
            else:
                sum_in = add2_bf16(hidden, residual)
                residual = sum_in
                normed = rmsnorm_bf16(sum_in, lw.input_layernorm, eps)

            qkv = ops["qkv"](normed)
            q = torch.empty((T, Hq, HD), dtype=torch.bfloat16, device=self.device)
            k = torch.empty((T, Hkv, HD), dtype=torch.bfloat16, device=self.device)
            v = torch.empty((T, Hkv, HD), dtype=torch.bfloat16, device=self.device)
            op_fused_dflash_qkv_norm_rope_bf16(qkv, lw.q_norm, lw.k_norm, cos_buf, sin_buf, q, k, v, Hq, Hkv, float(eps))

            o_ctx = torch.zeros((T, Hq, HD), dtype=torch.bfloat16, device=self.device)
            lse_ctx = torch.full((T, Hq), -float("inf"), dtype=torch.float32, device=self.device)
            attn_op.run_packed_lse(
                q, draft_kv_u8, lw.index, dc.num_layers,
                metadata.page_table, ctx_seqlens, metadata.query_start_loc,
                o_ctx, lse_ctx, already_planned=True,
            )
            attn_merged = torch.empty((T, Hq, HD), dtype=torch.bfloat16, device=self.device)
            op_fused_dflash_block_attn_merge_bf16(q, k, v, o_ctx, lse_ctx, ctx_seqlens, attn_merged, blk)

            attended = ops["o_proj"](attn_merged.view(T, Hq * HD))
            summed = add2_bf16(attended, residual)
            residual = summed
            mlp_in = rmsnorm_bf16(summed, lw.post_attention_layernorm, eps)
            hidden = ops["mlp_down"](ops["mlp_swiglu"](mlp_in))

        assert residual is not None
        draft_hidden = rmsnorm_bf16(add2_bf16(hidden, residual), ds.norm, eps)
        draft_hidden_bw = draft_hidden.view(B, blk, H)
        pos_hidden = draft_hidden_bw[:, 1 : self.width].contiguous()  # [B, width - 1, H]
        base_logits = self.lm_head(pos_hidden.view(B * (self.width - 1), H)).view(B, self.width - 1, cfg.valid_vocabulary)

        rnn_ctx = torch.empty((B, H), dtype=torch.bfloat16, device=self.device)
        gather_rows(self.pool.draft_rnn_context, metadata.state_rows, rnn_ctx)
        return base_logits, pos_hidden, rnn_ctx


class PreparedDSparkPrefill:
    """Wrap standard prefill generation so accepted prompt taps populate DSpark draft_kv + rnn_context."""

    def __init__(self, generation: PreparedGeneration, context: PreparedDSparkContext, pool: ContinuationPool):
        self.generation = generation
        self.context = context
        self.pool = pool

    def __call__(self):
        metadata = self.generation.batch.begin()
        hidden, logits = self.generation.decoder(metadata)
        save_hidden(hidden, self.pool.last_hidden, metadata.state_rows, metadata.lengths > 0)
        auxiliary = self.generation.decoder.last_auxiliary
        self.generation.decoder.last_auxiliary = None
        if auxiliary is None:
            raise RuntimeError("PreparedDSparkPrefill requires capture_target_layers on the prefill decoder")
        self.context(auxiliary, metadata.lengths, metadata)
        del auxiliary
        self.generation.batch.finish(metadata)
        self.generation.sampling.run(logits)


class PreparedDSparkRound:
    """One complete single-GPU SM87 DSpark round: draft (1..7) -> target verify (8) -> reject/commit -> sconv+context."""

    def __init__(
        self,
        weights: Inkling2MiniWeights,
        pool: ContinuationPool,
        requests,
        inputs: SingleTableBatchInputs,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        batch: int,
        width: int,
        max_pages: int,
        ptq1_ws: PTQ1Workspace,
        fi_ws: FA2SM87Workspace,
        rng: SpeculativeRngState,
        draft_generation: torch.Tensor,
        draft_offset: torch.Tensor,
        device: torch.device,
        session,
    ):
        if weights.dspark is None or weights.config.draft is None:
            raise ValueError("PreparedDSparkRound requires loaded DSpark weights")
        self.weights = weights
        self.config: Inkling2MiniConfig = weights.config
        self.dc: DraftConfig = weights.config.draft
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.batch = batch
        self.width = width
        self.block_size = self.dc.block_size
        self.rng = rng
        self.draft_generation = draft_generation
        self.draft_offset = draft_offset
        self.device = device

        cfg = self.config
        dc = self.dc

        self.target_decoder = PreparedInkling2MiniDecoder(
            weights, pool,
            tokens=batch * width,
            rows=batch,
            mode="verify" if width > 1 else "decode",
            ptq1_ws=ptq1_ws,
            device=device,
            capture_target_layers=dc.target_layers,
        )
        self.draft = (
            PreparedDSparkDraft(
                weights, pool,
                batch=batch, width=width, max_pages=max_pages,
                ptq1_ws=ptq1_ws, fi_ws=fi_ws, device=device,
            )
            if width > 1
            else None
        )
        self.context = PreparedDSparkContext(
            weights, pool, tokens=batch * width, ptq1_ws=ptq1_ws, device=device,
        )

        V = cfg.valid_vocabulary
        # Chunk w>=8 target-distribution scoring to width=1 so scores+softmax fit in PyTorch's small pool
        # instead of triggering an extra 20 MiB large-pool slab in the shared CUDA graph capture pool.
        target_chunk_width = 1 if width >= 8 else width
        self.sampling_layouts = {
            "target": PreparedSpeculativeDistributions.scratch_layout(batch, width, V, chunk_width=target_chunk_width),
            "verify": PreparedStochasticVerification.scratch_layout(batch, width, V, inplace_probs=True),
        }
        target_scratch = self._role_scratch("target", device)
        verify_scratch = self._role_scratch("verify", device)
        args = (requests, inputs.row_slot_ids[:batch], inputs.row_generations[:batch], inputs.live_rows)
        drafts_ex = torch.zeros((batch, max(width - 1, 1)), dtype=torch.int64, device=device)
        if width == 1:
            drafts_ex = torch.zeros((batch, 0), dtype=torch.int64, device=device)
        target_logits_ex = torch.zeros((batch, width, V), dtype=torch.float32, device=device)

        self.target_dist = PreparedSpeculativeDistributions(
            target_logits_ex,
            *args,
            drafts_ex,
            token_limits=inputs.query_lengths[:batch],
            workspace=target_scratch,
            chunk_width=target_chunk_width,
        )
        self.target_dist.prepare()

        self.proposals: tuple[PreparedDraftDistribution, ...] = ()
        if width > 1:
            prop_scratch = {
                name: torch.empty(shape, dtype=dtype, device=device)
                for name, (shape, dtype) in PreparedDraftDistribution.scratch_layout(batch, 1, V).items()
            }
            draft_logits_ex = torch.zeros((batch, 1, V), dtype=torch.float32, device=device)
            seed_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
            off_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
            samp_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
            self.proposals = tuple(
                PreparedDraftDistribution(
                    draft_logits_ex,
                    *args,
                    drafts_ex,
                    prefix_offset=i,
                    seed=seed_ex,
                    offset=off_ex,
                    sampled=samp_ex,
                    workspace=prop_scratch,
                )
                for i in range(width - 1)
            )
            for prop in self.proposals:
                prop.prepare()

        probs_ex = torch.zeros((batch, width - 1, V), dtype=torch.float32, device=device)
        valid_ex = torch.zeros((batch, width - 1), dtype=torch.bool, device=device)
        self.verify = PreparedStochasticVerification(
            probs_ex,
            drafts_ex,
            self.target_dist.probabilities,
            *args,
            rng=rng,
            draft_valid=valid_ex,
            target_valid=self.target_dist.valid,
            token_limits=inputs.query_lengths[:batch],
            workspace=verify_scratch,
            inplace_probs=True,
        )
        self.verify.prepare()

        candidates_ex = torch.zeros((batch, width), dtype=torch.int64, device=device)
        self.commit = PreparedSpeculativeCommit(
            requests,
            self.verify.output,
            candidates_ex,
            inputs.row_slot_ids[:batch],
            inputs.row_generations[:batch],
            inputs.live_rows,
            completion,
            frame,
            sequence,
            logits=target_logits_ex,
            rng=rng,
            token_limits=inputs.query_lengths[:batch],
            draft_context_lag=0,
        )
        self.commit.prepare()

        self.target_dist.functional(session=session)
        for prop in self.proposals:
            prop.functional(session=session)
        self.verify.functional(session=session)
        self.commit.functional(session=session)

    def _role_scratch(self, role: str, device: torch.device):
        return {
            name: torch.empty(shape, dtype=dtype, device=device)
            for name, (shape, dtype) in self.sampling_layouts[role].items()
        }

    def __call__(self):
        b, w = self.batch, self.width
        inp, req = self.inputs, self.requests
        cfg = self.config
        dc = self.dc
        V = cfg.valid_vocabulary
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
        valid &= (pending >= 0) & (pending < V)

        present = resident & (req.status[safe] == RUNNING)
        bad = present & ~valid
        bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad[None, :]).any(1)
        req.status.copy_(torch.where(bad_slots, ERROR, req.status))
        req.error_code.copy_(torch.where(bad_slots, 32, req.error_code))

        active = present & valid
        state_rows = torch.where(active, state_raw, 0)
        active_pages = torch.where(active[:, None], pages, -1)

        base_offset = torch.where(self.draft_generation[safe] == req.generation[safe], self.draft_offset[safe], 0)
        seed = req.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
        drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        probabilities = torch.empty((b, w - 1, V), dtype=torch.float32, device=device)
        valid_draft = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        sampled = torch.zeros_like(before)

        if self.draft is not None:
            blk = self.block_size
            draft_inputs = torch.zeros((b, blk), dtype=torch.int64, device=device)
            draft_inputs[:, 0].copy_(torch.where(active, pending, 0))
            draft_meta = Metadata.pack(
                before,
                active.int() * blk,
                state_rows,
                active_pages,
                draft_inputs,
                inp.live_rows,
                token_capacity=b * blk,
                sample_count=b * blk,
                max_query_tokens=blk,
            )
            base_logits, pos_hidden, rnn_ctx = self.draft(draft_meta)
            rec = self.weights.dspark.recurrent
            softcap = cfg.final_logit_softcapping
            rnn_state = torch.zeros((b, dc.markov_rank), dtype=torch.bfloat16, device=device)
            markov_token = torch.where(active, pending, 0)
            prop_scratch = {
                name: torch.empty(shape, dtype=dtype, device=device)
                for name, (shape, dtype) in self.proposals[0].layout.items()
            }
            rnn_ctx_rep = rnn_ctx[:, None, :].expand(b, w - 1, cfg.hidden)
            fixed_all = bf16_linear(
                torch.cat((pos_hidden, rnn_ctx_rep), dim=-1).reshape(b * (w - 1), 2 * cfg.hidden),
                rec.context_weight,
                bias=rec.bias,
                fp32_out=True,
            ).view(b, w - 1, -1)
            step_logits = torch.empty((b, 1, V), dtype=torch.float32, device=device)
            for i, proposal in enumerate(self.proposals):
                fixed = fixed_all[:, i].contiguous()
                emb = q4_0_embedding(
                    rec.embedding.qs, rec.embedding.scales, markov_token.to(torch.int32),
                    vocab_size=V, hidden_size=dc.markov_rank,
                )
                dyn = bf16_linear(torch.cat((rnn_state, emb), dim=-1), rec.state_weight, fp32_out=True)
                new_state = torch.empty_like(rnn_state)
                latent = torch.empty_like(rnn_state)
                op_dspark_recurrent_gate(dyn, fixed, rnn_state, new_state, latent)
                rnn_state = new_state
                if dc.markov_rank == 256:
                    op_q4_0_folded_head_add_softcap_fp32(
                        rec.folded_head.qs,
                        rec.folded_head.scales,
                        latent,
                        rec.folded_bias,
                        base_logits[:, i].contiguous(),
                        step_logits.view(b, V),
                        float(softcap),
                    )
                else:
                    corr = self.draft.folded_head(latent)
                    op_add_softcap_fp32(
                        base_logits[:, i].contiguous(),
                        corr.contiguous(),
                        step_logits.view(b, V),
                        float(softcap),
                    )
                prop_probs = proposal.run(
                    prop_scratch,
                    step_logits,
                    candidates=drafts,
                    seed=seed,
                    offset=base_offset + 4 * i,
                    sampled=sampled,
                )
                drafts[:, i].copy_(sampled)
                probabilities[:, i].copy_(prop_probs[:, 0])
                valid_draft[:, i].copy_(prop_scratch["valid"][:, 0] & active & (i < limits - 1))
                markov_token = sampled.clone()
            del step_logits, prop_scratch, base_logits, pos_hidden, rnn_ctx, rnn_state, fixed_all, rnn_ctx_rep

            match = active[None, :] & (slots[None, :] == slot_ids[:, None])
            matched = match.any(1)
            base = torch.where(match, base_offset[None, :], 0).sum(1)
            self.draft_offset.copy_(torch.where(matched, base + 4 * (w - 1), self.draft_offset))
            self.draft_generation.copy_(torch.where(matched, req.generation, self.draft_generation))

        candidates = torch.cat((pending[:, None], drafts), dim=1)
        t_lengths = torch.where(active, limits, 0).to(torch.int32)
        target_meta = Metadata.pack(
            before,
            t_lengths,
            state_rows,
            active_pages,
            candidates,
            inp.live_rows,
            token_capacity=b * w,
            sample_count=b * w,
            max_query_tokens=w,
        )

        sample_hidden, logits, auxiliary, sconv_records = self.target_decoder(
            target_meta, return_verify_extras=True,
        )
        self.target_decoder.last_auxiliary = None
        target_scratch = self._role_scratch("target", device)
        logits_bw = logits.view(b, w, V)
        self.target_dist.run(target_scratch, logits_bw, candidates=drafts)
        target_probs = target_scratch.pop("probabilities")
        target_valid = target_scratch.pop("valid")
        del target_scratch

        verify_scratch = self._role_scratch("verify", device)
        acceptance = self.verify.run(
            verify_scratch,
            probabilities,
            target_probs,
            target_valid,
            drafts=drafts,
            draft_valid=valid_draft,
        )
        del probabilities, target_probs, target_valid, verify_scratch
        committed = self.commit(logits_bw, acceptance=acceptance, inputs=candidates)
        del logits_bw, logits

        if w > 1:
            commit_sconv_records(
                self.pool,
                sconv_records,
                state_rows.to(torch.int32),
                target_meta.starts.to(torch.int32),
                committed.emitted_count.to(torch.int32),
                target_meta.query_start_loc.to(torch.int32),
            )
        del sconv_records

        hidden_bw = sample_hidden.view(b, w, cfg.hidden)
        selected_hidden = hidden_bw[row_ids, (committed.emitted_count - 1).clamp_min(0).long()]
        save_hidden(selected_hidden, self.pool.last_hidden, state_rows, committed.emitted_count > 0)

        assert auxiliary is not None
        self.context(auxiliary, committed.emitted_count, target_meta)
        del auxiliary

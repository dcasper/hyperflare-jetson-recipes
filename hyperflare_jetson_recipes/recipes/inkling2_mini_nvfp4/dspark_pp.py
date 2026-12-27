# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pipeline-parallel generation, resume, and DSpark speculative rounds for Inkling-2-Mini NVFP4."""

from __future__ import annotations

import torch

from ignition.components.sampling import ERROR, RUNNING
from ignition.components.state import gather_rows, save_hidden

from hyperflare_jetson_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_jetson_recipes.components.fa2_sm87 import FA2SM87Workspace
from hyperflare_jetson_recipes.components.inkling2_sm87 import (
    bf16_linear,
    op_add_softcap_fp32,
    op_dspark_recurrent_gate,
)
from hyperflare_jetson_recipes.components.nvfp4_moe import NVFP4Workspace
from hyperflare_jetson_recipes.components.pq2_q8_linear import (
    op_q4_0_folded_head_add_softcap_fp32,
    q4_0_embedding,
)
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace
from hyperflare_jetson_recipes.components.roce_sm87 import SM87PPBridge
from hyperflare_jetson_recipes.components.runtime_helpers import (
    Metadata,
    PreparedBatch,
    SingleTableBatchInputs,
)
from hyperflare_jetson_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from hyperflare_jetson_recipes.recipes.inkling2_mini.config import (
    DraftConfig,
    Inkling2MiniConfig,
    PAGE_TOKENS,
)
from hyperflare_jetson_recipes.recipes.inkling2_mini.dspark import (
    PreparedDSparkContext,
    PreparedDSparkDraft,
)

from .decoder import PreparedInkling2MiniNVFP4Decoder, commit_sconv_records_sharded
from .pool import ShardedContinuationPool
from .weights import Inkling2MiniNVFP4Weights


class PreparedPeerGeneration:
    """Non-root rank generation (prefill / decode): runs local PP stage + advances request state."""

    def __init__(self, decoder: PreparedInkling2MiniNVFP4Decoder, batch: PreparedBatch):
        self.decoder = decoder
        self.batch = batch

    def __call__(self):
        metadata = self.batch.begin()
        self.decoder(metadata)
        self.batch.finish(metadata)
        # Keep pending_token in valid [0, V) on non-root ranks ONLY when sampling is enabled
        # (leaving pending_token = -1 on intermediate prefill chunks so the next prefill chunk validates!).
        b, r = self.batch.inputs, self.batch.requests
        rows = self.batch.rows
        row_ids = torch.arange(rows, device=r.generation.device)
        slots = b.row_slot_ids[:rows].long()
        safe = slots.clamp(0, r.capacity - 1)
        active = (
            (row_ids < b.live_rows)
            & (slots >= 0)
            & (slots < r.capacity)
            & (r.status[safe] == RUNNING)
            & (b.sample_enabled[:rows] != 0)
        )
        slot_ids = torch.arange(r.capacity, device=r.generation.device)
        matched = ((slot_ids[:, None] == safe[None, :]) & active[None, :]).any(1)
        r.pending_token.copy_(torch.where(matched, 0, r.pending_token))


class PreparedPeerResume:
    """Non-root rank resume: root projects last_hidden locally, peers simply keep pending_token valid."""

    def __init__(self, requests, inputs: SingleTableBatchInputs, *, rows: int):
        self.requests = requests
        self.inputs = inputs
        self.rows = rows

    def __call__(self):
        b, r = self.inputs, self.requests
        row_ids = torch.arange(self.rows, device=r.generation.device)
        slots = b.row_slot_ids[: self.rows].long()
        safe = slots.clamp(0, r.capacity - 1)
        active = (row_ids < b.live_rows) & (slots >= 0) & (slots < r.capacity) & (r.status[safe] == RUNNING)
        slot_ids = torch.arange(r.capacity, device=r.generation.device)
        matched = ((slot_ids[:, None] == safe[None, :]) & active[None, :]).any(1)
        r.pending_token.copy_(torch.where(matched, 0, r.pending_token))


class PreparedDSparkPPRound:
    """Rank-0 DSpark speculative round: draft -> PP target verify -> verify/commit -> broadcast emitted_count."""

    def __init__(
        self,
        weights: Inkling2MiniNVFP4Weights,
        pool: ShardedContinuationPool,
        bridge: SM87PPBridge,
        requests,
        inputs: SingleTableBatchInputs,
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
    ):
        assert weights.rank == 0 and weights.dspark is not None and weights.config.draft is not None
        self.weights = weights
        self.config: Inkling2MiniConfig = weights.config
        self.dc: DraftConfig = weights.config.draft
        self.pool = pool
        self.bridge = bridge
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

        self.target_decoder = PreparedInkling2MiniNVFP4Decoder(
            weights, pool, bridge,
            tokens=batch * width,
            rows=batch,
            mode="verify" if width > 1 else "decode",
            q4_ws=q4_ws,
            nv_ws=nv_ws,
            device=device,
            capture_target_layers=dc.target_layers,
        )
        self.draft = (
            PreparedDSparkDraft(
                weights, pool,
                batch=batch, width=width, max_pages=max_pages,
                ptq1_ws=q4_ws, fi_ws=fi_ws, device=device,
            )
            if width > 1
            else None
        )
        self.context = PreparedDSparkContext(
            weights, pool, tokens=batch * width, ptq1_ws=q4_ws, device=device,
        )

        V = cfg.valid_vocabulary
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
            target_logits_ex, *args, drafts_ex,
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
                    draft_logits_ex, *args, drafts_ex,
                    prefix_offset=i, seed=seed_ex, offset=off_ex, sampled=samp_ex,
                    workspace=prop_scratch,
                )
                for i in range(width - 1)
            )
            for prop in self.proposals:
                prop.prepare()

        probs_ex = torch.zeros((batch, width - 1, V), dtype=torch.float32, device=device)
        valid_ex = torch.zeros((batch, width - 1), dtype=torch.bool, device=device)
        self.verify = PreparedStochasticVerification(
            probs_ex, drafts_ex, self.target_dist.probabilities, *args,
            rng=rng, draft_valid=valid_ex, target_valid=self.target_dist.valid,
            token_limits=inputs.query_lengths[:batch],
            workspace=verify_scratch, inplace_probs=True,
        )
        self.verify.prepare()

        candidates_ex = torch.zeros((batch, width), dtype=torch.int64, device=device)
        self.commit = PreparedSpeculativeCommit(
            requests, self.verify.output, candidates_ex,
            inputs.row_slot_ids[:batch], inputs.row_generations[:batch], inputs.live_rows,
            completion, frame, sequence,
            logits=target_logits_ex, rng=rng, token_limits=inputs.query_lengths[:batch],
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
        cfg, dc = self.config, self.dc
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
                before, active.int() * blk, state_rows, active_pages, draft_inputs,
                inp.live_rows, token_capacity=b * blk, sample_count=b * blk, max_query_tokens=blk,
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
                rec.context_weight, bias=rec.bias, fp32_out=True,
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
                        rec.folded_head.qs, rec.folded_head.scales, latent, rec.folded_bias,
                        base_logits[:, i].contiguous(), step_logits.view(b, V), float(softcap),
                    )
                else:
                    corr = self.draft.folded_head(latent)
                    op_add_softcap_fp32(base_logits[:, i].contiguous(), corr.contiguous(), step_logits.view(b, V), float(softcap))
                prop_probs = proposal.run(
                    prop_scratch, step_logits, candidates=drafts,
                    seed=seed, offset=base_offset + 4 * i, sampled=sampled,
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
            before, t_lengths, state_rows, active_pages, candidates,
            inp.live_rows, token_capacity=b * w, sample_count=b * w, max_query_tokens=w,
        )

        sample_hidden, logits, auxiliary, sconv_records = self.target_decoder(target_meta, return_verify_extras=True)
        self.target_decoder.last_auxiliary = None
        target_scratch = self._role_scratch("target", device)
        logits_bw = logits.view(b, w, V)
        self.target_dist.run(target_scratch, logits_bw, candidates=drafts)
        target_probs = target_scratch.pop("probabilities")
        target_valid = target_scratch.pop("valid")
        del target_scratch

        verify_scratch = self._role_scratch("verify", device)
        acceptance = self.verify.run(
            verify_scratch, probabilities, target_probs, target_valid,
            drafts=drafts, draft_valid=valid_draft,
        )
        del probabilities, target_probs, target_valid, verify_scratch
        committed = self.commit(logits_bw, acceptance=acceptance, inputs=candidates)
        del logits_bw, logits

        # Broadcast emitted_count (padded to 16B) to peers so they commit exact sconv + consumed_tokens!
        pad_n = ((b + 3) // 4) * 4
        emitted_pad = torch.zeros((pad_n,), dtype=torch.int32, device=device)
        emitted_pad[:b].copy_(committed.emitted_count.to(torch.int32))
        self.bridge.broadcast_from_root(emitted_pad, None)
        del emitted_pad

        if w > 1:
            commit_sconv_records_sharded(
                self.pool, sconv_records,
                state_rows.to(torch.int32), target_meta.starts.to(torch.int32),
                committed.emitted_count.to(torch.int32), target_meta.query_start_loc.to(torch.int32),
            )
        del sconv_records

        hidden_bw = sample_hidden.view(b, w, cfg.hidden)
        selected_hidden = hidden_bw[row_ids, (committed.emitted_count - 1).clamp_min(0).long()]
        save_hidden(selected_hidden, self.pool.last_hidden, state_rows, committed.emitted_count > 0)

        assert auxiliary is not None
        self.context(auxiliary, committed.emitted_count, target_meta)
        del auxiliary


class PreparedDSparkPeerRound:
    """Non-root rank speculative verify round: runs local PP stage, receives emitted_count, commits sconv."""

    def __init__(
        self,
        weights: Inkling2MiniNVFP4Weights,
        pool: ShardedContinuationPool,
        bridge: SM87PPBridge,
        requests,
        inputs: SingleTableBatchInputs,
        *,
        batch: int,
        width: int,
        q4_ws: PTQ1Workspace,
        nv_ws: NVFP4Workspace,
        device: torch.device,
    ):
        assert weights.rank != 0 and weights.config.draft is not None
        self.weights = weights
        self.config = weights.config
        self.pool = pool
        self.bridge = bridge
        self.requests = requests
        self.inputs = inputs
        self.batch = batch
        self.width = width
        self.device = device

        self.target_decoder = PreparedInkling2MiniNVFP4Decoder(
            weights, pool, bridge,
            tokens=batch * width,
            rows=batch,
            mode="verify" if width > 1 else "decode",
            q4_ws=q4_ws,
            nv_ws=nv_ws,
            device=device,
            capture_target_layers=weights.config.draft.target_layers,
        )

    def __call__(self):
        b, w = self.batch, self.width
        inp, req = self.inputs, self.requests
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
        active_pages = torch.where(active[:, None], pages, -1)

        dummy_candidates = torch.zeros((b, w), dtype=torch.int64, device=device)
        t_lengths = torch.where(active, limits, 0).to(torch.int32)
        target_meta = Metadata.pack(
            before, t_lengths, state_rows, active_pages, dummy_candidates,
            inp.live_rows, token_capacity=b * w, sample_count=b * w, max_query_tokens=w,
        )

        _, _, _, sconv_records = self.target_decoder(target_meta, return_verify_extras=True)

        pad_n = ((b + 3) // 4) * 4
        emitted_pad = torch.empty((pad_n,), dtype=torch.int32, device=device)
        self.bridge.broadcast_from_root(None, emitted_pad)
        emitted = emitted_pad[:b]

        # Advance consumed_tokens identically to Rank 0's PreparedSpeculativeCommit
        match = active[None, :] & (slots[None, :] == slot_ids[:, None])
        matched = match.any(1)
        delta = torch.where(match, emitted.to(torch.int64)[None, :], 0).sum(1)
        req.consumed_tokens.copy_(torch.where(matched, req.consumed_tokens + delta, req.consumed_tokens))

        if w > 1:
            commit_sconv_records_sharded(
                self.pool, sconv_records,
                state_rows.to(torch.int32), target_meta.starts.to(torch.int32),
                emitted, target_meta.query_start_loc.to(torch.int32),
            )
        del sconv_records, emitted_pad

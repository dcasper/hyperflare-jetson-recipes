# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone single-GPU Helios batch, generation, resume, and maintenance helpers."""

from __future__ import annotations

from dataclasses import dataclass, replace
import torch
import triton
import triton.language as tl

from ignition.components.sampling import (
    ERROR,
    RUNNING,
    PreparedAdmission,
    PreparedSampling,
    _compile,
    _completion_fields,
    _write_completion,
)
from ignition.components.state import PreparedRequestHistory, gather_rows, save_hidden, scatter_rows
from ignition.components.state_transfer import PreparedStateTransfer
from ignition.preparation.triton import launch_triton

PAGE_TOKENS = 128
ROTARY_OFFSET = "rotary_offset"


def rotary_offset_region(pool):
    """Continuation region holding each row's rotary offset, or None for token indices."""
    declared = getattr(getattr(pool, "layout", None), "rotary_region", None)
    if declared is None:
        return None
    return getattr(pool, "reserved_region", pool.region)(declared)


def gather_rotary_offset(region: torch.Tensor, state_rows: torch.Tensor) -> torch.Tensor:
    """Read each request's rotary offset from its continuation row."""
    offset = region.new_empty((state_rows.numel(), 1))
    return gather_rows(region, state_rows, offset).view(-1)


def rotary_positions(metadata) -> torch.Tensor:
    """Per-token rotary positions in one column per declared axis, or token indices."""
    positions = getattr(metadata, "rotary_positions", None)
    return metadata.positions if positions is None else positions


def row_rotary_offsets(metadata) -> torch.Tensor | None:
    """Each row's rotary offset in the decode metadata of a three-axis batch, or None."""
    positions = getattr(metadata, "rotary_positions", None)
    if positions is None:
        return None
    first = metadata.query_start_loc[:-1].long().clamp(max=metadata.positions.numel() - 1)
    return torch.where(metadata.lengths > 0, positions[first, 0] - metadata.starts, 0)


@dataclass(frozen=True)
class SingleTableBatchInputs:
    """Batch upload buffers for recipes sharing one page table across trunk and draft KV."""

    request_state_rows: torch.Tensor
    row_slot_ids: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    query_lengths: torch.Tensor
    token_ids: torch.Tensor
    page_tables: torch.Tensor
    sample_enabled: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, blocks: int, device: torch.device, *, capacity: int) -> SingleTableBatchInputs:
        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            zeros((capacity, 8), torch.int64),
            zeros(capacity) - 1,
            zeros(capacity, torch.int64),
            zeros(1),
            zeros(capacity),
            zeros(tokens, torch.int64),
            zeros((capacity, blocks)) - 1,
            zeros(capacity),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class RotaryBatchInputs(SingleTableBatchInputs):
    """Single-table batch uploads for a three-axis multimodal frontend."""

    prefill_positions: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, blocks: int, device: torch.device, *, capacity: int) -> RotaryBatchInputs:
        base = SingleTableBatchInputs.allocate(tokens, blocks, device, capacity=capacity)
        return cls(
            **base.buffers(),
            prefill_positions=torch.zeros((tokens, 3), dtype=torch.int64, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        buffers = {}
        for name, value in super().buffers().items():
            if name != "prefill_positions":
                buffers[name] = value
            if name == "token_ids":
                buffers["prefill_positions"] = self.prefill_positions
        return buffers


@dataclass(frozen=True)
class BatchInputs:
    request_state_rows: torch.Tensor
    row_slot_ids: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    query_lengths: torch.Tensor
    token_ids: torch.Tensor
    page_tables: torch.Tensor
    draft_page_tables: torch.Tensor
    sample_enabled: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, blocks: int, device: torch.device, *, capacity: int) -> BatchInputs:
        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            zeros((capacity, 8), torch.int64),
            zeros(capacity) - 1,
            zeros(capacity, torch.int64),
            zeros(1),
            zeros(capacity),
            zeros(tokens, torch.int64),
            zeros((capacity, blocks)) - 1,
            zeros((capacity, blocks)) - 1,
            zeros(capacity),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class RotaryMTPBatchInputs(BatchInputs):
    """Dual-table (trunk + draft KV) batch uploads for a three-axis multimodal frontend."""

    prefill_positions: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, blocks: int, device: torch.device, *, capacity: int) -> RotaryMTPBatchInputs:
        base = BatchInputs.allocate(tokens, blocks, device, capacity=capacity)
        return cls(
            **base.buffers(),
            prefill_positions=torch.zeros((tokens, 3), dtype=torch.int64, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        buffers = {}
        for name, value in super().buffers().items():
            if name != "prefill_positions":
                buffers[name] = value
            if name == "token_ids":
                buffers["prefill_positions"] = self.prefill_positions
        return buffers


@dataclass(frozen=True)
class Metadata:
    token_ids: torch.Tensor
    sample_indices: torch.Tensor
    query_start_loc: torch.Tensor
    state_rows: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    requests: torch.Tensor
    positions: torch.Tensor
    page_table: torch.Tensor
    token_page_table: torch.Tensor
    live_counts: torch.Tensor
    max_query_tokens: int
    rotary_positions: torch.Tensor | None = None

    @classmethod
    def pack(
        cls,
        starts: torch.Tensor,
        lengths: torch.Tensor,
        state_rows: torch.Tensor,
        pages: torch.Tensor,
        tokens: torch.Tensor,
        live_rows: torch.Tensor,
        *,
        token_capacity: int,
        sample_count: int | None = None,
        max_query_tokens: int | None = None,
        rotary_offset: torch.Tensor | None = None,
    ) -> Metadata:
        rows, width = tokens.shape
        sample_count = rows if sample_count is None else sample_count
        query_capacity = ((token_capacity + rows - 1) // rows) if max_query_tokens is None else max_query_tokens
        offsets = torch.arange(token_capacity, device=tokens.device)
        ends = lengths.cumsum(0, dtype=torch.int32)
        begins = ends - lengths
        request = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=rows - 1)
        column = offsets - begins[request]
        live = offsets < ends[-1]
        indices = (request * width + column).clamp(0, tokens.numel() - 1)
        columns = torch.arange(sample_count // rows, device=tokens.device)
        packed_pages = pages.to(dtype=torch.int32, copy=True)
        packed = cls(
            token_ids=torch.where(live, tokens.reshape(-1)[indices], 0).to(torch.int64),
            sample_indices=(begins[:, None] + columns).clamp(0, token_capacity - 1).reshape(-1).to(torch.int64),
            query_start_loc=torch.cat((torch.zeros(1, dtype=torch.int32, device=tokens.device), ends)),
            state_rows=torch.where(lengths > 0, state_rows, 0).to(torch.int64),
            starts=starts.to(dtype=torch.int64, copy=True),
            lengths=lengths.to(dtype=torch.int32, copy=True),
            requests=request,
            positions=torch.where(live, starts[request] + column, -1).to(torch.int64),
            page_table=packed_pages,
            token_page_table=packed_pages.expand(token_capacity, -1) if rows == 1 else packed_pages[request],
            live_counts=torch.cat((ends[-1:], live_rows.clamp(0, rows).reshape(1).to(torch.int32))),
            max_query_tokens=query_capacity,
        )
        if rotary_offset is None:
            return packed
        positions = packed.positions
        return replace(
            packed,
            rotary_positions=torch.where(positions >= 0, positions + rotary_offset[request], -1)[:, None],
        )


@triton.jit
def _gather_token_state(
    Slots, Epochs, Live, Generation, Status, Pending, Consumed,
    PackedPending, PackedPositions, PackedActive,
    CS: tl.constexpr, SLOTS: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(Slots + row)
    valid = (row < tl.load(Live)) & (slot >= 0) & (slot < SLOTS)
    valid &= tl.load(Generation + slot, valid, other=-1) == tl.load(Epochs + row)
    valid &= tl.load(Status + slot, valid, other=0) == 1
    tl.store(PackedPending + row, tl.load(Pending + slot, valid, other=-1))
    tl.store(PackedPositions + row, tl.load(Consumed + slot * CS, valid, other=0))
    tl.store(PackedActive + row, valid.to(tl.int32))


@triton.jit
def _consume_token_state(
    Tokens, CuSeq, Slots, Epochs, Live, Generation, Status, Error, Pending, Consumed,
    ROWS: tl.constexpr, CAPACITY: tl.constexpr, CS: tl.constexpr, SLOTS: tl.constexpr,
):
    slot = tl.program_id(0)
    rows = tl.arange(0, SLOTS)
    matches = (rows < ROWS) & (rows < tl.load(Live))
    matches &= tl.load(Slots + rows, rows < ROWS, other=-1) == slot
    matches &= tl.load(Epochs + rows, rows < ROWS, other=-1) == tl.load(Generation + slot)
    count = tl.sum(matches.to(tl.int32), 0)
    if (count > 0) & (tl.load(Status + slot) == 1):
        if count > 1:
            tl.store(Status + slot, 3)
            tl.store(Error + slot, 4)
        else:
            row = tl.max(tl.where(matches, rows, 0), 0)
            start, end = tl.load(CuSeq + row), tl.load(CuSeq + row + 1)
            length = end - start
            pending = tl.load(Pending + slot)
            first = tl.load(Tokens + start, (start >= 0) & (start < CAPACITY), other=-1)
            valid = (start >= 0) & (end <= CAPACITY) & (end >= start)
            valid &= (length == 0) | (pending < 0) | ((length == 1) & (first == pending))
            if not valid:
                tl.store(Status + slot, 3)
                tl.store(Error + slot, 3)
            elif length > 0:
                consumed = tl.load(Consumed + slot * CS)
                tl.store(Consumed + slot * CS, consumed + length)
                tl.store(Pending + slot, -1)


class PreparedBatch:
    def __init__(
        self,
        inputs: BatchInputs | SingleTableBatchInputs,
        requests,
        *,
        rows: int,
        tokens: int,
        mode: str,
        pool,
        page_tokens: int = PAGE_TOKENS,
        validate_prefill=None,
    ):
        self.inputs = inputs
        self.requests = requests
        self.rows = rows
        self.tokens = tokens
        self.mode = mode
        self.pool = pool
        self.page_tokens = page_tokens
        self.validate_prefill = validate_prefill
        self.rotary_offset = rotary_offset_region(pool)
        if self.rotary_offset is not None and self.mode == "prefill" and not hasattr(inputs, "prefill_positions"):
            raise ValueError("three-axis prefill requires RotaryBatchInputs or RotaryMTPBatchInputs")

    def begin(self) -> Metadata:
        b, r = self.inputs, self.requests
        device = r.generation.device
        row_ids = torch.arange(self.rows, device=device)
        slot_ids = torch.arange(r.capacity, device=device)
        block_ids = torch.arange(b.page_tables.shape[1], device=device)

        slots = b.row_slot_ids[: self.rows].long()
        safe = slots.clamp(0, r.capacity - 1)
        resident = (row_ids < b.live_rows) & (slots >= 0) & (slots < r.capacity)
        resident &= b.row_generations[: self.rows] == r.generation[safe]
        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1
        lengths = b.query_lengths[: self.rows] if self.mode == "prefill" else torch.ones_like(safe)
        position = r.consumed_tokens[safe]
        end = position + lengths
        capacity = self.tokens if self.mode == "prefill" else 1
        valid = ~duplicate & (b.live_rows <= self.rows) & (lengths > 0) & (lengths <= capacity)
        valid &= (position >= 0) & (end <= b.page_tables.shape[1] * self.page_tokens)
        pages = b.page_tables[safe]
        valid &= (
            ((pages >= 0) & (pages < self.pool.memory_capacity[1]))
            | (block_ids >= (end[:, None] + self.page_tokens - 1) // self.page_tokens)
        ).all(1)
        state = b.request_state_rows[safe, 0]
        valid &= (state > 0) & (state < self.pool.memory_capacity[0])
        pending, raw_tokens = r.pending_token[safe], b.token_ids[: self.tokens]
        if self.mode == "prefill":
            offsets = torch.arange(self.tokens, device=device)
            invalid = ((raw_tokens < 0) | (raw_tokens >= r.vocab_size)) & (offsets < lengths[0])
            valid &= (pending < 0) & ~invalid.any()
            if self.validate_prefill is not None:
                valid &= self.validate_prefill(raw_tokens, lengths)
        else:
            valid &= (pending >= 0) & (pending < r.vocab_size)
        present = resident & (r.status[safe] == RUNNING)
        bad = present & ~valid
        bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad[None, :]).any(1)
        r.status.copy_(torch.where(bad_slots, ERROR, r.status))
        r.error_code.copy_(torch.where(bad_slots, 32, r.error_code))

        packed_pending = torch.empty((self.rows,), dtype=torch.int64, device=device)
        packed_pos = torch.empty((self.rows,), dtype=torch.int64, device=device)
        packed_active = torch.empty((self.rows,), dtype=torch.int32, device=device)
        torch.library.wrap_triton(_gather_token_state)[(self.rows,)](
            b.row_slot_ids[: self.rows], b.row_generations[: self.rows], b.live_rows,
            r.generation, r.status, r.pending_token, r.consumed_tokens,
            packed_pending, packed_pos, packed_active,
            CS=r.consumed_tokens.stride(0), SLOTS=r.capacity,
        )
        active = packed_active.bool()
        req_lengths = (
            b.query_lengths[: self.rows]
            if self.mode == "prefill"
            else torch.ones((self.rows,), dtype=torch.int32, device=device)
        )
        req_lengths = torch.where(active, req_lengths, 0)
        ends = req_lengths.cumsum(0, dtype=torch.int32)
        starts = ends - req_lengths
        offsets = torch.arange(self.tokens, device=device)
        request = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=self.rows - 1)
        live = offsets < ends[-1]
        active_pages = torch.where(active[:, None], b.page_tables[safe], -1)
        toks = b.token_ids[: self.tokens] if self.mode == "prefill" else packed_pending[request]
        metadata = Metadata(
            token_ids=torch.where(live, toks, 0),
            sample_indices=(ends - 1).clamp(min=0).to(torch.int64),
            query_start_loc=torch.cat((torch.zeros(1, dtype=torch.int32, device=device), ends)),
            state_rows=torch.where(active, b.request_state_rows[safe, 0], 0),
            starts=packed_pos,
            lengths=req_lengths,
            requests=request,
            positions=torch.where(live, packed_pos[request] + offsets - starts[request], -1),
            page_table=active_pages,
            token_page_table=active_pages.expand(self.tokens, -1) if self.rows == 1 else active_pages[request],
            live_counts=torch.cat((ends[-1:], b.live_rows.clamp(0, self.rows))),
            max_query_tokens=(self.tokens + self.rows - 1) // self.rows,
        )
        if self.rotary_offset is None:
            return metadata
        if self.mode == "prefill":
            rope = torch.where(live[:, None], b.prefill_positions[: self.tokens], -1)
        else:
            offset = gather_rotary_offset(self.rotary_offset, metadata.state_rows)
            logical = metadata.positions
            rope = torch.where(logical >= 0, logical + offset[metadata.requests], -1)[:, None]
        return replace(metadata, rotary_positions=rope)

    def commit_rotary(self, metadata: Metadata) -> None:
        if self.rotary_offset is None or metadata.rotary_positions is None:
            return
        offsets = torch.arange(metadata.token_ids.numel(), device=metadata.starts.device)
        live = offsets < metadata.live_counts[0]
        maximum = torch.where(live[:, None], metadata.rotary_positions, -1).max()
        previous = gather_rotary_offset(self.rotary_offset, metadata.state_rows)
        endpoint = metadata.starts + metadata.lengths
        delta = torch.maximum(metadata.starts + previous, maximum + 1) - endpoint
        scatter_rows(
            delta[:, None], metadata.state_rows, self.rotary_offset, metadata.lengths > 0,
            memory_capacity=self.pool.memory_capacity,
        )

    def finish(self, metadata: Metadata) -> None:
        if self.mode == "prefill" and self.rotary_offset is not None:
            self.commit_rotary(metadata)
        b, r = self.inputs, self.requests
        torch.library.wrap_triton(_consume_token_state)[(r.capacity,)](
            metadata.token_ids, metadata.query_start_loc,
            b.row_slot_ids[: self.rows], b.row_generations[: self.rows], b.live_rows,
            r.generation, r.status, r.error_code, r.pending_token, r.consumed_tokens,
            ROWS=self.rows, CAPACITY=self.tokens, CS=r.consumed_tokens.stride(0), SLOTS=r.capacity,
        )



@torch.compiler.allow_in_graph
def sm87_filter_probabilities_out(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    row_states: torch.Tensor,
    softmax_workspace: torch.Tensor,
    output: torch.Tensor,
    top_p_workspace: torch.Tensor,
) -> None:
    """Filter logits on <=16-SM GPUs (Orin Nano 8 SMs) via softmax -> top_k_renorm_probs -> top_p_renorm_probs."""
    from flashinfer import sampling
    from flashinfer.utils import device_support_pdl
    from ignition.components.flashinfer_sampling import filter_probabilities_out

    if (
        logits.device.type == "cuda"
        and torch.cuda.get_device_properties(logits.device).multi_processor_count <= 16
    ):
        module = sampling.get_sampling_module()
        probabilities = module.softmax(
            softmax_workspace, logits, None, 1.0, device_support_pdl(logits.device)
        )
        probabilities = module.top_k_renorm_probs(probabilities, top_k, 0, row_states, False)
        torch.ops.flashinfer.top_p_renorm_probs_out(
            probabilities, output, top_p, 0.0, True, top_p_workspace
        )
        return
    filter_probabilities_out(
        logits, top_k, top_p, row_states, softmax_workspace, output, top_p_workspace
    )


class _JetsonPreparedSampling(PreparedSampling):
    """PreparedSampling using sm87_filter_probabilities_out on <=16-SM Jetson GPUs."""

    def _filter_scores(self, scratch, *, local=False, row_inputs=None):
        from ignition.components.sampling import _mask_min_p, sample_probabilities_out

        def launch(operation):
            if not local:
                operation()
                return
            args = list(operation.args)
            for index, name in operation.scratch_slots:
                args[index] = scratch[name]
            for index, name in getattr(operation, "row_slots", ()):
                args[index] = row_inputs[name]
            launch_triton(operation.kernel, operation.compiled, tuple(args), operation.grid, **operation.options)

        scores, maximum = scratch["scores"], scratch["maximum"]
        probabilities = scratch["probabilities"]
        torch.amax(scores, dim=-1, out=maximum)
        launch(self._metadata)
        launch(self._sanitize)
        sm87_filter_probabilities_out(
            scores,
            scratch["packed_top_k"],
            scratch["packed_top_p"],
            scratch["flashinfer_top_k_row_states"],
            scratch["flashinfer_softmax_workspace"],
            probabilities,
            scratch["flashinfer_top_p_workspace"],
        )
        torch.amax(probabilities, dim=-1, out=scratch["probability_maximum"])
        launch_triton(
            _mask_min_p,
            self._min_p_kernel,
            (
                probabilities,
                probabilities,
                scratch["probability_maximum"],
                scratch["packed_min_p"],
                self.state.vocab_size,
                1024,
            ),
            self._grid,
            num_warps=4,
            enable_fp_fusion=False,
        )
        torch.sum(probabilities, dim=-1, keepdim=True, out=scratch["probability_mass"])
        launch(self._normalize)
        sample_probabilities_out(
            probabilities,
            scratch["sampled_tokens"],
            scratch["sample_valid"],
            seed=scratch["packed_seed"],
            offset=scratch["packed_offset"],
            row_independent_rng=True,
        )


class PreparedGeneration:
    def __init__(self, decoder, batch: PreparedBatch, completion, frame, sequence, *, vocabulary: int, device: torch.device, session, logits_dtype: torch.dtype = torch.bfloat16, sampling_cls=PreparedSampling):
        self.decoder = decoder
        self.batch = batch
        b, rows = batch.inputs, batch.rows
        logits_example = torch.zeros((rows, vocabulary), dtype=logits_dtype, device=device)
        self.sampling = sampling_cls(
            logits_example,
            batch.requests,
            b.row_slot_ids[:rows],
            b.row_generations[:rows],
            b.live_rows,
            completion,
            frame,
            sequence,
            sample_enabled=b.sample_enabled[:rows],
        )
        self.sampling.prepare()
        self.sampling.functional(session=session)

    def __call__(self):
        metadata = self.batch.begin()
        hidden, logits = self.decoder(metadata)
        save_hidden(hidden, self.decoder.pool.last_hidden, metadata.state_rows, metadata.lengths > 0)
        self.batch.finish(metadata)
        self.sampling.run(logits)


class PreparedResume:
    def __init__(self, decoder, requests, pool, inputs: BatchInputs, completion, frame, sequence, *, rows: int, vocabulary: int, device: torch.device, session, logits_dtype: torch.dtype = torch.bfloat16, sampling_cls=PreparedSampling):
        self.decoder = decoder
        self.requests = requests
        self.pool = pool
        self.inputs = inputs
        self.rows = rows
        logits_example = torch.zeros((rows, vocabulary), dtype=logits_dtype, device=device)
        self.sampling = sampling_cls(
            logits_example,
            requests,
            inputs.row_slot_ids[:rows],
            inputs.row_generations[:rows],
            inputs.live_rows,
            completion,
            frame,
            sequence,
        )
        self.sampling.prepare()
        self.sampling.functional(session=session)

    def __call__(self):
        b, r = self.inputs, self.requests
        device = r.generation.device
        row_ids = torch.arange(self.rows, device=device)
        slots = b.row_slot_ids[: self.rows].long()
        safe = slots.clamp(0, r.capacity - 1)
        active = (
            (row_ids < b.live_rows)
            & (slots >= 0)
            & (slots < r.capacity)
            & (b.row_generations[: self.rows] == r.generation[safe])
            & (r.status[safe] == RUNNING)
        )
        state_rows = torch.where(active, b.request_state_rows[safe, 0], 0)
        hidden = torch.zeros((self.rows, self.decoder.config.hidden), dtype=torch.bfloat16, device=device)
        gather_rows(self.pool.last_hidden, state_rows, hidden)
        logits = self.decoder.project_logits(hidden)
        self.sampling.run(logits)


@triton.jit
def _maint_stage(
    Slots, Epochs, Count, Sources, Destinations, Operations, StateCount, TransferErrors,
    AdmissionErrors, Generation, Status, Errors, StateRows, RequestSlots,
    MODE: tl.constexpr, CAPACITY: tl.constexpr, SLOTS: tl.constexpr,
):
    row = tl.program_id(0)
    count, state_count = tl.load(Count), tl.load(StateCount)
    source, destination, operation = tl.load(Sources + row), tl.load(Destinations + row), tl.load(Operations + row)
    slot, epoch = tl.load(Slots + row), tl.load(Epochs + row)
    present = (row < count) | (row < state_count)
    valid_slot = (slot >= 0) & (slot < SLOTS)
    valid = (count >= 0) & (count <= CAPACITY) & (count == state_count) & valid_slot & (epoch > 0)
    state = tl.load(StateRows + slot * 8, valid_slot, other=0)
    valid &= (state > 0) & (tl.load(RequestSlots + row) == slot)
    if MODE == 2:
        valid &= (operation == 0) & (source == state) & ((destination > 0) & (destination != source))
        valid &= epoch == tl.load(Generation + slot, valid_slot, other=0)
        status = tl.load(Status + slot, valid_slot, other=0)
        valid &= (status == 1) | (status == 2)
        others = tl.arange(0, SLOTS)
        duplicates = (others < count) & (tl.load(Slots + others) == slot)
        valid &= tl.sum(duplicates.to(tl.int32), 0) == 1
    else:
        valid &= (destination == state) & (operation == (1 if MODE == 0 else 0))
        valid &= (source == -1) if MODE == 0 else ((source > 0) & (source != destination))
        valid &= tl.load(AdmissionErrors + row) == 0
    bad = (tl.load(TransferErrors + row) != 0) | (present & ~valid)
    err = tl.where(bad, 8, 0)
    tl.store(Errors + row, err)
    if MODE != 2:
        tl.store(AdmissionErrors + row, err << 8)


@triton.jit
def _maint_complete(
    Slots, Epochs, Count, Errors, Generation, Consumed, Generated, Status, StateError,
    Records, Frame, Sequence, CAPACITY: tl.constexpr, CS: tl.constexpr, RECORD_FIELDS: tl.constexpr, SLOTS: tl.constexpr,
):
    slot = tl.program_id(0)
    rows = tl.arange(0, SLOTS)
    matches = (rows < CAPACITY) & (rows < tl.load(Count)) & (tl.load(Slots + rows) == slot)
    active = tl.sum(matches.to(tl.int32), 0) > 0
    row = tl.min(tl.where(matches, rows, SLOTS), 0)
    epoch = tl.full((), 0, tl.int64)
    consumed = tl.full((), 0, tl.int64)
    generated = tl.full((), 0, tl.int64)
    status = tl.full((), 0, tl.int32)
    code = tl.full((), 0, tl.int32)
    if active:
        epoch = tl.load(Epochs + row)
        error = tl.load(Errors + row)
        if epoch == tl.load(Generation + slot):
            consumed = tl.load(Consumed + slot * CS)
            generated = tl.load(Generated + slot)
            status = tl.load(Status + slot)
            code = tl.load(StateError + slot)
        if error != 0:
            status, code = 3, 64 + error
            consumed = tl.full((), 0, tl.int64)
            generated = tl.full((), 0, tl.int64)
    _write_completion(Records, Frame, Sequence, slot, epoch, consumed, generated,
                      -1, status, code, active, RECORD_FIELDS, SLOTS)


class PreparedMaintenance:
    def __init__(self, mode: str, requests, pool, commands, inputs: BatchInputs, completion, frame, sequence, *, capacity: int, admission_buffers, mtp: bool = False):
        self.mode = mode
        self.snapshot = mode == "snapshot"
        self.requests = requests
        self.slots = requests.capacity
        device = pool.backing.device
        trailing_pages = pool.draft_pages() if mtp else ()
        trailing_tables = getattr(inputs, "draft_page_tables", None) if trailing_pages else None
        self.transfer = PreparedStateTransfer(
            pool, commands, inputs.page_tables,
            pages=pool.partial_pages(), page_tokens=PAGE_TOKENS,
            state_rows=inputs.request_state_rows, requests=requests,
            trailing_pages=trailing_pages,
            trailing_tables=trailing_tables,
        )
        self.transfer.prepare()
        if self.snapshot:
            slots, epochs, count = inputs.row_slot_ids, inputs.row_generations, inputs.live_rows
            self.admission = None
        else:
            slots = admission_buffers.admission_slots
            epochs = admission_buffers.admission_generations
            count = admission_buffers.admission_count
            self.admission = PreparedAdmission(requests, admission_buffers, completion, frame, sequence, capacity=capacity)
            self.admission.prepare()
            self.admission.functional()
        self.history = PreparedRequestHistory(pool, requests, commands, snapshot=self.snapshot)
        fields = _completion_fields(completion.records, device, self.slots)
        c, r = commands, requests
        dummy_adm_err = torch.zeros(self.slots, dtype=torch.int32, device=device)
        self._stage = _compile(
            _maint_stage,
            (slots, epochs, count, c.source_slots, c.destination_slots, c.operation, c.num_ops, c.errors,
             dummy_adm_err, r.generation, r.status, c.errors, inputs.request_state_rows, c.request_slots,
             ("init", "restore", "snapshot").index(mode), capacity, self.slots),
            (self.slots, 1, 1),
        )
        self._stage.args = tuple(None if i == 8 else v for i, v in enumerate(self._stage.args))
        self._complete = _compile(
            _maint_complete,
            (slots, epochs, count, c.errors, r.generation, r.consumed_tokens, r.generated_tokens,
             r.status, r.error_code, completion.records, frame, sequence, capacity,
             r.consumed_tokens.stride(0), fields, self.slots),
            (self.slots, 1, 1),
        )

    def __call__(self):
        self.transfer.validate()
        device = self.requests.generation.device
        adm_err = self.admission.validate() if self.admission is not None else torch.zeros(self.slots, dtype=torch.int32, device=device)
        args = list(self._stage.args)
        args[8] = adm_err
        launch_triton(self._stage.kernel, self._stage.compiled, tuple(args), self._stage.grid, **self._stage.options)
        if self.snapshot:
            self.history()
        self.transfer.apply()
        if not self.snapshot:
            self.history()
        if self.admission is not None:
            self.admission.apply(adm_err)
        self._complete()

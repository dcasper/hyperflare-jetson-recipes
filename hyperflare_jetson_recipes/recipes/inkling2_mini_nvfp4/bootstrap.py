# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare and export multi-rank PP=2 / PP=3 Inkling-2-Mini NVFP4 on Jetson SM87."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import torch
import torch.distributed as dist

from ignition.components.capacity import (
    batch_capacities,
    request_capacity,
    speculative_shapes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    RecipeParameters,
    param,
)
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import _seed_warmup_workspaces, _warmup_stream, capture_forwards
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from hyperflare_jetson_recipes.components.fa2_sm87 import FA2SM87Workspace
from hyperflare_jetson_recipes.components.nvfp4_moe import NVFP4Workspace
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace
from hyperflare_jetson_recipes.components.roce_sm87 import SM87PPBridge
from hyperflare_jetson_recipes.components.runtime_helpers import (
    PreparedBatch,
    PreparedGeneration,
    PreparedMaintenance,
    PreparedResume,
    SingleTableBatchInputs,
    _JetsonPreparedSampling,
)
from hyperflare_jetson_recipes.components.speculation import SpeculativeRngState
from hyperflare_jetson_recipes.recipes.inkling2_mini.config import PAGE_TOKENS
from hyperflare_jetson_recipes.recipes.inkling2_mini.contract import prepare as prepare_contract
from hyperflare_jetson_recipes.recipes.inkling2_mini.dspark import (
    PreparedDSparkContext,
    PreparedDSparkPrefill,
)
from hyperflare_jetson_recipes.recipes.inkling2_mini.frontend import (
    prepare as prepare_frontend_config,
    runtime_assets as frontend_runtime_assets,
)

from .decoder import PreparedInkling2MiniNVFP4Decoder
from .dspark_pp import (
    PreparedDSparkPPRound,
    PreparedDSparkPeerRound,
    PreparedPeerGeneration,
    PreparedPeerResume,
)
from .pool import ShardedContinuationPool, continuation_layout, page_bytes
from .weights import Inkling2MiniNVFP4Weights


@dataclass(frozen=True)
class Inkling2MiniNVFP4Parameters(RecipeParameters):
    """Preparation parameters for Inkling-2-Mini NVFP4 PP=2 / PP=3."""

    q2_early_layers: int = param(
        -1,
        flag="--q2-early-layers",
        group="advanced options",
        metavar="N",
        value_type=int,
        scope=ParameterScope.COMBINE,
        help="number of earliest prelude layers (0..N-1) packed as Q2_B16 on Rank 0 (-1 = auto: 3 for PP=2, 0 for PP=3)",
    )

    def resolve(self, args, configuration, alias: str, context: ParameterContext) -> Inkling2MiniNVFP4Parameters:
        resolved = super().resolve(args, configuration, alias, context)
        assert isinstance(resolved, Inkling2MiniNVFP4Parameters)
        return resolved


def _default_parameters() -> Inkling2MiniNVFP4Parameters:
    from .recipe import RECIPE
    return RECIPE.parameters


_SPARSE_SPECULATIVE_WIDTHS = (1, 2, 4, 8)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Inkling2MiniNVFP4Parameters = field(default_factory=_default_parameters)
    device: int = 0
    minimum_pages: int = 8
    hub_cache: Path | None = None

    @property
    def dspark(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def speculative_widths(self) -> tuple[int, ...]:
        base = super().speculative_widths
        max_w = base[-1]
        if max_w <= 4:
            return base
        return tuple(sorted({*(w for w in _SPARSE_SPECULATIVE_WIDTHS if w <= max_w), max_w}))

    @property
    def speculative_shapes(self):
        return speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)

    @property
    def completion_token_capacity(self) -> int:
        return max((w for _, w in self.speculative_shapes), default=1) if self.dspark else 1


@with_autotune_effort
@torch.no_grad()
def prepare(
    snapshot,
    config: PreparationConfig,
    *,
    rank: int = 0,
    group=None,
    progress=None,
    core_storage=None,
):
    from .recipe import RECIPE

    world_size = len(config.devices) if group is None else dist.get_world_size(group)
    if world_size not in (2, 3):
        raise ValueError(f"inkling2_mini_nvfp4 requires 2 or 3 ranks, got {world_size}")

    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.device)
    torch.cuda.set_device(device)

    dspark_enabled = config.dspark
    transient_ctx = nullcontext if core_storage is None else core_storage.transient
    warm = _warmup_stream(device)
    _seed_warmup_workspaces(warm, device)

    q2_n = int(config.parameters.q2_early_layers)
    if q2_n < 0:
        # Zero 2-bit layers!
        # - PP=2: Rank 0 (0..5, 18..23) in Q3_B16 (5.73 GiB); Rank 1 (6..12 Q3_B16 + 13..17 NVFP4 = 5.75 GiB)
        # - PP=3: 100% LOSSLESS NVFP4 across ALL 24/24 physical layers (48/48 visits!):
        #         R0 (0..7 NVFP4 = 4.96 GiB), R1 (8..17 NVFP4 = 5.46 GiB), R2 (18..23 NVFP4 = 3.28 GiB).
        q2_layers = frozenset()
        q3_layers = (
            frozenset((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 18, 19, 20, 21, 22, 23))
            if world_size == 2
            else frozenset()
        )
    else:
        q2_layers = frozenset(range(q2_n))
        q3_layers = frozenset()

    with phase(progress, f"Load Inkling-2-Mini NVFP4 rank {rank}/{world_size} weights"), transient_ctx():
        weights = Inkling2MiniNVFP4Weights.load(
            snapshot,
            device,
            rank=rank,
            world_size=world_size,
            load_dspark=(dspark_enabled and rank == 0),
            q2_layers=q2_layers,
            q3_layers=q3_layers,
        )
        torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    cfg = weights.config
    if dspark_enabled and rank == 0 and weights.dspark is None:
        raise ValueError("DSpark requested, but mtp.safetensors was not loaded on rank 0")

    # Establish RoCE / TCP collective runtime for PP hops
    eff_micro_chunk = min(config.prefill_chunk_size, 512) if (world_size == 3 and config.prefill_chunk_size == 1536) else config.prefill_chunk_size
    max_hop_vecs = 4
    roce_max_tokens = max_hop_vecs * eff_micro_chunk
    with phase(progress, "Initialize SM87 PP TCP/RoCE transport"):
        roce_runtime = create_roce_runtime(
            group,
            device,
            max_tokens=roce_max_tokens,
            pipe_tokens=128,
            hidden_size=cfg.hidden,
            gather_bytes=64,
            core_storage=core_storage,
        )
        bridge = SM87PPBridge(roce_runtime)

    effective_context = min(config.context, cfg.context_length)
    blocks = (effective_context + PAGE_TOKENS - 1) // PAGE_TOKENS
    slots = request_capacity(config.max_active)
    layout = continuation_layout(
        cfg, rank=rank, world_size=world_size, prefill_chunk=eff_micro_chunk, dspark=dspark_enabled,
    )
    max_row_bytes = max(
        continuation_layout(
            cfg, rank=r, world_size=world_size, prefill_chunk=eff_micro_chunk, dspark=dspark_enabled,
        ).row_bytes
        for r in range(world_size)
    )
    snapshots = min(4, max(1, config.snapshot_budget_bytes // max_row_bytes))
    state_rows = slots + snapshots

    pages = config.minimum_pages
    total_memory = torch.cuda.mem_get_info(device)[1]
    bytes_per_page = page_bytes(cfg, rank=rank, world_size=world_size, dspark=dspark_enabled)

    kv_va_budget = total_memory
    row_va_budget = total_memory
    if core_storage is not None:
        remaining_va = (core_storage.DEVICE_BASE + core_storage.RESERVATION_BYTES) - core_storage._device_cursor
        if remaining_va < 2 * total_memory:
            usable_va = max(0, remaining_va - (192 << 20))
            kv_va_budget = min(total_memory, (usable_va * 4) // 5)
            row_va_budget = min(total_memory, usable_va // 5)

    spec_shapes = config.speculative_shapes if dspark_enabled else ()
    max_spec_tokens = max((b * w for b, w in spec_shapes), default=0)
    completion_tokens = config.completion_token_capacity

    with phase(progress, "Allocate sharded K4V8 KV + sconv state"):
        pool = ShardedContinuationPool.for_model(
            cfg,
            state_rows + 1,
            pages,
            device,
            rank=rank,
            world_size=world_size,
            prefill_chunk=eff_micro_chunk,
            dspark=dspark_enabled,
            storage=core_storage,
            maximum_pages=max(pages, kv_va_budget // bytes_per_page),
            maximum_rows=max(state_rows + 1, row_va_budget // layout.row_bytes),
            backed_slots=min(state_rows + 1, 1 + slots) if core_storage is not None else None,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=cfg.valid_vocabulary, capacity=slots)
        max_tokens = max(config.prefill_chunk_size, slots, max_spec_tokens)
        nv_max_tokens = max(eff_micro_chunk, slots, max_spec_tokens)
        inputs = SingleTableBatchInputs.allocate(max_tokens, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=cfg.valid_vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + completion_tokens), device=device)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        if core_storage is not None:
            core_storage.seal_low_window()

        q4_ws = PTQ1Workspace(
            device,
            max_tokens=max_tokens,
            max_k=max(cfg.hidden, cfg.num_heads * cfg.head_dim, 9216 if (dspark_enabled and rank == 0) else 0),
            max_dequant_elems=1024 * 1024,
        )
        nv_ws = NVFP4Workspace(
            device,
            max_tokens=nv_max_tokens,
            hidden=cfg.hidden,
            intermediate=cfg.intermediate,
            topk=cfg.experts_per_token,
            num_experts=cfg.num_experts,
        )
        fi_ws = (
            FA2SM87Workspace(device, float_bytes=(576 << 10), int_bytes=(64 << 10))
            if (dspark_enabled and rank == 0)
            else None
        )
        spec_rng = SpeculativeRngState.allocate(device, capacity=slots) if (dspark_enabled and rank == 0) else None
        draft_generation = torch.zeros_like(requests.generation) if (dspark_enabled and rank == 0) else None
        draft_offset = torch.zeros_like(requests.generation) if (dspark_enabled and rank == 0) else None

    identity_payload = {
        "architecture": cfg.architecture,
        "name": cfg.name,
        "world_size": world_size,
        "q2_early_layers": q2_n,
        "prefill_chunk_size": config.prefill_chunk_size,
        "dspark": dspark_enabled,
        "contract": f"inkling2_mini_nvfp4.sm87.pp{world_size}.v6",
    }
    identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()

    session = RecordedPreparationSession(
        compile_workers=config.compile_workers,
        autotune_effort=config.autotune_effort,
        lock_gpu_clocks=config.lock_gpu_clocks,
        device=device,
        checkpoint=identity,
        workload_schema=f"inkling2_mini_nvfp4_pp{world_size}",
        numerical_policy="default",
        headroom_bytes=config.headroom_bytes,
        benchmark_storage=core_storage,
    )
    session.__enter__()

    buffers = dict(
        inputs.buffers(),
        **commands.buffers(),
        **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
        state_pool=pool.backing,
        memory_capacity=pool.memory_capacity,
        request_pending_token=requests.pending_token,
        sampling_grammar_mask=requests.grammar_mask,
        frame_index=frame,
        submission_sequence=sequence,
        **completion.buffers(),
    )

    if config.prefill_chunk_size >= 1024:
        prefill_sizes = (128, 512, config.prefill_chunk_size)
    elif config.prefill_chunk_size >= 512:
        prefill_sizes = (128, config.prefill_chunk_size)
    else:
        prefill_sizes = (config.prefill_chunk_size,)
    batch_sizes = batch_capacities(config.max_active)
    forwards, signatures = {}, {}
    forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
    decode_inputs = tuple(f for f in forward_inputs if f not in ("token_ids", "query_lengths"))
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    graph_modes = (True,) if (dspark_enabled and config.mtp_only) else ((True, False) if dspark_enabled else (False,))

    total_graphs = (
        len(graph_modes) * (len(prefill_sizes) + len(batch_sizes) * 4)
        + (len(batch_sizes) if False in graph_modes else 0)
        + len(spec_shapes)
    )
    with phase(progress, f"Construct PP={world_size} graph catalog", total=total_graphs) as stage:
        def add(name, forward, kind, rows, tokens_count, fields, *, enabled=False):
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens_count, tuple(fields), speculation_enabled=enabled)
            stage.update(advance=1)

        for enabled in graph_modes:
            suffix = "-no-mtp" if (dspark_enabled and not enabled) else ""
            target_taps = cfg.draft.target_layers if (enabled and cfg.draft is not None) else ()

            for capacity in prefill_sizes:
                decoder = PreparedInkling2MiniNVFP4Decoder(
                    weights, pool, bridge, tokens=capacity, rows=1, mode="prefill",
                    q4_ws=q4_ws, nv_ws=nv_ws, device=device, capture_target_layers=target_taps,
                )
                batch = PreparedBatch(inputs, requests, rows=1, tokens=capacity, mode="prefill", pool=pool)
                if rank == 0:
                    gen = PreparedGeneration(
                        decoder, batch, completion, frame, sequence,
                        vocabulary=cfg.valid_vocabulary, device=device, session=session,
                        logits_dtype=torch.float32, sampling_cls=_JetsonPreparedSampling,
                    )
                    if enabled:
                        ctx = PreparedDSparkContext(weights, pool, tokens=capacity, ptq1_ws=q4_ws, device=device)
                        gen = PreparedDSparkPrefill(gen, ctx, pool)
                else:
                    gen = PreparedPeerGeneration(decoder, batch)
                add(f"prefill{capacity}{suffix}", gen, "prefill", 1, capacity, forward_inputs, enabled=enabled)

            if not enabled:
                for capacity in reversed(batch_sizes):
                    decoder = PreparedInkling2MiniNVFP4Decoder(
                        weights, pool, bridge, tokens=capacity, rows=capacity, mode="decode",
                        q4_ws=q4_ws, nv_ws=nv_ws, device=device,
                    )
                    batch = PreparedBatch(inputs, requests, rows=capacity, tokens=capacity, mode="decode", pool=pool)
                    if rank == 0:
                        gen = PreparedGeneration(
                            decoder, batch, completion, frame, sequence,
                            vocabulary=cfg.valid_vocabulary, device=device, session=session,
                            logits_dtype=torch.float32, sampling_cls=_JetsonPreparedSampling,
                        )
                    else:
                        gen = PreparedPeerGeneration(decoder, batch)
                    add(f"decode{capacity}", gen, "decode", capacity, 1, decode_inputs, enabled=False)

            for capacity in reversed(batch_sizes):
                if rank == 0:
                    decoder = PreparedInkling2MiniNVFP4Decoder(
                        weights, pool, bridge, tokens=capacity, rows=capacity, mode="decode",
                        q4_ws=q4_ws, nv_ws=nv_ws, device=device,
                    )
                    resume = PreparedResume(
                        decoder, requests, pool, inputs, completion, frame, sequence,
                        rows=capacity, vocabulary=cfg.valid_vocabulary, device=device, session=session,
                        logits_dtype=torch.float32, sampling_cls=_JetsonPreparedSampling,
                    )
                else:
                    resume = PreparedPeerResume(requests, inputs, rows=capacity)
                add(f"resume{capacity}{suffix}", resume, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)

                for mode in ("init", "restore", "snapshot"):
                    maint = PreparedMaintenance(
                        mode, requests, pool, commands, inputs, completion, frame, sequence,
                        capacity=capacity, admission_buffers=admission, mtp=enabled,
                    )
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(f"{mode}{capacity}{suffix}", maint, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=enabled)

        if dspark_enabled:
            spec_inputs = tuple(f for f in forward_inputs if f != "token_ids")
            for b, w in sorted(spec_shapes, key=lambda shape: shape[0] * shape[1], reverse=True):
                if rank == 0:
                    assert fi_ws is not None and spec_rng is not None and draft_generation is not None and draft_offset is not None
                    op = PreparedDSparkPPRound(
                        weights, pool, bridge, requests, inputs, completion, frame, sequence,
                        batch=b, width=w, max_pages=blocks,
                        q4_ws=q4_ws, nv_ws=nv_ws, fi_ws=fi_ws,
                        rng=spec_rng, draft_generation=draft_generation, draft_offset=draft_offset,
                        device=device, session=session,
                    )
                else:
                    op = PreparedDSparkPeerRound(
                        weights, pool, bridge, requests, inputs,
                        batch=b, width=w, q4_ws=q4_ws, nv_ws=nv_ws, device=device,
                    )
                add(f"speculative{b}x{w}", op, "speculative", b, w, spec_inputs, enabled=True)

    with phase(progress, "Prepare and tune kernels") as stage:
        if session._recorded_requests:
            tuning = session.tune(show_progress=progress is not None, console=stage.console)
        else:
            session._tune_status = "ready"
            tuning = {
                "workload_schema": session._workload_schema,
                "namespace": session.namespace.to_dict(),
                "autotune_effort": session.autotune_effort,
                "requests": 0,
                "selections": [],
            }

    # Synchronize all ranks before collective warmup & CUDA graph capture!
    if group is not None:
        dist.barrier(group=group)

    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id

    # Deterministic identical capture order across ALL ranks (CRITICAL so collective launches match 1-to-1!)
    capture_order = tuple(
        sorted(
            forwards,
            key=lambda n: (
                signatures[n].kind == "prefill",
                signatures[n].batch_capacity * signatures[n].token_capacity,
                n,
            ),
            reverse=True,
        )
    )

    with phase(progress, "Warm up SM87 PP kernels", total=len(capture_order)) as stage:
        with torch.cuda.stream(stream):
            for name in capture_order:
                pool.clear_for_preparation()
                forwards[name]()
                torch.cuda.synchronize(device)
                if group is not None:
                    dist.barrier(group=group)
                stage.update(advance=1)
    torch.cuda.empty_cache()
    release_unused()

    coordinator = CollectivePreparation(group) if group is not None else None
    graphs, compiled = capture_forwards(
        forwards,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        coordinator=coordinator,
        compile_decoder=False,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=pool.clear_for_preparation,
        warmup_storage=core_storage,
        capture_names=capture_order,
        compile_kinds=(),
    )
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    if group is not None:
        dist.barrier(group=group)
    release_unused()

    frontend_cfg = prepare_frontend_config(snapshot, vision=False)
    assets = frontend_runtime_assets(snapshot)

    server_config = dict(
        identity=identity,
        model_id=cfg.name,
        max_sequence_tokens=effective_context,
        prefill_chunk_size=config.prefill_chunk_size,
        pages=pages,
        state_rows=state_rows,
        snapshots=snapshots,
        page_tokens=PAGE_TOKENS,
        frontend=frontend_cfg,
        sampling_defaults=RECIPE.sampling_defaults.as_dict(),
        assets=assets,
        model_contract=prepare_contract(
            signatures,
            buffers,
            pool,
            vocabulary=cfg.valid_vocabulary,
            drafting=dspark_enabled,
            vision=False,
            image_slots=0,
        ),
    )
    if dspark_enabled:
        server_config.update(
            speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity,
            ),
            speculative_fixed_width=config.speculative_fixed_width,
        )

    free, total = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=rank,
        world_size=world_size,
        device=config.device,
        weights_bytes=weights.allocated_bytes,
        mapped_host_bytes=int(roce_runtime._region.nbytes),
        offloaded_bytes=0,
        continuation_bytes=pool.backing.nbytes,
        state_rows=state_rows,
        preparation_state_rows=int(pool.memory_capacity[0].item()),
        preparation_state_bytes=int(pool.memory_capacity[0].item()) * layout.row_bytes,
        pages=pages,
        page_bytes=bytes_per_page,
        page_tokens=PAGE_TOKENS,
        kv_bytes=pages * bytes_per_page,
        completion_output_bytes=completion.nbytes,
        operator_scratch_bytes=0,
        graphs=len(graphs),
        prefill_capacities=prefill_sizes,
        free_device_bytes=free,
        total_device_bytes=total,
        headroom_bytes=config.headroom_bytes,
        tuning=tuning,
        compiled_decoder=False,
        vision_enabled=False,
    )

    scratch_zero_tensors = [
        *q4_ws.scratch_tensors(),
        *nv_ws.scratch_tensors(),
        *([] if fi_ws is None else list(fi_ws.scratch_tensors())),
        roce_runtime._counters,
    ]
    rebuild_components = [
        name for name in ("embed", "unembed", "embed_norm", "final_norm", "output_query", "cross_pass_queries_t", "dspark")
        if getattr(weights, name) is not None
    ]

    return PreparedModel(
        rebuild_weights=declare_weights(
            weights,
            components=tuple(rebuild_components),
            layers=("layers",),
        ),
        device=config.device,
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory,
        close_resources=(roce_runtime,),
        export_zero_ranges=(*completion.zero_ranges(), *storage_ranges(scratch_zero_tensors)),
        resources=(
            weights, pool, requests, inputs, admission, commands, completion,
            q4_ws, nv_ws, fi_ws, spec_rng, draft_generation, draft_offset,
            roce_runtime, bridge, frame, sequence, forwards, compiled, stream, graph_pool, session,
        ),
    )

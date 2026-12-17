# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare and export Inkling-2-Mini (PTQ1_0+FWHT128 QAD + Q4_0 + optional Q4_0 Vision + Q4_0 DSpark MTP)."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path

import torch

from ignition.components.capacity import (
    batch_capacities,
    request_capacity,
    speculative_shapes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    RecipeParameters,
    explicit_flags_from_args,
    param,
)
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import _seed_warmup_workspaces, _warmup_stream, capture_forwards
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from hyperflare_jetson_recipes.components.fa2_sm87 import FA2SM87Workspace
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace
from hyperflare_jetson_recipes.components.runtime_helpers import (
    PreparedBatch,
    PreparedGeneration,
    PreparedMaintenance,
    PreparedResume,
    SingleTableBatchInputs,
    _JetsonPreparedSampling,
)
from hyperflare_jetson_recipes.components.speculation import SpeculativeRngState

from .config import Inkling2MiniConfig, PAGE_TOKENS
from .contract import prepare as prepare_contract
from .decoder import PreparedInkling2MiniDecoder
from .dspark import PreparedDSparkContext, PreparedDSparkPrefill, PreparedDSparkRound
from .frontend import (
    IMAGE_TOKEN_ID,
    prepare as prepare_frontend_config,
    runtime_assets as frontend_runtime_assets,
)
from .pool import ContinuationPool, continuation_layout, page_bytes
from .vision import (
    FEATURES,
    PATCHES,
    PATCH_CAPACITIES,
    PreparedInkling2Vision,
    PreparedVisionGeneration,
    VisionInputs,
)
from .weights import Inkling2MiniWeights


@dataclass(frozen=True)
class Inkling2MiniParameters(RecipeParameters):
    """Preparation parameters for Inkling-2-Mini on Jetson SM87."""

    enable_vision: bool = param(
        True,
        negated_flag="--no-vision",
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="enabled",
        help=(
            "omit the Q4_0 vision encoder and reject images; frees ~185 MB ViT weights + "
            "~50 MiB vision4096 scratch (~110 KV pages -> ~52k-54k KV tokens on 8 GB Jetson)"
        ),
    )

    moe_weight_layout: str | None = param(
        None,
        flag="--moe-weight-layout",
        group="advanced options",
        metavar="LAYOUT",
        value_type=str,
        scope=ParameterScope.COMBINE,
        help="MoE weight packing layout ('b4b_10' for zero-expansion split layout, or None for legacy B0)",
    )

    moe_b4_m2_imad: int = param(
        100,
        flag="--moe-b4-m2-imad",
        group="advanced options",
        metavar="PCT",
        value_type=int,
        scope=ParameterScope.DEPLOYMENT,
        help="M=2 B4b_10 IMAD percentage (100 = tight_reg 32w/SM peak speed, 0 = low-power oc3-free)",
    )

    def resolve(self, args, configuration, alias: str, context: ParameterContext) -> Inkling2MiniParameters:
        explicit = explicit_flags_from_args(args)
        resolved = super().resolve(args, configuration, alias, context)
        assert isinstance(resolved, Inkling2MiniParameters)
        if not resolved.enable_vision and resolved.vision is not None:
            if "--image-concurrency" in explicit:
                raise UsageError("--no-vision disables the vision encoder; --image-concurrency cannot accompany it")
            if not resolved.vision.language_model_only:
                resolved = replace(
                    resolved,
                    vision=replace(resolved.vision, language_model_only=True, image_concurrency=None),
                )
        elif resolved.vision is not None and resolved.vision.language_model_only and resolved.enable_vision:
            resolved = replace(resolved, enable_vision=False)
        if resolved.moe_weight_layout not in (None, "b0", "b4b_10"):
            raise UsageError(
                f"unsupported --moe-weight-layout {resolved.moe_weight_layout!r}; expected 'b0' or 'b4b_10'"
            )
        if int(resolved.moe_b4_m2_imad) not in (0, 100):
            raise UsageError(
                f"unsupported --moe-b4-m2-imad {resolved.moe_b4_m2_imad!r}; expected 0 or 100"
            )
        return resolved

    def adjust_rank_costs(self, costs, context):
        costs = super().adjust_rank_costs(costs, context)
        chunk = context.root.prefill_chunk
        extra_ring_bytes = 40 * (chunk - 128) * 1600
        extra_graph_bytes = 0
        if chunk >= 512:
            # H1_BF16 frees -3.3 MiB q8_32; +8 MiB above chunk=384 covers M=512 transient scratch cleanly.
            extra_graph_bytes = 24 << 20
        elif chunk >= 384:
            extra_graph_bytes = 16 << 20
        if extra_ring_bytes == 0 and extra_graph_bytes == 0:
            return costs
        return replace(
            costs,
            state_row_bytes=costs.state_row_bytes + extra_ring_bytes,
            graph_bytes=costs.graph_bytes + extra_graph_bytes,
            image_state_row_bytes=(
                costs.image_state_row_bytes + extra_ring_bytes
                if costs.image_state_row_bytes is not None
                else None
            ),
        )


def _default_parameters() -> Inkling2MiniParameters:
    from .recipe import RECIPE
    return RECIPE.parameters


_SPARSE_SPECULATIVE_WIDTHS = (1, 2, 4, 8)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Inkling2MiniParameters = field(default_factory=_default_parameters)
    device: int = 0
    minimum_pages: int = 8
    hub_cache: Path | None = None

    @property
    def dspark(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def vision_enabled(self) -> bool:
        return (
            self.parameters.enable_vision
            and self.parameters.vision is not None
            and not self.parameters.vision.language_model_only
            and self.image_concurrency > 0
        )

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
def prepare(snapshot, config: PreparationConfig, *, progress=None, core_storage=None):
    from .recipe import RECIPE

    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.device)
    torch.cuda.set_device(device)

    dspark_enabled = config.dspark
    vision_enabled = config.vision_enabled
    patches = PATCH_CAPACITIES if vision_enabled else ()
    transient_ctx = nullcontext if core_storage is None else core_storage.transient
    warm = _warmup_stream(device)
    _seed_warmup_workspaces(warm, device)

    moe_layout = config.parameters.moe_weight_layout
    moe_b4_m2_imad = int(config.parameters.moe_b4_m2_imad)

    with phase(progress, "Load Inkling-2-Mini PTQ1_0+FWHT128 & Q4_0 weights"), transient_ctx():
        weights = Inkling2MiniWeights.load(
            snapshot,
            device,
            load_dspark=dspark_enabled,
            load_vision=vision_enabled,
            moe_layout=moe_layout,
            moe_b4_m2_imad=moe_b4_m2_imad,
        )
        torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    cfg: Inkling2MiniConfig = weights.config
    if dspark_enabled and weights.dspark is None:
        raise ValueError("DSpark requested, but no mtp.safetensors was loaded")
    if vision_enabled and (cfg.vision is None or weights.vision is None):
        raise ValueError("Vision requested, but no vision weights were loaded")

    effective_context = min(config.context, cfg.context_length)
    blocks = (effective_context + PAGE_TOKENS - 1) // PAGE_TOKENS
    slots = request_capacity(config.max_active)
    layout = continuation_layout(cfg, prefill_chunk=config.prefill_chunk_size, dspark=dspark_enabled)
    snapshots = max(1, config.snapshot_budget_bytes // layout.row_bytes)
    state_rows = slots + snapshots

    pages = config.minimum_pages
    total_memory = torch.cuda.mem_get_info(device)[1]
    bytes_per_page = page_bytes(cfg, dspark=dspark_enabled)

    kv_va_budget = total_memory
    row_va_budget = total_memory
    if core_storage is not None:
        remaining_va = (core_storage.DEVICE_BASE + core_storage.RESERVATION_BYTES) - core_storage._device_cursor
        if remaining_va < 2 * total_memory:
            usable_va = max(0, remaining_va - (512 << 20))
            kv_va_budget = min(total_memory, (usable_va * 3) // 4)
            row_va_budget = min(total_memory, usable_va // 4)

    spec_shapes = config.speculative_shapes if dspark_enabled else ()
    max_spec_tokens = max((b * w for b, w in spec_shapes), default=0)
    completion_tokens = config.completion_token_capacity

    with phase(progress, "Allocate Inkling-2-Mini K4V8 KV + local ring + sconv state"):
        pool = ContinuationPool.for_model(
            cfg,
            state_rows + 1,
            pages,
            device,
            prefill_chunk=config.prefill_chunk_size,
            dspark=dspark_enabled,
            storage=core_storage,
            maximum_pages=max(pages, kv_va_budget // bytes_per_page),
            maximum_rows=max(state_rows + 1, row_va_budget // layout.row_bytes),
            backed_slots=min(state_rows + 1, 1 + slots) if core_storage is not None else None,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=cfg.valid_vocabulary, capacity=slots)
        inputs = SingleTableBatchInputs.allocate(
            max(config.prefill_chunk_size, slots, max_spec_tokens), blocks, device, capacity=slots,
        )
        admission = AdmissionBuffers.allocate(device, vocab_size=cfg.valid_vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + completion_tokens), device=device)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)

        vision_inputs = vision_prefill = vision_state = None
        if vision_enabled:
            vision_inputs = VisionInputs.allocate(device)
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            vision_state = VisionState(
                inputs,
                vision_prefill,
                requests,
                image_token=IMAGE_TOKEN_ID,
                features=FEATURES,
                hidden=cfg.hidden,
                image_slots=config.image_concurrency,
            )
            # Move the 9 MiB feature arena into PersistentTensorArena (still in export_zero_ranges)
            # so zero > 1 MiB retained tensors sit in PyTorch's 20 MiB large-slab pool.
            old_arena = vision_state.arena
            new_arena = persistent_empty(old_arena.shape, old_arena.dtype, device)
            new_arena.zero_()
            vision_state.arena = new_arena
            del old_arena
            torch.cuda.empty_cache()
        if core_storage is not None:
            core_storage.seal_low_window()

        max_tokens = max(config.prefill_chunk_size, slots, max_spec_tokens)
        max_dequant_elems = 1024 * 1024
        ptq1_ws = PTQ1Workspace(
            device,
            max_tokens=max_tokens,
            max_k=max(
                cfg.hidden,
                cfg.num_heads * cfg.head_dim,
                cfg.intermediate,
                9216 if dspark_enabled else 0,
                4096 if vision_enabled else 0,
            ),
            max_dequant_elems=max_dequant_elems,
        )
        fi_ws = (
            FA2SM87Workspace(device, float_bytes=(576 << 10), int_bytes=(64 << 10))
            if (dspark_enabled or vision_enabled)
            else None
        )
        spec_rng = SpeculativeRngState.allocate(device, capacity=slots) if dspark_enabled else None
        draft_generation = torch.zeros_like(requests.generation) if dspark_enabled else None
        draft_offset = torch.zeros_like(requests.generation) if dspark_enabled else None

    identity_payload = {
        "architecture": cfg.architecture,
        "name": cfg.name,
        "expert_rotation": cfg.expert_rotation,
        "prefill_chunk_size": config.prefill_chunk_size,
        "dspark": dspark_enabled,
        "vision": vision_enabled,
        "vision_slots": config.image_concurrency if vision_enabled else 0,
        "vision_patches": PATCHES if vision_enabled else 0,
        "vision_features": FEATURES if vision_enabled else 0,
        "contract": "inkling2_mini.sm87.v6_q4_vision" if vision_enabled else "inkling2_mini.sm87.text.v5_k4v8_tc_opt",
    }
    if weights.layers and weights.layers[0].w13_q26 is not None:
        identity_payload["moe_weight_layout"] = "b4b_10"
        identity_payload["moe_b4_m2_imad"] = int(weights.moe_b4_m2_imad)
    identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()

    session = RecordedPreparationSession(
        compile_workers=config.compile_workers,
        autotune_effort=config.autotune_effort,
        lock_gpu_clocks=config.lock_gpu_clocks,
        device=device,
        checkpoint=identity,
        workload_schema="inkling2_mini",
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
        **({} if not vision_enabled else {**vision_inputs.buffers(), **vision_prefill.buffers()}),
    )

    prefill_sizes = (config.prefill_chunk_size,)
    batch_sizes = batch_capacities(config.max_active)
    forwards, signatures = {}, {}
    forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
    prefill_vision_fields = tuple(vision_prefill.buffers()) if vision_enabled else ()
    decode_inputs = tuple(f for f in forward_inputs if f not in ("token_ids", "query_lengths"))
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    graph_modes = (True,) if (dspark_enabled and config.mtp_only) else ((True, False) if dspark_enabled else (False,))

    total_graphs = (
        len(graph_modes) * (len(prefill_sizes) + len(batch_sizes) * 4)
        + (len(batch_sizes) if False in graph_modes else 0)
        + len(spec_shapes)
        + len(patches)
    )
    vision_owners: list[PreparedInkling2Vision] = []
    with phase(progress, "Construct Inkling-2-Mini graph catalog", total=total_graphs) as stage:
        def add(name, forward, kind, rows, tokens_count, fields, *, enabled=False):
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens_count, tuple(fields), speculation_enabled=enabled)
            stage.update(advance=1)

        for enabled in graph_modes:
            suffix = "-no-mtp" if (dspark_enabled and not enabled) else ""
            target_taps = cfg.draft.target_layers if (enabled and cfg.draft is not None) else ()

            for capacity in prefill_sizes:
                decoder = PreparedInkling2MiniDecoder(
                    weights, pool, tokens=capacity, rows=1, mode="prefill",
                    ptq1_ws=ptq1_ws, device=device, capture_target_layers=target_taps,
                    vision_state=vision_state,
                )
                batch = PreparedBatch(
                    inputs, requests, rows=1, tokens=capacity, mode="prefill", pool=pool,
                    validate_prefill=None if vision_state is None else vision_state.validate_prefill,
                )
                gen = PreparedGeneration(
                    decoder, batch, completion, frame, sequence,
                    vocabulary=cfg.valid_vocabulary, device=device, session=session, logits_dtype=torch.float32,
                    sampling_cls=_JetsonPreparedSampling,
                )
                if enabled:
                    ctx = PreparedDSparkContext(weights, pool, tokens=capacity, ptq1_ws=ptq1_ws, device=device)
                    gen = PreparedDSparkPrefill(gen, ctx, pool)
                add(
                    f"prefill{capacity}{suffix}",
                    gen,
                    "prefill",
                    1,
                    capacity,
                    (*forward_inputs, *prefill_vision_fields),
                    enabled=enabled,
                )

            if not enabled:
                for capacity in reversed(batch_sizes):
                    decoder = PreparedInkling2MiniDecoder(
                        weights, pool, tokens=capacity, rows=capacity, mode="decode", ptq1_ws=ptq1_ws, device=device,
                    )
                    batch = PreparedBatch(inputs, requests, rows=capacity, tokens=capacity, mode="decode", pool=pool)
                    gen = PreparedGeneration(
                        decoder, batch, completion, frame, sequence,
                        vocabulary=cfg.valid_vocabulary, device=device, session=session, logits_dtype=torch.float32,
                        sampling_cls=_JetsonPreparedSampling,
                    )
                    add(f"decode{capacity}", gen, "decode", capacity, 1, decode_inputs, enabled=False)

            for capacity in reversed(batch_sizes):
                decoder = PreparedInkling2MiniDecoder(
                    weights, pool, tokens=capacity, rows=capacity, mode="decode", ptq1_ws=ptq1_ws, device=device,
                )
                resume = PreparedResume(
                    decoder, requests, pool, inputs, completion, frame, sequence,
                    rows=capacity, vocabulary=cfg.valid_vocabulary, device=device, session=session, logits_dtype=torch.float32,
                    sampling_cls=_JetsonPreparedSampling,
                )
                add(f"resume{capacity}{suffix}", resume, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)

                for mode in ("init", "restore", "snapshot"):
                    maint = PreparedMaintenance(
                        mode, requests, pool, commands, inputs, completion, frame, sequence,
                        capacity=capacity, admission_buffers=admission, mtp=enabled,
                    )
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(f"{mode}{capacity}{suffix}", maint, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=enabled)

        if vision_enabled:
            assert cfg.vision is not None and weights.vision is not None and fi_ws is not None
            assert vision_inputs is not None and vision_state is not None
            vision_fields = (*vision_inputs.buffers(), "vision_feature_slot")
            for capacity in reversed(patches):
                encoder = PreparedInkling2Vision(
                    cfg.vision,
                    weights.vision,
                    capacity=capacity,
                    ptq1_ws=ptq1_ws,
                    fi_ws=fi_ws,
                    device=device,
                )
                vision_owners.append(encoder)
                vgen = PreparedVisionGeneration(encoder, vision_inputs, vision_state, completion, frame, sequence)
                add(f"vision{capacity}", vgen, "vision", 1, capacity, vision_fields, enabled=None)

        if dspark_enabled:
            assert fi_ws is not None and spec_rng is not None and draft_generation is not None and draft_offset is not None
            spec_inputs = tuple(f for f in forward_inputs if f != "token_ids")
            for b, w in sorted(spec_shapes, key=lambda shape: shape[0] * shape[1], reverse=True):
                op = PreparedDSparkRound(
                    weights, pool, requests, inputs, completion, frame, sequence,
                    batch=b, width=w, max_pages=blocks,
                    ptq1_ws=ptq1_ws, fi_ws=fi_ws,
                    rng=spec_rng, draft_generation=draft_generation, draft_offset=draft_offset,
                    device=device, session=session,
                )
                add(f"speculative{b}x{w}", op, "speculative", b, w, spec_inputs, enabled=True)

    with phase(progress, "Prepare and tune kernels") as stage:
        tuning = session.tune(show_progress=progress is not None, console=stage.console)

    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id

    peak_bytes = {}
    warmup_order = sorted(forwards, key=lambda n: signatures[n].kind == "vision", reverse=True)
    with phase(progress, "Warm up SM87 forwards", total=len(forwards)) as stage:
        with transient_ctx(), torch.cuda.stream(warm):
            for name in warmup_order:
                fn = forwards[name]
                pool.clear_for_preparation()
                torch.cuda.reset_peak_memory_stats(device)
                base_alloc = torch.cuda.memory_allocated(device)
                fn()
                warm.synchronize()
                peak_bytes[name] = max(0, torch.cuda.max_memory_allocated(device) - base_alloc)
                stage.update(advance=1)
    torch.cuda.empty_cache()
    release_unused()

    # Capture vision before prefill so vision's single ~42 MiB contiguous ViT arena
    # is allocated first in graph_pool and reused by prefill's smaller transient tensors.
    capture_order = tuple(
        sorted(
            forwards,
            key=lambda n: (
                signatures[n].kind == "vision",
                peak_bytes.get(n, 0),
                signatures[n].batch_capacity * signatures[n].token_capacity,
                signatures[n].kind == "prefill",
            ),
            reverse=True,
        )
    )

    graphs, compiled = capture_forwards(
        forwards,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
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
    release_unused()

    frontend_cfg = prepare_frontend_config(snapshot, vision=vision_enabled)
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
            vision=vision_enabled,
            image_slots=config.image_concurrency,
        ),
    )
    if dspark_enabled:
        server_config.update(
            speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity
            ),
            speculative_fixed_width=config.speculative_fixed_width,
        )

    free, total = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=0,
        world_size=1,
        device=config.device,
        weights_bytes=weights.allocated_bytes,
        mapped_host_bytes=0,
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
        vision_enabled=vision_enabled,
        **({} if vision_state is None else {"vision_feature_bytes": vision_state.arena.nbytes}),
    )

    scratch_zero_tensors = [
        *ptq1_ws.scratch_tensors(),
        *([] if fi_ws is None else list(fi_ws.scratch_tensors())),
        *[t for enc in vision_owners for t in enc.scratch_tensors()],
        *(() if vision_inputs is None else (vision_inputs.vision_pixel_values,)),
        *(() if vision_state is None else (vision_state.arena,)),
    ]
    rebuild_components = ["embed", "unembed", "embed_norm", "final_norm", "output_query", "cross_pass_queries_t"]
    if dspark_enabled:
        rebuild_components.append("dspark")
    if vision_enabled:
        rebuild_components.append("vision")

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
        close_resources=(),
        export_zero_ranges=(*completion.zero_ranges(), *storage_ranges(scratch_zero_tensors)),
        resources=(
            weights, pool, requests, inputs, admission, commands, completion,
            ptq1_ws, fi_ws, spec_rng, draft_generation, draft_offset,
            vision_inputs, vision_prefill, vision_state, *vision_owners,
            forwards, compiled, stream, graph_pool, session,
        ),
    )

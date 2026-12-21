# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare and export Inkling-2-Mini (PTQ1_0+FWHT128 QAD + Q4_0 + optional Q4_0 Vision + Q4_0 DSpark MTP)."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field, replace
import gc
import hashlib
import json
import math
from pathlib import Path
import statistics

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

from hyperflare_jetson_recipes.components.disk_embed import DiskQ4EmbedState
from hyperflare_jetson_recipes.components.fa2_sm87 import FA2SM87Workspace
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace
from hyperflare_jetson_recipes.components.runtime_helpers import (
    Metadata,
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
from .pool import (
    ContinuationPool,
    DEFAULT_DRAFT_GLOBAL_RING_LEN,
    DRAFT_KV_MODES,
    continuation_layout,
    page_bytes,
)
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

    offload_embed_disk: bool = param(
        False,
        flag="--offload-embed-disk",
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help=(
            "export model.llm.embed.weight (247 MiB Q4_0) as a native Helios IDENTITY NVFP4_E4M3_GLOBAL "
            "disk-backed EngramTable instead of keeping it resident in VRAM (100% bit-exact)"
        ),
    )

    embed_gpu_cache_slots: int = param(
        0,
        flag="--embed-gpu-cache-slots",
        group="advanced options",
        metavar="SLOTS",
        value_type=int,
        min_value=0,
        scope=ParameterScope.COMBINE,
        help=(
            "4-way set-associative GPU-resident Q4_0 embedding cache slots in front of --offload-embed-disk "
            "(0 = off, or power of 2 >= 4; e.g. 16384 = 20.3 MiB VRAM, saves ~227 MiB vs full resident)"
        ),
    )

    draft_kv_mode: str = param(
        "paged",
        flag="--draft-kv-mode",
        group="advanced options",
        metavar="MODE",
        value_type=str,
        scope=ParameterScope.COMBINE,
        help=(
            "DSpark draft KV placement: 'paged' (all 3 layers in global KV pages), "
            "'swa_ring' (100% bit-exact: local SWA layers {0,2} in per-row ring, global layer 1 paged; -18.2% page_bytes), "
            "'ring_all' (TV=0 target-exact: all 3 DSpark layers in per-row rings, omit draft_kv pages; -27.3% page_bytes)"
        ),
    )

    draft_global_ring_len: int = param(
        DEFAULT_DRAFT_GLOBAL_RING_LEN,
        flag="--draft-global-ring-len",
        group="advanced options",
        metavar="TOKENS",
        value_type=int,
        min_value=PAGE_TOKENS,
        scope=ParameterScope.COMBINE,
        help=f"ring buffer length (multiple of {PAGE_TOKENS}) for DSpark global layer 1 in --draft-kv-mode ring_all",
    )

    tailskip: str = param(
        "off",
        flag="--tailskip",
        group="advanced options",
        choices=("off", "auto", "on"),
        scope=ParameterScope.COMBINE,
        requires_speculation=True,
        default_label="off",
        help=(
            "prune low-survival speculative verification tails via causal confidence cutoff "
            "(auto calibrates from same-graph verify latency at floor max(min_l, 2))"
        ),
        status_label=lambda v: f"tailskip ({v})" if v != "off" else None,
    )

    tailskip_min_survival: float | None = param(
        None,
        flag="--tailskip-min-survival",
        value_type=float,
        min_value=0.0,
        max_value=1.0,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        requires_speculation=True,
        help="explicit cumulative survival cutoff in (0, 1] for --tailskip on",
    )

    tailskip_min_l: int = param(
        2,
        flag="--tailskip-min-l",
        value_type=int,
        min_value=1,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        requires_speculation=True,
        help="minimum admitted speculative token length per active lane before TailSkip pruning",
    )

    tailskip_publish_confidence: bool = param(
        False,
        flag="--tailskip-publish-confidence",
        group="advanced options",
        scope=ParameterScope.COMBINE,
        requires_speculation=True,
        default_label="off",
        help=(
            "publish proposal_confidence with -1.0 economic-cut sentinels (requires a Flare runtime "
            "with flare-local-inference#93; omit for unmodified stock flare run)"
        ),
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
        if int(resolved.embed_gpu_cache_slots) != 0:
            if not resolved.offload_embed_disk:
                raise UsageError("--embed-gpu-cache-slots requires --offload-embed-disk")
            s = int(resolved.embed_gpu_cache_slots)
            if s < 4 or (s & (s - 1)) != 0:
                raise UsageError(f"--embed-gpu-cache-slots must be 0 or a power of 2 >= 4, got {s}")
        if resolved.draft_kv_mode not in DRAFT_KV_MODES:
            raise UsageError(
                f"unsupported --draft-kv-mode {resolved.draft_kv_mode!r}; expected one of {DRAFT_KV_MODES}"
            )
        if int(resolved.draft_global_ring_len) <= 0 or int(resolved.draft_global_ring_len) % PAGE_TOKENS != 0:
            raise UsageError(
                f"--draft-global-ring-len must be a positive multiple of {PAGE_TOKENS}, got {resolved.draft_global_ring_len}"
            )
        if resolved.tailskip not in ("off", "auto", "on"):
            raise UsageError(f"unsupported --tailskip {resolved.tailskip!r}; expected 'off', 'auto', or 'on'")
        if resolved.tailskip_min_survival is not None:
            if not (math.isfinite(resolved.tailskip_min_survival) and 0.0 < resolved.tailskip_min_survival <= 1.0):
                raise UsageError("--tailskip-min-survival must be finite and in (0.0, 1.0]")
            if resolved.tailskip != "on":
                raise UsageError("--tailskip-min-survival requires --tailskip on")
        if type(resolved.tailskip_min_l) is not int or resolved.tailskip_min_l < 1:
            raise UsageError("--tailskip-min-l must be an integer >= 1")
        drafting = resolved.speculation is not None and resolved.speculation.draft_tokens > 0
        if resolved.tailskip != "off" and not drafting:
            raise UsageError("--tailskip requires positive DSpark draft depth (--mtp-draft-tokens >= 1)")
        return resolved

    def adjust_rank_costs(self, costs, context):
        costs = super().adjust_rank_costs(costs, context)
        chunk = context.root.prefill_chunk
        extra_ring_bytes = 40 * (chunk - 128) * 1600
        extra_graph_bytes = 0
        if chunk >= 1024:
            extra_graph_bytes = 48 << 20
        elif chunk >= 768:
            extra_graph_bytes = 36 << 20
        elif chunk >= 512:
            # H1_BF16 + v6 fused W13 (no inter_sorted) covers M=512 transient scratch cleanly.
            extra_graph_bytes = 24 << 20
        elif chunk >= 384:
            extra_graph_bytes = 16 << 20
        page_delta = 0
        if context.root.speculation is not None:
            mode = self.draft_kv_mode
            draft_page_layer_bytes = PAGE_TOKENS * 8 * (64 + 8 + 128)  # 204,800 B per K4V8 DSpark layer
            ring_local_len = max(1024, ((chunk + PAGE_TOKENS - 1) // PAGE_TOKENS) * PAGE_TOKENS)
            if mode == "swa_ring":
                # Move 2 local DSpark layers out of global pages (-409.6 KB/page) into per-row ring (+2*ring_local_len*1600 - 409.6 KB).
                page_delta = -2 * draft_page_layer_bytes
                extra_ring_bytes += 2 * ring_local_len * 1600 - 2 * draft_page_layer_bytes
            elif mode == "ring_all":
                # Move all 3 DSpark layers out of global pages (-614.4 KB/page) into per-row rings.
                ring_global_len = max(int(self.draft_global_ring_len), ring_local_len)
                page_delta = -3 * draft_page_layer_bytes
                extra_ring_bytes += (2 * ring_local_len + ring_global_len) * 1600 - 3 * draft_page_layer_bytes
        if extra_ring_bytes == 0 and extra_graph_bytes == 0 and page_delta == 0:
            return costs
        return replace(
            costs,
            state_row_bytes=costs.state_row_bytes + extra_ring_bytes,
            page_bytes=costs.page_bytes + page_delta,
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


_SPARSE_SPECULATIVE_WIDTHS = (1, 2, 4, 6, 8)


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

    @property
    def tailskip(self) -> str:
        return self.parameters.tailskip

    @property
    def tailskip_min_survival(self) -> float | None:
        return self.parameters.tailskip_min_survival

    @property
    def tailskip_min_l(self) -> int:
        return self.parameters.tailskip_min_l


def derive_tailskip_cutoff(t_floor_ms: float, t_full_ms: float, steps: int = 6) -> float | None:
    """Derive a causal survival cutoff from paired same-graph verify timings.

    Returns ``None`` (AUTO-OFF, unmodified stock graph) for invalid or non-finite timings
    and on flat or low-slope hardware where skipping dead verify rows does not save enough
    time to justify pruning.
    """
    if type(steps) is not int or steps < 1:
        return None
    if not (math.isfinite(t_floor_ms) and math.isfinite(t_full_ms)):
        return None
    if not (t_floor_ms > 0.0 and t_full_ms > 0.0):
        return None
    slope_ratio = t_full_ms / t_floor_ms
    delta_t_ms = (t_full_ms - t_floor_ms) / float(steps)
    t_typ_ms = 0.5 * (t_full_ms + t_floor_ms)
    if slope_ratio < 1.15 or delta_t_ms < 0.40 or (delta_t_ms / t_typ_ms) < 0.025:
        return None
    return round(min(max(2.0 * (delta_t_ms / t_typ_ms), 0.08), 0.22), 4)


def _calibrate_tailskip_cutoff(
    forwards,
    *,
    config: PreparationConfig,
    cfg: Inkling2MiniConfig,
    blocks: int,
    device: torch.device,
    pool: ContinuationPool,
    core_storage=None,
    progress=None,
) -> float | None:
    """Configure or auto-calibrate TailSkip across prepared DSpark speculative rounds.

    In ``auto`` mode, captures one disposable ``B=1`` verify CUDA graph strictly inside
    ``core_storage.transient()`` + local ``MemPool`` so zero calibration bytes leak into
    ``graph_pool``, measures paired same-graph latency at ``min_l_cal = max(min_l, 2)``
    versus ``p_cal = max(speculative_widths)`` using distinct token IDs so MoE routing
    activates realistic expert unions, and configures all speculative rounds accordingly.
    """
    def _emit(msg: str) -> None:
        if progress is not None:
            progress(msg)
        else:
            print(msg, flush=True)

    if config.tailskip == "off":
        return None
    rounds = [f for f in forwards.values() if isinstance(f, PreparedDSparkRound)]
    if not rounds:
        raise ValueError(f"--tailskip {config.tailskip} found no prepared DSpark speculative rounds")

    if config.tailskip == "on":
        cutoff = 0.15 if config.tailskip_min_survival is None else float(config.tailskip_min_survival)
        for op in rounds:
            op.set_tailskip(cutoff, config.tailskip_min_l)
        _emit(f"TailSkip explicit ON: min_survival={cutoff:.4f} min_l={config.tailskip_min_l}")
        return cutoff

    min_l_cal = max(int(config.tailskip_min_l), 2)
    b1 = [op for op in rounds if op.batch == 1 and op.width > min_l_cal]
    if not b1:
        _emit(
            f"TailSkip auto-calibration skipped (no B=1 speculative round with width > {min_l_cal}) "
            "-> AUTO-OFF (unmodified stock graph)"
        )
        return None

    cand = next((op for op in b1 if op.width == 8), None) or max(b1, key=lambda op: op.width)
    p_cal = int(cand.width)
    steps = p_cal - min_l_cal
    verify_decoder = cand.target_decoder
    transient_ctx = nullcontext() if core_storage is None else core_storage.transient()
    cal_stream = _warmup_stream(device)

    def _run_calibration() -> tuple[float, float, float, float]:
        from hyperflare_jetson_recipes.components.inkling2_sm87 import bf16_linear, op_dspark_recurrent_gate
        from hyperflare_jetson_recipes.components.pq2_q8_linear import (
            op_q4_0_folded_head_add_softcap_fp32,
            op_q4_0_folded_head_top64_fp32,
            q4_0_embedding,
        )
        from ignition.components.sampling import RUNNING

        prev_active_m = verify_decoder.enable_verify_active_m
        verify_decoder.enable_verify_active_m = True

        # Save row-0 request & input fields mutated only during disposable full-round calibration.
        req = cand.requests
        inp = cand.inputs
        saved_req = (
            req.status[:1].clone(),
            req.generation[:1].clone(),
            req.parameters[:1].clone(),
            req.top_k[:1].clone(),
        )
        saved_inp = (
            inp.row_slot_ids[:1].clone(),
            inp.row_generations[:1].clone(),
            inp.live_rows.clone(),
            inp.query_lengths[:1].clone(),
        )
        try:
            # Distinct non-degenerate token IDs + nonzero context position so all K_top=8
            # experts per token route realistically (avoiding collapsed identical-token routing).
            full_tokens = torch.tensor(
                [(100 + 997 * i) % cfg.valid_vocabulary for i in range(p_cal)],
                dtype=torch.int64,
                device=device,
            )
            starts = torch.tensor([64], dtype=torch.int64, device=device)
            lengths = torch.tensor([p_cal], dtype=torch.int32, device=device)
            query_start_loc = torch.tensor([0, p_cal], dtype=torch.int32, device=device)
            live_counts = torch.tensor([p_cal, 1], dtype=torch.int32, device=device)
            state_rows = torch.tensor([1], dtype=torch.int64, device=device)
            requests_idx = torch.zeros((p_cal,), dtype=torch.int64, device=device)
            sample_indices = torch.arange(p_cal, dtype=torch.int64, device=device)
            positions = (64 + sample_indices).to(torch.int64)
            page_table = torch.full((1, blocks), -1, dtype=torch.int32, device=device)
            page_table[0, 0] = 0
            if blocks > 1:
                page_table[0, 1] = 1
            token_ids = full_tokens.clone()
            cal_meta = Metadata(
                token_ids=token_ids,
                sample_indices=sample_indices,
                query_start_loc=query_start_loc,
                state_rows=state_rows,
                starts=starts,
                lengths=lengths,
                requests=requests_idx,
                positions=positions,
                page_table=page_table,
                token_page_table=page_table.expand(p_cal, -1),
                live_counts=live_counts,
                max_query_tokens=p_cal,
            )

            floor_lengths = torch.tensor([min_l_cal], dtype=torch.int32, device=device)
            full_lengths = torch.tensor([p_cal], dtype=torch.int32, device=device)
            floor_cu = torch.tensor([0, min_l_cal], dtype=torch.int32, device=device)
            full_cu = torch.tensor([0, p_cal], dtype=torch.int32, device=device)
            floor_live = torch.tensor([min_l_cal, 1], dtype=torch.int32, device=device)
            full_live = torch.tensor([p_cal, 1], dtype=torch.int32, device=device)
            floor_pos = torch.where(sample_indices < min_l_cal, 64 + sample_indices, -1).to(torch.int64)
            full_pos = (64 + sample_indices).to(torch.int64)
            floor_toks = torch.where(sample_indices < min_l_cal, full_tokens, 0).to(torch.int64)

            def _set_verify_len(is_full: bool) -> None:
                lengths.copy_(full_lengths if is_full else floor_lengths)
                query_start_loc.copy_(full_cu if is_full else floor_cu)
                live_counts.copy_(full_live if is_full else floor_live)
                positions.copy_(full_pos if is_full else floor_pos)
                token_ids.copy_(full_tokens if is_full else floor_toks)

            def _time_disposable(step_fn, set_len_fn) -> tuple[float, float]:
                g = None
                mp = torch.cuda.MemPool()
                try:
                    set_len_fn(True)
                    torch.cuda.synchronize(device)
                    with torch.cuda.stream(cal_stream):
                        step_fn()
                        verify_decoder.last_auxiliary = None
                    cal_stream.synchronize()

                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=mp.id, stream=cal_stream):
                        step_fn()
                    verify_decoder.last_auxiliary = None
                    cal_stream.synchronize()

                    for _ in range(5):
                        for is_full in (False, True):
                            with torch.cuda.stream(cal_stream):
                                set_len_fn(is_full)
                                g.replay()
                            cal_stream.synchronize()

                    floor_samples: list[float] = []
                    full_samples: list[float] = []
                    ev_start = torch.cuda.Event(enable_timing=True)
                    ev_end = torch.cuda.Event(enable_timing=True)
                    for pair_idx in range(15):
                        order = (False, True) if (pair_idx & 1) == 0 else (True, False)
                        for is_full in order:
                            with torch.cuda.stream(cal_stream):
                                set_len_fn(is_full)
                                ev_start.record(cal_stream)
                                g.replay()
                                ev_end.record(cal_stream)
                            ev_end.synchronize()
                            ms = float(ev_start.elapsed_time(ev_end))
                            (full_samples if is_full else floor_samples).append(ms)
                    return float(statistics.median(floor_samples)), float(statistics.median(full_samples))
                finally:
                    verify_decoder.last_auxiliary = None
                    torch.cuda.synchronize(device)
                    if g is not None:
                        g.reset()
                        del g
                    del mp
                    torch.cuda.empty_cache()

            # 1. Verify-decoder-only baseline slope (pass realistic random distinct rows when --offload-embed-disk is active
            #    so MoE routing spreads across distinct experts rather than collapsing all tokens onto the same 8 experts).
            if cand.weights.embed is None:
                _cal_gen = torch.Generator(device="cpu").manual_seed(1337)
                cal_verify_embed = (torch.randn((p_cal, cfg.hidden), generator=_cal_gen, dtype=torch.float32) * 0.1).to(
                    device=device, dtype=torch.bfloat16
                )
                cal_draft_embed = cal_verify_embed[:1].contiguous()
            else:
                cal_verify_embed = None
                cal_draft_embed = None
            t_verify_floor, t_verify_full = _time_disposable(
                lambda: verify_decoder(cal_meta, return_verify_extras=False, precomputed_embed=cal_verify_embed),
                _set_verify_len,
            )

            # 2. True end-to-end B=1 speculative round slope (draft backbone + online folded_head/proposal + verify + target_dist).
            assert cand.draft is not None and cand.weights.dspark is not None
            dc = cand.dc
            rec = cand.weights.dspark.recurrent
            V = cfg.valid_vocabulary
            H = cfg.hidden
            blk = dc.block_size
            softcap = float(cfg.final_logit_softcapping)

            req.status[:1].fill_(RUNNING)
            req.generation[:1].fill_(1)
            req.parameters[:1].zero_()
            req.parameters[0, 0] = 1.0  # temperature
            req.parameters[0, 1] = 1.0  # top_p
            req.parameters[0, 3] = 1.0  # repetition
            req.top_k[:1].zero_()
            inp.row_slot_ids[:1].zero_()
            inp.row_generations[:1].fill_(1)
            inp.live_rows.fill_(1)
            inp.query_lengths[:1].fill_(p_cal)

            draft_inputs = torch.zeros((1, blk), dtype=torch.int64, device=device)
            draft_inputs[0, 0] = full_tokens[0]
            draft_meta = Metadata.pack(
                starts,
                torch.tensor([blk], dtype=torch.int32, device=device),
                state_rows,
                page_table,
                draft_inputs,
                inp.live_rows,
                token_capacity=blk,
                sample_count=blk,
                max_query_tokens=blk,
            )
            cal_keep_flags = tuple(
                torch.ones((1,), dtype=torch.int32, device=device) for _ in range(p_cal - 1)
            )
            one_i32 = torch.ones((1,), dtype=torch.int32, device=device)
            zero_i32 = torch.zeros((1,), dtype=torch.int32, device=device)
            cal_seed = torch.tensor([12345], dtype=torch.int64, device=device)
            cal_off = torch.zeros((1,), dtype=torch.int64, device=device)
            cal_sampled = torch.zeros((1,), dtype=torch.int64, device=device)
            cal_drafts = torch.zeros((1, p_cal - 1), dtype=torch.int64, device=device)
            cal_probs = torch.empty((1, p_cal - 1, V), dtype=torch.float32, device=device)

            def _set_full_round_len(is_full: bool) -> None:
                _set_verify_len(is_full)
                inp.query_lengths[:1].copy_(full_lengths if is_full else floor_lengths)
                active_drafts = (p_cal - 1) if is_full else (min_l_cal - 1)
                for idx, kf in enumerate(cal_keep_flags):
                    kf.copy_(one_i32 if idx < active_drafts else zero_i32)

            def _full_round_cal_step() -> None:
                base_logits, pos_hidden, rnn_ctx = cand.draft(draft_meta, precomputed_pending_embed=cal_draft_embed)
                rnn_state = torch.zeros((1, dc.markov_rank), dtype=torch.bfloat16, device=device)
                markov_token = full_tokens[:1]
                prop_scratch = {
                    name: torch.empty(shape, dtype=dtype, device=device)
                    for name, (shape, dtype) in cand.proposals[0].layout.items()
                    if name != "probabilities"
                }
                rnn_ctx_rep = rnn_ctx[:, None, :].expand(1, p_cal - 1, H)
                fixed_all = bf16_linear(
                    torch.cat((pos_hidden, rnn_ctx_rep), dim=-1).reshape(p_cal - 1, 2 * H),
                    rec.context_weight,
                    bias=rec.bias,
                    fp32_out=True,
                ).view(1, p_cal - 1, -1)
                step_logits = torch.empty((1, 1, V), dtype=torch.float32, device=device)
                if cand._use_top64_shortlist:
                    top64_scratch = torch.empty((1, 2050), dtype=torch.int32, device=device)
                    top64_cand_keys = torch.empty((1, 2048), dtype=torch.int64, device=device)
                    top64_cand_vals = torch.empty((1, 2048), dtype=torch.float32, device=device)
                    shortlist_scores = torch.zeros((1, 64), dtype=torch.float32, device=device)
                    shortlist_ids = torch.zeros((1, 64), dtype=torch.int64, device=device)
                for idx, proposal in enumerate(cand.proposals):
                    kf = cal_keep_flags[idx]
                    emb = q4_0_embedding(
                        rec.embedding.qs, rec.embedding.scales, markov_token.to(torch.int32),
                        vocab_size=V, hidden_size=dc.markov_rank,
                    )
                    dyn = bf16_linear(torch.cat((rnn_state, emb), dim=-1), rec.state_weight, fp32_out=True)
                    ns = torch.empty_like(rnn_state)
                    lat = torch.empty_like(rnn_state)
                    op_dspark_recurrent_gate(dyn, fixed_all[:, idx].contiguous(), rnn_state, ns, lat)
                    rnn_state = ns
                    prop_scratch["probabilities"] = cal_probs[:, idx : idx + 1]
                    if cand._use_top64_shortlist:
                        op_q4_0_folded_head_top64_fp32(
                            rec.folded_head.qs, rec.folded_head.scales, lat, rec.folded_bias,
                            base_logits[:, idx].contiguous(), step_logits.view(1, V),
                            top64_scratch, top64_cand_keys, top64_cand_vals,
                            shortlist_scores, shortlist_ids, softcap, d_keep=kf,
                        )
                        proposal.run(
                            prop_scratch,
                            shortlist_scores=shortlist_scores,
                            shortlist_ids=shortlist_ids,
                            candidates=cal_drafts,
                            seed=cal_seed,
                            offset=cal_off + 4 * idx,
                            sampled=cal_sampled,
                            d_keep=kf,
                        )
                    else:
                        if dc.markov_rank == 256:
                            op_q4_0_folded_head_add_softcap_fp32(
                                rec.folded_head.qs, rec.folded_head.scales, lat, rec.folded_bias,
                                base_logits[:, idx].contiguous(), step_logits.view(1, V), softcap,
                                d_keep=kf,
                            )
                        proposal.run(
                            prop_scratch,
                            step_logits,
                            candidates=cal_drafts,
                            seed=cal_seed,
                            offset=cal_off + 4 * idx,
                            sampled=cal_sampled,
                            d_keep=kf,
                        )
                    cal_drafts[:, idx].copy_(cal_sampled)
                    markov_token = cal_sampled.clone()
                if cand._use_top64_shortlist:
                    del top64_scratch, top64_cand_keys, top64_cand_vals, shortlist_scores, shortlist_ids
                del step_logits, prop_scratch, base_logits, pos_hidden, rnn_ctx, rnn_state, fixed_all, rnn_ctx_rep

                _, logits = verify_decoder(cal_meta, return_verify_extras=False, precomputed_embed=cal_verify_embed)
                target_scratch = cand._role_scratch("target", device)
                cand.target_dist.run(
                    target_scratch,
                    logits.view(1, p_cal, V),
                    candidates=cal_drafts,
                    token_limits=lengths,
                    d_active_m=lengths,
                )
                del target_scratch, logits

            t_round_floor, t_round_full = _time_disposable(_full_round_cal_step, _set_full_round_len)
            return t_round_floor, t_round_full, t_verify_floor, t_verify_full
        finally:
            req.status[:1].copy_(saved_req[0])
            req.generation[:1].copy_(saved_req[1])
            req.parameters[:1].copy_(saved_req[2])
            req.top_k[:1].copy_(saved_req[3])
            inp.row_slot_ids[:1].copy_(saved_inp[0])
            inp.row_generations[:1].copy_(saved_inp[1])
            inp.live_rows.copy_(saved_inp[2])
            inp.query_lengths[:1].copy_(saved_inp[3])
            verify_decoder.enable_verify_active_m = prev_active_m
            verify_decoder.last_auxiliary = None
            torch.cuda.synchronize(device)

    pool.clear_for_preparation()
    try:
        with torch.no_grad(), transient_ctx:
            t_floor_ms, t_full_ms, t_v_floor_ms, t_v_full_ms = _run_calibration()
            gc.collect()
    finally:
        pool.clear_for_preparation()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

    cutoff = derive_tailskip_cutoff(t_floor_ms, t_full_ms, steps=steps)
    for op in rounds:
        op.set_tailskip(cutoff, config.tailskip_min_l)
    slope = (t_full_ms / t_floor_ms) if (math.isfinite(t_floor_ms) and t_floor_ms > 0.0) else 0.0
    dt = (t_full_ms - t_floor_ms) / float(steps) if (math.isfinite(t_floor_ms) and math.isfinite(t_full_ms)) else 0.0
    v_slope = (t_v_full_ms / t_v_floor_ms) if (math.isfinite(t_v_floor_ms) and t_v_floor_ms > 0.0) else 0.0
    v_dt = (t_v_full_ms - t_v_floor_ms) / float(steps) if (math.isfinite(t_v_floor_ms) and math.isfinite(t_v_full_ms)) else 0.0
    status = (
        f"AUTO-ON min_survival={cutoff:.4f} min_l={config.tailskip_min_l}"
        if cutoff is not None
        else "AUTO-OFF (unmodified stock graph)"
    )
    _emit(
        f"TailSkip auto-calibration (P={p_cal}, L={min_l_cal}->{p_cal}): "
        f"full_round {t_floor_ms:.2f}->{t_full_ms:.2f}ms (slope={slope:.2f}x, delta_t={dt:.2f}ms/tok), "
        f"verify_only {t_v_floor_ms:.2f}->{t_v_full_ms:.2f}ms (slope={v_slope:.2f}x, delta_t={v_dt:.2f}ms/tok) "
        f"-> {status}"
    )
    return cutoff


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
    offload_embed_disk = bool(config.parameters.offload_embed_disk)
    embed_gpu_cache_slots = int(config.parameters.embed_gpu_cache_slots)
    draft_kv_mode = str(config.parameters.draft_kv_mode)
    draft_global_ring_len = int(config.parameters.draft_global_ring_len)

    with phase(progress, "Load Inkling-2-Mini PTQ1_0+FWHT128 & Q4_0 weights"), transient_ctx():
        weights = Inkling2MiniWeights.load(
            snapshot,
            device,
            load_dspark=dspark_enabled,
            load_vision=vision_enabled,
            moe_layout=moe_layout,
            moe_b4_m2_imad=moe_b4_m2_imad,
            offload_embed_disk=offload_embed_disk,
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
    layout = continuation_layout(
        cfg,
        prefill_chunk=config.prefill_chunk_size,
        dspark=dspark_enabled,
        draft_kv_mode=draft_kv_mode,
        draft_global_ring_len=draft_global_ring_len,
    )
    snapshots = max(1, config.snapshot_budget_bytes // layout.row_bytes)
    state_rows = slots + snapshots

    pages = config.minimum_pages
    total_memory = torch.cuda.mem_get_info(device)[1]
    bytes_per_page = page_bytes(
        cfg,
        dspark=dspark_enabled,
        draft_kv_mode=draft_kv_mode,
        prefill_chunk=config.prefill_chunk_size,
        draft_global_ring_len=draft_global_ring_len,
    )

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
            draft_kv_mode=draft_kv_mode,
            draft_global_ring_len=draft_global_ring_len,
            storage=core_storage,
            maximum_pages=max(pages, kv_va_budget // bytes_per_page),
            maximum_rows=max(state_rows + 1, row_va_budget // layout.row_bytes),
            backed_slots=min(state_rows + 1, 1 + slots) if core_storage is not None else None,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=cfg.valid_vocabulary, capacity=slots)
        max_tokens = max(config.prefill_chunk_size, slots, max_spec_tokens)
        inputs = SingleTableBatchInputs.allocate(
            max_tokens, blocks, device, capacity=slots,
        )
        admission = AdmissionBuffers.allocate(device, vocab_size=cfg.valid_vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + completion_tokens), device=device)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        disk_embed: DiskQ4EmbedState | None = None
        if offload_embed_disk:
            assert weights.embed_core_data is not None
            disk_embed = DiskQ4EmbedState.allocate(
                cfg.valid_vocabulary,
                cfg.hidden,
                max_tokens,
                device,
                frame=frame,
                dspark=dspark_enabled,
                host_allocator=None if core_storage is None else core_storage.host_allocate,
                core_data=weights.embed_core_data,
                gpu_cache_slots=embed_gpu_cache_slots,
            )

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
    if offload_embed_disk:
        identity_payload["offload_embed_disk"] = True
        if embed_gpu_cache_slots > 0:
            identity_payload["embed_gpu_cache_slots"] = embed_gpu_cache_slots
    if draft_kv_mode != "paged":
        identity_payload["draft_kv_mode"] = draft_kv_mode
        if draft_kv_mode == "ring_all":
            identity_payload["draft_global_ring_len"] = draft_global_ring_len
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
        **({} if disk_embed is None else disk_embed.buffers()),
        **({} if not vision_enabled else {**vision_inputs.buffers(), **vision_prefill.buffers()}),
    )

    # Export hybrid prefill ladder largest-first so smaller buckets reuse graph_pool slabs with zero fragmentation.
    if config.prefill_chunk_size > 512:
        prefill_sizes = (config.prefill_chunk_size, 128)
    elif config.prefill_chunk_size >= 512:
        prefill_sizes = (config.prefill_chunk_size, 64)
    else:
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
                    vision_state=vision_state, disk_embed=disk_embed, sequence=sequence,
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
                        weights, pool, tokens=capacity, rows=capacity, mode="decode",
                        ptq1_ws=ptq1_ws, device=device, disk_embed=disk_embed, sequence=sequence,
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
                    device=device, session=session, disk_embed=disk_embed,
                    support_tailskip_early_exit=(config.tailskip != "off"),
                )
                add(f"speculative{b}x{w}", op, "speculative", b, w, spec_inputs, enabled=True)

    with phase(progress, "Prepare and tune kernels") as stage:
        if getattr(session, "_recorded_requests", True):
            tuning = session.tune(show_progress=progress is not None, console=stage.console)
        else:
            # Inkling-2-Mini uses custom SM87 CUDA extensions with zero b12x tuning requests.
            session._tune_status = "ready"
            tuning = {}

    tailskip_cutoff = None
    if dspark_enabled and config.tailskip != "off":
        with phase(progress, "Calibrate TailSkip cutoff"):
            tailskip_cutoff = _calibrate_tailskip_cutoff(
                forwards,
                config=config,
                cfg=cfg,
                blocks=blocks,
                device=device,
                pool=pool,
                core_storage=core_storage,
                progress=progress,
            )
        if tailskip_cutoff is not None:
            if completion_tokens > 1:
                publish_conf = bool(config.parameters.tailskip_publish_confidence)
                proposal_confidence = (
                    torch.zeros((2, slots, completion_tokens - 1), dtype=torch.float32, device=device)
                    if publish_conf
                    else None
                )
                if proposal_confidence is not None:
                    buffers["proposal_confidence"] = proposal_confidence
                for name, op in forwards.items():
                    if isinstance(op, PreparedDSparkRound) and op.width > 1:
                        op.set_tailskip(
                            tailskip_cutoff,
                            config.tailskip_min_l,
                            proposal_confidence=proposal_confidence,
                        )
                        if publish_conf:
                            signatures[name] = replace(signatures[name], confidence_width=op.width - 1)
            identity_payload["tailskip"] = {
                "mode": config.tailskip,
                "cutoff": tailskip_cutoff,
                "min_l": config.tailskip_min_l,
            }
            identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()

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
            embedding_tables=() if disk_embed is None else disk_embed.table_indices,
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

    offloaded_embed_bytes = (
        0
        if weights.embed_core_data is None
        else int(weights.embed_core_data.qs_nbytes + weights.embed_core_data.scales_nbytes)
    )
    free, total = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=0,
        world_size=1,
        device=config.device,
        weights_bytes=weights.allocated_bytes,
        mapped_host_bytes=0,
        offloaded_bytes=offloaded_embed_bytes,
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
        **(
            {}
            if disk_embed is None or disk_embed.gpu_cache is None
            else {
                "embed_gpu_cache_slots": disk_embed.gpu_cache.slots,
                "embed_gpu_cache_bytes": disk_embed.gpu_cache.nbytes,
            }
        ),
        **(
            {}
            if tailskip_cutoff is None
            else {
                "tailskip_mode": config.tailskip,
                "tailskip_cutoff": tailskip_cutoff,
                "tailskip_min_l": config.tailskip_min_l,
            }
        ),
    )

    scratch_zero_tensors = [
        *ptq1_ws.scratch_tensors(),
        *([] if fi_ws is None else list(fi_ws.scratch_tensors())),
        *[t for enc in vision_owners for t in enc.scratch_tensors()],
        *(() if vision_inputs is None else (vision_inputs.vision_pixel_values,)),
        *(() if vision_state is None else (vision_state.arena,)),
        *(() if disk_embed is None else disk_embed.zero_tensors()),
    ]
    rebuild_components = ["unembed", "embed_norm", "final_norm", "output_query", "cross_pass_queries_t"]
    if weights.embed is not None:
        rebuild_components.insert(0, "embed")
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
        core_data=disk_embed,
        export_events=None if disk_embed is None else disk_embed.events(),
        embedding_catalog=None if disk_embed is None else disk_embed.resident_catalog(),
        export_zero_ranges=(*completion.zero_ranges(), *storage_ranges(scratch_zero_tensors)),
        resources=(
            weights, pool, requests, inputs, admission, commands, completion,
            ptq1_ws, fi_ws, spec_rng, draft_generation, draft_offset,
            disk_embed, vision_inputs, vision_prefill, vision_state, *vision_owners,
            forwards, compiled, stream, graph_pool, session,
        ),
    )

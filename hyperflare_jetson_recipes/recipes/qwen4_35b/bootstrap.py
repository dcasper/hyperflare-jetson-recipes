# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare and export multi-rank PP=2 / PP=3 Qwen4-35B-A3B on Jetson SM87 (+ Disk PLE + Native MTP)."""

from __future__ import annotations

import os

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
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.parameters import ParameterContext, ParameterScope, RecipeParameters, param
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import _seed_warmup_workspaces, _warmup_stream, capture_forwards
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import prepare_frontend
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from hyperflare_jetson_recipes.components.fa2_sm87 import FA2SM87Workspace
from hyperflare_jetson_recipes.components.image_specs import QWEN4_IMAGE_SPEC
from hyperflare_jetson_recipes.components.nvfp4_moe import NVFP4Workspace
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace
from hyperflare_jetson_recipes.components.roce_sm87 import SM87PPBridge
from hyperflare_jetson_recipes.components.runtime_helpers import (
    BatchInputs,
    PreparedBatch,
    PreparedGeneration,
    PreparedMaintenance,
    PreparedResume,
    RotaryBatchInputs,
    RotaryMTPBatchInputs,
    SingleTableBatchInputs,
    _JetsonPreparedSampling,
)
from hyperflare_jetson_recipes.components.speculation import SpeculativeRngState
from hyperflare_jetson_recipes.recipes.inkling2_mini_nvfp4.dspark_pp import (
    PreparedPeerGeneration,
    PreparedPeerResume,
)
from hyperflare_jetson_recipes.recipes.ternary_bonsai.tokenizer_export import materialize_gguf_frontend_assets

from .config import PAGE_TOKENS, find_main_gguf, is_safetensors_checkpoint, load_config
from .contract import prepare_contract
from .decoder import PreparedQwen4Decoder
from .dflash2 import (
    PreparedQwen4DFlash2Context,
    PreparedQwen4DFlash2Prefill,
    PreparedQwen4DFlash2Round,
    PreparedQwen4PeerDFlash2Round,
    Qwen4DFlash2Config,
    Qwen4DFlash2KVState,
)
from .disk_ple import DiskPLECoreData, DiskPLEState
from .mtp import (
    PreparedQwen4MTP,
    PreparedQwen4MTPRound,
    PreparedQwen4PeerMTPRound,
    PreparedQwen4SpeculativePrefill,
)
from .pipespec import (
    PipeSpecState,
    PreparedQwen4PeerPipeSpecTick,
    PreparedQwen4PipeSpecTick,
)
from .pool import ShardedQwen4Pool, continuation_layout, page_bytes
from .vision import (
    FEATURES as VISION_FEATURES,
    PATCH_CAPACITIES as VISION_PATCH_CAPACITIES,
    PATCHES as VISION_PATCHES,
    PreparedQwen4Vision,
    PreparedQwen4VisionGeneration,
    VisionInputs,
)
from .weights import Qwen4Weights


@dataclass(frozen=True)
class Qwen4Parameters(RecipeParameters):
    moe_quant: str = param(
        "auto",
        flag="--moe-quant",
        group="advanced options",
        metavar="MODE",
        value_type=str,
        scope=ParameterScope.COMBINE,
        help="MoE expert packing format: auto (q2 for PP=2, nvfp4+q3 for PP=3), q2, q3, or nvfp4",
    )
    ple_dir: str = param(
        "auto",
        flag="--ple-dir",
        group="advanced options",
        metavar="DIR",
        value_type=str,
        scope=ParameterScope.COMBINE,
        help="Directory with converted FP8 PLE/Engram (meta.json + engram_fp8.bin); 'off' disables PLE",
    )
    mtp_quant: str = param(
        "auto",
        flag="--mtp-quant",
        group="advanced options",
        metavar="MODE",
        value_type=str,
        scope=ParameterScope.COMBINE,
        help="MoE packing format for blk.40 MTP drafter on Rank 0: auto (nvfp4 for PP=3, q3 for PP=2), q2, q3, or nvfp4",
    )
    pipespec: bool = param(
        False,
        flag="--pipespec",
        group="advanced options",
        value_type=bool,
        scope=ParameterScope.COMBINE,
        help="Enable Continuous w=1 PipeSpec inter-round speculative pipeline parallelism for PP>=2",
    )
    dflash_dir: str = param(
        "off",
        flag="--dflash-dir",
        group="advanced options",
        metavar="DIR",
        value_type=str,
        scope=ParameterScope.COMBINE,
        help="Directory with DFlash-2 safetensors drafter (config.json + model.safetensors); 'off' uses native blk.40 MTP",
    )
    mtp_source: str = param(
        "auto",
        flag="--mtp-source",
        group="advanced options",
        metavar="PATH",
        value_type=str,
        scope=ParameterScope.COMBINE,
        help="Optional checkpoint directory override for blk.40 MTP weights on Rank 0 ('auto' uses main checkpoint)",
    )

    def resolve(self, args, configuration, alias: str, context: ParameterContext) -> Qwen4Parameters:
        resolved = super().resolve(args, configuration, alias, context)
        assert isinstance(resolved, Qwen4Parameters)
        return resolved


def _default_parameters() -> Qwen4Parameters:
    from .recipe import RECIPE
    return RECIPE.parameters


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Qwen4Parameters = field(default_factory=_default_parameters)
    device: int = 0
    minimum_pages: int = 8
    hub_cache: Path | None = None

    @property
    def mtp(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def pipespec(self) -> bool:
        return bool(self.parameters.pipespec and self.mtp)

    @property
    def speculative_widths(self) -> tuple[int, ...]:
        if self.pipespec:
            return (1,)
        base = super().speculative_widths
        max_w = base[-1]
        if max_w <= 4:
            return base
        if self.speculative_fixed_width and str(self.parameters.dflash_dir).strip().lower() not in ("", "off", "none"):
            # Fixed-width DFlash-2 with Early-Reject only needs w=1 (tail) and max_w (e.g. 10 = 5x2),
            # saving ~100 MiB of Rank-0 graph memory for full 131K KV cache!
            return (1, max_w)
        # Sparse even widths so PP=3 verify micro-pipelining (2x2 for w=4, 3x2 for w=6) hits every multi-draft width!
        return tuple(sorted({*(w for w in (1, 2, 4, 6, 8, 10, 12) if w <= max_w), max_w}))

    @property
    def speculative_shapes(self):
        return speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)

    @property
    def completion_token_capacity(self) -> int:
        return max(2, max((w for _, w in self.speculative_shapes), default=1)) if self.mtp else 1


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
        raise ValueError(f"qwen4_35b requires 2 or 3 ranks, got {world_size}")

    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.device)
    torch.cuda.set_device(device)

    transient_ctx = nullcontext if core_storage is None else core_storage.transient
    warm = _warmup_stream(device)
    _seed_warmup_workspaces(warm, device)

    cfg = load_config(snapshot)
    dflash_req = str(config.parameters.dflash_dir).strip()
    if dflash_req.lower() == "auto":
        dflash_env = os.environ.get("QWEN4_DFLASH_DIR", "").strip()
        dflash_req = dflash_env if dflash_env else "off"
    dflash_enabled = bool(
        config.mtp
        and not config.pipespec
        and dflash_req.lower() not in ("", "off", "none")
    )
    dflash_dir_path = Path(dflash_req).resolve() if dflash_enabled else None
    mtp_enabled = bool(config.mtp and not dflash_enabled and cfg.nextn_layers > 0)
    spec_enabled = bool(mtp_enabled or dflash_enabled)

    dflash_taps: tuple[int, ...] = ()
    if dflash_enabled:
        if rank == 0:
            assert dflash_dir_path is not None
            dflash_taps = Qwen4DFlash2Config.from_dir(dflash_dir_path).tap_capture_layers
        if group is not None:
            obj = [dflash_taps]
            dist.broadcast_object_list(obj, src=0, group=group)
            dflash_taps = tuple(obj[0])
        elif rank != 0 and dflash_dir_path is not None and (dflash_dir_path / "config.json").is_file():
            dflash_taps = Qwen4DFlash2Config.from_dir(dflash_dir_path).tap_capture_layers

    mtp_quant_req = str(config.parameters.mtp_quant).lower()
    mtp_quant = ("nvfp4" if world_size == 3 else "q3") if mtp_quant_req == "auto" else mtp_quant_req
    qm_req = str(config.parameters.moe_quant).lower()
    if qm_req == "auto":
        if world_size == 2:
            quant_mode_by_layer = {i: "q2" for i in range(cfg.layers)}
        elif dflash_enabled:
            # PP=3 + DFlash-2 (balanced 12/14/14 split):
            #   R0 owns 0..11 (12 Q3 + Q8 DFlash-2 + 20 MiB BF16 KV ~= 5.12 GiB),
            #   R1 owns 12..25 (4 NVFP4 + 10 Q3 ~= 5.36 GiB),
            #   R2 owns 26..39 (4 NVFP4 + 10 Q3 ~= 5.36 GiB). ZERO 2-bit layers!
            nvfp4_set = {12, 13, 14, 15, 26, 27, 28, 29}
            quant_mode_by_layer = {i: ("nvfp4" if i in nvfp4_set else "q3") for i in range(cfg.layers)}
        elif mtp_enabled:
            # PP=3 + MTP: R0 owns 0..10 (2 NVFP4 + 9 Q3 + blk.40 ~= 5.08 GiB),
            #             R1 owns 11..24 (4 NVFP4 + 10 Q3 ~= 5.57 GiB),
            #             R2 owns 25..39 (15 Q3 ~= 5.49 GiB). ZERO 2-bit trunk layers!
            nvfp4_set = {12, 13, 14, 15, 26, 27}
            quant_mode_by_layer = {i: ("nvfp4" if i in nvfp4_set else "q3") for i in range(cfg.layers)}
        else:
            nvfp4_set = {0, 1, 2, 3, 12, 13, 14, 15, 26, 27}
            quant_mode_by_layer = {i: ("nvfp4" if i in nvfp4_set else "q3") for i in range(cfg.layers)}
        default_qm = (
            "q2"
            if world_size == 2
            else ("nvfp4x8+q3" if dflash_enabled else ("nvfp4x6+q3" if mtp_enabled else "nvfp4+q3"))
        )
    elif qm_req.startswith("nvfp4x") and qm_req[6:].isdigit():
        n_nv = min(cfg.layers, max(0, int(qm_req[6:])))
        # Balanced per-rank NVFP4 allocation for 12/14/14 PP=3 (keeps all 3 Nanos balanced within export RAM):
        # Prioritizes sensitive boundary layers on R0 (0..3, 10..11), R1 (12..25), and R2 (36..39, 26..35).
        r0_ord = [0, 1, 2, 3, 11, 10, 9, 8, 4, 5, 6, 7]
        r1_ord = [12, 13, 14, 15, 25, 24, 16, 17, 18, 19, 20, 21, 22, 23]
        r2_ord = [39, 38, 37, 36, 26, 27, 28, 29, 35, 34, 30, 31, 32, 33]
        # Fill at 3:3:2 ratio (R1:R2:R0) so nvfp4x24 = 9 R1 + 9 R2 + 6 R0 (~5.80 / 5.80 / 5.61 GiB)
        order = []
        i0 = i1 = i2 = 0
        while len(order) < cfg.layers:
            for _ in range(3):
                if i1 < len(r1_ord): order.append(r1_ord[i1]); i1 += 1
            for _ in range(3):
                if i2 < len(r2_ord): order.append(r2_ord[i2]); i2 += 1
            for _ in range(2):
                if i0 < len(r0_ord): order.append(r0_ord[i0]); i0 += 1
        nvfp4_set = set(order[:n_nv])
        quant_mode_by_layer = {i: ("nvfp4" if i in nvfp4_set else "q3") for i in range(cfg.layers)}
        default_qm = f"nvfp4x{len(nvfp4_set)}+q3"
    else:
        default_qm = qm_req
        quant_mode_by_layer = {i: default_qm for i in range(cfg.layers)}

    vision_enabled = bool(config.image_concurrency > 0 and cfg.vision is not None)
    image_slots = config.image_concurrency if vision_enabled else 0
    vision_patches = VISION_PATCH_CAPACITIES if vision_enabled else ()
    spec_tag = ("+dflash2" if dflash_enabled else ("+mtp" if mtp_enabled else "")) + ("+vision" if vision_enabled else "")
    with phase(progress, f"Load Qwen4-35B-A3B ({default_qm}{spec_tag}) rank {rank}/{world_size} weights"), transient_ctx():
        mtp_src_raw = str(config.parameters.mtp_source).strip()
        mtp_source_path = None if mtp_src_raw.lower() in ("", "auto", "off", "none") else Path(mtp_src_raw)
        weights = Qwen4Weights.load(
            snapshot, device,
            rank=rank, world_size=world_size,
            quant_mode_by_layer=quant_mode_by_layer,
            load_mtp=mtp_enabled,
            mtp_quant_mode=mtp_quant,
            head_on_rank0=True if spec_enabled else False,
            dflash_dir=dflash_dir_path,
            mtp_source=mtp_source_path,
            load_vision=vision_enabled,
        )
        torch.cuda.synchronize(device)
    if mtp_enabled and rank == 0 and weights.mtp is None:
        raise ValueError("MTP enabled, but checkpoint has no blk.40 nextn weights")
    if dflash_enabled and rank == 0 and weights.dflash is None:
        raise ValueError("DFlash-2 enabled, but failed to load weights from --dflash-dir")
    torch.cuda.empty_cache()
    release_unused()

    roce_max_tokens = (
        max(2560, cfg.hc_count * min(config.prefill_chunk_size, 512))
        if (dflash_enabled and config.prefill_chunk_size >= 1024)
        else (cfg.hc_count * min(config.prefill_chunk_size, 512))
    )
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
    layout = continuation_layout(cfg, rank=rank, world_size=world_size, mtp=mtp_enabled)
    max_row_bytes = max(
        continuation_layout(cfg, rank=r, world_size=world_size, mtp=mtp_enabled).row_bytes
        for r in range(world_size)
    )
    snapshots = max(1, config.snapshot_budget_bytes // max_row_bytes)
    state_rows = slots + snapshots

    pages = config.minimum_pages
    total_memory = torch.cuda.mem_get_info(device)[1]
    bytes_per_page = page_bytes(cfg, rank=rank, world_size=world_size, mtp=mtp_enabled)

    kv_va_budget = total_memory
    row_va_budget = total_memory
    max_rows_va = max(state_rows + 1, row_va_budget // max_row_bytes)
    max_pages_va = max(pages, kv_va_budget // bytes_per_page)
    if core_storage is not None:
        gran = core_storage.granularity
        remaining_va = (core_storage.DEVICE_BASE + core_storage.RESERVATION_BYTES) - core_storage._device_cursor
        if world_size >= 3:
            # Cap snapshot rows identically on all ranks in tight PP=3 VA windows so all 3 ranks keep >131K KV VA!
            snapshots = min(snapshots, 32)
            state_rows = slots + snapshots
        if remaining_va < 2 * total_memory:
            if remaining_va <= (1 << 30):
                usable_va = max(0, remaining_va - (16 << 20))
                row_va_budget = min(total_memory, usable_va // 3)
                max_rows_va = max(state_rows + 1, row_va_budget // max_row_bytes)
                row_va_used = ((max_rows_va * layout.row_bytes + gran - 1) // gran) * gran
                kv_va_budget = max(0, min(total_memory, usable_va - row_va_used))
                max_pages_va = max(pages, kv_va_budget // bytes_per_page)
            else:
                usable_va = max(0, remaining_va - (512 << 20))
                row_va_budget = min(total_memory, usable_va // 4)
                max_rows_va = max(state_rows + 1, row_va_budget // max_row_bytes)
                row_va_used = ((max_rows_va * layout.row_bytes + gran - 1) // gran) * gran
                kv_va_budget = max(0, min(total_memory, usable_va - row_va_used))
                max_pages_va = max(pages, kv_va_budget // bytes_per_page)

    spec_shapes = (
        tuple((b, w) for b, w in config.speculative_shapes if (not dflash_enabled) or b in (1, 2))
        if spec_enabled
        else ()
    )
    max_spec_tokens = max((b * w for b, w in spec_shapes), default=0)
    completion_tokens = config.completion_token_capacity

    with phase(progress, "Allocate sharded GDN + K4V8 KV pool"):
        pool = ShardedQwen4Pool.for_model(
            cfg,
            state_rows + 1,
            pages,
            device,
            rank=rank,
            world_size=world_size,
            mtp=mtp_enabled,
            storage=core_storage,
            maximum_pages=max_pages_va,
            maximum_rows=max_rows_va,
            backed_slots=min(state_rows + 1, 1 + slots) if core_storage is not None else None,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=cfg.vocab_size, capacity=slots)
        max_tokens = max(config.prefill_chunk_size, slots, max_spec_tokens)
        if vision_enabled:
            inputs_cls = RotaryMTPBatchInputs if mtp_enabled else RotaryBatchInputs
        else:
            inputs_cls = BatchInputs if mtp_enabled else SingleTableBatchInputs
        inputs = inputs_cls.allocate(max_tokens, blocks, device, capacity=slots)
        has_vision_pixels = (rank == 0) if world_size == 1 else (rank == 1)
        vision_inputs = (
            VisionInputs.allocate(
                device,
                allocate_pixels=has_vision_pixels,
                persistent_pixels=has_vision_pixels,
            )
            if vision_enabled
            else None
        )
        vision_prefill = PrefillVisionInputs.allocate(max_tokens, device) if vision_enabled else None
        vision_state = (
            VisionState(
                inputs,
                vision_prefill,
                requests,
                image_token=cfg.vision.image_token_id,
                video_token=cfg.vision.video_token_id,
                features=VISION_FEATURES,
                hidden=cfg.hidden,
                image_slots=image_slots,
            )
            if (vision_enabled and rank == 0 and cfg.vision is not None)
            else None
        )
        admission = AdmissionBuffers.allocate(device, vocab_size=cfg.vocab_size, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + completion_tokens), device=device)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)

        spec_rng = None
        draft_generation = None
        draft_offset = None
        dflash_kv_state: Qwen4DFlash2KVState | None = None
        if spec_enabled and rank == 0:
            spec_rng = SpeculativeRngState.allocate(device, capacity=slots)
            draft_generation = torch.zeros_like(requests.generation)
            draft_offset = torch.zeros_like(requests.generation)
        if dflash_enabled and rank == 0:
            assert weights.dflash is not None
            dflash_kv_state = Qwen4DFlash2KVState(weights.dflash.config, device, capacity=slots)

        disk_ple: DiskPLEState | None = None
        ple_req = str(config.parameters.ple_dir).strip()
        if ple_req.lower() != "off" and cfg.ple_layers:
            ple_env = os.environ.get("QWEN4_PLE_DIR", "").strip()
            ple_meta_dir = (Path(ple_env) if ple_env else (snapshot.parent / "qwen4-ple-fp8")) if ple_req == "auto" else Path(ple_req)
            ple_core_data = (
                DiskPLECoreData.from_meta_dir(ple_meta_dir, cfg, world_size=world_size)
                if rank == 0
                else None
            )
            disk_ple = DiskPLEState.allocate(
                cfg,
                rank=rank,
                max_tokens=max_tokens,
                device=device,
                frame=frame,
                global_scale=ple_core_data.global_scale if ple_core_data is not None else (2.0 / 448.0),
                ple_rows=ple_core_data.ple_rows if ple_core_data is not None else 160_003_584,
                host_allocator=None if core_storage is None else core_storage.host_allocate,
                core_data=ple_core_data,
            )
        pipespec_enabled = bool(config.pipespec and mtp_enabled and world_size >= 2)
        pipe_state: PipeSpecState | None = None
        if pipespec_enabled:
            pipe_state = PipeSpecState.allocate(
                cfg,
                pool,
                rank=rank,
                world_size=world_size,
                device=device,
                host_allocator=None if core_storage is None else core_storage.host_allocate,
            )
        if core_storage is not None:
            core_storage.seal_low_window()

        ws_tokens = max(min(config.prefill_chunk_size, 512), slots, max_spec_tokens, 512 if vision_enabled else 0)
        q4_ws = PTQ1Workspace(
            device,
            max_tokens=max(ws_tokens * cfg.hc_count, ws_tokens),
            max_k=max(
                4608 if vision_enabled else 0,
                cfg.hidden * cfg.hc_count,
                cfg.num_heads * cfg.head_dim,
                cfg.ssm_inner_size,
                (len(dflash_taps) * cfg.hidden) if dflash_taps else 0,
            ),
            max_dequant_elems=1024 * 1024,
        )
        nv_ws = NVFP4Workspace(
            device,
            max_tokens=ws_tokens,
            hidden=cfg.hidden,
            intermediate=cfg.expert_intermediate,
            topk=cfg.experts_per_token,
            num_experts=cfg.num_experts,
        )
        fi_ws = FA2SM87Workspace(device, float_bytes=(8 << 20), int_bytes=(2 << 20))

    identity_payload = {
        "architecture": cfg.architecture,
        "name": cfg.name,
        "world_size": world_size,
        "moe_quant": default_qm,
        "ple": disk_ple is not None,
        "mtp": mtp_enabled,
        "dflash2": dflash_enabled,
        "dflash_taps": list(dflash_taps),
        "mtp_quant": mtp_quant if mtp_enabled else "",
        "pipespec": pipespec_enabled,
        "spec_shapes": list(spec_shapes),
        "prefill_chunk_size": config.prefill_chunk_size,
        "vision_slots": image_slots,
        "vision_patches": VISION_PATCHES if vision_enabled else 0,
        "vision_features": VISION_FEATURES if vision_enabled else 0,
        "contract": f"qwen4_35b.sm87.pp{world_size}.v7",
    }
    identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()

    session = RecordedPreparationSession(
        compile_workers=config.compile_workers,
        autotune_effort=config.autotune_effort,
        lock_gpu_clocks=config.lock_gpu_clocks,
        device=device,
        checkpoint=identity,
        workload_schema=f"qwen4_35b_pp{world_size}{'_dflash2' if dflash_enabled else ('_mtp' if mtp_enabled else '')}",
        numerical_policy="default",
        headroom_bytes=config.headroom_bytes,
        benchmark_storage=core_storage,
    )
    session.__enter__()

    vis_input_bufs = {} if not vision_enabled else vision_inputs.buffers()
    vis_pixel_buf = vis_input_bufs.pop("vision_pixel_values", None)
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
        **({} if disk_ple is None else disk_ple.buffers()),
        **({} if pipe_state is None else pipe_state.buffers()),
        **vis_input_bufs,
        **({} if not vision_enabled else vision_prefill.buffers()),
        # Keep rank-local vision_pixel_values LAST so all shared input host_offsets match across ranks!
        **({} if vis_pixel_buf is None else {"vision_pixel_values": vis_pixel_buf}),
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
    decode_inputs = tuple(f for f in forward_inputs if f not in ("token_ids", "prefill_positions"))
    prefill_vision_fields = tuple(vision_prefill.buffers()) if vision_enabled else ()
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    graph_modes = (True,) if (spec_enabled and config.mtp_only) else ((True, False) if spec_enabled else (False,))

    total_graphs = (
        len(graph_modes) * (len(prefill_sizes) + len(batch_sizes) * 4)
        + (len(batch_sizes) if False in graph_modes else 0)
        + len(spec_shapes)
        + len(vision_patches)
    )
    vision_owners: list[PreparedQwen4Vision] = []
    with phase(progress, f"Construct Qwen4 PP={world_size} graph catalog", total=total_graphs) as stage:
        def add(name, forward, kind, rows, tokens_count, fields, *, enabled=False):
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens_count, tuple(fields), speculation_enabled=enabled)
            stage.update(advance=1)

        dflash_ctx = (
            PreparedQwen4DFlash2Context(weights.dflash, dflash_kv_state, q4_ws=q4_ws, device=device)
            if (dflash_enabled and rank == 0 and weights.dflash is not None and dflash_kv_state is not None)
            else None
        )
        for enabled in graph_modes:
            suffix = "-no-mtp" if (spec_enabled and not enabled) else ""
            mode_prefill_inputs = tuple(f for f in (*forward_inputs, *prefill_vision_fields) if (enabled and mtp_enabled) or f != "draft_page_tables")
            mode_decode_inputs = tuple(f for f in decode_inputs if (enabled and mtp_enabled) or f != "draft_page_tables")

            for capacity in prefill_sizes:
                decoder = PreparedQwen4Decoder(
                    weights, pool, bridge, tokens=capacity, rows=1, max_pages=blocks,
                    mode="prefill", q4_ws=q4_ws, nv_ws=nv_ws, fi_ws=fi_ws, device=device,
                    disk_ple=disk_ple, sequence=sequence, logits_dtype=torch.bfloat16,
                    dflash_taps=dflash_taps if (enabled and dflash_enabled) else (),
                    vision_state=vision_state,
                )
                batch = PreparedBatch(
                    inputs, requests, rows=1, tokens=capacity, mode="prefill", pool=pool,
                    validate_prefill=None if vision_state is None else vision_state.validate_prefill,
                )
                if rank == 0:
                    gen = PreparedGeneration(
                        decoder, batch, completion, frame, sequence,
                        vocabulary=cfg.vocab_size, device=device, session=session,
                        logits_dtype=torch.bfloat16, sampling_cls=_JetsonPreparedSampling,
                    )
                    if enabled and dflash_enabled:
                        assert dflash_ctx is not None
                        gen = PreparedQwen4DFlash2Prefill(gen, dflash_ctx, inputs, requests, pool)
                    elif enabled and mtp_enabled:
                        absorb = PreparedQwen4MTP(
                            weights, pool, tokens=capacity, rows=1, max_pages=blocks,
                            q4_ws=q4_ws, nv_ws=nv_ws, fi_ws=fi_ws, device=device, cache_only=True,
                        )
                        gen = PreparedQwen4SpeculativePrefill(gen, absorb, inputs, requests, pool)
                else:
                    gen = PreparedPeerGeneration(decoder, batch)
                add(f"prefill{capacity}{suffix}", gen, "prefill", 1, capacity, mode_prefill_inputs, enabled=enabled)

            if not enabled:
                for capacity in reversed(batch_sizes):
                    decoder = PreparedQwen4Decoder(
                        weights, pool, bridge, tokens=capacity, rows=capacity, max_pages=blocks,
                        mode="decode", q4_ws=q4_ws, nv_ws=nv_ws, fi_ws=fi_ws, device=device,
                        disk_ple=disk_ple, sequence=sequence, logits_dtype=torch.bfloat16,
                    )
                    batch = PreparedBatch(inputs, requests, rows=capacity, tokens=capacity, mode="decode", pool=pool)
                    gen = (
                        PreparedGeneration(
                            decoder, batch, completion, frame, sequence,
                            vocabulary=cfg.vocab_size, device=device, session=session,
                            logits_dtype=torch.bfloat16, sampling_cls=_JetsonPreparedSampling,
                        )
                        if rank == 0
                        else PreparedPeerGeneration(decoder, batch)
                    )
                    dec_fields = tuple(f for f in mode_decode_inputs if f != "query_lengths")
                    add(f"decode{capacity}", gen, "decode", capacity, 1, dec_fields, enabled=False)

            for capacity in reversed(batch_sizes):
                decoder = PreparedQwen4Decoder(
                    weights, pool, bridge, tokens=capacity, rows=capacity, max_pages=blocks,
                    mode="decode", q4_ws=q4_ws, nv_ws=nv_ws, fi_ws=fi_ws, device=device,
                    disk_ple=disk_ple, sequence=sequence, logits_dtype=torch.bfloat16,
                )
                if rank == 0:
                    resume = PreparedResume(
                        decoder, requests, pool, inputs, completion, frame, sequence,
                        rows=capacity, vocabulary=cfg.vocab_size, device=device, session=session,
                        logits_dtype=torch.bfloat16, sampling_cls=_JetsonPreparedSampling,
                    )
                else:
                    resume = PreparedPeerResume(requests, inputs, rows=capacity)
                add(f"resume{capacity}{suffix}", resume, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)

                for mode in ("init", "restore", "snapshot"):
                    maint = PreparedMaintenance(
                        mode, requests, pool, commands, inputs, completion, frame, sequence,
                        capacity=capacity, admission_buffers=admission, mtp=(enabled and rank == 0),
                    )
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    draft_field = ("draft_page_tables",) if (enabled and mtp_enabled) else ()
                    add(f"{mode}{capacity}{suffix}", maint, mode, capacity, 1, (*fields, "page_tables", *draft_field, *commands.buffers()), enabled=enabled)

        if vision_enabled:
            assert cfg.vision is not None and weights.vision is not None and vision_inputs is not None and vision_prefill is not None
            vision_fields = (*vision_inputs.buffers(), "vision_feature_slot")
            for capacity in reversed(vision_patches):
                encoder = PreparedQwen4Vision(
                    cfg.vision,
                    weights.vision,
                    bridge,
                    capacity=capacity,
                    q4_ws=q4_ws,
                    fi_ws=fi_ws,
                    device=device,
                )
                vision_owners.append(encoder)
                vgen = PreparedQwen4VisionGeneration(
                    encoder,
                    vision_inputs,
                    requests,
                    vision_prefill.vision_feature_slot,
                    feature_capacity=VISION_FEATURES,
                    image_slots=image_slots,
                    state=vision_state,
                    completion=completion if rank == 0 else None,
                    frame=frame if rank == 0 else None,
                    sequence=sequence if rank == 0 else None,
                )
                add(f"vision{capacity}", vgen, "vision", 1, capacity, vision_fields, enabled=None)

        if spec_enabled:
            for b, w in sorted(spec_shapes, key=lambda shape: shape[0] * shape[1], reverse=True):
                if dflash_enabled:
                    if rank == 0:
                        assert weights.dflash is not None and dflash_kv_state is not None
                        assert spec_rng is not None and draft_generation is not None and draft_offset is not None
                        op = PreparedQwen4DFlash2Round(
                            weights, weights.dflash, dflash_kv_state,
                            pool, requests, inputs, completion, frame, sequence, bridge,
                            batch=b, width=w, max_pages=blocks,
                            q4_ws=q4_ws, nv_ws=nv_ws, fi_ws=fi_ws,
                            device=device,
                            rng=spec_rng, draft_generation=draft_generation, draft_offset=draft_offset,
                            disk_ple=disk_ple, session=session,
                        )
                    else:
                        op = PreparedQwen4PeerDFlash2Round(
                            weights, dflash_taps, pool, requests, inputs, bridge,
                            batch=b, width=w, max_pages=blocks,
                            q4_ws=q4_ws, nv_ws=nv_ws, fi_ws=fi_ws,
                            device=device, disk_ple=disk_ple, sequence=sequence,
                        )
                elif pipespec_enabled and b == 1 and w == 1:
                    assert pipe_state is not None
                    if rank == 0:
                        assert spec_rng is not None and draft_generation is not None and draft_offset is not None
                        op = PreparedQwen4PipeSpecTick(
                            weights, pool, bridge, pipe_state, requests, inputs, completion, frame, sequence,
                            max_pages=blocks,
                            q4_ws=q4_ws, nv_ws=nv_ws, fi_ws=fi_ws,
                            rng=spec_rng, draft_generation=draft_generation, draft_offset=draft_offset,
                            device=device, session=session, disk_ple=disk_ple,
                        )
                    else:
                        op = PreparedQwen4PeerPipeSpecTick(
                            weights, pool, bridge, pipe_state, requests, inputs, sequence,
                            max_pages=blocks,
                            q4_ws=q4_ws, nv_ws=nv_ws, fi_ws=fi_ws,
                            device=device, disk_ple=disk_ple,
                        )
                elif rank == 0:
                    assert spec_rng is not None and draft_generation is not None and draft_offset is not None
                    op = PreparedQwen4MTPRound(
                        weights, pool, bridge, requests, inputs, completion, frame, sequence,
                        batch=b, width=w, max_pages=blocks,
                        q4_ws=q4_ws, nv_ws=nv_ws, fi_ws=fi_ws,
                        rng=spec_rng, draft_generation=draft_generation, draft_offset=draft_offset,
                        device=device, session=session, disk_ple=disk_ple,
                    )
                else:
                    op = PreparedQwen4PeerMTPRound(
                        weights, pool, bridge, requests, inputs, sequence,
                        batch=b, width=w, max_pages=blocks,
                        q4_ws=q4_ws, nv_ws=nv_ws, fi_ws=fi_ws,
                        device=device, disk_ple=disk_ple,
                    )
                add(f"speculative{b}x{w}", op, "speculative", b, w, decode_inputs, enabled=True)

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

    if group is not None:
        dist.barrier(group=group)

    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    capture_order = tuple(
        sorted(
            forwards,
            key=lambda n: (
                signatures[n].kind == "prefill",
                signatures[n].kind == "speculative",
                signatures[n].batch_capacity * signatures[n].token_capacity,
                n,
            ),
            reverse=True,
        )
    )

    with phase(progress, "Warm up Qwen4 SM87 PP kernels", total=len(capture_order)) as stage:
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
    torch.cuda.empty_cache()
    if group is not None:
        dist.barrier(group=group)
    release_unused()

    if rank == 0:
        if is_safetensors_checkpoint(snapshot):
            import shutil
            src_tok = (snapshot / "tokenizer-compat") if (snapshot / "tokenizer-compat" / "tokenizer.json").is_file() else snapshot
            asset_dir = snapshot.parent / f".{snapshot.name}-frontend-assets"
            asset_dir.mkdir(parents=True, exist_ok=True)
            assets_map = {}
            for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
                src_f = src_tok / fname
                if src_f.is_file():
                    shutil.copy2(src_f, asset_dir / fname)
            if vision_enabled:
                for fname in ("config.json", "preprocessor_config.json"):
                    src_f = snapshot / fname
                    if src_f.is_file():
                        shutil.copy2(src_f, asset_dir / fname)
            for key, fname in (("tokenizer", "tokenizer.json"), ("chat_template", "chat_template.jinja")):
                dst_f = asset_dir / fname
                if dst_f.is_file():
                    assets_map[key] = {
                        "path": str(dst_f),
                        "sha256": hashlib.sha256(dst_f.read_bytes()).hexdigest(),
                    }
        else:
            gguf_path = find_main_gguf(snapshot)
            asset_dir = gguf_path.parent / ".qwen4-frontend-assets"
            _, assets_map = materialize_gguf_frontend_assets(gguf_path, asset_dir)
        tpl_file = asset_dir / "chat_template.jinja"
        if tpl_file.is_file():
            tpl = tpl_file.read_text(encoding="utf-8")
            if "{%- mark -%}" not in tpl:
                tpl = tpl.replace("{{- '<|im_end|>\n' -}}", "{{- '<|im_end|>\n' -}}{%- mark -%}")
                tpl = tpl.replace("'<|im_end|>\n' -}}", "'<|im_end|>\n' -}}{%- mark -%}")
                tpl = tpl.replace("{{- '<|im_end|>' -}}", "{{- '<|im_end|>' -}}{%- mark -%}")
                tpl_file.write_text(tpl, encoding="utf-8")
                assets_map["chat_template"] = {
                    "path": str(tpl_file),
                    "sha256": hashlib.sha256(tpl_file.read_bytes()).hexdigest(),
                }
        frontend_cfg = prepare_frontend(asset_dir, eos_token_ids=[cfg.eos_token_id], image_spec=QWEN4_IMAGE_SPEC if vision_enabled else None)
    else:
        assets_map = {}
        frontend_cfg = {}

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
        assets=assets_map,
        model_contract=prepare_contract(
            signatures,
            buffers,
            pool,
            vocabulary=cfg.vocab_size,
            draft_lag=1 if mtp_enabled else (0 if dflash_enabled else None),
            embedding_tables=() if disk_ple is None else disk_ple.table_indices,
            enable_prefix_boundary=not dflash_enabled,
            image_slots=image_slots,
        ),
    )

    if spec_enabled:
        server_config.update(
            speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity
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
        vision_enabled=vision_enabled,
        **({} if vision_state is None else {"vision_feature_bytes": vision_state.arena.nbytes}),
    )

    scratch_zero_tensors = [
        *q4_ws.scratch_tensors(),
        *nv_ws.scratch_tensors(),
        *fi_ws.scratch_tensors(),
        roce_runtime._counters,
        *([] if disk_ple is None else [disk_ple.staged_weights]),
        *([] if pipe_state is None else pipe_state.scratch_tensors()),
        *([] if dflash_kv_state is None else dflash_kv_state.scratch_tensors()),
        *[t for enc in vision_owners for t in enc.scratch_tensors()],
        *([] if vision_state is None else [vision_state.arena]),
    ]
    rebuild_components = ("embed", "hc_head_norm", "hc_head_down", "hc_head_up", "lm_head", "mtp", "dflash") + (("vision",) if vision_enabled else ())

    return PreparedModel(
        rebuild_weights=declare_weights(weights, components=rebuild_components, layers=("layers",)),
        device=config.device,
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory,
        close_resources=(roce_runtime,),
        core_data=disk_ple if (disk_ple is not None and rank == 0) else None,
        export_events=None if disk_ple is None else disk_ple.events(),
        export_zero_ranges=(*completion.zero_ranges(), *storage_ranges(scratch_zero_tensors)),
        resources=(
            weights, pool, requests, inputs, admission, commands, completion,
            q4_ws, nv_ws, fi_ws, roce_runtime, bridge, frame, sequence,
            *([] if spec_rng is None else [spec_rng, draft_generation, draft_offset]),
            *([] if disk_ple is None else [disk_ple]),
            *([] if pipe_state is None else [pipe_state]),
            *([] if dflash_kv_state is None else [dflash_kv_state]),
            forwards, compiled, stream, graph_pool, session,
        ),
    )

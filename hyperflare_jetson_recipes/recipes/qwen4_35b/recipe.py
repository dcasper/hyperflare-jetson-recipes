# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen4-35B-A3B pipeline-parallel (PP=2 / PP=3) Jetson SM87 recipe (+ Disk PLE + Native MTP)."""

from __future__ import annotations

import os

from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange
from ignition.parameters import SpeculationParameters, VisionParameters
from ignition.preparation.bootstrap import common_preparation_kwargs
from ignition.preparation.rank_group import prepare_group

from .bootstrap import PreparationConfig, Qwen4Parameters, prepare as prepare_model
from .config import PAGE_TOKENS
from .vision import FEATURES, PATCHES

SAMPLING_DEFAULTS = SamplingDefaults(
    temperature=0.6,
    top_p=0.95,
    top_k=20,
    ranges={
        "temperature": SamplingRange(1e-6, 2.0),
        "top_p": SamplingRange(1e-6, 1.0),
        "top_k": SamplingRange(-1, 1000),
        "min_p": SamplingRange(0.0, 1.0),
        "presence_penalty": SamplingRange(0.0, 2.0),
        "frequency_penalty": SamplingRange(0.0, 2.0),
        "repetition_penalty": SamplingRange(1.0, 2.0),
    },
)


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    if plan.world_size not in (2, 3):
        raise ValueError(f"Qwen4-35B-A3B PP recipe requires --ranks 2 or --ranks 3 (got {plan.world_size})")
    kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    config = PreparationConfig(**kwargs)
    return prepare_group(
        snapshot,
        config,
        prepare_model,
        progress=progress,
        core_storage=core_storage,
        ranks=ranks,
        checkpoint=plan.checkpoint,
    )


def usage(prepared):
    reports = prepared.memory_report.get("ranks", [prepared.memory_report])
    return tuple(RankUsage(r["pages"], r["free_device_bytes"]) for r in reports)


_ROW_BYTES = 24_000_000
_PAGE_BYTES = 520_000
_PAGE_BYTES_MTP = 650_000
_VISION_SLOT_BYTES = FEATURES * 2048 * 2
_VISION_BYTES = 128_000_000 + PATCHES * (1536 * 4 + 64)

RECIPE = Recipe(
    name="qwen4_35b",
    served_model_name="Qwen4-35B-A3B",
    prepare=prepare,
    usage=usage,
    sampling_defaults=SAMPLING_DEFAULTS,
    checkpoints=(
        Checkpoint(
            alias="qwen4-35b-a3b",
            repository=os.environ.get("QWEN4_GSQ_MODEL_DIR", "models/qwen4-gsq-rco"),
            revision="local",
            architecture="Qwen4ExpForCausalLM",
            stored_bytes=13_500_000_000,
            device_bytes=6_200_000_000,
            draft_bytes=280_000_000,
            expansion_bytes=128_000_000,
        ),
        Checkpoint(
            alias="qwen4-35b-a3b-q4ks",
            repository=os.environ.get("QWEN4_Q4KS_MODEL_DIR", "models/qwen4-q4ks"),
            revision="local",
            architecture="Qwen4ExpForCausalLM",
            stored_bytes=20_500_000_000,
            device_bytes=6_200_000_000,
            draft_bytes=280_000_000,
            expansion_bytes=128_000_000,
        ),
        Checkpoint(
            alias="qwen4-35b-a3b-fp4-local",
            repository=os.environ.get("QWEN4_FP4_MODEL_DIR", "models/qwen4-fp4-local"),
            revision="local",
            architecture="Qwen4MoeForConditionalGeneration",
            stored_bytes=34_400_000_000,
            device_bytes=6_200_000_000,
            draft_bytes=280_000_000,
            expansion_bytes=128_000_000,
        ),
    ),
    context=131072,
    page_tokens=PAGE_TOKENS,
    parameters=Qwen4Parameters(
        max_concurrency=1,
        max_concurrency_limit=2,
        prefill_chunk=256,
        speculation=SpeculationParameters(draft_tokens=3, max_draft_tokens=11, token_capacity=18, mtp_only=True),
        vision=VisionParameters(separable_encoder=True),
    ),
    verification_rows=0,
    benchmark_world_sizes=(2, 3),
    ranks=MappingProxyType({
        2: RankCosts(_ROW_BYTES, _PAGE_BYTES_MTP, 128 << 20, vision_bytes=_VISION_BYTES, vision_slot_bytes=_VISION_SLOT_BYTES),
        3: RankCosts(_ROW_BYTES, _PAGE_BYTES_MTP, 128 << 20, vision_bytes=_VISION_BYTES, vision_slot_bytes=_VISION_SLOT_BYTES),
    }),
    plain_ranks=MappingProxyType({
        2: RankCosts(_ROW_BYTES, _PAGE_BYTES, 128 << 20, vision_bytes=_VISION_BYTES, vision_slot_bytes=_VISION_SLOT_BYTES),
        3: RankCosts(_ROW_BYTES, _PAGE_BYTES, 128 << 20, vision_bytes=_VISION_BYTES, vision_slot_bytes=_VISION_SLOT_BYTES),
    }),
)

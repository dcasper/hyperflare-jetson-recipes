# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling-2-Mini native NVFP4 pipeline-parallel (PP=2 / PP=3) Jetson SM87 recipe."""

from __future__ import annotations

import os

from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.parameters import SpeculationParameters
from ignition.preparation.bootstrap import common_preparation_kwargs
from ignition.preparation.rank_group import prepare_group

from hyperflare_jetson_recipes.recipes.inkling2_mini.config import DEFAULT_PREFILL_CHUNK, PAGE_TOKENS
from hyperflare_jetson_recipes.recipes.inkling2_mini.frontend import SAMPLING_DEFAULTS

from .bootstrap import Inkling2MiniNVFP4Parameters, PreparationConfig, prepare as prepare_model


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
        raise ValueError(f"Inkling-2-Mini NVFP4 PP recipe requires --ranks 2 or --ranks 3 (got {plan.world_size})")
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


# Conservative per-rank worst-case state/KV costs (Rank 1 holds 30 local rings + 6 global layers):
#   30 local K4V8 rings (~52.7 MiB) + 36 sconv (~1.4 MiB) + 6 global partial (~1.2 MiB) = ~56 MiB/row
#   Global KV page: max(Rank 0 = 2 trunk + 3 draft = 0.98 MiB, Rank 1 = 6 trunk = 1.17 MiB) = 1.23 MB/page
_PP2_ROW_BYTES = 60_000_000
_PP2_PAGE_BYTES = 1_250_000

RECIPE = Recipe(
    name="inkling2_mini_nvfp4",
    served_model_name="Inkling-2-Mini-NVFP4",
    prepare=prepare,
    usage=usage,
    sampling_defaults=SAMPLING_DEFAULTS,
    checkpoints=(
        Checkpoint(
            alias="inkling-2-mini-nvfp4",
            repository=os.environ.get("INKLING2_NVFP4_MODEL_DIR", "models/inkling-base-nvfp4"),
            revision="local",
            architecture="Inkling2LoopForConditionalGeneration",
            stored_bytes=19_500_000_000,
            device_bytes=6_800_000_000,
            draft_bytes=215_000_000,
            expansion_bytes=128_000_000,
        ),
    ),
    context=262144,
    page_tokens=PAGE_TOKENS,
    parameters=Inkling2MiniNVFP4Parameters(
        max_concurrency=1,
        max_concurrency_limit=2,
        prefill_chunk=DEFAULT_PREFILL_CHUNK,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=7,
            token_capacity=8,
            mtp_only=True,
            method="dspark",
            supported_methods=("dspark",),
        ),
    ),
    verification_rows=0,
    benchmark_world_sizes=(2, 3),
    ranks=MappingProxyType({
        2: RankCosts(_PP2_ROW_BYTES, _PP2_PAGE_BYTES, 128 << 20),
        3: RankCosts(_PP2_ROW_BYTES, _PP2_PAGE_BYTES, 128 << 20),
    }),
    plain_ranks=MappingProxyType({
        2: RankCosts(_PP2_ROW_BYTES, _PP2_PAGE_BYTES, 128 << 20),
        3: RankCosts(_PP2_ROW_BYTES, _PP2_PAGE_BYTES, 128 << 20),
    }),
)

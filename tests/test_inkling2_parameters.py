# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Inkling-2-Mini CLI parameter resolution and --no-vision contract behavior."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import pytest
import torch

from ignition.errors import UsageError
from ignition.parameters import ParameterContext

from hyperflare_jetson_recipes.recipes.inkling2_mini import contract as inkling2_contract
from hyperflare_jetson_recipes.recipes.inkling2_mini.config import Inkling2MiniConfig, LoopConfig
from hyperflare_jetson_recipes.recipes.inkling2_mini.frontend import IMAGE_TOKEN_ID
from hyperflare_jetson_recipes.recipes.inkling2_mini.pool import ContinuationPool, continuation_layout, page_specs
from hyperflare_jetson_recipes.recipes.inkling2_mini.recipe import RECIPE


def _resolve_cli(argv: list[str]):
    params = RECIPE.parameters
    ctx = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=params, defaults=params)
    parser = argparse.ArgumentParser(add_help=False)
    params.add_arguments(parser, ctx, include_multi_host=False)
    args = parser.parse_args(argv)
    return params.resolve(args, None, RECIPE.checkpoints[0].alias, ctx)


def test_inkling2_parameters_no_vision_and_language_model_only():
    default = _resolve_cli([])
    assert default.enable_vision is True
    assert default.vision is not None
    assert default.vision.language_model_only is False

    no_vision = _resolve_cli(["--no-vision"])
    assert no_vision.enable_vision is False
    assert no_vision.vision is not None
    assert no_vision.vision.language_model_only is True
    assert no_vision.vision.image_concurrency is None

    lm_only = _resolve_cli(["--language-model-only"])
    assert lm_only.enable_vision is False
    assert lm_only.vision is not None
    assert lm_only.vision.language_model_only is True

    with pytest.raises(UsageError, match="--image-concurrency"):
        _resolve_cli(["--no-vision", "--image-concurrency", "1"])


def test_inkling2_parameters_moe_layout_and_imad_validation():
    assert _resolve_cli([]).moe_weight_layout is None
    assert _resolve_cli(["--moe-weight-layout", "b0"]).moe_weight_layout == "b0"
    assert _resolve_cli(["--moe-weight-layout", "b4b_10"]).moe_weight_layout == "b4b_10"
    assert _resolve_cli(["--moe-b4-m2-imad", "0"]).moe_b4_m2_imad == 0
    assert _resolve_cli(["--moe-b4-m2-imad", "100"]).moe_b4_m2_imad == 100

    with pytest.raises(UsageError, match="--moe-weight-layout"):
        _resolve_cli(["--moe-weight-layout", "typo"])
    with pytest.raises(UsageError, match="--moe-weight-layout"):
        _resolve_cli(["--moe-weight-layout", "b4b10"])
    with pytest.raises(UsageError, match="--moe-b4-m2-imad"):
        _resolve_cli(["--moe-b4-m2-imad", "50"])


def test_inkling2_parameters_adjust_rank_costs_for_chunks_128_384_512():
    base_costs = RECIPE.ranks[1]
    resolved_128 = _resolve_cli(["--prefill-chunk-size", "128"])
    ctx_128 = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=resolved_128, defaults=RECIPE.parameters)
    baseline_128 = resolved_128.adjust_rank_costs(base_costs, ctx_128)
    assert baseline_128.state_row_bytes == base_costs.state_row_bytes
    assert baseline_128.image_state_row_bytes == base_costs.image_state_row_bytes

    for chunk, expected_graph_delta in ((128, 0), (384, 16 << 20), (512, 24 << 20)):
        resolved = _resolve_cli(["--prefill-chunk-size", str(chunk)])
        ctx = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=resolved, defaults=RECIPE.parameters)
        adjusted = resolved.adjust_rank_costs(base_costs, ctx)
        expected_ring_delta = 40 * (chunk - 128) * 1600
        assert adjusted.state_row_bytes == baseline_128.state_row_bytes + expected_ring_delta
        assert adjusted.graph_bytes == baseline_128.graph_bytes + expected_graph_delta
        assert adjusted.image_state_row_bytes == baseline_128.image_state_row_bytes + expected_ring_delta


def test_cross_recipe_isolation_defaults():
    import inspect
    from ignition.components.sampling import PreparedSampling
    from hyperflare_jetson_recipes.components.pq2_q8_linear import Q4Linear
    from hyperflare_jetson_recipes.components.runtime_helpers import PreparedGeneration, PreparedResume

    assert inspect.signature(Q4Linear.__init__).parameters["use_hmma_prefill"].default is False
    assert inspect.signature(PreparedGeneration.__init__).parameters["sampling_cls"].default is PreparedSampling
    assert inspect.signature(PreparedResume.__init__).parameters["sampling_cls"].default is PreparedSampling


def test_inkling2_contract_prepare_vision_false_omits_vision_and_rejects_image_token():
    cfg = Inkling2MiniConfig(
        name="Inkling-2-Mini",
        architecture="inkling2_loop_ptq1_fwht128",
        hidden=2304,
        intermediate=1152,
        layers=24,
        num_heads=24,
        num_kv_heads=8,
        head_dim=128,
        d_rel=16,
        rel_extent=1024,
        sliding_window=1024,
        local_layers=frozenset(i for i in range(24) if i % 6 != 5),
        num_experts=128,
        experts_per_token=8,
        route_scale=8.0,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        final_logit_softcapping=30.0,
        qk_l2_clip_threshold=22.627416997969522,
        rel_l2_clip_threshold=8.0,
        log_scaling_alpha=0.1,
        log_scaling_n_floor=8192.0,
        residual_block=6,
        sconv_kernel_size=4,
        rms_norm_eps=1e-6,
        vocab_size=200192,
        valid_vocabulary=200058,
        eos_token_id=200006,
        context_length=262144,
        loop=LoopConfig(core_start=6, core_end=18, num_passes=3, gate_rank=64),
        expert_rotation="fwht_128",
        draft=None,
    )
    layout = continuation_layout(cfg, prefill_chunk=128, dspark=False)
    pages = {name: torch.zeros((2, *shape), dtype=torch.uint8) for name, shape in page_specs(cfg, dspark=False)}
    pool = SimpleNamespace(layout=layout, pages=pages, config=cfg, ring_len=cfg.ring_len(128))
    pool.codec_layout = lambda regions, buffers, _p=pool: ContinuationPool.codec_layout(_p, regions, buffers)

    prepared = inkling2_contract.prepare({}, {}, pool, vocabulary=cfg.valid_vocabulary, vision=False)
    assert prepared["vision"]["feature_slots"] == 0
    assert prepared["vision"]["max_images"] == 0
    assert IMAGE_TOKEN_ID in prepared["frontend"]["rejected_tokens"]

    prepared_vis = inkling2_contract.prepare({}, {}, pool, vocabulary=cfg.valid_vocabulary, vision=True)
    assert prepared_vis["vision"]["feature_slots"] == 1
    assert prepared_vis["vision"]["max_images"] > 0
    assert IMAGE_TOKEN_ID not in prepared_vis["frontend"].get("rejected_tokens", [])


def test_moe_max_adaptive_tiles_3b_bounds_and_coverage():
    """Verify 3-bucket 16/32/64 tile upper bounds cover all worst-case and skewed routing counts."""
    from hyperflare_jetson_recipes.components.ptq1_0_moe import (
        moe_max_adaptive_tiles,
        moe_max_adaptive_tiles_3b,
    )

    E, K_top = 128, 8
    for M in (256, 384, 512, 640, 768):
        T = M * K_top
        max_t16, max_t32, max_t64 = moe_max_adaptive_tiles_3b(M, K_top, E)

        # Simulate exact kernel tile partitioning on adversarial distributions:
        # (a) maximize t64 (all experts at 33 slots), (b) maximize t32 (17 slots),
        # (c) maximize t16 (1 slot), (d) heavy single-expert hot spot, (e) uniform.
        distributions = [
            [33] * (T // 33) + ([T % 33] if T % 33 else []),
            [17] * min(E, T // 17),
            [1] * min(E, T),
            [M] * K_top,
            [T // E] * E,
        ]
        for counts in distributions:
            counts = (counts + [0] * E)[:E]
            n16 = n32 = n64 = covered = 0
            for c in counts:
                rem = c
                while rem > 32:
                    step = 64 if rem >= 64 else rem
                    n64 += 1
                    covered += step
                    rem -= step
                while rem > 16:
                    step = 32 if rem >= 32 else rem
                    n32 += 1
                    covered += step
                    rem -= step
                while rem > 0:
                    step = 16 if rem >= 16 else rem
                    n16 += 1
                    covered += step
                    rem -= step
            assert covered == sum(counts)
            assert n16 <= max_t16
            assert n32 <= max_t32
            assert n64 <= max_t64

    # Grid-Y budget check at M=512: 3-bucket (380) stays within +12 of 2-bucket 16/32 (368)
    s16, s32 = moe_max_adaptive_tiles(512, K_top, E)
    t16, t32, t64 = moe_max_adaptive_tiles_3b(512, K_top, E)
    assert (s16, s32) == (128, 240)
    assert (t16, t32, t64) == (128, 128, 124)

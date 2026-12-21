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


def test_inkling2_parameters_disk_embed_and_draft_kv_modes(tmp_path):
    from google.protobuf.json_format import ParseDict
    from ignition.preparation import runtime_core_pb2 as wire
    from hyperflare_jetson_recipes.components.disk_embed import (
        DiskQ4EmbedCoreData,
        ENCODING_NVFP4_E4M3_GLOBAL,
        METHOD_IDENTITY,
        q4_0_embed_row_bytes,
    )
    from hyperflare_jetson_recipes.recipes.inkling2_mini.bootstrap import PreparationConfig
    from hyperflare_jetson_recipes.recipes.inkling2_mini.config import DraftConfig
    from hyperflare_jetson_recipes.recipes.inkling2_mini.pool import page_bytes

    # Default parameters remain 100% backwards-compatible.
    default = _resolve_cli([])
    assert default.offload_embed_disk is False
    assert default.draft_kv_mode == "paged"
    assert default.draft_global_ring_len == 2048

    # Valid flags resolve cleanly.
    swa = _resolve_cli(["--offload-embed-disk", "--draft-kv-mode", "swa_ring", "--mtp-draft-tokens", "3"])
    assert swa.offload_embed_disk is True
    assert swa.draft_kv_mode == "swa_ring"
    prep_cfg = PreparationConfig(parameters=swa)
    assert 8 not in prep_cfg.speculative_widths
    assert max(prep_cfg.speculative_widths) == 4

    ring_all = _resolve_cli(["--draft-kv-mode", "ring_all", "--draft-global-ring-len", "4096"])
    assert ring_all.draft_kv_mode == "ring_all"
    assert ring_all.draft_global_ring_len == 4096

    with pytest.raises(UsageError, match="--draft-kv-mode"):
        _resolve_cli(["--draft-kv-mode", "invalid"])
    with pytest.raises(UsageError, match="--draft-global-ring-len"):
        _resolve_cli(["--draft-global-ring-len", "1000"])

    # Verify exact page_bytes and adjust_rank_costs math for swa_ring (-18.2%) and ring_all (-27.3%).
    base_costs = RECIPE.ranks[1]
    ctx_paged = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=default, defaults=RECIPE.parameters)
    c_paged = default.adjust_rank_costs(base_costs, ctx_paged)

    ctx_swa = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=swa, defaults=RECIPE.parameters)
    c_swa = swa.adjust_rank_costs(base_costs, ctx_swa)
    assert c_paged.page_bytes == 2_252_800
    assert c_swa.page_bytes == 1_843_200
    assert c_swa.state_row_bytes == c_paged.state_row_bytes + 2 * 1024 * 1600 - 2 * 204_800

    ring_all_def = _resolve_cli(["--draft-kv-mode", "ring_all"])
    ctx_ra = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=ring_all_def, defaults=RECIPE.parameters)
    c_ra = ring_all_def.adjust_rank_costs(base_costs, ctx_ra)
    assert c_ra.page_bytes == 1_638_400
    assert c_ra.state_row_bytes == c_paged.state_row_bytes + (2 * 1024 + 2048) * 1600 - 3 * 204_800

    # Verify page_bytes helper matches adjust_rank_costs across all modes.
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
        draft=DraftConfig(
            hidden=2304, intermediate=4608, num_layers=3, num_heads=16, num_kv_heads=8,
            head_dim=128, local_layers=frozenset({0, 2}), sliding_window=1024, block_size=8,
            markov_rank=256, target_layers=(6, 24, 42, 48), rope_theta=1000000.0,
            rms_norm_eps=1e-6, max_position_embeddings=1048576,
        ),
    )
    assert page_bytes(cfg, dspark=True, draft_kv_mode="paged") == 2_252_800
    assert page_bytes(cfg, dspark=True, draft_kv_mode="swa_ring") == 1_843_200
    assert page_bytes(cfg, dspark=True, draft_kv_mode="ring_all") == 1_638_400

    # Verify DiskQ4EmbedCoreData geometry & protobuf schema compatibility with unmodified Core.
    qs_row, sc_row = q4_0_embed_row_bytes(2304)
    assert (qs_row, sc_row) == (1152, 144)
    core_data = DiskQ4EmbedCoreData(
        temp_dir=tmp_path,
        qs_path=tmp_path / "qs.bin",
        scales_path=tmp_path / "sc.bin",
        vocab_size=200058,
        hidden_size=2304,
        qs_nbytes=200058 * 1152,
        scales_nbytes=200058 * 144,
    )
    meta = core_data.export_metadata(("embed_stage0", "embed_stage1"))
    assert meta["compressed_vocabulary"] == 200058
    assert meta["token_map"] == []
    assert len(meta["tables"]) == 2
    for idx, tbl in enumerate(meta["tables"]):
        assert tbl["layer"] == idx
        assert tbl["encoding"] == ENCODING_NVFP4_E4M3_GLOBAL == wire.EngramTable.NVFP4_E4M3_GLOBAL
        assert tbl["hash"]["method"] == METHOD_IDENTITY == wire.EngramHash.IDENTITY
        assert tbl["scale_block"] == 16
        assert tbl["global_scale"] == 1.0
        assert tbl["embedding_width"] == 2304
    cat = core_data.resident_catalog(("embed_stage0", "embed_stage1"))
    assert cat["vocabulary"] == 200058
    assert len(cat["tables"]) == 2
    assert cat["tables"][0]["heads"] == 1
    assert [p["row_bytes"] for p in cat["tables"][0]["planes"]] == [1152, 144]
    # Validate protobuf wire message (excluding export-only path list fields replaced by heliopause).
    wire_dict = {
        **meta,
        "tables": [{k: v for k, v in t.items() if k not in ("weights", "scales")} for t in meta["tables"]],
    }
    parsed_engram = ParseDict(wire_dict, wire.Engram())
    assert len(parsed_engram.tables) == 2
    assert parsed_engram.tables[0].encoding == wire.EngramTable.NVFP4_E4M3_GLOBAL
    assert parsed_engram.tables[0].hash.method == wire.EngramHash.IDENTITY


def test_derive_tailskip_cutoff_thresholds_clamps_and_guards():
    from hyperflare_jetson_recipes.recipes.inkling2_mini.bootstrap import derive_tailskip_cutoff

    # Invalid / non-finite / non-positive guards -> AUTO-OFF (None).
    assert derive_tailskip_cutoff(0.0, 20.0, 6) is None
    assert derive_tailskip_cutoff(-5.0, 20.0, 6) is None
    assert derive_tailskip_cutoff(10.0, 0.0, 6) is None
    assert derive_tailskip_cutoff(float("nan"), 20.0, 6) is None
    assert derive_tailskip_cutoff(10.0, float("inf"), 6) is None
    assert derive_tailskip_cutoff(10.0, 20.0, 0) is None
    assert derive_tailskip_cutoff(10.0, 20.0, -2) is None
    assert derive_tailskip_cutoff(10.0, 20.0, True) is None  # type: ignore[arg-type]

    # Flat-slope hardware (<1.15x) or tiny delta_t (<0.40ms/tok) -> AUTO-OFF.
    assert derive_tailskip_cutoff(20.0, 22.0, 6) is None  # 1.10x, 0.333ms/tok
    assert derive_tailskip_cutoff(1.0, 1.5, 6) is None    # 1.50x, but delta_t=0.083ms < 0.40ms
    assert derive_tailskip_cutoff(100.0, 114.0, 6) is None  # 1.14x < 1.15x

    # GB10/Orin-like 1.59x slope (L=2->8, steps=6):
    # t_floor=27.0, t_full=42.93 -> delta_t=2.655, t_typ=34.965 -> 2*delta_t/t_typ = 0.1519.
    cutoff_mid = derive_tailskip_cutoff(27.0, 42.93, steps=6)
    assert cutoff_mid == 0.1519

    # Lower clamp (0.08): slope=1.20x, steps=6 -> delta_t/t_typ = 0.20/(6*1.10) = 0.0303 -> 2x = 0.0606 -> clamped to 0.08.
    assert derive_tailskip_cutoff(20.0, 24.0, 6) == 0.08

    # Upper clamp (0.22): steep Orin Nano MoE slope (e.g. 2.5x over 6 steps) -> clamped to 0.22.
    assert derive_tailskip_cutoff(20.0, 50.0, 6) == 0.22


def test_inkling2_parameters_tailskip_cli_validation():
    default = _resolve_cli([])
    assert default.tailskip == "off"
    assert default.tailskip_min_survival is None
    assert default.tailskip_min_l == 2

    auto_cfg = _resolve_cli(["--tailskip", "auto"])
    assert auto_cfg.tailskip == "auto"
    assert auto_cfg.tailskip_min_survival is None
    assert auto_cfg.tailskip_min_l == 2

    on_cfg = _resolve_cli(["--tailskip", "on", "--tailskip-min-survival", "0.18", "--tailskip-min-l", "3"])
    assert on_cfg.tailskip == "on"
    assert on_cfg.tailskip_min_survival == pytest.approx(0.18)
    assert on_cfg.tailskip_min_l == 3

    # --tailskip-min-survival rejected unless --tailskip on.
    with pytest.raises(UsageError, match="--tailskip on"):
        _resolve_cli(["--tailskip-min-survival", "0.15"])
    with pytest.raises(UsageError, match="--tailskip on"):
        _resolve_cli(["--tailskip", "auto", "--tailskip-min-survival", "0.15"])

    # Out-of-range / non-finite min_survival rejected.
    with pytest.raises(UsageError):
        _resolve_cli(["--tailskip", "on", "--tailskip-min-survival", "0.0"])
    with pytest.raises(UsageError):
        _resolve_cli(["--tailskip", "on", "--tailskip-min-survival", "nan"])

    # --tailskip-min-l < 1 rejected.
    with pytest.raises(UsageError):
        _resolve_cli(["--tailskip", "auto", "--tailskip-min-l", "0"])

    # Rejected when DSpark speculation is disabled (--mtp-draft-tokens 0).
    with pytest.raises(UsageError):
        _resolve_cli(["--mtp-draft-tokens", "0", "--tailskip", "auto"])
    with pytest.raises(UsageError):
        _resolve_cli(["--mtp-draft-tokens", "0", "--tailskip", "on"])


def test_compute_tailskip_effective_limits():
    from hyperflare_jetson_recipes.recipes.inkling2_mini.dspark import compute_tailskip_effective_limits

    # Row 0: high-confidence streak -> keeps full w=8.
    # Row 1: sharp entropy spike at step 0 -> cuts at min_l=2.
    # Row 2: gradual decay (0.8, 0.7 -> 0.56 >= 0.15; *0.2 -> 0.112 < 0.15) -> eff_limit=3.
    # Row 3: NaN at step 1 -> cuts at step 1 (eff_limit=2).
    conf = torch.tensor(
        [
            [0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95],
            [0.05, 0.05, 0.99, 0.99, 0.99, 0.99, 0.99],
            [0.80, 0.70, 0.20, 0.99, 0.99, 0.99, 0.99],
            [0.90, float("nan"), 0.99, 0.99, 0.99, 0.99, 0.99],
        ],
        dtype=torch.float32,
    )
    limits = torch.tensor([8, 8, 8, 8], dtype=torch.int32)
    active = torch.tensor([True, True, True, True], dtype=torch.bool)
    eff = compute_tailskip_effective_limits(conf, limits, active, min_survival_cutoff=0.15, min_l=2)
    assert eff.dtype == torch.int32
    assert eff.tolist() == [8, 2, 3, 2]

    # min_l=1 allows cutting all the way down to 1 on low confidence or NaN/out-of-range.
    conf_bad = torch.tensor(
        [
            [0.10, 0.99, 0.99],
            [float("nan"), 0.99, 0.99],
            [-0.5, 0.99, 0.99],
            [1.5, 0.99, 0.99],
        ],
        dtype=torch.float32,
    )
    eff_min1 = compute_tailskip_effective_limits(
        conf_bad,
        torch.tensor([4, 4, 4, 4], dtype=torch.int32),
        torch.tensor([True, True, True, True], dtype=torch.bool),
        min_survival_cutoff=0.15,
        min_l=1,
    )
    assert eff_min1.tolist() == [1, 1, 1, 1]

    # eff_limit <= limits invariant and inactive-lane passthrough.
    eff_capped = compute_tailskip_effective_limits(
        torch.full((3, 7), 0.95, dtype=torch.float32),
        torch.tensor([1, 3, 6], dtype=torch.int32),
        torch.tensor([True, True, False], dtype=torch.bool),
        min_survival_cutoff=0.15,
        min_l=2,
    )
    assert eff_capped.tolist() == [1, 3, 6]


def test_format_tailskip_proposal_confidence_sentinels():
    from hyperflare_jetson_recipes.recipes.inkling2_mini.dspark import format_tailskip_proposal_confidence

    pub = format_tailskip_proposal_confidence(
        torch.tensor(
            [
                [0.8, 0.3, 0.2, 0.9, 0.9],
                [0.9, 0.9, 0.9, 0.9, 0.9],
                [float("nan"), 1.5, -0.2, 0.5, 0.5],
            ],
            dtype=torch.float32,
        ),
        torch.tensor([3, 2, 2], dtype=torch.int32),
        torch.tensor([5, 6, 4], dtype=torch.int32),
        torch.tensor([True, False, True], dtype=torch.bool),
    )
    assert pub.dtype == torch.float32
    # Row 0: active, eff=3 (offered d=0,1), limit=5 (cut d=2,3 -> -1.0; d=4 beyond limit -> 0.0)
    assert pub[0].tolist() == pytest.approx([0.8, 0.3, -1.0, -1.0, 0.0])
    # Row 1: inactive -> all 0.0 (never -1.0)
    assert pub[1].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]
    # Row 2: active, eff=2 (offered d=0 NaN->0.0), limit=4 (cut d=1,2 -> -1.0; d=3,4 beyond limit -> 0.0)
    assert pub[2].tolist() == pytest.approx([0.0, -1.0, -1.0, 0.0, 0.0])


def test_tailskip_online_step_early_exit_sequence_and_sentinels():
    from hyperflare_jetson_recipes.recipes.inkling2_mini.dspark import (
        compute_tailskip_effective_limits,
        format_tailskip_proposal_confidence,
        tailskip_online_step,
    )

    # Single-lane B=1 scenarios covering:
    # 1) Immediate low-confidence spike at step 0 (c0=0.05 < 0.17, min_l=2):
    #    step 0 runs (d_keep=1 -> econ_len=2), then lookahead IMMEDIATELY closes open_lane
    #    so step 1..6 ALL early-exit (d_keep=0)!
    # 2) Gradual decay (0.80, 0.70 -> 0.56 >= 0.17; *0.20 = 0.112 < 0.17 -> eff_limit=3):
    #    steps 0, 1, 2 run (d_keep=1), steps 3..6 early-exit (d_keep=0).
    # 3) Exact equality boundary (0.50 * 0.34 == 0.17 >= 0.17, *1.0 == 0.17 -> keeps going).
    # 4) All-high streak -> all 7 steps run (d_keep=1), eff_limit=8.
    cases = [
        ([0.05, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99], 8, 2, 0.17, [1, 0, 0, 0, 0, 0, 0], 2),
        ([0.80, 0.70, 0.20, 0.99, 0.99, 0.99, 0.99], 8, 2, 0.17, [1, 1, 1, 0, 0, 0, 0], 3),
        ([0.50, 0.34, 1.00, 0.10, 0.99, 0.99, 0.99], 8, 2, 0.17, [1, 1, 1, 1, 0, 0, 0], 4),
        ([0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95], 8, 2, 0.17, [1, 1, 1, 1, 1, 1, 1], 8),
        ([0.05, 0.05, 0.99, 0.99, 0.99, 0.99, 0.99], 8, 3, 0.17, [1, 1, 0, 0, 0, 0, 0], 3),
        ([0.10, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99], 8, 1, 0.17, [1, 0, 0, 0, 0, 0, 0], 1),
        ([0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95], 1, 2, 0.17, [0, 0, 0, 0, 0, 0, 0], 1),
        ([0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95], 4, 2, 0.17, [1, 1, 1, 0, 0, 0, 0], 4),
    ]
    for probs_list, lim, min_l, cutoff, exp_keeps, exp_eff in cases:
        conf_full = torch.tensor([probs_list], dtype=torch.float32)
        limits = torch.tensor([lim], dtype=torch.int32)
        active = torch.tensor([True], dtype=torch.bool)
        limits_i64 = limits.to(torch.int64)

        s_prob = torch.ones((1,), dtype=torch.float64)
        open_lane = active.clone()
        econ_len = torch.ones((1,), dtype=torch.int64)
        online_conf = torch.zeros((1, 7), dtype=torch.float32)
        valid_draft = torch.zeros((1, 7), dtype=torch.bool)
        keeps = []
        for i in range(7):
            can_try = open_lane & ((i + 2) <= limits_i64)
            d_keep = int(can_try.any().item())
            keeps.append(d_keep)
            # Simulate skipped steps never producing valid probability (poisoned NaN if read)
            c_i = torch.where(can_try, conf_full[:, i], torch.tensor([0.0]))
            online_conf[:, i] = c_i
            s_prob, open_lane, econ_len = tailskip_online_step(
                c_i, s_prob, open_lane, econ_len, can_try,
                step_index=i, min_survival_cutoff=cutoff, min_l=min_l,
            )
            valid_draft[:, i] = can_try & (i < limits - 1)

        eff_online = torch.where(active, torch.minimum(limits_i64, econ_len), limits_i64).to(torch.int32)
        eff_offline = compute_tailskip_effective_limits(conf_full, limits, active, min_survival_cutoff=cutoff, min_l=min_l)
        assert keeps == exp_keeps
        assert eff_online.item() == exp_eff
        assert eff_online.tolist() == eff_offline.tolist()

        # Verify valid_draft masked to eff_limit - 1 and exact -1.0 sentinels on skipped suffix steps
        cols = torch.arange(7)[None, :]
        valid_masked = valid_draft & (cols < (eff_online[:, None] - 1))
        assert valid_masked[0].tolist() == [i < exp_eff - 1 for i in range(7)]
        pub = format_tailskip_proposal_confidence(online_conf, eff_online, limits, active)[0]
        for i in range(7):
            if i < exp_eff - 1:
                assert pub[i].item() == pytest.approx(probs_list[i])
            elif i < lim - 1:
                assert pub[i].item() == -1.0
            else:
                assert pub[i].item() == 0.0


def test_bonsai_and_default_early_exit_invariance():
    import inspect
    from hyperflare_jetson_recipes.components.draft_sampling import (
        PreparedDraftDistribution,
        PreparedDraftProposal,
    )
    from hyperflare_jetson_recipes.components.pq2_q8_linear import op_q4_0_folded_head_add_softcap_fp32
    from hyperflare_jetson_recipes.components.probability_normalization import PreparedProbabilityNormalization
    from hyperflare_jetson_recipes.components.speculation import PreparedSpeculativeDistributions
    from hyperflare_jetson_recipes.recipes.inkling2_mini.dspark import PreparedDSparkRound

    assert inspect.signature(op_q4_0_folded_head_add_softcap_fp32._init_fn).parameters["d_keep"].default is None
    assert inspect.signature(PreparedDraftProposal.__init__).parameters["keep_flag"].default is None
    assert inspect.signature(PreparedDraftDistribution.__init__).parameters["keep_flag"].default is None
    assert inspect.signature(PreparedDraftDistribution.run).parameters["d_keep"].default is None
    assert inspect.signature(PreparedSpeculativeDistributions.run).parameters["d_active_m"].default is None
    assert inspect.signature(PreparedProbabilityNormalization.run).parameters["d_active_m"].default is None
    assert inspect.signature(PreparedDSparkRound.__init__).parameters["support_tailskip_early_exit"].default is False


def test_inkling2_parameters_embed_gpu_cache_slots_validation():
    default = _resolve_cli([])
    assert default.offload_embed_disk is False
    assert default.embed_gpu_cache_slots == 0

    offload_only = _resolve_cli(["--offload-embed-disk"])
    assert offload_only.offload_embed_disk is True
    assert offload_only.embed_gpu_cache_slots == 0

    cached = _resolve_cli(["--offload-embed-disk", "--embed-gpu-cache-slots", "16384"])
    assert cached.offload_embed_disk is True
    assert cached.embed_gpu_cache_slots == 16384

    for valid in ("4", "1024", "8192", "32768"):
        assert _resolve_cli(["--offload-embed-disk", "--embed-gpu-cache-slots", valid]).embed_gpu_cache_slots == int(valid)

    with pytest.raises(UsageError, match="--offload-embed-disk"):
        _resolve_cli(["--embed-gpu-cache-slots", "16384"])
    for bad in ("1", "2", "3", "6", "12000", "24576"):
        with pytest.raises(UsageError, match="power of 2 >= 4"):
            _resolve_cli(["--offload-embed-disk", "--embed-gpu-cache-slots", bad])


def test_disk_embed_gpu_cache_geometry_and_default_invariance():
    import inspect
    from hyperflare_jetson_recipes.components.disk_embed import DiskQ4EmbedGpuCache, DiskQ4EmbedState

    assert inspect.signature(DiskQ4EmbedState.allocate).parameters["gpu_cache_slots"].default == 0
    cache = DiskQ4EmbedGpuCache.allocate(16384, vocab_size=200058, hidden_size=2304, device=torch.device("cpu"))
    assert cache.slots == 16384
    assert cache.num_sets == 4096
    assert cache.qs.shape == (16384, 1152)
    assert cache.scales.shape == (16384, 144)
    assert cache.tags.shape == (4096, 4)
    assert cache.rr.shape == (4096,)
    assert cache.nbytes == 16384 * (1152 + 144) + 4096 * (16 + 1)
    assert len(cache.zero_tensors()) == 4

    with pytest.raises(ValueError, match="power of 2 >= 4"):
        DiskQ4EmbedGpuCache.allocate(100, vocab_size=200058, hidden_size=2304, device=torch.device("cpu"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for SM87 GPU embed cache kernel test")
def test_disk_embed_gpu_cache_cuda_bit_exact_and_graph_safe():
    from hyperflare_jetson_recipes.components.pq2_q8_linear import (
        op_q4_0_gpu_cache_insert,
        op_q4_0_gpu_cache_lookup,
        op_q4_0_hybrid_embed_dequant_bf16,
        q4_0_embedding,
    )

    torch.manual_seed(42)
    device = torch.device("cuda")
    V, H = 4096, 2304
    nb32 = H // 32
    full_qs = torch.randint(0, 256, (V, H // 2), dtype=torch.uint8, device=device)
    full_sc = (torch.randn((V, nb32), device=device) * 0.1).to(torch.float16).view(torch.uint8)

    slots = 64
    num_sets = slots // 4
    cache_qs = torch.zeros((slots, H // 2), dtype=torch.uint8, device=device)
    cache_sc = torch.zeros((slots, H // 16), dtype=torch.uint8, device=device)
    cache_tags = torch.zeros((num_sets, 4), dtype=torch.int32, device=device)
    cache_rr = torch.zeros((num_sets,), dtype=torch.uint8, device=device)

    def run_step(ids: torch.Tensor, total_rows: int):
        flat = ids.reshape(-1)
        n = flat.numel()
        cold_ids = torch.empty((total_rows,), dtype=torch.int64, device=device)
        hit_slots = torch.empty((n,), dtype=torch.int32, device=device)
        op_q4_0_gpu_cache_lookup(flat, cache_tags, cold_ids, hit_slots, V, num_sets)
        staged_qs = torch.zeros((total_rows, H // 2), dtype=torch.uint8, device=device)
        staged_sc = torch.zeros((total_rows, H // 16), dtype=torch.uint8, device=device)
        for i in range(n):
            cid = int(cold_ids[i].item())
            if cid >= 0:
                staged_qs[i].copy_(full_qs[cid])
                staged_sc[i].copy_(full_sc[cid])
        out = torch.empty((n, H), dtype=torch.bfloat16, device=device)
        op_q4_0_hybrid_embed_dequant_bf16(cache_qs, cache_sc, staged_qs, staged_sc, hit_slots, cold_ids, out, slots)
        op_q4_0_gpu_cache_insert(cold_ids, staged_qs, staged_sc, cache_qs, cache_sc, cache_tags, cache_rr, n, H, num_sets)
        ref = q4_0_embedding(
            full_qs.view(torch.int32).reshape(-1),
            full_sc.view(torch.float16).reshape(-1),
            flat,
            vocab_size=V,
            hidden_size=H,
        )
        assert (out - ref).abs().max().item() == 0.0
        return int((hit_slots >= 0).sum().item()), int((cold_ids[:n] >= 0).sum().item()), cold_ids

    b1 = torch.tensor([0, 7, 7, -1, V, 100, 100, 200, 300, 400, 500, 600], dtype=torch.int32, device=device)
    h1, m1, c1 = run_step(b1, 16)
    assert h1 == 0 and m1 == 10 and (c1[12:] == -1).all()

    h2, m2, c2 = run_step(b1, 16)
    assert h2 == 10 and m2 == 0 and (c2 == -1).all()

    for _ in range(10):
        run_step(torch.randint(-2, V + 2, (256,), dtype=torch.int64, device=device), 256)

    g_ids = torch.tensor([0, 7, 100, 200, 300], dtype=torch.int32, device=device)
    run_step(g_ids, 6)
    g_cold = torch.empty((6,), dtype=torch.int64, device=device)
    g_hits = torch.empty((5,), dtype=torch.int32, device=device)
    g_sq = torch.zeros((6, H // 2), dtype=torch.uint8, device=device)
    g_ss = torch.zeros((6, H // 16), dtype=torch.uint8, device=device)
    g_out = torch.empty((5, H), dtype=torch.bfloat16, device=device)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        op_q4_0_gpu_cache_lookup(g_ids, cache_tags, g_cold, g_hits, V, num_sets)
        op_q4_0_hybrid_embed_dequant_bf16(cache_qs, cache_sc, g_sq, g_ss, g_hits, g_cold, g_out, slots)
        op_q4_0_gpu_cache_insert(g_cold, g_sq, g_ss, cache_qs, cache_sc, cache_tags, cache_rr, 5, H, num_sets)
    g.replay()
    torch.cuda.synchronize()
    ref_g = q4_0_embedding(
        full_qs.view(torch.int32).reshape(-1),
        full_sc.view(torch.float16).reshape(-1),
        g_ids,
        vocab_size=V,
        hidden_size=H,
    )
    assert (g_out - ref_g).abs().max().item() == 0.0
    assert (g_cold == -1).all()

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios model contract for Qwen4-35B-A3B (with optional disk-backed PLE/Engram + native MTP + Vision)."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import PAGE_TOKENS
from .vision import FEATURES, MAX_IMAGES, PATCH_CAPACITIES

DEFAULT_IMAGE_TOKEN_ID = 248056

VISION = {
    "features_per_request": FEATURES,
    "max_images": MAX_IMAGES,
    "patches_per_feature": 4,
    "patch_capacities": list(PATCH_CAPACITIES),
}


def frontend(*, enable_prefix_boundary: bool = True, vision: bool = False, image_token_id: int = DEFAULT_IMAGE_TOKEN_ID):
    images = {}
    if vision:
        images = dict(
            image_tokens=dict(feature_token=image_token_id, span=None),
            image_preparation=p.QWEN_IMAGE_PREPARATION,
            image_layout=p.QWEN_IMAGE_LAYOUT,
        )
    return c.frontend(
        tools=p.QWEN_CODER,
        wrapping_newlines=1,
        terminal_markers=["<tool_call>"],
        assistant_marker="<|im_start|>assistant\n",
        message_end_markers=["<|im_end|>"],
        # Only snapshot system prefixes (before generation begins) so multi-rank snapshot1 never
        # races with post-EOS peer state. Disabled when DFlash-2 uses an un-snapshotted ring KV.
        prefix_boundary=c.prefix_boundary(["system"]) if enable_prefix_boundary else None,
        position_dimensions=3 if vision else 0,
        **images,
    )


def prepare_contract(
    signatures,
    buffers,
    pool,
    *,
    vocabulary: int,
    draft_lag: int | None = None,
    embedding_tables: tuple[int, ...] = (),
    enable_prefix_boundary: bool = True,
    image_slots: int = 0,
    image_token_id: int = DEFAULT_IMAGE_TOKEN_ID,
):
    kinds = {s.kind for s in signatures.values()}
    vision = image_slots > 0
    if "vision" in kinds and not vision:
        raise ValueError("vision graphs require the image frontend and feature storage")
    inputs = {kind: c.text_inputs(kind) for kind in kinds if kind != "vision"}
    if vision:
        vis_fields = {field for s in signatures.values() if s.kind == "vision" for field in s.inputs}
        vis_fields.add("vision_pixel_values")
        inputs["vision"] = c.vision_inputs(vis_fields)
    if "decode" in inputs:
        inputs["decode"].pop("token_ids", None)
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        None
        if draft_lag is None
        else dict(
            state=c.state_view("state_pool", pool.layout.row_bytes, offset=consumed.offset, nbytes=consumed.nbytes),
            lag_tokens=draft_lag,
        )
    )
    pending = c.state_view("request_pending_token", 8)
    regions = [
        c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE)
        for name, tensor in pool.pages.items()
    ]
    graphs = c.graph_contracts(
        signatures,
        inputs,
        continuation=continuation,
        pending=pending,
        cursor=cursor,
        embedding_tables=embedding_tables,
    )
    if vision:
        pixel_binding = inputs["vision"]["vision_pixel_values"]
        for g in graphs:
            if g["kind"] == p.VISION and not any(v["buffer"] == "vision_pixel_values" for v in g["inputs"]):
                g["inputs"].append(dict(pixel_binding))
        prefill_kinds = (p.PREFILL, p.SCORED_PREFILL) + (
            (p.TERMINAL_PREFILL,) if hasattr(p, "TERMINAL_PREFILL") else ()
        )
        missing = [
            g["graph"]
            for g in graphs
            if g["kind"] in prefill_kinds
            and not any(v["source"] == p.PROMPT_POSITION for v in g["inputs"])
        ]
        if missing:
            raise ValueError("three-axis prefill graphs must bind prompt positions: " + ", ".join(missing))
    page_tables = [dict(buffer="page_tables", page_offset=0)]
    if draft_lag is not None and "draft_page_tables" in buffers:
        page_tables.append(dict(buffer="draft_page_tables", page_offset=1))
    return c.model_contract(
        vocabulary=vocabulary,
        page_tokens=PAGE_TOKENS,
        page_tables=page_tables,
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=c.default_field_encoding),
        regions=[
            dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
            *regions,
        ],
        graphs=graphs,
        vision={**VISION, "feature_slots": image_slots} if vision else None,
        frontend=frontend(
            enable_prefix_boundary=enable_prefix_boundary,
            vision=vision,
            image_token_id=image_token_id,
        ),
    )

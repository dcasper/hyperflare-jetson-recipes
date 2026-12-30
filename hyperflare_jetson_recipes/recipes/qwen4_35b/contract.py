# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios model contract for Qwen4-35B-A3B (with optional disk-backed PLE/Engram + native MTP)."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import PAGE_TOKENS


def frontend(*, enable_prefix_boundary: bool = True):
    return c.frontend(
        tools=p.QWEN_CODER,
        wrapping_newlines=1,
        terminal_markers=["<tool_call>"],
        assistant_marker="<|im_start|>assistant\n",
        message_end_markers=["<|im_end|>"],
        # Only snapshot system prefixes (before generation begins) so multi-rank snapshot1 never
        # races with post-EOS peer state. Disabled when DFlash-2 uses an un-snapshotted ring KV.
        prefix_boundary=c.prefix_boundary(["system"]) if enable_prefix_boundary else None,
        position_dimensions=0,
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
):
    kinds = {s.kind for s in signatures.values()}
    inputs = {kind: c.text_inputs(kind) for kind in kinds}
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
        vision=None,
        frontend=frontend(enable_prefix_boundary=enable_prefix_boundary),
    )

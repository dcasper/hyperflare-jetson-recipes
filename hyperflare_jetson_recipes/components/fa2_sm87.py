# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone vendored SM87 FlashAttention-2 (BF16, FP8, K4V8) with GPU-side CUDA-graph planner."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
import math
from pathlib import Path

import torch
from torch.utils.cpp_extension import load as load_cpp_extension
import triton
import triton.language as tl

from ignition.preparation.persistent import persistent_empty

KV_MODE_BF16 = 0
KV_MODE_FP8 = 1
KV_MODE_K4_INT4_V8 = 2
KV_MODE_K4_E2M1_V8 = 3

_KV_MODE_BY_NAME = {
    "bf16": KV_MODE_BF16,
    "fp8": KV_MODE_FP8,
    "k4v8": KV_MODE_K4_INT4_V8,
    "k4v8_int4": KV_MODE_K4_INT4_V8,
    "k4v8_e2m1": KV_MODE_K4_E2M1_V8,
}


@lru_cache(maxsize=1)
def _fa2_sm87_ext():
    import importlib.util, os
    name = "hyperflare_fa2_sm87_cuda"
    for root in (
        os.environ.get("TORCH_EXTENSIONS_DIR"),
        os.path.expanduser("~/.cache/torch_extensions"),
        "/home/david/.cache/torch_extensions",
    ):
        if not root:
            continue
        for cand in (
            Path(root) / name / f"{name}.so",
            *Path(root).glob(f"*/{name}/{name}.so"),
        ):
            if cand.is_file():
                spec = importlib.util.spec_from_file_location(name, str(cand))
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    return mod
    csrc_dir = Path(__file__).resolve().parents[1] / "csrc" / "fa2_sm87"
    return load_cpp_extension(
        name="hyperflare_fa2_sm87_cuda",
        sources=[
            str(csrc_dir / "fa2_sm87_ops.cu"),
            str(csrc_dir / "fa2_sm87_paged_bf16.cu"),
            str(csrc_dir / "fa2_sm87_paged_fp8.cu"),
            str(csrc_dir / "fa2_sm87_paged_k4_int4.cu"),
            str(csrc_dir / "fa2_sm87_paged_k4_e2m1.cu"),
            str(csrc_dir / "fa2_sm87_ragged.cu"),
        ],
        extra_include_paths=[str(csrc_dir)],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++20"],
        verbose=False,
    )


def k4v8_layer_bytes(page_size: int, num_kv_heads: int, head_dim: int) -> int:
    """Byte footprint of one K4V8 layer in a packed uint8 page (K4 + K_sf + FP8 V)."""
    k_plane = page_size * num_kv_heads * (head_dim // 2)
    ksf_plane = page_size * num_kv_heads * (head_dim // 16)
    v_plane = page_size * num_kv_heads * head_dim
    return k_plane + ksf_plane + v_plane


@triton.jit
def _fa2_sm87_paged_plan_kernel(
    pt_ptr, seqlens_ptr, cu_ptr,
    stride_pt_b, stride_pt_p,
    qo_indptr_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    kv_last_len_ptr,
    req_idx_ptr,
    qo_tile_ptr,
    kv_tile_ptr,
    o_indptr_ptr,
    kv_chunk_ptr,
    total_rows_ptr,
    merge_indptr_ptr,
    valid_mask_ptr,
    BATCH_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    CTA_TILE_Q: tl.constexpr,
    PADDED_BATCH_SIZE: tl.constexpr,
    TOTAL_NUM_ROWS: tl.constexpr,
    WINDOW_LEFT: tl.constexpr,
    SPLIT_KV: tl.constexpr,
):
    for b in range(BATCH_SIZE + 1):
        tl.store(qo_indptr_ptr + b, tl.load(cu_ptr + b))
    actual_total_rows = tl.load(cu_ptr + BATCH_SIZE)
    tl.store(total_rows_ptr, actual_total_rows)

    kv_cursor = 0
    max_eff_kv = 1
    tl.store(kv_indptr_ptr + 0, 0)
    for b in range(BATCH_SIZE):
        seqlen = tl.load(seqlens_ptr + b)
        q_len = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
        if (seqlen > 0) & (q_len > 0):
            n_pages = (seqlen + PAGE_SIZE - 1) // PAGE_SIZE
            last_len = ((seqlen - 1) % PAGE_SIZE) + 1
        else:
            n_pages = 0
            last_len = 0
        for p in range(n_pages):
            page_id = tl.load(pt_ptr + b * stride_pt_b + p * stride_pt_p)
            tl.store(kv_indices_ptr + kv_cursor + p, page_id)
        kv_cursor += n_pages
        tl.store(kv_indptr_ptr + b + 1, kv_cursor)
        tl.store(kv_last_len_ptr + b, last_len)
        if WINDOW_LEFT >= 0:
            win_pages = (WINDOW_LEFT + CTA_TILE_Q + PAGE_SIZE - 1) // PAGE_SIZE
            eff = tl.minimum(win_pages, n_pages)
        else:
            eff = n_pages
        max_eff_kv = tl.maximum(max_eff_kv, eff)

    kv_chunk_pages = 1
    if SPLIT_KV:
        min_chunk = tl.maximum(128 // PAGE_SIZE, 1)
        lo = min_chunk
        hi = tl.maximum(max_eff_kv, min_chunk)
        for _ in range(16):
            mid = (lo + hi) // 2
            total_ctas = 0
            for b in range(BATCH_SIZE):
                q_len = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
                n_pages = tl.load(kv_indptr_ptr + b + 1) - tl.load(kv_indptr_ptr + b)
                if (q_len > 0) & (n_pages > 0):
                    if WINDOW_LEFT >= 0:
                        win_pages = (WINDOW_LEFT + CTA_TILE_Q + PAGE_SIZE - 1) // PAGE_SIZE
                        eff = tl.minimum(win_pages, n_pages)
                    else:
                        eff = n_pages
                    eff = tl.maximum(eff, 1)
                    num_tiles_q = (q_len * GQA_GROUP + CTA_TILE_Q - 1) // CTA_TILE_Q
                    num_chunks = (eff + mid - 1) // mid
                    total_ctas += num_tiles_q * num_chunks
            if total_ctas <= PADDED_BATCH_SIZE:
                hi = mid
            else:
                lo = mid + 1
        kv_chunk_pages = hi
        tl.store(kv_chunk_ptr, kv_chunk_pages * PAGE_SIZE)
    else:
        tl.store(kv_chunk_ptr, 2147483647)

    cta_cursor = 0
    o_cursor = 0
    row_cursor = 0
    tl.store(o_indptr_ptr + 0, 0)
    if SPLIT_KV:
        tl.store(merge_indptr_ptr + 0, 0)

    for b in range(BATCH_SIZE):
        q_len = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
        n_pages = tl.load(kv_indptr_ptr + b + 1) - tl.load(kv_indptr_ptr + b)
        has_work = (q_len > 0) & (n_pages > 0)
        if has_work:
            if WINDOW_LEFT >= 0:
                win_pages = (WINDOW_LEFT + CTA_TILE_Q + PAGE_SIZE - 1) // PAGE_SIZE
                eff = tl.minimum(win_pages, n_pages)
            else:
                eff = n_pages
            eff = tl.maximum(eff, 1)
            num_tiles_q = (q_len * GQA_GROUP + CTA_TILE_Q - 1) // CTA_TILE_Q
            num_chunks = (eff + kv_chunk_pages - 1) // kv_chunk_pages if SPLIT_KV else 1
        else:
            num_tiles_q = 0
            num_chunks = 0
        for qt in range(num_tiles_q):
            for kt in range(num_chunks):
                tl.store(req_idx_ptr + cta_cursor, b)
                tl.store(qo_tile_ptr + cta_cursor, qt)
                tl.store(kv_tile_ptr + cta_cursor, kt)
                cta_cursor += 1
        if SPLIT_KV:
            for _ in range(q_len):
                o_cursor += num_chunks
                row_cursor += 1
                tl.store(merge_indptr_ptr + row_cursor, o_cursor)
        else:
            o_cursor += q_len
        tl.store(o_indptr_ptr + b + 1, o_cursor)

    if SPLIT_KV:
        while row_cursor < TOTAL_NUM_ROWS:
            row_cursor += 1
            tl.store(merge_indptr_ptr + row_cursor, o_cursor)

    for i in range(PADDED_BATCH_SIZE):
        tl.store(valid_mask_ptr + i, (i < cta_cursor).to(tl.uint8))


@triton.jit
def _fa2_sm87_ragged_plan_kernel(
    cu_ptr,
    qo_indptr_ptr,
    kv_indptr_ptr,
    req_idx_ptr,
    qo_tile_ptr,
    kv_tile_ptr,
    o_indptr_ptr,
    kv_chunk_ptr,
    total_rows_ptr,
    merge_indptr_ptr,
    valid_mask_ptr,
    BATCH_SIZE: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    CTA_TILE_Q: tl.constexpr,
    PADDED_BATCH_SIZE: tl.constexpr,
    TOTAL_NUM_ROWS: tl.constexpr,
    SPLIT_KV: tl.constexpr,
):
    for b in range(BATCH_SIZE + 1):
        val = tl.load(cu_ptr + b)
        tl.store(qo_indptr_ptr + b, val)
        tl.store(kv_indptr_ptr + b, val)
    actual_total_rows = tl.load(cu_ptr + BATCH_SIZE)
    tl.store(total_rows_ptr, actual_total_rows)

    max_kv = 1
    for b in range(BATCH_SIZE):
        seq = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
        max_kv = tl.maximum(max_kv, seq)

    kv_chunk = 2147483647
    if SPLIT_KV:
        min_chunk = 128
        lo = 1
        hi = tl.maximum((max_kv + min_chunk - 1) // min_chunk, 1)
        for _ in range(16):
            mid = (lo + hi) // 2
            chunk_toks = mid * min_chunk
            total_ctas = 0
            for b in range(BATCH_SIZE):
                seq = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
                if seq > 0:
                    num_tiles_q = (seq * GQA_GROUP + CTA_TILE_Q - 1) // CTA_TILE_Q
                    num_chunks = (seq + chunk_toks - 1) // chunk_toks
                    total_ctas += num_tiles_q * num_chunks
            if total_ctas <= PADDED_BATCH_SIZE:
                hi = mid
            else:
                lo = mid + 1
        kv_chunk = hi * min_chunk
        tl.store(kv_chunk_ptr, kv_chunk)
    else:
        tl.store(kv_chunk_ptr, 2147483647)

    cta_cursor = 0
    o_cursor = 0
    row_cursor = 0
    tl.store(o_indptr_ptr + 0, 0)
    if SPLIT_KV:
        tl.store(merge_indptr_ptr + 0, 0)

    for b in range(BATCH_SIZE):
        seq = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
        if seq > 0:
            num_tiles_q = (seq * GQA_GROUP + CTA_TILE_Q - 1) // CTA_TILE_Q
            num_chunks = (seq + kv_chunk - 1) // kv_chunk if SPLIT_KV else 1
        else:
            num_tiles_q = 0
            num_chunks = 0
        for qt in range(num_tiles_q):
            for kt in range(num_chunks):
                tl.store(req_idx_ptr + cta_cursor, b)
                tl.store(qo_tile_ptr + cta_cursor, qt)
                tl.store(kv_tile_ptr + cta_cursor, kt)
                cta_cursor += 1
        if SPLIT_KV:
            for _ in range(seq):
                o_cursor += num_chunks
                row_cursor += 1
                tl.store(merge_indptr_ptr + row_cursor, o_cursor)
        else:
            o_cursor += seq
        tl.store(o_indptr_ptr + b + 1, o_cursor)

    if SPLIT_KV:
        while row_cursor < TOTAL_NUM_ROWS:
            row_cursor += 1
            tl.store(merge_indptr_ptr + row_cursor, o_cursor)

    for i in range(PADDED_BATCH_SIZE):
        tl.store(valid_mask_ptr + i, (i < cta_cursor).to(tl.uint8))


class FA2SM87Workspace:
    """Shared persistent FA2 workspace reused sequentially across all graphs and layers."""

    def __init__(self, device: torch.device, *, float_bytes: int = 32 << 20, int_bytes: int = 8 << 20):
        self.device = device
        self.float_buf = persistent_empty((float_bytes,), torch.uint8, device)
        self.int_buf = persistent_empty((int_bytes,), torch.uint8, device)
        self._csr_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        csr = tuple(t for bufs in self._csr_cache.values() for t in bufs)
        return (self.float_buf, self.int_buf, *csr)

    def csr_buffers(self, batch_size: int, max_pages: int):
        key = (batch_size, max_pages)
        bufs = self._csr_cache.get(key)
        if bufs is None:
            bufs = (
                persistent_empty((batch_size + 1,), torch.int32, self.device),
                persistent_empty((batch_size + 1,), torch.int32, self.device),
                persistent_empty((max(1, batch_size * max_pages),), torch.int32, self.device),
                persistent_empty((batch_size,), torch.int32, self.device),
            )
            self._csr_cache[key] = bufs
        return bufs


@torch.library.custom_op("bonsai::fa2_sm87_paged_run_packed", mutates_args=("output", "float_buf"))
def _op_fa2_sm87_paged_run_packed(
    q: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    layer_idx: int,
    num_layers: int,
    page_size: int,
    num_kv_heads: int,
    head_dim: int,
    output: torch.Tensor,
    int_buf: torch.Tensor,
    float_buf: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_len: torch.Tensor,
    plan_info: Sequence[int],
    kv_mode: int,
    causal: bool,
    window_left: int,
    sm_scale: float,
) -> None:
    _fa2_sm87_ext().paged_run_packed(
        q, kv_cache_u8, layer_idx, num_layers, page_size, num_kv_heads, head_dim,
        output, None, int_buf, float_buf, qo_indptr, kv_indptr, kv_indices, kv_last_len,
        list(plan_info), kv_mode, causal, window_left, sm_scale,
    )


@torch.library.custom_op("bonsai::fa2_sm87_paged_run_packed_lse", mutates_args=("output", "lse", "float_buf"))
def _op_fa2_sm87_paged_run_packed_lse(
    q: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    layer_idx: int,
    num_layers: int,
    page_size: int,
    num_kv_heads: int,
    head_dim: int,
    output: torch.Tensor,
    lse: torch.Tensor,
    int_buf: torch.Tensor,
    float_buf: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_len: torch.Tensor,
    plan_info: Sequence[int],
    kv_mode: int,
    causal: bool,
    window_left: int,
    sm_scale: float,
) -> None:
    _fa2_sm87_ext().paged_run_packed(
        q, kv_cache_u8, layer_idx, num_layers, page_size, num_kv_heads, head_dim,
        output, lse, int_buf, float_buf, qo_indptr, kv_indptr, kv_indices, kv_last_len,
        list(plan_info), kv_mode, causal, window_left, sm_scale,
    )


@torch.library.custom_op("bonsai::fa2_sm87_ragged_bf16_run", mutates_args=("output", "float_buf"))
def _op_fa2_sm87_ragged_bf16_run(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    output: torch.Tensor,
    int_buf: torch.Tensor,
    float_buf: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    plan_info: Sequence[int],
    causal: bool,
    sm_scale: float,
) -> None:
    _fa2_sm87_ext().ragged_bf16_run(
        q, k, v, output, int_buf, float_buf, qo_indptr, kv_indptr, list(plan_info), causal, sm_scale,
    )


@torch.library.custom_op(
    "bonsai::fused_qk_norm_rope_kv_write_packed_k4v8",
    mutates_args=("q_out", "gate_out", "kv_cache_u8"),
)
def op_fused_qk_norm_rope_kv_write_packed_k4v8(
    qkv_all: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos_buf: torch.Tensor,
    sin_buf: torch.Tensor,
    slots: torch.Tensor,
    q_out: torch.Tensor,
    gate_out: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    layer_idx: int,
    num_layers: int,
    page_size: int,
    num_heads: int,
    num_kv_heads: int,
    eps: float,
    use_e2m1: bool = False,
) -> None:
    _fa2_sm87_ext().fused_qk_norm_rope_kv_write_packed_k4v8(
        qkv_all, q_norm_w, k_norm_w, cos_buf, sin_buf, slots, q_out, gate_out, kv_cache_u8,
        layer_idx, num_layers, page_size, num_heads, num_kv_heads, eps, use_e2m1,
    )


@torch.library.custom_op(
    "bonsai::fused_dflash_context_kv_write_packed_k4v8",
    mutates_args=("kv_cache_u8",),
)
def op_fused_dflash_context_kv_write_packed_k4v8(
    kv_all: torch.Tensor,
    k_norm_all: torch.Tensor,
    cos_buf: torch.Tensor,
    sin_buf: torch.Tensor,
    slots: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    num_layers: int,
    num_kv_heads: int,
    page_size: int,
    eps: float,
    use_e2m1: bool = False,
) -> None:
    _fa2_sm87_ext().fused_dflash_context_kv_write_packed_k4v8(
        kv_all, k_norm_all, cos_buf, sin_buf, slots, kv_cache_u8,
        num_layers, num_kv_heads, page_size, eps, use_e2m1,
    )


class FA2SM87PagedAttention:
    """Drop-in vendored SM87 FA2 paged attention supporting BF16, FP8, and K4V8."""

    def __init__(
        self,
        *,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim_qk: int,
        head_dim_vo: int,
        page_size: int,
        max_tokens: int,
        batch_size: int,
        max_pages: int,
        kv_mode: str = "k4v8",
        workspace: FA2SM87Workspace,
        causal: bool = True,
        window_left: int = -1,
        sm_scale: float | None = None,
        disable_split_kv: bool | None = None,
    ):
        if head_dim_qk != head_dim_vo:
            raise ValueError(f"FA2SM87PagedAttention requires head_dim_qk == head_dim_vo, got {head_dim_qk} vs {head_dim_vo}")
        if kv_mode not in _KV_MODE_BY_NAME:
            raise ValueError(f"Unsupported kv_mode {kv_mode!r}; expected one of {tuple(_KV_MODE_BY_NAME)}")
        self.num_qo_heads = num_qo_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim_qk = head_dim_qk
        self.head_dim_vo = head_dim_vo
        self.page_size = page_size
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self.max_pages = max_pages
        self.kv_mode_name = kv_mode
        self.kv_mode = _KV_MODE_BY_NAME[kv_mode]
        self.causal = causal
        self.window_left = window_left
        self.sm_scale = (1.0 / math.sqrt(head_dim_qk)) if sm_scale is None else float(sm_scale)
        self.disable_split_kv = (max_tokens >= 256) if disable_split_kv is None else bool(disable_split_kv)
        self.device = workspace.device

        qo_buf, kv_indptr_buf, kv_indices_buf, kv_last_len_buf = workspace.csr_buffers(batch_size, max_pages)
        self.qo_indptr_buf = qo_buf
        self.paged_kv_indptr_buf = kv_indptr_buf
        self.paged_kv_indices_buf = kv_indices_buf
        self.paged_kv_last_page_len_buf = kv_last_len_buf

        self._int_buf = workspace.int_buf
        self._float_buf = workspace.float_buf

        with torch.cuda.device(self.device):
            plan = [int(x) for x in _fa2_sm87_ext().plan_offsets(
                max_tokens, batch_size, num_qo_heads, num_kv_heads, head_dim_qk, page_size,
                self.disable_split_kv,
            )]
        self.plan_info = plan
        (
            self.padded_batch_size,
            self.total_num_rows,
            self.total_num_rows_offset,
            self.cta_tile_q,
            self.request_indices_offset,
            self.qo_tile_indices_offset,
            self.kv_tile_indices_offset,
            self.merge_indptr_offset,
            self.o_indptr_offset,
            self.kv_chunk_size_ptr_offset,
            self.v_offset,
            self.s_offset,
            self.block_valid_mask_offset,
            self.enable_cuda_graph,
            self.split_kv,
        ) = plan

        int_end = max(
            self.request_indices_offset + 4 * self.padded_batch_size,
            self.qo_tile_indices_offset + 4 * self.padded_batch_size,
            self.kv_tile_indices_offset + 4 * self.padded_batch_size,
            self.o_indptr_offset + 4 * (self.batch_size + 1),
            self.kv_chunk_size_ptr_offset + 4,
            self.total_num_rows_offset + 4,
            self.block_valid_mask_offset + self.padded_batch_size,
            (self.merge_indptr_offset + 4 * (self.total_num_rows + 1)) if self.split_kv else 0,
        )
        if int_end > self._int_buf.numel():
            raise ValueError(f"FA2 SM87 int workspace requires {int_end} bytes, got {self._int_buf.numel()}")
        if self.split_kv:
            gqa_group = num_qo_heads // num_kv_heads
            max_partial_rows = (self.padded_batch_size * self.cta_tile_q + gqa_group - 1) // gqa_group
            flt_end = self.s_offset + num_qo_heads * max_partial_rows * 4
            if flt_end > self._float_buf.numel():
                raise ValueError(f"FA2 SM87 float workspace requires {flt_end} bytes, got {self._float_buf.numel()}")

    def plan_device(
        self,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
    ) -> None:
        ib = self._int_buf
        req_idx = ib[self.request_indices_offset : self.request_indices_offset + 4 * self.padded_batch_size].view(torch.int32)
        qo_tile = ib[self.qo_tile_indices_offset : self.qo_tile_indices_offset + 4 * self.padded_batch_size].view(torch.int32)
        kv_tile = ib[self.kv_tile_indices_offset : self.kv_tile_indices_offset + 4 * self.padded_batch_size].view(torch.int32)
        o_indptr = ib[self.o_indptr_offset : self.o_indptr_offset + 4 * (self.batch_size + 1)].view(torch.int32)
        kv_chunk = ib[self.kv_chunk_size_ptr_offset : self.kv_chunk_size_ptr_offset + 4].view(torch.int32)
        total_rows = ib[self.total_num_rows_offset : self.total_num_rows_offset + 4].view(torch.int32)
        valid_mask = ib[self.block_valid_mask_offset : self.block_valid_mask_offset + self.padded_batch_size]
        merge_indptr = (
            ib[self.merge_indptr_offset : self.merge_indptr_offset + 4 * (self.total_num_rows + 1)].view(torch.int32)
            if self.split_kv
            else o_indptr
        )
        torch.library.wrap_triton(_fa2_sm87_paged_plan_kernel)[(1,)](
            page_table, cache_seqlens, cu_seqlens_q,
            page_table.stride(0), page_table.stride(1),
            self.qo_indptr_buf,
            self.paged_kv_indptr_buf,
            self.paged_kv_indices_buf,
            self.paged_kv_last_page_len_buf,
            req_idx,
            qo_tile,
            kv_tile,
            o_indptr,
            kv_chunk,
            total_rows,
            merge_indptr,
            valid_mask,
            BATCH_SIZE=self.batch_size,
            PAGE_SIZE=self.page_size,
            GQA_GROUP=self.num_qo_heads // self.num_kv_heads,
            CTA_TILE_Q=self.cta_tile_q,
            PADDED_BATCH_SIZE=self.padded_batch_size,
            TOTAL_NUM_ROWS=self.total_num_rows,
            WINDOW_LEFT=self.window_left,
            SPLIT_KV=bool(self.split_kv),
            num_warps=1,
        )

    def run_packed(
        self,
        q: torch.Tensor,
        kv_cache_u8: torch.Tensor,
        layer_idx: int,
        num_layers: int,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        output: torch.Tensor,
        *,
        already_planned: bool = False,
    ) -> torch.Tensor:
        if not already_planned:
            self.plan_device(page_table, cache_seqlens, cu_seqlens_q)
        _op_fa2_sm87_paged_run_packed(
            q, kv_cache_u8, layer_idx, num_layers, self.page_size, self.num_kv_heads, self.head_dim_qk,
            output, self._int_buf, self._float_buf,
            self.qo_indptr_buf, self.paged_kv_indptr_buf,
            self.paged_kv_indices_buf, self.paged_kv_last_page_len_buf,
            self.plan_info, self.kv_mode, self.causal, self.window_left, self.sm_scale,
        )
        return output

    def run_packed_lse(
        self,
        q: torch.Tensor,
        kv_cache_u8: torch.Tensor,
        layer_idx: int,
        num_layers: int,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        output: torch.Tensor,
        lse: torch.Tensor,
        *,
        already_planned: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not already_planned:
            self.plan_device(page_table, cache_seqlens, cu_seqlens_q)
        _op_fa2_sm87_paged_run_packed_lse(
            q, kv_cache_u8, layer_idx, num_layers, self.page_size, self.num_kv_heads, self.head_dim_qk,
            output, lse, self._int_buf, self._float_buf,
            self.qo_indptr_buf, self.paged_kv_indptr_buf,
            self.paged_kv_indices_buf, self.paged_kv_last_page_len_buf,
            self.plan_info, self.kv_mode, self.causal, self.window_left, self.sm_scale,
        )
        return output, lse


class FA2SM87RaggedAttention:
    """Drop-in vendored SM87 FA2 ragged BF16 self-attention with GPU-side planner."""

    def __init__(
        self,
        *,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_tokens: int,
        batch_size: int = 1,
        workspace: FA2SM87Workspace,
        causal: bool = False,
        sm_scale: float | None = None,
    ):
        self.num_qo_heads = num_qo_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self.causal = causal
        self.sm_scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else float(sm_scale)
        self.device = workspace.device

        self.qo_indptr_buf = persistent_empty((batch_size + 1,), torch.int32, self.device)
        self.kv_indptr_buf = persistent_empty((batch_size + 1,), torch.int32, self.device)
        self._int_buf = workspace.int_buf
        self._float_buf = workspace.float_buf

        with torch.cuda.device(self.device):
            plan = [int(x) for x in _fa2_sm87_ext().plan_offsets(
                max_tokens, batch_size, num_qo_heads, num_kv_heads, head_dim, 1, True,
            )]
        self.plan_info = plan
        (
            self.padded_batch_size,
            self.total_num_rows,
            self.total_num_rows_offset,
            self.cta_tile_q,
            self.request_indices_offset,
            self.qo_tile_indices_offset,
            self.kv_tile_indices_offset,
            self.merge_indptr_offset,
            self.o_indptr_offset,
            self.kv_chunk_size_ptr_offset,
            self.v_offset,
            self.s_offset,
            self.block_valid_mask_offset,
            self.enable_cuda_graph,
            self.split_kv,
        ) = plan

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.qo_indptr_buf, self.kv_indptr_buf)

    def plan_device(self, cu_seqlens: torch.Tensor) -> None:
        ib = self._int_buf
        req_idx = ib[self.request_indices_offset : self.request_indices_offset + 4 * self.padded_batch_size].view(torch.int32)
        qo_tile = ib[self.qo_tile_indices_offset : self.qo_tile_indices_offset + 4 * self.padded_batch_size].view(torch.int32)
        kv_tile = ib[self.kv_tile_indices_offset : self.kv_tile_indices_offset + 4 * self.padded_batch_size].view(torch.int32)
        o_indptr = ib[self.o_indptr_offset : self.o_indptr_offset + 4 * (self.batch_size + 1)].view(torch.int32)
        kv_chunk = ib[self.kv_chunk_size_ptr_offset : self.kv_chunk_size_ptr_offset + 4].view(torch.int32)
        total_rows = ib[self.total_num_rows_offset : self.total_num_rows_offset + 4].view(torch.int32)
        valid_mask = ib[self.block_valid_mask_offset : self.block_valid_mask_offset + self.padded_batch_size]
        merge_indptr = (
            ib[self.merge_indptr_offset : self.merge_indptr_offset + 4 * (self.total_num_rows + 1)].view(torch.int32)
            if self.split_kv
            else o_indptr
        )
        torch.library.wrap_triton(_fa2_sm87_ragged_plan_kernel)[(1,)](
            cu_seqlens,
            self.qo_indptr_buf,
            self.kv_indptr_buf,
            req_idx,
            qo_tile,
            kv_tile,
            o_indptr,
            kv_chunk,
            total_rows,
            merge_indptr,
            valid_mask,
            BATCH_SIZE=self.batch_size,
            GQA_GROUP=self.num_qo_heads // self.num_kv_heads,
            CTA_TILE_Q=self.cta_tile_q,
            PADDED_BATCH_SIZE=self.padded_batch_size,
            TOTAL_NUM_ROWS=self.total_num_rows,
            SPLIT_KV=bool(self.split_kv),
            num_warps=1,
        )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        output: torch.Tensor,
        *,
        already_planned: bool = False,
    ) -> torch.Tensor:
        if not already_planned:
            self.plan_device(cu_seqlens)
        _op_fa2_sm87_ragged_bf16_run(
            q, k, v, output, self._int_buf, self._float_buf,
            self.qo_indptr_buf, self.kv_indptr_buf,
            self.plan_info, self.causal, self.sm_scale,
        )
        return output

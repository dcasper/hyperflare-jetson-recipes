# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 native packed PTQ1_0 (28 B / 128 weights) Top-K MoE component."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import torch
from torch.utils.cpp_extension import load as load_cpp_extension


@lru_cache(maxsize=1)
def _ptq1_moe_ext():
    src = Path(__file__).resolve().parents[1] / "csrc" / "ptq1_0_moe_ops.cu"
    return load_cpp_extension(
        name="hyperflare_ptq1_0_moe_cuda",
        sources=[str(src)],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )


def q8_128_moe_bytes(num_rows: int, K: int) -> int:
    """Byte size of MoE Q8_128 buffer (128 B data + 8 B float2 {d, bias} per 128-elem block)."""
    return num_rows * (K // 128) * 136


DEFAULT_PREFILL_V35_FLAGS = 3  # bit0=MaxShared, bit1=V3_Adapt_16_32 (bit-exact real-silicon winner on Base_P1)


def moe_max_tiles(M: int, K_top: int, num_experts: int, bm: int) -> int:
    """Tight CUDA-graph-safe upper bound on active (expert, M-tile) blocks."""
    total = M * K_top
    return min(total, (total + num_experts * (bm - 1)) // bm)


def moe_max_adaptive_tiles(M: int, K_top: int, num_experts: int) -> tuple[int, int]:
    """Tight CUDA-graph-safe upper bounds (max_t16, max_t32) for adaptive 16/32 bucketing."""
    total = M * K_top
    return max(1, min(num_experts, total)), max(1, total // 17)


def moe_max_adaptive_tiles_3b(M: int, K_top: int, num_experts: int) -> tuple[int, int, int]:
    """Tight CUDA-graph-safe upper bounds (max_t16, max_t32, max_t64) for adaptive 16/32/64 bucketing."""
    total = M * K_top
    return (
        max(1, min(num_experts, total)),
        max(1, min(num_experts, total // 17)),
        max(1, total // 33),
    )


@torch.library.custom_op("bonsai::fwht_128_bf16", mutates_args=("dst",))
def op_fwht_128_bf16(
    src: torch.Tensor, signs: torch.Tensor | None, inverse: bool, dst: torch.Tensor
) -> None:
    _ptq1_moe_ext().fwht_128_bf16(src, signs, inverse, dst)


@torch.library.custom_op("bonsai::pack_ptq1_0_from_trits", mutates_args=("out_ptq1",))
def op_pack_ptq1_0_from_trits(
    trits: torch.Tensor, scales: torch.Tensor, out_ptq1: torch.Tensor
) -> None:
    _ptq1_moe_ext().pack_ptq1_0_from_trits(trits, scales, out_ptq1)


@torch.library.custom_op("bonsai::quantize_pack_ptq1_0_bf16", mutates_args=("out_ptq1",))
def op_quantize_pack_ptq1_0_bf16(
    w_bf16: torch.Tensor, use_fwht128: bool, signs: torch.Tensor | None, out_ptq1: torch.Tensor
) -> None:
    _ptq1_moe_ext().quantize_pack_ptq1_0_bf16(w_bf16, use_fwht128, signs, out_ptq1)


@torch.library.custom_op("bonsai::dequantize_ptq1_0_moe_bf16", mutates_args=("out_bf16",))
def op_dequantize_ptq1_0_moe_bf16(w_ptq1: torch.Tensor, out_bf16: torch.Tensor) -> None:
    _ptq1_moe_ext().dequantize_ptq1_0_bf16(w_ptq1, out_bf16)


@torch.library.custom_op(
    "bonsai::moe_ptq1_0_decode_bf16",
    mutates_args=("q8_in", "inter_bf16", "q8_inter", "down_slot", "out"),
)
def op_moe_ptq1_0_decode_bf16(
    x: torch.Tensor,
    w13_bank: torch.Tensor,
    w2_bank: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    signs_in: torch.Tensor | None,
    signs_down: torch.Tensor | None,
    use_fwht128: bool,
    gate_softcap: float,
    up_softcap: float,
    w13_mode: int,
    w2_mode: int,
    q8_in: torch.Tensor,
    inter_bf16: torch.Tensor,
    q8_inter: torch.Tensor,
    down_slot: torch.Tensor,
    out: torch.Tensor,
    skip_quant_in: bool = False,
) -> None:
    _ptq1_moe_ext().moe_ptq1_0_decode_bf16(
        x, w13_bank, w2_bank, topk_ids, topk_weights,
        signs_in, signs_down, use_fwht128,
        gate_softcap, up_softcap, w13_mode, w2_mode,
        q8_in, inter_bf16, q8_inter, down_slot, out, skip_quant_in,
    )


@torch.library.custom_op(
    "bonsai::moe_ptq1_0_grouped_decode_bf16",
    mutates_args=(
        "sorted_slot_ids", "tile_expert", "tile_start", "tile_len",
        "q8_in", "inter_bf16", "q8_inter", "down_slot", "out",
    ),
)
def op_moe_ptq1_0_grouped_decode_bf16(
    x: torch.Tensor,
    w13_bank: torch.Tensor,
    w2_bank: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    signs_in: torch.Tensor | None,
    signs_down: torch.Tensor | None,
    use_fwht128: bool,
    gate_softcap: float,
    up_softcap: float,
    chunk_mode: int,
    sorted_slot_ids: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_start: torch.Tensor,
    tile_len: torch.Tensor,
    q8_in: torch.Tensor,
    inter_bf16: torch.Tensor,
    q8_inter: torch.Tensor,
    down_slot: torch.Tensor,
    out: torch.Tensor,
    skip_quant_in: bool = False,
) -> None:
    _ptq1_moe_ext().moe_ptq1_0_grouped_decode_bf16(
        x, w13_bank, w2_bank, topk_ids, topk_weights,
        signs_in, signs_down, use_fwht128,
        gate_softcap, up_softcap, chunk_mode,
        sorted_slot_ids, tile_expert, tile_start, tile_len,
        q8_in, inter_bf16, q8_inter, down_slot, out, skip_quant_in,
    )


@torch.library.custom_op(
    "bonsai::moe_ptq1_0_prefill_bf16",
    mutates_args=(
        "sorted_slot_ids", "tile_expert", "tile_start", "tile_len",
        "q8_in_tc", "inter_sorted", "q8_inter_tc", "down_slot", "out",
    ),
)
def op_moe_ptq1_0_prefill_bf16(
    x: torch.Tensor,
    w13_bank: torch.Tensor,
    w2_bank: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    signs_in: torch.Tensor | None,
    signs_down: torch.Tensor | None,
    use_fwht128: bool,
    gate_softcap: float,
    up_softcap: float,
    bm: int,
    sorted_slot_ids: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_start: torch.Tensor,
    tile_len: torch.Tensor,
    q8_in_tc: torch.Tensor,
    inter_sorted: torch.Tensor,
    q8_inter_tc: torch.Tensor,
    down_slot: torch.Tensor,
    out: torch.Tensor,
    skip_quant_in: bool = False,
) -> None:
    _ptq1_moe_ext().moe_ptq1_0_prefill_bf16(
        x, w13_bank, w2_bank, topk_ids, topk_weights,
        signs_in, signs_down, use_fwht128,
        gate_softcap, up_softcap, bm,
        sorted_slot_ids, tile_expert, tile_start, tile_len,
        q8_in_tc, inter_sorted, q8_inter_tc, down_slot, out, skip_quant_in,
    )


@torch.library.custom_op(
    "bonsai::moe_ptq1_0_prefill_v35_bf16",
    mutates_args=(
        "sorted_slot_ids",
        "t16_expert", "t16_start", "t16_len",
        "t32_expert", "t32_start", "t32_len",
        "q8_in_tc", "inter_sorted", "q8_inter_tc", "reduce_buf", "out",
    ),
)
def op_moe_ptq1_0_prefill_v35_bf16(
    x: torch.Tensor,
    w13_bank: torch.Tensor,
    w2_bank: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    signs_in: torch.Tensor | None,
    signs_down: torch.Tensor | None,
    use_fwht128: bool,
    gate_softcap: float,
    up_softcap: float,
    bm: int,
    mode_flags: int,
    sorted_slot_ids: torch.Tensor,
    t16_expert: torch.Tensor,
    t16_start: torch.Tensor,
    t16_len: torch.Tensor,
    t32_expert: torch.Tensor,
    t32_start: torch.Tensor,
    t32_len: torch.Tensor,
    q8_in_tc: torch.Tensor,
    inter_sorted: torch.Tensor,
    q8_inter_tc: torch.Tensor,
    reduce_buf: torch.Tensor,
    out: torch.Tensor,
    skip_quant_in: bool = False,
) -> None:
    _ptq1_moe_ext().moe_ptq1_0_prefill_v35_bf16(
        x, w13_bank, w2_bank, topk_ids, topk_weights,
        signs_in, signs_down, use_fwht128,
        gate_softcap, up_softcap, bm, mode_flags,
        sorted_slot_ids,
        t16_expert, t16_start, t16_len,
        t32_expert, t32_start, t32_len,
        q8_in_tc, inter_sorted, q8_inter_tc, reduce_buf, out, skip_quant_in,
    )


def fwht_128(
    x: torch.Tensor,
    signs: torch.Tensor | None = None,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    out = torch.empty_like(x)
    op_fwht_128_bf16(x.contiguous(), signs, inverse, out)
    return out


def pack_ptq1_0_from_trits(trits: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pack exact int8 trits in {-1, 0, +1} and fp16 scales into native block_ptq1_0 bytes."""
    shape = (*trits.shape[:-1], (trits.shape[-1] // 128) * 28)
    out = torch.empty(shape, dtype=torch.uint8, device=trits.device)
    op_pack_ptq1_0_from_trits(trits.contiguous(), scales.contiguous(), out)
    return out


def quantize_pack_ptq1_0(
    w_bf16: torch.Tensor,
    *,
    use_fwht128: bool = False,
    signs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Quantize BF16 weight tensor (+ optional FWHT-128) into native block_ptq1_0 bytes."""
    shape = (*w_bf16.shape[:-1], (w_bf16.shape[-1] // 128) * 28)
    out = torch.empty(shape, dtype=torch.uint8, device=w_bf16.device)
    op_quantize_pack_ptq1_0_bf16(w_bf16.contiguous(), use_fwht128, signs, out)
    return out


def dequantize_ptq1_0(w_ptq1: torch.Tensor) -> torch.Tensor:
    """Dequantize native block_ptq1_0 bytes back to BF16."""
    shape = (*w_ptq1.shape[:-1], (w_ptq1.shape[-1] // 28) * 128)
    out = torch.empty(shape, dtype=torch.bfloat16, device=w_ptq1.device)
    op_dequantize_ptq1_0_moe_bf16(w_ptq1.contiguous(), out)
    return out



@torch.library.custom_op("bonsai::repack_b4_w13_into", mutates_args=("dst_q26", "dst_scales"))
def op_repack_b4_w13_into(
    w13_bank: torch.Tensor, dst_q26: torch.Tensor, dst_scales: torch.Tensor, layout_mode: int = 1
) -> None:
    _ptq1_moe_ext().repack_b4_w13_into(w13_bank, dst_q26, dst_scales, layout_mode)


@torch.library.custom_op("bonsai::repack_b4_w2_into", mutates_args=("dst_q26", "dst_scales"))
def op_repack_b4_w2_into(
    w2_bank: torch.Tensor, dst_q26: torch.Tensor, dst_scales: torch.Tensor, layout_mode: int = 1
) -> None:
    _ptq1_moe_ext().repack_b4_w2_into(w2_bank, dst_q26, dst_scales, layout_mode)


@torch.library.custom_op(
    "bonsai::moe_ptq1_0_b4b10_decode_bf16",
    mutates_args=(
        "sorted_slot_ids", "tile_expert", "tile_start", "tile_len",
        "q8_in", "inter_bf16", "q8_inter", "down_slot", "out",
    ),
)
def op_moe_ptq1_0_b4b10_decode_bf16(
    x: torch.Tensor,
    w13_q26: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_q26: torch.Tensor,
    w2_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    signs_in: torch.Tensor | None,
    signs_down: torch.Tensor | None,
    use_fwht128: bool,
    gate_softcap: float,
    up_softcap: float,
    m2_imad: int,
    sorted_slot_ids: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_start: torch.Tensor,
    tile_len: torch.Tensor,
    q8_in: torch.Tensor,
    inter_bf16: torch.Tensor,
    q8_inter: torch.Tensor,
    down_slot: torch.Tensor,
    out: torch.Tensor,
    skip_quant_in: bool = False,
) -> None:
    _ptq1_moe_ext().moe_ptq1_0_b4b10_decode_bf16(
        x, w13_q26, w13_scales, w2_q26, w2_scales, topk_ids, topk_weights,
        signs_in, signs_down, use_fwht128, gate_softcap, up_softcap, m2_imad,
        sorted_slot_ids, tile_expert, tile_start, tile_len,
        q8_in, inter_bf16, q8_inter, down_slot, out, skip_quant_in,
    )


@torch.library.custom_op(
    "bonsai::moe_ptq1_0_b4b10_prefill_v35_bf16",
    mutates_args=(
        "sorted_slot_ids",
        "t16_expert", "t16_start", "t16_len",
        "t32_expert", "t32_start", "t32_len",
        "q8_in", "inter_sorted", "q8_inter", "down_slot", "out",
        "t64_expert", "t64_start", "t64_len",
    ),
)
def op_moe_ptq1_0_b4b10_prefill_v35_bf16(
    x: torch.Tensor,
    w13_q26: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_q26: torch.Tensor,
    w2_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    signs_in: torch.Tensor | None,
    signs_down: torch.Tensor | None,
    use_fwht128: bool,
    gate_softcap: float,
    up_softcap: float,
    sorted_slot_ids: torch.Tensor,
    t16_expert: torch.Tensor,
    t16_start: torch.Tensor,
    t16_len: torch.Tensor,
    t32_expert: torch.Tensor,
    t32_start: torch.Tensor,
    t32_len: torch.Tensor,
    q8_in: torch.Tensor,
    inter_sorted: torch.Tensor,
    q8_inter: torch.Tensor,
    down_slot: torch.Tensor,
    out: torch.Tensor,
    skip_quant_in: bool = False,
    d_active_m: torch.Tensor | None = None,
    t64_expert: torch.Tensor | None = None,
    t64_start: torch.Tensor | None = None,
    t64_len: torch.Tensor | None = None,
) -> None:
    _ptq1_moe_ext().moe_ptq1_0_b4b10_prefill_v35_bf16(
        x, w13_q26, w13_scales, w2_q26, w2_scales, topk_ids, topk_weights,
        signs_in, signs_down, use_fwht128, gate_softcap, up_softcap,
        sorted_slot_ids, t16_expert, t16_start, t16_len,
        t32_expert, t32_start, t32_len,
        q8_in, inter_sorted, q8_inter, down_slot, out, skip_quant_in, d_active_m,
        t64_expert, t64_start, t64_len,
    )

class PTQ1MoE:
    """CUDA-graph-safe SM87 native packed PTQ1_0 Top-K MoE layer.

    Weight contracts (zero PTQ2 expansion):
      - w13_bank: uint8 [E, 2*I, (H // 128) * 28], row-interleaved gate first
        (row 2*r = gate[r], row 2*r+1 = up[r]).
      - w2_bank:  uint8 [E, H, (I // 128) * 28].
    """

    def __init__(
        self,
        w13_bank: torch.Tensor | None = None,
        w2_bank: torch.Tensor | None = None,
        *,
        hidden_size: int,
        intermediate_size: int,
        use_fwht128: bool = False,
        signs_in: torch.Tensor | None = None,
        signs_down: torch.Tensor | None = None,
        gate_softcap: float = 4.0,
        up_softcap: float = 25.0,
        decode_w13_mode: int = 0,
        decode_w2_mode: int = 3,
        w13_q26: torch.Tensor | None = None,
        w13_scales: torch.Tensor | None = None,
        w2_q26: torch.Tensor | None = None,
        w2_scales: torch.Tensor | None = None,
        moe_b4_m2_imad: int = 100,
    ):
        self.w13_bank = w13_bank
        self.w2_bank = w2_bank
        self.w13_q26 = w13_q26
        self.w13_scales = w13_scales
        self.w2_q26 = w2_q26
        self.w2_scales = w2_scales
        self.moe_b4_m2_imad = int(moe_b4_m2_imad)
        if w13_q26 is not None:
            if w13_scales is None or w2_q26 is None or w2_scales is None:
                raise ValueError("B4b_10 MoE requires w13_q26, w13_scales, w2_q26, and w2_scales")
            self.num_experts = int(w13_q26.shape[0])
        else:
            if w13_bank is None or w2_bank is None:
                raise ValueError("Legacy MoE requires w13_bank and w2_bank")
            self.num_experts = int(w13_bank.shape[0])
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.use_fwht128 = bool(use_fwht128)
        self.signs_in = signs_in
        self.signs_down = signs_down
        self.gate_softcap = float(gate_softcap)
        self.up_softcap = float(up_softcap)
        self.decode_w13_mode = int(decode_w13_mode)
        self.decode_w2_mode = int(decode_w2_mode)

    def __call__(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        force_prefill: bool = False,
        prefill_bm: int | None = None,
        prefill_v35_flags: int | None = None,
        grouped_chunk_mode: int | None = None,
        pre_q8_in: torch.Tensor | None = None,
        d_active_m: torch.Tensor | None = None,
    ) -> torch.Tensor:
        M = int(x.shape[0])
        H = self.hidden_size
        I = self.intermediate_size
        K_top = int(topk_ids.shape[1])
        device = x.device
        x_c = x.contiguous()
        ids_c = topk_ids.to(torch.int32).contiguous()
        wts_c = topk_weights.to(torch.float32).contiguous()
        skip_q = pre_q8_in is not None
        if skip_q:
            assert not force_prefill and grouped_chunk_mode is None, "pre_q8_in assumes default M>8 TC / M<=8 decode layout"
        if out is None:
            out = torch.empty((M, H), dtype=torch.bfloat16, device=device)

        # B4b_10 zero-expansion split-weight fast path (decode + verify + zero-LUT prefill):
        if self.w13_q26 is not None:
            assert self.w13_scales is not None and self.w2_q26 is not None and self.w2_scales is not None
            T = M * K_top
            if not force_prefill and M <= 8:
                grouped = M > 1
                max_tiles = T if grouped else 1
                sorted_slot_ids = torch.empty((T if grouped else 1,), dtype=torch.int32, device=device)
                tile_expert = torch.empty((max_tiles,), dtype=torch.int32, device=device)
                tile_start = torch.empty((max_tiles,), dtype=torch.int32, device=device)
                tile_len = torch.empty((max_tiles,), dtype=torch.int32, device=device)
                q8_in = pre_q8_in if skip_q else torch.empty((q8_128_moe_bytes(M, H),), dtype=torch.uint8, device=device)
                inter_bf16 = torch.empty((T, I), dtype=torch.bfloat16, device=device)
                q8_inter = torch.empty((q8_128_moe_bytes(T, I),), dtype=torch.uint8, device=device)
                down_slot = torch.empty((T, H), dtype=torch.bfloat16, device=device)
                op_moe_ptq1_0_b4b10_decode_bf16(
                    x_c, self.w13_q26, self.w13_scales, self.w2_q26, self.w2_scales,
                    ids_c, wts_c, self.signs_in, self.signs_down, self.use_fwht128,
                    self.gate_softcap, self.up_softcap, self.moe_b4_m2_imad,
                    sorted_slot_ids, tile_expert, tile_start, tile_len,
                    q8_in, inter_bf16, q8_inter, down_slot, out, skip_q,
                )
                return out
            if M >= 256:
                max_t16, max_t32, max_t64 = moe_max_adaptive_tiles_3b(M, K_top, self.num_experts)
                t64_expert = torch.empty((max_t64,), dtype=torch.int32, device=device)
                t64_start = torch.empty((max_t64,), dtype=torch.int32, device=device)
                t64_len = torch.empty((max_t64,), dtype=torch.int32, device=device)
            else:
                max_t16, max_t32 = moe_max_adaptive_tiles(M, K_top, self.num_experts)
                t64_expert = t64_start = t64_len = None
            sorted_slot_ids = torch.empty((T,), dtype=torch.int32, device=device)
            t16_expert = torch.empty((max_t16,), dtype=torch.int32, device=device)
            t16_start = torch.empty((max_t16,), dtype=torch.int32, device=device)
            t16_len = torch.empty((max_t16,), dtype=torch.int32, device=device)
            t32_expert = torch.empty((max_t32,), dtype=torch.int32, device=device)
            t32_start = torch.empty((max_t32,), dtype=torch.int32, device=device)
            t32_len = torch.empty((max_t32,), dtype=torch.int32, device=device)
            q8_in_tc = pre_q8_in if skip_q else torch.empty((q8_128_moe_bytes(M, H),), dtype=torch.uint8, device=device)
            inter_sorted = torch.empty((T, I), dtype=torch.bfloat16, device=device)
            q8_inter_tc = torch.empty((q8_128_moe_bytes(T, I),), dtype=torch.uint8, device=device)
            down_slot = torch.empty((M, H), dtype=torch.float32, device=device)
            op_moe_ptq1_0_b4b10_prefill_v35_bf16(
                x_c, self.w13_q26, self.w13_scales, self.w2_q26, self.w2_scales,
                ids_c, wts_c, self.signs_in, self.signs_down, self.use_fwht128,
                self.gate_softcap, self.up_softcap,
                sorted_slot_ids, t16_expert, t16_start, t16_len,
                t32_expert, t32_start, t32_len,
                q8_in_tc, inter_sorted, q8_inter_tc, down_slot, out, skip_q, d_active_m,
                t64_expert, t64_start, t64_len,
            )
            return out

        if not force_prefill and (grouped_chunk_mode is not None or (2 <= M <= 8)):
            cm = int(grouped_chunk_mode) if grouped_chunk_mode is not None else 1
            T = M * K_top
            sorted_slot_ids = torch.empty((T,), dtype=torch.int32, device=device) if M > 1 else torch.empty((1,), dtype=torch.int32, device=device)
            tile_expert = torch.empty((T,), dtype=torch.int32, device=device) if M > 1 else torch.empty((1,), dtype=torch.int32, device=device)
            tile_start = torch.empty((T,), dtype=torch.int32, device=device) if M > 1 else torch.empty((1,), dtype=torch.int32, device=device)
            tile_len = torch.empty((T,), dtype=torch.int32, device=device) if M > 1 else torch.empty((1,), dtype=torch.int32, device=device)
            q8_in = pre_q8_in if skip_q else torch.empty((q8_128_moe_bytes(M, H),), dtype=torch.uint8, device=device)
            inter_bf16 = torch.empty((T, I), dtype=torch.bfloat16, device=device)
            q8_inter = torch.empty((q8_128_moe_bytes(T, I),), dtype=torch.uint8, device=device)
            down_slot = torch.empty((T, H), dtype=torch.bfloat16, device=device)
            op_moe_ptq1_0_grouped_decode_bf16(
                x_c, self.w13_bank, self.w2_bank, ids_c, wts_c,
                self.signs_in, self.signs_down, self.use_fwht128,
                self.gate_softcap, self.up_softcap, cm,
                sorted_slot_ids, tile_expert, tile_start, tile_len,
                q8_in, inter_bf16, q8_inter, down_slot, out, skip_q,
            )
            return out

        if M <= 4 and not force_prefill:
            q8_in = pre_q8_in if skip_q else torch.empty((q8_128_moe_bytes(M, H),), dtype=torch.uint8, device=device)
            inter_bf16 = (
                torch.empty((1,), dtype=torch.bfloat16, device=device)
                if self.decode_w13_mode == 2
                else torch.empty((M * K_top, I), dtype=torch.bfloat16, device=device)
            )
            q8_inter = torch.empty((q8_128_moe_bytes(M * K_top, I),), dtype=torch.uint8, device=device)
            down_slot = (
                torch.empty((M * K_top, H), dtype=torch.bfloat16, device=device)
                if self.decode_w2_mode in (1, 2, 3, 9, 13)
                else torch.empty((1,), dtype=torch.bfloat16, device=device)
            )
            op_moe_ptq1_0_decode_bf16(
                x_c, self.w13_bank, self.w2_bank, ids_c, wts_c,
                self.signs_in, self.signs_down, self.use_fwht128,
                self.gate_softcap, self.up_softcap,
                self.decode_w13_mode, self.decode_w2_mode,
                q8_in, inter_bf16, q8_inter, down_slot, out, skip_q,
            )
            return out

        # SM87 arithmetic slab kernels: Phase 3.5 graft (+MaxShared / +V3 Adapt 16/32).
        bm = prefill_bm if prefill_bm is not None else (16 if M <= 320 else 32)
        flags = DEFAULT_PREFILL_V35_FLAGS if prefill_v35_flags is None else int(prefill_v35_flags)
        T = M * K_top
        if flags > 0 and (H // 128) <= 24 and (I // 128) <= 16:
            if flags & 4:
                raise ValueError("prefill_v35_flags bit 4 (atomic reduce) is not supported on legacy B0 layout")
            use_adapt = bool(flags & 2)
            if use_adapt:
                max_t16, max_t32 = moe_max_adaptive_tiles(M, K_top, self.num_experts)
            else:
                max_tiles = moe_max_tiles(M, K_top, self.num_experts, bm)
                max_t16 = max_tiles if bm == 16 else 1
                max_t32 = max_tiles if bm == 32 else 1
            sorted_slot_ids = torch.empty((T,), dtype=torch.int32, device=device)
            t16_expert = torch.empty((max_t16,), dtype=torch.int32, device=device)
            t16_start = torch.empty((max_t16,), dtype=torch.int32, device=device)
            t16_len = torch.empty((max_t16,), dtype=torch.int32, device=device)
            t32_expert = torch.empty((max_t32,), dtype=torch.int32, device=device)
            t32_start = torch.empty((max_t32,), dtype=torch.int32, device=device)
            t32_len = torch.empty((max_t32,), dtype=torch.int32, device=device)
            q8_in_tc = pre_q8_in if skip_q else torch.empty((q8_128_moe_bytes(M, H),), dtype=torch.uint8, device=device)
            inter_sorted = torch.empty((T, I), dtype=torch.bfloat16, device=device)
            q8_inter_tc = torch.empty((q8_128_moe_bytes(T, I),), dtype=torch.uint8, device=device)
            reduce_buf = torch.empty((T, H), dtype=torch.bfloat16, device=device)
            op_moe_ptq1_0_prefill_v35_bf16(
                x_c, self.w13_bank, self.w2_bank, ids_c, wts_c,
                self.signs_in, self.signs_down, self.use_fwht128,
                self.gate_softcap, self.up_softcap, bm, flags,
                sorted_slot_ids,
                t16_expert, t16_start, t16_len,
                t32_expert, t32_start, t32_len,
                q8_in_tc, inter_sorted, q8_inter_tc, reduce_buf, out, skip_q,
            )
            return out
        max_tiles = moe_max_tiles(M, K_top, self.num_experts, bm)
        sorted_slot_ids = torch.empty((T,), dtype=torch.int32, device=device)
        tile_expert = torch.empty((max_tiles,), dtype=torch.int32, device=device)
        tile_start = torch.empty((max_tiles,), dtype=torch.int32, device=device)
        tile_len = torch.empty((max_tiles,), dtype=torch.int32, device=device)
        q8_in_tc = pre_q8_in if skip_q else torch.empty((q8_128_moe_bytes(M, H),), dtype=torch.uint8, device=device)
        inter_sorted = torch.empty((T, I), dtype=torch.bfloat16, device=device)
        q8_inter_tc = torch.empty((q8_128_moe_bytes(T, I),), dtype=torch.uint8, device=device)
        down_slot = torch.empty((T, H), dtype=torch.bfloat16, device=device)
        op_moe_ptq1_0_prefill_bf16(
            x_c, self.w13_bank, self.w2_bank, ids_c, wts_c,
            self.signs_in, self.signs_down, self.use_fwht128,
            self.gate_softcap, self.up_softcap, bm,
            sorted_slot_ids, tile_expert, tile_start, tile_len,
            q8_in_tc, inter_sorted, q8_inter_tc, down_slot, out, skip_q,
        )
        return out

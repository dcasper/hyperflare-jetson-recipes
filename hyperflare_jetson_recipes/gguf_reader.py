# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Minimal zero-dependency GGUF v2/v3 reader with PTQ1_0 / Q8_0 / F16 / BF16 / F32 support."""

from __future__ import annotations

from dataclasses import dataclass
import mmap
from pathlib import Path
import struct
from typing import Any

import numpy as np
import torch

GGUF_MAGIC = b"GGUF"

# GGML tensor types (from PrismML llama.cpp ggml.h)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q8_1 = 9
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_Q8_K = 15
GGML_TYPE_IQ2_XXS = 16
GGML_TYPE_IQ2_XS = 17
GGML_TYPE_IQ3_XXS = 18
GGML_TYPE_IQ1_S = 19
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_IQ3_S = 21
GGML_TYPE_IQ2_S = 22
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_IQ1_M = 29
GGML_TYPE_I8 = 24
GGML_TYPE_I16 = 25
GGML_TYPE_I32 = 26
GGML_TYPE_I64 = 27
GGML_TYPE_F64 = 28
GGML_TYPE_BF16 = 30
GGML_TYPE_TQ1_0 = 34
GGML_TYPE_TQ2_0 = 35
GGML_TYPE_PQ2_0 = 142
GGML_TYPE_PTQ1_0 = 143

# (block_elements, block_bytes)
GGML_TYPE_TRAITS: dict[int, tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_BF16: (1, 2),
    GGML_TYPE_I8: (1, 1),
    GGML_TYPE_I16: (1, 2),
    GGML_TYPE_I32: (1, 4),
    GGML_TYPE_I64: (1, 8),
    GGML_TYPE_F64: (1, 8),
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q4_1: (32, 20),
    GGML_TYPE_Q5_0: (32, 22),
    GGML_TYPE_Q5_1: (32, 24),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q8_1: (32, 36),
    GGML_TYPE_Q2_K: (256, 84),
    GGML_TYPE_Q3_K: (256, 110),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q5_K: (256, 176),
    GGML_TYPE_Q6_K: (256, 210),
    GGML_TYPE_Q8_K: (256, 292),
    GGML_TYPE_IQ2_XXS: (256, 66),
    GGML_TYPE_IQ2_XS: (256, 74),
    GGML_TYPE_IQ3_XXS: (256, 98),
    GGML_TYPE_IQ1_S: (256, 50),
    GGML_TYPE_IQ4_NL: (32, 18),
    GGML_TYPE_IQ3_S: (256, 110),
    GGML_TYPE_IQ2_S: (256, 82),
    GGML_TYPE_IQ4_XS: (256, 136),
    GGML_TYPE_IQ1_M: (256, 56),
    GGML_TYPE_TQ1_0: (256, 54),
    GGML_TYPE_TQ2_0: (256, 66),
    GGML_TYPE_PQ2_0: (128, 34),
    GGML_TYPE_PTQ1_0: (128, 28),
}

GGML_TYPE_NAMES: dict[int, str] = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_BF16: "BF16",
    GGML_TYPE_Q4_0: "Q4_0",
    GGML_TYPE_Q4_1: "Q4_1",
    GGML_TYPE_Q5_0: "Q5_0",
    GGML_TYPE_Q5_1: "Q5_1",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_Q2_K: "Q2_K",
    GGML_TYPE_Q3_K: "Q3_K",
    GGML_TYPE_Q4_K: "Q4_K",
    GGML_TYPE_Q5_K: "Q5_K",
    GGML_TYPE_Q6_K: "Q6_K",
    GGML_TYPE_IQ2_XXS: "IQ2_XXS",
    GGML_TYPE_IQ2_XS: "IQ2_XS",
    GGML_TYPE_IQ3_XXS: "IQ3_XXS",
    GGML_TYPE_IQ1_S: "IQ1_S",
    GGML_TYPE_IQ4_NL: "IQ4_NL",
    GGML_TYPE_IQ3_S: "IQ3_S",
    GGML_TYPE_IQ2_S: "IQ2_S",
    GGML_TYPE_IQ4_XS: "IQ4_XS",
    GGML_TYPE_IQ1_M: "IQ1_M",
    GGML_TYPE_I32: "I32",
    GGML_TYPE_PQ2_0: "PQ2_0",
    GGML_TYPE_PTQ1_0: "PTQ1_0",
}

_SCALAR_STRUCTS: dict[int, str] = {
    0: "<B",  # UINT8
    1: "<b",  # INT8
    2: "<H",  # UINT16
    3: "<h",  # INT16
    4: "<I",  # UINT32
    5: "<i",  # INT32
    6: "<f",  # FLOAT32
    7: "<?",  # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}


@dataclass(frozen=True)
class GGUFTensorInfo:
    name: str
    # Dimensions in PyTorch row-major order (reversed from GGUF's ne[0], ne[1], ...).
    shape: tuple[int, ...]
    ggml_type: int
    offset: int
    nbytes: int

    @property
    def type_name(self) -> str:
        return GGML_TYPE_NAMES.get(self.ggml_type, f"TYPE_{self.ggml_type}")


class GGUFReader:
    """Read GGUF metadata and mmap raw tensor payloads."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._file = self.path.open("rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self.metadata: dict[str, Any] = {}
        self.tensors: dict[str, GGUFTensorInfo] = {}
        self.data_offset: int = 0
        self._parse()

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> GGUFReader:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _read_u32(self, pos: int) -> tuple[int, int]:
        return struct.unpack_from("<I", self._mm, pos)[0], pos + 4

    def _read_u64(self, pos: int) -> tuple[int, int]:
        return struct.unpack_from("<Q", self._mm, pos)[0], pos + 8

    def _read_str(self, pos: int) -> tuple[str, int]:
        length, pos = self._read_u64(pos)
        raw = self._mm[pos : pos + length]
        return raw.decode("utf-8", errors="replace"), pos + length

    def _read_value(self, vtype: int, pos: int) -> tuple[Any, int]:
        if vtype in _SCALAR_STRUCTS:
            fmt = _SCALAR_STRUCTS[vtype]
            size = struct.calcsize(fmt)
            return struct.unpack_from(fmt, self._mm, pos)[0], pos + size
        if vtype == 8:  # STRING
            return self._read_str(pos)
        if vtype == 9:  # ARRAY
            elem_type, pos = self._read_u32(pos)
            count, pos = self._read_u64(pos)
            if elem_type in _SCALAR_STRUCTS:
                fmt = _SCALAR_STRUCTS[elem_type]
                size = struct.calcsize(fmt)
                total = count * size
                arr = list(struct.unpack_from("<" + fmt[1] * count, self._mm, pos))
                return arr, pos + total
            items = []
            for _ in range(count):
                item, pos = self._read_value(elem_type, pos)
                items.append(item)
            return items, pos
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")

    def _parse(self) -> None:
        mm = self._mm
        if mm[:4] != GGUF_MAGIC:
            raise ValueError(f"{self.path} is not a GGUF file (bad magic {mm[:4]!r})")
        version, pos = self._read_u32(4)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")
        n_tensors, pos = self._read_u64(pos)
        n_kv, pos = self._read_u64(pos)
        for _ in range(n_kv):
            key, pos = self._read_str(pos)
            vtype, pos = self._read_u32(pos)
            val, pos = self._read_value(vtype, pos)
            self.metadata[key] = val
        alignment = int(self.metadata.get("general.alignment", 32))
        raw_tensors = []
        for _ in range(n_tensors):
            name, pos = self._read_str(pos)
            n_dims, pos = self._read_u32(pos)
            dims = []
            for _ in range(n_dims):
                d, pos = self._read_u64(pos)
                dims.append(d)
            ggml_type, pos = self._read_u32(pos)
            offset, pos = self._read_u64(pos)
            # GGUF stores dimensions inner-most first (ne[0], ne[1], ...).
            shape = tuple(reversed(dims))
            block_elems, block_bytes = GGML_TYPE_TRAITS[ggml_type]
            numel = 1
            for d in shape:
                numel *= d
            nbytes = (numel // block_elems) * block_bytes
            raw_tensors.append(GGUFTensorInfo(name=name, shape=shape, ggml_type=ggml_type, offset=offset, nbytes=nbytes))
        self.data_offset = (pos + alignment - 1) // alignment * alignment
        for info in raw_tensors:
            self.tensors[info.name] = info

    def raw_bytes(self, name: str) -> memoryview:
        info = self.tensors[name]
        start = self.data_offset + info.offset
        return memoryview(self._mm)[start : start + info.nbytes]

    def read_raw_uint8(self, name: str) -> torch.Tensor:
        """Return a contiguous CPU uint8 tensor of the raw GGUF tensor bytes."""
        mv = self.raw_bytes(name)
        arr = np.frombuffer(mv, dtype=np.uint8).copy()
        return torch.from_numpy(arr)

    def read_tensor(self, name: str, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Read and dequantize F32/F16/BF16/I32/Q8_0/Q6_K/Q4_0 tensor to CPU."""
        info = self.tensors[name]
        mv = self.raw_bytes(name)
        t = info.ggml_type
        if t == GGML_TYPE_F32:
            out = torch.from_numpy(np.frombuffer(mv, dtype=np.float32).copy()).view(info.shape)
        elif t == GGML_TYPE_F16:
            out = torch.from_numpy(np.frombuffer(mv, dtype=np.float16).copy()).view(info.shape)
        elif t == GGML_TYPE_BF16:
            raw = torch.from_numpy(np.frombuffer(mv, dtype=np.uint16).copy()).view(torch.bfloat16)
            out = raw.view(info.shape)
        elif t == GGML_TYPE_I32:
            out = torch.from_numpy(np.frombuffer(mv, dtype=np.int32).copy()).view(info.shape)
        elif t == GGML_TYPE_Q8_0:
            raw = np.frombuffer(mv, dtype=np.uint8).reshape(-1, 34)
            scales = raw[:, :2].copy().view(np.float16).astype(np.float32)  # [nblocks, 1]
            quants = raw[:, 2:].view(np.int8).astype(np.float32)  # [nblocks, 32]
            out = torch.from_numpy((quants * scales).reshape(info.shape))
        elif t == GGML_TYPE_Q6_K:
            out = _dequantize_q6_k_cpu(mv, info.shape)
        elif t == GGML_TYPE_PQ2_0:
            raw = np.frombuffer(mv, dtype=np.uint8).reshape(-1, 34)
            scales = raw[:, :2].copy().view(np.float16).astype(np.float32)  # [nblocks, 1]
            qs = raw[:, 2:]  # [nblocks, 32] -> 4 x 2-bit codes per byte
            q0 = (qs & 0x03).astype(np.float32) - 1.0
            q1 = ((qs >> 2) & 0x03).astype(np.float32) - 1.0
            q2 = ((qs >> 4) & 0x03).astype(np.float32) - 1.0
            q3 = ((qs >> 6) & 0x03).astype(np.float32) - 1.0
            vals = np.stack((q0, q1, q2, q3), axis=-1).reshape(-1, 128) * scales
            out = torch.from_numpy(vals.reshape(info.shape))
        elif t == GGML_TYPE_Q4_0:
            raw = np.frombuffer(mv, dtype=np.uint8).reshape(-1, 18)
            scales = raw[:, :2].copy().view(np.float16).astype(np.float32)
            qs = raw[:, 2:]
            lo = (qs & 0x0F).astype(np.float32) - 8.0
            hi = (qs >> 4).astype(np.float32) - 8.0
            vals = np.concatenate([lo, hi], axis=1) * scales
            out = torch.from_numpy(vals.reshape(info.shape))
        else:
            raise ValueError(f"Cannot CPU-dequantize GGUF tensor {name!r} of type {info.type_name}")
        return out.to(dtype) if dtype is not None else out


def _dequantize_q6_k_cpu(mv: memoryview, shape: tuple[int, ...]) -> torch.Tensor:
    """Dequantize GGML Q6_K blocks (256 weights / 210 bytes) on CPU."""
    raw = np.frombuffer(mv, dtype=np.uint8).reshape(-1, 210)
    n_blocks = raw.shape[0]
    ql = raw[:, :128].reshape(n_blocks, 2, 64)
    qh = raw[:, 128:192].reshape(n_blocks, 2, 32)
    scales = raw[:, 192:208].view(np.int8).astype(np.float32).reshape(n_blocks, 2, 8)
    d = raw[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(n_blocks, 1, 1)

    out = np.empty((n_blocks, 2, 4, 32), dtype=np.float32)
    ql0 = ql[:, :, :32]
    ql1 = ql[:, :, 32:]
    q1 = ((ql0 & 0x0F) | (((qh >> 0) & 3) << 4)).astype(np.int16) - 32
    q2 = ((ql1 & 0x0F) | (((qh >> 2) & 3) << 4)).astype(np.int16) - 32
    q3 = ((ql0 >> 4) | (((qh >> 4) & 3) << 4)).astype(np.int16) - 32
    q4 = ((ql1 >> 4) | (((qh >> 6) & 3) << 4)).astype(np.int16) - 32

    s_idx = np.arange(32) // 16  # 0 for 0..15, 1 for 16..31
    out[:, :, 0, :] = d * scales[:, :, 0 + s_idx] * q1
    out[:, :, 1, :] = d * scales[:, :, 2 + s_idx] * q2
    out[:, :, 2, :] = d * scales[:, :, 4 + s_idx] * q3
    out[:, :, 3, :] = d * scales[:, :, 6 + s_idx] * q4
    return torch.from_numpy(out.reshape(shape))

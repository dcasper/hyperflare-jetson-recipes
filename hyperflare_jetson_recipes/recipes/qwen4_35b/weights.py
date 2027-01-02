# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Non-mmap GGUF streaming loader (via libggml-base.so ctypes) for Qwen4-35B-A3B PP=2 / PP=3 + MTP."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
import os
from typing import TYPE_CHECKING
from pathlib import Path
import struct
import torch

from ignition.preparation.checkpoint_source import source_for
from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container

from hyperflare_jetson_recipes.components.nvfp4_moe import (
    mxfp8_to_nvfp4_expert,
    nvfp4_to_q2_b16,
    nvfp4_to_q3_b16,
)
from hyperflare_jetson_recipes.recipes.inkling2_mini.weights import (
    Q4Weight,
    _pack_q4_chunked,
    _pack_q4_gpu,
)

if TYPE_CHECKING:
    from .dflash2 import Qwen4DFlash2Weights
    from .vision import Qwen4VisionWeights

from .config import (
    Qwen4Config,
    _SourceBufferedReader,
    _read_gguf_str,
    _read_gguf_val,
    _read_snapshot_bytes,
    find_main_gguf,
    is_safetensors_checkpoint,
    load_config,
    owned_layers,
)

# (block_elems, block_bytes, dequant_symbol)
GGML_TRAITS: dict[int, tuple[int, int, str | None]] = {
    0:  (1,   4,   None),                  # F32
    1:  (1,   2,   None),                  # F16
    2:  (32,  18,  "dequantize_row_q4_0"),
    3:  (32,  20,  "dequantize_row_q4_1"),
    6:  (32,  22,  "dequantize_row_q5_0"),
    7:  (32,  24,  "dequantize_row_q5_1"),
    8:  (32,  34,  "dequantize_row_q8_0"),
    10: (256, 84,  "dequantize_row_q2_K"),
    11: (256, 110, "dequantize_row_q3_K"),
    12: (256, 144, "dequantize_row_q4_K"),
    13: (256, 176, "dequantize_row_q5_K"),
    14: (256, 210, "dequantize_row_q6_K"),
    16: (256, 66,  "dequantize_row_iq2_xxs"),
    17: (256, 74,  "dequantize_row_iq2_xs"),
    18: (256, 98,  "dequantize_row_iq3_xxs"),
    19: (256, 50,  "dequantize_row_iq1_s"),
    20: (32,  18,  "dequantize_row_iq4_nl"),
    21: (256, 110, "dequantize_row_iq3_s"),
    22: (256, 82,  "dequantize_row_iq2_s"),
    23: (256, 136, "dequantize_row_iq4_xs"),
    29: (256, 56,  "dequantize_row_iq1_m"),
    30: (1,   2,   None),                  # BF16
}

_GGML_LIB = None


def _get_ggml_lib():
    global _GGML_LIB
    if _GGML_LIB is not None:
        return _GGML_LIB
    for cand in (
        os.environ.get("LIBGGML_BASE_PATH", ""),
        "/usr/local/lib/libggml-base.so",
        "/usr/lib/libggml-base.so",
    ):
        if cand and os.path.isfile(cand):
            lib = ctypes.CDLL(cand)
            _GGML_LIB = lib
            return lib
    raise RuntimeError("Could not find libggml-base.so (set LIBGGML_BASE_PATH)")


def _dequantize_bytes_to_f32(raw: bytes | bytearray, ggml_type: int, nelems: int) -> torch.Tensor:
    if ggml_type == 0:
        return torch.frombuffer(bytearray(raw), dtype=torch.float32).clone()
    if ggml_type == 1:
        return torch.frombuffer(bytearray(raw), dtype=torch.float16).float()
    if ggml_type == 30:
        return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).float()
    _be, _bb, sym = GGML_TRAITS[ggml_type]
    assert sym is not None
    lib = _get_ggml_lib()
    fn = getattr(lib, sym)
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    fn.restype = None
    out = torch.empty((nelems,), dtype=torch.float32)
    buf = (ctypes.c_char * len(raw)).from_buffer(raw) if isinstance(raw, bytearray) else ctypes.c_char_p(raw)
    fn(ctypes.cast(buf, ctypes.c_void_p), ctypes.c_void_p(out.data_ptr()), ctypes.c_int64(nelems))
    return out


class GGUFStreamReader:
    """Non-mmap streaming GGUF reader supporting both local os.pread (+ DONTNEED) and Ignition SourceClient."""

    CHUNK_BYTES = 4 << 20

    def __init__(self, snapshot: Path):
        self.snapshot = Path(snapshot).resolve()
        self.path = find_main_gguf(self.snapshot)
        self.source = source_for(self.snapshot)
        self.fd: int | None = None
        if self.source is None:
            self.fd = os.open(str(self.path), os.O_RDONLY)

        self.tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
        self.data_off: int = 0
        self._parse_header()

    def _parse_header(self) -> None:
        with _SourceBufferedReader(self.path, self.source) as f:
            magic, _ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
            assert magic == b"GGUF"
            alignment = 32
            for _ in range(nkv):
                k = _read_gguf_str(f)
                vt = struct.unpack("<I", f.read(4))[0]
                v = _read_gguf_val(f, vt)
                if k == "general.alignment":
                    alignment = int(v)
            for _ in range(nt):
                name = _read_gguf_str(f)
                nd = struct.unpack("<I", f.read(4))[0]
                dims = tuple(int(x) for x in struct.unpack(f"<{nd}Q", f.read(8 * nd)))
                gt, off = struct.unpack("<IQ", f.read(12))
                pt_shape = tuple(reversed(dims))
                self.tensors[name] = (pt_shape, int(gt), int(off))
            pos = f.tell()
            self.data_off = ((pos + alignment - 1) // alignment) * alignment

    def close(self) -> None:
        if self.fd is not None:
            try:
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
            os.close(self.fd)
            self.fd = None

    def __enter__(self) -> GGUFStreamReader:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _read_exact(self, offset: int, nbytes: int) -> bytearray:
        if self.source is not None:
            rel = self.source.name(self.path)
            out = bytearray(nbytes)
            pos = 0
            while pos < nbytes:
                step = min(self.CHUNK_BYTES, nbytes - pos)
                out[pos : pos + step] = self.source.read(rel, offset + pos, step)
                pos += step
            return out
        assert self.fd is not None
        out = bytearray(nbytes)
        mv = memoryview(out)
        pos = 0
        while pos < nbytes:
            chunk = os.pread(self.fd, min(self.CHUNK_BYTES, nbytes - pos), offset + pos)
            if not chunk:
                raise EOFError(f"short read on {self.path} at {offset + pos}")
            mv[pos : pos + len(chunk)] = chunk
            pos += len(chunk)
        try:
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                os.posix_fadvise(self.fd, offset, nbytes, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
        return out

    def tensor_f32(self, name: str) -> torch.Tensor:
        shape, gt, off = self.tensors[name]
        be, bb, _ = GGML_TRAITS[gt]
        nelems = 1
        for d in shape:
            nelems *= d
        nbytes = (nelems // be) * bb
        raw = self._read_exact(self.data_off + off, nbytes)
        return _dequantize_bytes_to_f32(raw, gt, nelems).reshape(shape)

    def experts_chunk_f32(self, name: str, start_e: int, count: int) -> torch.Tensor:
        shape, gt, off = self.tensors[name]
        assert len(shape) == 3
        _E, N, K = shape
        be, bb, _ = GGML_TRAITS[gt]
        nelems_e = N * K
        per_e = (nelems_e // be) * bb
        raw = self._read_exact(self.data_off + off + start_e * per_e, count * per_e)
        return _dequantize_bytes_to_f32(raw, gt, count * nelems_e).reshape(count, N, K)


def _persist(t: torch.Tensor, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
    if dtype is not None:
        t = t.to(dtype)
    return persistent_copy(t.to(device=device).contiguous())


def _pack_f32_to_moe_format(
    w_f32_gpu: torch.Tensor,  # [N, K] float32 on GPU
    quant_mode: str,
    dst_q: torch.Tensor,
    dst_s: torch.Tensor,
) -> float:
    """Pack a single [N, K] float32 expert weight into NVFP4, Q3_B16, or Q2_B16 on GPU."""
    N, K = int(w_f32_gpu.shape[0]), int(w_f32_gpu.shape[1])
    device = w_f32_gpu.device
    w_blk = w_f32_gpu.view(N, K // 32, 32)
    amax32 = w_blk.abs().amax(dim=-1).clamp(min=1e-30)
    exp_i = torch.ceil(torch.log2(amax32 / 240.0)).to(torch.int32).clamp(-126, 127)
    ue8m0 = (exp_i + 127).to(torch.uint8).contiguous()
    scale32 = torch.pow(2.0, exp_i.float()).unsqueeze(-1)
    fp8_u8 = (w_blk / scale32).to(torch.float8_e4m3fn).view(torch.uint8).reshape(N, K).contiguous()

    amax_all = float(amax32.amax().item())
    outer = max(amax_all / (6.0 * 448.0), 1e-12)

    if quant_mode == "nvfp4":
        mxfp8_to_nvfp4_expert(fp8_u8, ue8m0, outer, dst_q, dst_s)
        return outer

    nv_q = torch.empty((N, K // 2), dtype=torch.uint8, device=device)
    nv_s = torch.empty((N, K // 16), dtype=torch.uint8, device=device)
    mxfp8_to_nvfp4_expert(fp8_u8, ue8m0, outer, nv_q, nv_s)
    if quant_mode == "q3":
        nvfp4_to_q3_b16(nv_q, nv_s, dst_q, dst_s)
    elif quant_mode == "q2":
        nvfp4_to_q2_b16(nv_q, nv_s, dst_q, dst_s)
    else:
        raise ValueError(quant_mode)
    return outer


def _maybe_hibernate_moe(tensors) -> None:
    if os.environ.get("FLARE_EXPORT_HIBERNATE_MOE", "0") != "1":
        return
    try:
        from ignition.preparation.persistent import active_core_storage
    except ImportError:
        return
    storage = active_core_storage()
    if storage is not None and hasattr(storage, "hibernate_persistent_to_disk"):
        storage.hibernate_persistent_to_disk(tensors)


def _moe_align() -> int:
    return (2 << 20) if os.environ.get("FLARE_EXPORT_HIBERNATE_MOE", "0") == "1" else 256


def _stream_pack_moe_experts(
    reader: GGUFStreamReader,
    prefix: str,
    cfg: Qwen4Config,
    quant_mode: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    E, H, I = cfg.num_experts, cfg.hidden, cfg.expert_intermediate
    q_bytes_per_16 = {"nvfp4": 8, "q3": 6, "q2": 4}[quant_mode]
    _trim_host_ram(device)
    w13_q = persistent_empty((E, 2 * I, (H // 16) * q_bytes_per_16), torch.uint8, device, alignment=_moe_align())
    w13_s = persistent_empty((E, 2 * I, H // 16), torch.uint8, device)
    w13_outer_cpu = torch.empty((E,), dtype=torch.float32)

    w2_q = persistent_empty((E, H, (I // 16) * q_bytes_per_16), torch.uint8, device)
    w2_s = persistent_empty((E, H, I // 16), torch.uint8, device)
    w2_outer_cpu = torch.empty((E,), dtype=torch.float32)

    chunk_e = 4
    for e0 in range(0, E, chunk_e):
        cnt = min(chunk_e, E - e0)
        g_chunk = reader.experts_chunk_f32(f"{prefix}ffn_gate_exps.weight", e0, cnt)
        u_chunk = reader.experts_chunk_f32(f"{prefix}ffn_up_exps.weight", e0, cnt)
        for j in range(cnt):
            e = e0 + j
            w13_gpu = torch.stack((g_chunk[j], u_chunk[j]), dim=1).reshape(2 * I, H).to(device)
            w13_outer_cpu[e] = _pack_f32_to_moe_format(w13_gpu, quant_mode, w13_q[e], w13_s[e])
            del w13_gpu
        del g_chunk, u_chunk

        d_chunk = reader.experts_chunk_f32(f"{prefix}ffn_down_exps.weight", e0, cnt)
        for j in range(cnt):
            e = e0 + j
            d_e = d_chunk[j].to(device)
            w2_outer_cpu[e] = _pack_f32_to_moe_format(d_e, quant_mode, w2_q[e], w2_s[e])
            del d_e
        del d_chunk

    _maybe_hibernate_moe((w13_q, w13_s, w2_q, w2_s))
    return (
        w13_q,
        w13_s,
        _persist(w13_outer_cpu, device, torch.float32),
        w2_q,
        w2_s,
        _persist(w2_outer_cpu, device, torch.float32),
    )



_ST_DT_MAP: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F16": torch.float16,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I32": torch.int32,
    "I64": torch.int64,
    "F8_E4M3": torch.float8_e4m3fn,
}


def _trim_host_ram(device: torch.device | None = None) -> None:
    import ctypes, gc
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    if device is not None and device.type == "cuda":
        torch.cuda.empty_cache()


class SafetensorsStreamReader:
    """Non-mmap sharded safetensors reader supporting local os.pread (+ DONTNEED) and Ignition SourceClient."""

    CHUNK_BYTES = 4 << 20

    def __init__(self, snapshot: Path):
        self.snapshot = Path(snapshot).resolve()
        self.source = source_for(self.snapshot)
        idx = json.loads(_read_snapshot_bytes(self.snapshot, "model.safetensors.index.json", self.source).decode("utf-8"))
        self.weight_map: dict[str, str] = idx["weight_map"]
        self._headers: dict[str, tuple[dict, int]] = {}
        self._fds: dict[str, int] = {}

    def close(self) -> None:
        for fd in self._fds.values():
            try:
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
            os.close(fd)
        self._fds.clear()

    def __enter__(self) -> SafetensorsStreamReader:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _get_fd(self, shard: str) -> int:
        fd = self._fds.get(shard)
        if fd is None:
            fd = os.open(str(self.snapshot / shard), os.O_RDONLY)
            self._fds[shard] = fd
        return fd

    def _read_exact(self, shard: str, offset: int, nbytes: int) -> bytearray:
        if self.source is not None:
            rel = self.source.name(self.snapshot / shard)
            out = bytearray(nbytes)
            pos = 0
            while pos < nbytes:
                step = min(self.CHUNK_BYTES, nbytes - pos)
                out[pos : pos + step] = self.source.read(rel, offset + pos, step)
                pos += step
            return out
        fd = self._get_fd(shard)
        out = bytearray(nbytes)
        mv = memoryview(out)
        pos = 0
        while pos < nbytes:
            chunk = os.pread(fd, min(self.CHUNK_BYTES, nbytes - pos), offset + pos)
            if not chunk:
                raise EOFError(f"short read on {shard} at {offset + pos}")
            mv[pos : pos + len(chunk)] = chunk
            pos += len(chunk)
        try:
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                os.posix_fadvise(fd, offset, nbytes, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
        return out

    def _shard_header(self, shard: str) -> tuple[dict, int]:
        cached = self._headers.get(shard)
        if cached is not None:
            return cached
        hlen = struct.unpack("<Q", self._read_exact(shard, 0, 8))[0]
        hdr = json.loads(bytes(self._read_exact(shard, 8, hlen)).decode("utf-8"))
        res = (hdr, 8 + hlen)
        self._headers[shard] = res
        return res

    def has_tensor(self, name: str) -> bool:
        return name in self.weight_map

    def tensor(self, name: str) -> torch.Tensor:
        shard = self.weight_map[name]
        hdr, base = self._shard_header(shard)
        meta = hdr[name]
        o0, o1 = meta["data_offsets"]
        raw = self._read_exact(shard, base + o0, o1 - o0)
        return torch.frombuffer(raw, dtype=torch.uint8).view(_ST_DT_MAP[meta["dtype"]]).reshape(meta["shape"])

    def tensor_rows(self, name: str, r0: int, r1: int) -> torch.Tensor:
        shard = self.weight_map[name]
        hdr, base = self._shard_header(shard)
        meta = hdr[name]
        dt = _ST_DT_MAP[meta["dtype"]]
        shape = list(meta["shape"])
        row_elems = 1
        for d in shape[1:]:
            row_elems *= int(d)
        row_bytes = row_elems * dt.itemsize
        o0 = meta["data_offsets"][0] + r0 * row_bytes
        raw = self._read_exact(shard, base + o0, (r1 - r0) * row_bytes)
        return torch.frombuffer(raw, dtype=torch.uint8).view(dt).reshape([r1 - r0] + shape[1:])

    def tensor_shape(self, name: str) -> tuple[int, ...]:
        shard = self.weight_map[name]
        hdr, _ = self._shard_header(shard)
        return tuple(int(d) for d in hdr[name]["shape"])

    def linear_f32(self, prefix: str, device: torch.device) -> torch.Tensor:
        w = self.tensor(f"{prefix}.weight")
        if self.has_tensor(f"{prefix}.weight_scale"):
            s = self.tensor(f"{prefix}.weight_scale")
            N, K = int(w.shape[0]), int(w.shape[1])
            wg = w.to(device)
            sg = s.to(device)
            sc = torch.pow(2.0, sg.to(torch.int32) - 127).unsqueeze(-1)
            out = (wg.float().view(N, K // 32, 32) * sc).reshape(N, K).cpu()
            del wg, sg, sc, w, s
            return out
        out = w.float()
        del w
        return out

    def pack_mxfp8_or_bf16_q4_chunked(self, prefix: str, device: torch.device, name: str) -> Q4Weight:
        from hyperflare_jetson_recipes.components.inkling2_sm87 import _inkling2_ext

        w_name = f"{prefix}.weight"
        s_name = f"{prefix}.weight_scale"
        has_sc = self.has_tensor(s_name)
        N, K = self.tensor_shape(w_name)
        if N <= 16384 and not has_sc:
            w = self.tensor(w_name)
            res = _pack_q4_gpu(w.float(), device, name)
            del w
            return res
        bpr = K // 32
        qs_all = persistent_empty((N * bpr * 4,), torch.int32, device)
        sc_all = persistent_empty((N * bpr,), torch.float16, device)
        ext = _inkling2_ext()
        chunk = 4096
        for r0 in range(0, N, chunk):
            r1 = min(r0 + chunk, N)
            wc = self.tensor_rows(w_name, r0, r1)
            if has_sc:
                sc_raw = self.tensor_rows(s_name, r0, r1)
                wg = wc.to(device)
                sg = sc_raw.to(device)
                sc = torch.pow(2.0, sg.to(torch.int32) - 127).unsqueeze(-1)
                w_bf16 = (wg.float().view(r1 - r0, bpr, 32) * sc).to(torch.bfloat16).reshape(r1 - r0, K).contiguous()
                del wg, sg, sc, sc_raw
            else:
                w_bf16 = wc.to(device=device, dtype=torch.bfloat16).contiguous()
            del wc
            b0, b1 = r0 * bpr, r1 * bpr
            ext.quantize_bf16_to_q4_0(w_bf16, qs_all[b0 * 4 : b1 * 4], sc_all[b0:b1])
            del w_bf16
        _trim_host_ram(device)
        return Q4Weight(name=name, qs=qs_all, scales=sc_all, out_features=N, in_features=K)


_NVFP4_LUT_F32 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _deq_nvfp4_gpu(w_u8: torch.Tensor, s_u8: torch.Tensor, s2: float) -> torch.Tensor:
    N, K2 = int(w_u8.shape[0]), int(w_u8.shape[1])
    lut = _NVFP4_LUT_F32.to(w_u8.device)
    lo = lut[(w_u8 & 0xF).long()]
    hi = lut[((w_u8 >> 4) & 0xF).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(N, (K2 * 2) // 16, 16)
    sc = s_u8.view(torch.float8_e4m3fn).float().unsqueeze(-1)
    return (vals * sc * float(s2)).reshape(N, K2 * 2)


def _stream_pack_moe_experts_safetensors(
    reader: SafetensorsStreamReader,
    prefix: str,
    cfg: Qwen4Config,
    quant_mode: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load native W4A16_NVFP4 experts directly (zero re-quant for nvfp4, direct GPU conversion for q3/q2!)."""
    E, H, I = cfg.num_experts, cfg.hidden, cfg.expert_intermediate
    q_bytes_per_16 = {"nvfp4": 8, "q3": 6, "q2": 4}[quant_mode]
    _trim_host_ram(device)
    w13_q = persistent_empty((E, 2 * I, (H // 16) * q_bytes_per_16), torch.uint8, device, alignment=_moe_align())
    w13_s = persistent_empty((E, 2 * I, H // 16), torch.uint8, device)
    w13_outer_cpu = torch.empty((E,), dtype=torch.float32)

    w2_q = persistent_empty((E, H, (I // 16) * q_bytes_per_16), torch.uint8, device)
    w2_s = persistent_empty((E, H, I // 16), torch.uint8, device)
    w2_outer_cpu = torch.empty((E,), dtype=torch.float32)

    for e in range(E):
        ep = f"{prefix}experts.{e}."
        gq = reader.tensor(f"{ep}gate_proj.weight").to(device)
        gs = reader.tensor(f"{ep}gate_proj.weight_scale").view(torch.uint8).to(device)
        s2g = float(reader.tensor(f"{ep}gate_proj.weight_scale_2").float().item())
        uq = reader.tensor(f"{ep}up_proj.weight").to(device)
        us = reader.tensor(f"{ep}up_proj.weight_scale").view(torch.uint8).to(device)
        s2u = float(reader.tensor(f"{ep}up_proj.weight_scale_2").float().item())

        if abs(s2g - s2u) <= 1e-12 * max(1.0, abs(s2g)):
            nv13_q = torch.stack((gq, uq), dim=1).reshape(2 * I, H // 2).contiguous()
            nv13_s = torch.stack((gs, us), dim=1).reshape(2 * I, H // 16).contiguous()
            if quant_mode == "nvfp4":
                w13_q[e].copy_(nv13_q)
                w13_s[e].copy_(nv13_s)
            elif quant_mode == "q3":
                nvfp4_to_q3_b16(nv13_q, nv13_s, w13_q[e], w13_s[e])
            else:
                nvfp4_to_q2_b16(nv13_q, nv13_s, w13_q[e], w13_s[e])
            w13_outer_cpu[e] = s2g
            del nv13_q, nv13_s
        else:
            gf = _deq_nvfp4_gpu(gq, gs, s2g)
            uf = _deq_nvfp4_gpu(uq, us, s2u)
            w13_f = torch.stack((gf, uf), dim=1).reshape(2 * I, H).contiguous()
            w13_outer_cpu[e] = _pack_f32_to_moe_format(w13_f, quant_mode, w13_q[e], w13_s[e])
            del gf, uf, w13_f
        del gq, gs, uq, us

        dq = reader.tensor(f"{ep}down_proj.weight").to(device)
        ds = reader.tensor(f"{ep}down_proj.weight_scale").view(torch.uint8).to(device)
        s2d = float(reader.tensor(f"{ep}down_proj.weight_scale_2").float().item())
        if quant_mode == "nvfp4":
            w2_q[e].copy_(dq)
            w2_s[e].copy_(ds)
        elif quant_mode == "q3":
            nvfp4_to_q3_b16(dq.contiguous(), ds.contiguous(), w2_q[e], w2_s[e])
        else:
            nvfp4_to_q2_b16(dq.contiguous(), ds.contiguous(), w2_q[e], w2_s[e])
        w2_outer_cpu[e] = s2d
        del dq, ds

    _maybe_hibernate_moe((w13_q, w13_s, w2_q, w2_s))
    return (
        w13_q,
        w13_s,
        _persist(w13_outer_cpu, device, torch.float32),
        w2_q,
        w2_s,
        _persist(w2_outer_cpu, device, torch.float32),
    )


def _gdn_v_perm(cfg: Qwen4Config) -> list[int]:
    nk = cfg.ssm_num_k_heads
    nv = cfg.ssm_num_v_heads
    return torch.arange(nv).reshape(nk, nv // nk).t().reshape(-1).tolist()


@weight_container((
    "eh_proj", "enorm", "hnorm",
    "hc_head_norm", "hc_head_down", "hc_head_up",
    "hc_attn_norm", "hc_attn_down_inject", "hc_attn_up",
    "attn_q", "attn_kv", "attn_q_norm", "attn_k_norm", "attn_out",
    "hc_ffn_norm", "hc_ffn_down_inject", "hc_ffn_up",
    "router_w", "w13_q", "w13_s", "w13_outer", "w2_q", "w2_s", "w2_outer",
    "sh_gate_up", "sh_down", "sh_gate_inp",
))
@dataclass
class Qwen4MTPWeights:
    """Single-layer native Qwen4 MTP block (blk.40) residing on Rank 0."""

    quant_mode: str
    eh_proj: Q4Weight                  # [H, 2*H]
    enorm: torch.Tensor                # [H] bf16
    hnorm: torch.Tensor                # [hc*H] bf16 (single RMSNorm over full hc*H!)
    hc_head_norm: torch.Tensor         # [hc, H] bf16
    hc_head_down: Q4Weight             # [hc_lr, hc*H]
    hc_head_up: Q4Weight               # [hc*H, hc_lr]
    hc_attn_norm: torch.Tensor         # [hc, H] bf16
    hc_attn_down_inject: Q4Weight      # [hc_lr + hc, hc*H]
    hc_attn_up: Q4Weight               # [hc*H, hc_lr]
    attn_q: Q4Weight                   # [num_heads*512, H]
    attn_kv: Q4Weight                  # [2*num_kv_heads*256, H] (split for fast cache_only absorb)
    attn_q_norm: torch.Tensor          # [256] f32
    attn_k_norm: torch.Tensor          # [256] f32
    attn_out: Q4Weight                 # [H, num_heads*256]
    hc_ffn_norm: torch.Tensor          # [hc, H] bf16
    hc_ffn_down_inject: Q4Weight       # [hc_lr + hc, hc*H]
    hc_ffn_up: Q4Weight                # [hc*H, hc_lr]
    router_w: torch.Tensor             # [E, H] bf16
    w13_q: torch.Tensor
    w13_s: torch.Tensor
    w13_outer: torch.Tensor            # [E] f32
    w2_q: torch.Tensor
    w2_s: torch.Tensor
    w2_outer: torch.Tensor             # [E] f32
    sh_gate_up: Q4Weight               # [2*I_sh, H]
    sh_down: Q4Weight                  # [H, I_sh]
    sh_gate_inp: torch.Tensor          # [H] bf16


@weight_container((
    "hc_attn_norm", "hc_attn_down_inject", "hc_attn_up",
    "hc_ffn_norm", "hc_ffn_down_inject", "hc_ffn_up",
    # Layer-1 PLE/Engram (None on non-PLE layers)
    "ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv1d",
    # GDN
    "wqkv_z", "ssm_beta_alpha", "ssm_conv1d", "ssm_a", "ssm_dt_bias", "ssm_norm", "ssm_out",
    # Full attention (QSA/GQA)
    "wqkv_gate", "attn_q_norm", "attn_k_norm", "attn_out",
    # MoE + shared expert
    "router_w", "w13_q", "w13_s", "w13_outer", "w2_q", "w2_s", "w2_outer",
    "sh_gate_up", "sh_down", "sh_gate_inp",
))
@dataclass
class Qwen4LayerWeights:
    index: int
    kind: str
    quant_mode: str
    hc_attn_norm: torch.Tensor         # [hc, H] bf16
    hc_attn_down_inject: Q4Weight      # [hc_lr + hc, hc*H]
    hc_attn_up: Q4Weight               # [hc*H, hc_lr]
    hc_ffn_norm: torch.Tensor          # [hc, H] bf16
    hc_ffn_down_inject: Q4Weight       # [hc_lr + hc, hc*H]
    hc_ffn_up: Q4Weight                # [hc*H, hc_lr]
    ple_key: Q4Weight | None
    ple_value: torch.Tensor | None     # [H, H] bf16
    ple_norm_key: torch.Tensor | None  # [hc, H] bf16
    ple_norm_query: torch.Tensor | None  # [hc, H] bf16
    ple_norm_conv: torch.Tensor | None # [hc, H] bf16
    ple_conv1d: torch.Tensor | None    # [hc*H, K] f32
    wqkv_z: Q4Weight | None
    ssm_beta_alpha: torch.Tensor | None   # [64, H] bf16
    ssm_conv1d: torch.Tensor | None       # [conv_ch, K] f32
    ssm_a: torch.Tensor | None            # [32] f32 (-exp(A_log))
    ssm_dt_bias: torch.Tensor | None      # [32] f32
    ssm_norm: torch.Tensor | None         # [128] f32
    ssm_out: Q4Weight | None
    wqkv_gate: Q4Weight | None            # [num_heads*512 + 2*num_kv_heads*256, H]
    attn_q_norm: torch.Tensor | None      # [256] f32
    attn_k_norm: torch.Tensor | None      # [256] f32
    attn_out: Q4Weight | None             # [H, num_heads*256]
    router_w: torch.Tensor                # [E, H] bf16
    w13_q: torch.Tensor
    w13_s: torch.Tensor
    w13_outer: torch.Tensor               # [E] f32
    w2_q: torch.Tensor
    w2_s: torch.Tensor
    w2_outer: torch.Tensor                # [E] f32
    sh_gate_up: Q4Weight                  # [2*I_sh, H]
    sh_down: Q4Weight                     # [H, I_sh]
    sh_gate_inp: torch.Tensor             # [H] bf16


@weight_container((
    "embed", "hc_head_norm", "hc_head_down", "hc_head_up", "lm_head", "mtp", "dflash", "vision", "layers",
))
@dataclass
class Qwen4Weights:
    config: Qwen4Config
    rank: int
    world_size: int
    embed: Q4Weight | None
    hc_head_norm: torch.Tensor | None
    hc_head_down: torch.Tensor | None
    hc_head_up: torch.Tensor | None
    lm_head: Q4Weight | None
    mtp: Qwen4MTPWeights | None
    layers: tuple[Qwen4LayerWeights, ...]
    head_on_rank0: bool = False
    dflash: Qwen4DFlash2Weights | None = None
    vision: Qwen4VisionWeights | None = None

    @property
    def allocated_bytes(self) -> int:
        def _sz(x) -> int:
            if x is None:
                return 0
            if isinstance(x, torch.Tensor):
                return int(x.nbytes)
            if isinstance(x, Q4Weight):
                return int(x.qs.nbytes + x.scales.nbytes)
            if isinstance(x, (tuple, list)):
                return sum(_sz(v) for v in x)
            if hasattr(x, "__dataclass_fields__"):
                return sum(_sz(getattr(x, f)) for f in x.__dataclass_fields__)
            return 0
        return sum(
            _sz(getattr(self, f))
            for f in ("embed", "hc_head_norm", "hc_head_down", "hc_head_up", "lm_head", "mtp", "dflash", "vision", "layers")
        )

    @classmethod
    def load(
        cls,
        snapshot: Path,
        device: torch.device,
        *,
        rank: int,
        world_size: int,
        quant_mode_by_layer: dict[int, str],
        load_mtp: bool = False,
        mtp_quant_mode: str = "q2",
        head_on_rank0: bool | None = None,
        dflash_dir: Path | None = None,
        mtp_source: Path | None = None,
        load_vision: bool = False,
    ) -> Qwen4Weights:
        cfg = load_config(snapshot)
        owned = owned_layers(rank, world_size, cfg.layers, mtp=load_mtp)
        last_rank = world_size - 1
        if head_on_rank0 is None:
            head_on_rank0 = bool(load_mtp or dflash_dir is not None)
        else:
            head_on_rank0 = bool(head_on_rank0)
        head_rank = 0 if head_on_rank0 else last_rank
        H = cfg.hidden

        if is_safetensors_checkpoint(snapshot):
            return cls._load_safetensors(
                snapshot, cfg, device,
                rank=rank, world_size=world_size, owned=owned,
                head_on_rank0=head_on_rank0, head_rank=head_rank,
                quant_mode_by_layer=quant_mode_by_layer,
                load_mtp=load_mtp, mtp_quant_mode=mtp_quant_mode,
                dflash_dir=dflash_dir,
                mtp_source=mtp_source,
                load_vision=load_vision,
            )

        with GGUFStreamReader(snapshot) as reader:
            embed = None
            lm_head = None
            if rank == 0:
                emb_bf16 = reader.tensor_f32("token_embd.weight").to(torch.bfloat16)
                embed = _pack_q4_chunked(emb_bf16, device, "token_embd.weight")
                del emb_bf16
                out_name = "output.weight" if "output.weight" in reader.tensors else "token_embd.weight"
                lm_bf16 = reader.tensor_f32(out_name).to(torch.bfloat16)
                lm_head = _pack_q4_chunked(lm_bf16, device, out_name)
                del lm_bf16

            hc_head_norm = hc_head_down = hc_head_up = None
            if rank == head_rank:
                hc_head_norm = _persist(reader.tensor_f32("output_hc_norm.weight").reshape(cfg.hc_count, H), device, torch.bfloat16)
                hc_head_down = _persist(reader.tensor_f32("output_hc_down.weight"), device, torch.bfloat16)
                hc_head_up = _persist(reader.tensor_f32("output_hc_up.weight"), device, torch.bfloat16)

            layers = []
            for il in owned:
                kind = cfg.layer_types[il]
                qm = quant_mode_by_layer[il]
                p = f"blk.{il}."

                hc_attn_norm = _persist(reader.tensor_f32(f"{p}hc_attn_norm.weight").reshape(cfg.hc_count, H), device, torch.bfloat16)
                hc_attn_down_inject = _pack_q4_gpu(reader.tensor_f32(f"{p}hc_attn_down_inject.weight"), device, f"{p}hc_attn_down_inject")
                hc_attn_up = _pack_q4_gpu(reader.tensor_f32(f"{p}hc_attn_up.weight"), device, f"{p}hc_attn_up")

                hc_ffn_norm = _persist(reader.tensor_f32(f"{p}hc_ffn_norm.weight").reshape(cfg.hc_count, H), device, torch.bfloat16)
                hc_ffn_down_inject = _pack_q4_gpu(reader.tensor_f32(f"{p}hc_ffn_down_inject.weight"), device, f"{p}hc_ffn_down_inject")
                hc_ffn_up = _pack_q4_gpu(reader.tensor_f32(f"{p}hc_ffn_up.weight"), device, f"{p}hc_ffn_up")

                ple_key = ple_value = ple_norm_key = ple_norm_query = ple_norm_conv = ple_conv1d = None
                if il in cfg.ple_layers and f"{p}ple_key.weight" in reader.tensors:
                    ple_key = _pack_q4_gpu(reader.tensor_f32(f"{p}ple_key.weight"), device, f"{p}ple_key")
                    ple_value = _persist(reader.tensor_f32(f"{p}ple_value.weight"), device, torch.bfloat16)
                    ple_norm_key = _persist(reader.tensor_f32(f"{p}ple_norm_key.weight").reshape(cfg.hc_count, H), device, torch.bfloat16)
                    ple_norm_query = _persist(reader.tensor_f32(f"{p}ple_norm_query.weight").reshape(cfg.hc_count, H), device, torch.bfloat16)
                    ple_norm_conv = _persist(reader.tensor_f32(f"{p}ple_norm_conv.weight").reshape(cfg.hc_count, H), device, torch.bfloat16)
                    ple_conv1d = _persist(reader.tensor_f32(f"{p}ple_conv1d.weight"), device, torch.float32)

                wqkv_z = ssm_beta_alpha = ssm_conv1d = ssm_a = ssm_dt_bias = ssm_norm = ssm_out = None
                wqkv_gate = attn_q_norm = attn_k_norm = attn_out = None

                if kind == "linear_attention":
                    wqkv_z = _pack_q4_gpu(reader.tensor_f32(f"{p}attn_qkv_gate.weight"), device, f"{p}attn_qkv_gate")
                    ssm_beta_alpha = _persist(reader.tensor_f32(f"{p}ssm_beta_alpha.weight"), device, torch.bfloat16)
                    ssm_conv1d = _persist(reader.tensor_f32(f"{p}ssm_conv1d.weight"), device, torch.float32)
                    ssm_a = _persist(reader.tensor_f32(f"{p}ssm_a"), device, torch.float32)
                    ssm_dt_bias = _persist(reader.tensor_f32(f"{p}ssm_dt.bias"), device, torch.float32)
                    ssm_norm = _persist(reader.tensor_f32(f"{p}ssm_norm.weight"), device, torch.float32)
                    ssm_out = _pack_q4_gpu(reader.tensor_f32(f"{p}ssm_out.weight"), device, f"{p}ssm_out")
                else:
                    wq = reader.tensor_f32(f"{p}attn_q.weight")
                    wk = reader.tensor_f32(f"{p}attn_k.weight")
                    wv = reader.tensor_f32(f"{p}attn_v.weight")
                    wqkv_gate = _pack_q4_gpu(torch.cat((wq, wk, wv), dim=0), device, f"{p}attn_qkv_gate")
                    del wq, wk, wv
                    attn_q_norm = _persist(reader.tensor_f32(f"{p}attn_q_norm.weight"), device, torch.float32)
                    attn_k_norm = _persist(reader.tensor_f32(f"{p}attn_k_norm.weight"), device, torch.float32)
                    attn_out = _pack_q4_gpu(reader.tensor_f32(f"{p}attn_output.weight"), device, f"{p}attn_output")

                router_w = _persist(reader.tensor_f32(f"{p}ffn_gate_inp.weight"), device, torch.bfloat16)
                sh_gate = reader.tensor_f32(f"{p}ffn_gate_shexp.weight")
                sh_up = reader.tensor_f32(f"{p}ffn_up_shexp.weight")
                sh_gate_up = _pack_q4_gpu(torch.cat((sh_gate, sh_up), dim=0), device, f"{p}ffn_gate_up_shexp")
                del sh_gate, sh_up
                sh_down = _pack_q4_gpu(reader.tensor_f32(f"{p}ffn_down_shexp.weight"), device, f"{p}ffn_down_shexp")
                sh_gate_inp = _persist(reader.tensor_f32(f"{p}ffn_gate_inp_shexp.weight"), device, torch.bfloat16)

                w13_q, w13_s, w13_outer, w2_q, w2_s, w2_outer = _stream_pack_moe_experts(reader, p, cfg, qm, device)

                layers.append(Qwen4LayerWeights(
                    index=il,
                    kind=kind,
                    quant_mode=qm,
                    hc_attn_norm=hc_attn_norm,
                    hc_attn_down_inject=hc_attn_down_inject,
                    hc_attn_up=hc_attn_up,
                    hc_ffn_norm=hc_ffn_norm,
                    hc_ffn_down_inject=hc_ffn_down_inject,
                    hc_ffn_up=hc_ffn_up,
                    ple_key=ple_key,
                    ple_value=ple_value,
                    ple_norm_key=ple_norm_key,
                    ple_norm_query=ple_norm_query,
                    ple_norm_conv=ple_norm_conv,
                    ple_conv1d=ple_conv1d,
                    wqkv_z=wqkv_z,
                    ssm_beta_alpha=ssm_beta_alpha,
                    ssm_conv1d=ssm_conv1d,
                    ssm_a=ssm_a,
                    ssm_dt_bias=ssm_dt_bias,
                    ssm_norm=ssm_norm,
                    ssm_out=ssm_out,
                    wqkv_gate=wqkv_gate,
                    attn_q_norm=attn_q_norm,
                    attn_k_norm=attn_k_norm,
                    attn_out=attn_out,
                    router_w=router_w,
                    w13_q=w13_q,
                    w13_s=w13_s,
                    w13_outer=w13_outer,
                    w2_q=w2_q,
                    w2_s=w2_s,
                    w2_outer=w2_outer,
                    sh_gate_up=sh_gate_up,
                    sh_down=sh_down,
                    sh_gate_inp=sh_gate_inp,
                ))
                _trim_host_ram(device)

            mtp: Qwen4MTPWeights | None = None
            mtp_prefix = f"blk.{cfg.layers}."
            if load_mtp and rank == 0 and f"{mtp_prefix}nextn.eh_proj.weight" in reader.tensors:
                p = mtp_prefix
                eh_proj = _pack_q4_gpu(reader.tensor_f32(f"{p}nextn.eh_proj.weight"), device, f"{p}nextn.eh_proj")
                enorm = _persist(reader.tensor_f32(f"{p}nextn.enorm.weight"), device, torch.bfloat16)
                hnorm = _persist(reader.tensor_f32(f"{p}nextn.hnorm.weight"), device, torch.bfloat16)
                m_hc_head_norm = _persist(
                    reader.tensor_f32(f"{p}nextn.hc_head_norm.weight").reshape(cfg.hc_count, H), device, torch.bfloat16
                )
                m_hc_head_down = _pack_q4_gpu(reader.tensor_f32(f"{p}nextn.hc_head_down.weight"), device, f"{p}nextn.hc_head_down")
                m_hc_head_up = _pack_q4_gpu(reader.tensor_f32(f"{p}nextn.hc_head_up.weight"), device, f"{p}nextn.hc_head_up")

                m_hc_attn_norm = _persist(reader.tensor_f32(f"{p}hc_attn_norm.weight").reshape(cfg.hc_count, H), device, torch.bfloat16)
                m_hc_attn_di = _pack_q4_gpu(reader.tensor_f32(f"{p}hc_attn_down_inject.weight"), device, f"{p}hc_attn_down_inject")
                m_hc_attn_up = _pack_q4_gpu(reader.tensor_f32(f"{p}hc_attn_up.weight"), device, f"{p}hc_attn_up")

                m_attn_q = _pack_q4_gpu(reader.tensor_f32(f"{p}attn_q.weight"), device, f"{p}attn_q")
                wk = reader.tensor_f32(f"{p}attn_k.weight")
                wv = reader.tensor_f32(f"{p}attn_v.weight")
                m_attn_kv = _pack_q4_gpu(torch.cat((wk, wv), dim=0), device, f"{p}attn_kv")
                del wk, wv
                m_attn_q_norm = _persist(reader.tensor_f32(f"{p}attn_q_norm.weight"), device, torch.float32)
                m_attn_k_norm = _persist(reader.tensor_f32(f"{p}attn_k_norm.weight"), device, torch.float32)
                m_attn_out = _pack_q4_gpu(reader.tensor_f32(f"{p}attn_output.weight"), device, f"{p}attn_output")

                m_hc_ffn_norm = _persist(reader.tensor_f32(f"{p}hc_ffn_norm.weight").reshape(cfg.hc_count, H), device, torch.bfloat16)
                m_hc_ffn_di = _pack_q4_gpu(reader.tensor_f32(f"{p}hc_ffn_down_inject.weight"), device, f"{p}hc_ffn_down_inject")
                m_hc_ffn_up = _pack_q4_gpu(reader.tensor_f32(f"{p}hc_ffn_up.weight"), device, f"{p}hc_ffn_up")

                m_router_w = _persist(reader.tensor_f32(f"{p}ffn_gate_inp.weight"), device, torch.bfloat16)
                sh_g = reader.tensor_f32(f"{p}ffn_gate_shexp.weight")
                sh_u = reader.tensor_f32(f"{p}ffn_up_shexp.weight")
                m_sh_gu = _pack_q4_gpu(torch.cat((sh_g, sh_u), dim=0), device, f"{p}ffn_gate_up_shexp")
                del sh_g, sh_u
                m_sh_down = _pack_q4_gpu(reader.tensor_f32(f"{p}ffn_down_shexp.weight"), device, f"{p}ffn_down_shexp")
                m_sh_gate_inp = _persist(reader.tensor_f32(f"{p}ffn_gate_inp_shexp.weight"), device, torch.bfloat16)

                mw13_q, mw13_s, mw13_o, mw2_q, mw2_s, mw2_o = _stream_pack_moe_experts(
                    reader, p, cfg, mtp_quant_mode, device
                )
                mtp = Qwen4MTPWeights(
                    quant_mode=mtp_quant_mode,
                    eh_proj=eh_proj,
                    enorm=enorm,
                    hnorm=hnorm,
                    hc_head_norm=m_hc_head_norm,
                    hc_head_down=m_hc_head_down,
                    hc_head_up=m_hc_head_up,
                    hc_attn_norm=m_hc_attn_norm,
                    hc_attn_down_inject=m_hc_attn_di,
                    hc_attn_up=m_hc_attn_up,
                    attn_q=m_attn_q,
                    attn_kv=m_attn_kv,
                    attn_q_norm=m_attn_q_norm,
                    attn_k_norm=m_attn_k_norm,
                    attn_out=m_attn_out,
                    hc_ffn_norm=m_hc_ffn_norm,
                    hc_ffn_down_inject=m_hc_ffn_di,
                    hc_ffn_up=m_hc_ffn_up,
                    router_w=m_router_w,
                    w13_q=mw13_q,
                    w13_s=mw13_s,
                    w13_outer=mw13_o,
                    w2_q=mw2_q,
                    w2_s=mw2_s,
                    w2_outer=mw2_o,
                    sh_gate_up=m_sh_gu,
                    sh_down=m_sh_down,
                    sh_gate_inp=m_sh_gate_inp,
                )
                torch.cuda.empty_cache()

        dflash = None
        if dflash_dir is not None and rank == 0:
            from .dflash2 import load_qwen4_dflash2_weights
            dflash = load_qwen4_dflash2_weights(dflash_dir, device)
            torch.cuda.empty_cache()

        return cls(
            config=cfg,
            rank=rank,
            world_size=world_size,
            embed=embed,
            hc_head_norm=hc_head_norm,
            hc_head_down=hc_head_down,
            hc_head_up=hc_head_up,
            lm_head=lm_head,
            mtp=mtp,
            layers=tuple(layers),
            head_on_rank0=head_on_rank0,
            dflash=dflash,
            vision=None,
        )


    @classmethod
    def _load_safetensors(
        cls,
        snapshot: Path,
        cfg: Qwen4Config,
        device: torch.device,
        *,
        rank: int,
        world_size: int,
        owned: tuple[int, ...],
        head_on_rank0: bool,
        head_rank: int,
        quant_mode_by_layer: dict[int, str],
        load_mtp: bool,
        mtp_quant_mode: str,
        dflash_dir: Path | None,
        mtp_source: Path | None = None,
        load_vision: bool = False,
    ) -> Qwen4Weights:
        H = cfg.hidden
        pidx = _gdn_v_perm(cfg)
        nv = cfg.ssm_num_v_heads
        shd = cfg.ssm_head_dim
        k_total = cfg.ssm_num_k_heads * shd

        with SafetensorsStreamReader(snapshot) as reader:
            embed = None
            lm_head = None
            if rank == 0:
                emb_bf16 = reader.tensor("model.language_model.embed_tokens.weight").to(torch.bfloat16)
                embed = _pack_q4_chunked(emb_bf16, device, "embed_tokens.weight")
                del emb_bf16
                lm_head = reader.pack_mxfp8_or_bf16_q4_chunked("lm_head", device, "lm_head.weight")

            hc_head_norm = hc_head_down = hc_head_up = None
            if rank == head_rank:
                mp = "model.language_model.hyper_connection_mixer."
                hc_head_norm = _persist(
                    (1.0 + reader.tensor(f"{mp}hc_norm.weight").float()).reshape(cfg.hc_count, H),
                    device, torch.bfloat16,
                )
                hc_head_down = _persist(reader.tensor(f"{mp}input_mix_weight_down.weight"), device, torch.bfloat16)
                hc_head_up = _persist(reader.tensor(f"{mp}input_mix_weight_up.weight"), device, torch.bfloat16)

            layers: list[Qwen4LayerWeights] = []
            for il in owned:
                kind = cfg.layer_types[il]
                qm = quant_mode_by_layer[il]
                p = f"model.language_model.layers.{il}."

                ap = f"{p}attn_hyper_connection."
                hc_attn_norm = _persist(
                    (1.0 + reader.tensor(f"{ap}hc_norm.weight").float()).reshape(cfg.hc_count, H),
                    device, torch.bfloat16,
                )
                hc_attn_down_inject = _pack_q4_gpu(
                    torch.cat((reader.tensor(f"{ap}input_mix_weight_down.weight").float(),
                               reader.tensor(f"{ap}block_inject_weight.weight").float()), dim=0),
                    device, f"blk.{il}.hc_attn_down_inject",
                )
                hc_attn_up = _pack_q4_gpu(
                    reader.tensor(f"{ap}input_mix_weight_up.weight").float(),
                    device, f"blk.{il}.hc_attn_up",
                )

                fp = f"{p}mlp_hyper_connection."
                hc_ffn_norm = _persist(
                    (1.0 + reader.tensor(f"{fp}hc_norm.weight").float()).reshape(cfg.hc_count, H),
                    device, torch.bfloat16,
                )
                hc_ffn_down_inject = _pack_q4_gpu(
                    torch.cat((reader.tensor(f"{fp}input_mix_weight_down.weight").float(),
                               reader.tensor(f"{fp}block_inject_weight.weight").float()), dim=0),
                    device, f"blk.{il}.hc_ffn_down_inject",
                )
                hc_ffn_up = _pack_q4_gpu(
                    reader.tensor(f"{fp}input_mix_weight_up.weight").float(),
                    device, f"blk.{il}.hc_ffn_up",
                )

                ple_key = ple_value = ple_norm_key = ple_norm_query = ple_norm_conv = ple_conv1d = None
                if il in cfg.ple_layers and reader.has_tensor(f"{p}ple.key_proj.weight"):
                    pp = f"{p}ple."
                    ple_key = _pack_q4_gpu(reader.tensor(f"{pp}key_proj.weight").float(), device, f"blk.{il}.ple_key")
                    ple_value = _persist(reader.tensor(f"{pp}value_proj.weight"), device, torch.bfloat16)
                    ple_norm_key = _persist((1.0 + reader.tensor(f"{pp}norm_key.weight").float()).reshape(cfg.hc_count, H), device, torch.bfloat16)
                    ple_norm_query = _persist((1.0 + reader.tensor(f"{pp}norm_query.weight").float()).reshape(cfg.hc_count, H), device, torch.bfloat16)
                    ple_norm_conv = _persist((1.0 + reader.tensor(f"{pp}norm_conv.weight").float()).reshape(cfg.hc_count, H), device, torch.bfloat16)
                    ple_conv1d = _persist(reader.tensor(f"{pp}conv1d.weight").squeeze(1).float(), device, torch.float32)

                wqkv_z = ssm_beta_alpha = ssm_conv1d = ssm_a = ssm_dt_bias = ssm_norm = ssm_out = None
                wqkv_gate = attn_q_norm = attn_k_norm = attn_out = None

                if kind == "linear_attention":
                    lp = f"{p}linear_attn."
                    wqkv = reader.linear_f32(f"{lp}in_proj_qkv", device)
                    wz = reader.linear_f32(f"{lp}in_proj_z", device)
                    wq_part = wqkv[:k_total]
                    wk_part = wqkv[k_total : 2 * k_total]
                    wv_part = wqkv[2 * k_total :].reshape(nv, shd, H)[pidx].reshape(nv * shd, H)
                    wz_part = wz.reshape(nv, shd, H)[pidx].reshape(nv * shd, H)
                    wqkv_z = _pack_q4_gpu(
                        torch.cat((wq_part, wk_part, wv_part, wz_part), dim=0),
                        device, f"blk.{il}.attn_qkv_gate",
                    )
                    del wqkv, wz, wq_part, wk_part, wv_part, wz_part

                    wb = reader.linear_f32(f"{lp}in_proj_b", device)[pidx]
                    wa = reader.linear_f32(f"{lp}in_proj_a", device)[pidx]
                    ssm_beta_alpha = _persist(torch.cat((wb, wa), dim=0), device, torch.bfloat16)
                    del wb, wa

                    c1d = reader.tensor(f"{lp}conv1d.weight").squeeze(1).float()
                    c1d_v = c1d[2 * k_total :].reshape(nv, shd, cfg.ssm_conv_kernel)[pidx].reshape(nv * shd, cfg.ssm_conv_kernel)
                    ssm_conv1d = _persist(torch.cat((c1d[: 2 * k_total], c1d_v), dim=0), device, torch.float32)
                    del c1d, c1d_v

                    alog = reader.tensor(f"{lp}A_log").float()
                    ssm_a = _persist((-torch.exp(alog))[pidx], device, torch.float32)
                    ssm_dt_bias = _persist(reader.tensor(f"{lp}dt_bias").float()[pidx], device, torch.float32)
                    # linear_attn.norm is direct w (NO +1!)
                    ssm_norm = _persist(reader.tensor(f"{lp}norm.weight").float(), device, torch.float32)

                    wo = reader.linear_f32(f"{lp}out_proj", device)
                    wo_p = wo.reshape(H, nv, shd)[:, pidx, :].reshape(H, nv * shd).contiguous()
                    ssm_out = _pack_q4_gpu(wo_p, device, f"blk.{il}.ssm_out")
                    del wo, wo_p
                else:
                    sp = f"{p}self_attn."
                    wq = reader.linear_f32(f"{sp}q_proj", device)
                    wk = reader.linear_f32(f"{sp}k_proj", device)
                    wv = reader.linear_f32(f"{sp}v_proj", device)
                    wqkv_gate = _pack_q4_gpu(torch.cat((wq, wk, wv), dim=0), device, f"blk.{il}.attn_qkv_gate")
                    del wq, wk, wv
                    attn_q_norm = _persist(1.0 + reader.tensor(f"{sp}q_norm.weight").float(), device, torch.float32)
                    attn_k_norm = _persist(1.0 + reader.tensor(f"{sp}k_norm.weight").float(), device, torch.float32)
                    attn_out = _pack_q4_gpu(reader.linear_f32(f"{sp}o_proj", device), device, f"blk.{il}.attn_output")

                mp = f"{p}mlp."
                router_w = _persist(reader.tensor(f"{mp}gate.weight"), device, torch.bfloat16)
                sh_g = reader.linear_f32(f"{mp}shared_expert.gate_proj", device)
                sh_u = reader.linear_f32(f"{mp}shared_expert.up_proj", device)
                sh_gate_up = _pack_q4_gpu(torch.cat((sh_g, sh_u), dim=0), device, f"blk.{il}.ffn_gate_up_shexp")
                del sh_g, sh_u
                sh_down = _pack_q4_gpu(reader.linear_f32(f"{mp}shared_expert.down_proj", device), device, f"blk.{il}.ffn_down_shexp")
                sh_gate_inp = _persist(reader.tensor(f"{mp}shared_expert_gate.weight").reshape(H), device, torch.bfloat16)

                w13_q, w13_s, w13_outer, w2_q, w2_s, w2_outer = _stream_pack_moe_experts_safetensors(
                    reader, mp, cfg, qm, device,
                )

                layers.append(Qwen4LayerWeights(
                    index=il,
                    kind=kind,
                    quant_mode=qm,
                    hc_attn_norm=hc_attn_norm,
                    hc_attn_down_inject=hc_attn_down_inject,
                    hc_attn_up=hc_attn_up,
                    hc_ffn_norm=hc_ffn_norm,
                    hc_ffn_down_inject=hc_ffn_down_inject,
                    hc_ffn_up=hc_ffn_up,
                    ple_key=ple_key,
                    ple_value=ple_value,
                    ple_norm_key=ple_norm_key,
                    ple_norm_query=ple_norm_query,
                    ple_norm_conv=ple_norm_conv,
                    ple_conv1d=ple_conv1d,
                    wqkv_z=wqkv_z,
                    ssm_beta_alpha=ssm_beta_alpha,
                    ssm_conv1d=ssm_conv1d,
                    ssm_a=ssm_a,
                    ssm_dt_bias=ssm_dt_bias,
                    ssm_norm=ssm_norm,
                    ssm_out=ssm_out,
                    wqkv_gate=wqkv_gate,
                    attn_q_norm=attn_q_norm,
                    attn_k_norm=attn_k_norm,
                    attn_out=attn_out,
                    router_w=router_w,
                    w13_q=w13_q,
                    w13_s=w13_s,
                    w13_outer=w13_outer,
                    w2_q=w2_q,
                    w2_s=w2_s,
                    w2_outer=w2_outer,
                    sh_gate_up=sh_gate_up,
                    sh_down=sh_down,
                    sh_gate_inp=sh_gate_inp,
                ))
                torch.cuda.empty_cache()

            mtp: Qwen4MTPWeights | None = None
            if load_mtp and rank == 0 and mtp_source is not None and not is_safetensors_checkpoint(mtp_source):
                with GGUFStreamReader(mtp_source) as mreader:
                    p = f"blk.{cfg.layers}."
                    if f"{p}nextn.eh_proj.weight" in mreader.tensors:
                        eh_proj = _pack_q4_gpu(mreader.tensor_f32(f"{p}nextn.eh_proj.weight"), device, f"{p}nextn.eh_proj")
                        enorm = _persist(mreader.tensor_f32(f"{p}nextn.enorm.weight"), device, torch.bfloat16)
                        hnorm = _persist(mreader.tensor_f32(f"{p}nextn.hnorm.weight"), device, torch.bfloat16)
                        m_hc_head_norm = _persist(mreader.tensor_f32(f"{p}nextn.hc_head_norm.weight").reshape(cfg.hc_count, H), device, torch.bfloat16)
                        m_hc_head_down = _pack_q4_gpu(mreader.tensor_f32(f"{p}nextn.hc_head_down.weight"), device, f"{p}nextn.hc_head_down")
                        m_hc_head_up = _pack_q4_gpu(mreader.tensor_f32(f"{p}nextn.hc_head_up.weight"), device, f"{p}nextn.hc_head_up")
                        m_hc_attn_norm = _persist(mreader.tensor_f32(f"{p}hc_attn_norm.weight").reshape(cfg.hc_count, H), device, torch.bfloat16)
                        m_hc_attn_di = _pack_q4_gpu(mreader.tensor_f32(f"{p}hc_attn_down_inject.weight"), device, f"{p}hc_attn_down_inject")
                        m_hc_attn_up = _pack_q4_gpu(mreader.tensor_f32(f"{p}hc_attn_up.weight"), device, f"{p}hc_attn_up")
                        m_attn_q = _pack_q4_gpu(mreader.tensor_f32(f"{p}attn_q.weight"), device, f"{p}attn_q")
                        wk = mreader.tensor_f32(f"{p}attn_k.weight")
                        wv = mreader.tensor_f32(f"{p}attn_v.weight")
                        m_attn_kv = _pack_q4_gpu(torch.cat((wk, wv), dim=0), device, f"{p}attn_kv")
                        del wk, wv
                        m_attn_q_norm = _persist(mreader.tensor_f32(f"{p}attn_q_norm.weight"), device, torch.float32)
                        m_attn_k_norm = _persist(mreader.tensor_f32(f"{p}attn_k_norm.weight"), device, torch.float32)
                        m_attn_out = _pack_q4_gpu(mreader.tensor_f32(f"{p}attn_output.weight"), device, f"{p}attn_output")
                        m_hc_ffn_norm = _persist(mreader.tensor_f32(f"{p}hc_ffn_norm.weight").reshape(cfg.hc_count, H), device, torch.bfloat16)
                        m_hc_ffn_di = _pack_q4_gpu(mreader.tensor_f32(f"{p}hc_ffn_down_inject.weight"), device, f"{p}hc_ffn_down_inject")
                        m_hc_ffn_up = _pack_q4_gpu(mreader.tensor_f32(f"{p}hc_ffn_up.weight"), device, f"{p}hc_ffn_up")
                        m_router_w = _persist(mreader.tensor_f32(f"{p}ffn_gate_inp.weight"), device, torch.bfloat16)
                        sh_g = mreader.tensor_f32(f"{p}ffn_gate_shexp.weight")
                        sh_u = mreader.tensor_f32(f"{p}ffn_up_shexp.weight")
                        m_sh_gu = _pack_q4_gpu(torch.cat((sh_g, sh_u), dim=0), device, f"{p}ffn_gate_up_shexp")
                        del sh_g, sh_u
                        m_sh_down = _pack_q4_gpu(mreader.tensor_f32(f"{p}ffn_down_shexp.weight"), device, f"{p}ffn_down_shexp")
                        m_sh_gate_inp = _persist(mreader.tensor_f32(f"{p}ffn_gate_inp_shexp.weight"), device, torch.bfloat16)
                        mw13_q, mw13_s, mw13_o, mw2_q, mw2_s, mw2_o = _stream_pack_moe_experts(
                            mreader, p, cfg, mtp_quant_mode, device
                        )
                        mtp = Qwen4MTPWeights(
                            quant_mode=mtp_quant_mode,
                            eh_proj=eh_proj, enorm=enorm, hnorm=hnorm,
                            hc_head_norm=m_hc_head_norm, hc_head_down=m_hc_head_down, hc_head_up=m_hc_head_up,
                            hc_attn_norm=m_hc_attn_norm, hc_attn_down_inject=m_hc_attn_di, hc_attn_up=m_hc_attn_up,
                            attn_q=m_attn_q, attn_kv=m_attn_kv, attn_q_norm=m_attn_q_norm, attn_k_norm=m_attn_k_norm, attn_out=m_attn_out,
                            hc_ffn_norm=m_hc_ffn_norm, hc_ffn_down_inject=m_hc_ffn_di, hc_ffn_up=m_hc_ffn_up,
                            router_w=m_router_w,
                            w13_q=mw13_q, w13_s=mw13_s, w13_outer=mw13_o,
                            w2_q=mw2_q, w2_s=mw2_s, w2_outer=mw2_o,
                            sh_gate_up=m_sh_gu, sh_down=m_sh_down, sh_gate_inp=m_sh_gate_inp,
                        )
                        torch.cuda.empty_cache()
            elif load_mtp and rank == 0 and reader.has_tensor("mtp.fc_embedding.weight"):
                eh_proj = _pack_q4_gpu(
                    torch.cat((reader.tensor("mtp.fc_embedding.weight").float(),
                               reader.tensor("mtp.fc_hidden.weight").float()), dim=1),
                    device, "blk.40.nextn.eh_proj",
                )
                enorm = _persist(1.0 + reader.tensor("mtp.pre_fc_norm_embedding.weight").float(), device, torch.bfloat16)
                hnorm = _persist(1.0 + reader.tensor("mtp.pre_fc_norm_hidden.weight").float(), device, torch.bfloat16)
                m_hc_head_norm = _persist(
                    (1.0 + reader.tensor("mtp.hyper_connection_mixer.hc_norm.weight").float()).reshape(cfg.hc_count, H),
                    device, torch.bfloat16,
                )
                m_hc_head_down = _pack_q4_gpu(reader.tensor("mtp.hyper_connection_mixer.input_mix_weight_down.weight").float(), device, "blk.40.nextn.hc_head_down")
                m_hc_head_up = _pack_q4_gpu(reader.tensor("mtp.hyper_connection_mixer.input_mix_weight_up.weight").float(), device, "blk.40.nextn.hc_head_up")

                ml = "mtp.layers.0."
                m_hc_attn_norm = _persist((1.0 + reader.tensor(f"{ml}attn_hyper_connection.hc_norm.weight").float()).reshape(cfg.hc_count, H), device, torch.bfloat16)
                m_hc_attn_di = _pack_q4_gpu(
                    torch.cat((reader.tensor(f"{ml}attn_hyper_connection.input_mix_weight_down.weight").float(),
                               reader.tensor(f"{ml}attn_hyper_connection.block_inject_weight.weight").float()), dim=0),
                    device, "blk.40.hc_attn_down_inject",
                )
                m_hc_attn_up = _pack_q4_gpu(reader.tensor(f"{ml}attn_hyper_connection.input_mix_weight_up.weight").float(), device, "blk.40.hc_attn_up")

                m_attn_q = _pack_q4_gpu(reader.linear_f32(f"{ml}self_attn.q_proj", device), device, "blk.40.attn_q")
                wk = reader.linear_f32(f"{ml}self_attn.k_proj", device)
                wv = reader.linear_f32(f"{ml}self_attn.v_proj", device)
                m_attn_kv = _pack_q4_gpu(torch.cat((wk, wv), dim=0), device, "blk.40.attn_kv")
                del wk, wv
                m_attn_q_norm = _persist(1.0 + reader.tensor(f"{ml}self_attn.q_norm.weight").float(), device, torch.float32)
                m_attn_k_norm = _persist(1.0 + reader.tensor(f"{ml}self_attn.k_norm.weight").float(), device, torch.float32)
                m_attn_out = _pack_q4_gpu(reader.linear_f32(f"{ml}self_attn.o_proj", device), device, "blk.40.attn_output")

                m_hc_ffn_norm = _persist((1.0 + reader.tensor(f"{ml}mlp_hyper_connection.hc_norm.weight").float()).reshape(cfg.hc_count, H), device, torch.bfloat16)
                m_hc_ffn_di = _pack_q4_gpu(
                    torch.cat((reader.tensor(f"{ml}mlp_hyper_connection.input_mix_weight_down.weight").float(),
                               reader.tensor(f"{ml}mlp_hyper_connection.block_inject_weight.weight").float()), dim=0),
                    device, "blk.40.hc_ffn_down_inject",
                )
                m_hc_ffn_up = _pack_q4_gpu(reader.tensor(f"{ml}mlp_hyper_connection.input_mix_weight_up.weight").float(), device, "blk.40.hc_ffn_up")

                m_router_w = _persist(reader.tensor(f"{ml}mlp.gate.weight"), device, torch.bfloat16)
                sh_g = reader.linear_f32(f"{ml}mlp.shared_expert.gate_proj", device)
                sh_u = reader.linear_f32(f"{ml}mlp.shared_expert.up_proj", device)
                m_sh_gu = _pack_q4_gpu(torch.cat((sh_g, sh_u), dim=0), device, "blk.40.ffn_gate_up_shexp")
                del sh_g, sh_u
                m_sh_down = _pack_q4_gpu(reader.linear_f32(f"{ml}mlp.shared_expert.down_proj", device), device, "blk.40.ffn_down_shexp")
                m_sh_gate_inp = _persist(reader.tensor(f"{ml}mlp.shared_expert_gate.weight").reshape(H), device, torch.bfloat16)

                mw13_q, mw13_s, mw13_o, mw2_q, mw2_s, mw2_o = _stream_pack_moe_experts_safetensors(
                    reader, f"{ml}mlp.", cfg, mtp_quant_mode, device,
                )
                mtp = Qwen4MTPWeights(
                    quant_mode=mtp_quant_mode,
                    eh_proj=eh_proj,
                    enorm=enorm,
                    hnorm=hnorm,
                    hc_head_norm=m_hc_head_norm,
                    hc_head_down=m_hc_head_down,
                    hc_head_up=m_hc_head_up,
                    hc_attn_norm=m_hc_attn_norm,
                    hc_attn_down_inject=m_hc_attn_di,
                    hc_attn_up=m_hc_attn_up,
                    attn_q=m_attn_q,
                    attn_kv=m_attn_kv,
                    attn_q_norm=m_attn_q_norm,
                    attn_k_norm=m_attn_k_norm,
                    attn_out=m_attn_out,
                    hc_ffn_norm=m_hc_ffn_norm,
                    hc_ffn_down_inject=m_hc_ffn_di,
                    hc_ffn_up=m_hc_ffn_up,
                    router_w=m_router_w,
                    w13_q=mw13_q,
                    w13_s=mw13_s,
                    w13_outer=mw13_o,
                    w2_q=mw2_q,
                    w2_s=mw2_s,
                    w2_outer=mw2_o,
                    sh_gate_up=m_sh_gu,
                    sh_down=m_sh_down,
                    sh_gate_inp=m_sh_gate_inp,
                )
                torch.cuda.empty_cache()

        vision = None
        if load_vision and cfg.vision is not None:
            from .vision import load_qwen4_vision_weights
            with SafetensorsStreamReader(snapshot) as vreader:
                vision = load_qwen4_vision_weights(
                    vreader, cfg.vision, rank=rank, world_size=world_size, device=device,
                )
            torch.cuda.empty_cache()

        dflash = None
        if dflash_dir is not None and rank == 0:
            from .dflash2 import load_qwen4_dflash2_weights
            dflash = load_qwen4_dflash2_weights(dflash_dir, device)
            torch.cuda.empty_cache()

        return cls(
            config=cfg,
            rank=rank,
            world_size=world_size,
            embed=embed,
            hc_head_norm=hc_head_norm,
            hc_head_down=hc_head_down,
            hc_head_up=hc_head_up,
            lm_head=lm_head,
            mtp=mtp,
            layers=tuple(layers),
            head_on_rank0=head_on_rank0,
            dflash=dflash,
            vision=vision,
        )

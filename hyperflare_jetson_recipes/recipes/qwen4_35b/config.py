# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration and PP rank partitioning for Qwen4-35B-A3B on Jetson SM87."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import torch

PAGE_TOKENS = 128


@dataclass(frozen=True)
class Qwen4Config:
    name: str
    architecture: str
    hidden: int
    layers: int
    nextn_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rope_dim: int
    rope_theta: float
    rotary_sections: tuple[int, int, int]
    rms_norm_eps: float
    vocab_size: int
    context_length: int
    # Hyper-Connections
    hc_count: int
    hc_low_rank: int
    # MoE
    num_experts: int
    experts_per_token: int
    expert_intermediate: int
    shared_intermediate: int
    # Gated DeltaNet
    ssm_conv_kernel: int
    ssm_head_dim: int
    ssm_num_k_heads: int
    ssm_num_v_heads: int
    ssm_inner_size: int
    # Per-layer types ("linear_attention" or "full_attention")
    layer_types: tuple[str, ...]
    # QSA indexer
    indexer_heads: int
    indexer_head_dim: int
    indexer_top_k: int
    indexer_compress_ratio: int
    # PLE / Engram (Layer 1)
    ple_layers: tuple[int, ...]
    ple_ngram_size: int
    ple_heads_per_ngram: int
    ple_head_dim: int
    ple_conv_kernel: int
    ple_eos_token_id: int
    ple_multipliers: tuple[int, ...]
    ple_head_offsets: tuple[int, ...]
    ple_head_vocab_sizes: tuple[int, ...]
    # Tokenizer / stop
    eos_token_id: int

    @property
    def gdn_conv_channels(self) -> int:
        return 2 * self.ssm_head_dim * self.ssm_num_k_heads + self.ssm_head_dim * self.ssm_num_v_heads

    @property
    def ple_num_heads(self) -> int:
        return (self.ple_ngram_size - 1) * self.ple_heads_per_ngram if self.ple_layers else 0

    @property
    def ple_hist_len(self) -> int:
        return (self.ple_conv_kernel - 1) * self.ple_ngram_size if self.ple_layers else 0


def owned_layers(rank: int, world_size: int, num_layers: int = 40, *, mtp: bool = False) -> tuple[int, ...]:
    """Balanced contiguous PP stage split accounting for embed + lm_head (+ optional blk.40 MTP) on Rank 0.

    - PP=2 (40L, no MTP): R0 0..18 (19L), R1 19..39 (21L).
    - PP=2 (40L, MTP):    R0 0..17 (18L + blk.40), R1 18..39 (22L).
    - PP=3 (40L, no MTP): R0 0..11 (12L), R1 12..25 (14L), R2 26..39 (14L).
    - PP=3 (40L, MTP):    R0 0..10 (11L + blk.40), R1 11..24 (14L), R2 25..39 (15L).
    """
    if world_size == 1:
        return tuple(range(num_layers))
    if world_size == 2:
        split = max(1, (num_layers // 2) - (2 if mtp else 1))
        return tuple(range(0, split)) if rank == 0 else tuple(range(split, num_layers))
    if world_size == 3:
        if num_layers == 40:
            splits = ((0, 11), (11, 25), (25, 40)) if mtp else ((0, 12), (12, 26), (26, 40))
        else:
            s0 = max(1, num_layers // 3 - (2 if mtp else 1))
            rem = num_layers - s0
            s1 = s0 + rem // 2
            splits = ((0, s0), (s0, s1), (s1, num_layers))
        lo, hi = splits[rank]
        return tuple(range(lo, hi))
    raise ValueError(f"qwen4_35b supports world_size in (1, 2, 3), got {world_size}")


def rotary_axes(sections: tuple[int, int, int], half: int) -> torch.Tensor:
    out = []
    for axis, count in enumerate(sections):
        out.extend([axis] * count)
    if len(out) < half:
        out.extend([0] * (half - len(out)))
    return torch.tensor(out[:half], dtype=torch.int64)


def _read_gguf_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _read_gguf_val(f, t: int):
    if t == 0:
        return struct.unpack("<B", f.read(1))[0]
    if t == 1:
        return struct.unpack("<b", f.read(1))[0]
    if t == 2:
        return struct.unpack("<H", f.read(2))[0]
    if t == 3:
        return struct.unpack("<h", f.read(2))[0]
    if t == 4:
        return struct.unpack("<I", f.read(4))[0]
    if t == 5:
        return struct.unpack("<i", f.read(4))[0]
    if t == 6:
        return struct.unpack("<f", f.read(4))[0]
    if t == 7:
        return struct.unpack("<?", f.read(1))[0]
    if t == 8:
        return _read_gguf_str(f)
    if t == 9:
        et, ln = struct.unpack("<IQ", f.read(12))
        if et in (0, 1, 7):
            raw = f.read(ln)
            return list(struct.unpack(f"<{ln}{'B' if et == 0 else ('b' if et == 1 else '?')}", raw))
        if et in (4, 5, 6):
            raw = f.read(4 * ln)
            return list(struct.unpack(f"<{ln}{'I' if et == 4 else ('i' if et == 5 else 'f')}", raw))
        if et in (10, 11, 12):
            raw = f.read(8 * ln)
            return list(struct.unpack(f"<{ln}{'Q' if et == 10 else ('q' if et == 11 else 'd')}", raw))
        return [_read_gguf_val(f, et) for _ in range(ln)]
    if t == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if t == 11:
        return struct.unpack("<q", f.read(8))[0]
    if t == 12:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unsupported GGUF metadata type {t}")


def find_main_gguf(snapshot: Path) -> Path:
    from ignition.preparation.checkpoint_source import source_for

    snapshot = Path(snapshot).resolve()
    source = source_for(snapshot)
    if source is not None:
        cands = sorted(
            fn for fn in source.files
            if fn.endswith(".gguf") and "dflash" not in fn.lower() and "engram" not in fn.lower()
        )
        if not cands:
            raise FileNotFoundError(f"No Qwen4 main GGUF in remote source {snapshot} ({list(source.files)[:10]})")
        return snapshot / cands[0]
    if snapshot.is_file() and snapshot.suffix == ".gguf":
        return snapshot
    cands = sorted(p for p in snapshot.glob("*.gguf") if "dflash" not in p.name.lower() and "engram" not in p.name.lower())
    if not cands:
        raise FileNotFoundError(f"No Qwen4 main GGUF found in {snapshot}")
    return cands[0]


class _SourceBufferedReader:
    """Tiny sequential reader backed by Ignition SourceClient (or local file) for GGUF header parsing."""

    def __init__(self, path: Path, source):
        self.path = path
        self.source = source
        self.rel = source.name(path) if source is not None else None
        self.f = open(path, "rb") if source is None else None
        self.pos = 0
        self.buf = b""
        self.buf_off = 0

    def close(self) -> None:
        if self.f is not None:
            self.f.close()
            self.f = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def tell(self) -> int:
        return self.pos if self.source is not None else self.f.tell()

    def read(self, n: int) -> bytes:
        if self.source is None:
            return self.f.read(n)
        out = bytearray()
        while len(out) < n:
            if self.buf_off >= len(self.buf):
                chunk_len = max(4 << 20, n - len(out))
                self.buf = self.source.read(self.rel, self.pos, chunk_len)
                self.buf_off = 0
                if not self.buf:
                    break
            take = min(n - len(out), len(self.buf) - self.buf_off)
            out.extend(self.buf[self.buf_off : self.buf_off + take])
            self.buf_off += take
            self.pos += take
        return bytes(out)


def load_config(snapshot: Path) -> Qwen4Config:
    from ignition.preparation.checkpoint_source import source_for

    snapshot = Path(snapshot).resolve()
    source = source_for(snapshot)
    gguf_path = find_main_gguf(snapshot)
    meta = {}
    with _SourceBufferedReader(gguf_path, source) as f:
        magic, _ver, _nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF", f"Not a GGUF file: {gguf_path}"
        for _ in range(nkv):
            k = _read_gguf_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if k.startswith("tokenizer.ggml.") and k not in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.tokens"):
                _read_gguf_val(f, vt)
                continue
            v = _read_gguf_val(f, vt)
            if k == "tokenizer.ggml.tokens":
                meta["vocab_size"] = len(v)
            else:
                meta[k] = v

    arch = str(meta.get("general.architecture", "qwen4exp"))
    p = f"{arch}."
    nextn = int(meta.get(f"{p}nextn_predict_layers", 0))
    total_blocks = int(meta[f"{p}block_count"])
    trunk_layers = total_blocks - nextn

    recr = meta.get(f"{p}attention.recurrent_layers")
    if recr is not None:
        layer_types = tuple("linear_attention" if bool(recr[i]) else "full_attention" for i in range(trunk_layers))
    else:
        interval = int(meta.get(f"{p}full_attention_interval", 4))
        layer_types = tuple("full_attention" if ((i + 1) % interval == 0) else "linear_attention" for i in range(trunk_layers))

    rope_sec = tuple(int(x) for x in meta.get(f"{p}rope.dimension_sections", [11, 11, 10])[:3])
    ratios = meta.get(f"{p}attention.compress_ratios", [0] * trunk_layers)
    comp_ratio = next((int(r) for r in ratios if int(r) > 0), 4)

    ple_layers = tuple(int(x) for x in meta.get(f"{p}ple.layers", []))
    return Qwen4Config(
        name=str(meta.get("general.name", "Qwen4-35B-A3B")),
        architecture=arch,
        hidden=int(meta[f"{p}embedding_length"]),
        layers=trunk_layers,
        nextn_layers=nextn,
        num_heads=int(meta[f"{p}attention.head_count"]),
        num_kv_heads=int(meta[f"{p}attention.head_count_kv"]),
        head_dim=int(meta[f"{p}attention.key_length"]),
        rope_dim=int(meta.get(f"{p}rope.dimension_count", 64)),
        rope_theta=float(meta.get(f"{p}rope.freq_base", 10_000_000.0)),
        rotary_sections=rope_sec,
        rms_norm_eps=float(meta.get(f"{p}attention.layer_norm_rms_epsilon", 1e-6)),
        vocab_size=int(meta.get("vocab_size", 248320)),
        context_length=int(meta.get(f"{p}context_length", 131072)),
        hc_count=int(meta.get(f"{p}hyper_connection.count", 4)),
        hc_low_rank=int(meta.get(f"{p}hyper_connection.low_rank", 256)),
        num_experts=int(meta[f"{p}expert_count"]),
        experts_per_token=int(meta[f"{p}expert_used_count"]),
        expert_intermediate=int(meta[f"{p}expert_feed_forward_length"]),
        shared_intermediate=int(meta.get(f"{p}expert_shared_feed_forward_length", 512)),
        ssm_conv_kernel=int(meta[f"{p}ssm.conv_kernel"]),
        ssm_head_dim=int(meta[f"{p}ssm.state_size"]),
        ssm_num_k_heads=int(meta[f"{p}ssm.group_count"]),
        ssm_num_v_heads=int(meta[f"{p}ssm.time_step_rank"]),
        ssm_inner_size=int(meta[f"{p}ssm.inner_size"]),
        layer_types=layer_types,
        indexer_heads=int(meta.get(f"{p}attention.indexer.head_count", 4)),
        indexer_head_dim=int(meta.get(f"{p}attention.indexer.key_length", 128)),
        indexer_top_k=int(meta.get(f"{p}attention.indexer.top_k", 2048)),
        indexer_compress_ratio=comp_ratio,
        ple_layers=ple_layers,
        ple_ngram_size=int(meta.get(f"{p}ple.ngram_size", 3)),
        ple_heads_per_ngram=int(meta.get(f"{p}ple.heads_per_ngram", 8)),
        ple_head_dim=int(meta.get(f"{p}embedding_length_per_layer_input", 128)),
        ple_conv_kernel=int(meta.get(f"{p}ple.conv_kernel", 4)),
        ple_eos_token_id=int(meta.get(f"{p}ple.eos_token_id", 248044)),
        ple_multipliers=tuple(int(x) for x in meta.get(f"{p}ple.layer_multipliers", [])),
        ple_head_offsets=tuple(int(x) for x in meta.get(f"{p}ple.head_offsets", [])),
        ple_head_vocab_sizes=tuple(int(x) for x in meta.get(f"{p}ple.head_vocab_sizes", [])),
        eos_token_id=int(meta.get("tokenizer.ggml.eos_token_id", 248044)),
    )

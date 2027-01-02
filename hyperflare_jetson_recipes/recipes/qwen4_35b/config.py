# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration and PP rank partitioning for Qwen4-35B-A3B on Jetson SM87."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import struct
import torch

PAGE_TOKENS = 128


@dataclass(frozen=True)
class Qwen4VisionConfig:
    depth: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    head_dim: int
    patch_size: int
    spatial_merge_size: int
    temporal_patch_size: int
    in_channels: int
    num_position_embeddings: int
    out_hidden_size: int
    image_token_id: int
    video_token_id: int
    eps: float = 1e-6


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
    vision: Qwen4VisionConfig | None = None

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
            splits = ((0, 12), (12, 26), (26, 40))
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


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _next_primes(start: int, count: int) -> tuple[int, ...]:
    out: list[int] = []
    cand = max(2, int(start))
    if cand % 2 == 0 and cand > 2:
        cand += 1
    while len(out) < count:
        if _is_prime(cand):
            out.append(cand)
        cand += 2 if cand > 2 else 1
    return tuple(out)


def is_safetensors_checkpoint(snapshot: Path) -> bool:
    from ignition.preparation.checkpoint_source import source_for

    snapshot = Path(snapshot).resolve()
    source = source_for(snapshot)
    if source is not None:
        files = set(source.files)
        return ("config.json" in files) and ("model.safetensors.index.json" in files)
    return snapshot.is_dir() and (snapshot / "config.json").is_file() and (snapshot / "model.safetensors.index.json").is_file()


def _read_snapshot_bytes(snapshot: Path, rel: str, source) -> bytes:
    if source is not None:
        size = int(source.files[rel]["bytes"])
        out = bytearray()
        pos = 0
        while pos < size:
            step = min(4 << 20, size - pos)
            out.extend(source.read(rel, pos, step))
            pos += step
        return bytes(out)
    return (snapshot / rel).read_bytes()


def _read_st_tensor_small(snapshot: Path, rel_shard: str, tensor_name: str, source) -> torch.Tensor:
    path = snapshot / rel_shard
    if source is not None:
        rel = source.name(path)
        hlen = struct.unpack("<Q", source.read(rel, 0, 8))[0]
        hdr_bytes = bytearray()
        pos = 0
        while pos < hlen:
            step = min(4 << 20, hlen - pos)
            hdr_bytes.extend(source.read(rel, 8 + pos, step))
            pos += step
        hdr = json.loads(hdr_bytes.decode("utf-8"))
        meta = hdr[tensor_name]
        o0, o1 = meta["data_offsets"]
        raw = bytes(source.read(rel, 8 + hlen + o0, o1 - o0))
    else:
        with open(path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            meta = hdr[tensor_name]
            o0, o1 = meta["data_offsets"]
            f.seek(8 + hlen + o0)
            raw = f.read(o1 - o0)
    dt_map = {"I64": torch.int64, "I32": torch.int32, "F32": torch.float32, "BF16": torch.bfloat16}
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(dt_map[meta["dtype"]]).reshape(meta["shape"]).clone()


def _load_safetensors_config(snapshot: Path, source) -> Qwen4Config:
    raw_cfg = json.loads(_read_snapshot_bytes(snapshot, "config.json", source).decode("utf-8"))
    tc = raw_cfg.get("text_config", raw_cfg)
    idx = json.loads(_read_snapshot_bytes(snapshot, "model.safetensors.index.json", source).decode("utf-8"))
    wm = idx["weight_map"]

    eos_token_id = 248046
    try:
        gen_cfg = json.loads(_read_snapshot_bytes(snapshot, "generation_config.json", source).decode("utf-8"))
        e = gen_cfg.get("eos_token_id")
        if isinstance(e, list) and e:
            eos_token_id = int(e[0])
        elif isinstance(e, int):
            eos_token_id = int(e)
    except Exception:
        pass

    hidden = int(tc["hidden_size"])
    num_layers = int(tc["num_hidden_layers"])
    layer_types = tuple(str(x) for x in tc["layer_types"])
    rope_p = tc.get("rope_parameters", {})
    head_dim = int(tc["head_dim"])
    partial = float(rope_p.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))
    rope_dim = int(round(head_dim * partial))
    rope_theta = float(rope_p.get("rope_theta", tc.get("rope_theta", 10_000_000.0)))
    rope_sec = tuple(int(x) for x in rope_p.get("mrope_section", [11, 11, 10])[:3])

    ple_raw = tc.get("ple_layer_ids", [])
    # HF config uses 1-based ple_layer_ids (e.g. [2] -> model.language_model.layers.1.ple.*)
    ple_layers = tuple(
        (int(x) - 1) if f"model.language_model.layers.{int(x) - 1}.ple.key_proj.weight" in wm else int(x)
        for x in ple_raw
    )
    ple_ngram_size = int(tc.get("ngram_size", 3))
    ple_heads_per_ngram = int(tc.get("heads_per_ngram", 8))
    ple_num_heads = (ple_ngram_size - 1) * ple_heads_per_ngram if ple_layers else 0
    ple_vocab_sizes: tuple[int, ...] = ()
    ple_offsets: tuple[int, ...] = ()
    ple_multipliers: tuple[int, ...] = ()
    if ple_layers:
        ple_vocab_sizes = _next_primes(int(tc.get("ngram_vocab_size_base", 10_000_000)), ple_num_heads)
        offs = []
        acc = 0
        for sz in ple_vocab_sizes:
            offs.append(acc)
            acc += sz
        ple_offsets = tuple(offs)
        mul_key = f"model.language_model.layers.{ple_layers[0]}.ple.ple_embedding.layer_multipliers"
        if mul_key in wm:
            ple_multipliers = tuple(int(x) for x in _read_st_tensor_small(snapshot, wm[mul_key], mul_key, source).tolist())

    ssm_k_heads = int(tc["linear_num_key_heads"])
    ssm_v_heads = int(tc["linear_num_value_heads"])
    ssm_hdim = int(tc["linear_key_head_dim"])

    return Qwen4Config(
        name="Qwen4-35B-A3B",
        architecture=str((raw_cfg.get("architectures") or ["Qwen4MoeForConditionalGeneration"])[0]),
        hidden=hidden,
        layers=num_layers,
        nextn_layers=int(tc.get("mtp_num_hidden_layers", 0)),
        num_heads=int(tc["num_attention_heads"]),
        num_kv_heads=int(tc["num_key_value_heads"]),
        head_dim=head_dim,
        rope_dim=rope_dim,
        rope_theta=rope_theta,
        rotary_sections=rope_sec,
        rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
        vocab_size=int(tc["vocab_size"]),
        context_length=min(int(tc.get("max_position_embeddings", 131072)), 131072),
        hc_count=int(tc.get("hc_count", 4)),
        hc_low_rank=int(tc.get("hc_lowrank", 256)),
        num_experts=int(tc["num_experts"]),
        experts_per_token=int(tc["num_experts_per_tok"]),
        expert_intermediate=int(tc["moe_intermediate_size"]),
        shared_intermediate=int(tc.get("shared_expert_intermediate_size", 512)),
        ssm_conv_kernel=int(tc.get("linear_conv_kernel_dim", 4)),
        ssm_head_dim=ssm_hdim,
        ssm_num_k_heads=ssm_k_heads,
        ssm_num_v_heads=ssm_v_heads,
        ssm_inner_size=ssm_v_heads * ssm_hdim,
        layer_types=layer_types,
        indexer_heads=int(tc.get("indexer_n_heads", 4)),
        indexer_head_dim=int(tc.get("indexer_head_dim", 128)),
        indexer_top_k=int(tc.get("indexer_budget", 2048)),
        indexer_compress_ratio=int(tc.get("indexer_compress_ratio", 4)),
        ple_layers=ple_layers,
        ple_ngram_size=ple_ngram_size,
        ple_heads_per_ngram=ple_heads_per_ngram,
        ple_head_dim=int(tc.get("ple_embed_dim", 2048)) // max(1, ple_num_heads) if ple_num_heads else 128,
        ple_conv_kernel=int(tc.get("ple_conv_kernel_size", 4)),
        ple_eos_token_id=int(tc.get("eos_token_id", 248044)),
        ple_multipliers=ple_multipliers,
        ple_head_offsets=ple_offsets,
        ple_head_vocab_sizes=ple_vocab_sizes,
        eos_token_id=eos_token_id,
        vision=(
            Qwen4VisionConfig(
                depth=int(vc["depth"]),
                hidden_size=int(vc["hidden_size"]),
                intermediate_size=int(vc["intermediate_size"]),
                num_heads=int(vc["num_heads"]),
                head_dim=int(vc["hidden_size"]) // int(vc["num_heads"]),
                patch_size=int(vc.get("patch_size", 16)),
                spatial_merge_size=int(vc.get("spatial_merge_size", 2)),
                temporal_patch_size=int(vc.get("temporal_patch_size", 2)),
                in_channels=int(vc.get("in_channels", 3)),
                num_position_embeddings=int(vc.get("num_position_embeddings", 2304)),
                out_hidden_size=int(vc.get("out_hidden_size", hidden)),
                image_token_id=int(raw_cfg.get("image_token_id", 248056)),
                video_token_id=int(raw_cfg.get("video_token_id", 248057)),
                eps=1e-6,
            )
            if (isinstance((vc := raw_cfg.get("vision_config")), dict) and "model.visual.patch_embed.proj.weight" in wm)
            else None
        ),
    )


def load_config(snapshot: Path) -> Qwen4Config:
    from ignition.preparation.checkpoint_source import source_for

    snapshot = Path(snapshot).resolve()
    source = source_for(snapshot)
    if is_safetensors_checkpoint(snapshot):
        return _load_safetensors_config(snapshot, source)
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

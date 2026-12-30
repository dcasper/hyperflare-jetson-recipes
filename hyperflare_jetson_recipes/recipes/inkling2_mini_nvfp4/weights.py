# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-rank non-mmap pread & remote-range weight loader for Inkling-2-Mini NVFP4 PP=2 / PP=3."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import struct
import torch

from ignition.preparation.checkpoint_source import source_for, tensor_dtype
from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container

from hyperflare_jetson_recipes.components.nvfp4_moe import (
    mxfp8_to_nvfp4_expert,
    nvfp4_to_q2_b16,
    nvfp4_to_q3_b16,
)
from hyperflare_jetson_recipes.recipes.inkling2_mini.config import (
    DraftConfig,
    Inkling2MiniConfig,
    LoopConfig,
)
from hyperflare_jetson_recipes.recipes.inkling2_mini.weights import (
    CONTROLLER_STREAMS,
    DSparkWeights,
    GateControllerWeights,
    LayerControllers,
    Q4Weight,
    _load_dspark,
    _pack_q4_chunked,
    _pack_q4_gpu,
)


def _persist(tensor: torch.Tensor, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
    t = tensor if dtype is None else tensor.to(dtype)
    return persistent_copy(t.to(device=device).contiguous())


def owned_physical_layers(rank: int, world_size: int) -> tuple[int, ...]:
    """Balanced physical layer assignment for PP=2 and triple-1GbE PP=3 (100% lossless NVFP4 48/48 visits!).

    - PP=2 (2 hops): Rank 0 owns prelude (0..5) + postlude (18..23); Rank 1 owns looped core (6..17).
    - PP=3 (8/7/9 ring-balanced, <=4.96 GiB/rank -> ~131K live KV & 3-stage ring pipelined prefill!):
        Rank 0 owns 0..7   (6 prelude + 2 core + embed/lm_head/DSpark ~= 4.96 GiB, 12 visits);
        Rank 1 owns 8..14  (7 core ~= 3.82 GiB, 21 visits);
        Rank 2 owns 15..23 (3 core + 6 postlude ~= 4.92 GiB, 15 visits).
    """
    if world_size == 2:
        return (0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23) if rank == 0 else tuple(range(6, 18))
    if world_size == 3:
        if rank == 0:
            return tuple(range(0, 8))
        if rank == 1:
            return tuple(range(8, 15))
        return tuple(range(15, 24))
    raise ValueError(f"inkling2_mini_nvfp4 supports world_size in (2, 3), got {world_size}")


def postlude_rank(world_size: int) -> int:
    return 0 if world_size == 2 else 2


def load_config(snapshot: Path) -> Inkling2MiniConfig:
    """Load Inkling2MiniConfig, detecting mtp.safetensors across both local and remote sources."""
    snapshot = Path(snapshot).resolve()
    raw = json.loads((snapshot / "config.json").read_text())
    t = raw["text_config"]
    lc = t["loop_config"]
    source = source_for(snapshot)
    has_mtp = (
        ("mtp.safetensors" in source.files)
        if source is not None
        else (snapshot / "mtp.safetensors").is_file()
    )
    num_visits = (
        int(lc["core_start"])
        + int(lc["num_passes"]) * (int(lc["core_end"]) - int(lc["core_start"]))
        + (int(t["num_hidden_layers"]) - int(lc["core_end"]))
    )
    return Inkling2MiniConfig(
        name="Inkling-2-Mini-NVFP4",
        architecture=raw["architectures"][0],
        hidden=int(t["hidden_size"]),
        intermediate=int(t["intermediate_size"]),
        layers=int(t["num_hidden_layers"]),
        num_heads=int(t["num_attention_heads"]),
        num_kv_heads=int(t["num_key_value_heads"]),
        head_dim=int(t["head_dim"]),
        d_rel=int(t["d_rel"]),
        rel_extent=int(t["rel_extent"]),
        sliding_window=int(t["sliding_window_size"]),
        local_layers=frozenset(int(i) for i in t["local_layer_ids"]),
        num_experts=int(t["n_routed_experts"]),
        experts_per_token=int(t["num_experts_per_tok"]),
        route_scale=float(t["route_scale"]),
        mlp_gate_softcap=float(t["mlp_gate_softcap"]),
        mlp_up_softcap=float(t["mlp_up_softcap"]),
        final_logit_softcapping=float(t["final_logit_softcapping"]),
        qk_l2_clip_threshold=float(t["qk_l2_clip_threshold"]),
        rel_l2_clip_threshold=float(t["rel_l2_clip_threshold"]),
        log_scaling_alpha=float(t["log_scaling_alpha"]),
        log_scaling_n_floor=float(t["log_scaling_n_floor"]),
        residual_block=int(t["n_layers_per_attn_res_block"]),
        sconv_kernel_size=int(t["sconv_kernel_size"]),
        rms_norm_eps=float(t["rms_norm_eps"]),
        vocab_size=int(t["vocab_size"]),
        valid_vocabulary=int(t["unpadded_vocab_size"]),
        eos_token_id=int(raw["eos_token_id"]),
        context_length=int(t.get("model_max_length", 262144)),
        loop=LoopConfig(
            core_start=int(lc["core_start"]),
            core_end=int(lc["core_end"]),
            num_passes=int(lc["num_passes"]),
            gate_rank=int(lc["gate_rank"]),
        ),
        expert_rotation="none",
        draft=(
            DraftConfig.from_dict(raw["mtp_config"], num_visits)
            if raw.get("mtp_config") is not None and has_mtp
            else None
        ),
        vision=None,
    )


class SafetensorsStreamReader:
    """Non-mmap safetensors reader supporting both local os.pread (+ DONTNEED) and Ignition SourceClient."""

    CHUNK_BYTES = 4 << 20  # 4 MiB (matches checkpoint_source.BLOCK_BYTES)

    def __init__(self, snapshot: Path, filename: str):
        self.snapshot = Path(snapshot).resolve()
        self.filename = filename
        self.path = self.snapshot / filename
        self.source = source_for(self.snapshot)
        self.fd: int | None = None
        if self.source is None:
            self.fd = os.open(str(self.path), os.O_RDONLY)
        hdr_len = struct.unpack("<Q", self._read_exact(0, 8))[0]
        self.header: dict[str, dict] = json.loads(self._read_exact(8, hdr_len))
        self.data_off = 8 + hdr_len

    def close(self) -> None:
        if self.fd is not None:
            try:
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
            os.close(self.fd)
            self.fd = None

    def __enter__(self) -> SafetensorsStreamReader:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _read_exact(self, offset: int, nbytes: int) -> bytes:
        if self.source is not None:
            rel = self.source.name(self.path)
            if nbytes <= self.CHUNK_BYTES:
                return self.source.read(rel, offset, nbytes)
            out = bytearray(nbytes)
            pos = 0
            while pos < nbytes:
                step = min(self.CHUNK_BYTES, nbytes - pos)
                out[pos : pos + step] = self.source.read(rel, offset + pos, step)
                pos += step
            return bytes(out)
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
        return bytes(out)

    def _drop_range(self, offset: int, nbytes: int) -> None:
        if self.fd is not None and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(self.fd, offset, nbytes, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass

    def dtype_of(self, name: str) -> str:
        return str(self.header[name]["dtype"])

    def shape_of(self, name: str) -> tuple[int, ...]:
        return tuple(int(x) for x in self.header[name]["shape"])

    def get_tensor(self, name: str, *, view_dtype: torch.dtype | None = None) -> torch.Tensor:
        info = self.header[name]
        s, e = info["data_offsets"]
        nbytes = e - s
        raw = bytearray(self._read_exact(self.data_off + s, nbytes))
        self._drop_range(self.data_off + s, nbytes)
        dt = view_dtype if view_dtype is not None else tensor_dtype(info["dtype"])
        return torch.frombuffer(raw, dtype=dt).reshape(info["shape"])

    def stream_into_persistent_u8(self, name: str, device: torch.device) -> torch.Tensor:
        """Stream a large uint8/fp8 tensor directly into persistent GPU memory in 4 MiB chunks (zero RAM spike!)."""
        info = self.header[name]
        s, e = info["data_offsets"]
        nbytes = e - s
        shape = tuple(int(x) for x in info["shape"])
        dst = persistent_empty(shape, torch.uint8, device)
        flat = dst.view(-1)
        pos = 0
        while pos < nbytes:
            step = min(self.CHUNK_BYTES, nbytes - pos)
            chunk = bytearray(self._read_exact(self.data_off + s + pos, step))
            flat[pos : pos + step].copy_(torch.frombuffer(chunk, dtype=torch.uint8), non_blocking=False)
            pos += step
        self._drop_range(self.data_off + s, nbytes)
        return dst

    def stream_expert_slice_u8(self, name: str, expert_idx: int) -> torch.Tensor:
        """Read a single expert [N, K_bytes] from an [E, N, K_bytes] tensor on CPU."""
        info = self.header[name]
        s, e = info["data_offsets"]
        shape = info["shape"]
        E = int(shape[0])
        per_e = (e - s) // E
        off = self.data_off + s + expert_idx * per_e
        raw = bytearray(self._read_exact(off, per_e))
        self._drop_range(off, per_e)
        return torch.frombuffer(raw, dtype=torch.uint8).reshape(shape[1:])


@weight_container((
    "attn_query", "mlp_query", "input_norms", "mlp_norm",
    "wq_gate", "wk_dv", "wv_dv", "wo_ud",
    "wr_sink", "q_l2_clip", "rel_l2_clip", "rpb_rows",
    "k_sconv_static", "v_sconv_static", "k_sconv_proj", "v_sconv_proj",
    "attn_sconv", "mlp_sconv",
    "router_w", "router_bias",
    "w13_q", "w13_s", "w13_outer",
    "w2_q", "w2_s", "w2_outer",
    "controllers",
))
@dataclass
class NVFP4LayerWeights:
    index: int
    is_local: bool
    quant_mode: str  # "nvfp4", "q3", or "q2"
    attn_query: torch.Tensor | None
    mlp_query: torch.Tensor
    input_norms: tuple[torch.Tensor, ...]
    mlp_norm: torch.Tensor

    wq_gate: Q4Weight
    wk_dv: Q4Weight
    wv_dv: Q4Weight
    wo_ud: Q4Weight

    wr_sink: torch.Tensor
    q_l2_clip: torch.Tensor
    rel_l2_clip: torch.Tensor
    rpb_rows: torch.Tensor

    k_sconv_static: torch.Tensor
    v_sconv_static: torch.Tensor
    k_sconv_proj: torch.Tensor | None
    v_sconv_proj: torch.Tensor | None

    attn_sconv: torch.Tensor
    mlp_sconv: torch.Tensor

    router_w: torch.Tensor
    router_bias: torch.Tensor

    w13_q: torch.Tensor      # persistent uint8 [E, 2*I, H/2] (NVFP4) or [E, 2*I, H/4] (Q2_B16)
    w13_s: torch.Tensor      # persistent uint8 [E, 2*I, H/16] (FP8 E4M3)
    w13_outer: torch.Tensor  # persistent float32 [E]
    w2_q: torch.Tensor       # persistent uint8 [E, H, I/2] (NVFP4) or [E, H, I/4] (Q2_B16)
    w2_s: torch.Tensor       # persistent uint8 [E, H, I/16] (FP8 E4M3)
    w2_outer: torch.Tensor   # persistent float32 [E]

    controllers: LayerControllers | None

    @property
    def nbytes(self) -> int:
        total = (
            self.wq_gate.nbytes + self.wk_dv.nbytes + self.wv_dv.nbytes + self.wo_ud.nbytes
            + self.wr_sink.nbytes + self.q_l2_clip.nbytes + self.rel_l2_clip.nbytes + self.rpb_rows.nbytes
            + self.k_sconv_static.nbytes + self.v_sconv_static.nbytes
            + (self.k_sconv_proj.nbytes if self.k_sconv_proj is not None else 0)
            + (self.v_sconv_proj.nbytes if self.v_sconv_proj is not None else 0)
            + self.attn_sconv.nbytes + self.mlp_sconv.nbytes
            + self.router_w.nbytes + self.router_bias.nbytes
            + self.w13_q.nbytes + self.w13_s.nbytes + self.w13_outer.nbytes
            + self.w2_q.nbytes + self.w2_s.nbytes + self.w2_outer.nbytes
            + self.mlp_query.nbytes + self.mlp_norm.nbytes
            + (self.attn_query.nbytes if self.attn_query is not None else 0)
            + sum(t.nbytes for t in self.input_norms)
            + (self.controllers.nbytes if self.controllers is not None else 0)
        )
        return int(total)


def _convert_mxfp8_bank_to_nvfp4(
    reader: SafetensorsStreamReader,
    w_key: str,
    s_key: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stream MXFP8 [E, N, K] + UE8M0 [E, N, K/32] expert-by-expert and quantize to persistent NVFP4."""
    E, N, K = reader.shape_of(w_key)
    dst_q = persistent_empty((E, N, K // 2), torch.uint8, device)
    dst_s = persistent_empty((E, N, K // 16), torch.uint8, device)
    outer_cpu = torch.empty((E,), dtype=torch.float32)

    for e in range(E):
        w_e = reader.stream_expert_slice_u8(w_key, e).to(device=device, non_blocking=False)
        s_e = reader.stream_expert_slice_u8(s_key, e).to(device=device, non_blocking=False)
        # Compute per-expert max magnitude in FP32 on GPU to pick exact NVFP4 outer_scale
        ue = s_e.to(torch.int32)
        mx_sc = torch.where(
            ue == 0,
            torch.zeros_like(ue, dtype=torch.float32),
            torch.ldexp(torch.ones_like(ue, dtype=torch.float32), ue - 127),
        )
        fp8_abs = w_e.view(torch.float8_e4m3fn).float().abs().view(N, K // 32, 32).amax(dim=-1)
        amax = float((fp8_abs * mx_sc).max().item())
        outer = max(amax / (6.0 * 448.0), 1e-12)
        outer_cpu[e] = outer
        mxfp8_to_nvfp4_expert(w_e, s_e, outer, dst_q[e], dst_s[e])
        del w_e, s_e, ue, mx_sc, fp8_abs

    dst_outer = persistent_copy(outer_cpu.to(device=device))
    return dst_q, dst_s, dst_outer


def _load_moe_bank(
    reader: SafetensorsStreamReader,
    prefix: str,
    which: str,  # "w13" or "w2"
    device: torch.device,
    *,
    quant_mode: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w_key = f"{prefix}.{which}_weight"
    s_key = f"{prefix}.{which}_weight_scale"
    if reader.dtype_of(w_key) == "F8_E4M3":
        # Layers 20..23 are MXFP8 in the official checkpoint -> convert online to NVFP4 (or Q3/Q2)
        E, N, K = reader.shape_of(w_key)
        if quant_mode == "nvfp4":
            return _convert_mxfp8_bank_to_nvfp4(reader, w_key, s_key, device)
        row_bytes = (K // 16) * (6 if quant_mode == "q3" else 4)
        dst_q = persistent_empty((E, N, row_bytes), torch.uint8, device)
        dst_s = persistent_empty((E, N, K // 16), torch.uint8, device)
        outer_cpu = torch.empty((E,), dtype=torch.float32)
        tmp_q = torch.empty((N, K // 2), dtype=torch.uint8, device=device)
        tmp_s = torch.empty((N, K // 16), dtype=torch.uint8, device=device)
        conv_fn = nvfp4_to_q3_b16 if quant_mode == "q3" else nvfp4_to_q2_b16
        for e in range(E):
            w_e = reader.stream_expert_slice_u8(w_key, e).to(device=device, non_blocking=False)
            s_e = reader.stream_expert_slice_u8(s_key, e).to(device=device, non_blocking=False)
            ue = s_e.to(torch.int32)
            mx_sc = torch.where(
                ue == 0,
                torch.zeros_like(ue, dtype=torch.float32),
                torch.ldexp(torch.ones_like(ue, dtype=torch.float32), ue - 127),
            )
            fp8_abs = w_e.view(torch.float8_e4m3fn).float().abs().view(N, K // 32, 32).amax(dim=-1)
            amax = float((fp8_abs * mx_sc).max().item())
            outer = max(amax / (6.0 * 448.0), 1e-12)
            outer_cpu[e] = outer
            mxfp8_to_nvfp4_expert(w_e, s_e, outer, tmp_q, tmp_s)
            conv_fn(tmp_q, tmp_s, dst_q[e], dst_s[e])
            del w_e, s_e, ue, mx_sc, fp8_abs
        del tmp_q, tmp_s
        return dst_q, dst_s, persistent_copy(outer_cpu.to(device=device))

    # Native NVFP4 (layers 0..19)
    amax = reader.get_tensor(f"{prefix}.{which}_weight_amax").float()
    denom = reader.get_tensor(f"{prefix}.{which}_weight_outer_scale_denominator").float()
    outer = _persist(amax / denom, device, torch.float32)

    if quant_mode == "nvfp4":
        q = reader.stream_into_persistent_u8(w_key, device)
        s = reader.stream_into_persistent_u8(s_key, device)
        return q, s, outer

    # Compact Q3_B16 (425.25 MiB/layer) or Q2_B16 (303.75 MiB/layer) — stream expert-by-expert!
    E, N, half_K = reader.shape_of(w_key)
    row_bytes = (half_K // 8) * (6 if quant_mode == "q3" else 4)
    dst_q = persistent_empty((E, N, row_bytes), torch.uint8, device)
    dst_s = persistent_empty((E, N, half_K // 8), torch.uint8, device)
    conv_fn = nvfp4_to_q3_b16 if quant_mode == "q3" else nvfp4_to_q2_b16
    for e in range(E):
        qe = reader.stream_expert_slice_u8(w_key, e).to(device=device, non_blocking=False)
        se = reader.stream_expert_slice_u8(s_key, e).to(device=device, non_blocking=False)
        conv_fn(qe, se, dst_q[e], dst_s[e])
        del qe, se
    return dst_q, dst_s, outer


@dataclass
class Inkling2MiniNVFP4Weights:
    config: Inkling2MiniConfig
    rank: int
    world_size: int
    owned_layers: tuple[int, ...]
    embed: Q4Weight | None
    unembed: Q4Weight | None
    embed_norm: torch.Tensor | None
    final_norm: torch.Tensor | None
    output_query: torch.Tensor | None
    cross_pass_queries_t: torch.Tensor | None
    layers: tuple[NVFP4LayerWeights, ...]
    dspark: DSparkWeights | None = None

    @property
    def allocated_bytes(self) -> int:
        total = sum(l.nbytes for l in self.layers)
        if self.embed is not None:
            total += self.embed.nbytes
        if self.unembed is not None:
            total += self.unembed.nbytes
        for t in (self.embed_norm, self.final_norm, self.output_query, self.cross_pass_queries_t):
            if t is not None:
                total += int(t.nbytes)
        if self.dspark is not None:
            total += self.dspark.nbytes
        return int(total)

    @classmethod
    def load(
        cls,
        snapshot: Path,
        device: torch.device,
        *,
        rank: int,
        world_size: int,
        load_dspark: bool = False,
        q2_layers: frozenset[int] = frozenset(),
        q3_layers: frozenset[int] = frozenset(),
    ) -> Inkling2MiniNVFP4Weights:
        snapshot = Path(snapshot).resolve()
        cfg = load_config(snapshot)
        H = cfg.hidden
        inv_sqrt_h = H ** -0.5
        owned = owned_physical_layers(rank, world_size)
        is_post = (rank == postlude_rank(world_size))

        # Locate primary safetensors file
        index_file = snapshot / "model.safetensors.index.json"
        source = source_for(snapshot)
        if index_file.is_file():
            weight_map = json.loads(index_file.read_text())["weight_map"]
            primary_name = weight_map["model.llm.embed.weight"]
        elif source is not None and "model-00001-of-00001.safetensors" in source.files:
            primary_name = "model-00001-of-00001.safetensors"
        elif (snapshot / "model-00001-of-00001.safetensors").is_file():
            primary_name = "model-00001-of-00001.safetensors"
        else:
            primary_name = "model.safetensors"

        embed = unembed = None
        embed_norm = final_norm = output_query = cross_pass_queries_t = None
        dspark_weights: DSparkWeights | None = None
        layers: list[NVFP4LayerWeights] = []

        with SafetensorsStreamReader(snapshot, primary_name) as reader:
            if rank == 0:
                embed_cpu = reader.get_tensor("model.llm.embed.weight")[: cfg.valid_vocabulary]
                embed = _pack_q4_chunked(embed_cpu, device, "model.llm.embed.weight")
                del embed_cpu

                unembed_cpu = reader.get_tensor("model.llm.unembed.weight")[: cfg.valid_vocabulary]
                unembed = _pack_q4_chunked(unembed_cpu, device, "model.llm.unembed.weight")
                if load_dspark:
                    dspark_weights = _load_dspark(snapshot, cfg, unembed_cpu, device)
                del unembed_cpu

                embed_norm = _persist(reader.get_tensor("model.llm.embed_norm.weight"), device, torch.float32)

            if is_post:
                final_norm = _persist(reader.get_tensor("model.llm.norm.weight"), device, torch.float32)
                out_q_cpu = reader.get_tensor("model.llm.attn_res.output_query").float().reshape(1, H) * inv_sqrt_h
                output_query = _persist(out_q_cpu, device, torch.float32)
                del out_q_cpu

            if (world_size == 2 and rank == 1) or world_size == 3:
                cp_q = reader.get_tensor("model.llm.middle_cycle_cross_pass_queries").float()
                cp_kv = reader.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries").float()
                core_layers = cfg.loop.core_end - cfg.loop.core_start
                q_blocks = []
                for k in range(core_layers):
                    s = 2 * k
                    q_blocks.append(torch.stack((cp_q[s], cp_kv[s], cp_kv[s + 1], cp_q[s + 1]), dim=0))
                cp_all = torch.cat(q_blocks, dim=0) * inv_sqrt_h
                cross_pass_queries_t = _persist(cp_all.t().contiguous(), device, torch.float32)
                del cp_q, cp_kv, q_blocks, cp_all

            for l in owned:
                prefix = f"model.llm.layers.{l}"
                local = cfg.is_local(l)

                attn_q = None
                if l > 0:
                    aq = reader.get_tensor(f"model.llm.attn_res.attn_queries.{l - 1}").float()
                    aq = aq.reshape(-1, H) * inv_sqrt_h
                    attn_q = _persist(aq, device, torch.float32)
                mq = reader.get_tensor(f"model.llm.attn_res.mlp_queries.{l}").float().reshape(1, H) * inv_sqrt_h
                mlp_q = _persist(mq, device, torch.float32)

                if local:
                    in_norms = (_persist(reader.get_tensor(f"{prefix}.attn_norm.weight"), device, torch.float32),)
                else:
                    in_norms = (
                        _persist(reader.get_tensor(f"{prefix}.q_input_norm.weight"), device, torch.float32),
                        _persist(reader.get_tensor(f"{prefix}.k_input_norm.weight"), device, torch.float32),
                        _persist(reader.get_tensor(f"{prefix}.v_input_norm.weight"), device, torch.float32),
                    )
                mlp_norm = _persist(reader.get_tensor(f"{prefix}.mlp_norm.weight"), device, torch.float32)

                wq_cpu = reader.get_tensor(f"{prefix}.attn.wq_du.weight")
                ga_cpu = reader.get_tensor(f"{prefix}.attn.gate_attn.weight")
                wq_gate = _pack_q4_gpu(torch.cat((wq_cpu, ga_cpu), dim=0), device, f"{prefix}.attn.wq_gate")
                del wq_cpu, ga_cpu

                wk_dv = _pack_q4_gpu(reader.get_tensor(f"{prefix}.attn.wk_dv.weight"), device, f"{prefix}.attn.wk_dv")
                wv_dv = _pack_q4_gpu(reader.get_tensor(f"{prefix}.attn.wv_dv.weight"), device, f"{prefix}.attn.wv_dv")
                wo_ud = _pack_q4_gpu(reader.get_tensor(f"{prefix}.attn.wo_ud.weight"), device, f"{prefix}.attn.wo_ud")

                wr_du_cpu = reader.get_tensor(f"{prefix}.attn.wr_du.weight")
                sink_cpu = reader.get_tensor(f"{prefix}.attn.attn_sink_proj.weight")
                wr_sink = _persist(torch.cat((wr_du_cpu, sink_cpu), dim=0), device, torch.bfloat16)
                del wr_du_cpu, sink_cpu

                q_l2_clip = _persist(reader.get_tensor(f"{prefix}.attn.q_l2_clip.scale"), device, torch.float32)
                rel_l2_clip = _persist(reader.get_tensor(f"{prefix}.attn.rel_l2_clip.scale"), device, torch.float32)
                rpb_raw = reader.get_tensor(f"{prefix}.attn.rel_logits_proj.proj")
                rpb_rows = _persist(rpb_raw.t().contiguous(), device, torch.bfloat16)
                del rpb_raw

                if local:
                    k_sc_s = _persist(reader.get_tensor(f"{prefix}.attn.k_sconv.weight").squeeze(1), device, torch.float32)
                    v_sc_s = _persist(reader.get_tensor(f"{prefix}.attn.v_sconv.weight").squeeze(1), device, torch.float32)
                    k_sc_p = v_sc_p = None
                else:
                    k_sc_s = _persist(reader.get_tensor(f"{prefix}.attn.k_sconv.static_w"), device, torch.float32)
                    v_sc_s = _persist(reader.get_tensor(f"{prefix}.attn.v_sconv.static_w"), device, torch.float32)
                    k_sc_p = _persist(reader.get_tensor(f"{prefix}.attn.k_sconv.weight_proj"), device, torch.bfloat16)
                    v_sc_p = _persist(reader.get_tensor(f"{prefix}.attn.v_sconv.weight_proj"), device, torch.bfloat16)

                attn_sconv = _persist(reader.get_tensor(f"{prefix}.attn_sconv.weight").squeeze(1), device, torch.float32)
                mlp_sconv = _persist(reader.get_tensor(f"{prefix}.mlp_sconv.weight").squeeze(1), device, torch.float32)
                router_w = _persist(reader.get_tensor(f"{prefix}.mlp.gate.weight"), device, torch.bfloat16)
                router_bias = _persist(reader.get_tensor(f"{prefix}.mlp.gate.bias"), device, torch.float32)

                controllers = None
                if cfg.loop.core_start <= l < cfg.loop.core_end:
                    gates = []
                    for sname in CONTROLLER_STREAMS:
                        cpre = f"{prefix}.controllers.{sname}"
                        down = _persist(reader.get_tensor(f"{cpre}.down_weight"), device, torch.bfloat16)
                        forget = reader.get_tensor(f"{cpre}.forget_weight")
                        gain = reader.get_tensor(f"{cpre}.gain_weight")
                        fg = _persist(torch.cat((forget, gain), dim=0), device, torch.bfloat16)
                        del forget, gain
                        gates.append(GateControllerWeights(down=down, forget_gain=fg))
                    controllers = LayerControllers(*gates)

                qmode = "q2" if (l in q2_layers) else ("q3" if (l in q3_layers) else "nvfp4")
                epre = f"{prefix}.mlp.experts"
                w13_q, w13_s, w13_outer = _load_moe_bank(reader, epre, "w13", device, quant_mode=qmode)
                w2_q, w2_s, w2_outer = _load_moe_bank(reader, epre, "w2", device, quant_mode=qmode)

                layers.append(NVFP4LayerWeights(
                    index=l,
                    is_local=local,
                    quant_mode=qmode,
                    attn_query=attn_q,
                    mlp_query=mlp_q,
                    input_norms=in_norms,
                    mlp_norm=mlp_norm,
                    wq_gate=wq_gate,
                    wk_dv=wk_dv,
                    wv_dv=wv_dv,
                    wo_ud=wo_ud,
                    wr_sink=wr_sink,
                    q_l2_clip=q_l2_clip,
                    rel_l2_clip=rel_l2_clip,
                    rpb_rows=rpb_rows,
                    k_sconv_static=k_sc_s,
                    v_sconv_static=v_sc_s,
                    k_sconv_proj=k_sc_p,
                    v_sconv_proj=v_sc_p,
                    attn_sconv=attn_sconv,
                    mlp_sconv=mlp_sconv,
                    router_w=router_w,
                    router_bias=router_bias,
                    w13_q=w13_q,
                    w13_s=w13_s,
                    w13_outer=w13_outer,
                    w2_q=w2_q,
                    w2_s=w2_s,
                    w2_outer=w2_outer,
                    controllers=controllers,
                ))
                torch.cuda.empty_cache()

        return cls(
            config=cfg,
            rank=rank,
            world_size=world_size,
            owned_layers=owned,
            embed=embed,
            unembed=unembed,
            embed_norm=embed_norm,
            final_norm=final_norm,
            output_query=output_query,
            cross_pass_queries_t=cross_pass_queries_t,
            layers=tuple(layers),
            dspark=dspark_weights,
        )

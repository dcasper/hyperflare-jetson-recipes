# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PP-sharded Qwen4-35B-A3B 27-layer ViT + 2x2 spatial merger on SM87 (Q4_0 HMMA + FA2SM87).

Rank placement for 8 GiB Orin Nano clusters (keeps Rank 0 weight overhead at 0.0 MiB!):
  - PP=3: Rank 0 = recv + publish only (0 MiB weights);
          Rank 1 = patch_embed + pos_embed + blocks 0..13 (~129 MiB Q4_0);
          Rank 2 = blocks 14..26 + spatial merger (~129 MiB Q4_0).
  - PP=2: Rank 0 = recv + publish only (0 MiB weights);
          Rank 1 = patch_embed + pos_embed + blocks 0..26 + spatial merger (~250 MiB Q4_0).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F

from ignition.components.vision_delivery import PreparedFeaturePublication
from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container

from hyperflare_jetson_recipes.components.fa2_sm87 import (
    FA2SM87RaggedAttention,
    FA2SM87Workspace,
)
from hyperflare_jetson_recipes.components.pq2_q8_linear import Q4Linear
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace
from hyperflare_jetson_recipes.components.roce_sm87 import SM87PPBridge
from hyperflare_jetson_recipes.recipes.inkling2_mini.weights import Q4Weight, _pack_q4_gpu

from .config import Qwen4VisionConfig
from .weights import SafetensorsStreamReader, _deq_nvfp4_gpu, _trim_host_ram

# Single vision2048 graph (512 merged features per pass) with 1,024-feature arena per slot:
# supports up to ~1024x1024 single image or up to 4 images per request with only ~21 MiB on Rank 0.
FEATURES = 1024
PATCHES = 2048
MAX_IMAGES = 4
PATCH_CAPACITIES = (2048,)

# Pad MLP intermediate 4304 -> 4320 (+16 zeros) so K is divisible by 32 for Q4_0 block packing.
_MLP_INTER_PAD = 4320


def vision_owned_blocks(rank: int, world_size: int, depth: int = 27) -> tuple[int, ...]:
    if world_size == 1:
        return tuple(range(depth))
    if world_size == 2:
        return () if rank == 0 else tuple(range(depth))
    if world_size == 3:
        # Rank 0 owns 0 ViT blocks (0 MiB weights, no pixel upload buffer) to maximize R0 KV headroom;
        # Rank 1 owns patch+pos+0..13 (~122 MiB Q4_0), Rank 2 owns 14..26+merger (~123 MiB Q4_0).
        r1_n = (depth + 1) // 2  # 14
        if rank == 0:
            return ()
        if rank == 1:
            return tuple(range(0, r1_n))
        return tuple(range(r1_n, depth))
    raise ValueError(f"Unsupported world_size={world_size} for Qwen4 vision")


@weight_container((
    "ln1_weight", "ln1_bias", "ln2_weight", "ln2_bias",
    "attn_qkv", "attn_qkv_bias", "attn_out", "attn_out_bias",
    "ffn_up", "ffn_up_bias", "ffn_down", "ffn_down_bias",
))
@dataclass
class Qwen4VisionBlockWeights:
    index: int
    ln1_weight: torch.Tensor    # F32 [1152]
    ln1_bias: torch.Tensor      # F32 [1152]
    ln2_weight: torch.Tensor    # F32 [1152]
    ln2_bias: torch.Tensor      # F32 [1152]
    attn_qkv: Q4Weight          # Q4_0 [3456, 1152]
    attn_qkv_bias: torch.Tensor # BF16 [3456]
    attn_out: Q4Weight          # Q4_0 [1152, 1152]
    attn_out_bias: torch.Tensor # BF16 [1152]
    ffn_up: Q4Weight            # Q4_0 [4320, 1152] (padded from 4304)
    ffn_up_bias: torch.Tensor   # BF16 [4320] (padded with 16 zeros)
    ffn_down: Q4Weight          # Q4_0 [1152, 4320] (padded from 4304)
    ffn_down_bias: torch.Tensor # BF16 [1152]


@weight_container((
    "patch_embd_weight", "patch_embd_bias", "position_embd_weight",
    "blocks", "post_ln_weight", "post_ln_bias",
    "mm_0", "mm_0_bias", "mm_2", "mm_2_bias",
))
@dataclass
class Qwen4VisionWeights:
    rank: int
    world_size: int
    patch_embd_weight: torch.Tensor | None    # BF16 [1152, 1536]
    patch_embd_bias: torch.Tensor | None      # BF16 [1152]
    position_embd_weight: torch.Tensor | None # BF16 [2304, 1152]
    blocks: tuple[Qwen4VisionBlockWeights, ...]
    post_ln_weight: torch.Tensor | None       # F32 [1152]
    post_ln_bias: torch.Tensor | None         # F32 [1152]
    mm_0: Q4Weight | None                     # Q4_0 [4608, 4608]
    mm_0_bias: torch.Tensor | None            # BF16 [4608]
    mm_2: Q4Weight | None                     # Q4_0 [2048, 4608]
    mm_2_bias: torch.Tensor | None            # BF16 [2048]
    allocated_bytes: int


def _pack_st_linear_q4(
    reader: SafetensorsStreamReader,
    prefix: str,
    device: torch.device,
    name: str,
    *,
    pad_out: int = 0,
    pad_in: int = 0,
) -> Q4Weight:
    """Load an MXFP8, W4A16_NVFP4, or BF16 safetensors linear weight and pack to Q4_0."""
    w_name = f"{prefix}.weight"
    s_name = f"{prefix}.weight_scale"
    s2_name = f"{prefix}.weight_scale_2"
    if reader.has_tensor(s2_name):
        w_u8 = reader.tensor(w_name).to(device)
        s_u8 = reader.tensor(s_name).to(device)
        s2 = float(reader.tensor(s2_name).float().item())
        w_f32 = _deq_nvfp4_gpu(w_u8, s_u8, s2)
        del w_u8, s_u8
    elif reader.has_tensor(s_name):
        w_f32 = reader.linear_f32(prefix, device).to(device)
    else:
        w_f32 = reader.tensor(w_name).to(device=device, dtype=torch.float32)

    if pad_out > 0 or pad_in > 0:
        w_f32 = F.pad(w_f32, (0, pad_in, 0, pad_out), value=0.0).contiguous()
    res = _pack_q4_gpu(w_f32, device, name)
    del w_f32
    return res


def load_qwen4_vision_weights(
    reader: SafetensorsStreamReader,
    vcfg: Qwen4VisionConfig,
    *,
    rank: int,
    world_size: int,
    device: torch.device,
) -> Qwen4VisionWeights:
    owned = vision_owned_blocks(rank, world_size, vcfg.depth)
    has_patch = (rank == 0) if world_size == 1 else (rank == 1)
    has_merger = (rank == world_size - 1)
    alloc = 0

    def _p_copy(t: torch.Tensor) -> torch.Tensor:
        nonlocal alloc
        p = persistent_copy(t.to(device).contiguous())
        alloc += int(p.nbytes)
        return p

    def _q4_sz(w: Q4Weight) -> int:
        return int(w.qs.nbytes + w.scales.nbytes)

    patch_w = patch_b = pos_w = None
    if has_patch:
        pw = reader.tensor("model.visual.patch_embed.proj.weight").to(torch.bfloat16)
        patch_w = _p_copy(pw.reshape(vcfg.hidden_size, -1))
        del pw
        patch_b = _p_copy(reader.tensor("model.visual.patch_embed.proj.bias").to(torch.bfloat16))
        pos_w = _p_copy(reader.tensor("model.visual.pos_embed.weight").to(torch.bfloat16))

    pad_mlp = _MLP_INTER_PAD - vcfg.intermediate_size
    assert pad_mlp >= 0 and (_MLP_INTER_PAD % 32 == 0)

    blocks: list[Qwen4VisionBlockWeights] = []
    for i in owned:
        bp = f"model.visual.blocks.{i}"
        ln1_w = _p_copy(reader.tensor(f"{bp}.norm1.weight").float())
        ln1_b = _p_copy(reader.tensor(f"{bp}.norm1.bias").float())
        ln2_w = _p_copy(reader.tensor(f"{bp}.norm2.weight").float())
        ln2_b = _p_copy(reader.tensor(f"{bp}.norm2.bias").float())

        qkv_w = _pack_st_linear_q4(reader, f"{bp}.attn.qkv", device, f"vblk{i}.qkv")
        qkv_b = _p_copy(reader.tensor(f"{bp}.attn.qkv.bias").to(torch.bfloat16))
        out_w = _pack_st_linear_q4(reader, f"{bp}.attn.proj", device, f"vblk{i}.proj")
        out_b = _p_copy(reader.tensor(f"{bp}.attn.proj.bias").to(torch.bfloat16))

        up_w = _pack_st_linear_q4(
            reader, f"{bp}.mlp.linear_fc1", device, f"vblk{i}.fc1", pad_out=pad_mlp,
        )
        up_b_raw = reader.tensor(f"{bp}.mlp.linear_fc1.bias").to(torch.bfloat16)
        if pad_mlp > 0:
            up_b_raw = F.pad(up_b_raw, (0, pad_mlp), value=0.0)
        up_b = _p_copy(up_b_raw)
        del up_b_raw

        dn_w = _pack_st_linear_q4(
            reader, f"{bp}.mlp.linear_fc2", device, f"vblk{i}.fc2", pad_in=pad_mlp,
        )
        dn_b = _p_copy(reader.tensor(f"{bp}.mlp.linear_fc2.bias").to(torch.bfloat16))

        alloc += _q4_sz(qkv_w) + _q4_sz(out_w) + _q4_sz(up_w) + _q4_sz(dn_w)
        blocks.append(
            Qwen4VisionBlockWeights(
                index=i,
                ln1_weight=ln1_w, ln1_bias=ln1_b,
                ln2_weight=ln2_w, ln2_bias=ln2_b,
                attn_qkv=qkv_w, attn_qkv_bias=qkv_b,
                attn_out=out_w, attn_out_bias=out_b,
                ffn_up=up_w, ffn_up_bias=up_b,
                ffn_down=dn_w, ffn_down_bias=dn_b,
            )
        )
        _trim_host_ram(device)

    post_ln_w = post_ln_b = mm0_w = mm0_b = mm2_w = mm2_b = None
    if has_merger:
        post_ln_w = _p_copy(reader.tensor("model.visual.merger.norm.weight").float())
        post_ln_b = _p_copy(reader.tensor("model.visual.merger.norm.bias").float())
        mm0_w = _pack_st_linear_q4(reader, "model.visual.merger.linear_fc1", device, "vmerger.fc1")
        mm0_b = _p_copy(reader.tensor("model.visual.merger.linear_fc1.bias").to(torch.bfloat16))
        mm2_w = _pack_st_linear_q4(reader, "model.visual.merger.linear_fc2", device, "vmerger.fc2")
        mm2_b = _p_copy(reader.tensor("model.visual.merger.linear_fc2.bias").to(torch.bfloat16))
        alloc += _q4_sz(mm0_w) + _q4_sz(mm2_w)
        _trim_host_ram(device)

    return Qwen4VisionWeights(
        rank=rank,
        world_size=world_size,
        patch_embd_weight=patch_w,
        patch_embd_bias=patch_b,
        position_embd_weight=pos_w,
        blocks=tuple(blocks),
        post_ln_weight=post_ln_w,
        post_ln_bias=post_ln_b,
        mm_0=mm0_w,
        mm_0_bias=mm0_b,
        mm_2=mm2_w,
        mm_2_bias=mm2_b,
        allocated_bytes=alloc,
    )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


@dataclass(frozen=True)
class VisionMetadata:
    interpolation_indices: torch.Tensor
    interpolation_weights: torch.Tensor
    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    num_patches: torch.Tensor


@dataclass(frozen=True)
class VisionInputs:
    vision_pixel_values: torch.Tensor | None
    vision_interpolation_indices: torch.Tensor
    vision_interpolation_weights: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(
        cls,
        device: torch.device,
        *,
        allocate_pixels: bool = True,
        persistent_pixels: bool = True,
    ) -> VisionInputs:
        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=device)

        if not allocate_pixels:
            pixel_values = None
        elif persistent_pixels:
            # Pack the 12 MiB FP32 pixel upload buffer into PersistentTensorArena on the ViT entry rank.
            pixel_values = persistent_empty((PATCHES, 1536), torch.float32, device)
            pixel_values.zero_()
        else:
            pixel_values = torch.zeros((PATCHES, 1536), dtype=torch.float32, device=device)
        return cls(
            pixel_values,
            zeros((PATCHES, 4), torch.int64),
            zeros((PATCHES, 4), torch.float32),
            zeros((PATCHES, 2), torch.int64),
            zeros(2, torch.int32),
            zeros(1, torch.int32),
            torch.full((1,), -1, dtype=torch.int32, device=device),
            zeros(1, torch.int64),
            zeros(1, torch.int32),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if getattr(self, name) is not None
        }


class PreparedQwen4Vision:
    """PP-sharded Qwen4 27-block ViT + 2x2 spatial merger using Q4_0 HMMA + FA2SM87."""

    def __init__(
        self,
        config: Qwen4VisionConfig,
        weights: Qwen4VisionWeights,
        bridge: SM87PPBridge | None,
        *,
        capacity: int,
        q4_ws: PTQ1Workspace,
        fi_ws: FA2SM87Workspace,
        device: torch.device,
    ):
        if capacity <= 0 or capacity % 4 != 0:
            raise ValueError("vision patch capacity must be positive and divisible by 4")
        self.config = config
        self.weights = weights
        self.bridge = bridge
        self.rank = weights.rank
        self.world_size = weights.world_size
        self.capacity = capacity
        self.device = device

        spatial_dim = config.head_dim // 2  # 36
        if weights.blocks:
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))
            self.inv_freq: torch.Tensor | None = persistent_copy(inv_freq.to(device))
        else:
            self.inv_freq = None

        self.padded_head_dim = 128
        self.head_pad = self.padded_head_dim - config.head_dim  # 56

        self.fa2_ragged: FA2SM87RaggedAttention | None = (
            FA2SM87RaggedAttention(
                num_qo_heads=config.num_heads,
                num_kv_heads=config.num_heads,
                head_dim=self.padded_head_dim,
                max_tokens=capacity,
                batch_size=1,
                workspace=fi_ws,
                causal=False,
                sm_scale=1.0 / math.sqrt(config.head_dim),
            )
            if weights.blocks
            else None
        )

        self.block_ops = []
        for blk in weights.blocks:
            self.block_ops.append(
                {
                    "w": blk,
                    "qkv": Q4Linear(blk.attn_qkv.qs, blk.attn_qkv.scales, blk.attn_qkv.out_features, blk.attn_qkv.in_features, workspace=q4_ws, use_hmma_prefill=True),
                    "out": Q4Linear(blk.attn_out.qs, blk.attn_out.scales, blk.attn_out.out_features, blk.attn_out.in_features, workspace=q4_ws, use_hmma_prefill=True),
                    "ffn_up": Q4Linear(blk.ffn_up.qs, blk.ffn_up.scales, blk.ffn_up.out_features, blk.ffn_up.in_features, workspace=q4_ws, use_hmma_prefill=True),
                    "ffn_down": Q4Linear(blk.ffn_down.qs, blk.ffn_down.scales, blk.ffn_down.out_features, blk.ffn_down.in_features, workspace=q4_ws, use_hmma_prefill=True),
                }
            )

        self.mm_0 = (
            Q4Linear(weights.mm_0.qs, weights.mm_0.scales, weights.mm_0.out_features, weights.mm_0.in_features, workspace=q4_ws, use_hmma_prefill=True)
            if weights.mm_0 is not None
            else None
        )
        self.mm_2 = (
            Q4Linear(weights.mm_2.qs, weights.mm_2.scales, weights.mm_2.out_features, weights.mm_2.in_features, workspace=q4_ws, use_hmma_prefill=True)
            if weights.mm_2 is not None
            else None
        )

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return () if self.fa2_ragged is None else self.fa2_ragged.scratch_tensors()

    def _run_linear_chunked(
        self,
        lin: Q4Linear,
        x: torch.Tensor,
        bias: torch.Tensor,
        chunk: int = 512,
    ) -> torch.Tensor:
        N = x.shape[0]
        if N <= chunk:
            return lin(x.contiguous()) + bias
        parts = []
        for s0 in range(0, N, chunk):
            parts.append(lin(x[s0 : s0 + chunk].contiguous()) + bias)
        return torch.cat(parts, dim=0)

    def _run_blocks(self, hidden: torch.Tensor, metadata: VisionMetadata) -> torch.Tensor:
        assert self.fa2_ragged is not None
        cfg = self.config
        N = self.capacity
        H = cfg.num_heads
        D = cfg.head_dim
        hid = cfg.hidden_size

        freqs_h = metadata.position_ids[:, 0].float()[:, None] * self.inv_freq[None, :]
        freqs_w = metadata.position_ids[:, 1].float()[:, None] * self.inv_freq[None, :]
        freqs = torch.cat((freqs_h, freqs_w), dim=-1)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()[:, None, :].contiguous()
        sin = emb.sin()[:, None, :].contiguous()
        del freqs_h, freqs_w, freqs, emb

        self.fa2_ragged.plan_device(metadata.cu_seqlens)
        chunk = 512 if N > 512 else N

        for ops in self.block_ops:
            blk = ops["w"]
            x = F.layer_norm(hidden.float(), (hid,), blk.ln1_weight, blk.ln1_bias, cfg.eps).to(torch.bfloat16)
            qkv = self._run_linear_chunked(ops["qkv"], x, blk.attn_qkv_bias, chunk=chunk)
            del x
            q = qkv[:, :hid].view(N, H, D)
            k = qkv[:, hid : 2 * hid].view(N, H, D)
            v = qkv[:, 2 * hid : 3 * hid].view(N, H, D)
            q_rot = (q.float() * cos + _rotate_half(q.float()) * sin).to(torch.bfloat16)
            k_rot = (k.float() * cos + _rotate_half(k.float()) * sin).to(torch.bfloat16)
            del qkv, q, k
            q_pad = F.pad(q_rot, (0, self.head_pad)).contiguous()
            k_pad = F.pad(k_rot, (0, self.head_pad)).contiguous()
            v_pad = F.pad(v, (0, self.head_pad)).contiguous()
            del q_rot, k_rot, v

            attn_pad = torch.empty((N, H, self.padded_head_dim), dtype=torch.bfloat16, device=self.device)
            self.fa2_ragged(q_pad, k_pad, v_pad, metadata.cu_seqlens, attn_pad, already_planned=True)
            del q_pad, k_pad, v_pad
            attn_flat = attn_pad[:, :, :D].reshape(N, hid).contiguous()
            del attn_pad
            hidden = hidden + self._run_linear_chunked(ops["out"], attn_flat, blk.attn_out_bias, chunk=chunk)
            del attn_flat

            mlp_outs = []
            for s0 in range(0, N, chunk):
                e0 = min(s0 + chunk, N)
                x2 = F.layer_norm(
                    hidden[s0:e0].float(), (hid,), blk.ln2_weight, blk.ln2_bias, cfg.eps,
                ).to(torch.bfloat16)
                mlp = F.gelu(ops["ffn_up"](x2) + blk.ffn_up_bias, approximate="tanh")
                del x2
                mlp_outs.append(ops["ffn_down"](mlp) + blk.ffn_down_bias)
                del mlp
            hidden = hidden + (mlp_outs[0] if len(mlp_outs) == 1 else torch.cat(mlp_outs, dim=0))
            del mlp_outs

        return hidden

    def _run_patch_embed(self, pixels: torch.Tensor, metadata: VisionMetadata) -> torch.Tensor:
        w = self.weights
        assert w.patch_embd_weight is not None and w.patch_embd_bias is not None and w.position_embd_weight is not None
        hidden = torch.mm(pixels.to(torch.bfloat16), w.patch_embd_weight.t()) + w.patch_embd_bias
        pos_acc = (
            w.position_embd_weight[metadata.interpolation_indices[:, 0]].float()
            * metadata.interpolation_weights[:, 0:1]
        )
        for corner in range(1, 4):
            pos_acc = pos_acc + (
                w.position_embd_weight[metadata.interpolation_indices[:, corner]].float()
                * metadata.interpolation_weights[:, corner : corner + 1]
            )
        hidden = hidden + pos_acc.to(torch.bfloat16)
        del pos_acc
        return hidden

    def _run_merger(self, hidden: torch.Tensor, metadata: VisionMetadata) -> torch.Tensor:
        cfg = self.config
        w = self.weights
        N = self.capacity
        hid = cfg.hidden_size
        assert w.post_ln_weight is not None and w.post_ln_bias is not None
        assert self.mm_0 is not None and w.mm_0_bias is not None
        assert self.mm_2 is not None and w.mm_2_bias is not None
        merged = F.layer_norm(hidden.float(), (hid,), w.post_ln_weight, w.post_ln_bias, cfg.eps).to(torch.bfloat16)
        merged = merged.view(N // 4, hid * 4).contiguous()
        merged = F.gelu(self.mm_0(merged) + w.mm_0_bias)
        result = self.mm_2(merged) + w.mm_2_bias
        output_rows = torch.arange(N // 4, device=self.device)
        return result.masked_fill((output_rows >= metadata.num_patches // 4)[:, None], 0)

    def __call__(self, pixels: torch.Tensor | None, metadata: VisionMetadata) -> torch.Tensor:
        cfg = self.config
        N = self.capacity
        hid = cfg.hidden_size
        out_hid = cfg.out_hidden_size
        live_patches = metadata.num_patches.to(torch.int32).contiguous()
        live_features = (live_patches // 4).contiguous()

        if self.world_size == 1:
            assert pixels is not None
            hidden = self._run_patch_embed(pixels, metadata)
            hidden = self._run_blocks(hidden, metadata)
            return self._run_merger(hidden, metadata)

        assert self.bridge is not None
        if self.world_size == 2:
            merged_send: torch.Tensor | None = None
            if self.rank == 1:
                assert pixels is not None
                hidden = self._run_patch_embed(pixels, metadata)
                hidden = self._run_blocks(hidden, metadata)
                merged_send = self._run_merger(hidden, metadata)
                del hidden
            out_r0 = torch.zeros((N // 4, out_hid), dtype=torch.bfloat16, device=self.device) if self.rank == 0 else None
            self.bridge.send_recv(
                1, 0, merged_send, out_r0, d_active_m=live_features, row_bytes=out_hid * 2,
            )
            if self.rank == 0:
                assert out_r0 is not None
                return out_r0
            return torch.empty((1, out_hid), dtype=torch.bfloat16, device=self.device)

        # PP=3 ring: Rank 1 (patch+pos+0..13) -> Rank 2 (14..26+merger) -> Rank 0 (recv & publish only)
        h_send_r1: torch.Tensor | None = None
        if self.rank == 1:
            assert pixels is not None
            hidden = self._run_patch_embed(pixels, metadata)
            h_send_r1 = self._run_blocks(hidden, metadata) if self.block_ops else hidden
            del hidden

        h_recv_r2 = torch.empty((N, hid), dtype=torch.bfloat16, device=self.device) if self.rank == 2 else None
        self.bridge.send_recv(
            1, 2, h_send_r1, h_recv_r2, d_active_m=live_patches, row_bytes=hid * 2,
        )
        del h_send_r1

        merged_send_r2: torch.Tensor | None = None
        if self.rank == 2:
            assert h_recv_r2 is not None
            h_r2 = self._run_blocks(h_recv_r2, metadata)
            del h_recv_r2
            merged_send_r2 = self._run_merger(h_r2, metadata)
            del h_r2

        out_r0 = torch.zeros((N // 4, out_hid), dtype=torch.bfloat16, device=self.device) if self.rank == 0 else None
        self.bridge.send_recv(
            2, 0, merged_send_r2, out_r0, d_active_m=live_features, row_bytes=out_hid * 2,
        )
        del merged_send_r2
        if self.rank == 0:
            assert out_r0 is not None
            return out_r0
        return torch.empty((1, out_hid), dtype=torch.bfloat16, device=self.device)


class PreparedQwen4VisionGeneration:
    """Validate/sanitize uploaded patches on all ranks, run PP-sharded ViT, and publish on Rank 0."""

    def __init__(
        self,
        encoder: PreparedQwen4Vision,
        inputs: VisionInputs,
        requests,
        feature_slot: torch.Tensor,
        *,
        feature_capacity: int,
        image_slots: int,
        state=None,
        completion=None,
        frame=None,
        sequence=None,
    ):
        self.encoder = encoder
        self.inputs = inputs
        self.requests = requests
        self.feature_slot = feature_slot
        self.feature_capacity = feature_capacity
        self.image_slots = image_slots
        self.state = state
        self.rank = encoder.rank
        if self.rank == 0:
            assert state is not None and completion is not None and frame is not None and sequence is not None
            self.publish: PreparedFeaturePublication | None = PreparedFeaturePublication(
                state, inputs, completion, frame, sequence,
            )
            self.peer_gen: torch.Tensor | None = None
            self.peer_cnt: torch.Tensor | None = None
        else:
            self.publish = None
            dev = inputs.vision_num_patches.device
            self.peer_gen = torch.zeros(requests.capacity, dtype=torch.int64, device=dev)
            self.peer_cnt = torch.zeros(requests.capacity, dtype=torch.int32, device=dev)

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return self.encoder.scratch_tensors()

    def __call__(self):
        return self.forward()

    def forward(self):
        e, i, r = self.encoder, self.inputs, self.requests
        capacity = e.capacity
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count, offset = i.vision_num_patches, i.vision_feature_offset
        features = count // 4
        vis_gen = self.state.generation if self.state is not None else self.peer_gen
        vis_cnt = self.state.count if self.state is not None else self.peer_cnt
        assert vis_gen is not None and vis_cnt is not None

        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation > 0) & (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (count > 0) & (count <= capacity) & (count % 4 == 0)
        same_epoch = vis_gen[slot] == i.vision_generation
        valid &= (offset >= 0) & (offset.long() + features.long() <= self.feature_capacity)
        valid &= offset == torch.where(same_epoch, vis_cnt[slot], 0)
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count)
        valid &= (self.feature_slot >= 0) & (self.feature_slot < self.image_slots)
        live = torch.arange(capacity, device=count.device) < count
        pixels = i.vision_pixel_values[:capacity] if i.vision_pixel_values is not None else None
        indices = i.vision_interpolation_indices[:capacity]
        weights = i.vision_interpolation_weights[:capacity]
        positions = i.vision_position_ids[:capacity]
        if pixels is not None:
            valid &= (~live[:, None] | torch.isfinite(pixels)).all()
        valid &= (~live[:, None] | ((indices >= 0) & (indices < e.config.num_position_embeddings))).all()
        valid &= (~live[:, None] | ((weights >= 0.0) & (weights <= 1.0))).all()
        valid &= (~live[:, None] | ((positions >= 0) & (positions < PATCHES))).all()
        errors = (~valid).to(torch.int32)
        m = VisionMetadata(
            torch.where(valid & live[:, None], indices, 0),
            torch.where(valid & live[:, None], weights, 0.0),
            torch.where(valid & live[:, None], positions, 0),
            torch.where(valid, i.vision_cu_seqlens, 0),
            torch.where(valid, count, 0),
        )
        sanitized_pixels = (
            torch.where(valid & live[:, None], pixels.to(torch.bfloat16), 0.0)
            if pixels is not None
            else None
        )
        output = e(sanitized_pixels, m)
        live_features = m.num_patches // 4
        if self.rank == 0:
            assert self.publish is not None
            feature_live = torch.arange(capacity // 4, device=count.device) < live_features
            finite = (~feature_live[:, None] | torch.isfinite(output)).all()
            errors = errors | (~finite).to(torch.int32) * 64
            self.publish(output, live_features, errors)
        else:
            # Mirror Rank 0 feature generation/count progression so peer validation stays bit-exact.
            ok = errors == 0
            slot_mask = torch.arange(r.capacity, device=count.device) == i.vision_slot
            upd = ok & slot_mask
            vis_gen.copy_(torch.where(upd, i.vision_generation, vis_gen))
            vis_cnt.copy_(torch.where(upd, offset + live_features, vis_cnt))
        del output
        return errors

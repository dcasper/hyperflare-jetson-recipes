# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 Q8_0 + BF16-KV DFlash-2 context absorption, parallel block drafter, and GPU-guarded
Early-Reject Split-Verify rounds for PP=2 / PP=3 Qwen4-35B-A3B.

Architecture:
  - 5-layer DFlash-2 backbone + fc + ctx_kv in aligned Q8_0 (Q8Linear + Q8SwiGLU)
  - Q8CandidateSelector with Q8_0 predecessor/successor codebooks (rank 256, top-16)
  - Exact BF16 sliding-window ring KV cache [5, 1, 2, 2048, 128] (20 MiB, supports full 125K+ context)
  - Captures target `next_mix` hidden taps (layers [20, 24, 28, 32, 36] for target_layer_ids [19,23,27,31,35])
  - GPU-guarded in-graph Early-Reject for w in (4, 6, 8) (2x2, 3x2, 4x2 micro-pipelined Split-Verify)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import torch
import torch.nn.functional as F

from ignition.components.sampling import ERROR, RUNNING
from ignition.components.state import save_hidden
from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container

from hyperflare_jetson_recipes.components.candidate_selector_sm87 import Q8CandidateSelector
from hyperflare_jetson_recipes.components.draft_sampling import DRAFT_CANDIDATES, PreparedDraftDistribution
from hyperflare_jetson_recipes.components.gated_delta_sm87 import (
    GDNSpecRecords,
    gdn_commit_all,
)
from hyperflare_jetson_recipes.components.grouped_convolution_sm87 import Q8GroupedConvolution
from hyperflare_jetson_recipes.components.nvfp4_moe import (
    qwen4_q4_0_shortlist_logits_f32,
    qwen4_shortlist_early_reject_i32,
    qwen4_vocab_top63_i32,
)
from hyperflare_jetson_recipes.components.pq2_q8_linear import (
    Q4Linear,
    Q8Linear,
    Q8SwiGLU,
    op_fused_dflash_qkv_norm_rope_bf16,
    q4_0_embedding,
)
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace, fused_add_rmsnorm
from hyperflare_jetson_recipes.components.roce_sm87 import SM87PPBridge
from hyperflare_jetson_recipes.components.runtime_helpers import (
    Metadata,
    PreparedGeneration,
    rotary_positions,
)
from hyperflare_jetson_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    TARGET_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)

from .config import PAGE_TOKENS, Qwen4Config
from .decoder import PreparedQwen4Decoder, commit_ple_deferred
from .disk_ple import DiskPLEState
from .pool import ShardedQwen4Pool, rank_gdn_layers
from .weights import Qwen4Weights


@dataclass(frozen=True)
class Qwen4DFlash2Config:
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    sliding_window: int
    block_size: int
    mask_token_id: int
    target_layer_ids: tuple[int, ...]
    tap_capture_layers: tuple[int, ...]  # layer_id + 1 (hc_mix entering next layer)
    conv_group_size: int
    selector_rank: int
    selector_top_k: int
    block_causal: bool

    @classmethod
    def from_dir(cls, dflash_dir: Path) -> Qwen4DFlash2Config:
        raw = json.loads((Path(dflash_dir) / "config.json").read_text(encoding="utf-8"))
        dc = raw["dflash_config"]
        targets = tuple(int(x) for x in dc["target_layer_ids"])
        return cls(
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            num_layers=int(raw["num_hidden_layers"]),
            num_heads=int(raw["num_attention_heads"]),
            num_kv_heads=int(raw["num_key_value_heads"]),
            head_dim=int(raw["head_dim"]),
            vocab_size=int(raw["vocab_size"]),
            rms_norm_eps=float(raw["rms_norm_eps"]),
            rope_theta=float(raw["rope_theta"]),
            sliding_window=int(raw.get("sliding_window", 2048)),
            block_size=int(dc["block_size"]),
            mask_token_id=int(dc["mask_token_id"]),
            target_layer_ids=targets,
            tap_capture_layers=tuple(t + 1 for t in targets),
            conv_group_size=int(dc["conv_group_size"]),
            selector_rank=int(dc["selector_rank"]),
            selector_top_k=int(dc["selector_top_k"]),
            block_causal=bool(raw.get("is_causal", True)),
        )


@weight_container(("qs", "scales"))
@dataclass
class Q8Weight:
    name: str
    qs: torch.Tensor
    scales: torch.Tensor
    out_features: int
    in_features: int


@weight_container((
    "attn_norm", "ffn_norm", "q_norm", "k_norm",
    "qkv", "o_proj",
    "attn_conv_proj", "attn_conv_base",
    "ffn_conv_proj", "ffn_conv_base",
    "ffn_up_gate", "ffn_down",
))
@dataclass
class Qwen4DFlash2LayerWeights:
    index: int
    attn_norm: torch.Tensor
    ffn_norm: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    qkv: Q8Weight
    o_proj: Q8Weight
    attn_conv_proj: Q8Weight
    attn_conv_base: torch.Tensor
    ffn_conv_proj: Q8Weight
    ffn_conv_base: torch.Tensor
    ffn_up_gate: Q8Weight
    ffn_down: Q8Weight


@weight_container((
    "fc", "enc_norm", "out_norm", "ctx_kv", "ctx_k_norms",
    "selector_hidden", "selector_pred", "selector_succ",
    "layers",
))
@dataclass
class Qwen4DFlash2Weights:
    config: Qwen4DFlash2Config
    fc: Q8Weight
    enc_norm: torch.Tensor
    out_norm: torch.Tensor
    ctx_kv: Q8Weight
    ctx_k_norms: torch.Tensor
    selector_hidden: Q8Weight
    selector_pred: Q8Weight
    selector_succ: Q8Weight
    layers: tuple[Qwen4DFlash2LayerWeights, ...]
    allocated_bytes: int = 0


def _read_safetensors_cpu(path: Path) -> dict[str, torch.Tensor]:
    dt_map = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        out: dict[str, torch.Tensor] = {}
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            o0, o1 = meta["data_offsets"]
            f.seek(base + o0)
            raw = f.read(o1 - o0)
            out[k] = (
                torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                .view(dt_map[meta["dtype"]])
                .reshape(meta["shape"])
                .clone()
            )
        return out


def _pack_q8_persistent(t: torch.Tensor, device: torch.device, name: str) -> tuple[Q8Weight, int]:
    N, K = int(t.shape[0]), int(t.shape[1])
    if K % 32 != 0:
        raise ValueError(f"Q8Weight {name} requires K % 32 == 0, got {K}")
    bpr = K // 32
    nb32 = N * bpr
    qs_all = persistent_empty((nb32 * 8,), torch.int32, device)
    sc_all = persistent_empty((nb32,), torch.float16, device)
    chunk = 8192
    for r0 in range(0, N, chunk):
        r1 = min(r0 + chunk, N)
        w = t[r0:r1].to(device=device, dtype=torch.float32).view(r1 - r0, bpr, 32)
        sc = (w.abs().amax(dim=-1) / 127.0).clamp(min=1e-12).to(torch.float16)
        q = (w / sc.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).contiguous()
        qs_all[r0 * bpr * 8 : r1 * bpr * 8].copy_(q.view(torch.int32).reshape(-1))
        sc_all[r0 * bpr : r1 * bpr].copy_(sc.reshape(-1))
        del w, sc, q
    nbytes = int(qs_all.nbytes + sc_all.nbytes)
    return Q8Weight(name=name, qs=qs_all, scales=sc_all, out_features=N, in_features=K), nbytes


def load_qwen4_dflash2_weights(dflash_dir: Path, device: torch.device) -> Qwen4DFlash2Weights:
    dflash_dir = Path(dflash_dir).resolve()
    df_cfg = Qwen4DFlash2Config.from_dir(dflash_dir)
    sd = _read_safetensors_cpu(dflash_dir / "model.safetensors")
    alloc = 0

    def _p(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        nonlocal alloc
        out = persistent_copy(t.to(device=device, dtype=dtype).contiguous())
        alloc += int(out.nbytes)
        return out

    fc, nb = _pack_q8_persistent(sd["fc.weight"], device, "dflash.fc")
    alloc += nb
    enc_norm = _p(sd["hidden_norm.weight"], torch.float32)
    out_norm = _p(sd["norm.weight"], torch.float32)

    ctx_parts = []
    k_norms = []
    for i in range(df_cfg.num_layers):
        ctx_parts.append(sd[f"layers.{i}.self_attn.k_proj.weight"])
        ctx_parts.append(sd[f"layers.{i}.self_attn.v_proj.weight"])
        k_norms.append(sd[f"layers.{i}.self_attn.k_norm.weight"].float())
    ctx_kv, nb = _pack_q8_persistent(torch.cat(ctx_parts, dim=0), device, "dflash.ctx_kv")
    alloc += nb
    ctx_k_norms = _p(torch.stack(k_norms, dim=0), torch.float32)

    layers: list[Qwen4DFlash2LayerWeights] = []
    for i in range(df_cfg.num_layers):
        p = f"layers.{i}."
        qkv, nb = _pack_q8_persistent(
            torch.cat(
                (sd[p + "self_attn.q_proj.weight"], sd[p + "self_attn.k_proj.weight"], sd[p + "self_attn.v_proj.weight"]),
                dim=0,
            ),
            device, p + "qkv",
        )
        alloc += nb
        o_proj, nb = _pack_q8_persistent(sd[p + "self_attn.o_proj.weight"], device, p + "o_proj")
        alloc += nb
        # Q8SwiGLU expects row-interleaved (up row 2r, gate row 2r+1)
        ug_cat = torch.stack(
            (sd[p + "mlp.up_proj.weight"], sd[p + "mlp.gate_proj.weight"]), dim=1
        ).reshape(2 * df_cfg.intermediate_size, df_cfg.hidden_size).contiguous()
        ffn_ug, nb = _pack_q8_persistent(ug_cat, device, p + "ffn_up_gate")
        ffn_ug = Q8Weight(
            name=p + "ffn_up_gate",
            qs=ffn_ug.qs,
            scales=ffn_ug.scales,
            out_features=df_cfg.intermediate_size,
            in_features=df_cfg.hidden_size,
        )
        alloc += nb
        ffn_down, nb = _pack_q8_persistent(sd[p + "mlp.down_proj.weight"], device, p + "ffn_down")
        alloc += nb
        ac_proj, nb = _pack_q8_persistent(sd[p + "attention_conv.kernel_projection.weight"], device, p + "ac_proj")
        alloc += nb
        mc_proj, nb = _pack_q8_persistent(sd[p + "mlp_conv.kernel_projection.weight"], device, p + "mc_proj")
        alloc += nb

        layers.append(
            Qwen4DFlash2LayerWeights(
                index=i,
                attn_norm=_p(sd[p + "input_layernorm.weight"], torch.float32),
                ffn_norm=_p(sd[p + "post_attention_layernorm.weight"], torch.float32),
                q_norm=_p(sd[p + "self_attn.q_norm.weight"], torch.float32),
                k_norm=_p(sd[p + "self_attn.k_norm.weight"], torch.float32),
                qkv=qkv,
                o_proj=o_proj,
                attn_conv_proj=ac_proj,
                attn_conv_base=_p(sd[p + "attention_conv.base_kernel"], torch.bfloat16),
                ffn_conv_proj=mc_proj,
                ffn_conv_base=_p(sd[p + "mlp_conv.base_kernel"], torch.bfloat16),
                ffn_up_gate=ffn_ug,
                ffn_down=ffn_down,
            )
        )

    sel_h, nb = _pack_q8_persistent(sd["candidate_selector.hidden_projection.weight"], device, "dflash.sel_h")
    alloc += nb
    sel_pred, nb = _pack_q8_persistent(sd["candidate_selector.predecessor_codebook"], device, "dflash.sel_pred")
    alloc += nb
    sel_succ, nb = _pack_q8_persistent(sd["candidate_selector.successor_codebook"], device, "dflash.sel_succ")
    alloc += nb
    del sd

    return Qwen4DFlash2Weights(
        config=df_cfg,
        fc=fc,
        enc_norm=enc_norm,
        out_norm=out_norm,
        ctx_kv=ctx_kv,
        ctx_k_norms=ctx_k_norms,
        selector_hidden=sel_h,
        selector_pred=sel_pred,
        selector_succ=sel_succ,
        layers=tuple(layers),
        allocated_bytes=alloc,
    )


class Qwen4DFlash2KVState:
    """Per-slot sliding-window BF16 context KV ring buffer [L, capacity, HKV, SWA+1+blk, HD] on Rank 0.

    Slot `swa` is a dedicated trash slot for invalid/padded tokens so they never overwrite slot 0.
    `ring_gen` and `ring_pos` tag every (request_slot, ring_pos) entry to prevent stale cross-request KV contamination.
    """

    def __init__(self, df_cfg: Qwen4DFlash2Config, device: torch.device, capacity: int = 1):
        self.config = df_cfg
        self.capacity = int(capacity)
        self.swa = int(df_cfg.sliding_window)
        self.max_block_size = 16
        self.k_ctx = torch.zeros(
            (df_cfg.num_layers, self.capacity, df_cfg.num_kv_heads, self.swa + 1 + self.max_block_size, df_cfg.head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        self.v_ctx = torch.zeros(
            (df_cfg.num_layers, self.capacity, df_cfg.num_kv_heads, self.swa + 1 + self.max_block_size, df_cfg.head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        self.ring_pos = torch.full((self.capacity, self.swa + 1), -1, dtype=torch.int32, device=device)
        self.ring_gen = torch.full((self.capacity, self.swa + 1), -1, dtype=torch.int64, device=device)

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.k_ctx, self.v_ctx)


class PreparedQwen4DFlash2Context:
    """Project accepted target `next_mix` taps and write K/V into BF16 sliding-window ring KV."""

    def __init__(
        self,
        df_weights: Qwen4DFlash2Weights,
        kv_state: Qwen4DFlash2KVState,
        *,
        q4_ws: PTQ1Workspace,
        device: torch.device,
    ):
        self.df = df_weights
        self.df_cfg = df_weights.config
        self.kv_state = kv_state
        self.device = device
        self.fc = Q8Linear(df_weights.fc.qs, df_weights.fc.scales, df_weights.fc.out_features, df_weights.fc.in_features, workspace=q4_ws)
        self.ctx_kv = Q8Linear(
            df_weights.ctx_kv.qs, df_weights.ctx_kv.scales,
            df_weights.ctx_kv.out_features, df_weights.ctx_kv.in_features, workspace=q4_ws,
        )
        inv = 1.0 / (
            self.df_cfg.rope_theta
            ** (torch.arange(0, self.df_cfg.head_dim, 2, dtype=torch.float32, device=device) / self.df_cfg.head_dim)
        )
        self.inv_freq = persistent_copy(inv.contiguous())

    def project_kv(self, aux_c: torch.Tensor) -> torch.Tensor:
        proj = self.fc(aux_c.contiguous())
        pn = fused_add_rmsnorm(proj, None, self.df.enc_norm, torch.empty_like(proj), self.df_cfg.rms_norm_eps)
        return self.ctx_kv(pn)

    def _scatter_kv_slice(
        self,
        kv: torch.Tensor,
        pos_c: torch.Tensor,
        valid_c: torch.Tensor,
        gen_c: torch.Tensor,
        slot_c: torch.Tensor,
    ) -> None:
        df_cfg = self.df_cfg
        swa = self.kv_state.swa
        T = int(kv.shape[0])
        safe_pos = pos_c.clamp_min(0)
        # Route invalid/padded tokens to each slot's dedicated trash slot `swa` so they NEVER overwrite live ring entries!
        dst_slots = torch.where(valid_c, safe_pos.remainder(swa), swa)
        ang = safe_pos.float()[:, None] * self.inv_freq[None, :]
        cs = ang.cos().unsqueeze(1)
        sn = ang.sin().unsqueeze(1)
        kv_stride = df_cfg.num_kv_heads * df_cfg.head_dim

        for i in range(df_cfg.num_layers):
            k_raw = kv[:, i * 2 * kv_stride : i * 2 * kv_stride + kv_stride].view(T, df_cfg.num_kv_heads, df_cfg.head_dim).float()
            k_n = k_raw * torch.rsqrt(k_raw.pow(2).mean(-1, keepdim=True) + df_cfg.rms_norm_eps) * self.df.ctx_k_norms[i]
            k1, k2 = k_n[..., :64], k_n[..., 64:]
            k_rot = torch.cat((k1 * cs - k2 * sn, k2 * cs + k1 * sn), dim=-1).to(torch.bfloat16)  # [T, 2, 128]
            v_raw = kv[:, i * 2 * kv_stride + kv_stride : (i + 1) * 2 * kv_stride].view(T, df_cfg.num_kv_heads, df_cfg.head_dim)

            self.kv_state.k_ctx[i].transpose(1, 2)[slot_c, dst_slots] = k_rot
            self.kv_state.v_ctx[i].transpose(1, 2)[slot_c, dst_slots] = v_raw

        neg1_i32 = torch.full((T,), -1, dtype=torch.int32, device=self.device)
        neg1_i64 = torch.full((T,), -1, dtype=torch.int64, device=self.device)
        self.kv_state.ring_pos[slot_c, dst_slots] = torch.where(valid_c, safe_pos.to(torch.int32), neg1_i32)
        self.kv_state.ring_gen[slot_c, dst_slots] = torch.where(valid_c, gen_c, neg1_i64)

    def _absorb_slice(
        self,
        aux_c: torch.Tensor,
        pos_c: torch.Tensor,
        valid_c: torch.Tensor,
        gen_c: torch.Tensor,
        slot_c: torch.Tensor,
    ) -> None:
        aux_c = torch.where(valid_c[:, None], aux_c, 0)
        kv = self.project_kv(aux_c)
        self._scatter_kv_slice(kv, pos_c, valid_c, gen_c, slot_c)

    def absorb_preprojected_kv(
        self,
        kv: torch.Tensor,
        counts: torch.Tensor,
        metadata: Metadata,
        req_gens: torch.Tensor,
        safe_slots: torch.Tensor,
    ) -> None:
        positions = metadata.positions
        req_idx = metadata.requests
        offset = positions - metadata.starts[req_idx]
        valid = (positions >= 0) & (offset >= 0) & (offset < counts[req_idx])
        self._scatter_kv_slice(kv, positions, valid, req_gens[req_idx], safe_slots[req_idx])

    def absorb_chunk(
        self,
        aux_c: torch.Tensor,
        start_idx: int,
        counts: torch.Tensor,
        metadata: Metadata,
        req_gens: torch.Tensor,
        safe_slots: torch.Tensor,
    ) -> None:
        T_c = int(aux_c.shape[0])
        e0 = start_idx + T_c
        pos_c = metadata.positions[start_idx:e0]
        req_c = metadata.requests[start_idx:e0]
        offset_c = pos_c - metadata.starts[req_c]
        valid_c = (pos_c >= 0) & (offset_c >= 0) & (offset_c < counts[req_c])
        self._absorb_slice(aux_c.contiguous(), pos_c, valid_c, req_gens[req_c], safe_slots[req_c])

    def __call__(
        self,
        auxiliary: torch.Tensor,
        counts: torch.Tensor,
        metadata: Metadata,
        req_gens: torch.Tensor,
        safe_slots: torch.Tensor,
    ) -> None:
        positions = metadata.positions
        req_idx = metadata.requests
        offset = positions - metadata.starts[req_idx]
        count = counts[req_idx]
        valid = (positions >= 0) & (offset >= 0) & (offset < count)
        gen_all = req_gens[req_idx]
        slot_all = safe_slots[req_idx]
        T = int(auxiliary.shape[0])
        if T <= 512:
            self._absorb_slice(auxiliary.contiguous(), positions, valid, gen_all, slot_all)
            return
        for s0 in range(0, T, 512):
            e0 = min(s0 + 512, T)
            self._absorb_slice(
                auxiliary[s0:e0].contiguous(), positions[s0:e0], valid[s0:e0], gen_all[s0:e0], slot_all[s0:e0],
            )


class PreparedQwen4DFlash2Draft:
    """5-layer Q8_0 DFlash-2 parallel block drafter with exact BF16 sliding-window KV & Q8 selector."""

    def __init__(
        self,
        weights: Qwen4Weights,
        df_weights: Qwen4DFlash2Weights,
        kv_state: Qwen4DFlash2KVState,
        *,
        batch: int,
        width: int,
        q4_ws: PTQ1Workspace,
        device: torch.device,
    ):
        assert weights.embed is not None and weights.lm_head is not None
        self.weights = weights
        self.df = df_weights
        self.df_cfg = df_weights.config
        self.kv_state = kv_state
        self.batch = batch
        self.width = width
        self.block_size = max(self.df_cfg.block_size, width)
        self.device = device
        if batch not in (1, 2):
            raise ValueError(f"PreparedQwen4DFlash2Draft supports batch in (1, 2), got {batch}")

        inv = 1.0 / (
            self.df_cfg.rope_theta
            ** (torch.arange(0, self.df_cfg.head_dim, 2, dtype=torch.float32, device=device) / self.df_cfg.head_dim)
        )
        self.inv_freq = persistent_copy(inv.contiguous())
        self.ctx_idx = persistent_copy(torch.arange(self.kv_state.swa, dtype=torch.int32, device=device))
        self.blk_tril = persistent_copy(
            torch.tril(torch.ones((self.block_size, self.block_size), dtype=torch.bool, device=device))
        )

        self.layer_ops = []
        for lw in df_weights.layers:
            self.layer_ops.append({
                "index": lw.index,
                "w": lw,
                "qkv": Q8Linear(lw.qkv.qs, lw.qkv.scales, lw.qkv.out_features, lw.qkv.in_features, workspace=q4_ws),
                "o_proj": Q8Linear(lw.o_proj.qs, lw.o_proj.scales, lw.o_proj.out_features, lw.o_proj.in_features, workspace=q4_ws),
                "attn_conv": Q8GroupedConvolution(
                    Q8Linear(lw.attn_conv_proj.qs, lw.attn_conv_proj.scales, lw.attn_conv_proj.out_features, lw.attn_conv_proj.in_features, workspace=q4_ws),
                    lw.attn_conv_base,
                    block_size=self.block_size,
                    group_size=self.df_cfg.conv_group_size,
                ),
                "ffn_conv": Q8GroupedConvolution(
                    Q8Linear(lw.ffn_conv_proj.qs, lw.ffn_conv_proj.scales, lw.ffn_conv_proj.out_features, lw.ffn_conv_proj.in_features, workspace=q4_ws),
                    lw.ffn_conv_base,
                    block_size=self.block_size,
                    group_size=self.df_cfg.conv_group_size,
                ),
                "ffn_swiglu": Q8SwiGLU(lw.ffn_up_gate.qs, lw.ffn_up_gate.scales, lw.ffn_up_gate.out_features, lw.ffn_up_gate.in_features, workspace=q4_ws),
                "ffn_down": Q8Linear(lw.ffn_down.qs, lw.ffn_down.scales, lw.ffn_down.out_features, lw.ffn_down.in_features, workspace=q4_ws),
            })

        self.lm_head = Q4Linear(
            weights.lm_head.qs, weights.lm_head.scales,
            weights.lm_head.out_features, weights.lm_head.in_features,
            workspace=q4_ws, use_hmma_prefill=True,
        )
        self.selector = Q8CandidateSelector(
            Q8Linear(
                df_weights.selector_hidden.qs, df_weights.selector_hidden.scales,
                df_weights.selector_hidden.out_features, df_weights.selector_hidden.in_features, workspace=q4_ws,
            ),
            df_weights.selector_pred.qs, df_weights.selector_pred.scales,
            df_weights.selector_succ.qs, df_weights.selector_succ.scales,
            vocab_size=self.df_cfg.vocab_size,
            rank=self.df_cfg.selector_rank,
            top_k=self.df_cfg.selector_top_k,
            quant_mode="q8_0",
        )

    def __call__(
        self,
        tok_ids: torch.Tensor,      # [b * blk] int32
        before_i32: torch.Tensor,   # [b] int32 (ctx_len)
        req_gens: torch.Tensor,     # [b] int64 (request generations)
        safe_slots: torch.Tensor,   # [b] int64 (request slot indices in [0, capacity))
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        df_cfg = self.df_cfg
        b = self.batch
        T = self.block_size
        BT = b * T
        swa = self.kv_state.swa
        dev = self.device

        assert self.weights.embed is not None
        hidden = q4_0_embedding(
            self.weights.embed.qs, self.weights.embed.scales, tok_ids,
            vocab_size=df_cfg.vocab_size, hidden_size=df_cfg.hidden_size,
        )

        positions = (
            before_i32.clamp_min(0).to(torch.float32)[:, None]
            + torch.arange(T, dtype=torch.float32, device=dev)[None, :]
        ).reshape(BT)
        ang = positions[:, None] * self.inv_freq[None, :]
        cos_buf = ang.cos().contiguous()
        sin_buf = ang.sin().contiguous()

        # Per-slot generation-tagged sliding-window ring mask: excludes stale slots from prior/other requests!
        r_gen = self.kv_state.ring_gen.index_select(0, safe_slots)[:, :swa]  # [b, swa]
        r_pos = self.kv_state.ring_pos.index_select(0, safe_slots)[:, :swa]  # [b, swa]
        slot_ok = (r_gen == req_gens[:, None]) & (r_pos >= 0) & (r_pos < before_i32[:, None])  # [b, swa]
        ctx_valid = slot_ok.unsqueeze(1).expand(b, T, swa)
        sink_mask = torch.zeros((b, T, 1), dtype=torch.bool, device=dev)
        blk_mask = (
            self.blk_tril if df_cfg.block_causal else torch.ones((T, T), dtype=torch.bool, device=dev)
        ).unsqueeze(0).expand(b, T, T)
        full_mask = torch.cat((ctx_valid, sink_mask, blk_mask), dim=2).unsqueeze(1)  # [b, 1, T, swa+1+T]

        for ops in self.layer_ops:
            lw = ops["w"]
            normed = fused_add_rmsnorm(hidden, None, lw.attn_norm, torch.empty_like(hidden), df_cfg.rms_norm_eps)
            attn_in, attn_coeff = ops["attn_conv"].prepare(normed)
            qkv = ops["qkv"](attn_in)

            q = torch.empty((BT, df_cfg.num_heads, df_cfg.head_dim), dtype=torch.bfloat16, device=dev)
            k_blk = torch.empty((BT, df_cfg.num_kv_heads, df_cfg.head_dim), dtype=torch.bfloat16, device=dev)
            v_blk = torch.empty((BT, df_cfg.num_kv_heads, df_cfg.head_dim), dtype=torch.bfloat16, device=dev)
            op_fused_dflash_qkv_norm_rope_bf16(
                qkv, lw.q_norm, lw.k_norm, cos_buf, sin_buf,
                q, k_blk, v_blk, df_cfg.num_heads, df_cfg.num_kv_heads, float(df_cfg.rms_norm_eps),
            )

            li = ops["index"]
            q_b = q.view(b, T, df_cfg.num_heads, df_cfg.head_dim).transpose(1, 2)
            k_blk_b = k_blk.view(b, T, df_cfg.num_kv_heads, df_cfg.head_dim).transpose(1, 2)
            v_blk_b = v_blk.view(b, T, df_cfg.num_kv_heads, df_cfg.head_dim).transpose(1, 2)
            k_ctx_b = self.kv_state.k_ctx[li].index_select(0, safe_slots)[:, :, : swa + 1, :]
            v_ctx_b = self.kv_state.v_ctx[li].index_select(0, safe_slots)[:, :, : swa + 1, :]
            k_all = torch.cat((k_ctx_b, k_blk_b), dim=2)
            v_all = torch.cat((v_ctx_b, v_blk_b), dim=2)
            attended = F.scaled_dot_product_attention(
                q_b, k_all, v_all, attn_mask=full_mask, enable_gqa=True,
            ).transpose(1, 2).reshape(BT, df_cfg.num_heads * df_cfg.head_dim).contiguous()

            attn_out = ops["o_proj"](attended)
            hidden = hidden + ops["attn_conv"].finish(attn_out, attn_coeff)

            normed_f = fused_add_rmsnorm(hidden, None, lw.ffn_norm, torch.empty_like(hidden), df_cfg.rms_norm_eps)
            ffn_in, ffn_coeff = ops["ffn_conv"].prepare(normed_f)
            ffn_mid = ops["ffn_swiglu"](ffn_in)
            ffn_out = ops["ffn_down"](ffn_mid)
            hidden = hidden + ops["ffn_conv"].finish(ffn_out, ffn_coeff)

        pred_h = hidden.view(b, T, df_cfg.hidden_size)[:, 1 : self.width, :].reshape(b * (self.width - 1), df_cfg.hidden_size).contiguous()
        normed_pred = fused_add_rmsnorm(pred_h, None, self.df.out_norm, torch.empty_like(pred_h), df_cfg.rms_norm_eps)
        logits = self.lm_head(normed_pred).view(b, self.width - 1, df_cfg.vocab_size)
        sel_feats = self.selector.prepare_features(normed_pred.view(b, self.width - 1, df_cfg.hidden_size))
        er_top63 = None
        if b == 1 and self.width in (4, 6, 8, 9, 10, 12):
            # Single top-63 scan yields both selector top-16 unary shortlist and Early-Reject top-63 (-0.40 ms/round!)
            top_k_sel = self.selector.top_k
            vals63, ids63 = logits.topk(max(63, top_k_sel), dim=-1, sorted=True)
            unary = vals63[..., :top_k_sel].float()
            shortlist_ids = ids63[..., :top_k_sel].long()
            er_top63 = ids63[0, :, :63].to(torch.int32).contiguous()
        else:
            unary, shortlist_ids = self.selector.prepare_shortlists(logits)
        return unary, shortlist_ids, sel_feats, er_top63


class PreparedQwen4DFlash2Prefill:
    """Rank-0 prefill followed by DFlash-2 BF16 sliding-window context absorption of all prompt tokens."""

    def __init__(
        self,
        generation: PreparedGeneration,
        context: PreparedQwen4DFlash2Context,
        inputs,
        requests,
        pool: ShardedQwen4Pool,
    ):
        self.generation = generation
        self.context = context
        self.inputs = inputs
        self.requests = requests
        self.pool = pool

    def __call__(self):
        metadata = self.generation.batch.begin()
        slot0 = self.inputs.row_slot_ids[:1].long().clamp(0, self.requests.capacity - 1)
        req_gens = self.requests.generation.index_select(0, slot0)
        dec = self.generation.decoder
        if dec.micro_chunk < dec.tokens:
            M_c = dec.micro_chunk
            def _absorb_chunk(ci: int, taps_c: torch.Tensor) -> None:
                self.context.absorb_chunk(taps_c, ci * M_c, metadata.lengths, metadata, req_gens, slot0)
            sample_hidden, logits, _ = dec(metadata, return_aux_taps=True, tap_chunk_fn=_absorb_chunk)
            save_hidden(sample_hidden, self.pool.last_hidden, metadata.state_rows, metadata.lengths > 0)
            self.generation.batch.finish(metadata)
            self.generation.sampling.run(logits)
        else:
            sample_hidden, logits, aux_taps = dec(metadata, return_aux_taps=True)
            save_hidden(sample_hidden, self.pool.last_hidden, metadata.state_rows, metadata.lengths > 0)
            self.generation.batch.finish(metadata)
            self.generation.sampling.run(logits)
            assert aux_taps is not None
            self.context(aux_taps, metadata.lengths, metadata, req_gens, slot0)


class PreparedQwen4DFlash2Round:
    """Rank-0 DFlash-2 speculative round with GPU-guarded in-graph Early-Reject Split-Verify!"""

    def __init__(
        self,
        weights: Qwen4Weights,
        df_weights: Qwen4DFlash2Weights,
        kv_state: Qwen4DFlash2KVState,
        pool: ShardedQwen4Pool,
        requests,
        inputs,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        bridge: SM87PPBridge,
        *,
        batch: int,
        width: int,
        max_pages: int,
        q4_ws: PTQ1Workspace,
        nv_ws,
        fi_ws,
        device: torch.device,
        rng: SpeculativeRngState,
        draft_generation: torch.Tensor,
        draft_offset: torch.Tensor,
        disk_ple: DiskPLEState | None = None,
        session=None,
    ):
        cfg = weights.config
        self.weights = weights
        self.config = cfg
        self.df_weights = df_weights
        self.df_cfg = df_weights.config
        self.kv_state = kv_state
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.bridge = bridge
        self.batch = batch
        self.width = width
        self.device = device
        self.rng = rng
        self.draft_generation = draft_generation
        self.draft_offset = draft_offset
        self.gdn_layers = rank_gdn_layers(cfg, weights.rank, weights.world_size, mtp=False)
        self.use_early_reject = (batch == 1 and width in (4, 6, 8, 9, 10, 12) and weights.world_size == 3)

        self.target_decoder = PreparedQwen4Decoder(
            weights, pool, bridge,
            tokens=batch * width,
            rows=batch,
            max_pages=max_pages,
            mode="verify" if width > 1 else "decode",
            q4_ws=q4_ws, nv_ws=nv_ws, fi_ws=fi_ws,
            device=device,
            disk_ple=disk_ple,
            sequence=sequence,
            logits_dtype=torch.bfloat16,
            dflash_taps=self.df_cfg.tap_capture_layers,
        )
        self.draft = (
            PreparedQwen4DFlash2Draft(
                weights, df_weights, kv_state,
                batch=batch, width=width, q4_ws=q4_ws, device=device,
            )
            if width > 1
            else None
        )
        self.context = PreparedQwen4DFlash2Context(df_weights, kv_state, q4_ws=q4_ws, device=device)

        args = (requests, inputs.row_slot_ids[:batch], inputs.row_generations[:batch], inputs.live_rows)
        drafts_ex = torch.zeros((batch, max(1, width - 1)), dtype=torch.int64, device=device)
        if width == 1:
            drafts_ex = torch.zeros((batch, 0), dtype=torch.int64, device=device)

        self.sampling_layouts = {
            "target": PreparedSpeculativeDistributions.scratch_layout(batch, width, cfg.vocab_size),
            "verify": PreparedStochasticVerification.scratch_layout(batch, width, cfg.vocab_size, inplace_probs=True),
        }
        scratch = self._sampling_scratch(device)

        target_logits_ex = torch.zeros((batch, width, cfg.vocab_size), dtype=torch.bfloat16, device=device)
        self.target_dist = PreparedSpeculativeDistributions(
            target_logits_ex, *args, drafts_ex,
            token_limits=inputs.query_lengths[:batch],
            workspace=scratch["target"],
        )
        self.target_dist.prepare()
        target_probs_ex = self.target_dist.probabilities
        target_valid_ex = self.target_dist.valid

        self.proposals = ()
        if width > 1:
            prop_scratch = {
                name: torch.empty(shape, dtype=dtype, device=device)
                for name, (shape, dtype) in PreparedDraftDistribution.scratch_layout(batch, 1, cfg.vocab_size).items()
            }
            draft_logits_ex = torch.zeros((batch, 1, cfg.vocab_size), dtype=torch.float32, device=device)
            seed_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
            off_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
            samp_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
            sl_scores_ex = torch.zeros((batch, self.df_cfg.selector_top_k), dtype=torch.float32, device=device)
            sl_ids_ex = torch.zeros((batch, self.df_cfg.selector_top_k), dtype=torch.int64, device=device)
            supp_ids_ex = torch.zeros((batch, DRAFT_CANDIDATES), dtype=torch.int64, device=device)
            supp_probs_ex = torch.zeros((batch, DRAFT_CANDIDATES), dtype=torch.float32, device=device)
            self.proposals = tuple(
                PreparedDraftDistribution(
                    draft_logits_ex, *args, drafts_ex, prefix_offset=i,
                    seed=seed_ex, offset=off_ex, sampled=samp_ex,
                    workspace=prop_scratch,
                )
                for i in range(width - 1)
            )
            for prop in self.proposals:
                prop.bind_shortlist_scores(sl_scores_ex, sl_ids_ex)
                prop.proposal.bind_support(supp_ids_ex, supp_probs_ex, write_dense=False)
                prop.prepare()
            del prop_scratch, draft_logits_ex

        probs_ex = torch.zeros((batch, width - 1, cfg.vocab_size), dtype=torch.float32, device=device)
        valid_ex = torch.zeros((batch, width - 1), dtype=torch.bool, device=device)
        self.verify = PreparedStochasticVerification(
            probs_ex, drafts_ex, target_probs_ex, *args,
            rng=rng, draft_valid=valid_ex, target_valid=target_valid_ex,
            token_limits=inputs.query_lengths[:batch], workspace=scratch["verify"],
            inplace_probs=True,
        )
        self.verify.prepare()

        candidates_ex = torch.zeros((batch, width), dtype=torch.int64, device=device)
        logits_commit_ex = torch.zeros((batch, width, cfg.vocab_size), dtype=torch.bfloat16, device=device)
        self.commit = PreparedSpeculativeCommit(
            requests, self.verify.output, candidates_ex,
            inputs.row_slot_ids[:batch], inputs.row_generations[:batch], inputs.live_rows,
            completion, frame, sequence,
            logits=logits_commit_ex, rng=rng, token_limits=inputs.query_lengths[:batch],
            draft_context_lag=0,
        )
        self.commit.prepare()

        self.target_dist.functional(session=session)
        for prop in self.proposals:
            prop.functional(session=session)
        self.verify.functional(session=session)
        self.commit.functional(session=session)
        del scratch, drafts_ex, target_probs_ex, target_valid_ex, probs_ex, valid_ex, candidates_ex, logits_commit_ex
        torch.cuda.empty_cache()

    def _sampling_scratch(self, device: torch.device, roles: tuple[str, ...] | None = None):
        selected = self.sampling_layouts.keys() if roles is None else roles
        return {
            role: {
                name: torch.empty(shape, dtype=dtype, device=device)
                for name, (shape, dtype) in self.sampling_layouts[role].items()
            }
            for role in selected
            if role in self.sampling_layouts
        }

    def __call__(self):
        b, w = self.batch, self.width
        inp, req = self.inputs, self.requests
        cfg = self.config
        device = self.device

        row_ids = torch.arange(b, device=device)
        slot_ids = torch.arange(req.capacity, device=device)
        block_ids = torch.arange(inp.page_tables.shape[1], device=device)

        slots = inp.row_slot_ids[:b].long()
        safe = slots.clamp(0, req.capacity - 1)
        limits = inp.query_lengths[:b]
        resident = (row_ids < inp.live_rows) & (slots >= 0) & (slots < req.capacity)
        resident &= inp.row_generations[:b] == req.generation[safe]
        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1
        before = req.consumed_tokens[safe]
        pending = req.pending_token[safe]
        end = before + limits

        valid = ~duplicate & (inp.live_rows <= b) & (limits >= 1) & (limits <= w)
        valid &= (before >= 0) & (end <= inp.page_tables.shape[1] * PAGE_TOKENS)
        pages = inp.page_tables[safe]
        valid &= (
            ((pages >= 0) & (pages < self.pool.memory_capacity[1]))
            | (block_ids >= (end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS)
        ).all(1)
        state_raw = inp.request_state_rows[safe, 0]
        valid &= (state_raw > 0) & (state_raw < self.pool.memory_capacity[0])
        valid &= (pending >= 0) & (pending < cfg.vocab_size)

        present = resident & (req.status[safe] == RUNNING)
        bad = present & ~valid
        bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad[None, :]).any(1)
        req.status.copy_(torch.where(bad_slots, ERROR, req.status))
        req.error_code.copy_(torch.where(bad_slots, 32, req.error_code))

        active = present & valid
        state_rows = torch.where(active, state_raw, 0)

        # ---- 1. DFlash-2 Parallel Block Drafting (Rank 0, ~9.5 ms for all 7 tokens!) ----
        drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        draft_support_ids = torch.zeros((b, w - 1, DRAFT_CANDIDATES), dtype=torch.int64, device=device)
        draft_support_probs = torch.zeros((b, w - 1, DRAFT_CANDIDATES), dtype=torch.float32, device=device)
        valid_draft = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        er_top63 = None

        if self.draft is not None:
            seed = req.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
            base_offset = torch.where(self.draft_generation[safe] == req.generation[safe], self.draft_offset[safe], 0)
            sampled = torch.zeros_like(before)

            blk = self.draft.block_size
            draft_tok_ids = torch.full((b, blk), self.df_cfg.mask_token_id, dtype=torch.int32, device=device)
            draft_tok_ids[:, 0] = torch.where(active, pending.to(torch.int32), torch.zeros_like(pending, dtype=torch.int32))
            req_gens = req.generation[safe]
            unary, shortlist_ids, sel_feats, er_top63 = self.draft(
                draft_tok_ids.reshape(b * blk).contiguous(), before.to(torch.int32), req_gens, safe,
            )

            markov_token = torch.where(active, pending, 0)
            prop_scratch = {
                name: torch.empty(shape, dtype=dtype, device=device)
                for name, (shape, dtype) in self.proposals[0].layout.items()
            }
            prop_scratch["support_ids"] = torch.empty((b, DRAFT_CANDIDATES), dtype=torch.int64, device=device)
            prop_scratch["support_probabilities"] = torch.empty((b, DRAFT_CANDIDATES), dtype=torch.float32, device=device)
            for i, proposal in enumerate(self.proposals):
                shortlist_scores = self.draft.selector.score_shortlist(
                    markov_token, i, sel_feats, unary, shortlist_ids,
                )
                proposal.run(
                    prop_scratch, None,
                    shortlist_scores=shortlist_scores,
                    shortlist_ids=shortlist_ids[:, i],
                    candidates=drafts,
                    seed=seed,
                    offset=base_offset + 4 * i,
                    sampled=sampled,
                )
                drafts[:, i].copy_(sampled)
                draft_support_ids[:, i].copy_(prop_scratch["support_ids"])
                draft_support_probs[:, i].copy_(prop_scratch["support_probabilities"])
                valid_draft[:, i].copy_(prop_scratch["valid"][:, 0] & active & (i < limits - 1))
                markov_token = sampled.clone()
            del prop_scratch, unary, shortlist_ids, sel_feats

            match = active[None, :] & (slots[None, :] == slot_ids[:, None])
            matched = match.any(1)
            base_m = torch.where(match, base_offset[None, :], 0).sum(1)
            self.draft_offset.copy_(torch.where(matched, base_m + 4 * (w - 1), self.draft_offset))
            self.draft_generation.copy_(torch.where(matched, req.generation, self.draft_generation))

        # ---- 2. Multi-Rank PP Target Verify (with GPU-Guarded In-Graph Early-Reject for 2x2/3x2/4x2!) ----
        candidates = torch.cat((pending[:, None], drafts), dim=1)
        t_lengths = torch.where(active, limits, 0).to(torch.int32)
        t_pages = torch.where(active[:, None], pages, -1)
        offsets = torch.arange(b * w, device=device)
        t_req = offsets // w
        t_col = offsets % w
        t_live = t_col < t_lengths[t_req]
        t_pos = torch.where(t_live, before[t_req] + t_col, -1)
        t_toks = torch.where(t_live, candidates.reshape(-1), 0)
        if b == 1:
            t_cu_use = torch.stack((torch.zeros((), dtype=torch.int32, device=device), t_lengths[0]))
            sample_indices = torch.arange(w, dtype=torch.int64, device=device)
            live_counts = torch.cat((t_lengths[:1], inp.live_rows.clamp(0, b).to(torch.int32)))
        else:
            t_cu_use = torch.arange(b + 1, dtype=torch.int32, device=device) * w
            sample_indices = offsets.to(torch.int64)
            live_counts = torch.cat((t_lengths.sum().unsqueeze(0), inp.live_rows.clamp(0, b).to(torch.int32)))

        target_meta = Metadata(
            token_ids=t_toks,
            sample_indices=sample_indices,
            query_start_loc=t_cu_use,
            state_rows=state_rows,
            starts=before,
            lengths=t_lengths,
            requests=t_req,
            positions=t_pos,
            page_table=t_pages,
            token_page_table=t_pages[t_req],
            live_counts=live_counts,
            max_query_tokens=w,
        )

        spec_records = (
            GDNSpecRecords.allocate(
                self.gdn_layers, b, w, cfg.gdn_conv_channels,
                cfg.ssm_num_k_heads, cfg.ssm_num_v_heads, cfg.ssm_head_dim, device,
            )
            if (w > 1 and self.gdn_layers)
            else None
        )

        ctx_overlapped = False
        if self.use_early_reject:
            assert self.target_decoder.lm_head is not None
            mc = self.target_decoder.micro_chunk
            n_chunks = w // mc
            mc_i32 = torch.full((1,), mc, dtype=torch.int32, device=device)
            zero_i32 = torch.zeros((1,), dtype=torch.int32, device=device)
            params0 = req.parameters[safe][0].contiguous()
            top_k_i32 = req.top_k[safe][:1].to(torch.int32).contiguous()
            gram_i32 = req.grammar_enabled[safe][:1].to(torch.int32).contiguous()
            ver_seed = (req.seed.view(torch.int64)[safe] ^ TARGET_RNG_DOMAIN)[:1].contiguous()
            ver_off = torch.where(
                self.rng.generation[safe] == req.generation[safe], self.rng.target_offset[safe], 0
            )[:1].contiguous()
            # Build [w - 1, 64] shortlist IDs from DFlash-2's full-vocab top-63 (4 KiB scratch, 94% greedy / 87% stoch recall!)
            er_cand_ids = torch.cat(
                (
                    drafts[0, :, None].to(torch.int32),
                    er_top63 if er_top63 is not None else draft_support_ids[0].to(torch.int32),
                ),
                dim=1,
            ).contiguous()
            p_draft_all = torch.where(
                draft_support_ids[0] == drafts[0, :, None], draft_support_probs[0], 0.0
            ).amax(dim=1).contiguous()
            lm_qs = self.target_decoder.lm_head.qs
            lm_sc = self.target_decoder.lm_head.scales

            def _verify_chunk_fn(ci: int, chunk_hc: torch.Tensor, alive_i32: torch.Tensor) -> torch.Tensor:
                if ci == n_chunks - 1:
                    return alive_i32
                s_c = mc * ci
                e_c = s_c + mc
                chunk_live = (alive_i32 > 0) & (t_lengths[:1] > s_c)
                m_guard = torch.where(chunk_live, mc_i32, zero_i32)
                chunk_h = self.target_decoder._hc_head_mix(chunk_hc, d_active_m=m_guard)
                c_ids = er_cand_ids[s_c:e_c]
                sl_logits = qwen4_q4_0_shortlist_logits_f32(
                    lm_qs, lm_sc, chunk_h, c_ids, cfg.vocab_size, d_active_m=m_guard,
                )
                return qwen4_shortlist_early_reject_i32(
                    sl_logits, c_ids,
                    p_draft_all[s_c:e_c],
                    valid_draft[0, s_c:e_c],
                    ver_seed, ver_off, params0, top_k_i32, gram_i32, t_lengths[:1],
                    alive_i32, ci, 0.50,
                )

            ctx_overlapped = (n_chunks >= 3 and mc in (2, 3, 4))
            sample_hidden, logits, aux_taps, ple_deferred = self.target_decoder(
                target_meta,
                spec_records=spec_records,
                return_aux_taps=True,
                defer_ple_commit=True,
                verify_chunk_fn=_verify_chunk_fn,
                verify_produces_logits=False,
                ctx_chunk_fn=(self.context.project_kv if ctx_overlapped else None),
            )
            assert logits is not None
            logits_bw = logits.view(b, w, cfg.vocab_size)
            del logits
        else:
            ctx_overlapped = bool(self.target_decoder.user_pipelined and self.weights.world_size == 3)
            sample_hidden, logits, aux_taps, ple_deferred = self.target_decoder(
                target_meta,
                spec_records=spec_records,
                return_aux_taps=True,
                defer_ple_commit=True,
                ctx_chunk_fn=(self.context.project_kv if ctx_overlapped else None),
            )
            logits_bw = logits.view(b, w, cfg.vocab_size)
            del logits

        target_scratch = self._sampling_scratch(device, ("target",))["target"]
        self.target_dist.run(target_scratch, logits_bw, candidates=drafts)
        target_probs = target_scratch.pop("probabilities")
        target_valid = target_scratch.pop("valid")
        del target_scratch

        probabilities = torch.zeros((b, w - 1, cfg.vocab_size), dtype=torch.float32, device=device)
        if w > 1:
            probabilities.scatter_(2, draft_support_ids, draft_support_probs)
        del draft_support_ids, draft_support_probs

        verify_scratch = self._sampling_scratch(device, ("verify",))["verify"]
        acceptance = self.verify.run(
            verify_scratch, probabilities, target_probs, target_valid,
            drafts=drafts, draft_valid=valid_draft,
        )
        del probabilities, target_probs, target_valid, verify_scratch
        committed = self.commit(logits_bw, acceptance=acceptance, inputs=candidates)
        del logits_bw

        # ---- 3. Broadcast [emitted_count, status, generated_tokens, 0] + Commit Rank-0 GDN & PLE ----
        ctrl = torch.stack(
            (
                committed.emitted_count.to(torch.int32),
                req.status[safe].to(torch.int32),
                req.generated_tokens[safe].to(torch.int32),
                torch.zeros((b,), dtype=torch.int32, device=device),
            ),
            dim=-1,
        ).reshape(-1).contiguous()
        self.bridge.broadcast_from_root(ctrl, None)
        del ctrl

        if spec_records is not None:
            gdn_commit_all(
                self.pool, spec_records, state_rows.to(torch.int32).contiguous(), committed.emitted_count.to(torch.int32).contiguous(),
                num_k_heads=cfg.ssm_num_k_heads, num_v_heads=cfg.ssm_num_v_heads, head_dim=cfg.ssm_head_dim,
            )
            del spec_records
        if ple_deferred is not None:
            commit_ple_deferred(self.pool, ple_deferred, committed.emitted_count, cfg.ple_hist_len)
            del ple_deferred

        hidden_bw = sample_hidden.view(b, w, cfg.hidden)
        selected_hidden = hidden_bw[row_ids, (committed.emitted_count - 1).clamp_min(0).long()]
        save_hidden(selected_hidden, self.pool.last_hidden, state_rows, committed.emitted_count > 0)

        # ---- 4. Absorb all emitted_count accepted `next_mix` taps into DFlash-2 BF16 KV ----
        assert aux_taps is not None
        if ctx_overlapped:
            self.context.absorb_preprojected_kv(aux_taps, committed.emitted_count, target_meta, req.generation[safe], safe)
        else:
            self.context(aux_taps, committed.emitted_count, target_meta, req.generation[safe], safe)


class PreparedQwen4PeerDFlash2Round:
    """Peer rank (Rank 1 / Rank 2) DFlash-2 speculative verify + Early-Reject + GDN commit."""

    def __init__(
        self,
        weights: Qwen4Weights,
        tap_capture_layers: tuple[int, ...],
        pool: ShardedQwen4Pool,
        requests,
        inputs,
        bridge: SM87PPBridge,
        *,
        batch: int,
        width: int,
        max_pages: int,
        q4_ws: PTQ1Workspace,
        nv_ws,
        fi_ws,
        device: torch.device,
        disk_ple: DiskPLEState | None = None,
        sequence: torch.Tensor | None = None,
    ):
        cfg = weights.config
        self.weights = weights
        self.config = cfg
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.bridge = bridge
        self.batch = batch
        self.width = width
        self.device = device
        self.gdn_layers = rank_gdn_layers(cfg, weights.rank, weights.world_size, mtp=False)
        self.use_early_reject = (batch == 1 and width in (4, 6, 8, 9, 10, 12) and weights.world_size == 3)

        self.target_decoder = PreparedQwen4Decoder(
            weights, pool, bridge,
            tokens=batch * width,
            rows=batch,
            max_pages=max_pages,
            mode="verify" if width > 1 else "decode",
            q4_ws=q4_ws, nv_ws=nv_ws, fi_ws=fi_ws,
            device=device,
            disk_ple=disk_ple,
            sequence=sequence,
            logits_dtype=torch.bfloat16,
            dflash_taps=tap_capture_layers,
        )

    def __call__(self):
        b, w = self.batch, self.width
        inp, req = self.inputs, self.requests
        cfg = self.config
        device = self.device

        row_ids = torch.arange(b, device=device)
        slot_ids = torch.arange(req.capacity, device=device)
        block_ids = torch.arange(inp.page_tables.shape[1], device=device)

        slots = inp.row_slot_ids[:b].long()
        safe = slots.clamp(0, req.capacity - 1)
        limits = inp.query_lengths[:b]
        resident = (row_ids < inp.live_rows) & (slots >= 0) & (slots < req.capacity)
        resident &= inp.row_generations[:b] == req.generation[safe]
        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1
        before = req.consumed_tokens[safe]
        end = before + limits

        valid = ~duplicate & (inp.live_rows <= b) & (limits >= 1) & (limits <= w)
        valid &= (before >= 0) & (end <= inp.page_tables.shape[1] * PAGE_TOKENS)
        pages = inp.page_tables[safe]
        valid &= (
            ((pages >= 0) & (pages < self.pool.memory_capacity[1]))
            | (block_ids >= (end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS)
        ).all(1)
        state_raw = inp.request_state_rows[safe, 0]
        valid &= (state_raw > 0) & (state_raw < self.pool.memory_capacity[0])

        present = resident & (req.status[safe] == RUNNING)
        active = present & valid
        state_rows = torch.where(active, state_raw, 0)
        t_lengths = torch.where(active, limits, 0).to(torch.int32)
        t_pages = torch.where(active[:, None], pages, -1)

        offsets = torch.arange(b * w, device=device)
        t_req = offsets // w
        t_col = offsets % w
        t_live = t_col < t_lengths[t_req]
        t_pos = torch.where(t_live, before[t_req] + t_col, -1)
        dummy_toks = torch.zeros((b * w,), dtype=torch.int64, device=device)
        if b == 1:
            t_cu_use = torch.stack((torch.zeros((), dtype=torch.int32, device=device), t_lengths[0]))
            sample_indices = torch.arange(w, dtype=torch.int64, device=device)
            live_counts = torch.cat((t_lengths[:1], inp.live_rows.clamp(0, b).to(torch.int32)))
        else:
            t_cu_use = torch.arange(b + 1, dtype=torch.int32, device=device) * w
            sample_indices = offsets.to(torch.int64)
            live_counts = torch.cat((t_lengths.sum().unsqueeze(0), inp.live_rows.clamp(0, b).to(torch.int32)))

        target_meta = Metadata(
            token_ids=dummy_toks,
            sample_indices=sample_indices,
            query_start_loc=t_cu_use,
            state_rows=state_rows,
            starts=before,
            lengths=t_lengths,
            requests=t_req,
            positions=t_pos,
            page_table=t_pages,
            token_page_table=t_pages[t_req],
            live_counts=live_counts,
            max_query_tokens=w,
        )

        spec_records = (
            GDNSpecRecords.allocate(
                self.gdn_layers, b, w, cfg.gdn_conv_channels,
                cfg.ssm_num_k_heads, cfg.ssm_num_v_heads, cfg.ssm_head_dim, device,
            )
            if (w > 1 and self.gdn_layers)
            else None
        )

        self.target_decoder(
            target_meta,
            spec_records=spec_records,
            return_aux_taps=True,
            early_reject_peer=self.use_early_reject,
        )

        ctrl = torch.empty((4 * b,), dtype=torch.int32, device=device)
        self.bridge.broadcast_from_root(None, ctrl)
        ctrl_2d = ctrl.view(b, 4)
        emitted = ctrl_2d[:, 0].contiguous()
        new_status = ctrl_2d[:, 1].contiguous()
        new_generated = ctrl_2d[:, 2].contiguous()

        match = active[None, :] & (slots[None, :] == slot_ids[:, None])
        matched = match.any(1)
        delta = torch.where(match, emitted.to(torch.int64)[None, :], 0).sum(1)
        status_row = torch.where(match, new_status[None, :], 0).sum(1)
        gen_row = torch.where(match, new_generated.to(torch.int64)[None, :], 0).sum(1)
        req.consumed_tokens.copy_(torch.where(matched, req.consumed_tokens + delta, req.consumed_tokens))
        req.status.copy_(torch.where(matched, status_row, req.status))
        req.generated_tokens.copy_(torch.where(matched, gen_row, req.generated_tokens))

        if spec_records is not None:
            gdn_commit_all(
                self.pool, spec_records, state_rows.to(torch.int32), emitted,
                num_k_heads=cfg.ssm_num_k_heads, num_v_heads=cfg.ssm_num_v_heads, head_dim=cfg.ssm_head_dim,
            )
            del spec_records
        del ctrl

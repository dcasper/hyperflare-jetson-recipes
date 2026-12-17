# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 Q4_0 Inkling-2-Mini vision encoder (23-layer ViT + 2x2 merger, single-arena zero-fragmentation graph pool)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ignition.components.vision_delivery import PreparedFeaturePublication
from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container

from hyperflare_jetson_recipes.components.fa2_sm87 import (
    FA2SM87RaggedAttention,
    FA2SM87Workspace,
)
from hyperflare_jetson_recipes.components.inkling2_sm87 import (
    _sync_default_stream_if_needed,
    quantize_bf16_to_q4_0_persistent,
)
from hyperflare_jetson_recipes.components.pq2_q8_linear import op_q4_0_dequant_bf16, op_q4_0_hmma_bf16
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace
from hyperflare_jetson_recipes.components.vit_q2q4 import op_vit_bias_add_inplace_bf16

from .config import VisionConfig
from .weights import Q4Weight

# Minimal Jetson Nano-friendly vision capacities:
# - 4,096 patches = 1,024 merged 40x40 tokens per image (up to 1280x1280 / 1600x960 / 1920x840)
# - 2,048 features per request = up to 2 full 1280x1280 images or 4 800x800 images (9.0 MiB arena)
# - Single vision4096 graph saves ~29 MiB of CUDA driver graph-node RAM while ragged FA2 scales with live patches
FEATURES = 2048
PATCHES = 4096
MAX_IMAGES = 4
PATCH_CAPACITIES = (4096,)


@triton.jit
def _vision_pixels_finite_kernel(
    pixels_ptr,
    count_ptr,
    out_ok_ptr,
    capacity,
    FEATURES_PER_PATCH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    count = tl.load(count_ptr)
    if row >= count or row >= capacity:
        return
    base = row * FEATURES_PER_PATCH
    bad = tl.zeros((), dtype=tl.int32)
    for off in range(0, FEATURES_PER_PATCH, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < FEATURES_PER_PATCH
        v = tl.load(pixels_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        # Finite iff (v - v) == 0.0 (catches NaN and +/-Inf without libdevice)
        is_bad = mask & ((v - v) != 0.0)
        bad |= (tl.sum(is_bad.to(tl.int32), axis=0) > 0).to(tl.int32)
    if bad != 0:
        tl.atomic_and(out_ok_ptr, 0)


@triton.jit
def _vision_layernorm_kernel(
    x_ptr,
    out_ptr,
    w_ptr,
    b_ptr,
    n_rows,
    eps,
    HIDDEN: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    offs = tl.arange(0, HIDDEN)
    x = tl.load(x_ptr + row * HIDDEN + offs).to(tl.float32)
    mean = tl.sum(x, axis=0) / HIDDEN
    xc = x - mean
    var = tl.sum(xc * xc, axis=0) / HIDDEN
    rstd = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + offs).to(tl.float32)
    b = tl.load(b_ptr + offs).to(tl.float32)
    y = xc * rstd * w + b
    tl.store(out_ptr + row * HIDDEN + offs, y.to(tl.bfloat16))


@triton.jit
def _vision_pos_interp_add_kernel(
    patches_ptr,
    pos_table_ptr,
    idx_ptr,
    w_ptr,
    n_patches,
    HIDDEN: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_patches:
        return
    i0 = tl.load(idx_ptr + row * 4 + 0)
    i1 = tl.load(idx_ptr + row * 4 + 1)
    i2 = tl.load(idx_ptr + row * 4 + 2)
    i3 = tl.load(idx_ptr + row * 4 + 3)
    w0 = tl.load(w_ptr + row * 4 + 0)
    w1 = tl.load(w_ptr + row * 4 + 1)
    w2 = tl.load(w_ptr + row * 4 + 2)
    w3 = tl.load(w_ptr + row * 4 + 3)

    offs = tl.arange(0, HIDDEN)
    p0 = tl.load(pos_table_ptr + i0 * HIDDEN + offs).to(tl.float32)
    p1 = tl.load(pos_table_ptr + i1 * HIDDEN + offs).to(tl.float32)
    p2 = tl.load(pos_table_ptr + i2 * HIDDEN + offs).to(tl.float32)
    p3 = tl.load(pos_table_ptr + i3 * HIDDEN + offs).to(tl.float32)
    pos = (w0 * p0 + w1 * p1 + w2 * p2 + w3 * p3).to(tl.bfloat16)

    cur = tl.load(patches_ptr + row * HIDDEN + offs)
    tl.store(patches_ptr + row * HIDDEN + offs, (cur.to(tl.float32) + pos.to(tl.float32)).to(tl.bfloat16))


@triton.jit
def _vision_2d_rope_interleaved_kernel(
    qkv_ptr,
    pos_ptr,
    inv_freq_ptr,
    n_rows,
    stride_n,
    stride_qk,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    HALF_D: tl.constexpr = HEAD_DIM // 2
    SPATIAL_PAIRS: tl.constexpr = HEAD_DIM // 4

    h = tl.load(pos_ptr + row * 2 + 0).to(tl.float32)
    w = tl.load(pos_ptr + row * 2 + 1).to(tl.float32)

    d_pair = tl.arange(0, HALF_D)
    is_h = d_pair >= SPATIAL_PAIRS
    freq_idx = tl.where(is_h, d_pair - SPATIAL_PAIRS, d_pair)
    # Inkling2 recomposition_frequencies concatenates [freq_w, freq_h] pairwise.
    coord = tl.where(is_h, h, w)
    angle = coord * tl.load(inv_freq_ptr + freq_idx)
    c = tl.cos(angle)
    s = tl.sin(angle)

    even_offs = 2 * d_pair
    odd_offs = even_offs + 1
    row_base = row * stride_n

    for head in tl.static_range(NUM_HEADS):
        head_off = head * HEAD_DIM
        q_base = row_base + head_off
        q0 = tl.load(qkv_ptr + q_base + even_offs).to(tl.float32)
        q1 = tl.load(qkv_ptr + q_base + odd_offs).to(tl.float32)
        tl.store(qkv_ptr + q_base + even_offs, (q0 * c - q1 * s).to(tl.bfloat16))
        tl.store(qkv_ptr + q_base + odd_offs, (q1 * c + q0 * s).to(tl.bfloat16))

        k_base = row_base + stride_qk + head_off
        k0 = tl.load(qkv_ptr + k_base + even_offs).to(tl.float32)
        k1 = tl.load(qkv_ptr + k_base + odd_offs).to(tl.float32)
        tl.store(qkv_ptr + k_base + even_offs, (k0 * c - k1 * s).to(tl.bfloat16))
        tl.store(qkv_ptr + k_base + odd_offs, (k1 * c + k0 * s).to(tl.bfloat16))


@triton.jit
def _vision_layerscale_residual_add_kernel(
    hidden_ptr,
    delta_ptr,
    gamma_ptr,
    n_rows,
    HIDDEN: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    offs = tl.arange(0, HIDDEN)
    h = tl.load(hidden_ptr + row * HIDDEN + offs).to(tl.float32)
    d = tl.load(delta_ptr + row * HIDDEN + offs).to(tl.float32)
    g = tl.load(gamma_ptr + offs).to(tl.float32)
    tl.store(hidden_ptr + row * HIDDEN + offs, (h + g * d).to(tl.bfloat16))


def _check_pixels_finite(pixels: torch.Tensor, count: torch.Tensor, capacity: int) -> torch.Tensor:
    ok = torch.ones((1,), dtype=torch.int32, device=pixels.device)
    torch.library.wrap_triton(_vision_pixels_finite_kernel)[(capacity,)](
        pixels, count, ok, capacity, FEATURES_PER_PATCH=int(pixels.shape[1]), BLOCK=256, num_warps=4,
    )
    return ok[0] != 0


def _layernorm_into(x: torch.Tensor, out: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> None:
    n_rows, hidden = x.shape
    torch.library.wrap_triton(_vision_layernorm_kernel)[(n_rows,)](
        x, out, w, b, n_rows, eps, HIDDEN=hidden, num_warps=4,
    )


def _pos_interp_add_inplace(
    patches: torch.Tensor,
    pos_table: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
) -> None:
    n_patches, hidden = patches.shape
    torch.library.wrap_triton(_vision_pos_interp_add_kernel)[(n_patches,)](
        patches, pos_table, indices, weights, n_patches, HIDDEN=hidden, num_warps=4,
    )


def _rope_2d_interleaved_inplace(
    qkv: torch.Tensor,
    position_ids: torch.Tensor,
    inv_freq: torch.Tensor,
) -> None:
    n_rows, _, num_heads, head_dim = qkv.shape
    torch.library.wrap_triton(_vision_2d_rope_interleaved_kernel)[(n_rows,)](
        qkv,
        position_ids,
        inv_freq,
        n_rows,
        qkv.stride(0),
        qkv.stride(1),
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        num_warps=2,
    )


def _layerscale_residual_add_inplace(
    hidden: torch.Tensor,
    delta: torch.Tensor,
    gamma: torch.Tensor,
) -> None:
    n_rows, hidden_dim = hidden.shape
    torch.library.wrap_triton(_vision_layerscale_residual_add_kernel)[(n_rows,)](
        hidden, delta, gamma, n_rows, HIDDEN=hidden_dim, num_warps=4,
    )


def _q4_mm_into(
    x: torch.Tensor,
    w: Q4Weight,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    w_buf: torch.Tensor,
) -> None:
    """Hybrid Q4_0 GEMM into pre-allocated out: native H1_BF16 HMMA for K<=3072, chunkBF16 cuBLAS for K>3072."""
    N = w.out_features
    K = w.in_features
    if x.shape[0] >= 256 and K <= 3072:
        op_q4_0_hmma_bf16(w.qs, w.scales, x.contiguous(), out, bias, K)
        return
    nb32 = K // 32
    chunk_rows = max(64, (w_buf.numel() // K) & ~63)
    if chunk_rows >= N:
        w_view = w_buf[: N * K].view(N, K)
        op_q4_0_dequant_bf16(w.qs, w.scales, w_view)
        torch.mm(x, w_view.t(), out=out)
    else:
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            rows = end - start
            w_view = w_buf[: rows * K].view(rows, K)
            op_q4_0_dequant_bf16(
                w.qs[start * nb32 * 4 : end * nb32 * 4],
                w.scales[start * nb32 : end * nb32],
                w_view,
            )
            torch.mm(x, w_view.t(), out=out[:, start:end])
    if bias is not None:
        op_vit_bias_add_inplace_bf16(out, bias)


@weight_container((
    "ln_1_weight", "ln_1_bias",
    "ln_2_weight", "ln_2_bias",
    "ls_1_gamma", "ls_2_gamma",
    "qkv", "qkv_bias",
    "out_proj", "out_bias",
    "c_fc", "c_fc_bias",
    "c_proj", "c_proj_bias",
))
@dataclass
class Inkling2VisionLayerWeights:
    index: int
    ln_1_weight: torch.Tensor   # BF16 [1024]
    ln_1_bias: torch.Tensor     # BF16 [1024]
    ln_2_weight: torch.Tensor   # BF16 [1024]
    ln_2_bias: torch.Tensor     # BF16 [1024]
    ls_1_gamma: torch.Tensor    # BF16 [1024]
    ls_2_gamma: torch.Tensor    # BF16 [1024]
    qkv: Q4Weight               # Q4_0 [3072, 1024]
    qkv_bias: torch.Tensor      # BF16 [3072]
    out_proj: Q4Weight          # Q4_0 [1024, 1024]
    out_bias: torch.Tensor      # BF16 [1024]
    c_fc: Q4Weight              # Q4_0 [4096, 1024]
    c_fc_bias: torch.Tensor     # BF16 [4096]
    c_proj: Q4Weight            # Q4_0 [1024, 4096]
    c_proj_bias: torch.Tensor   # BF16 [1024]

    @property
    def nbytes(self) -> int:
        return (
            self.ln_1_weight.nbytes + self.ln_1_bias.nbytes
            + self.ln_2_weight.nbytes + self.ln_2_bias.nbytes
            + self.ls_1_gamma.nbytes + self.ls_2_gamma.nbytes
            + self.qkv.nbytes + self.qkv_bias.nbytes
            + self.out_proj.nbytes + self.out_bias.nbytes
            + self.c_fc.nbytes + self.c_fc_bias.nbytes
            + self.c_proj.nbytes + self.c_proj_bias.nbytes
        )


@weight_container((
    "class_embedding",
    "cls_position_embedding",
    "patch_embedding",
    "position_embedding",
    "ln_pre_weight",
    "ln_pre_bias",
    "layers",
    "proj_in",
    "proj_out",
))
@dataclass
class Inkling2VisionWeights:
    config: VisionConfig
    class_embedding: torch.Tensor         # BF16 [1024]
    cls_position_embedding: torch.Tensor  # BF16 [1024]
    patch_embedding: torch.Tensor         # BF16 [1024, 1200]
    position_embedding: torch.Tensor      # BF16 [1024, 1024]
    ln_pre_weight: torch.Tensor           # BF16 [1024]
    ln_pre_bias: torch.Tensor             # BF16 [1024]
    layers: tuple[Inkling2VisionLayerWeights, ...]
    proj_in: Q4Weight                     # Q4_0 [4096, 4096]
    proj_out: Q4Weight                    # Q4_0 [2304, 4096]

    @property
    def allocated_bytes(self) -> int:
        return (
            self.class_embedding.nbytes
            + self.cls_position_embedding.nbytes
            + self.patch_embedding.nbytes
            + self.position_embedding.nbytes
            + self.ln_pre_weight.nbytes
            + self.ln_pre_bias.nbytes
            + sum(layer.nbytes for layer in self.layers)
            + self.proj_in.nbytes
            + self.proj_out.nbytes
        )


def _persist_bf16(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    return persistent_copy(t.to(device=device, dtype=torch.bfloat16).contiguous())


def _pack_q4(t_cpu: torch.Tensor, device: torch.device, name: str) -> Q4Weight:
    w_bf16 = t_cpu.to(device=device, dtype=torch.bfloat16).contiguous()
    _sync_default_stream_if_needed(device)
    qs, scales = quantize_bf16_to_q4_0_persistent(w_bf16)
    del w_bf16
    return Q4Weight(name=name, qs=qs, scales=scales, out_features=int(t_cpu.shape[0]), in_features=int(t_cpu.shape[1]))


@torch.no_grad()
def load_vision_weights_q4(f_frozen, cfg: VisionConfig, device: torch.device) -> Inkling2VisionWeights:
    """Load model.visual.* from model-frozen.safetensors, packing all 2D projections to Q4_0."""
    bb = "model.visual.backbone"
    class_embedding = _persist_bf16(f_frozen.get_tensor(f"{bb}.embeddings.class_embedding"), device)
    cls_position_embedding = _persist_bf16(f_frozen.get_tensor(f"{bb}.embeddings.cls_position_embedding"), device)
    patch_embedding = _persist_bf16(f_frozen.get_tensor(f"{bb}.embeddings.patch_embedding.weight"), device)
    position_embedding = _persist_bf16(f_frozen.get_tensor(f"{bb}.embeddings.position_embedding"), device)
    ln_pre_weight = _persist_bf16(f_frozen.get_tensor(f"{bb}.ln_pre.weight"), device)
    ln_pre_bias = _persist_bf16(f_frozen.get_tensor(f"{bb}.ln_pre.bias"), device)

    layers: list[Inkling2VisionLayerWeights] = []
    for i in range(cfg.num_hidden_layers):
        lp = f"{bb}.layers.{i}"
        q_w = f_frozen.get_tensor(f"{lp}.self_attn.q_proj.weight")
        k_w = f_frozen.get_tensor(f"{lp}.self_attn.k_proj.weight")
        v_w = f_frozen.get_tensor(f"{lp}.self_attn.v_proj.weight")
        qkv_w = torch.cat((q_w, k_w, v_w), dim=0)
        qkv = _pack_q4(qkv_w, device, f"{lp}.self_attn.qkv")
        del q_w, k_w, v_w, qkv_w

        qkv_b = torch.cat((
            f_frozen.get_tensor(f"{lp}.self_attn.q_proj.bias"),
            f_frozen.get_tensor(f"{lp}.self_attn.k_proj.bias"),
            f_frozen.get_tensor(f"{lp}.self_attn.v_proj.bias"),
        ), dim=0)
        qkv_bias = _persist_bf16(qkv_b, device)
        del qkv_b

        out_proj = _pack_q4(f_frozen.get_tensor(f"{lp}.self_attn.out_proj.weight"), device, f"{lp}.self_attn.out_proj")
        out_bias = _persist_bf16(f_frozen.get_tensor(f"{lp}.self_attn.out_proj.bias"), device)

        c_fc = _pack_q4(f_frozen.get_tensor(f"{lp}.mlp.c_fc.weight"), device, f"{lp}.mlp.c_fc")
        c_fc_bias = _persist_bf16(f_frozen.get_tensor(f"{lp}.mlp.c_fc.bias"), device)
        c_proj = _pack_q4(f_frozen.get_tensor(f"{lp}.mlp.c_proj.weight"), device, f"{lp}.mlp.c_proj")
        c_proj_bias = _persist_bf16(f_frozen.get_tensor(f"{lp}.mlp.c_proj.bias"), device)

        layers.append(Inkling2VisionLayerWeights(
            index=i,
            ln_1_weight=_persist_bf16(f_frozen.get_tensor(f"{lp}.ln_1.weight"), device),
            ln_1_bias=_persist_bf16(f_frozen.get_tensor(f"{lp}.ln_1.bias"), device),
            ln_2_weight=_persist_bf16(f_frozen.get_tensor(f"{lp}.ln_2.weight"), device),
            ln_2_bias=_persist_bf16(f_frozen.get_tensor(f"{lp}.ln_2.bias"), device),
            ls_1_gamma=_persist_bf16(f_frozen.get_tensor(f"{lp}.ls_1.gamma"), device),
            ls_2_gamma=_persist_bf16(f_frozen.get_tensor(f"{lp}.ls_2.gamma"), device),
            qkv=qkv,
            qkv_bias=qkv_bias,
            out_proj=out_proj,
            out_bias=out_bias,
            c_fc=c_fc,
            c_fc_bias=c_fc_bias,
            c_proj=c_proj,
            c_proj_bias=c_proj_bias,
        ))

    proj_in = _pack_q4(f_frozen.get_tensor("model.visual.proj_in.weight"), device, "model.visual.proj_in")
    proj_out = _pack_q4(f_frozen.get_tensor("model.visual.proj_out.weight"), device, "model.visual.proj_out")

    return Inkling2VisionWeights(
        config=cfg,
        class_embedding=class_embedding,
        cls_position_embedding=cls_position_embedding,
        patch_embedding=patch_embedding,
        position_embedding=position_embedding,
        ln_pre_weight=ln_pre_weight,
        ln_pre_bias=ln_pre_bias,
        layers=tuple(layers),
        proj_in=proj_in,
        proj_out=proj_out,
    )


@dataclass(frozen=True)
class VisionMetadata:
    position_ids: torch.Tensor
    interpolation_indices: torch.Tensor
    interpolation_weights: torch.Tensor
    cu_seqlens: torch.Tensor
    num_patches: torch.Tensor
    num_features: torch.Tensor


@dataclass(frozen=True)
class VisionInputs:
    vision_pixel_values: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_interpolation_indices: torch.Tensor
    vision_interpolation_weights: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_num_features: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(cls, device: torch.device) -> VisionInputs:
        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=device)

        # Pack the 18.75 MiB FP32 pixel upload buffer into PersistentTensorArena (0 B PyTorch slab slack).
        pixel_values = persistent_empty((PATCHES, 1200), torch.float32, device)
        pixel_values.zero_()
        return cls(
            pixel_values,
            zeros((PATCHES + 1, 2), torch.int64),
            zeros((PATCHES, 4), torch.int64),
            zeros((PATCHES, 4), torch.float32),
            zeros(2, torch.int32),
            zeros(1, torch.int32),
            zeros(1, torch.int32),
            torch.full((1,), -1, dtype=torch.int32, device=device),
            zeros(1, torch.int64),
            zeros(1, torch.int32),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


def _align256(n: int) -> int:
    return (n + 255) & ~255


class PreparedInkling2Vision:
    """Captured Inkling-2-Mini 23-block ViT + 2x2 merger carved from one single 42 MiB graph-pool slab."""

    def __init__(
        self,
        cfg: VisionConfig,
        weights: Inkling2VisionWeights,
        *,
        capacity: int,
        ptq1_ws: PTQ1Workspace,
        fi_ws: FA2SM87Workspace,
        device: torch.device,
    ):
        del ptq1_ws
        if capacity <= 0 or capacity % 4 != 0:
            raise ValueError(f"Inkling2 vision patch capacity must be positive and divisible by 4, got {capacity}")
        self.config = cfg
        self.weights = weights
        self.capacity = capacity
        self.device = device

        spatial_dim = cfg.head_dim // 2
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32, device=device) / spatial_dim))
        self.inv_freq = persistent_copy(inv_freq.contiguous())

        self.fa2_ragged = FA2SM87RaggedAttention(
            num_qo_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_attention_heads,
            head_dim=cfg.head_dim,
            max_tokens=capacity + 1,
            batch_size=1,
            workspace=fi_ws,
            causal=False,
        )

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return self.fa2_ragged.scratch_tensors()

    def __call__(
        self,
        pixels: torch.Tensor,
        metadata: VisionMetadata,
        *,
        patch_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w = self.weights
        cfg = self.config
        P = self.capacity
        N = P + 1
        H = cfg.num_attention_heads
        D = cfg.head_dim
        hid = cfg.hidden_size
        eps = cfg.layer_norm_eps

        # Allocate ONE contiguous BF16 work arena inside the shared CUDA graph pool so PyTorch's
        # caching allocator never fragments into multiple 20 MiB slabs (~42 MiB total for P=4096).
        # Layout (in BF16 elements, 256-elem aligned):
        #   [hidden: N*1024] | [slot_a: N*3072] | [slot_b: N*1024] | [w_buf: 1024*1024]
        off_hidden = 0
        off_a = _align256(off_hidden + N * hid)
        off_b = _align256(off_a + N * 3 * hid)
        off_w = _align256(off_b + N * hid)
        w_buf_elems = 1024 * 1024
        total_elems = _align256(off_w + w_buf_elems)

        arena = torch.empty((total_elems,), dtype=torch.bfloat16, device=self.device)
        hidden = arena[off_hidden : off_hidden + N * hid].view(N, hid)
        qkv_2d = arena[off_a : off_a + N * 3 * hid].view(N, 3 * hid)
        qkv_4d = qkv_2d.view(N, 3, H, D)
        attn_3d = arena[off_b : off_b + N * hid].view(N, H, D)
        attn_2d = attn_3d.view(N, hid)
        w_buf = arena[off_w : off_w + w_buf_elems]

        # Reused non-overlapping views inside slot_a (24 MiB for P=4096):
        # - During patch embed: px_chunk [512, 1200]
        # - During out_proj: delta [N, 1024]
        # - During MLP (2 chunks of <= 2049 rows): x2 [N, 1024] + h_mlp [mlp_chunk, 4096] + mlp_out in attn_2d
        # - During merger: m_h [F_tot, 4096] + output [F_tot, 2304]
        delta_2d = arena[off_a : off_a + N * hid].view(N, hid)

        # 1. Stream FP32 pixels -> BF16 patch embeddings directly into hidden[1:] in 512-patch slices
        hidden[0].copy_((w.class_embedding + w.cls_position_embedding).to(torch.bfloat16))
        patch_chunk = 512
        for start in range(0, P, patch_chunk):
            end = min(start + patch_chunk, P)
            rows = end - start
            px_buf = arena[off_a : off_a + rows * 1200].view(rows, 1200)
            px_buf.copy_(pixels[start:end])
            if patch_mask is not None:
                px_buf.masked_fill_(~patch_mask[start:end, None], 0)
            torch.mm(px_buf, w.patch_embedding.t(), out=hidden[1 + start : 1 + end])
            _pos_interp_add_inplace(
                hidden[1 + start : 1 + end],
                w.position_embedding,
                metadata.interpolation_indices[start:end],
                metadata.interpolation_weights[start:end],
            )
        _layernorm_into(hidden, hidden, w.ln_pre_weight, w.ln_pre_bias, eps)

        # 2. Plan ragged FA2 once for all 23 blocks (cu_seqlens = [0, live_patches + 1])
        self.fa2_ragged.plan_device(metadata.cu_seqlens)

        # 3. 23 ViT encoder layers with ZERO dynamic allocations
        mlp_chunk = (N + 1) // 2  # <= 2049 rows -> h_mlp = 16 MiB, fits cleanly after x2 (8 MiB) in 24 MiB slot_a!
        off_hmlp = _align256(off_a + N * hid)
        for blk in w.layers:
            # Attention: ln_1(hidden -> attn_2d) -> QKV(attn_2d -> qkv_2d) -> RoPE -> FA2(qkv -> attn_3d) -> out_proj(attn_2d -> delta_2d)
            _layernorm_into(hidden, attn_2d, blk.ln_1_weight, blk.ln_1_bias, eps)
            _q4_mm_into(attn_2d, blk.qkv, blk.qkv_bias, qkv_2d, w_buf)
            _rope_2d_interleaved_inplace(qkv_4d, metadata.position_ids, self.inv_freq)
            self.fa2_ragged(qkv_4d[:, 0], qkv_4d[:, 1], qkv_4d[:, 2], metadata.cu_seqlens, attn_3d, already_planned=True)
            _q4_mm_into(attn_2d, blk.out_proj, blk.out_bias, delta_2d, w_buf)
            _layerscale_residual_add_inplace(hidden, delta_2d, blk.ls_1_gamma)

            # MLP: ln_2(hidden -> delta_2d), then 2-chunk fc1 -> inplace GELU -> fc2(-> attn_2d) -> ls_2 add
            _layernorm_into(hidden, delta_2d, blk.ln_2_weight, blk.ln_2_bias, eps)
            for start in range(0, N, mlp_chunk):
                end = min(start + mlp_chunk, N)
                rows = end - start
                h_mlp = arena[off_hmlp : off_hmlp + rows * cfg.intermediate_size].view(rows, cfg.intermediate_size)
                mlp_out = attn_2d[start:end]
                _q4_mm_into(delta_2d[start:end], blk.c_fc, blk.c_fc_bias, h_mlp, w_buf)
                torch.ops.aten.gelu.out(h_mlp, approximate="none", out=h_mlp)
                _q4_mm_into(h_mlp, blk.c_proj, blk.c_proj_bias, mlp_out, w_buf)
                _layerscale_residual_add_inplace(hidden[start:end], mlp_out, blk.ls_2_gamma)

        # 4. Drop CLS token -> 2x2 spatial merge (4096) -> GELU -> text width (2304) inside slot_a
        num_feat_cap = P // 4
        patch_states = hidden[1:].reshape(num_feat_cap, 4 * hid)
        m_h = arena[off_a : off_a + num_feat_cap * cfg.projection_hidden_dim].view(num_feat_cap, cfg.projection_hidden_dim)
        off_out = _align256(off_a + num_feat_cap * cfg.projection_hidden_dim)
        output = arena[off_out : off_out + num_feat_cap * cfg.text_hidden_size].view(num_feat_cap, cfg.text_hidden_size)
        _q4_mm_into(patch_states, w.proj_in, None, m_h, w_buf)
        torch.ops.aten.gelu.out(m_h, approximate="none", out=m_h)
        _q4_mm_into(m_h, w.proj_out, None, output, w_buf)

        live = torch.arange(num_feat_cap, device=self.device) < metadata.num_features
        output.masked_fill_(~live[:, None], 0)
        return output


class PreparedVisionGeneration:
    """Validate/sanitize ClassToken padded-grid uploads, run PreparedInkling2Vision, and publish features."""

    def __init__(self, encoder: PreparedInkling2Vision, inputs: VisionInputs, state, completion, frame, sequence):
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.publish = PreparedFeaturePublication(state, inputs, completion, frame, sequence)

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return self.encoder.scratch_tensors()

    def __call__(self):
        self.forward()

    def forward(self):
        e, i, s = self.encoder, self.inputs, self.state
        r, capacity = s.requests, e.capacity
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count, features, offset = i.vision_num_patches, i.vision_num_features, i.vision_feature_offset
        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation > 0) & (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (count > 0) & (count <= capacity) & (count % 4 == 0) & (features == count // 4)
        valid &= (offset >= 0) & (offset.long() + features.long() <= s.arena.shape[1])
        valid &= (offset == 0) | ((s.generation[slot] == i.vision_generation) & (s.count[slot] == offset))
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count + 1)
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])

        patch_live = torch.arange(capacity, device=count.device) < count
        row_live = torch.arange(capacity + 1, device=count.device) < count + 1
        pixels = i.vision_pixel_values[:capacity]
        positions = i.vision_position_ids[: capacity + 1]
        indices = i.vision_interpolation_indices[:capacity]
        weights = i.vision_interpolation_weights[:capacity]

        # Zero-temp Triton scan for pixel finiteness (avoids 9.4 MiB bool temp in graph pool)
        valid &= _check_pixels_finite(pixels, count, capacity)
        valid &= (positions[0] == 0).all()
        valid &= (~row_live[1:, None] | ((positions[1:] > 0) & (positions[1:] <= count))).all()
        valid &= (~patch_live[:, None] | ((indices >= 0) & (indices < e.config.num_position_embeddings))).all()
        valid &= (~patch_live[:, None] | (torch.isfinite(weights) & (weights >= 0.0) & (weights <= 1.0))).all()
        valid &= (~patch_live | ((weights.sum(-1) - 1.0).abs() <= 1e-6)).all()
        errors = (~valid).to(torch.int32)

        m = VisionMetadata(
            torch.where(valid & row_live[:, None], positions, 0),
            torch.where(valid & patch_live[:, None], indices, 0),
            torch.where(valid & patch_live[:, None], weights, 0.0),
            torch.where(valid, i.vision_cu_seqlens, 0),
            torch.where(valid, count, 0),
            torch.where(valid, features, 0),
        )
        patch_mask = valid & patch_live
        output = e(pixels, m, patch_mask=patch_mask)
        del patch_mask
        finite = _check_pixels_finite(output, features, capacity // 4)
        errors = errors | (~finite).to(torch.int32) * 64
        self.publish(output, m.num_features, errors)
        del output
        return errors

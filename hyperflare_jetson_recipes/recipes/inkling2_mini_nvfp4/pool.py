# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-rank sharded ContinuationPool for Inkling-2-Mini NVFP4 PP=2 / PP=3."""

from __future__ import annotations

from dataclasses import dataclass
import torch

from ignition.components.state import StateLayout, StateStorage
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_jetson_recipes.components.fa2_sm87 import k4v8_layer_bytes
from hyperflare_jetson_recipes.recipes.inkling2_mini.config import (
    DEFAULT_PREFILL_CHUNK,
    Inkling2MiniConfig,
    PAGE_TOKENS,
)
from hyperflare_jetson_recipes.recipes.inkling2_mini.pool import _k4v8_codec_fields

from .weights import owned_physical_layers


def rank_visit_counts(config: Inkling2MiniConfig, rank: int, world_size: int) -> tuple[int, int, int]:
    """Return (n_owned_visits, n_local_visits, n_global_visits) for `rank`."""
    owned = frozenset(owned_physical_layers(rank, world_size))
    n_v = n_loc = n_glob = 0
    for phys, _ in config.visits:
        if phys in owned:
            n_v += 1
            if config.is_local(phys):
                n_loc += 1
            else:
                n_glob += 1
    return n_v, n_loc, n_glob


def page_specs(config: Inkling2MiniConfig, *, rank: int, world_size: int, dspark: bool = False):
    """Yield per-rank global K4V8 KV pages (plus DSpark draft KV on Rank 0 only)."""
    _, _, n_glob = rank_visit_counts(config, rank, world_size)
    trunk_layer_bytes = k4v8_layer_bytes(PAGE_TOKENS, config.num_kv_heads, config.head_dim)
    yield "global_kv", (n_glob * trunk_layer_bytes,)
    if dspark and rank == 0:
        if config.draft is None:
            raise ValueError("DSpark page layout requires loaded DraftConfig")
        dc = config.draft
        draft_layer_bytes = k4v8_layer_bytes(PAGE_TOKENS, dc.num_kv_heads, dc.head_dim)
        yield "draft_kv", (dc.num_layers * draft_layer_bytes,)


def page_bytes(config: Inkling2MiniConfig, *, rank: int, world_size: int, dspark: bool = False) -> int:
    return sum(shape[0] for _, shape in page_specs(config, rank=rank, world_size=world_size, dspark=dspark))


def continuation_layout(
    config: Inkling2MiniConfig,
    *,
    rank: int,
    world_size: int,
    prefill_chunk: int = DEFAULT_PREFILL_CHUNK,
    dspark: bool = False,
) -> StateLayout:
    ring_len = config.ring_len(prefill_chunk)
    n_visits, n_local, _ = rank_visit_counts(config, rank, world_size)
    kv_width = config.num_kv_heads * config.head_dim
    hist_len = config.sconv_kernel_size - 1
    local_layer_bytes = k4v8_layer_bytes(ring_len, config.num_kv_heads, config.head_dim)

    regions = [
        ("local_kv", (n_local, local_layer_bytes), torch.uint8),
        ("kv_sconv", (n_visits, 2, hist_len, kv_width), torch.bfloat16),
        ("out_sconv", (n_visits, 2, hist_len, config.hidden), torch.bfloat16),
    ]
    if dspark and rank == 0:
        regions.append(("draft_rnn_context", (config.hidden,), torch.bfloat16))
    for name, shape in page_specs(config, rank=rank, world_size=world_size, dspark=dspark):
        regions.append((name, shape, torch.uint8))
    regions.extend((
        ("last_hidden", (config.hidden,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ))
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class ShardedContinuationPool(StateStorage):
    pages: dict[str, torch.Tensor]
    config: Inkling2MiniConfig
    rank: int
    world_size: int
    ring_len: int
    visit_to_owned: tuple[int, ...]
    visit_to_global: tuple[int, ...]
    visit_to_local: tuple[int, ...]
    n_owned_local: int
    n_owned_global: int
    dspark: bool = False

    @classmethod
    def for_model(
        cls,
        config: Inkling2MiniConfig,
        slots: int,
        pages: int,
        device: torch.device,
        *,
        rank: int,
        world_size: int,
        prefill_chunk: int = DEFAULT_PREFILL_CHUNK,
        dspark: bool = False,
        storage=None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
    ) -> ShardedContinuationPool:
        layout = continuation_layout(
            config, rank=rank, world_size=world_size, prefill_chunk=prefill_chunk, dspark=dspark,
        )
        maximum = pages if storage is None else maximum_pages
        backing = StateStorage.allocate(
            layout, slots, device, storage=storage, maximum_slots=maximum_rows, backed_slots=backed_slots,
        )
        regions = {}
        for name, shape in page_specs(config, rank=rank, world_size=world_size, dspark=dspark):
            regions[name] = (
                torch.zeros((pages, *shape), dtype=torch.uint8, device=device)
                if storage is None
                else storage.device_allocate(
                    name, (maximum, *shape), torch.uint8, group="KV_PAGES", maximum=maximum, units=pages,
                )
            )
        backing.memory_capacity[1] = pages

        owned_set = frozenset(owned_physical_layers(rank, world_size))
        v2o, v2g, v2l = [], [], []
        o_idx = g_idx = l_idx = 0
        for phys, _ in config.visits:
            if phys not in owned_set:
                v2o.append(-1)
                v2g.append(-1)
                v2l.append(-1)
            else:
                v2o.append(o_idx)
                o_idx += 1
                if config.is_local(phys):
                    v2g.append(-1)
                    v2l.append(l_idx)
                    l_idx += 1
                else:
                    v2g.append(g_idx)
                    v2l.append(-1)
                    g_idx += 1

        return cls(
            backing.backing,
            backing.layout,
            backing.memory_capacity,
            regions,
            config=config,
            rank=rank,
            world_size=world_size,
            ring_len=config.ring_len(prefill_chunk),
            visit_to_owned=tuple(v2o),
            visit_to_global=tuple(v2g),
            visit_to_local=tuple(v2l),
            n_owned_local=l_idx,
            n_owned_global=g_idx,
            dspark=dspark and (rank == 0),
        )

    @property
    def last_hidden(self) -> torch.Tensor:
        return self.region("last_hidden")

    @property
    def draft_rnn_context(self) -> torch.Tensor:
        return self.region("draft_rnn_context")

    def partial_pages(self):
        return tuple(self.pages.items())

    def draft_pages(self):
        return ()

    def kv_caches(self, visit: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        Hkv = self.config.num_kv_heads
        D = self.config.head_dim
        g_idx = self.visit_to_global[visit]
        if g_idx >= 0:
            layer_bytes = k4v8_layer_bytes(PAGE_TOKENS, Hkv, D)
            k_plane = PAGE_TOKENS * Hkv * (D // 2)
            ksf_plane = PAGE_TOKENS * Hkv * (D // 16)
            v_plane = PAGE_TOKENS * Hkv * D
            p_all = self.pages["global_kv"]
            num_pages = int(p_all.shape[0])
            layer = p_all.view(num_pages, self.n_owned_global, layer_bytes)[:, g_idx]
            k_u8 = layer[:, :k_plane].view(num_pages, PAGE_TOKENS, Hkv, D // 2)
            ksf_u8 = layer[:, k_plane : k_plane + ksf_plane].view(num_pages, PAGE_TOKENS, Hkv, D // 16)
            v_u8 = layer[:, k_plane + ksf_plane : k_plane + ksf_plane + v_plane].view(num_pages, PAGE_TOKENS, Hkv, D)
            return k_u8, ksf_u8, v_u8, 0

        l_idx = self.visit_to_local[visit]
        assert l_idx >= 0, f"visit {visit} not owned by rank {self.rank}"
        R = self.ring_len
        k_plane = R * Hkv * (D // 2)
        ksf_plane = R * Hkv * (D // 16)
        v_plane = R * Hkv * D
        local_all = self.region("local_kv")
        num_slots = int(local_all.shape[0])
        layer = local_all[:, l_idx]
        k_u8 = layer[:, :k_plane].view(num_slots, R, Hkv, D // 2)
        ksf_u8 = layer[:, k_plane : k_plane + ksf_plane].view(num_slots, R, Hkv, D // 16)
        v_u8 = layer[:, k_plane + ksf_plane : k_plane + ksf_plane + v_plane].view(num_slots, R, Hkv, D)
        return k_u8, ksf_u8, v_u8, R

    def kv_sconv_histories(self, visit: int) -> tuple[torch.Tensor, torch.Tensor]:
        oi = self.visit_to_owned[visit]
        assert oi >= 0, f"visit {visit} not owned by rank {self.rank}"
        reg = self.region("kv_sconv")
        return reg[:, oi, 0], reg[:, oi, 1]

    def out_sconv_histories(self, visit: int) -> tuple[torch.Tensor, torch.Tensor]:
        oi = self.visit_to_owned[visit]
        assert oi >= 0, f"visit {visit} not owned by rank {self.rank}"
        reg = self.region("out_sconv")
        return reg[:, oi, 0], reg[:, oi, 1]

    def clear_for_preparation(self) -> None:
        self.backing[: int(self.memory_capacity[0].item())].zero_()
        count = int(self.memory_capacity[1].item())
        for value in self.pages.values():
            value[:count].zero_()

    def codec_layout(self, regions, buffers) -> dict:
        """Describe per-rank K4V8 KV pages and continuation state for Helios prefix cache."""
        cfg = self.config
        fields: list[dict[str, int | str]] = []
        for r in sorted(self.layout.regions, key=lambda item: item.offset):
            if r.name == "local_kv":
                fields.extend(_k4v8_codec_fields(
                    "state_pool", int(r.offset), self.n_owned_local, self.ring_len, cfg.num_kv_heads, cfg.head_dim,
                ))
            elif r.name == "global_kv":
                fields.extend(_k4v8_codec_fields(
                    "state_pool", int(r.offset), self.n_owned_global, PAGE_TOKENS, cfg.num_kv_heads, cfg.head_dim,
                ))
            elif r.name == "draft_kv" and self.dspark and cfg.draft is not None:
                dc = cfg.draft
                fields.extend(_k4v8_codec_fields(
                    "state_pool", int(r.offset), dc.num_layers, PAGE_TOKENS, dc.num_kv_heads, dc.head_dim,
                ))
            else:
                enc = c.default_field_encoding(r.name, r.dtype, r.shape)
                fields.append(dict(buffer="state_pool", offset=int(r.offset), length=int(r.nbytes), encoding=int(enc)))

        for region in regions:
            if region.get("kind") == p.CONTINUATION_STATE:
                continue
            name = region["storage"]["buffer"]
            if name == "cache.global_kv":
                fields.extend(_k4v8_codec_fields(
                    name, 0, self.n_owned_global, PAGE_TOKENS, cfg.num_kv_heads, cfg.head_dim,
                ))
            elif name == "cache.draft_kv" and self.dspark and cfg.draft is not None:
                dc = cfg.draft
                fields.extend(_k4v8_codec_fields(
                    name, 0, dc.num_layers, PAGE_TOKENS, dc.num_kv_heads, dc.head_dim,
                ))
            else:
                tensor = buffers[name]
                enc = c.default_field_encoding(name, tensor.dtype, tensor.shape[1:])
                fields.append(dict(buffer=name, offset=0, length=int(tensor[0].numel() * tensor.element_size()), encoding=int(enc)))
        return dict(revision=1, fields=fields)

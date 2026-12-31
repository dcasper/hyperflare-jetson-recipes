# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-rank sharded GDN recurrent + packed K4V8 paged KV pool (+ optional Rank-0 MTP draft KV) for Qwen4-35B-A3B."""

from __future__ import annotations

from dataclasses import dataclass
import os
import torch

from ignition.components.state import StateLayout, StateStorage
from hyperflare_jetson_recipes.components.fa2_sm87 import k4v8_layer_bytes

from .config import PAGE_TOKENS, Qwen4Config, owned_layers


def rank_attn_layers(config: Qwen4Config, rank: int, world_size: int, *, mtp: bool = False) -> tuple[int, ...]:
    owned = owned_layers(rank, world_size, config.layers, mtp=mtp)
    return tuple(i for i in owned if config.layer_types[i] == "full_attention")


def rank_gdn_layers(config: Qwen4Config, rank: int, world_size: int, *, mtp: bool = False) -> tuple[int, ...]:
    owned = owned_layers(rank, world_size, config.layers, mtp=mtp)
    return tuple(i for i in owned if config.layer_types[i] == "linear_attention")


def page_specs(config: Qwen4Config, *, rank: int, world_size: int, mtp: bool = False):
    attn_count = len(rank_attn_layers(config, rank, world_size, mtp=mtp))
    layer_bytes = k4v8_layer_bytes(PAGE_TOKENS, config.num_kv_heads, config.head_dim)
    yield "trunk_kv", (max(1, attn_count) * layer_bytes,)
    if mtp and rank == 0:
        yield "draft_kv", (layer_bytes,)


def page_bytes(config: Qwen4Config, *, rank: int, world_size: int, mtp: bool = False) -> int:
    return sum(shape[0] for _, shape in page_specs(config, rank=rank, world_size=world_size, mtp=mtp))


def continuation_layout(config: Qwen4Config, *, rank: int, world_size: int, mtp: bool = False) -> StateLayout:
    regions = []
    conv_ch = config.gdn_conv_channels
    owned = owned_layers(rank, world_size, config.layers, mtp=mtp)
    for idx in owned:
        if idx in config.ple_layers:
            regions.extend((
                (f"layer{idx}.ple_prev", (config.ple_ngram_size - 1,), torch.int64),
                (f"layer{idx}.ple_conv", (config.ple_hist_len, config.hc_count * config.hidden), torch.bfloat16),
            ))
    for idx in rank_gdn_layers(config, rank, world_size, mtp=mtp):
        regions.extend((
            (f"layer{idx}.convolution", (config.ssm_conv_kernel - 1, conv_ch), torch.bfloat16),
            (
                f"layer{idx}.recurrent",
                (config.ssm_num_v_heads, config.ssm_head_dim + 8, config.ssm_head_dim)
                if (os.environ.get("QWEN4_GDN_STATE_INT8", "0") == "1" and config.ssm_head_dim == 128)
                else (config.ssm_num_v_heads, config.ssm_head_dim, config.ssm_head_dim),
                torch.int8
                if (os.environ.get("QWEN4_GDN_STATE_INT8", "0") == "1" and config.ssm_head_dim == 128)
                else torch.bfloat16,
            ),
        ))
    for name, shape in page_specs(config, rank=rank, world_size=world_size, mtp=mtp):
        if name.startswith("draft"):
            regions.append((name, (2, *shape), torch.uint8))
        else:
            regions.append((name, shape, torch.uint8))
    regions.append(("last_hidden", (config.hidden,), torch.bfloat16))
    if mtp and rank == 0:
        regions.append(("last_hc", (config.hc_count * config.hidden,), torch.bfloat16))
    regions.append(("consumed_tokens", (1,), torch.int64))
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class ShardedQwen4Pool(StateStorage):
    pages: dict[str, torch.Tensor]
    config: Qwen4Config | None = None
    rank: int = 0
    world_size: int = 2
    mtp: bool = False

    @classmethod
    def for_model(
        cls,
        config: Qwen4Config,
        slots: int,
        pages: int,
        device: torch.device,
        *,
        rank: int,
        world_size: int,
        mtp: bool = False,
        storage=None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
    ) -> ShardedQwen4Pool:
        layout = continuation_layout(config, rank=rank, world_size=world_size, mtp=mtp)
        maximum = pages if storage is None else maximum_pages
        backing = StateStorage.allocate(
            layout, slots, device, storage=storage, maximum_slots=maximum_rows, backed_slots=backed_slots,
        )
        regions = {}
        for name, shape in page_specs(config, rank=rank, world_size=world_size, mtp=mtp):
            regions[name] = (
                torch.zeros((pages, *shape), dtype=torch.uint8, device=device)
                if storage is None
                else storage.device_allocate(
                    name, (maximum, *shape), torch.uint8, group="KV_PAGES", maximum=maximum, units=pages,
                )
            )
        backing.memory_capacity[1] = pages
        return cls(
            backing.backing, backing.layout, backing.memory_capacity, regions,
            config=config, rank=rank, world_size=world_size, mtp=mtp,
        )

    @property
    def last_hidden(self) -> torch.Tensor:
        return self.region("last_hidden")

    @property
    def last_hc(self) -> torch.Tensor:
        return self.region("last_hc")

    def partial_pages(self):
        return tuple((k, v) for k, v in self.pages.items() if not k.startswith("draft"))

    def draft_pages(self):
        return tuple((k, v) for k, v in self.pages.items() if k.startswith("draft"))

    def recurrent(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.region(f"layer{layer}.convolution"), self.region(f"layer{layer}.recurrent")

    def clear_for_preparation(self) -> None:
        rows = int(self.memory_capacity[0].item())
        pages = int(self.memory_capacity[1].item())
        self.backing[:rows].zero_()
        for tensor in self.pages.values():
            tensor[:pages].zero_()

    def kv_page_buffers(self) -> dict[str, torch.Tensor]:
        return {f"cache.{name}": tensor for name, tensor in self.pages.items()}

    def kv_page_shapes(self) -> dict[str, tuple[int, ...]]:
        return {name: tuple(tensor.shape[1:]) for name, tensor in self.pages.items()}

    def page_tensor(self, name: str) -> torch.Tensor:
        return self.pages[name]

    def codec_layout(self, config: Qwen4Config) -> dict:
        kv_tensors = {}
        for name, shape in self.kv_page_shapes().items():
            t = self.pages[name]
            kv_tensors[name] = {
                "buffer": f"cache.{name}",
                "dtype": str(t.dtype).removeprefix("torch."),
                "page_shape": list(shape),
                "page_bytes": int(t.element_size() * t[0].numel()),
            }
        return {
            "revision": 1,
            "page_tokens": PAGE_TOKENS,
            "kv_tensors": kv_tensors,
            "state_pool": {
                "buffer": "state_pool",
                "row_bytes": int(self.layout.row_bytes),
                "regions": [
                    {
                        "name": region.name,
                        "offset": int(region.offset),
                        "nbytes": int(region.nbytes),
                        "dtype": str(region.dtype).removeprefix("torch."),
                        "shape": list(region.shape),
                    }
                    for region in self.layout.regions
                ],
            },
        }

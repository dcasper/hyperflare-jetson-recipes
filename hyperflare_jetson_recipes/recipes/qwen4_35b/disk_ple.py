# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native disk-backed Layer-1 PLE/Engram for Qwen4-35B-A3B via Helios EOS_XOR_MODULO + FP8_E4M3_GLOBAL.

Architecture (multi-rank PP=2 / PP=3):
- Rank 0 owns Layer 1 and holds the 160,003,584 x 128 FP8 E4M3 single-plane table (~20.48 GB)
  on local NVMe via `table.shards` (`rank=0, first_row=0, rows=160_003_584`).
- Peer ranks (Rank 1..W-1) hold a 1-row (128-byte) dummy shard (`rows=1`), publish all `-1`s
  (`publish_noop`), perform zero disk reads, and store 128 bytes on disk.
- On Rank 0, row IDs (`16` heads per token, 2-gram + 3-gram EOS-reset XOR-modulo hash) are
  computed on GPU and published to the MappedHost request mailbox BEFORE Layer 0 executes.
  Helios stages the requested FP8 rows while Layer 0 runs (~2-3 ms decode / ~40 ms prefill),
  completely overlapping NVMe I/O + Helios RAM row cache hits before Layer 1 calls `wait_ready()`.
- Supports deferred speculative commit (`compute_row_ids_with_history`) so rejected MTP draft
  tokens never corrupt `ple_prev` or `ple_conv`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ignition.components.readiness import PreparedReadinessWait, ReadinessTimings
    from .config import Qwen4Config

# Matches flare.runtime.EngramTable.Encoding.FP8_E4M3_GLOBAL and EngramHash.Method.EOS_XOR_MODULO.
ENCODING_FP8_E4M3_GLOBAL = 4
METHOD_EOS_XOR_MODULO = 2


@dataclass(frozen=True)
class DiskPLECoreData:
    """Backing FP8 file + Helios ModelIndex.engram metadata with rank-partitioned shards."""

    engram_fp8_path: Path
    dummy_128b_path: Path
    ple_rows: int
    embedding_width: int
    global_scale: float
    vocab_size: int
    eos_token_id: int
    multipliers: tuple[int, ...]
    primes: tuple[int, ...]
    offsets: tuple[int, ...]
    world_size: int

    @classmethod
    def from_meta_dir(cls, meta_dir: Path, cfg: Qwen4Config, *, world_size: int) -> DiskPLECoreData:
        meta_path = Path(meta_dir) / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing PLE FP8 metadata: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return cls(
            engram_fp8_path=Path(meta["engram_fp8_path"]),
            dummy_128b_path=Path(meta["dummy_128b_path"]),
            ple_rows=int(meta["rows"]),
            embedding_width=int(meta["width"]),
            global_scale=float(meta["global_scale"]),
            vocab_size=int(cfg.vocab_size),
            eos_token_id=int(cfg.ple_eos_token_id),
            multipliers=tuple(int(x) for x in cfg.ple_multipliers),
            primes=tuple(int(x) for x in cfg.ple_head_vocab_sizes),
            offsets=tuple(int(x) for x in cfg.ple_head_offsets),
            world_size=int(world_size),
        )

    def export_metadata(self) -> dict:
        """Build Helios `ModelIndex.engram` dict with Rank 0 owning all real rows and peers owning 1 dummy row."""
        row_bytes = self.embedding_width
        shards = [
            {
                "rank": 0,
                "first_row": 0,
                "rows": int(self.ple_rows),
                "weights": [{
                    "path": str(self.engram_fp8_path),
                    "offset": 0,
                    "nbytes": int(self.ple_rows * row_bytes),
                }],
            }
        ]
        for r in range(1, self.world_size):
            shards.append({
                "rank": int(r),
                "first_row": int(self.ple_rows + (r - 1)),
                "rows": 1,
                "weights": [{
                    "path": str(self.dummy_128b_path),
                    "offset": 0,
                    "nbytes": int(row_bytes),
                }],
            })
        total_rows = self.ple_rows + max(0, self.world_size - 1)
        table = {
            "layer": 1,
            "rows": int(total_rows),
            "embedding_width": int(self.embedding_width),
            "scale_block": 0,
            "hash": {
                "method": METHOD_EOS_XOR_MODULO,
                "orders": [2] * 8 + [3] * 8,
                "multipliers": list(self.multipliers),
                "primes": list(self.primes),
                "offsets": list(self.offsets),
            },
            "weight_buffer": "ple_l1_weights",
            "scale_buffer": "",
            "hash_buffer": "ple_l1_ids",
            "request_buffer": "ple_l1_requests",
            "ready_event": "ple_l1_ready",
            "encoding": ENCODING_FP8_E4M3_GLOBAL,
            "global_scale": float(self.global_scale),
        }
        if self.world_size > 1:
            table["shards"] = shards
        else:
            table["weights"] = shards[0]["weights"]
        return {
            "token_map": [],
            "pad_token_id": int(self.eos_token_id),
            "compressed_vocabulary": int(self.vocab_size),
            "tables": [table],
        }


@dataclass
class DiskPLEState:
    """Per-rank staged FP8 PLE table state (Rank 0 gathers real rows; peers publish noop)."""

    rank: int
    ple_rows: int
    embedding_width: int
    num_heads: int
    max_tokens: int
    global_scale: float
    eos_token_id: int
    staged_weights: torch.Tensor        # [max_tokens * 16, 128] uint8
    hashes: torch.Tensor                # [max_tokens, 16] int64
    mailbox_owner: object
    mailbox: torch.Tensor               # [max_tokens * 16 + 1] int64 (MappedHost)
    ready: torch.cuda.Event
    timings: ReadinessTimings
    wait: PreparedReadinessWait
    multipliers: torch.Tensor           # [3] int64
    primes: torch.Tensor                # [16] int64
    offsets: torch.Tensor               # [16] int64
    core_data: DiskPLECoreData | None = None

    @classmethod
    def allocate(
        cls,
        cfg: Qwen4Config,
        *,
        rank: int,
        max_tokens: int,
        device: torch.device,
        frame: torch.Tensor,
        global_scale: float,
        ple_rows: int = 160_003_584,
        host_allocator=None,
        core_data: DiskPLECoreData | None = None,
    ) -> DiskPLEState:
        from ignition.components.readiness import PreparedReadinessWait, ReadinessTimings
        from ignition.preparation.persistent import persistent_copy

        num_heads = int(cfg.ple_num_heads)  # 16
        width = int(cfg.ple_head_dim)       # 128
        max_staged = max_tokens * num_heads

        timings = ReadinessTimings.allocate(frame, 1)
        staged_weights = torch.zeros((max_staged, width), dtype=torch.uint8, device=device)
        hashes = torch.full((max_tokens, num_heads), -1, dtype=torch.int64, device=device)
        if host_allocator is not None:
            mailbox_owner = host_allocator("ple_l1_requests", (max_staged + 1,), torch.int64)
            mailbox_owner.host_view.zero_()
            mailbox = mailbox_owner.device_view
        else:
            mailbox_owner = torch.zeros((max_staged + 1,), dtype=torch.int64, device=device)
            mailbox = mailbox_owner
        ready = torch.cuda.Event(external=True)
        ready.record(torch.cuda.current_stream(device))
        wait = PreparedReadinessWait(timings, 0)

        multipliers = persistent_copy(torch.tensor(cfg.ple_multipliers, dtype=torch.int64, device=device))
        primes = persistent_copy(torch.tensor(cfg.ple_head_vocab_sizes, dtype=torch.int64, device=device))
        offsets = persistent_copy(torch.tensor(cfg.ple_head_offsets, dtype=torch.int64, device=device))

        return cls(
            rank=rank,
            ple_rows=ple_rows,
            embedding_width=width,
            num_heads=num_heads,
            max_tokens=max_tokens,
            global_scale=float(global_scale),
            eos_token_id=int(cfg.ple_eos_token_id),
            staged_weights=staged_weights,
            hashes=hashes,
            mailbox_owner=mailbox_owner,
            mailbox=mailbox,
            ready=ready,
            timings=timings,
            wait=wait,
            multipliers=multipliers,
            primes=primes,
            offsets=offsets,
            core_data=core_data,
        )

    @property
    def table_indices(self) -> tuple[int, ...]:
        return (0,)

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            **self.timings.buffers(),
            "ple_l1_weights": self.staged_weights,
            "ple_l1_ids": self.hashes,
            "ple_l1_requests": self.mailbox,
        }

    def events(self) -> dict[str, int]:
        return {"ple_l1_ready": int(self.ready.cuda_event)}

    def export_metadata(self) -> dict | None:
        if self.core_data is None:
            return None
        return self.core_data.export_metadata()

    def compute_row_ids_with_history(
        self,
        token_ids: torch.Tensor,         # [T] int64 or int32
        positions: torch.Tensor,         # [T] int64 or int32 (<0 means padded)
        prev_tokens_plus1: torch.Tensor, # [2] int64 (stored as tok+1; 0 means empty/missing -> EOS)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute [T, 16] int64 PLE row IDs and `[2 + T]` extended prev_plus1 history for deferred commit."""
        eos = self.eos_token_id
        tok = token_ids.to(torch.int64)
        valid_pos = positions >= 0

        p_raw = prev_tokens_plus1.to(torch.int64)
        p_tok = torch.where(p_raw > 0, p_raw - 1, eos)  # [2] = [t_{-2}, t_{-1}]
        ext_tok = torch.cat((p_tok, torch.where(valid_pos, tok, eos)), dim=0)  # [T + 2]

        c0 = ext_tok[2:]
        raw1 = ext_tok[1:-1]
        raw2 = ext_tok[:-2]

        cut1 = (raw1 < 0) | (raw1 == eos)
        c1 = torch.where(cut1, eos, raw1)
        cut2 = cut1 | (raw2 < 0) | (raw2 == eos)
        c2 = torch.where(cut2, eos, raw2)

        m0 = self.multipliers[0]
        m1 = self.multipliers[1]
        m2 = self.multipliers[2]

        mixed2 = (c0 * m0) ^ (c1 * m1)
        mixed3 = mixed2 ^ (c2 * m2)

        h2 = torch.remainder(mixed2[:, None], self.primes[None, :8]) + self.offsets[None, :8]
        h3 = torch.remainder(mixed3[:, None], self.primes[None, 8:]) + self.offsets[None, 8:]
        rows = torch.cat((h2, h3), dim=1)
        rows = torch.where(valid_pos[:, None], rows, -1)

        ext_p1 = torch.cat((p_raw, tok + 1), dim=0)  # [T + 2]
        return rows, ext_p1

    def compute_row_ids(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        prev_tokens_plus1: torch.Tensor,
        live_count: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute [T, 16] PLE row IDs and return updated [2] prev_tokens_plus1 after advancing by live_count."""
        T = int(token_ids.shape[0])
        rows, ext_p1 = self.compute_row_ids_with_history(token_ids, positions, prev_tokens_plus1)
        lc = live_count.to(torch.int64).clamp(0, T)
        idx = lc + torch.arange(2, dtype=torch.int64, device=token_ids.device)
        return rows, ext_p1[idx]

    def publish_rows(self, rows_2d: torch.Tensor, *, sequence: torch.Tensor) -> None:
        """Publish [T, 16] row IDs (padded with -1 to max_tokens * 16) to the MappedHost mailbox."""
        from ignition.components.ngram_delivery import publish_requests

        total_rows = self.max_tokens * self.num_heads
        flat = rows_2d.reshape(-1).to(torch.int64)
        valid = (flat >= 0) & (flat < self.ple_rows)
        safe = torch.where(valid, flat, -1)
        if safe.numel() < total_rows:
            pad = torch.full((total_rows - safe.numel(),), -1, dtype=torch.int64, device=safe.device)
            safe = torch.cat((safe, pad), dim=0)
        elif safe.numel() > total_rows:
            safe = safe[:total_rows]
        publish_requests(safe.contiguous(), self.mailbox, sequence)

    def publish_noop(self, *, sequence: torch.Tensor) -> None:
        """Publish all `-1` rows so Helios performs 0 disk reads and signals readiness immediately."""
        from ignition.components.ngram_delivery import publish_requests

        total_rows = self.max_tokens * self.num_heads
        empty = torch.full((total_rows,), -1, dtype=torch.int64, device=self.staged_weights.device)
        publish_requests(empty, self.mailbox, sequence)

    def wait_ready(self) -> None:
        from ignition.components.readiness import wait_for_readiness

        barrier_in, barrier_out = self.wait.operands(self.staged_weights)
        wait_for_readiness(
            self.staged_weights,
            self.ready.cuda_event,
            self.timings.timestamps,
            self.timings.frame,
            0,
            barrier_in,
            barrier_out,
            self.wait.handle,
        )

    def dequant_bf16(self, tokens: int) -> torch.Tensor:
        """Dequantize first `tokens * 16` staged FP8 E4M3 rows into `[tokens, 16 * 128]` BF16."""
        n = tokens * self.num_heads
        fp8 = self.staged_weights[:n].contiguous().view(torch.float8_e4m3fn)
        return (fp8.to(torch.bfloat16) * self.global_scale).reshape(tokens, self.num_heads * self.embedding_width).contiguous()

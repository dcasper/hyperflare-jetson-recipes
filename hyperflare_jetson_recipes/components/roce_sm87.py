# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 CUDA-graph-capturable unicast & pipelined point-to-point bridge over Flare RoceProxy."""

from __future__ import annotations

from functools import lru_cache
import importlib.util
from pathlib import Path
import torch
from torch.utils.cpp_extension import load as load_cpp_extension


@lru_cache(maxsize=1)
def _roce_sm87_ext():
    src = Path(__file__).resolve().parents[1] / "csrc" / "roce_sm87_ops.cu"
    name = "hyperflare_roce_sm87_cuda"
    cache_root = Path.home() / ".cache" / "torch_extensions"
    if cache_root.is_dir():
        for so in sorted(cache_root.glob(f"*/{name}/{name}.so"), key=lambda p: p.stat().st_mtime, reverse=True):
            if so.stat().st_mtime >= src.stat().st_mtime:
                spec = importlib.util.spec_from_file_location(name, str(so))
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    return mod
    return load_cpp_extension(
        name=name,
        sources=[str(src)],
        extra_cuda_cflags=["-O3", "-arch=sm_87"],
        verbose=False,
    )


def copy_state_row_cond(
    src_backing: torch.Tensor,
    src_row: torch.Tensor,
    dst_backing: torch.Tensor,
    dst_row: torch.Tensor,
) -> None:
    """Zero-temp conditional 2D state-pool row copy across same or distinct backing pools."""
    _roce_sm87_ext().copy_row_cond(src_backing, src_row, dst_backing, dst_row)


class SM87PPBridge:
    """Thin SM87 pipeline-parallel send/recv & simultaneous shift bridge backed by RoceProxy."""

    def __init__(self, runtime, *, spin_limit: int = 200_000_000):
        self.runtime = runtime
        self.rank = int(runtime.rank)
        self.world_size = int(runtime.world_size)
        self.n_rails = int(len(runtime.hca_names))
        self.spin_limit = int(spin_limit)
        layout = runtime._layout
        self.region_ptr = int(runtime._region.data_ptr())
        self.d_seq = runtime._counters_u64[:1]
        self.send_off = int(layout.send_off)
        self.recv_off = int(layout.recv_off)
        self.flag_off = int(layout.flag_off)
        self.ctrl_off = int(layout.ctrl_off)
        self.slot_bytes = int(runtime._slot_bytes)

    def send_recv(
        self,
        src_rank: int,
        dst_rank: int | tuple[int, ...],
        send_tensor: torch.Tensor | None,
        recv_tensor: torch.Tensor | None,
        *,
        d_active_m: torch.Tensor | None = None,
        row_bytes: int = 0,
    ) -> None:
        """Unicast / masked multicast pipeline hop: non-destination peers receive only an 8-byte flag."""
        ext = _roce_sm87_ext()
        is_src = (self.rank == src_rank)
        dst_tuple = dst_rank if isinstance(dst_rank, tuple) else (dst_rank,)
        is_dst = (self.rank in dst_tuple)

        s_t = send_tensor.contiguous() if (is_src and send_tensor is not None) else None
        r_t = recv_tensor if (is_dst and recv_tensor is not None) else None
        s_bytes = int(s_t.nbytes) if s_t is not None else 16
        r_bytes = int(r_t.nbytes) if r_t is not None else 0
        if s_bytes % 16 != 0 or r_bytes % 16 != 0:
            raise ValueError(f"SM87PPBridge payload must be 16-byte aligned (got send={s_bytes}, recv={r_bytes})")
        if s_bytes > self.slot_bytes or r_bytes > self.slot_bytes:
            raise ValueError(
                f"SM87PPBridge payload ({max(s_bytes, r_bytes)} B) exceeds slot_bytes ({self.slot_bytes} B)"
            )

        dst_mask = 0
        if s_t is not None:
            for d in dst_tuple:
                if int(d) != self.rank:
                    dst_mask |= (1 << int(d))

        ext.pp_exchange(
            s_t, r_t, self.region_ptr, self.d_seq,
            d_active_m if s_t is not None else None,
            d_active_m if r_t is not None else None,
            self.send_off, self.recv_off, self.flag_off, self.ctrl_off, self.slot_bytes,
            self.rank, self.world_size, int(src_rank), self.n_rails,
            s_bytes, r_bytes, int(row_bytes), int(dst_mask), self.spin_limit,
        )

    def pipeline_shift(
        self,
        send_tensor: torch.Tensor | None,
        dst_rank: int,
        recv_tensor: torch.Tensor | None,
        src_rank: int,
        *,
        d_send_m: torch.Tensor | None = None,
        d_recv_m: torch.Tensor | None = None,
        row_bytes: int = 0,
        recv_row_bytes: int = 0,
    ) -> None:
        """Simultaneous all-rank pipeline shift: each rank unicasts to dst_rank and receives from src_rank."""
        ext = _roce_sm87_ext()
        s_t = send_tensor.contiguous() if (send_tensor is not None and dst_rank >= 0) else None
        r_t = recv_tensor if (recv_tensor is not None and src_rank >= 0) else None
        s_bytes = int(s_t.nbytes) if s_t is not None else 16
        r_bytes = int(r_t.nbytes) if r_t is not None else 0
        if s_bytes % 16 != 0 or r_bytes % 16 != 0:
            raise ValueError(f"SM87PPBridge payload must be 16-byte aligned (got send={s_bytes}, recv={r_bytes})")
        if s_bytes > self.slot_bytes or r_bytes > self.slot_bytes:
            raise ValueError(
                f"SM87PPBridge payload ({max(s_bytes, r_bytes)} B) exceeds slot_bytes ({self.slot_bytes} B)"
            )
        dst_mask = (1 << int(dst_rank)) if (s_t is not None and int(dst_rank) != self.rank) else 0
        peer = int(src_rank) if r_t is not None else 0

        ext.pp_exchange(
            s_t, r_t, self.region_ptr, self.d_seq,
            d_send_m if s_t is not None else None,
            d_recv_m if r_t is not None else None,
            self.send_off, self.recv_off, self.flag_off, self.ctrl_off, self.slot_bytes,
            self.rank, self.world_size, peer, self.n_rails,
            s_bytes, r_bytes, int(row_bytes), int(dst_mask), self.spin_limit, int(recv_row_bytes),
        )

    def post_send(
        self,
        send_tensor: torch.Tensor | None,
        dst_rank: int,
        *,
        d_send_m: torch.Tensor | None = None,
        row_bytes: int = 0,
    ) -> None:
        """Non-blocking half of pipeline_shift: stages payload & rings ABI-15 doorbell, returns immediately."""
        ext = _roce_sm87_ext()
        s_t = send_tensor.contiguous() if (send_tensor is not None and dst_rank >= 0) else None
        s_bytes = int(s_t.nbytes) if s_t is not None else 16
        if s_bytes % 16 != 0 or s_bytes > self.slot_bytes:
            raise ValueError(f"SM87PPBridge post_send invalid size {s_bytes} (slot_bytes={self.slot_bytes})")
        dst_mask = (1 << int(dst_rank)) if (s_t is not None and int(dst_rank) != self.rank) else 0
        ext.pp_post_send(
            s_t, self.region_ptr, self.d_seq,
            d_send_m if s_t is not None else None,
            self.send_off, self.ctrl_off, self.slot_bytes,
            s_bytes, int(row_bytes), int(dst_mask),
        )

    def wait_recv(
        self,
        recv_tensor: torch.Tensor | None,
        src_rank: int,
        *,
        d_recv_m: torch.Tensor | None = None,
        row_bytes: int = 0,
    ) -> None:
        """Second half of pipeline_shift: waits on peer readiness flags & copies recv payload."""
        ext = _roce_sm87_ext()
        r_t = recv_tensor if (recv_tensor is not None and src_rank >= 0) else None
        r_bytes = int(r_t.nbytes) if r_t is not None else 0
        if r_bytes % 16 != 0 or r_bytes > self.slot_bytes:
            raise ValueError(f"SM87PPBridge wait_recv invalid size {r_bytes} (slot_bytes={self.slot_bytes})")
        peer = int(src_rank) if r_t is not None else 0
        ext.pp_wait_recv(
            r_t, self.region_ptr, self.d_seq,
            d_recv_m if r_t is not None else None,
            self.recv_off, self.flag_off, self.ctrl_off, self.slot_bytes,
            self.rank, self.world_size, peer, self.n_rails,
            r_bytes, int(row_bytes), self.spin_limit,
        )


    def snapshot_seq(self) -> torch.Tensor:
        """Capture current d_seq into a 1-element int64 tensor for async peer-wait offsets."""
        ext = _roce_sm87_ext()
        base = torch.empty((1,), dtype=torch.int64, device=self.d_seq.device)
        ext.pp_snapshot_seq(self.d_seq, base)
        return base

    def post_send_credit(
        self,
        send_tensor: torch.Tensor | None,
        dst_rank: int,
        *,
        d_send_m: torch.Tensor | None = None,
        row_bytes: int = 0,
        credit_peer: int = -1,
        credit_delta: int = 2,
    ) -> None:
        """Credit-gated non-blocking send post: waits only if reusing a slot peer hasn't cleared."""
        ext = _roce_sm87_ext()
        s_t = send_tensor.contiguous() if (send_tensor is not None and dst_rank >= 0) else None
        s_bytes = int(s_t.nbytes) if s_t is not None else 16
        if s_bytes % 16 != 0 or s_bytes > self.slot_bytes:
            raise ValueError(f"SM87PPBridge post_send_credit invalid size {s_bytes} (slot_bytes={self.slot_bytes})")
        dst_mask = (1 << int(dst_rank)) if (s_t is not None and int(dst_rank) != self.rank) else 0
        ext.pp_post_send_credit(
            s_t, self.region_ptr, self.d_seq,
            d_send_m if s_t is not None else None,
            self.send_off, self.flag_off, self.ctrl_off, self.slot_bytes, self.n_rails,
            s_bytes, int(row_bytes), int(dst_mask), int(credit_peer), int(credit_delta),
            self.spin_limit,
        )

    def wait_recv_peer(
        self,
        recv_tensor: torch.Tensor | None,
        src_rank: int,
        seq_base: torch.Tensor,
        seq_offset: int,
        *,
        d_recv_m: torch.Tensor | None = None,
        row_bytes: int = 0,
    ) -> None:
        """Single-peer wait at (seq_base + seq_offset) and copy recv payload."""
        ext = _roce_sm87_ext()
        r_t = recv_tensor if (recv_tensor is not None and src_rank >= 0) else None
        r_bytes = int(r_t.nbytes) if r_t is not None else 0
        if r_bytes % 16 != 0 or r_bytes > self.slot_bytes:
            raise ValueError(f"SM87PPBridge wait_recv_peer invalid size {r_bytes} (slot_bytes={self.slot_bytes})")
        ext.pp_wait_recv_peer(
            r_t, self.region_ptr, seq_base, int(seq_offset),
            d_recv_m if r_t is not None else None,
            self.recv_off, self.flag_off, self.ctrl_off, self.slot_bytes,
            int(src_rank), self.n_rails,
            r_bytes, int(row_bytes), self.spin_limit,
        )

    def broadcast_from_root(
        self,
        send_tensor: torch.Tensor | None,
        recv_tensor: torch.Tensor | None,
    ) -> None:
        """Rank 0 broadcasts a small 16B-aligned control buffer (e.g., emitted_count) to all peers."""
        ext = _roce_sm87_ext()
        is_src = (self.rank == 0)
        s_t = send_tensor.contiguous() if (is_src and send_tensor is not None) else None
        r_t = recv_tensor if (not is_src and recv_tensor is not None) else None
        s_bytes = int(s_t.nbytes) if s_t is not None else 16
        r_bytes = int(r_t.nbytes) if r_t is not None else 0
        dst_mask = ((1 << self.world_size) - 1) ^ 1 if is_src else 0
        ext.pp_exchange(
            s_t, r_t, self.region_ptr, self.d_seq,
            None, None,
            self.send_off, self.recv_off, self.flag_off, self.ctrl_off, self.slot_bytes,
            self.rank, self.world_size, 0, self.n_rails,
            s_bytes, r_bytes, 0, int(dst_mask), self.spin_limit,
        )

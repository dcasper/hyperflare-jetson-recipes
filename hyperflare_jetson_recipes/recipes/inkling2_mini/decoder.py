# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared SM87 Inkling-2-Mini text decoder (48 logical visits, PTQ1_0+FWHT128 MoE, Q4_0 attn/head, FP8 KV)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from hyperflare_jetson_recipes.components.inkling2_sm87 import (
    add2_bf16,
    add3_bf16,
    bf16_linear,
    bf16_linear_2x,
    bf16_linear_3x,
    bf16_router_topk8,
    op_attn_prefill_k4v8,
    op_attn_verify_k4v8,
    op_cross_pass_prepare,
    op_cross_pass_probs,
    op_fused_gate_mix_rmsnorm_fwht128_q8_128,
    op_fused_sigmoid_gate_quantize_q8_32,
    op_sigmoid_gate_strided_bf16,
    op_gate_mix_rmsnorm,
    op_gate_mix_rmsnorm_3x,
    op_norm_cat_cross_pass,
    op_norm_cat_cross_pass_3x,
    op_qkv_prep_write_k4v8_fused,
    op_sconv_commit_batched,
    op_sconv_dynamic,
    op_sconv_static,
    op_sconv_static_pair,
    op_softcap_fp32,
    residual_mix,
    rmsnorm_bf16,
)
from hyperflare_jetson_recipes.components.pq2_q8_linear import (
    Q4Linear,
    op_q4_0_mmvq_softcap_fp32,
    op_quantize_q8_32_q4_bf16,
    q4_0_embedding,
    q8_32_bytes,
)
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace
from hyperflare_jetson_recipes.components.ptq1_0_moe import PTQ1MoE, q8_128_moe_bytes

from .config import Inkling2MiniConfig
from .pool import ContinuationPool
from .weights import GateControllerWeights, Inkling2MiniLayerWeights, Inkling2MiniWeights


class _PreparedPhysicalLayer:
    """Reusable SM87 operators for one physical layer (shared across loop passes)."""

    def __init__(
        self,
        lw: Inkling2MiniLayerWeights,
        cfg: Inkling2MiniConfig,
        ws: PTQ1Workspace,
        moe_b4_m2_imad: int = 100,
    ):
        self.w = lw
        self.cfg = cfg
        self.wq_gate = Q4Linear(lw.wq_gate.qs, lw.wq_gate.scales, lw.wq_gate.out_features, lw.wq_gate.in_features, workspace=ws, use_hmma_prefill=True)
        self.wk_dv = Q4Linear(lw.wk_dv.qs, lw.wk_dv.scales, lw.wk_dv.out_features, lw.wk_dv.in_features, workspace=ws, use_hmma_prefill=True)
        self.wv_dv = Q4Linear(lw.wv_dv.qs, lw.wv_dv.scales, lw.wv_dv.out_features, lw.wv_dv.in_features, workspace=ws, use_hmma_prefill=True)
        self.wo_ud = Q4Linear(lw.wo_ud.qs, lw.wo_ud.scales, lw.wo_ud.out_features, lw.wo_ud.in_features, workspace=ws, use_hmma_prefill=True)
        self.moe = PTQ1MoE(
            lw.w13_weight,
            lw.w2_weight,
            hidden_size=cfg.hidden,
            intermediate_size=cfg.intermediate,
            use_fwht128=(cfg.expert_rotation == "fwht_128"),
            signs_in=lw.fwht128_signs_in,
            signs_down=lw.fwht128_signs_down,
            gate_softcap=cfg.mlp_gate_softcap,
            up_softcap=cfg.mlp_up_softcap,
            decode_w13_mode=7,
            decode_w2_mode=13,
            w13_q26=lw.w13_q26,
            w13_scales=lw.w13_scales,
            w2_q26=lw.w2_q26,
            w2_scales=lw.w2_scales,
            moe_b4_m2_imad=moe_b4_m2_imad,
        )


class PreparedInkling2MiniDecoder:
    """Single-GPU SM87 Inkling-2-Mini text decoder for Helios prefill, decode, verify, and resume."""

    def __init__(
        self,
        weights: Inkling2MiniWeights,
        pool: ContinuationPool,
        *,
        tokens: int,
        rows: int,
        mode: str,
        ptq1_ws: PTQ1Workspace,
        device: torch.device,
        num_decode_splits: int = 8,
        capture_target_layers: tuple[int, ...] = (),
        vision_state=None,
    ):
        self.weights = weights
        self.config = weights.config
        self.pool = pool
        self.tokens = tokens
        self.rows = rows
        self.mode = mode
        self.device = device
        self.num_decode_splits = num_decode_splits
        self.capture_target_layers = tuple(int(i) for i in capture_target_layers)
        self.capture_tap_set = frozenset(self.capture_target_layers)
        self._tap_index = {int(v): idx for idx, v in enumerate(self.capture_target_layers)}
        self.last_auxiliary: torch.Tensor | None = None
        self.vision_state = vision_state

        self.physical_layers = tuple(_PreparedPhysicalLayer(lw, weights.config, ptq1_ws, moe_b4_m2_imad=weights.moe_b4_m2_imad) for lw in weights.layers)
        self.lm_head = Q4Linear(
            weights.unembed.qs,
            weights.unembed.scales,
            weights.unembed.out_features,
            weights.unembed.in_features,
            workspace=ptq1_ws,
            use_hmma_prefill=True,
        )
        self.num_cross_pass_streams = 4 * (self.config.loop.core_end - self.config.loop.core_start)
        self.qk_scale = self.config.head_dim ** -0.5

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project normalized BF16 hidden states to FP32 softcapped logits over valid_vocabulary."""
        h_c = hidden.contiguous()
        M, K = int(h_c.shape[0]), int(h_c.shape[1])
        N = self.lm_head.out_features
        if M <= 16:
            q8 = torch.empty((q8_32_bytes(M, K),), dtype=torch.uint8, device=h_c.device)
            op_quantize_q8_32_q4_bf16(h_c, q8)
            out = torch.empty((M, N), dtype=torch.float32, device=h_c.device)
            op_q4_0_mmvq_softcap_fp32(
                self.lm_head.qs, self.lm_head.scales, q8, out, K, float(self.config.final_logit_softcapping),
            )
            return out
        raw = self.lm_head(h_c)
        out = torch.empty(raw.shape, dtype=torch.float32, device=raw.device)
        op_softcap_fp32(raw, out, self.config.final_logit_softcapping)
        return out

    def _apply_message_gate(
        self,
        hidden_fp32: torch.Tensor,
        ctrl: GateControllerWeights,
        norm_w: torch.Tensor,
        n0: torch.Tensor,
        n1: torch.Tensor,
        probs: torch.Tensor,
        stream_idx: int,
        d_active_m: torch.Tensor | None = None,
    ) -> torch.Tensor:
        T, H = hidden_fp32.shape
        cat = torch.empty((T, 2 * H), dtype=torch.bfloat16, device=hidden_fp32.device)
        op_norm_cat_cross_pass(hidden_fp32, n0, n1, probs, cat, stream_idx, self.num_cross_pass_streams, self.config.rms_norm_eps, d_active_m)
        fg = bf16_linear(bf16_linear(cat, ctrl.down), ctrl.forget_gain)
        del cat
        out = torch.empty((T, H), dtype=torch.bfloat16, device=hidden_fp32.device)
        op_gate_mix_rmsnorm(
            hidden_fp32, n0, n1, probs, fg, norm_w, out,
            stream_idx, self.num_cross_pass_streams, self.config.rms_norm_eps, d_active_m,
        )
        return out

    def _apply_message_gate_3x_global(
        self,
        dests: list[torch.Tensor],
        ctrl,
        input_norms,
        n0: torch.Tensor,
        n1: torch.Tensor,
        probs: torch.Tensor,
        base_s: int,
        d_active_m: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T, H = dests[0].shape
        if T > 8:
            # Prefill (T=512): run sequentially so only one (T, 2*H) BF16 buffer is live in the CUDA graph pool.
            q_in = self._apply_message_gate(dests[0], ctrl.q, input_norms[0], n0, n1, probs, base_s + 0, d_active_m)
            k_in = self._apply_message_gate(dests[1], ctrl.k, input_norms[1], n0, n1, probs, base_s + 1, d_active_m)
            v_in = self._apply_message_gate(dests[2], ctrl.v, input_norms[2], n0, n1, probs, base_s + 2, d_active_m)
            return q_in, k_in, v_in
        eps = self.config.rms_norm_eps
        ns = self.num_cross_pass_streams
        cat_q = torch.empty((T, 2 * H), dtype=torch.bfloat16, device=self.device)
        cat_k = torch.empty((T, 2 * H), dtype=torch.bfloat16, device=self.device)
        cat_v = torch.empty((T, 2 * H), dtype=torch.bfloat16, device=self.device)
        op_norm_cat_cross_pass(dests[0], n0, n1, probs, cat_q, base_s + 0, ns, eps, d_active_m)
        op_norm_cat_cross_pass(dests[1], n0, n1, probs, cat_k, base_s + 1, ns, eps, d_active_m)
        op_norm_cat_cross_pass(dests[2], n0, n1, probs, cat_v, base_s + 2, ns, eps, d_active_m)
        dn_q, dn_k, dn_v = bf16_linear_3x(cat_q, cat_k, cat_v, ctrl.q.down, ctrl.k.down, ctrl.v.down)
        del cat_q, cat_k, cat_v
        fg_q, fg_k, fg_v = bf16_linear_3x(dn_q, dn_k, dn_v, ctrl.q.forget_gain, ctrl.k.forget_gain, ctrl.v.forget_gain)
        del dn_q, dn_k, dn_v
        q_in = torch.empty((T, H), dtype=torch.bfloat16, device=self.device)
        k_in = torch.empty((T, H), dtype=torch.bfloat16, device=self.device)
        v_in = torch.empty((T, H), dtype=torch.bfloat16, device=self.device)
        op_gate_mix_rmsnorm(dests[0], n0, n1, probs, fg_q, input_norms[0], q_in, base_s + 0, ns, eps, d_active_m)
        op_gate_mix_rmsnorm(dests[1], n0, n1, probs, fg_k, input_norms[1], k_in, base_s + 1, ns, eps, d_active_m)
        op_gate_mix_rmsnorm(dests[2], n0, n1, probs, fg_v, input_norms[2], v_in, base_s + 2, ns, eps, d_active_m)
        del fg_q, fg_k, fg_v
        return q_in, k_in, v_in

    def __call__(
        self,
        metadata,
        *,
        return_verify_extras: bool = False,
    ):
        w = self.weights
        cfg = self.config
        m = metadata
        T = self.tokens
        B = self.rows
        H = cfg.hidden
        Hq = cfg.num_heads
        Hkv = cfg.num_kv_heads
        D = cfg.head_dim
        Dr = cfg.d_rel
        eps = cfg.rms_norm_eps
        is_decode = (self.mode == "decode")
        is_verify = (self.mode == "verify")
        is_prefill = (self.mode == "prefill")
        commit_sconv = not is_verify
        # v3.5 Production Winner #1: VERIFY_MODE=7 (v35_k8_bk16_async, gs=2, ls=2) handles w in {1,2,4,8}
        verify_splits = 2

        state_rows_i32 = m.state_rows.to(torch.int32).contiguous()
        starts_i32 = m.starts.to(torch.int32).contiguous()
        lengths_i32 = m.lengths.to(torch.int32).contiguous()
        cu_q_i32 = m.query_start_loc.to(torch.int32).contiguous()
        req_i32 = m.requests.to(torch.int32).contiguous()
        positions_i64 = m.positions.to(torch.int64).contiguous()
        page_table_i32 = m.page_table.to(torch.int32).contiguous()
        # v3.5 Rank 2B: active-row early exit inside static B==1 prefill graph (+0 B VRAM, 0 KV pages lost)
        d_active_m = m.live_counts[:1].to(torch.int32).contiguous() if (is_prefill and B == 1) else None

        # Token embeddings (Q4_0) -> embed_norm -> zero out padding tokens (pos < 0)
        embedded = q4_0_embedding(
            w.embed.qs, w.embed.scales, m.token_ids.to(torch.int32),
            vocab_size=w.embed.out_features, hidden_size=H,
        )
        partial = rmsnorm_bf16(embedded, w.embed_norm, eps)
        del embedded
        if self.vision_state is not None and is_prefill:
            self.vision_state.inject(m, partial)
        partial = torch.where((positions_i64 >= 0)[:, None], partial, 0)

        blocks: tuple[torch.Tensor, ...] = ()
        prelude_blocks: tuple[torch.Tensor, ...] = ()
        prelude_partial: torch.Tensor | None = None
        cross_pass: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        auxiliary = (
            torch.empty((T, len(self.capture_target_layers), H), dtype=torch.bfloat16, device=self.device)
            if self.capture_target_layers
            else None
        )
        sconv_records: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

        partial_o = (
            torch.empty((T, Hq, verify_splits, D), dtype=torch.float32, device=self.device)
            if (is_decode or is_verify)
            else None
        )
        partial_ml = (
            torch.empty((T, Hq, verify_splits, 2), dtype=torch.float32, device=self.device)
            if (is_decode or is_verify)
            else None
        )

        for visit, (phys, pass_idx) in enumerate(cfg.visits):
            if phys == cfg.loop.core_start:
                if pass_idx == 0:
                    prelude_blocks = blocks
                    prelude_partial = partial
                else:
                    s0, s1 = (*blocks[len(prelude_blocks) + 1 :], partial)
                    n0 = torch.empty((T, H), dtype=torch.bfloat16, device=self.device)
                    n1 = torch.empty((T, H), dtype=torch.bfloat16, device=self.device)
                    diff = torch.empty((T, H), dtype=torch.float32, device=self.device)
                    op_cross_pass_prepare(s0, s1, n0, n1, diff, eps)
                    probs = torch.empty((T, self.num_cross_pass_streams), dtype=torch.float32, device=self.device)
                    op_cross_pass_probs(diff, w.cross_pass_queries_t, probs)
                    del diff, s0, s1
                    cross_pass = (n0, n1, probs)
                    del n0, n1, probs
                    blocks = prelude_blocks
                    partial = prelude_partial
            elif phys >= cfg.loop.core_end and cross_pass is not None:
                cross_pass = None
                prelude_blocks = ()
                prelude_partial = None

            tap_idx = self._tap_index.get(visit)
            if tap_idx is not None:
                assert auxiliary is not None
                auxiliary[:, tap_idx].copy_(partial)

            pl = self.physical_layers[phys]
            lw = pl.w
            local = lw.is_local
            use_cp = (pass_idx > 0)

            # 1. Attention input streams (AttnRes + optional cross-pass MessageGate + RMSNorm)
            if not use_cp:
                if lw.attn_query is None:
                    q_in = k_in = v_in = rmsnorm_bf16(partial, lw.input_norms[0], eps)
                else:
                    streams = residual_mix([*blocks, partial], lw.attn_query, norms=list(lw.input_norms), eps=eps, d_active_m=d_active_m)
                    if local:
                        q_in = k_in = v_in = streams[0]
                    else:
                        q_in, k_in, v_in = streams
                    del streams
                shared_qkv = local
            else:
                assert cross_pass is not None and lw.controllers is not None
                n0, n1, probs = cross_pass
                dests = residual_mix([*blocks, partial], lw.attn_query, norms=None, eps=eps, d_active_m=d_active_m)
                base_s = 4 * (phys - cfg.loop.core_start)
                ctrl = lw.controllers
                if local:
                    h0 = dests[0]
                    nw0 = lw.input_norms[0]
                    if T > 8:
                        # Prefill (T=512): free cat_q/k/v sequentially to minimize CUDA graph pool peak VRAM.
                        cat_q = torch.empty((T, 2 * H), dtype=torch.bfloat16, device=self.device)
                        cat_k = torch.empty((T, 2 * H), dtype=torch.bfloat16, device=self.device)
                        cat_v = torch.empty((T, 2 * H), dtype=torch.bfloat16, device=self.device)
                        op_norm_cat_cross_pass_3x(h0, n0, n1, probs, cat_q, cat_k, cat_v, base_s, self.num_cross_pass_streams, eps, d_active_m)
                        fg_q = bf16_linear(bf16_linear(cat_q, ctrl.q.down), ctrl.q.forget_gain)
                        del cat_q
                        fg_k = bf16_linear(bf16_linear(cat_k, ctrl.k.down), ctrl.k.forget_gain)
                        del cat_k
                        fg_v = bf16_linear(bf16_linear(cat_v, ctrl.v.down), ctrl.v.forget_gain)
                        del cat_v
                    else:
                        cat_q = torch.empty((T, 2 * H), dtype=torch.bfloat16, device=self.device)
                        cat_k = torch.empty((T, 2 * H), dtype=torch.bfloat16, device=self.device)
                        cat_v = torch.empty((T, 2 * H), dtype=torch.bfloat16, device=self.device)
                        op_norm_cat_cross_pass_3x(h0, n0, n1, probs, cat_q, cat_k, cat_v, base_s, self.num_cross_pass_streams, eps, d_active_m)
                        dn_q, dn_k, dn_v = bf16_linear_3x(cat_q, cat_k, cat_v, ctrl.q.down, ctrl.k.down, ctrl.v.down)
                        del cat_q, cat_k, cat_v
                        fg_q, fg_k, fg_v = bf16_linear_3x(dn_q, dn_k, dn_v, ctrl.q.forget_gain, ctrl.k.forget_gain, ctrl.v.forget_gain)
                        del dn_q, dn_k, dn_v
                    q_in = torch.empty((T, H), dtype=torch.bfloat16, device=self.device)
                    k_in = torch.empty((T, H), dtype=torch.bfloat16, device=self.device)
                    v_in = torch.empty((T, H), dtype=torch.bfloat16, device=self.device)
                    op_gate_mix_rmsnorm_3x(h0, n0, n1, probs, fg_q, fg_k, fg_v, nw0, q_in, k_in, v_in, base_s, self.num_cross_pass_streams, eps, d_active_m)
                    del h0, fg_q, fg_k, fg_v
                else:
                    q_in, k_in, v_in = self._apply_message_gate_3x_global(
                        dests, ctrl, lw.input_norms, n0, n1, probs, base_s, d_active_m
                    )
                del dests, n0, n1, probs
                shared_qkv = False

            # 2. QKV + Gate + Rel + Sink projections (M>=256 uses v3.5 shape-adaptive BF16 HMMA + active_m)
            q_width = Hq * D
            if shared_qkv and T < 256:
                q8_shared = torch.empty((q8_32_bytes(T, H),), dtype=torch.uint8, device=self.device)
                op_quantize_q8_32_q4_bf16(q_in.contiguous(), q8_shared)
                qg = pl.wq_gate(q_in, pre_q8=q8_shared)
                k_proj = pl.wk_dv(k_in, pre_q8=q8_shared)
                v_proj = pl.wv_dv(v_in, pre_q8=q8_shared)
                del q8_shared
            else:
                qg = pl.wq_gate(q_in, d_active_m=d_active_m)
                k_proj = pl.wk_dv(k_in, d_active_m=d_active_m)
                v_proj = pl.wv_dv(v_in, d_active_m=d_active_m)

            wr_sink_out = bf16_linear(q_in, lw.wr_sink)
            rel_raw = wr_sink_out[:, : Hq * Dr]
            sinks = wr_sink_out[:, Hq * Dr :]

            # 3. Causal k=4 KV short convolutions (static on local, dynamic on global)
            k_hist, v_hist = self.pool.kv_sconv_histories(visit)
            k_conv = torch.empty_like(k_proj)
            v_conv = torch.empty_like(v_proj)
            if local:
                del q_in, k_in, v_in
                op_sconv_static_pair(
                    k_proj, lw.k_sconv_static, k_hist, k_conv,
                    v_proj, lw.v_sconv_static, v_hist, v_conv,
                    state_rows_i32, starts_i32, lengths_i32, cu_q_i32, commit_sconv,
                )
            else:
                assert lw.k_sconv_proj is not None and lw.v_sconv_proj is not None
                k_dw_raw, v_dw_raw = bf16_linear_2x(k_in, v_in, lw.k_sconv_proj, lw.v_sconv_proj)
                k_dw = k_dw_raw.view(T, Hkv, 4)
                v_dw = v_dw_raw.view(T, Hkv, 4)
                del q_in, k_in, v_in
                op_sconv_dynamic(
                    k_proj, lw.k_sconv_static, k_dw, k_hist,
                    state_rows_i32, starts_i32, lengths_i32, cu_q_i32, k_conv, Hkv, D, commit_sconv,
                )
                op_sconv_dynamic(
                    v_proj, lw.v_sconv_static, v_dw, v_hist,
                    state_rows_i32, starts_i32, lengths_i32, cu_q_i32, v_conv, Hkv, D, commit_sconv,
                )
                del k_dw, v_dw
            if commit_sconv:
                del k_proj, v_proj

            # 4. Single-launch fused Q(strided from qg)/Rel clip+logscale & K4_int4 + FP8-V write
            k_cache, ksf_cache, v_cache, ring_len = self.pool.kv_caches(visit)
            q_ready = torch.empty((T, Hq, D), dtype=torch.bfloat16, device=self.device)
            rel_ready = torch.empty((T, Hq, Dr), dtype=torch.bfloat16, device=self.device)
            op_qkv_prep_write_k4v8_fused(
                qg, lw.q_l2_clip,
                rel_raw, lw.rel_l2_clip,
                k_conv.view(T, Hkv, D), v_conv.view(T, Hkv, D),
                q_ready, rel_ready,
                k_cache, ksf_cache, v_cache,
                positions_i64, req_i32, state_rows_i32, page_table_i32,
                ring_len,
                cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                not local, cfg.log_scaling_n_floor, cfg.log_scaling_alpha, eps,
            )
            del rel_raw, k_conv, v_conv

            # 5. Attention (K4_int4 + FP8-V KV + fused RPB + attention sinks)
            window_size = cfg.sliding_window if local else 0
            if is_decode or is_verify:
                assert partial_o is not None and partial_ml is not None
                attn_out = torch.empty((T, Hq, D), dtype=torch.bfloat16, device=self.device)
                op_attn_verify_k4v8(
                    q_ready, rel_ready, lw.rpb_rows, sinks,
                    k_cache, ksf_cache, v_cache,
                    state_rows_i32, starts_i32, lengths_i32, cu_q_i32, page_table_i32,
                    partial_o, partial_ml, attn_out,
                    ring_len, window_size, m.max_query_tokens, verify_splits, self.qk_scale,
                )
            else:
                attn_out = torch.zeros((T, Hq, D), dtype=torch.bfloat16, device=self.device)
                op_attn_prefill_k4v8(
                    q_ready, rel_ready, lw.rpb_rows, sinks,
                    k_cache, ksf_cache, v_cache,
                    state_rows_i32, starts_i32, lengths_i32, cu_q_i32, page_table_i32,
                    attn_out, ring_len, window_size, m.max_query_tokens, self.qk_scale,
                )
            del q_ready, rel_ready, sinks, wr_sink_out

            # 6. Strided sigmoid head gate -> wo_ud (v3.5 BF16 HMMA + active_m for T>=256, fused Q8_32 for T<256)
            if T >= 256:
                gated = torch.empty((T, q_width), dtype=torch.bfloat16, device=self.device)
                op_sigmoid_gate_strided_bf16(attn_out.view(T, q_width), qg, gated, d_active_m)
                del attn_out, qg
                attn_raw = pl.wo_ud(gated, d_active_m=d_active_m)
                del gated
            else:
                q8_wo = torch.empty((q8_32_bytes(T, q_width),), dtype=torch.uint8, device=self.device)
                op_fused_sigmoid_gate_quantize_q8_32(attn_out.view(T, q_width), qg, q8_wo, False)
                del attn_out, qg
                attn_raw = pl.wo_ud(None, pre_q8=q8_wo, num_rows=T)
                del q8_wo
            attn_hist, mlp_hist = self.pool.out_sconv_histories(visit)
            attn = torch.empty_like(attn_raw)
            op_sconv_static(attn_raw, lw.attn_sconv, attn_hist, state_rows_i32, starts_i32, lengths_i32, cu_q_i32, attn, commit_sconv)
            if commit_sconv:
                del attn_raw

            # 7. MLP input (AttnRes + optional cross-pass MessageGate + fused FWHT128+Q8_128)
            is_boundary = (phys % cfg.residual_block) == 0
            mlp_sources = [*blocks, partial, attn] if is_boundary else [*blocks, partial]
            mlp_addend = None if is_boundary else attn
            if not use_cp:
                mlp_in = residual_mix(mlp_sources, lw.mlp_query, norms=[lw.mlp_norm], addend=mlp_addend, eps=eps, d_active_m=d_active_m)[0]
                mlp_q8_in = None
            else:
                assert cross_pass is not None and lw.controllers is not None
                n0, n1, probs = cross_pass
                mlp_dest = residual_mix(mlp_sources, lw.mlp_query, norms=None, addend=mlp_addend, eps=eps, d_active_m=d_active_m)[0]
                base_s = 4 * (phys - cfg.loop.core_start)
                cat_mlp = torch.empty((T, 2 * H), dtype=torch.bfloat16, device=self.device)
                op_norm_cat_cross_pass(mlp_dest, n0, n1, probs, cat_mlp, base_s + 3, self.num_cross_pass_streams, eps, d_active_m)
                fg_mlp = bf16_linear(bf16_linear(cat_mlp, lw.controllers.mlp.down), lw.controllers.mlp.forget_gain)
                del cat_mlp
                mlp_in = torch.empty((T, H), dtype=torch.bfloat16, device=self.device)
                mlp_q8_in = torch.empty((q8_128_moe_bytes(T, H),), dtype=torch.uint8, device=self.device)
                op_fused_gate_mix_rmsnorm_fwht128_q8_128(
                    mlp_dest, n0, n1, probs, fg_mlp, lw.mlp_norm,
                    pl.moe.signs_in, mlp_in, mlp_q8_in,
                    base_s + 3, self.num_cross_pass_streams, eps,
                    T > 8, pl.moe.use_fwht128, d_active_m,
                )
                del mlp_dest, fg_mlp, n0, n1, probs
            del mlp_sources, mlp_addend

            # 8. Fused BF16 Top-8 router -> native packed PTQ1_0 + FWHT-128 MoE -> post-MLP sconv
            # In prefill, inkling2_topk8_router writes -1 for padded rows >= d_active_m[0] directly.
            topk_ids, topk_weights = bf16_router_topk8(
                mlp_in, lw.router_w, lw.router_bias, route_scale=cfg.route_scale, d_active_m=d_active_m
            )
            mlp_raw = pl.moe(
                mlp_in, topk_ids, topk_weights, pre_q8_in=mlp_q8_in, d_active_m=d_active_m
            )
            del mlp_in, mlp_q8_in, topk_ids, topk_weights
            mlp = torch.empty_like(mlp_raw)
            op_sconv_static(mlp_raw, lw.mlp_sconv, mlp_hist, state_rows_i32, starts_i32, lengths_i32, cu_q_i32, mlp, commit_sconv)

            if not commit_sconv:
                sconv_records.append((k_proj, v_proj, attn_raw, mlp_raw))
                del k_proj, v_proj, attn_raw
            del mlp_raw

            # 9. Residual block state update (v3.5 vec8 uint4 + active_m)
            if is_boundary:
                blocks = (*blocks, partial)
                partial = add2_bf16(attn, mlp, d_active_m=d_active_m)
            else:
                partial = add3_bf16(partial, attn, mlp, d_active_m=d_active_m)
            del attn, mlp

        del partial_o, partial_ml
        # Final AttnRes output mix + final RMSNorm -> gather sampled positions -> softcapped FP32 logits
        normalized = residual_mix([*blocks, partial], w.output_query, norms=[w.final_norm], eps=eps, d_active_m=d_active_m)[0]
        del blocks, partial
        final_tap_idx = self._tap_index.get(len(cfg.visits))
        if final_tap_idx is not None:
            assert auxiliary is not None
            auxiliary[:, final_tap_idx].copy_(normalized)
        self.last_auxiliary = auxiliary
        sampled_hidden = normalized[m.sample_indices].contiguous()
        del normalized
        logits = self.project_logits(sampled_hidden)
        if return_verify_extras:
            return sampled_hidden, logits, auxiliary, tuple(sconv_records)
        return sampled_hidden, logits


def commit_sconv_records(
    pool: ContinuationPool,
    records: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...],
    state_rows_i32: torch.Tensor,
    starts_i32: torch.Tensor,
    accepted_counts_i32: torch.Tensor,
    cu_q_i32: torch.Tensor,
) -> None:
    """Commit only accepted tokens [0..accepted_counts-1] into all 48x4 Inkling-2-Mini sconv histories (4 batched launches)."""
    kv_pool = pool.region("kv_sconv")
    out_pool = pool.region("out_sconv")
    op_sconv_commit_batched(torch.stack([r[0] for r in records], dim=0), kv_pool, 0, state_rows_i32, starts_i32, accepted_counts_i32, cu_q_i32)
    op_sconv_commit_batched(torch.stack([r[1] for r in records], dim=0), kv_pool, 1, state_rows_i32, starts_i32, accepted_counts_i32, cu_q_i32)
    op_sconv_commit_batched(torch.stack([r[2] for r in records], dim=0), out_pool, 0, state_rows_i32, starts_i32, accepted_counts_i32, cu_q_i32)
    op_sconv_commit_batched(torch.stack([r[3] for r in records], dim=0), out_pool, 1, state_rows_i32, starts_i32, accepted_counts_i32, cu_q_i32)

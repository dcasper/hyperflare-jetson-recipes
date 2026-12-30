# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pipeline-parallel SM87 Inkling-2-Mini NVFP4 decoder (Loop-Isolated PP=2 & PP=3 over SM87PPBridge)."""

from __future__ import annotations

import torch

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
    op_fused_sigmoid_gate_quantize_q8_32,
    op_gate_mix_rmsnorm,
    op_gate_mix_rmsnorm_3x,
    op_norm_cat_cross_pass,
    op_norm_cat_cross_pass_3x,
    op_qkv_prep_write_k4v8_fused,
    op_sconv_commit_batched,
    op_sconv_dynamic,
    op_sconv_static,
    op_sconv_static_pair,
    op_sigmoid_gate_strided_bf16,
    op_softcap_fp32,
    residual_mix,
    rmsnorm_bf16,
)
from hyperflare_jetson_recipes.components.nvfp4_moe import (
    NVFP4MoE,
    NVFP4Workspace,
    qwen4_hc_pack_fp8,
    qwen4_hc_unpack_fp8,
)
from hyperflare_jetson_recipes.components.pq2_q8_linear import (
    Q4Linear,
    op_q4_0_mmvq_softcap_fp32,
    op_quantize_q8_32_q4_bf16,
    q4_0_embedding,
    q8_32_bytes,
)
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace
from hyperflare_jetson_recipes.components.roce_sm87 import SM87PPBridge
from hyperflare_jetson_recipes.recipes.inkling2_mini.config import Inkling2MiniConfig
from hyperflare_jetson_recipes.recipes.inkling2_mini.weights import GateControllerWeights

from .pool import ShardedContinuationPool
from .weights import Inkling2MiniNVFP4Weights, NVFP4LayerWeights, postlude_rank


class _PreparedNVFP4Layer:
    def __init__(
        self,
        lw: NVFP4LayerWeights,
        cfg: Inkling2MiniConfig,
        q4_ws: PTQ1Workspace,
        nv_ws: NVFP4Workspace,
    ):
        self.w = lw
        self.cfg = cfg
        self.wq_gate = Q4Linear(lw.wq_gate.qs, lw.wq_gate.scales, lw.wq_gate.out_features, lw.wq_gate.in_features, workspace=q4_ws, use_hmma_prefill=True)
        self.wk_dv = Q4Linear(lw.wk_dv.qs, lw.wk_dv.scales, lw.wk_dv.out_features, lw.wk_dv.in_features, workspace=q4_ws, use_hmma_prefill=True)
        self.wv_dv = Q4Linear(lw.wv_dv.qs, lw.wv_dv.scales, lw.wv_dv.out_features, lw.wv_dv.in_features, workspace=q4_ws, use_hmma_prefill=True)
        self.wo_ud = Q4Linear(lw.wo_ud.qs, lw.wo_ud.scales, lw.wo_ud.out_features, lw.wo_ud.in_features, workspace=q4_ws, use_hmma_prefill=True)
        self.moe = NVFP4MoE(
            lw.w13_q, lw.w13_s, lw.w13_outer,
            lw.w2_q, lw.w2_s, lw.w2_outer,
            hidden_size=cfg.hidden,
            intermediate_size=cfg.intermediate,
            gate_softcap=cfg.mlp_gate_softcap,
            up_softcap=cfg.mlp_up_softcap,
            workspace=nv_ws,
            quant_mode=lw.quant_mode,
        )


class PreparedInkling2MiniNVFP4Decoder:
    """Loop-isolated PP=2 / PP=3 Inkling-2-Mini NVFP4 decoder.

    PP=2 (ONLY 2 TCP hops per forward pass!):
      - Rank 0: embed -> layers 0..5 -> Hop 1 [T, 2*H] -> (Rank 1)
      - Rank 1: recv Hop 1 -> layers 6..17 x3 passes -> Hop 2 [T, (2 or 4)*H] -> (Rank 0)
      - Rank 0: recv Hop 2 -> layers 18..23 -> final_norm -> lm_head

    PP=3 (3 TCP hops per forward pass, 100% native NVFP4 across all 24 layers!):
      - Rank 0: embed -> layers 0..5 -> Hop 1 [T, 2*H] -> Rank 1
      - Rank 1: layers 6..17 x3 passes -> Hop 2 [T, (4 or 6)*H] -> Rank 2
      - Rank 2: layers 18..23 -> final_norm -> Hop 3 [T, (1 or 3)*H] -> Rank 0
      - Rank 0: lm_head (+ DSpark taps!)
    """

    def __init__(
        self,
        weights: Inkling2MiniNVFP4Weights,
        pool: ShardedContinuationPool,
        bridge: SM87PPBridge,
        *,
        tokens: int,
        rows: int,
        mode: str,
        q4_ws: PTQ1Workspace,
        nv_ws: NVFP4Workspace,
        device: torch.device,
        capture_target_layers: tuple[int, ...] = (),
    ):
        self.weights = weights
        self.config = weights.config
        self.pool = pool
        self.bridge = bridge
        self.rank = weights.rank
        self.world_size = weights.world_size
        self.tokens = tokens
        self.rows = rows
        self.mode = mode
        self.device = device
        self.capture_target_layers = tuple(int(i) for i in capture_target_layers)
        self._tap_index = {int(v): idx for idx, v in enumerate(self.capture_target_layers)}
        self.last_auxiliary: torch.Tensor | None = None

        self.layer_by_phys: dict[int, _PreparedNVFP4Layer] = {
            lw.index: _PreparedNVFP4Layer(lw, weights.config, q4_ws, nv_ws)
            for lw in weights.layers
        }
        self.lm_head = (
            Q4Linear(
                weights.unembed.qs,
                weights.unembed.scales,
                weights.unembed.out_features,
                weights.unembed.in_features,
                workspace=q4_ws,
                use_hmma_prefill=True,
            )
            if weights.unembed is not None
            else None
        )
        self.num_cross_pass_streams = 4 * (self.config.loop.core_end - self.config.loop.core_start)
        self.qk_scale = self.config.head_dim ** -0.5

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        assert self.lm_head is not None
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

    def _run_layer(
        self,
        visit: int,
        phys: int,
        pass_idx: int,
        blocks: tuple[torch.Tensor, ...],
        partial: torch.Tensor,
        cross_pass,
        *,
        m,
        state_rows_i32,
        starts_i32,
        lengths_i32,
        cu_q_i32,
        req_i32,
        positions_i64,
        page_table_i32,
        d_active_m,
        partial_o,
        partial_ml,
        sconv_records: list,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        cfg = self.config
        T, H = partial.shape[0], cfg.hidden
        Hq, Hkv, D, Dr = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, cfg.d_rel
        eps = cfg.rms_norm_eps
        is_decode_or_verify = (self.mode in ("decode", "verify"))
        commit_sconv = (self.mode != "verify")
        verify_splits = 2

        pl = self.layer_by_phys[phys]
        lw = pl.w
        local = lw.is_local
        use_cp = (pass_idx > 0)

        # 1. Attention input streams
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
                cat_q = torch.empty((T, 2 * H), dtype=torch.bfloat16, device=self.device)
                cat_k = torch.empty((T, 2 * H), dtype=torch.bfloat16, device=self.device)
                cat_v = torch.empty((T, 2 * H), dtype=torch.bfloat16, device=self.device)
                op_norm_cat_cross_pass_3x(h0, n0, n1, probs, cat_q, cat_k, cat_v, base_s, self.num_cross_pass_streams, eps, d_active_m)
                if T > 8:
                    fg_q = bf16_linear(bf16_linear(cat_q, ctrl.q.down), ctrl.q.forget_gain); del cat_q
                    fg_k = bf16_linear(bf16_linear(cat_k, ctrl.k.down), ctrl.k.forget_gain); del cat_k
                    fg_v = bf16_linear(bf16_linear(cat_v, ctrl.v.down), ctrl.v.forget_gain); del cat_v
                else:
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
                    dests, ctrl, lw.input_norms, n0, n1, probs, base_s, d_active_m,
                )
            del dests, n0, n1, probs
            shared_qkv = False

        # 2. QKV + Gate + Rel + Sink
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

        # 3. Causal k=4 KV short convolutions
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
            op_sconv_dynamic(k_proj, lw.k_sconv_static, k_dw, k_hist, state_rows_i32, starts_i32, lengths_i32, cu_q_i32, k_conv, Hkv, D, commit_sconv)
            op_sconv_dynamic(v_proj, lw.v_sconv_static, v_dw, v_hist, state_rows_i32, starts_i32, lengths_i32, cu_q_i32, v_conv, Hkv, D, commit_sconv)
            del k_dw, v_dw
        if commit_sconv:
            del k_proj, v_proj

        # 4. QKV prep + K4V8 KV write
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

        # 5. Attention
        window_size = cfg.sliding_window if local else 0
        if is_decode_or_verify:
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
                attn_out, ring_len, window_size, T, self.qk_scale,
            )
        del q_ready, rel_ready, sinks, wr_sink_out

        # 6. Output projection + sconv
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

        # 7. MLP input (AttnRes + optional cross-pass MessageGate -> BF16 mlp_in)
        is_boundary = (phys % cfg.residual_block) == 0
        mlp_sources = [*blocks, partial, attn] if is_boundary else [*blocks, partial]
        mlp_addend = None if is_boundary else attn
        if not use_cp:
            mlp_in = residual_mix(mlp_sources, lw.mlp_query, norms=[lw.mlp_norm], addend=mlp_addend, eps=eps, d_active_m=d_active_m)[0]
        else:
            assert cross_pass is not None and lw.controllers is not None
            n0, n1, probs = cross_pass
            mlp_dest = residual_mix(mlp_sources, lw.mlp_query, norms=None, addend=mlp_addend, eps=eps, d_active_m=d_active_m)[0]
            base_s = 4 * (phys - cfg.loop.core_start)
            mlp_in = self._apply_message_gate(mlp_dest, lw.controllers.mlp, lw.mlp_norm, n0, n1, probs, base_s + 3, d_active_m)
            del mlp_dest, n0, n1, probs
        del mlp_sources, mlp_addend

        # 8. Router -> Native NVFP4 / Q2_B16 MoE -> post-MLP sconv
        topk_ids, topk_weights = bf16_router_topk8(
            mlp_in, lw.router_w, lw.router_bias, route_scale=cfg.route_scale, d_active_m=d_active_m,
        )
        mlp_raw = pl.moe(mlp_in, topk_ids, topk_weights, d_active_m=d_active_m)
        del mlp_in, topk_ids, topk_weights
        mlp = torch.empty_like(mlp_raw)
        op_sconv_static(mlp_raw, lw.mlp_sconv, mlp_hist, state_rows_i32, starts_i32, lengths_i32, cu_q_i32, mlp, commit_sconv)

        if not commit_sconv:
            sconv_records.append((k_proj, v_proj, attn_raw, mlp_raw))
            del k_proj, v_proj, attn_raw
        del mlp_raw

        # 9. Residual block update
        if is_boundary:
            blocks = (*blocks, partial)
            partial = add2_bf16(attn, mlp, d_active_m=d_active_m)
        else:
            partial = add3_bf16(partial, attn, mlp, d_active_m=d_active_m)
        del attn, mlp
        return blocks, partial

    def __call__(self, metadata, *, return_verify_extras: bool = False):
        w = self.weights
        cfg = self.config
        m = metadata
        T, B, H = self.tokens, self.rows, cfg.hidden
        Hq, D = cfg.num_heads, cfg.head_dim
        eps = cfg.rms_norm_eps
        is_decode_or_verify = (self.mode in ("decode", "verify"))
        is_prefill = (self.mode == "prefill")
        verify_splits = 2
        want_taps = bool(self.capture_target_layers)

        state_rows_i32 = m.state_rows.to(torch.int32).contiguous()
        starts_i32 = m.starts.to(torch.int32).contiguous()
        lengths_i32 = m.lengths.to(torch.int32).contiguous()
        cu_q_i32 = m.query_start_loc.to(torch.int32).contiguous()
        req_i32 = m.requests.to(torch.int32).contiguous()
        positions_i64 = m.positions.to(torch.int64).contiguous()
        page_table_i32 = m.page_table.to(torch.int32).contiguous()
        d_active_m = m.live_counts[:1].to(torch.int32).contiguous() if (is_prefill and B == 1) else None

        partial_o = torch.empty((T, Hq, verify_splits, D), dtype=torch.float32, device=self.device) if is_decode_or_verify else None
        partial_ml = torch.empty((T, Hq, verify_splits, 2), dtype=torch.float32, device=self.device) if is_decode_or_verify else None
        sconv_records: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        auxiliary = (
            torch.empty((T, len(self.capture_target_layers), H), dtype=torch.bfloat16, device=self.device)
            if (want_taps and self.rank == 0)
            else None
        )

        # ---- STAGE 1 + STAGE 2: Prelude + Looped Core ----
        b0_saved: torch.Tensor | None = None
        pre_partial_saved: torch.Tensor | None = None
        hop2_dst = postlude_rank(self.world_size)
        n_hop2_vecs = 2 + (2 if want_taps else 0)
        hop2_send: torch.Tensor | None = None
        hop2_recv: torch.Tensor | None = None
        hop2_recv_ranks = (2, 0) if (self.world_size == 3 and want_taps) else hop2_dst

        def _compute_cross_pass(s0_t: torch.Tensor, s1_t: torch.Tensor):
            assert w.cross_pass_queries_t is not None
            T_cp = s0_t.shape[0]
            n0 = torch.empty((T_cp, H), dtype=torch.bfloat16, device=self.device)
            n1 = torch.empty((T_cp, H), dtype=torch.bfloat16, device=self.device)
            diff = torch.empty((T_cp, H), dtype=torch.float32, device=self.device)
            op_cross_pass_prepare(s0_t, s1_t, n0, n1, diff, eps)
            probs = torch.empty((T_cp, self.num_cross_pass_streams), dtype=torch.float32, device=self.device)
            op_cross_pass_probs(diff, w.cross_pass_queries_t, probs)
            del diff
            return (n0, n1, probs)

        def _fp8_row_bytes(n_vecs: int) -> int:
            return (n_vecs * H + n_vecs * 4 + 15) & ~15

        def _send_recv_vecs(src: int, dst, send_list: list[torch.Tensor] | None, n_vecs: int):
            rb = _fp8_row_bytes(n_vecs)
            is_dst = (self.rank in dst) if isinstance(dst, tuple) else (self.rank == dst)
            send_pkt = qwen4_hc_pack_fp8(torch.stack(send_list, dim=1)) if (self.rank == src and send_list is not None) else None
            recv_pkt = torch.empty((T, rb), dtype=torch.uint8, device=self.device) if is_dst else None
            self.bridge.send_recv(src, dst, send_pkt, recv_pkt, d_active_m=d_active_m, row_bytes=rb)
            del send_pkt
            if not is_dst:
                return None
            assert recv_pkt is not None
            unpacked = qwen4_hc_unpack_fp8(recv_pkt, n_vecs, H)
            del recv_pkt
            return unpacked

        if self.world_size == 2:
            hop1_vecs = None
            if self.rank == 0:
                assert w.embed is not None and w.embed_norm is not None
                embedded = q4_0_embedding(
                    w.embed.qs, w.embed.scales, m.token_ids.to(torch.int32),
                    vocab_size=w.embed.out_features, hidden_size=H,
                )
                partial = rmsnorm_bf16(embedded, w.embed_norm, eps)
                del embedded
                partial = torch.where((positions_i64 >= 0)[:, None], partial, 0)
                blocks: tuple[torch.Tensor, ...] = ()
                for visit in range(0, 6):
                    phys, pass_idx = cfg.visits[visit]
                    tap_idx = self._tap_index.get(visit)
                    if tap_idx is not None and auxiliary is not None:
                        auxiliary[:, tap_idx].copy_(partial)
                    blocks, partial = self._run_layer(
                        visit, phys, pass_idx, blocks, partial, None,
                        m=m, state_rows_i32=state_rows_i32, starts_i32=starts_i32, lengths_i32=lengths_i32,
                        cu_q_i32=cu_q_i32, req_i32=req_i32, positions_i64=positions_i64,
                        page_table_i32=page_table_i32, d_active_m=d_active_m,
                        partial_o=partial_o, partial_ml=partial_ml, sconv_records=sconv_records,
                    )
                assert len(blocks) == 1
                b0_saved = blocks[0]
                pre_partial_saved = partial
                hop1_vecs = [b0_saved, pre_partial_saved]
                del blocks, partial

            hop1_unp = _send_recv_vecs(0, 1, hop1_vecs, 2)
            del hop1_vecs

            hop2_vecs = None
            if self.rank == 1:
                assert hop1_unp is not None
                b0 = hop1_unp[:, 0].contiguous()
                partial = hop1_unp[:, 1].contiguous()
                del hop1_unp
                blocks = (b0,)
                prelude_blocks = blocks
                prelude_partial = partial
                cross_pass = None
                tap_23: torch.Tensor | None = None
                tap_41: torch.Tensor | None = None

                for visit in range(6, 42):
                    phys, pass_idx = cfg.visits[visit]
                    if phys == cfg.loop.core_start and pass_idx > 0:
                        s0, s1 = (*blocks[len(prelude_blocks) + 1 :], partial)
                        cross_pass = _compute_cross_pass(s0, s1)
                        del s0, s1
                        blocks = prelude_blocks
                        partial = prelude_partial
                    if want_taps:
                        if visit == 23:
                            tap_23 = partial.clone()
                        elif visit == 41:
                            tap_41 = partial.clone()
                    blocks, partial = self._run_layer(
                        visit, phys, pass_idx, blocks, partial, cross_pass,
                        m=m, state_rows_i32=state_rows_i32, starts_i32=starts_i32, lengths_i32=lengths_i32,
                        cu_q_i32=cu_q_i32, req_i32=req_i32, positions_i64=positions_i64,
                        page_table_i32=page_table_i32, d_active_m=d_active_m,
                        partial_o=partial_o, partial_ml=partial_ml, sconv_records=sconv_records,
                    )
                assert len(blocks) == 3
                hop2_vecs = [blocks[2], partial]
                if want_taps:
                    assert tap_23 is not None and tap_41 is not None
                    hop2_vecs.extend((tap_23, tap_41))
                del blocks, partial, prelude_blocks, prelude_partial, cross_pass, tap_23, tap_41

            hop2_unp = _send_recv_vecs(1, hop2_recv_ranks, hop2_vecs, n_hop2_vecs)
            del hop2_vecs
            if hop2_unp is not None:
                hop2_recv = hop2_unp.reshape(T, n_hop2_vecs * H)
                del hop2_unp
        elif self.world_size == 3 and is_prefill and B == 1 and T == 1536:
            # ---- PP=3 8/7/9 3-STAGE RING MICRO-CHUNK PIPELINED PREFILL (3 x 512 = 1536 tokens) ----
            # All 3 Jetsons compute & shift simultaneously around 0 -> 1 -> 2 -> 0 across all 3 loop passes!
            M_c = 512
            n_chunks = 3
            r0_core_end = 8
            r1_core_end = 15
            core_len = cfg.loop.core_end - cfg.loop.core_start
            r0_head_cnt = r0_core_end - cfg.loop.core_start
            r1_mid_end = r1_core_end - cfg.loop.core_start

            zero_i32 = torch.zeros((1,), dtype=torch.int32, device=self.device)
            total_live = m.live_counts[:1].to(torch.int32).contiguous()
            lc_list: list[torch.Tensor] = []
            starts_list: list[torch.Tensor] = []
            cu_q_list: list[torch.Tensor] = []
            pos_list: list[torch.Tensor] = []
            req_list: list[torch.Tensor] = []
            for ci in range(n_chunks):
                s0, e0 = ci * M_c, (ci + 1) * M_c
                lc_c = (total_live - s0).clamp(0, M_c).contiguous()
                lc_list.append(lc_c)
                starts_list.append((starts_i32 + s0).contiguous())
                cu_q_list.append(torch.cat((zero_i32, lc_c), dim=0).contiguous())
                pos_list.append(positions_i64[s0:e0].contiguous())
                req_list.append(req_i32[s0:e0].contiguous())

            emb_chunks: list[torch.Tensor] = []
            if self.rank == 0:
                assert w.embed is not None and w.embed_norm is not None
                embedded = q4_0_embedding(
                    w.embed.qs, w.embed.scales, m.token_ids.to(torch.int32),
                    vocab_size=w.embed.out_features, hidden_size=H,
                )
                emb_all = rmsnorm_bf16(embedded, w.embed_norm, eps)
                del embedded
                emb_all = torch.where((positions_i64 >= 0)[:, None], emb_all, 0)
                for ci in range(n_chunks):
                    emb_chunks.append(emb_all[ci * M_c : (ci + 1) * M_c].contiguous())
                del emb_all

            z_vec = torch.zeros((M_c, H), dtype=torch.bfloat16, device=self.device)
            r0_b0: list[torch.Tensor | None] = [None] * n_chunks
            r0_pre: list[torch.Tensor | None] = [None] * n_chunks
            r0_norm: list[torch.Tensor | None] = [None] * n_chunks
            r1_b0: list[torch.Tensor | None] = [None] * n_chunks
            r1_pre: list[torch.Tensor | None] = [None] * n_chunks
            r2_b0: list[torch.Tensor | None] = [None] * n_chunks
            r2_pre: list[torch.Tensor | None] = [None] * n_chunks
            r2_cp: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = [None] * n_chunks
            r2_tap23: list[torch.Tensor | None] = [None] * n_chunks
            in_unp: torch.Tensor | None = None

            total_slots = cfg.loop.num_passes * n_chunks  # 9
            for step in range(total_slots + 2):           # 11 steps (0..10)
                ring_vecs = 4 if step < 4 else 3
                rb = _fp8_row_bytes(ring_vecs)

                slot_run = step - self.rank
                send_pkt: torch.Tensor | None = None
                send_dst = -1
                d_send_m: torch.Tensor | None = None

                if 0 <= slot_run < total_slots:
                    p_idx = slot_run // n_chunks
                    ci = slot_run % n_chunks
                    pass_base = cfg.loop.core_start + p_idx * core_len
                    s0, e0 = ci * M_c, (ci + 1) * M_c
                    lc_c = lc_list[ci]
                    st_c = starts_list[ci]
                    cu_c = cu_q_list[ci]
                    pos_c = pos_list[ci]
                    req_c = req_list[ci]
                    send_list: list[torch.Tensor] = []

                    if self.rank == 0:
                        if p_idx == 0:
                            blocks: tuple[torch.Tensor, ...] = ()
                            partial = emb_chunks[ci]
                            for visit in range(0, 6):
                                phys, pass_i = cfg.visits[visit]
                                tap_idx = self._tap_index.get(visit)
                                if tap_idx is not None and auxiliary is not None:
                                    auxiliary[s0:e0, tap_idx].copy_(partial)
                                blocks, partial = self._run_layer(
                                    visit, phys, pass_i, blocks, partial, None,
                                    m=m, state_rows_i32=state_rows_i32, starts_i32=st_c, lengths_i32=lc_c,
                                    cu_q_i32=cu_c, req_i32=req_c, positions_i64=pos_c,
                                    page_table_i32=page_table_i32, d_active_m=lc_c,
                                    partial_o=None, partial_ml=None, sconv_records=sconv_records,
                                )
                            assert len(blocks) == 1
                            r0_b0[ci] = blocks[0]
                            r0_pre[ci] = partial
                            for k in range(r0_head_cnt):
                                visit = pass_base + k
                                phys, pass_i = cfg.visits[visit]
                                blocks, partial = self._run_layer(
                                    visit, phys, pass_i, blocks, partial, None,
                                    m=m, state_rows_i32=state_rows_i32, starts_i32=st_c, lengths_i32=lc_c,
                                    cu_q_i32=cu_c, req_i32=req_c, positions_i64=pos_c,
                                    page_table_i32=page_table_i32, d_active_m=lc_c,
                                    partial_o=None, partial_ml=None, sconv_records=sconv_records,
                                )
                            send_list = [r0_b0[ci], r0_pre[ci], partial]
                            del blocks, partial
                        else:
                            assert in_unp is not None and r0_b0[ci] is not None and r0_pre[ci] is not None
                            s0_cp = in_unp[:, 0].contiguous()
                            s1_cp = in_unp[:, 1].contiguous()
                            in_unp = None
                            cp_r0 = _compute_cross_pass(s0_cp, s1_cp)
                            blocks = (r0_b0[ci],)
                            partial = r0_pre[ci]
                            for k in range(r0_head_cnt):
                                visit = pass_base + k
                                phys, pass_i = cfg.visits[visit]
                                blocks, partial = self._run_layer(
                                    visit, phys, pass_i, blocks, partial, cp_r0,
                                    m=m, state_rows_i32=state_rows_i32, starts_i32=st_c, lengths_i32=lc_c,
                                    cu_q_i32=cu_c, req_i32=req_c, positions_i64=pos_c,
                                    page_table_i32=page_table_i32, d_active_m=lc_c,
                                    partial_o=None, partial_ml=None, sconv_records=sconv_records,
                                )
                            send_list = [s0_cp, s1_cp, partial]
                            del blocks, partial, cp_r0

                    elif self.rank == 1:
                        assert in_unp is not None
                        if p_idx == 0:
                            r1_b0[ci] = in_unp[:, 0].contiguous()
                            r1_pre[ci] = in_unp[:, 1].contiguous()
                            partial = in_unp[:, 2].contiguous()
                            in_unp = None
                            cp_r1 = None
                        else:
                            s0_cp = in_unp[:, 0].contiguous()
                            s1_cp = in_unp[:, 1].contiguous()
                            partial = in_unp[:, 2].contiguous()
                            in_unp = None
                            cp_r1 = _compute_cross_pass(s0_cp, s1_cp)
                            del s0_cp, s1_cp
                        assert r1_b0[ci] is not None and r1_pre[ci] is not None
                        blocks = (r1_b0[ci], r1_pre[ci])
                        tap23_c: torch.Tensor | None = None
                        for k in range(r0_head_cnt, r1_mid_end):
                            visit = pass_base + k
                            phys, pass_i = cfg.visits[visit]
                            if want_taps and visit == 23:
                                tap23_c = partial.clone()
                            blocks, partial = self._run_layer(
                                visit, phys, pass_i, blocks, partial, cp_r1,
                                m=m, state_rows_i32=state_rows_i32, starts_i32=st_c, lengths_i32=lc_c,
                                cu_q_i32=cu_c, req_i32=req_c, positions_i64=pos_c,
                                page_table_i32=page_table_i32, d_active_m=lc_c,
                                partial_o=None, partial_ml=None, sconv_records=sconv_records,
                            )
                        assert len(blocks) == 3
                        if p_idx == 0:
                            send_list = [r1_b0[ci], r1_pre[ci], blocks[2], partial]
                        elif p_idx == 1 and want_taps:
                            assert tap23_c is not None
                            send_list = [blocks[2], partial, tap23_c]
                        else:
                            send_list = [blocks[2], partial]
                        del blocks, partial, cp_r1, tap23_c

                    else:  # rank == 2
                        assert in_unp is not None
                        if p_idx == 0:
                            r2_b0[ci] = in_unp[:, 0].contiguous()
                            r2_pre[ci] = in_unp[:, 1].contiguous()
                            b2_in = in_unp[:, 2].contiguous()
                            partial = in_unp[:, 3].contiguous()
                            in_unp = None
                            cp_r2 = None
                        else:
                            b2_in = in_unp[:, 0].contiguous()
                            partial = in_unp[:, 1].contiguous()
                            if p_idx == 1 and want_taps:
                                r2_tap23[ci] = in_unp[:, 2].contiguous()
                            in_unp = None
                            cp_r2 = r2_cp[ci]
                        assert r2_b0[ci] is not None and r2_pre[ci] is not None
                        blocks = (r2_b0[ci], r2_pre[ci], b2_in)
                        tap41_c: torch.Tensor | None = None
                        for k in range(r1_mid_end, core_len):
                            visit = pass_base + k
                            phys, pass_i = cfg.visits[visit]
                            if want_taps and visit == 41:
                                tap41_c = partial.clone()
                            blocks, partial = self._run_layer(
                                visit, phys, pass_i, blocks, partial, cp_r2,
                                m=m, state_rows_i32=state_rows_i32, starts_i32=st_c, lengths_i32=lc_c,
                                cu_q_i32=cu_c, req_i32=req_c, positions_i64=pos_c,
                                page_table_i32=page_table_i32, d_active_m=lc_c,
                                partial_o=None, partial_ml=None, sconv_records=sconv_records,
                            )
                        if p_idx < cfg.loop.num_passes - 1:
                            s0_out, s1_out = blocks[2], partial
                            r2_cp[ci] = _compute_cross_pass(s0_out, s1_out)
                            send_list = [s0_out, s1_out]
                        else:
                            assert w.output_query is not None and w.final_norm is not None
                            for visit in range(42, 48):
                                phys, pass_i = cfg.visits[visit]
                                blocks, partial = self._run_layer(
                                    visit, phys, pass_i, blocks, partial, None,
                                    m=m, state_rows_i32=state_rows_i32, starts_i32=st_c, lengths_i32=lc_c,
                                    cu_q_i32=cu_c, req_i32=req_c, positions_i64=pos_c,
                                    page_table_i32=page_table_i32, d_active_m=lc_c,
                                    partial_o=None, partial_ml=None, sconv_records=sconv_records,
                                )
                            norm_c = residual_mix([*blocks, partial], w.output_query, norms=[w.final_norm], eps=eps, d_active_m=lc_c)[0]
                            if want_taps:
                                assert r2_tap23[ci] is not None and tap41_c is not None
                                send_list = [norm_c, r2_tap23[ci], tap41_c]
                            else:
                                send_list = [norm_c]
                            del norm_c
                        del blocks, partial, cp_r2, tap41_c

                    while len(send_list) < ring_vecs:
                        send_list.append(z_vec)
                    send_pkt = qwen4_hc_pack_fp8(torch.stack(send_list, dim=1))
                    send_dst = (self.rank + 1) % 3
                    d_send_m = lc_c
                    del send_list

                src_peer = (self.rank - 1) % 3
                slot_recv = step - src_peer
                recv_pkt: torch.Tensor | None = None
                d_recv_m: torch.Tensor | None = None
                if 0 <= slot_recv < total_slots:
                    ci_recv = slot_recv % n_chunks
                    recv_pkt = torch.empty((M_c, rb), dtype=torch.uint8, device=self.device)
                    d_recv_m = lc_list[ci_recv]
                else:
                    src_peer = -1

                self.bridge.pipeline_shift(
                    send_pkt, send_dst, recv_pkt, src_peer,
                    d_send_m=d_send_m, d_recv_m=d_recv_m, row_bytes=rb,
                )
                del send_pkt
                if recv_pkt is not None:
                    unp = qwen4_hc_unpack_fp8(recv_pkt, ring_vecs, H)
                    del recv_pkt
                    if self.rank == 0 and slot_recv >= (cfg.loop.num_passes - 1) * n_chunks:
                        ci_recv = slot_recv % n_chunks
                        r0_norm[ci_recv] = unp[:, 0].contiguous()
                        if want_taps and auxiliary is not None:
                            s0_r, e0_r = ci_recv * M_c, (ci_recv + 1) * M_c
                            auxiliary[s0_r:e0_r, self._tap_index[23]].copy_(unp[:, 1])
                            auxiliary[s0_r:e0_r, self._tap_index[41]].copy_(unp[:, 2])
                        del unp
                    else:
                        in_unp = unp

            normalized = torch.cat([t for t in r0_norm if t is not None], dim=0) if self.rank == 0 else None
            del emb_chunks, r0_b0, r0_pre, r0_norm, r1_b0, r1_pre, r2_b0, r2_pre, r2_cp, r2_tap23, in_unp, z_vec

        else:
            # PP=3 100% lossless NVFP4 8/7/9 split (decode / verify / <=512 prefill) with 2x FP8 PP hops!
            r0_core_end = 8
            r1_core_end = 15
            hop1_vecs = None
            if self.rank == 0:
                assert w.embed is not None and w.embed_norm is not None
                embedded = q4_0_embedding(
                    w.embed.qs, w.embed.scales, m.token_ids.to(torch.int32),
                    vocab_size=w.embed.out_features, hidden_size=H,
                )
                partial = rmsnorm_bf16(embedded, w.embed_norm, eps)
                del embedded
                partial = torch.where((positions_i64 >= 0)[:, None], partial, 0)
                blocks = ()
                for visit in range(0, 6):
                    phys, pass_idx = cfg.visits[visit]
                    tap_idx = self._tap_index.get(visit)
                    if tap_idx is not None and auxiliary is not None:
                        auxiliary[:, tap_idx].copy_(partial)
                    blocks, partial = self._run_layer(
                        visit, phys, pass_idx, blocks, partial, None,
                        m=m, state_rows_i32=state_rows_i32, starts_i32=starts_i32, lengths_i32=lengths_i32,
                        cu_q_i32=cu_q_i32, req_i32=req_i32, positions_i64=positions_i64,
                        page_table_i32=page_table_i32, d_active_m=d_active_m,
                        partial_o=partial_o, partial_ml=partial_ml, sconv_records=sconv_records,
                    )
                assert len(blocks) == 1
                b0_saved = blocks[0]
                pre_partial_saved = partial
                for visit in range(6, r0_core_end):
                    phys, pass_idx = cfg.visits[visit]
                    blocks, partial = self._run_layer(
                        visit, phys, pass_idx, blocks, partial, None,
                        m=m, state_rows_i32=state_rows_i32, starts_i32=starts_i32, lengths_i32=lengths_i32,
                        cu_q_i32=cu_q_i32, req_i32=req_i32, positions_i64=positions_i64,
                        page_table_i32=page_table_i32, d_active_m=d_active_m,
                        partial_o=partial_o, partial_ml=partial_ml, sconv_records=sconv_records,
                    )
                assert len(blocks) == 2
                hop1_vecs = [b0_saved, pre_partial_saved, partial]
                del blocks, partial

            # HOP 1A: R0 -> (R1, R2) 2x FP8 compressed ([b0, prelude_partial, partial_after_7])
            hop1_unp = _send_recv_vecs(0, (1, 2), hop1_vecs, 3)
            del hop1_vecs

            r1_b0: torch.Tensor | None = None
            r1_pre: torch.Tensor | None = None
            r1_partial: torch.Tensor | None = None
            if self.rank == 2:
                assert hop1_unp is not None
                b0_saved = hop1_unp[:, 0].contiguous()
                pre_partial_saved = hop1_unp[:, 1].contiguous()
                del hop1_unp
            elif self.rank == 1:
                assert hop1_unp is not None
                r1_b0 = hop1_unp[:, 0].contiguous()
                r1_pre = hop1_unp[:, 1].contiguous()
                r1_partial = hop1_unp[:, 2].contiguous()
                del hop1_unp

            cross_pass_r0 = None
            cross_pass_r1 = None
            cross_pass_r2 = None
            tap_23 = None
            tap_41 = None
            r2_b2_final: torch.Tensor | None = None
            r2_part_final: torch.Tensor | None = None

            core_len = cfg.loop.core_end - cfg.loop.core_start
            r0_head_cnt = r0_core_end - cfg.loop.core_start
            r1_mid_end = r1_core_end - cfg.loop.core_start
            for p_idx in range(cfg.loop.num_passes):
                pass_base = cfg.loop.core_start + p_idx * core_len
                if p_idx > 0:
                    h_vecs = None
                    if self.rank == 0:
                        assert b0_saved is not None and pre_partial_saved is not None and cross_pass_r0 is not None
                        blocks = (b0_saved,)
                        partial = pre_partial_saved
                        for k in range(r0_head_cnt):
                            visit = pass_base + k
                            phys, pass_idx = cfg.visits[visit]
                            blocks, partial = self._run_layer(
                                visit, phys, pass_idx, blocks, partial, cross_pass_r0,
                                m=m, state_rows_i32=state_rows_i32, starts_i32=starts_i32, lengths_i32=lengths_i32,
                                cu_q_i32=cu_q_i32, req_i32=req_i32, positions_i64=positions_i64,
                                page_table_i32=page_table_i32, d_active_m=d_active_m,
                                partial_o=partial_o, partial_ml=partial_ml, sconv_records=sconv_records,
                            )
                        h_vecs = [partial]
                        del blocks, partial, cross_pass_r0
                        cross_pass_r0 = None
                    h_unp = _send_recv_vecs(0, 1, h_vecs, 1)
                    del h_vecs
                    if self.rank == 1:
                        assert h_unp is not None
                        r1_partial = h_unp[:, 0].contiguous()
                        del h_unp

                r12_vecs = None
                n_r12 = 3 if (p_idx == 1 and want_taps) else 2
                if self.rank == 1:
                    assert r1_b0 is not None and r1_pre is not None and r1_partial is not None
                    blocks = (r1_b0, r1_pre)
                    partial = r1_partial
                    for k in range(r0_head_cnt, r1_mid_end):
                        visit = pass_base + k
                        phys, pass_idx = cfg.visits[visit]
                        if want_taps and visit == 23:
                            tap_23 = partial.clone()
                        blocks, partial = self._run_layer(
                            visit, phys, pass_idx, blocks, partial, cross_pass_r1,
                            m=m, state_rows_i32=state_rows_i32, starts_i32=starts_i32, lengths_i32=lengths_i32,
                            cu_q_i32=cu_q_i32, req_i32=req_i32, positions_i64=positions_i64,
                            page_table_i32=page_table_i32, d_active_m=d_active_m,
                            partial_o=partial_o, partial_ml=partial_ml, sconv_records=sconv_records,
                        )
                    assert len(blocks) == 3
                    if p_idx == 1 and want_taps:
                        assert tap_23 is not None
                        r12_vecs = [blocks[2], partial, tap_23]
                    else:
                        r12_vecs = [blocks[2], partial]
                    del blocks, partial

                r12_unp = _send_recv_vecs(1, 2, r12_vecs, n_r12)
                del r12_vecs

                cp_vecs = None
                if self.rank == 2:
                    assert r12_unp is not None and b0_saved is not None and pre_partial_saved is not None
                    b2_cur = r12_unp[:, 0].contiguous()
                    partial = r12_unp[:, 1].contiguous()
                    if p_idx == 1 and want_taps:
                        tap_23 = r12_unp[:, 2].contiguous()
                    del r12_unp
                    blocks = (b0_saved, pre_partial_saved, b2_cur)
                    for k in range(r1_mid_end, core_len):
                        visit = pass_base + k
                        phys, pass_idx = cfg.visits[visit]
                        if want_taps and visit == 41:
                            tap_41 = partial.clone()
                        blocks, partial = self._run_layer(
                            visit, phys, pass_idx, blocks, partial, cross_pass_r2,
                            m=m, state_rows_i32=state_rows_i32, starts_i32=starts_i32, lengths_i32=lengths_i32,
                            cu_q_i32=cu_q_i32, req_i32=req_i32, positions_i64=positions_i64,
                            page_table_i32=page_table_i32, d_active_m=d_active_m,
                            partial_o=partial_o, partial_ml=partial_ml, sconv_records=sconv_records,
                        )
                    if p_idx < cfg.loop.num_passes - 1:
                        s0, s1 = blocks[2], partial
                        cross_pass_r2 = _compute_cross_pass(s0, s1)
                        cp_vecs = [s0, s1]
                        del s0, s1
                    else:
                        r2_b2_final = blocks[2]
                        r2_part_final = partial
                    del blocks, partial

                if p_idx < cfg.loop.num_passes - 1:
                    cp_unp = _send_recv_vecs(2, (0, 1), cp_vecs, 2)
                    del cp_vecs
                    if self.rank == 0:
                        assert cp_unp is not None
                        cross_pass_r0 = _compute_cross_pass(cp_unp[:, 0].contiguous(), cp_unp[:, 1].contiguous())
                        del cp_unp
                    elif self.rank == 1:
                        assert cp_unp is not None
                        cross_pass_r1 = _compute_cross_pass(cp_unp[:, 0].contiguous(), cp_unp[:, 1].contiguous())
                        del cp_unp

            # ---- STAGE 3: Postlude directly on Rank 2 (ZERO hop from layer 17 -> 18!) ----
            normalized = None
            if self.rank == 2:
                assert w.output_query is not None and w.final_norm is not None
                assert b0_saved is not None and pre_partial_saved is not None
                assert r2_b2_final is not None and r2_part_final is not None
                blocks = (b0_saved, pre_partial_saved, r2_b2_final)
                partial = r2_part_final
                del b0_saved, pre_partial_saved, r2_b2_final, r2_part_final, cross_pass_r2
                for visit in range(42, 48):
                    phys, pass_idx = cfg.visits[visit]
                    blocks, partial = self._run_layer(
                        visit, phys, pass_idx, blocks, partial, None,
                        m=m, state_rows_i32=state_rows_i32, starts_i32=starts_i32, lengths_i32=lengths_i32,
                        cu_q_i32=cu_q_i32, req_i32=req_i32, positions_i64=positions_i64,
                        page_table_i32=page_table_i32, d_active_m=d_active_m,
                        partial_o=partial_o, partial_ml=partial_ml, sconv_records=sconv_records,
                    )
                normalized = residual_mix([*blocks, partial], w.output_query, norms=[w.final_norm], eps=eps, d_active_m=d_active_m)[0]
                del blocks, partial

            # Final Hop: Rank 2 -> Rank 0 ([normalized] or [normalized, tap_23, tap_41])
            n_hop3 = 3 if want_taps else 1
            hop3_vecs = None
            if self.rank == 2:
                assert normalized is not None
                if want_taps:
                    assert tap_23 is not None and tap_41 is not None
                    hop3_vecs = [normalized, tap_23, tap_41]
                else:
                    hop3_vecs = [normalized]
                normalized = None
                del tap_23, tap_41
            hop3_unp = _send_recv_vecs(2, 0, hop3_vecs, n_hop3)
            del hop3_vecs
            if self.rank == 0:
                assert hop3_unp is not None
                normalized = hop3_unp[:, 0].contiguous()
                if want_taps and auxiliary is not None:
                    auxiliary[:, self._tap_index[23]].copy_(hop3_unp[:, 1])
                    auxiliary[:, self._tap_index[41]].copy_(hop3_unp[:, 2])
                del hop3_unp

        # ---- STAGE 3 (PP=2 ONLY; PP=3 already completed Postlude & Hop 3 above!) ----
        if self.world_size == 2:
            normalized = None
            if self.rank == hop2_dst:
                assert hop2_recv is not None and w.output_query is not None and w.final_norm is not None
                assert b0_saved is not None and pre_partial_saved is not None
                b2 = hop2_recv[:, :H].contiguous()
                partial = hop2_recv[:, H : 2 * H].contiguous()
                if want_taps and auxiliary is not None:
                    auxiliary[:, self._tap_index[23]].copy_(hop2_recv[:, 2 * H : 3 * H])
                    auxiliary[:, self._tap_index[41]].copy_(hop2_recv[:, 3 * H : 4 * H])
                blocks = (b0_saved, pre_partial_saved, b2)
                del b0_saved, pre_partial_saved, hop2_recv

                for visit in range(42, 48):
                    phys, pass_idx = cfg.visits[visit]
                    blocks, partial = self._run_layer(
                        visit, phys, pass_idx, blocks, partial, None,
                        m=m, state_rows_i32=state_rows_i32, starts_i32=starts_i32, lengths_i32=lengths_i32,
                        cu_q_i32=cu_q_i32, req_i32=req_i32, positions_i64=positions_i64,
                        page_table_i32=page_table_i32, d_active_m=d_active_m,
                        partial_o=partial_o, partial_ml=partial_ml, sconv_records=sconv_records,
                    )

                normalized = residual_mix([*blocks, partial], w.output_query, norms=[w.final_norm], eps=eps, d_active_m=d_active_m)[0]
                del blocks, partial

        del partial_o, partial_ml

        if self.rank != 0:
            if return_verify_extras:
                return None, None, None, tuple(sconv_records)
            return None, None

        assert normalized is not None
        final_tap_idx = self._tap_index.get(len(cfg.visits))
        if final_tap_idx is not None and auxiliary is not None:
            auxiliary[:, final_tap_idx].copy_(normalized)
        self.last_auxiliary = auxiliary
        sampled_hidden = normalized[m.sample_indices].contiguous()
        del normalized
        logits = self.project_logits(sampled_hidden)
        if return_verify_extras:
            return sampled_hidden, logits, auxiliary, tuple(sconv_records)
        return sampled_hidden, logits


def commit_sconv_records_sharded(
    pool: ShardedContinuationPool,
    records: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...],
    state_rows_i32: torch.Tensor,
    starts_i32: torch.Tensor,
    accepted_counts_i32: torch.Tensor,
    cu_q_i32: torch.Tensor,
) -> None:
    """Commit accepted tokens into this rank's owned sconv histories (4 batched launches)."""
    if not records:
        return
    kv_pool = pool.region("kv_sconv")
    out_pool = pool.region("out_sconv")
    op_sconv_commit_batched(torch.stack([r[0] for r in records], dim=0), kv_pool, 0, state_rows_i32, starts_i32, accepted_counts_i32, cu_q_i32)
    op_sconv_commit_batched(torch.stack([r[1] for r in records], dim=0), kv_pool, 1, state_rows_i32, starts_i32, accepted_counts_i32, cu_q_i32)
    op_sconv_commit_batched(torch.stack([r[2] for r in records], dim=0), out_pool, 0, state_rows_i32, starts_i32, accepted_counts_i32, cu_q_i32)
    op_sconv_commit_batched(torch.stack([r[3] for r in records], dim=0), out_pool, 1, state_rows_i32, starts_i32, accepted_counts_i32, cu_q_i32)

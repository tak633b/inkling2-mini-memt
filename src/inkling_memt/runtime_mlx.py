"""Apple Silicon MLX runtime for Inkling-2-Mini (3-bit oQ3e, 11.55 GiB active) + MemT persistent memory.

Designed to run natively on a 24 GB Apple Silicon MacBook Air using the bundled standalone
Apache-2.0 `inkling2` MLX engine + `mlx_lm.models.gated_delta.gated_delta_kernel` (zero oMLX.app required).

Usage:
  inkling-memt chat
  inkling-memt smoke --dream
  inkling-memt-server --host 127.0.0.1 --port 8855
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.gated_delta import gated_delta_kernel

from .hub import (
    DEFAULT_BASE_MODEL,
    DEFAULT_MEMT_FILE,
    DEFAULT_MEMT_REPO,
    default_state_path,
    resolve_base_model,
    resolve_memt_weights,
)

GLOBAL_SLOTS: Tuple[str, ...] = (
    "5_p0",
    "11_p0",
    "17_p0",
    "11_p1",
    "17_p1",
    "11_p2",
    "17_p2",
    "23_p0",
)
SOFTCAP = 2.0
EPS = 1e-6


def _l2(x: mx.array) -> mx.array:
    return x * mx.rsqrt((x * x).sum(axis=-1, keepdims=True) + EPS)


class InklingMemTMLXBlock:
    """MLX mirror of PyTorch `InklingMemTMemory` (exact 1-to-1 safetensors compatibility).

    Note on state tensor layout:
      - PyTorch `InklingMemTMemory` stores S as [B, H, dk, dv]
      - MLX `gated_delta_kernel` stores S as    [B, H, dv, dk]
      - Both compute the exact same gated delta rule: S <- exp(logd)*S + u^T (val - u·S)
    """

    def __init__(
        self,
        weights: Dict[str, mx.array],
        qh: int = 24,
        h: int = 8,
        d: int = 128,
        cast_bf16: bool = False,
    ) -> None:
        self.qh, self.h, self.d = qh, h, d
        self.qw, self.kw = qh * d, h * d
        self.w: Dict[str, mx.array] = {}
        for k, v in weights.items():
            if v.ndim == 1:
                self.w[k] = v.astype(mx.float32)
            elif cast_bf16:
                self.w[k] = v.astype(mx.bfloat16)
            else:
                self.w[k] = v

    def _proj(self, x: mx.array, name: str) -> mx.array:
        w = self.w[name]
        return (x.astype(w.dtype) @ w.T).astype(mx.float32)

    def read(self, xq: mx.array, read_state: Optional[mx.array]) -> mx.array:
        B, L, _ = xq.shape
        dt = xq.dtype
        if read_state is None:
            return mx.zeros((B, L, self.qw), dtype=dt)
        qg = self._proj(xq, "read_proj.weight")
        q, g = mx.split(qg, [self.qw], axis=-1)
        qn = _l2(q.reshape(B, L, self.qh, self.d))
        st = read_state.astype(mx.float32)
        if self.qh != self.h:
            st = mx.repeat(st, self.qh // self.h, axis=1)  # [B, qh, dv, dk]
        r = mx.einsum("blhk,bhvk->blhv", qn, st) / math.sqrt(self.d)
        r = r * mx.rsqrt((r * r).mean(axis=-1, keepdims=True) + EPS) * self.w["norm_w"]
        gt = self._proj(g, "g_down.weight")
        gate = (gt * mx.sigmoid(gt)).reshape(B, L, self.qh, self.d)
        out = (r * SOFTCAP * mx.tanh(gate / SOFTCAP)).reshape(B, L, self.qw)
        return out.astype(dt)

    def write_gate_probs(self, xv: mx.array) -> mx.array:
        """Fast Stage-1 neural gate score: per-token mean sigmoid(w) [B, L] with zero delta-rule overhead."""
        vw = self._proj(xv, "val_proj.weight")
        _, w = mx.split(vw, [self.kw], axis=-1)
        return mx.sigmoid(w.mean(axis=-1))

    def write(
        self,
        xk: mx.array,
        xv: mx.array,
        prev_state: Optional[mx.array] = None,
        max_decay: float = 1.0,
        max_head_norm: float = 0.0,
    ) -> mx.array:
        B, L, _ = xk.shape
        h, d, kw = self.h, self.d, self.kw
        shape = (B, L, h, d)

        kbf = self._proj(xk, "key_proj.weight")
        k, b, f = mx.split(kbf, [kw, 2 * kw], axis=-1)
        vw = self._proj(xv, "val_proj.weight")
        v, w = mx.split(vw, [kw], axis=-1)

        logsig_b = -mx.logaddexp(0.0, -b)
        u = _l2(k.reshape(shape)) * mx.exp(0.5 * logsig_b).reshape(shape)
        val = mx.sigmoid(w).reshape(shape) * v.reshape(shape)
        sp = mx.logaddexp(0.0, self._proj(f, "f_down.weight") + self.w["decay_bias"])
        decay = mx.exp(-mx.exp(self.w["decay_scale_log"]).reshape(h, 1) * sp.reshape(shape))
        if max_decay < 1.0:
            decay = mx.minimum(decay, max_decay)

        s0 = mx.zeros((B, h, d, d), dtype=mx.float32) if prev_state is None else prev_state.astype(mx.float32)
        _, new_s = gated_delta_kernel(u, u, val, decay, mx.ones((B, L, h), dtype=mx.float32), s0)
        if max_head_norm > 0.0:
            # Plasticity guard (arXiv:2606.24752): prevent per-head Frobenius saturation across long sessions
            norms = mx.sqrt((new_s * new_s).sum(axis=(-2, -1), keepdims=True) + EPS)
            scale = mx.minimum(1.0, max_head_norm / norms)
            new_s = new_s * scale
        return new_s


class InklingMemTMLXRuntime:
    """Attaches trained MemT sidecar weights onto oMLX's Inkling2Loop MLX model."""

    def __init__(self, model, tokenizer, memt_weights_path: str, cast_bf16: bool = True) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.text_model = model.model  # Inkling2TextModel
        self.blocks: Dict[str, InklingMemTMLXBlock] = {}

        raw_w = mx.load(str(memt_weights_path))
        # Group tensors by slot prefix: e.g. "5_p0.read_proj.weight"
        grouped: Dict[str, Dict[str, mx.array]] = {}
        for k, v in raw_w.items():
            slot, attr = k.split(".", 1)
            grouped.setdefault(slot, {})[attr] = v

        args = self.text_model.args
        qh = args.num_attention_heads
        d = args.head_dim
        for slot in GLOBAL_SLOTS:
            sub = grouped[slot]
            h = int(sub["decay_scale_log"].shape[0])
            self.blocks[slot] = InklingMemTMLXBlock(sub, qh=qh, h=h, d=d, cast_bf16=cast_bf16)

        self._mode: Optional[str] = None  # None | "commit" | "commit_read" | "read" | "probe_wg"
        self._states: Dict[str, mx.array] = {}
        self._new_states: Dict[str, mx.array] = {}
        self._wg_probes: Dict[str, mx.array] = {}
        self._max_decay: float = 1.0
        self._max_head_norm: float = 0.0
        self._install_hooks()

    def _install_hooks(self) -> None:
        """Patch Inkling2TextModel.__call__ cleanly to route the 8 global visits through MemT."""
        from .inkling2 import cache as windows, kernels
        from .inkling2.model import (
            _COMPILED_MAX_TOKENS,
            _keep_fp32_weight,
            _mix_messages,
            _norm,
            _unit_rms,
        )

        tm = self.text_model
        runtime = self

        def _run_global_layer_with_memt(layer, slot_key: str, h, blocks, cache=None, bank=None, tau=None):
            b, length, hidden = h.shape
            kv, conv = cache if cache is not None else (None, None)
            base = windows.CONV if kv is None else 0
            dkv = layer.attn.dkv
            states = []
            for slot, width in ((0, dkv), (1, dkv), (2, hidden), (3, hidden)):
                s = conv[base + slot] if conv is not None else None
                if s is None:
                    s = mx.zeros((b, layer._conv_k - 1, width), dtype=mx.float32)
                states.append(s)
            if tau is None:
                tau = layer.attn.log_tau(kv, length)
            for norm_m in (layer.q_input_norm, layer.k_input_norm, layer.v_input_norm, layer.mlp_norm):
                _keep_fp32_weight(norm_m)

            messages = layer.loop_message(*bank) if bank is not None else None
            # Exact mirror of Inkling2Layer._pre for non-sliding Global Attention
            dtype = h.dtype
            h_n = _unit_rms(h.astype(mx.float32))
            mixed = layer.attn_input(blocks, h_n)
            xq, xk, xv = mixed[:, :, 0], mixed[:, :, 1], mixed[:, :, 2]
            if messages is not None:
                xq, xk, xv = _mix_messages(
                    mx.stack([xq, xk, xv]),
                    messages[:, :, :3].transpose(2, 0, 1, 3),
                    layer.loop_down[:3],
                    layer.loop_gain_forget[:3],
                )
            xq = _norm(layer.q_input_norm, xq).astype(dtype)
            xk = _norm(layer.k_input_norm, xk).astype(dtype)
            xv = _norm(layer.v_input_norm, xv).astype(dtype)

            # MemT commit, sleep-commit (commit_read), or read on exact (xq, xk, xv)!
            mem_out = None
            if runtime._mode == "commit":
                prev_s = runtime._states.get(slot_key)
                runtime._new_states[slot_key] = runtime.blocks[slot_key].write(
                    xk,
                    xv,
                    prev_state=prev_s,
                    max_decay=runtime._max_decay,
                    max_head_norm=runtime._max_head_norm,
                )
            elif runtime._mode == "commit_read":
                prev_s = runtime._states.get(slot_key)
                if prev_s is not None:
                    mem_out = runtime.blocks[slot_key].read(xq, prev_s)
                runtime._new_states[slot_key] = runtime.blocks[slot_key].write(
                    xk,
                    xv,
                    prev_state=prev_s,
                    max_decay=runtime._max_decay,
                    max_head_norm=runtime._max_head_norm,
                )
            elif runtime._mode == "probe_wg":
                runtime._wg_probes[slot_key] = runtime.blocks[slot_key].write_gate_probs(xv)
            elif runtime._mode == "read":
                st = runtime._states.get(slot_key)
                if st is not None:
                    mem_out = runtime.blocks[slot_key].read(xq, st)

            q, k, v, rel, gate, sink, ks, vs = layer.attn.project(xq, xk, xv, states[0], states[1], tau)
            out = layer.attn.attend(q, k, v, rel, sink, kv, conv)
            if layer.is_boundary:
                blocks.append(h_n)

            # Exact mirror of Inkling2Attention.output + MemT readout right before o_proj!
            out_flat = out.transpose(0, 2, 1, 3).reshape(b, length, -1)
            gated = (out_flat.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(gate.dtype)
            if mem_out is not None:
                gated = gated + mem_out.astype(gated.dtype)
            a = layer.attn.o_proj(gated)

            # Exact mirror of Inkling2Layer._post remainder
            residual, s2 = kernels.short_conv(
                a,
                layer.attn_conv,
                states[2],
                layer._conv_scale,
                residual=None if layer.is_boundary else h,
                out_dtype=mx.float32,
            )
            y = layer.mlp_input(blocks, _unit_rms(residual))[:, :, 0]
            if messages is not None:
                y = _mix_messages(
                    y[None],
                    messages[None, :, :, 3],
                    layer.loop_down[3:],
                    layer.loop_gain_forget[3:],
                ).squeeze(0)
            m = layer.mlp(_norm(layer.mlp_norm, y).astype(h.dtype))
            h, s3 = kernels.short_conv(
                m, layer.mlp_conv, states[3], layer._conv_scale, residual=residual, dtype=h.dtype
            )
            if conv is not None:
                keep = layer._conv_k - 1
                for slot, window in enumerate((ks, vs, s2, s3)):
                    conv[base + slot] = window[:, -keep:] * 1.0
            return h

        def _patched_call(inputs, cache=None, input_embeddings=None, capture=None):
            if input_embeddings is not None:
                h = input_embeddings
            else:
                h = tm.embed_norm(tm.embed(inputs))
            visits = [None] * tm.num_visits if cache is None else tm.visit_caches(cache)
            blocks = []
            prelude = bank = tau = None
            for visit, ((idx, loop_pass), c) in enumerate(zip(tm._schedule, visits)):
                layer = tm.layers[idx]
                if idx == tm._core_start and prelude is None:
                    prelude = (h, list(blocks))
                elif idx == tm._core_start:
                    bank = (blocks[len(prelude[1]) + 1 :], _unit_rms(h.astype(mx.float32)))
                    h, blocks = prelude[0], list(prelude[1])
                if capture is not None and visit in capture:
                    capture[visit] = h
                if not layer.sliding and tau is None:
                    tau = layer.attn.log_tau(c[0] if c is not None else None, h.shape[1])
                slot_key = f"{idx}_p{loop_pass}"
                if not layer.sliding and runtime._mode is not None and slot_key in runtime.blocks:
                    h = _run_global_layer_with_memt(
                        layer,
                        slot_key,
                        h,
                        blocks,
                        cache=c,
                        bank=bank if loop_pass else None,
                        tau=tau,
                    )
                else:
                    h = layer(
                        h,
                        blocks,
                        cache=c,
                        bank=bank if loop_pass else None,
                        tau=None if layer.sliding else tau,
                    )
            x = tm.final_input(blocks, _unit_rms(h.astype(mx.float32)))[:, :, 0]
            _keep_fp32_weight(tm.norm)
            out = _norm(tm.norm, x).astype(h.dtype)
            if capture is not None and tm.num_visits in capture:
                capture[tm.num_visits] = out
            return out

        orig_cls = tm.__class__

        class _MemTInkling2TextModel(orig_cls):
            def __call__(self_tm, inputs, cache=None, input_embeddings=None, capture=None):
                return _patched_call(inputs, cache=cache, input_embeddings=input_embeddings, capture=capture)

        tm.__class__ = _MemTInkling2TextModel

    def render(self, msgs: List[dict], add_gen: bool = False) -> mx.array:
        txt = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False, reasoning_effort="none"
        )
        if add_gen:
            txt += "<|message_model|><|content_text|>"
        ids = self.tokenizer.encode(txt, add_special_tokens=False)
        return mx.array([ids], dtype=mx.int32)

    def commit_text(
        self,
        history_text: str,
        prev_states: Optional[Dict[str, mx.array]] = None,
        sleep_passes: int = 1,
        max_decay: float = 1.0,
        max_head_norm: float = 0.0,
    ) -> Dict[str, mx.array]:
        """Commit history_text into MemT states.

        When `sleep_passes > 1` (arXiv:2605.26099 Offline Recurrence / Sleep),
        pass 0 writes from prev_states without reading, and passes 1..K-1 read
        the intermediate memory state while refining it with the gated delta rule.
        """
        msgs = [
            {"role": "user", "content": f"以下の情報を覚えてください。\n{history_text}"},
            {"role": "assistant", "content": "承知しました。"},
        ]
        ids = self.render(msgs, add_gen=False)
        cur_states = dict(prev_states) if prev_states else {}
        self._max_decay = max_decay
        self._max_head_norm = max_head_norm
        try:
            for p in range(max(1, sleep_passes)):
                self._mode = "commit" if p == 0 else "commit_read"
                self._states = cur_states
                self._new_states = {}
                _ = self.model(ids)
                mx.eval(*self._new_states.values())
                cur_states = dict(self._new_states)
            return cur_states
        finally:
            self._mode = None
            self._max_decay = 1.0
            self._max_head_norm = 0.0

    def sleep_consolidate(
        self,
        facts: List[str],
        dialogue: Optional[List[Tuple[str, str]]] = None,
        sleep_passes: int = 2,
        max_head_norm: float = 64.0,
    ) -> Tuple[Dict[str, mx.array], str]:
        """Offline Sleep/Dreaming consolidation (arXiv:2606.03979 + arXiv:2605.26099 + arXiv:2606.24752).

        1. Uses Inkling-2-Mini to extract & organize ALL user facts from both accumulated notes AND
           the active session dialogue into crisp, overwrite-resolved 1-line bullets.
        2. Performs a Soft Reset (prev_states=None) to clear long-horizon spectral saturation.
        3. Re-commits the consolidated sheet with multi-pass Sleep Commit.
        """
        sections: List[str] = []
        raw_notes = "\n".join(f"- {f}" for f in facts if f.strip())
        if raw_notes:
            sections.append(f"【既存の記憶メモ】\n{raw_notes}")
        if dialogue:
            conv_lines = [f"{role}: {txt}" for role, txt in dialogue if txt.strip()]
            if conv_lines:
                sections.append("【直近の会話ログ】\n" + "\n".join(conv_lines))
        source_text = "\n\n".join(sections)
        if not source_text:
            return {}, ""
        prompt = (
            "以下の既存メモと会話ログから、覚えておくべき最新の事実（ユーザーの名前・呼び方・好み・予定・"
            "プロジェクト名・環境構成など）だけを簡潔な箇条書きに統合・整理してください。"
            "上書きされた古い情報や単なる挨拶・コマンド実行ログは省き、各項目を主語と値が明確になるように"
            "「- 項目：値」の形式で1行ずつ書いてください。余計な説明は書かないでください。\n\n"
            f"{source_text}"
        )
        consolidated, _ = self.generate_with_memory(prompt, states={}, max_new_tokens=320)
        if not consolidated:
            consolidated = raw_notes
        fresh_states = self.commit_text(
            consolidated,
            prev_states=None,
            sleep_passes=sleep_passes,
            max_head_norm=max_head_norm,
        )
        return fresh_states, consolidated

    def reflect_on_friction(
        self,
        friction_events: List[str],
        existing_lessons: Optional[List[str]] = None,
        dialogue: Optional[List[Tuple[str, str]]] = None,
        max_lessons: int = 8,
    ) -> List[str]:
        """Self-reflective Sleep critique (Phase 4): distills abstract behavioral lessons from
        online struggles/friction WITHOUT needing ground-truth answers.
        """
        existing = [ln.lstrip("-・ ").strip() for ln in (existing_lessons or []) if ln.strip()]
        frictions = [f.strip() for f in friction_events if f.strip()]
        sections: List[str] = []
        if existing:
            sections.append("【これまでの教訓（既存）】\n" + "\n".join(f"- {ln}" for ln in existing))
        if frictions:
            sections.append("【直近のつまずき・失敗・指摘ログ】\n" + "\n".join(f"- {f}" for f in frictions[-12:]))
        if dialogue and not frictions:
            conv_lines = [f"{role}: {txt}" for role, txt in dialogue[-12:] if txt.strip()]
            if conv_lines:
                sections.append("【直近の会話ログ】\n" + "\n".join(conv_lines))
        if not sections:
            return existing
        source_text = "\n\n".join(sections)
        prompt = (
            "あなたは過去の経験を睡眠中に振り返って成長するAIです。\n"
            "以下の既存教訓と直近のつまずき・失敗ログから、「何がうまくいかなかったか → 次からはどう振る舞うべきか」を"
            "抽象化し、別のセッション・別タスクでも活かせる行動方針・教訓だけを簡潔な箇条書きに統合してください。\n"
            "ルール：\n"
            "- 各行は必ず「- 教訓（領域）：具体的な行動方針」の形式で1行にする\n"
            "- 重複や古い教訓は最新の教訓に上書き統合し、全体で最大"
            f"{max_lessons}行以内に収める\n"
            "- 一時的なファイル名やエラー全文は捨て、汎用的な知恵だけ残す\n"
            "- 残すべき教訓が1つも無い場合のみ `NONE` の4文字だけを出力する\n\n"
            f"{source_text}"
        )
        out, _ = self.generate_with_memory(prompt, states={}, max_new_tokens=280)
        cleaned = out.strip()
        if not cleaned or cleaned.upper().strip("` ") == "NONE":
            return [] if not existing else existing
        lessons: List[str] = []
        for ln in cleaned.splitlines():
            s = ln.lstrip("-・* ").strip()
            if not s or s.upper() == "NONE":
                continue
            lessons.append(s)
        return lessons[:max_lessons]

    def reflective_sleep_consolidate(
        self,
        facts: List[str],
        lessons: Optional[List[str]] = None,
        friction_events: Optional[List[str]] = None,
        dialogue: Optional[List[Tuple[str, str]]] = None,
        sleep_passes: int = 2,
        max_head_norm: float = 64.0,
    ) -> Tuple[Dict[str, mx.array], List[str], List[str], str]:
        """Dual-Channel Reflective Sleep Consolidation (Phase 4):

        Channel 1 (Episodic):   Deduplicates & reconciles user facts ('- 項目：値').
        Channel 2 (Reflective): Self-critiques friction/failures into abstract behavioral lessons ('- 教訓：〜').
        Joint Soft Reset:       Rebuilds the 12.58 MB MemT state cleanly with 2-pass Sleep Commit
                                so raw failure logs can be discarded while distilled wisdom persists.
        """
        # Channel 1: Episodic facts
        fact_lines: List[str] = []
        fact_sections: List[str] = []
        raw_notes = "\n".join(f"- {f}" for f in facts if f.strip())
        if raw_notes:
            fact_sections.append(f"【既存の記憶メモ】\n{raw_notes}")
        if dialogue:
            conv_lines = [f"{role}: {txt}" for role, txt in dialogue if txt.strip()]
            if conv_lines:
                fact_sections.append("【直近の会話ログ】\n" + "\n".join(conv_lines))
        if fact_sections:
            fact_prompt = (
                "以下の既存メモと会話ログから、覚えておくべき最新の事実（ユーザーの名前・呼び方・好み・予定・"
                "プロジェクト名・環境構成など）だけを簡潔な箇条書きに統合・整理してください。"
                "上書きされた古い情報や単なる挨拶・コマンド実行ログは省き、各項目を主語と値が明確になるように"
                "「- 項目：値」の形式で1行ずつ書いてください。残すべき事実が無ければ `NONE` だけ出力してください。\n\n"
                + "\n\n".join(fact_sections)
            )
            cons_facts, _ = self.generate_with_memory(fact_prompt, states={}, max_new_tokens=280)
            cf = cons_facts.strip()
            if cf and cf.upper().strip("` ") != "NONE":
                fact_lines = [ln.lstrip("-・* ").strip() for ln in cf.splitlines() if ln.strip() and ln.strip().upper() != "NONE"]
            elif raw_notes and not cf:
                fact_lines = [f.strip() for f in facts if f.strip()]

        # Channel 2: Reflective behavioral lessons (self-critique on friction / session)
        lesson_lines = list(lessons or [])
        if friction_events or dialogue or lesson_lines:
            lesson_lines = self.reflect_on_friction(
                friction_events=friction_events or [],
                existing_lessons=lesson_lines,
                dialogue=dialogue,
            )

        # Joint Soft Reset + 2-pass Sleep Commit into 12.58 MB MemT state
        joint_blocks: List[str] = []
        if fact_lines:
            joint_blocks.append("\n".join(f"- {f}" for f in fact_lines))
        if lesson_lines:
            joint_blocks.append("\n".join(f"- {l}" for l in lesson_lines))
        joint_text = "\n".join(joint_blocks).strip()
        if not joint_text:
            return {}, [], [], ""

        fresh_states = self.commit_text(
            joint_text,
            prev_states=None,
            sleep_passes=sleep_passes,
            max_head_norm=max_head_norm,
        )
        return fresh_states, fact_lines, lesson_lines, joint_text

    def score_write_gate(self, text: str) -> Tuple[float, float]:
        """Stage-1 pure MemT neural gate probe (arXiv:2604.06169): returns (wg_max, wg_mean) over text tokens."""
        t = text.strip()
        if not t:
            return 0.0, 0.0
        msgs = [
            {"role": "user", "content": f"以下の情報を覚えてください。\n{t}"},
            {"role": "assistant", "content": "承知しました。"},
        ]
        raw_txt = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False, reasoning_effort="none"
        )
        pos = raw_txt.find(t)
        pre_len = len(self.tokenizer.encode(raw_txt[:pos], add_special_tokens=False)) if pos >= 0 else 0
        txt_len = max(1, len(self.tokenizer.encode(t, add_special_tokens=False)))
        ids = mx.array([self.tokenizer.encode(raw_txt, add_special_tokens=False)], dtype=mx.int32)

        self._mode = "probe_wg"
        self._wg_probes = {}
        try:
            _ = self.model(ids)
            mx.eval(*self._wg_probes.values())
            mat = mx.stack([self._wg_probes[s][0] for s in GLOBAL_SLOTS], axis=0)
            sl = mat[:, pre_len : pre_len + txt_len]
            if sl.shape[1] == 0:
                sl = mat
            per_tok = sl.mean(axis=0)
            return float(mx.max(per_tok).item()), float(mx.mean(per_tok).item())
        finally:
            self._mode = None
            self._wg_probes = {}

    def extract_fact_for_memory(self, user_text: str, assistant_text: str = "") -> str:
        """Stage-2 background extractor: distills persistent user facts into '- 項目：値' or returns '' if none."""
        prompt = (
            "以下のユーザー発言の中に、今後の別セッションでも覚えておくべき新しい事実"
            "（ユーザーの名前・呼び方・好み・趣味・ペット・予定・プロジェクト名・技術環境・開発ルール・設定変更など）"
            "が含まれていれば、その事実だけを「- 項目：値」の形式で簡潔に1〜3行で抽出してください。\n"
            "単なる挨拶、雑談、一般的な知識質問、記憶の確認質問、一時的な作業依頼だけで覚えるべき新しい事実が無い場合は、"
            "必ず `NONE` の4文字だけを出力してください。\n\n"
            f"ユーザー発言: {user_text.strip()}"
        )
        out, _ = self.generate_with_memory(prompt, states={}, max_new_tokens=96)
        cleaned = out.strip()
        if not cleaned or cleaned.upper().startswith("NONE") or "NONE" == cleaned.upper().strip("` "):
            return ""
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip() and not ln.strip().upper().startswith("NONE")]
        return "\n".join(lines)

    def generate_with_memory(
        self,
        question: str,
        states: Dict[str, mx.array],
        max_new_tokens: int = 64,
    ) -> Tuple[str, float]:
        from mlx_lm.models.cache import make_prompt_cache

        ids = self.render([{"role": "user", "content": question}], add_gen=True)
        stop_ids = {200006, 200010}
        for sp in ("<|end_message|>", "<|content_model_end_sampling|>"):
            tid = self.tokenizer.convert_tokens_to_ids(sp)
            if isinstance(tid, int) and tid >= 0:
                stop_ids.add(tid)

        cache = make_prompt_cache(self.model)
        self._mode = "read" if states else None
        self._states = states
        out_tokens: List[int] = []
        try:
            logits = self.model(ids, cache=cache)
            next_arr = mx.argmax(logits[0, -1])
            mx.eval(next_arr, *[c.state for c in cache])
            next_tok = int(next_arr.item())
            t_gen0 = time.perf_counter()
            for _ in range(max_new_tokens):
                if next_tok in stop_ids:
                    break
                out_tokens.append(next_tok)
                logits = self.model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
                next_arr = mx.argmax(logits[0, -1])
                mx.eval(next_arr, *[c.state for c in cache])
                next_tok = int(next_arr.item())
            dt = max(1e-6, time.perf_counter() - t_gen0)
            tps = len(out_tokens) / dt
        finally:
            self._mode = None
        text = self.tokenizer.decode(out_tokens, skip_special_tokens=True).strip()
        return text, tps


def save_state(states: Dict[str, mx.array], path: str) -> None:
    mx.save_safetensors(str(path), {k: v.astype(mx.float32) for k, v in states.items()})


def load_state(path: str) -> Dict[str, mx.array]:
    return {k: v.astype(mx.float32) for k, v in mx.load(str(path)).items()}


def load_inkling_mlx(model_path: str, text_only: bool = True, cache_limit_mb: int = 512):
    from .inkling2 import apply_inkling2_patch
    from .inkling2 import model as imod
    from mlx_lm import load

    ok = apply_inkling2_patch()
    if not ok:
        raise RuntimeError("Failed to register standalone inkling2 MLX model!")
    # Avoid >60s 48-visit mx.compile tracing stall on 24 GB Apple Silicon unified memory
    imod._COMPILED_MAX_TOKENS = 0
    if cache_limit_mb > 0:
        mx.set_cache_limit(cache_limit_mb * 1024 * 1024)
    resolved = resolve_base_model(model_path)
    model, tok = load(resolved)
    if text_only and hasattr(model, "vision_tower"):
        delattr(model, "vision_tower")
        mx.clear_cache()
    return model, tok


def main() -> None:
    parser = argparse.ArgumentParser(description="Inkling-2-Mini 3-bit MLX + MemT persistent memory CLI")
    parser.add_argument("cmd", nargs="?", default="chat", choices=["chat", "eval", "smoke"])
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL, help="HF repo ID or local path to 3-bit Inkling-2-Mini MLX")
    parser.add_argument(
        "--memt",
        default=f"{DEFAULT_MEMT_REPO}:{DEFAULT_MEMT_FILE}",
        help="Local .safetensors path or HF 'repo:file' for MemT sidecar weights",
    )
    parser.add_argument(
        "--state",
        default=str(default_state_path()),
        help="Persistent 12.58 MB memory state .safetensors path",
    )
    parser.add_argument("--data", default="", help="JSONL eval dataset (for eval mode)")
    parser.add_argument("--sleep-passes", type=int, default=2, help="Offline recurrence commit passes (arXiv:2605.26099)")
    parser.add_argument("--max-head-norm", type=float, default=64.0, help="Per-head Frobenius norm cap (0=off)")
    parser.add_argument("--dream", action="store_true", help="Run Dreaming /sleep consolidation during smoke test")
    args = parser.parse_args()

    t0 = time.perf_counter()
    memt_path = resolve_memt_weights(args.memt)
    print(f"[MLX] Loading {args.model} + {Path(memt_path).name}...", flush=True)
    model, tok = load_inkling_mlx(args.model)
    rt = InklingMemTMLXRuntime(model, tok, memt_path)
    print(f"[MLX] Ready in {time.perf_counter() - t0:.1f}s (active mem={mx.get_active_memory()/2**30:.2f} GiB)", flush=True)

    if args.cmd == "smoke":
        facts = [
            "私の飼い猫の名前はミカンです。",
            "新しいプロジェクトのコードネームは「シロクマ計画」です。",
            "来週の定例会議は「青葉会議室」に変更されました（以前は桜会議室でした）。",
        ]
        if args.dream:
            print("\n[SLEEP DREAMING] Consolidating facts...")
            st, consolidated = rt.sleep_consolidate(facts, sleep_passes=max(2, args.sleep_passes), max_head_norm=64.0)
            print(f"[CONSOLIDATED]\n{consolidated}")
        else:
            fact = "".join(facts)
            print(f"\n[COMMIT passes={args.sleep_passes}] {fact}")
            st = rt.commit_text(fact, sleep_passes=args.sleep_passes, max_head_norm=args.max_head_norm)
        if args.state:
            save_state(st, args.state)
            print(f"[STATE SAVED] {args.state} ({Path(args.state).stat().st_size / 1e6:.2f} MB)")
            st = load_state(args.state)
            print("[STATE RELOADED] Fresh state loaded from disk!")
        for q in (
            "私の飼い猫の名前は何ですか？名前だけ答えてください。",
            "新しいプロジェクトのコードネームは何ですか？名称だけ答えてください。",
            "来週の定例会議の会議室はどこですか？部屋名だけ答えてください。",
        ):
            ans, tps = rt.generate_with_memory(q, st, max_new_tokens=32)
            print(f"  Q: {q}\n  A: {ans}  ({tps:.1f} tok/s)")
    elif args.cmd == "eval":
        from .data import load_jsonl, score_prediction

        eps = load_jsonl(Path(args.data))
        hits = 0
        by_cat: Dict[str, List[int]] = {}
        speeds = []
        for idx, ep in enumerate(eps, 1):
            by_cat.setdefault(ep.category, [0, 0])
            by_cat[ep.category][1] += 1
            st = rt.commit_text(
                ep.history_text,
                sleep_passes=args.sleep_passes,
                max_head_norm=args.max_head_norm,
            )
            pred, tps = rt.generate_with_memory(ep.question, st, max_new_tokens=24)
            ok = score_prediction(ep, pred)
            hits += int(ok)
            by_cat[ep.category][0] += int(ok)
            speeds.append(tps)
            print(
                f"  [{idx:02d}/{len(eps):02d}] {ep.category:9s} {'OK' if ok else 'NG'} "
                f"({tps:4.1f} tok/s) pred={pred[:40]!r} gold={ep.answer!r}",
                flush=True,
            )
            mx.clear_cache()
        print(
            f"\n[MLX EVAL passes={args.sleep_passes}] {hits}/{len(eps)} ({hits/len(eps):.1%}) "
            f"| avg {sum(speeds)/len(speeds):.1f} tok/s"
        )
        for k, v in by_cat.items():
            print(f"  {k:10s}: {v[0]}/{v[1]} ({v[0]/v[1]:.1%})")
        print(f"  Peak Metal memory: {mx.get_peak_memory()/2**30:.2f} GiB")
    elif args.cmd == "chat":
        st = load_state(args.state) if (args.state and Path(args.state).exists()) else {}
        notes_path = Path(str(args.state) + ".notes.json") if args.state else None
        notes: List[str] = (
            json.loads(notes_path.read_text(encoding="utf-8"))
            if (notes_path and notes_path.exists())
            else []
        )
        print(
            "Commands: /remember <fact> | /sleep (consolidate+soft-reset) | /reset | /exit  "
            "(state persists automatically if --state is set)"
        )
        while True:
            try:
                line = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line or line == "/exit":
                break
            if line == "/reset":
                st = {}
                notes = []
                if args.state and Path(args.state).exists():
                    Path(args.state).unlink()
                if notes_path and notes_path.exists():
                    notes_path.unlink()
                print("Memory cleared.")
                continue
            if line == "/sleep":
                if not notes:
                    print("No accumulated notes to consolidate.")
                    continue
                print(f"[SLEEP] Consolidating {len(notes)} notes with {max(2, args.sleep_passes)} passes...")
                st, consolidated = rt.sleep_consolidate(
                    notes,
                    sleep_passes=max(2, args.sleep_passes),
                    max_head_norm=args.max_head_norm or 64.0,
                )
                notes = [ln.lstrip("-・ ").strip() for ln in consolidated.splitlines() if ln.strip()]
                if args.state:
                    save_state(st, args.state)
                if notes_path:
                    notes_path.write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[SLEEP DONE]\n{consolidated}")
                continue
            if line.startswith("/remember "):
                fact = line[len("/remember ") :].strip()
                notes.append(fact)
                st = rt.commit_text(
                    fact,
                    prev_states=st,
                    sleep_passes=args.sleep_passes,
                    max_head_norm=args.max_head_norm or 64.0,
                )
                if args.state:
                    save_state(st, args.state)
                if notes_path:
                    notes_path.write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[Committed to MemT state ({len(st)} global visits, passes={args.sleep_passes})]")
                continue
            ans, tps = rt.generate_with_memory(line, st, max_new_tokens=256)
            print(f"Inkling+MemT ({tps:.1f} tok/s)> {ans}")


if __name__ == "__main__":
    main()

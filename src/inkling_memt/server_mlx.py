"""OpenAI-compatible HTTP/SSE server for Inkling-2-Mini (3-bit MLX) + Phase 3 MemT persistent memory.

Designed for `/opt/homebrew/bin/pi` and any OpenAI-compatible client on Apple Silicon (M4 Air 24GB / M5 MBP).

Features:
- `GET  /health`, `GET /v1/models`
- `POST /v1/chat/completions` (both streaming SSE and non-streaming JSON + native Inkling2 tool_calls!)
- `POST /v1/memt/remember`, `/v1/memt/sleep`, `/v1/memt/reset`, `/v1/memt/status`
- Inline commands in chat messages (works inside `pi` without colliding with pi's `/` slash commands):
    !remember <fact>   -> 2-pass Sleep Commit into 12.58 MB persistent MemT state
    !sleep             -> Dreaming consolidation + Soft Reset + 2-pass Sleep Commit
    !reset             -> Clear persistent MemT state
    !mem               -> Show persistent MemT status
- Optional natural-language auto-remember (default ON): messages containing memory cues
  (`覚えて`, `記憶して`, `メモして`, `記録して`, `忘れないで`, `remember`, `memorize`) are automatically
  committed to the persistent 12.58 MB MemT state so future sessions recall them with zero chat history!
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import mlx.core as mx

from .hub import (
    DEFAULT_BASE_MODEL,
    DEFAULT_MEMT_FILE,
    DEFAULT_MEMT_REPO,
    default_state_path,
    resolve_memt_weights,
)
from .runtime_mlx import (
    InklingMemTMLXRuntime,
    load_inkling_mlx,
    load_state,
    save_state,
)

MODEL_ID = "inkling2-mini-memt"


def _normalize_cmd_shape(sig: str) -> str:
    """Normalize digits in a tool call signature so countdown loops (120->80->60->40) are detected."""
    out = []
    in_num = False
    for ch in sig:
        if ch.isdigit():
            if not in_num:
                out.append("#")
                in_num = True
        else:
            in_num = False
            out.append(ch)
    return "".join(out)


def _detect_tool_loop(messages: List[Dict[str, Any]]) -> Tuple[int, str]:
    """Detect consecutive identical OR countdown-variant (e.g. grep 120->80->60) tool calls.

    Returns (loop_severity_count, last_tool_signature).
    """
    sigs: List[str] = []
    shapes: List[str] = []
    for m in reversed(messages):
        role = m.get("role")
        if role == "user":
            break
        if role == "assistant" and m.get("tool_calls"):
            parts = []
            for tc in m["tool_calls"]:
                fn = tc.get("function", {})
                name = str(fn.get("name", ""))
                args = fn.get("arguments", "")
                if isinstance(args, dict):
                    args = json.dumps(args, sort_keys=True, ensure_ascii=False)
                parts.append(f"{name}:{str(args).strip()}")
            s = "|".join(parts)
            sigs.append(s)
            shapes.append(_normalize_cmd_shape(s))
    if not sigs:
        return 0, ""
    head = sigs[0]
    exact_cnt = 0
    for s in sigs:
        if s == head:
            exact_cnt += 1
        else:
            break
    head_shape = shapes[0]
    shape_cnt = 0
    for sh in shapes:
        if sh == head_shape:
            shape_cnt += 1
        else:
            break
    # Treat 4+ countdown variants (e.g. sed/grep with changing numbers) like a 2-3x exact loop!
    effective = max(exact_cnt, shape_cnt - 2 if shape_cnt >= 4 else 0)
    return effective, head


def _extract_dialogue_for_sleep(messages: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """Extract clean (role, text) turns from current session messages for Sleep Dreaming consolidation."""
    cmd_prefixes = (
        "#mem",
        "#status",
        "#sleep",
        "#reflect",
        "#reset",
        "#remember",
        "!mem",
        "!sleep",
        "!reflect",
        "!reset",
        "!remember",
        "/",
    )
    out: List[Tuple[str, str]] = []
    for m in messages:
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        txt = _extract_text(m.get("content", "")).strip()
        if not txt:
            continue
        if role == "user" and (
            txt.startswith(cmd_prefixes)
            or txt
            in (
                "記憶確認",
                "メモリ確認",
                "記憶を整理して",
                "スリープして",
                "反省して",
                "振り返って",
                "記憶をリセットして",
                "メモリをリセットして",
            )
        ):
            continue
        if role == "assistant" and txt.startswith(("MemT Status:", "Sleep Dreaming ", "Reflective Sleep ", "MemT 永続記憶")):
            continue
        # Trim very long turns (e.g. code dumps) so Sleep Dreaming stays fast & sharp
        if len(txt) > 400:
            txt = txt[:400] + "..."
        out.append(("ユーザー" if role == "user" else "アシスタント", txt))
    return out[-24:]


_TOOL_ERR_CUES = (
    "Command exited with code",
    "Traceback (most recent call last)",
    "SyntaxError:",
    "TypeError:",
    "NameError:",
    "ModuleNotFoundError:",
    "ENOENT",
    "Permission denied",
    "command not found",
    "ERROR:",
    "FAILED",
)

_USER_FRICTION_CUES = (
    "違う",
    "ちがう",
    "そうじゃな",
    "じゃなくて",
    "動かない",
    "エラー",
    "失敗",
    "止まっちゃ",
    "進まない",
    "ループ",
    "長すぎ",
    "もっと簡潔",
    "やり直",
    "間違って",
    "doesn't work",
    "not working",
    "failed",
    "too long",
    "wrong",
    "stuck",
)


def _detect_friction_signals(
    messages: List[Dict[str, Any]],
    loop_cnt: int,
    loop_sig: str,
    last_user: str,
) -> List[str]:
    """Zero-latency online friction detector for Reflective Sleep (Phase 4).

    Captures tool failures, loop-breaker activations, and user pushback/corrections
    without requiring ground-truth answers. Raw entries are discarded after Sleep.
    """
    events: List[str] = []
    if loop_cnt >= 2 and loop_sig:
        events.append(f"ツールループ({loop_cnt}回): {loop_sig[:120]}")

    if messages and messages[-1].get("role") == "tool":
        t_txt = _extract_text(messages[-1].get("content", "")).strip()
        if any(cue in t_txt for cue in _TOOL_ERR_CUES):
            t_name = str(messages[-1].get("name") or "tool")
            snippet = " ".join(ln.strip() for ln in t_txt.splitlines()[:4])[:180]
            events.append(f"ツール失敗({t_name}): {snippet}")
    elif last_user and len(last_user) <= 400:
        low = last_user.lower()
        if any(cue in low or cue in last_user for cue in _USER_FRICTION_CUES):
            prev_asst = ""
            for m in reversed(messages[:-1]):
                if m.get("role") == "assistant":
                    prev_asst = _extract_text(m.get("content", "")).strip()[:120]
                    break
            note = f"ユーザー指摘: {last_user[:160]}"
            if prev_asst:
                note += f" (直前応答: {prev_asst})"
            events.append(note)
    return events


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in (None, "text", "input_text"):
                parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p)
    return ""


def _sanitize_messages_for_inkling(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize OpenAI messages for Inkling-2-Mini's strict chat_template.jinja."""
    out: List[Dict[str, Any]] = []
    for m in messages:
        role = m.get("role", "user")
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            role = "user"
        nm: Dict[str, Any] = {"role": role}
        text = _extract_text(m.get("content", ""))
        if text or role != "assistant":
            nm["content"] = text
        if m.get("name"):
            nm["name"] = m["name"]
        if m.get("tool_call_id"):
            nm["tool_call_id"] = m["tool_call_id"]
        if role == "assistant" and m.get("tool_calls"):
            sanitized_tcs = []
            for tc in m["tool_calls"]:
                fn = dict(tc.get("function", {}))
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args) if raw_args.strip() else {}
                    except Exception:
                        parsed = {}
                    fn["arguments"] = parsed if isinstance(parsed, dict) else {}
                elif not isinstance(raw_args, dict):
                    fn["arguments"] = {}
                sanitized_tcs.append(
                    {
                        "id": tc.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                        "type": tc.get("type", "function"),
                        "function": fn,
                    }
                )
            nm["tool_calls"] = sanitized_tcs
        out.append(nm)
    return out


def _sample_next(
    logits_1d: mx.array,
    temperature: float,
    top_p: float,
    recent_tokens: Optional[List[int]] = None,
    rep_penalty: float = 1.0,
) -> int:
    work = logits_1d.astype(mx.float32)
    if rep_penalty > 1.0 and recent_tokens:
        uniq = list(set(recent_tokens[-48:]))
        if uniq:
            idx_arr = mx.array(uniq, dtype=mx.int32)
            vals = work[idx_arr]
            pen = mx.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
            work = work.at[idx_arr].add(pen - vals)
    if temperature <= 1e-4:
        return int(mx.argmax(work).item())
    scaled = work / float(temperature)
    if 0.0 < top_p < 1.0:
        probs = mx.softmax(scaled, axis=-1)
        idx = mx.argsort(-probs)
        sorted_p = probs[idx]
        cum = mx.cumsum(sorted_p)
        keep = cum - sorted_p < top_p
        filtered = mx.where(keep, sorted_p, 0.0)
        filtered = filtered / mx.maximum(mx.sum(filtered), 1e-12)
        pick = int(mx.random.categorical(mx.log(mx.maximum(filtered, 1e-12))).item())
        return int(idx[pick].item())
    return int(mx.random.categorical(scaled).item())


def _parse_inkling_output(raw: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Parse raw Inkling-2-Mini output containing text and/or `<|content_invoke_tool_json|>` blocks."""
    tool_calls: List[Dict[str, Any]] = []
    text_parts: List[str] = []

    # Split on <|end_message|> segments
    segments = raw.split("<|end_message|>")
    for seg in segments:
        seg = seg.replace("<|content_model_end_sampling|>", "")
        if not seg.strip():
            continue
        if "<|content_invoke_tool_json|>" in seg:
            _, payload = seg.split("<|content_invoke_tool_json|>", 1)
            payload = payload.strip()
            try:
                obj = json.loads(payload)
                name = str(obj.get("name", ""))
                args = obj.get("args", obj.get("arguments", {}))
                if name:
                    tool_calls.append(
                        {
                            "id": f"call_{uuid.uuid4().hex[:10]}",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(args if isinstance(args, dict) else {}, ensure_ascii=False),
                            },
                        }
                    )
            except Exception:
                text_parts.append(payload)
        elif "<|content_thinking|>" in seg:
            # Skip thinking block when reasoning=false
            continue
        else:
            cleaned = seg.replace("<|message_model|>", "").replace("<|content_text|>", "")
            if cleaned:
                text_parts.append(cleaned)
    return "".join(text_parts).strip(), tool_calls


def _clone_cache(cache: list) -> list:
    """Create an independent snapshot of an Inkling2 MLX cache list (KVCache + ArraysCache).

    MLX arrays are copy-on-write, so cloning the container objects and slicing KVCache to
    `offset` prevents in-place decode updates from mutating a saved prefix snapshot.
    """
    out = []
    for entry in cache:
        cls = type(entry)
        if hasattr(entry, "keys") and hasattr(entry, "values") and hasattr(entry, "offset"):
            c = cls()
            c.offset = int(entry.offset)
            if hasattr(entry, "step"):
                c.step = entry.step
            if entry.keys is not None and entry.values is not None and c.offset > 0:
                c.keys = entry.keys[:, :, : c.offset, :]
                c.values = entry.values[:, :, : c.offset, :]
            else:
                c.keys = None
                c.values = None
            out.append(c)
        elif hasattr(entry, "cache"):
            if hasattr(entry, "window"):
                c = cls(len(entry.cache), window=entry.window)
            else:
                c = cls(len(entry.cache))
            c.cache = [a for a in entry.cache]
            if hasattr(entry, "left_padding"):
                c.left_padding = entry.left_padding
            if hasattr(entry, "lengths"):
                c.lengths = entry.lengths
            out.append(c)
        else:
            out.append(entry)
    return out


class MemTServerEngine:
    def __init__(
        self,
        model_path: str,
        memt_path: str,
        state_path: str,
        sleep_passes: int = 2,
        max_head_norm: float = 64.0,
        auto_remember: bool = True,
        wg_threshold: float = 0.70,
        auto_sleep_every: int = 8,
        enable_kv_cache: bool = True,
    ) -> None:
        self.lock = threading.Lock()
        self.state_path = Path(state_path)
        self.notes_path = Path(str(state_path) + ".notes.json")
        self.lessons_path = Path(str(state_path) + ".lessons.json")
        self.sleep_passes = sleep_passes
        self.max_head_norm = max_head_norm
        self.auto_remember = auto_remember
        self.wg_threshold = wg_threshold
        self.auto_sleep_every = auto_sleep_every
        self.enable_kv_cache = enable_kv_cache
        self.dirty_adds = 0
        self.friction_buffer: List[str] = []
        self.last_activity = time.time()
        self.last_wg_max = 0.0
        self.last_wg_action = "none"

        # 3-tier exact-prefix KV+Conv cache (zero rewind -> bit-exact with conv windows!)
        # Each slot stores: {"ids": list[int], "memt_read": bool, "memt_ver": int, "cache": list}
        self._memt_state_ver = 0
        self._sys_cache: Optional[Dict[str, Any]] = None
        self._pre_decode_cache: Optional[Dict[str, Any]] = None
        self._live_cache: Optional[Dict[str, Any]] = None
        self.kv_cache_hits = 0
        self.kv_cache_tokens_saved = 0

        t0 = time.perf_counter()
        print(f"[SERVER] Loading {model_path} + {memt_path}...", flush=True)
        model, tok = load_inkling_mlx(model_path)
        self.rt = InklingMemTMLXRuntime(model, tok, memt_path)
        self.tok = tok

        self.states: Dict[str, mx.array] = (
            load_state(str(self.state_path)) if self.state_path.exists() else {}
        )
        self.notes: List[str] = (
            json.loads(self.notes_path.read_text(encoding="utf-8"))
            if self.notes_path.exists()
            else []
        )
        self.lessons: List[str] = (
            json.loads(self.lessons_path.read_text(encoding="utf-8"))
            if self.lessons_path.exists()
            else []
        )

        self.end_msg_id = self.tok.convert_tokens_to_ids("<|end_message|>")
        self.end_samp_id = self.tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
        self.tool_invoke_id = self.tok.convert_tokens_to_ids("<|content_invoke_tool_json|>")
        self.content_text_id = self.tok.convert_tokens_to_ids("<|content_text|>")
        self.thinking_id = self.tok.convert_tokens_to_ids("<|content_thinking|>")
        self.model_msg_id = self.tok.convert_tokens_to_ids("<|message_model|>")
        print(
            f"[SERVER] Ready in {time.perf_counter() - t0:.1f}s | active={mx.get_active_memory()/2**30:.2f} GiB | "
            f"loaded_state={bool(self.states)} ({len(self.notes)} notes, {len(self.lessons)} lessons) | "
            f"sleep_passes={sleep_passes}",
            flush=True,
        )

    def _invalidate_memt_caches(self, clear_all: bool = False) -> None:
        """Bump MemT state version and drop any KV cache slots that depended on MemT readout."""
        self._memt_state_ver += 1
        if clear_all:
            self._sys_cache = None
            self._pre_decode_cache = None
            self._live_cache = None
            return
        if self._pre_decode_cache and self._pre_decode_cache.get("memt_read"):
            self._pre_decode_cache = None
        if self._live_cache and self._live_cache.get("memt_read"):
            self._live_cache = None

    def _select_prefix_cache(
        self,
        id_list: List[int],
        mem_start_pos: int,
        allow_memt_read: bool,
    ) -> Tuple[Optional[list], int]:
        """Return `(cloned_cache, prefix_len)` for the longest bit-exact compatible cached prefix.

        Safety invariants:
        - `len(id_list) > prefix_len` so at least 1 new token produces fresh logits.
        - `id_list[:prefix_len] == slot['ids']` (exact token match; no conv-state rewind).
        - A `memt_read=False` cache slot is valid whenever the new request ALSO runs `0..prefix_len`
          with MemT OFF (`not allow_memt_read` or `mem_start_pos >= prefix_len`).
        - A `memt_read=True` cache slot is valid only when `allow_memt_read` is True AND
          `slot['memt_ver'] == self._memt_state_ver` AND `slot.get('mem_start_pos') == mem_start_pos`.
        """
        if not self.enable_kv_cache:
            return None, 0
        best_slot: Optional[Dict[str, Any]] = None
        best_len = 0
        n_new = len(id_list)
        for slot in (self._live_cache, self._pre_decode_cache, self._sys_cache):
            if not slot:
                continue
            c_ids: List[int] = slot["ids"]
            plen = len(c_ids)
            if plen == 0 or plen >= n_new or plen <= best_len:
                continue
            if id_list[:plen] != c_ids:
                continue
            if slot["memt_read"]:
                if (
                    not allow_memt_read
                    or slot["memt_ver"] != self._memt_state_ver
                    or slot.get("mem_start_pos") != mem_start_pos
                ):
                    continue
            else:
                if allow_memt_read and mem_start_pos < plen:
                    continue
            best_slot = slot
            best_len = plen
        if best_slot is None:
            return None, 0
        return _clone_cache(best_slot["cache"]), best_len

    def _persist(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        if self.states:
            save_state(self.states, str(self.state_path))
        elif self.state_path.exists():
            self.state_path.unlink()
        self.notes_path.write_text(json.dumps(self.notes, ensure_ascii=False, indent=2), encoding="utf-8")
        self.lessons_path.write_text(json.dumps(self.lessons, ensure_ascii=False, indent=2), encoding="utf-8")

    def record_friction(self, events: List[str]) -> None:
        for ev in events:
            s = ev.strip()
            if s and (not self.friction_buffer or self.friction_buffer[-1] != s):
                self.friction_buffer.append(s)
                print(f"[FRICTION BUFFER +1] ({len(self.friction_buffer)} pending) {s[:100]}", flush=True)
        if len(self.friction_buffer) > 24:
            self.friction_buffer = self.friction_buffer[-24:]

    def remember(self, text: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        new_lines = [ln.lstrip("-・ ").strip() for ln in text.splitlines() if ln.strip()]
        if not new_lines:
            new_lines = [text.strip()]
        self.notes.extend(new_lines)
        self.dirty_adds += len(new_lines)
        self.states = self.rt.commit_text(
            text,
            prev_states=self.states,
            sleep_passes=self.sleep_passes,
            max_head_norm=self.max_head_norm,
        )
        self._invalidate_memt_caches(clear_all=False)
        self._persist()
        mx.clear_cache()
        sz_mb = self.state_path.stat().st_size / 1e6 if self.state_path.exists() else 0.0
        return {
            "ok": True,
            "notes_count": len(self.notes),
            "state_mb": round(sz_mb, 2),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    def sleep(self, messages: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        dialogue = _extract_dialogue_for_sleep(messages) if messages else []
        if not self.notes and not self.lessons and not self.friction_buffer and not dialogue:
            return {"ok": True, "consolidated": "", "notes_count": 0, "lessons_count": 0, "lessons": []}
        t0 = time.perf_counter()
        self.states, fact_lines, lesson_lines, consolidated = self.rt.reflective_sleep_consolidate(
            facts=self.notes,
            lessons=self.lessons,
            friction_events=self.friction_buffer,
            dialogue=dialogue,
            sleep_passes=max(2, self.sleep_passes),
            max_head_norm=self.max_head_norm,
        )
        self.notes = fact_lines
        self.lessons = lesson_lines
        forgotten_frictions = len(self.friction_buffer)
        self.friction_buffer = []  # Raw struggle logs are forgotten once distilled into MemT state!
        self.dirty_adds = 0
        self._invalidate_memt_caches(clear_all=False)
        self._persist()
        mx.clear_cache()
        return {
            "ok": True,
            "consolidated": consolidated,
            "notes_count": len(self.notes),
            "lessons_count": len(self.lessons),
            "lessons": list(self.lessons),
            "forgotten_frictions": forgotten_frictions,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    def reset(self) -> Dict[str, Any]:
        self.states = {}
        self.notes = []
        self.lessons = []
        self.friction_buffer = []
        self.dirty_adds = 0
        self._invalidate_memt_caches(clear_all=True)
        self._persist()
        mx.clear_cache()
        return {"ok": True, "notes_count": 0, "lessons_count": 0}

    def post_turn_memory_hook(self, user_text: str, assistant_text: str = "") -> None:
        """2-stage neural-gated post-response memory consolidation (ZERO regex triggers, ZERO user latency!).

        Stage 1 (~0.10s): Pure MemT learned Write-Gate probe (arXiv:2604.06169).
                          Casual chat & simple queries stay below wg_threshold and exit immediately.
        Stage 2 (~0.70s): When Write-Gate fires, extract clean '- 項目：値' fact(s) and 2-pass Sleep Commit.
        Stage 3A:         Auto-Sleep Dreaming + Soft Reset every `auto_sleep_every` new items.
        """
        if not self.auto_remember:
            return
        t_clean = user_text.strip()
        if len(t_clean) < 4 or len(t_clean) > 800:
            return
        t0 = time.perf_counter()
        wg_max, wg_mean = self.rt.score_write_gate(t_clean)
        dt_wg = time.perf_counter() - t0
        self.last_wg_max = round(wg_max, 3)

        if wg_max < self.wg_threshold:
            self.last_wg_action = f"skip(wg={wg_max:.3f})"
            print(
                f"[WG STAGE1 SKIP] wg_max={wg_max:.3f} < {self.wg_threshold:.2f} "
                f"(mean={wg_mean:.3f}, {dt_wg:.2f}s) text={t_clean[:50]!r}",
                flush=True,
            )
            mx.clear_cache()
            return

        # Stage 2: Neural gate fired -> extract clean structured fact(s)
        t1 = time.perf_counter()
        extracted = self.rt.extract_fact_for_memory(t_clean, assistant_text)
        dt_ex = time.perf_counter() - t1
        if not extracted:
            self.last_wg_action = f"none(wg={wg_max:.3f})"
            print(
                f"[WG STAGE2 NONE] wg_max={wg_max:.3f} ({dt_wg:.2f}s) -> extractor returned NONE ({dt_ex:.2f}s)",
                flush=True,
            )
            mx.clear_cache()
            return

        res = self.remember(extracted)
        self.last_wg_action = f"saved(wg={wg_max:.3f})"
        print(
            f"[MEMT NEURAL-SAVE] wg_max={wg_max:.3f} ({dt_wg:.2f}s) extract={dt_ex:.2f}s "
            f"commit={res['elapsed_sec']}s -> {extracted!r}",
            flush=True,
        )

        # Stage 3A: Count-based Auto-Sleep consolidation (arXiv:2606.03979 + arXiv:2606.24752)
        if self.auto_sleep_every > 0 and self.dirty_adds >= self.auto_sleep_every:
            sres = self.sleep()
            print(
                f"[AUTO-SLEEP COUNT] Consolidated to {sres['notes_count']} notes in {sres.get('elapsed_sec', 0)}s",
                flush=True,
            )

    def status(self) -> Dict[str, Any]:
        sz_mb = self.state_path.stat().st_size / 1e6 if self.state_path.exists() else 0.0
        return {
            "model": MODEL_ID,
            "has_state": bool(self.states),
            "state_path": str(self.state_path),
            "state_mb": round(sz_mb, 2),
            "notes_count": len(self.notes),
            "notes": self.notes[-20:],
            "lessons_count": len(self.lessons),
            "lessons": self.lessons[-12:],
            "pending_friction": len(self.friction_buffer),
            "sleep_passes": self.sleep_passes,
            "wg_threshold": self.wg_threshold,
            "last_wg_max": self.last_wg_max,
            "last_wg_action": self.last_wg_action,
            "dirty_adds": self.dirty_adds,
            "kv_cache_enabled": self.enable_kv_cache,
            "kv_cache_hits": self.kv_cache_hits,
            "kv_cache_tokens_saved": self.kv_cache_tokens_saved,
            "active_mem_gib": round(mx.get_active_memory() / 2**30, 2),
            "peak_mem_gib": round(mx.get_peak_memory() / 2**30, 2),
        }

    def render_prompt(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        reasoning_effort: str = "none",
    ) -> Tuple[mx.array, bool, int, bool]:
        """Returns (token_ids, has_tools, mem_start_pos, allow_memt_read).

        - On tool-result continuation turns (`messages[-1].role == "tool"`), disables MemT readout
          so personal facts (e.g. 'Tak') NEVER bleed into bash/grep/code generation!
        - On user turns with a long system/tool prefix, starts MemT readout ONLY from the latest
          `<|message_user|>` token so the 1,900-token English system prompt stays uncontaminated!
        """
        sanitized = _sanitize_messages_for_inkling(messages)
        has_tools = bool(tools)
        is_tool_continuation = bool(sanitized and sanitized[-1].get("role") == "tool")
        eff = reasoning_effort if reasoning_effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max") else "none"
        if has_tools:
            tool_hint = (
                "通常の挨拶や一般的な質問、およびユーザーから以前伝えられた事実の確認にはツールを使わず直接簡潔に答えてください。"
                "ファイル操作やコマンド実行を明示的に依頼された場合のみツールを呼び出してください。"
            )
            if sanitized and sanitized[0].get("role") == "system":
                sanitized[0] = {**sanitized[0], "content": sanitized[0].get("content", "") + "\n\n" + tool_hint}
            else:
                sanitized.insert(0, {"role": "system", "content": tool_hint})
        kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": False,
            "reasoning_effort": eff,
        }
        if has_tools:
            kwargs["tools"] = tools
        txt = self.tok.apply_chat_template(sanitized, **kwargs)
        # If tools OR reasoning are enabled, let the model emit <|content_thinking|>, <|content_text|>, or tool calls.
        # Otherwise force <|content_text|> directly (exact match with MemT training!).
        txt += "<|message_model|>" if (has_tools or eff != "none") else "<|message_model|><|content_text|>"
        ids = self.tok.encode(txt, add_special_tokens=False)

        allow_memt_read = bool(self.states) and not is_tool_continuation
        mem_start_pos = 0
        if allow_memt_read:
            last_u_pos = txt.rfind("<|message_user|>")
            if last_u_pos > 0:
                mem_start_pos = len(self.tok.encode(txt[:last_u_pos], add_special_tokens=False))
        return mx.array([ids], dtype=mx.int32), has_tools, mem_start_pos, allow_memt_read

    def _prefill_chunked(
        self,
        ids: mx.array,
        id_list: List[int],
        cache: list,
        chunk_size: int = 256,
        on_chunk=None,
        mem_start_pos: int = 0,
        allow_memt_read: bool = False,
        prefix_len: int = 0,
    ) -> mx.array:
        total = int(ids.shape[1])
        logits = None
        # Split cleanly at mem_start_pos so system prompt / tool outputs run with MemT OFF,
        # and ONLY the latest user turn runs with MemT ON!
        if allow_memt_read and prefix_len < mem_start_pos < total:
            segments = [(prefix_len, mem_start_pos, None), (mem_start_pos, total, "read")]
        elif allow_memt_read and mem_start_pos <= prefix_len:
            segments = [(prefix_len, total, "read")]
        else:
            segments = [(prefix_len, total, None)]

        for seg_start, seg_end, seg_mode in segments:
            self.rt._mode = seg_mode
            for start in range(seg_start, seg_end, chunk_size):
                end = min(seg_end, start + chunk_size)
                logits = self.rt.model(ids[:, start:end], cache=cache)
                mx.eval(logits, *[c.state for c in cache])
                if on_chunk is not None:
                    on_chunk(end, total)
            # Save the MemT-OFF system+tools prefix boundary so future user turns skip it!
            if (
                self.enable_kv_cache
                and seg_mode is None
                and allow_memt_read
                and seg_end == mem_start_pos
                and mem_start_pos >= 128
            ):
                if self._sys_cache is None or self._sys_cache["ids"] != id_list[:mem_start_pos]:
                    self._sys_cache = {
                        "ids": id_list[:mem_start_pos],
                        "memt_read": False,
                        "memt_ver": self._memt_state_ver,
                        "mem_start_pos": 0,
                        "cache": _clone_cache(cache),
                    }
        return logits

    def generate_stream(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 8192,
        temperature: float = 0.0,
        top_p: float = 0.95,
        reasoning_effort: str = "none",
        on_prefill_chunk=None,
        on_tool_progress=None,
    ) -> Iterator[Tuple[str, Any]]:
        """Unified live token streamer supporting reasoning_content, plain text, and Inkling2 tool_calls!

        Yields tuples:
          ("reasoning", str_delta)
          ("text", str_delta)
          ("tool_calls", list_of_openai_tool_calls)
          ("done", {"usage": ..., "finish_reason": ..., "tps": ...})
        """
        from mlx_lm.models.cache import make_prompt_cache

        ids, has_tools, mem_start_pos, allow_memt_read = self.render_prompt(
            messages, tools, reasoning_effort=reasoning_effort
        )
        id_list = ids[0].tolist()
        allow_thinking = reasoning_effort != "none"
        prompt_tokens = len(id_list)
        end_samp = int(self.end_samp_id) if isinstance(self.end_samp_id, int) and self.end_samp_id >= 0 else 200010
        end_msg = int(self.end_msg_id) if isinstance(self.end_msg_id, int) and self.end_msg_id >= 0 else 200006
        content_text_id = int(self.content_text_id) if isinstance(self.content_text_id, int) and self.content_text_id >= 0 else -1
        tool_invoke_id = int(self.tool_invoke_id) if isinstance(self.tool_invoke_id, int) and self.tool_invoke_id >= 0 else -1
        thinking_id = int(self.thinking_id) if isinstance(self.thinking_id, int) and self.thinking_id >= 0 else -1
        model_msg_id = int(self.model_msg_id) if isinstance(self.model_msg_id, int) and self.model_msg_id >= 0 else -1

        def _sample_guarded(logits_1d: mx.array, cur_phase: str, recent: List[int]) -> int:
            if cur_phase == "decide" and not allow_thinking and thinking_id >= 0:
                logits_1d = mx.where(
                    mx.arange(logits_1d.shape[0]) == thinking_id,
                    mx.array(-1e9, dtype=logits_1d.dtype),
                    logits_1d,
                )
            rp = 1.08 if cur_phase in ("text", "think") else 1.0
            return _sample_next(logits_1d, temperature, top_p, recent_tokens=recent, rep_penalty=rp)

        t_pre0 = time.perf_counter()
        cached_obj, prefix_len = self._select_prefix_cache(id_list, mem_start_pos, allow_memt_read)
        if cached_obj is not None and prefix_len > 0:
            cache = cached_obj
            self.kv_cache_hits += 1
            self.kv_cache_tokens_saved += prefix_len
        else:
            cache = make_prompt_cache(self.rt.model)
            prefix_len = 0
        self.rt._states = self.states
        out_tokens: List[int] = []
        text_tokens: List[int] = []
        emitted_text = ""
        think_tokens: List[int] = []
        emitted_think = ""
        tool_buf: List[int] = []
        tool_calls: List[Dict[str, Any]] = []
        phase = "decide" if (has_tools or allow_thinking) else "text"
        prefill_sec = 0.0
        t_gen0 = 0.0
        completed_cleanly = False
        try:
            logits = self._prefill_chunked(
                ids,
                id_list,
                cache,
                chunk_size=256,
                on_chunk=on_prefill_chunk,
                mem_start_pos=mem_start_pos,
                allow_memt_read=allow_memt_read,
                prefix_len=prefix_len,
            )
            prefill_sec = time.perf_counter() - t_pre0
            # Snapshot pre-decode prompt cache (handles clients that strip thinking or reformat tool JSON!)
            if self.enable_kv_cache and 64 <= prompt_tokens <= 48000:
                self._pre_decode_cache = {
                    "ids": id_list,
                    "memt_read": allow_memt_read,
                    "memt_ver": self._memt_state_ver,
                    "mem_start_pos": mem_start_pos,
                    "cache": _clone_cache(cache),
                }
            next_tok = _sample_guarded(logits[0, -1], phase, text_tokens)
            t_gen0 = time.perf_counter()
            for _ in range(max_tokens):
                if next_tok == end_samp:
                    break

                if phase == "decide":
                    if next_tok == model_msg_id:
                        pass
                    elif next_tok == content_text_id:
                        phase = "text"
                        text_tokens = []
                        emitted_text = ""
                    elif next_tok == thinking_id:
                        phase = "think"
                        think_tokens = []
                        emitted_think = ""
                    elif next_tok == tool_invoke_id:
                        phase = "tool"
                        tool_buf.append(next_tok)
                    elif next_tok == end_msg:
                        if tool_buf:
                            raw_seg = self.tok.decode(tool_buf, skip_special_tokens=False)
                            t_txt, t_tcs = _parse_inkling_output(raw_seg)
                            tool_buf.clear()
                            if t_tcs:
                                tool_calls.extend(t_tcs)
                            elif t_txt:
                                yield ("text", t_txt)
                    else:
                        tool_buf.append(next_tok)
                        if len(tool_buf) >= 6:
                            phase = "text"
                            text_tokens = list(tool_buf)
                            emitted_text = ""
                            tool_buf.clear()
                            full_t = self.tok.decode(text_tokens, skip_special_tokens=True)
                            if not full_t.endswith("\ufffd"):
                                delta = full_t[len(emitted_text) :]
                                emitted_text = full_t
                                if delta:
                                    yield ("text", delta)
                elif phase == "think":
                    if next_tok == end_msg:
                        if allow_thinking and think_tokens:
                            rem = self.tok.decode(think_tokens, skip_special_tokens=True)[len(emitted_think) :]
                            if rem:
                                yield ("reasoning", rem)
                        think_tokens = []
                        emitted_think = ""
                        phase = "decide"
                    else:
                        think_tokens.append(next_tok)
                        if allow_thinking:
                            full_r = self.tok.decode(think_tokens, skip_special_tokens=True)
                            if not full_r.endswith("\ufffd"):
                                delta = full_r[len(emitted_think) :]
                                emitted_think = full_r
                                if delta:
                                    yield ("reasoning", delta)
                        elif len(think_tokens) >= 128:
                            think_tokens = []
                            emitted_think = ""
                            phase = "decide"
                elif phase == "tool":
                    if next_tok == end_msg:
                        raw_seg = self.tok.decode(tool_buf, skip_special_tokens=False)
                        _, t_tcs = _parse_inkling_output(raw_seg)
                        tool_buf.clear()
                        if t_tcs:
                            tool_calls.extend(t_tcs)
                        phase = "decide"
                    else:
                        tool_buf.append(next_tok)
                        if on_tool_progress is not None and len(tool_buf) % 24 == 0:
                            on_tool_progress(len(tool_buf))
                else:  # phase == "text"
                    if next_tok == end_msg:
                        rem = self.tok.decode(text_tokens, skip_special_tokens=True)[len(emitted_text) :]
                        if rem:
                            yield ("text", rem)
                        text_tokens = []
                        emitted_text = ""
                        if has_tools:
                            phase = "decide"
                        else:
                            break
                    else:
                        text_tokens.append(next_tok)
                        full_t = self.tok.decode(text_tokens, skip_special_tokens=True)
                        if not full_t.endswith("\ufffd"):
                            delta = full_t[len(emitted_text) :]
                            emitted_text = full_t
                            if delta:
                                yield ("text", delta)

                out_tokens.append(next_tok)
                # Disable MemT readout during tool JSON/code generation so personal facts never bleed!
                self.rt._mode = "read" if (allow_memt_read and phase != "tool") else None
                logits = self.rt.model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
                recent_list = think_tokens if phase == "think" else text_tokens
                next_tok = _sample_guarded(logits[0, -1], phase, recent_list)
                mx.eval(*[c.state for c in cache])

            # Flush any remaining buffered text or tool call
            if phase == "decide" and tool_buf:
                raw_seg = self.tok.decode(tool_buf, skip_special_tokens=False)
                t_txt, t_tcs = _parse_inkling_output(raw_seg)
                if t_tcs:
                    tool_calls.extend(t_tcs)
                elif t_txt:
                    yield ("text", t_txt)
            elif phase == "tool" and tool_buf:
                raw_seg = self.tok.decode(tool_buf, skip_special_tokens=False)
                _, t_tcs = _parse_inkling_output(raw_seg)
                if t_tcs:
                    tool_calls.extend(t_tcs)
            elif text_tokens:
                rem = self.tok.decode(text_tokens, skip_special_tokens=True)[len(emitted_text) :]
                if rem:
                    yield ("text", rem)
            completed_cleanly = True
        finally:
            self.rt._mode = None
            if completed_cleanly and self.enable_kv_cache and (prompt_tokens + len(out_tokens)) <= 48000:
                self._live_cache = {
                    "ids": id_list + out_tokens,
                    "memt_read": allow_memt_read,
                    "memt_ver": self._memt_state_ver,
                    "mem_start_pos": mem_start_pos,
                    "cache": cache,
                }
            mx.clear_cache()

        if tool_calls:
            yield ("tool_calls", tool_calls)

        dt = max(1e-6, time.perf_counter() - t_gen0) if t_gen0 else 1e-6
        tps = len(out_tokens) / dt
        print(
            f"[GEN] prompt={prompt_tokens} (cached={prefix_len}, prefill={prefill_sec:.2f}s) "
            f"comp={len(out_tokens)} ({tps:.1f} tok/s) tool_calls={len(tool_calls)}",
            flush=True,
        )
        yield (
            "done",
            {
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": len(out_tokens),
                    "total_tokens": prompt_tokens + len(out_tokens),
                    "prompt_tokens_details": {"cached_tokens": prefix_len},
                },
                "finish_reason": "tool_calls" if tool_calls else "stop",
                "tps": tps,
            },
        )


def make_handler(engine: MemTServerEngine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[HTTP] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def _send_sse_headers(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

        def _write_sse(self, obj: Any) -> None:
            chunk = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(chunk)
            self.wfile.flush()

        def _send_immediate_reply(self, text: str, stream: bool, model_name: str) -> None:
            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            now = int(time.time())
            if not stream:
                self._send_json(
                    200,
                    {
                        "id": cid,
                        "object": "chat.completion",
                        "created": now,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 0, "completion_tokens": len(text), "total_tokens": len(text)},
                    },
                )
                return
            self._send_sse_headers()
            self._write_sse(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": now,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
                }
            )
            self._write_sse(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": now,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", **engine.status()})
            elif self.path in ("/v1/models", "/models"):
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": MODEL_ID,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "local-memt",
                            }
                        ],
                    },
                )
            elif self.path == "/v1/memt/status":
                self._send_json(200, engine.status())
            else:
                self._send_json(404, {"error": f"Unknown GET path: {self.path}"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
            except Exception as e:
                self._send_json(400, {"error": f"Invalid JSON: {e}"})
                return

            if self.path == "/v1/memt/remember":
                text = str(body.get("text", "")).strip()
                if not text:
                    self._send_json(400, {"error": "Missing 'text'"})
                    return
                with engine.lock:
                    res = engine.remember(text)
                self._send_json(200, res)
                return

            if self.path in ("/v1/memt/sleep", "/v1/memt/reflect"):
                with engine.lock:
                    res = engine.sleep()
                self._send_json(200, res)
                return

            if self.path == "/v1/memt/reset":
                with engine.lock:
                    res = engine.reset()
                self._send_json(200, res)
                return

            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": f"Unknown POST path: {self.path}"})
                return

            messages = body.get("messages", [])
            tools = body.get("tools")
            stream = bool(body.get("stream", False))
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 8192)
            raw_temp = body.get("temperature")
            temperature = 0.2 if raw_temp is None else float(raw_temp)
            top_p = float(body.get("top_p", 0.95) or 0.95)
            reasoning_effort = str(body.get("reasoning_effort") or "none").strip().lower()
            model_name = str(body.get("model") or MODEL_ID)

            # Tool-call repetition loop breaker: prevent identical tool calls looping forever!
            loop_cnt, loop_sig = _detect_tool_loop(messages) if tools else (0, "")
            if loop_cnt >= 2:
                messages = list(messages)
                if loop_cnt >= 3:
                    print(
                        f"[LOOP BREAKER] {loop_cnt}x identical tool call ({loop_sig[:80]!r}) -> forcing text turn!",
                        flush=True,
                    )
                    tools = None
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "直前と完全に同じツール呼び出しが3回連続したためツールを一時停止しました。"
                                "これまでに得た情報だけで簡潔に回答するか、次の手順を提案してください。"
                            ),
                        }
                    )
                else:
                    print(
                        f"[LOOP BREAKER] {loop_cnt}x identical tool call ({loop_sig[:80]!r}) -> nudging & raising temp!",
                        flush=True,
                    )
                    temperature = max(temperature, 0.45)
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "注意: 直前と全く同じコマンドを2回連続で実行しています。"
                                "同じコマンドは繰り返さず、既に得た情報を使ってファイルの編集・作成または回答に進んでください。"
                            ),
                        }
                    )

            # Check latest user message for inline MemT commands or auto-remember cues
            last_user = ""
            for m in reversed(messages):
                if m.get("role") == "user":
                    last_user = _extract_text(m.get("content", "")).strip()
                    break

            with engine.lock:
                engine.last_activity = time.time()
                # 1) Explicit inline commands (#remember / #sleep / #reset / #mem — safe in pi TUI!)
                if last_user.startswith(("#remember ", "!remember ", "/remember ")):
                    fact = last_user.split(" ", 1)[1].strip()
                    res = engine.remember(fact)
                    reply = (
                        f"MemT 永続記憶に保存しました（2-pass Sleep Commit, {res['elapsed_sec']}s, "
                        f"状態 {res['state_mb']} MB, 累計メモ {res['notes_count']} 件）。"
                    )
                    self._send_immediate_reply(reply, stream, model_name)
                    return

                if last_user in ("#sleep", "#reflect", "!sleep", "!reflect", "/sleep", "記憶を整理して", "スリープして", "反省して", "振り返って"):
                    res = engine.sleep(messages=messages[:-1])
                    fact_block = "\n".join(f"- {n}" for n in engine.notes) or "(なし)"
                    lesson_block = "\n".join(f"- {l}" for l in res.get("lessons", [])) or "(なし)"
                    reply = (
                        f"Reflective Sleep 記憶整理＆自己反省を完了しました（{res.get('elapsed_sec', 0)}s, "
                        f"事実 {res['notes_count']} 件 / 教訓 {res.get('lessons_count', 0)} 件 / "
                        f"消化したつまずきログ {res.get('forgotten_frictions', 0)} 件）：\n"
                        f"【事実メモ】\n{fact_block}\n"
                        f"【Sleep 反省・教訓】\n{lesson_block}"
                    )
                    self._send_immediate_reply(reply, stream, model_name)
                    return

                if last_user in ("#reset", "!reset", "/reset", "記憶をリセットして", "メモリをリセットして"):
                    engine.reset()
                    self._send_immediate_reply("MemT 永続記憶（事実＋教訓）を初期化しました。", stream, model_name)
                    return

                if last_user in ("#mem", "#status", "!mem", "!status", "/memstatus", "記憶確認", "メモリ確認"):
                    st = engine.status()
                    fact_lines = "\n".join(f"- {n}" for n in st["notes"]) or "(なし)"
                    lesson_lines = "\n".join(f"- {l}" for l in st.get("lessons", [])) or "(なし)"
                    reply = (
                        f"MemT Status: has_state={st['has_state']}, size={st['state_mb']} MB, "
                        f"facts={st['notes_count']}, lessons={st.get('lessons_count', 0)}, "
                        f"pending_friction={st.get('pending_friction', 0)}, dirty={st['dirty_adds']}, "
                        f"last_wg={st['last_wg_action']} (thr={st['wg_threshold']}), "
                        f"active_mem={st['active_mem_gib']} GiB\n"
                        f"【事実メモ】\n{fact_lines}\n"
                        f"【Sleep 反省・教訓】\n{lesson_lines}"
                    )
                    self._send_immediate_reply(reply, stream, model_name)
                    return

                # Capture zero-latency online friction signals (tool errors, loops, user pushback) for next Sleep!
                frictions = _detect_friction_signals(messages, loop_cnt, loop_sig, last_user)
                if frictions:
                    engine.record_friction(frictions)

                # 2) Generate with MemT readout active (immediate SSE headers + prefill keepalive + abort-on-disconnect!)
                cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                now = int(time.time())
                is_user_turn = bool(loop_cnt < 2 and messages and messages[-1].get("role") == "user" and last_user)
                print(
                    f"[REQ] stream={stream} tools={len(tools) if tools else 0} effort={reasoning_effort} "
                    f"msgs={len(messages)} last_user={last_user[:50]!r}",
                    flush=True,
                )

                if stream:
                    self._send_sse_headers()
                    reply_parts: List[str] = []
                    got_tool_calls = False
                    client_ok = True
                    try:
                        self.wfile.write(b": connected\n\n")
                        self.wfile.flush()

                        def _keepalive(done_toks: int, total_toks: int) -> None:
                            self.wfile.write(f": prefill {done_toks}/{total_toks}\n\n".encode("utf-8"))
                            self.wfile.flush()

                        def _tool_keepalive(toks: int) -> None:
                            self.wfile.write(f": tool_call_tokens {toks}\n\n".encode("utf-8"))
                            self.wfile.flush()

                        first_delta = True
                        done_meta = {
                            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                            "finish_reason": "stop",
                        }
                        for ev_type, payload in engine.generate_stream(
                            messages,
                            tools=tools,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            reasoning_effort=reasoning_effort,
                            on_prefill_chunk=_keepalive,
                            on_tool_progress=_tool_keepalive,
                        ):
                            if ev_type == "reasoning":
                                d_obj: Dict[str, Any] = {"reasoning_content": payload}
                                if first_delta:
                                    d_obj["role"] = "assistant"
                                    first_delta = False
                                self._write_sse(
                                    {
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "created": now,
                                        "model": model_name,
                                        "choices": [{"index": 0, "delta": d_obj, "finish_reason": None}],
                                    }
                                )
                            elif ev_type == "text":
                                reply_parts.append(payload)
                                d_obj = {"content": payload}
                                if first_delta:
                                    d_obj["role"] = "assistant"
                                    first_delta = False
                                self._write_sse(
                                    {
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "created": now,
                                        "model": model_name,
                                        "choices": [{"index": 0, "delta": d_obj, "finish_reason": None}],
                                    }
                                )
                            elif ev_type == "tool_calls":
                                got_tool_calls = True
                                for idx, tc in enumerate(payload):
                                    d_obj = {
                                        "tool_calls": [
                                            {
                                                "index": idx,
                                                "id": tc["id"],
                                                "type": "function",
                                                "function": tc["function"],
                                            }
                                        ]
                                    }
                                    if first_delta:
                                        d_obj["role"] = "assistant"
                                        first_delta = False
                                    self._write_sse(
                                        {
                                            "id": cid,
                                            "object": "chat.completion.chunk",
                                            "created": now,
                                            "model": model_name,
                                            "choices": [{"index": 0, "delta": d_obj, "finish_reason": None}],
                                        }
                                    )
                            elif ev_type == "done":
                                done_meta = payload

                        self._write_sse(
                            {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": now,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": done_meta["finish_reason"]}],
                                "usage": done_meta["usage"],
                            }
                        )
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        # Close write side immediately so client finishes rendering with +0.00s perceived latency!
                        self.close_connection = True
                        try:
                            self.connection.shutdown(socket.SHUT_WR)
                        except OSError:
                            pass
                    except (BrokenPipeError, ConnectionResetError):
                        client_ok = False
                        print("[HTTP] Client disconnected mid-stream; aborted generation cleanly.", flush=True)

                    # 3) Post-response 2-stage neural-gated memory consolidation (zero user-perceived latency!)
                    if client_ok and is_user_turn and not got_tool_calls:
                        engine.post_turn_memory_hook(last_user, "".join(reply_parts))
                        engine.last_activity = time.time()
                    return

                # Non-streaming JSON response
                text_parts: List[str] = []
                reasoning_parts: List[str] = []
                tool_calls: List[Dict[str, Any]] = []
                done_meta = {
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    "finish_reason": "stop",
                }
                for ev_type, payload in engine.generate_stream(
                    messages,
                    tools=tools,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    reasoning_effort=reasoning_effort,
                ):
                    if ev_type == "reasoning":
                        reasoning_parts.append(payload)
                    elif ev_type == "text":
                        text_parts.append(payload)
                    elif ev_type == "tool_calls":
                        tool_calls.extend(payload)
                    elif ev_type == "done":
                        done_meta = payload
                text = "".join(text_parts).strip()
                msg: Dict[str, Any] = {"role": "assistant", "content": text if text else None}
                if reasoning_parts:
                    msg["reasoning_content"] = "".join(reasoning_parts).strip()
                if tool_calls:
                    msg["tool_calls"] = tool_calls
                self._send_json(
                    200,
                    {
                        "id": cid,
                        "object": "chat.completion",
                        "created": now,
                        "model": model_name,
                        "choices": [{"index": 0, "message": msg, "finish_reason": done_meta["finish_reason"]}],
                        "usage": done_meta["usage"],
                    },
                )
                self.close_connection = True
                try:
                    self.connection.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
                if is_user_turn and not tool_calls:
                    engine.post_turn_memory_hook(last_user, text)
                    engine.last_activity = time.time()

    return Handler


class ReusableHTTPServer(HTTPServer):
    allow_reuse_address = True


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI-compatible MLX + MemT server for Inkling-2-Mini")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8855)
    parser.add_argument(
        "--model",
        default=DEFAULT_BASE_MODEL,
        help="HF repo ID or local path to 3-bit Inkling-2-Mini MLX",
    )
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
    parser.add_argument("--sleep-passes", type=int, default=2)
    parser.add_argument("--max-head-norm", type=float, default=64.0)
    parser.add_argument("--wg-threshold", type=float, default=0.70, help="Stage-1 neural Write-Gate threshold")
    parser.add_argument("--auto-sleep-every", type=int, default=8, help="Auto-Sleep after N new facts")
    parser.add_argument("--idle-sleep-sec", type=int, default=240, help="Auto-Sleep after idle seconds (0=off)")
    parser.add_argument("--no-auto-remember", action="store_true")
    parser.add_argument("--no-kv-cache", action="store_true", help="Disable exact-prefix KV+Conv cache reuse")
    args = parser.parse_args()

    memt_path = resolve_memt_weights(args.memt)
    engine = MemTServerEngine(
        model_path=args.model,
        memt_path=memt_path,
        state_path=args.state,
        sleep_passes=args.sleep_passes,
        max_head_norm=args.max_head_norm,
        auto_remember=not args.no_auto_remember,
        wg_threshold=args.wg_threshold,
        auto_sleep_every=args.auto_sleep_every,
        enable_kv_cache=not args.no_kv_cache,
    )
    server = ReusableHTTPServer((args.host, args.port), make_handler(engine))
    server.timeout = 5.0
    print(
        f"[SERVER] Listening on http://{args.host}:{args.port}/v1 (model={MODEL_ID}, "
        f"wg_thr={args.wg_threshold}, auto_sleep_every={args.auto_sleep_every}, idle_sleep={args.idle_sleep_sec}s)",
        flush=True,
    )
    try:
        while True:
            server.handle_request()
            if (
                args.idle_sleep_sec > 0
                and (engine.dirty_adds > 0 or len(engine.friction_buffer) > 0)
                and (time.time() - engine.last_activity) >= args.idle_sleep_sec
            ):
                with engine.lock:
                    if (
                        (engine.dirty_adds > 0 or len(engine.friction_buffer) > 0)
                        and (time.time() - engine.last_activity) >= args.idle_sleep_sec
                    ):
                        sres = engine.sleep()
                        engine.last_activity = time.time()
                        print(
                            f"[AUTO-SLEEP IDLE] Consolidated to {sres['notes_count']} facts & "
                            f"{sres.get('lessons_count', 0)} lessons "
                            f"(forgotten {sres.get('forgotten_frictions', 0)} frictions) "
                            f"in {sres.get('elapsed_sec', 0)}s",
                            flush=True,
                        )
    except KeyboardInterrupt:
        print("\n[SERVER] Shutting down.", flush=True)


if __name__ == "__main__":
    main()

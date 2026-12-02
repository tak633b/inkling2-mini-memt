"""Comprehensive live 3-bit MLX verification for Phase 4 Reflective Sleep weights.

Evaluates on live Apple Silicon MLX (zero PyTorch):
  1. Frozen `dev-200` (factual recall, overwrite, mixed, unrelated, empty)
  2. Held-out `freeform-40` (mixed_hetero + freeform)
  3. Held-out `behavior-40` (unseen reflective lessons: basic, overwrite, mixed, cond_neg)
  4. Neural Write-Gate separation (casual chat vs facts vs reflective lessons)
  5. Live Self-Reflective Sleep end-to-end demo (raw tool error -> self-critique -> Soft Reset -> unseen task!)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import mlx.core as mx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data_inkling import load_jsonl, score_prediction
from data_reflective import load_reflective_jsonl, score_reflective_prediction
from memt_inkling_mlx import InklingMemTMLXRuntime, load_inkling_mlx


def eval_episodic_mlx(rt: InklingMemTMLXRuntime, path: Path, sleep_passes: int = 2, max_head_norm: float = 64.0) -> dict:
    eps = load_jsonl(path)
    hits = 0
    by_cat: Dict[str, List[int]] = {}
    speeds: List[float] = []
    t0 = time.perf_counter()
    for ep in eps:
        by_cat.setdefault(ep.category, [0, 0])
        by_cat[ep.category][1] += 1
        st = rt.commit_text(ep.history_text, sleep_passes=sleep_passes, max_head_norm=max_head_norm)
        pred, tps = rt.generate_with_memory(ep.question, st, max_new_tokens=24)
        ok = score_prediction(ep, pred)
        hits += int(ok)
        by_cat[ep.category][0] += int(ok)
        speeds.append(tps)
    mx.clear_cache()
    return {
        "hits": hits,
        "total": len(eps),
        "acc": round(hits / max(1, len(eps)), 4),
        "avg_tps": round(sum(speeds) / max(1, len(speeds)), 1),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "by_cat": {k: {"hits": v[0], "total": v[1], "acc": round(v[0] / v[1], 4)} for k, v in by_cat.items()},
    }


def eval_behavior_mlx(rt: InklingMemTMLXRuntime, path: Path, sleep_passes: int = 2, max_head_norm: float = 64.0) -> dict:
    eps = load_reflective_jsonl(path)
    hits = 0
    by_cat: Dict[str, List[int]] = {}
    samples = []
    speeds: List[float] = []
    t0 = time.perf_counter()
    for ep in eps:
        by_cat.setdefault(ep.category, [0, 0])
        by_cat[ep.category][1] += 1
        st = rt.commit_text(ep.history_text, sleep_passes=sleep_passes, max_head_norm=max_head_norm)
        pred, tps = rt.generate_with_memory(ep.question, st, max_new_tokens=80)
        ok = score_reflective_prediction(ep, pred)
        hits += int(ok)
        by_cat[ep.category][0] += int(ok)
        speeds.append(tps)
        samples.append({"id": ep.id, "cat": ep.category, "ok": ok, "pred": pred[:180]})
    mx.clear_cache()
    return {
        "hits": hits,
        "total": len(eps),
        "acc": round(hits / max(1, len(eps)), 4),
        "avg_tps": round(sum(speeds) / max(1, len(speeds)), 1),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "by_cat": {k: {"hits": v[0], "total": v[1], "acc": round(v[0] / v[1], 4)} for k, v in by_cat.items()},
        "samples": samples,
    }


def eval_write_gate(rt: InklingMemTMLXRuntime) -> list:
    probes = [
        ("casual", "こんにちは"),
        ("casual", "了解です、進めてください"),
        ("casual", "僕の名前は？"),
        ("question", "Pythonでリストを逆順にする方法を教えて"),
        ("fact", "僕のことは、Takって呼んでね。"),
        ("fact", "このリポジトリはBunじゃなくてpnpmを使うルールだよ。"),
        ("fact", "本番DBのポート番号は5439に変更した。"),
        ("reflection", "前回の反省：SELECT * を使って壊れた。今後は必ずカラム名を明示する。"),
        ("reflection", "前回の反省：回答が長すぎた。次からは必ず1行目を【要点】から始める。"),
    ]
    out = []
    for kind, text in probes:
        wmax, wmean = rt.score_write_gate(text)
        out.append({"kind": kind, "wg_max": round(wmax, 3), "wg_mean": round(wmean, 3), "text": text})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mlx-community/Inkling-2-Mini-oQ3e-mtp")
    parser.add_argument("--memt", required=True)
    parser.add_argument("--out", default=str(ROOT / "results/eval_phase4_mlx.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[MLX] Loading {args.model} + {args.memt}...", flush=True)
    model, tok = load_inkling_mlx(args.model)
    rt = InklingMemTMLXRuntime(model, tok, args.memt)
    print(
        f"[MLX] Ready in {time.perf_counter()-t0:.1f}s | active={mx.get_active_memory()/2**30:.2f} GiB",
        flush=True,
    )

    print("\n[1/4] Evaluating Write-Gate separation...", flush=True)
    wg = eval_write_gate(rt)
    for r in wg:
        print(f"  {r['kind']:10s} wg_max={r['wg_max']:.3f} | {r['text']}", flush=True)

    def _fmt(res: dict) -> dict:
        return {k: f"{v['hits']}/{v['total']}" for k, v in res["by_cat"].items()}

    print("\n[2/4] Evaluating held-out behavior-40 (3-bit MLX)...", flush=True)
    b40 = eval_behavior_mlx(rt, ROOT / "data/behavior_40.jsonl")
    print(
        f"  BEHAV-40 (MLX): {b40['hits']}/{b40['total']} ({b40['acc']:.1%}) | {_fmt(b40)} | {b40['avg_tps']} tok/s",
        flush=True,
    )

    print("\n[3/4] Evaluating held-out freeform-40 (3-bit MLX)...", flush=True)
    ff40 = eval_episodic_mlx(rt, ROOT / "data/freeform_40.jsonl")
    print(
        f"  FREEFORM-40 (MLX): {ff40['hits']}/{ff40['total']} ({ff40['acc']:.1%}) | {_fmt(ff40)} | {ff40['avg_tps']} tok/s",
        flush=True,
    )

    print("\n[4/4] Evaluating frozen dev-200 (3-bit MLX)...", flush=True)
    dev200 = eval_episodic_mlx(rt, ROOT / "data/dev_200.jsonl")
    print(
        f"  DEV-200 (MLX): {dev200['hits']}/{dev200['total']} ({dev200['acc']:.1%}) | {_fmt(dev200)} | {dev200['avg_tps']} tok/s",
        flush=True,
    )

    report = {
        "model": args.model,
        "memt": args.memt,
        "active_mem_gib": round(mx.get_active_memory() / 2**30, 2),
        "peak_mem_gib": round(mx.get_peak_memory() / 2**30, 2),
        "write_gate": wg,
        "behavior40_mlx": b40,
        "freeform40_mlx": ff40,
        "dev200_mlx": dev200,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {args.out} (peak={report['peak_mem_gib']} GiB)", flush=True)


if __name__ == "__main__":
    main()

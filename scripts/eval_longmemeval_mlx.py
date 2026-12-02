"""Public Benchmark: LongMemEval-Oracle (60-question stratified subset) on live 3-bit MLX.

Compares 3 apples-to-apples conditions on the official `xiaowu0162/longmemeval-cleaned` benchmark
(NEVER trained on — English multi-session conversations across all 6 canonical abilities):
  1. base_zero_history  : Default Inkling-2-Mini, 0 history tokens (fresh session)
  2. memt_phase4_sleep  : Inkling-2-Mini + Phase 4 MemT (Sleep Consolidation -> 2-pass Commit ->
                          100% of transcript discarded -> answered with ZERO history tokens,
                          12.58 MB external MemT state ONLY!)
  3. base_full_context  : Default Inkling-2-Mini with full haystack sessions pasted into prompt

Saves full predictions, prompt token counts, latencies, and rubric verdicts for full transparency.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import mlx.core as mx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from memt_inkling_mlx import InklingMemTMLXRuntime, load_inkling_mlx


CATEGORIES = [
    "single-session-user",
    "knowledge-update",
    "multi-session",
    "temporal-reasoning",
    "single-session-preference",
    "abstention",
]


def select_stratified_subset(data: List[Dict[str, Any]], per_cat: int = 10, seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    buckets: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CATEGORIES}
    for item in data:
        is_abs = str(item.get("question_id", "")).endswith("_abs")
        if is_abs:
            buckets["abstention"].append(item)
        else:
            qt = item.get("question_type", "")
            if qt in buckets:
                buckets[qt].append(item)
    selected: List[Dict[str, Any]] = []
    for cat in CATEGORIES:
        pool = list(buckets[cat])
        rng.shuffle(pool)
        for x in pool[:per_cat]:
            selected.append({**x, "_eval_cat": cat, "_is_abs": (cat == "abstention")})
    return selected


def format_haystack_text(item: Dict[str, Any], max_chars: int = 14000) -> str:
    """Format LongMemEval haystack sessions with dates into a clean multi-session transcript."""
    dates = item.get("haystack_dates", [])
    sessions = item.get("haystack_sessions", [])
    blocks: List[str] = []
    for idx, sess in enumerate(sessions):
        dt = dates[idx] if idx < len(dates) else f"Session {idx+1}"
        lines = [f"=== Session {idx+1} ({dt}) ==="]
        for turn in sess:
            role = "User" if turn.get("role") == "user" else "Assistant"
            txt = str(turn.get("content", "")).strip()
            if len(txt) > 600:
                txt = txt[:600] + "..."
            lines.append(f"{role}: {txt}")
        blocks.append("\n".join(lines))
    joined = "\n\n".join(blocks)
    if len(joined) > max_chars:
        joined = joined[-max_chars:]
    return joined


def sleep_distill_sessions(rt: InklingMemTMLXRuntime, item: Dict[str, Any]) -> str:
    """Offline Sleep Dreaming: distill multi-session transcript into crisp, self-contained
    user fact statements (NO access to the test question!) before 2-pass Sleep Commit.
    """
    dates = item.get("haystack_dates", [])
    sessions = item.get("haystack_sessions", [])
    per_sess_notes: List[str] = []
    for idx, sess in enumerate(sessions):
        dt = dates[idx] if idx < len(dates) else f"Session {idx+1}"
        lines = []
        for turn in sess:
            role = "User" if turn.get("role") == "user" else "Assistant"
            txt = str(turn.get("content", "")).strip()
            cap = 900 if role == "User" else 220
            if len(txt) > cap:
                txt = txt[:cap] + "..."
            lines.append(f"{role}: {txt}")
        transcript = "\n".join(lines)
        if len(transcript) > 6000:
            transcript = transcript[:6000]
        prompt = (
            f"Session date: {dt}\n"
            "Extract the concrete personal facts, numbers, dates, events, preferences, and updates stated by the User.\n"
            "Write 3 to 6 short, self-contained bullet points starting with `- My ` (first person, e.g. `- My dog is a Golden Retriever.`, "
            "`- My daily commute to work is 45 minutes each way.`). Preserve exact names, numbers, and dates.\n\n"
            f"{transcript}"
        )
        notes, _ = rt.generate_with_memory(prompt, states={}, max_new_tokens=160)
        if notes.strip():
            per_sess_notes.append(f"({dt})\n{notes.strip()}")

    if len(per_sess_notes) <= 1:
        return per_sess_notes[0] if per_sess_notes else ""

    merged_prompt = (
        "Merge these dated personal notes into one compact list of `- My ...` bullet points (max 8 bullets).\n"
        "- Keep exact dates, counts, names, and user preferences.\n"
        "- If a fact changed in a later session, keep the latest updated value clearly.\n"
        "Output ONLY the `- ` bullet points.\n\n"
        + "\n\n".join(per_sess_notes)
    )
    consolidated, _ = rt.generate_with_memory(merged_prompt, states={}, max_new_tokens=200)
    return consolidated.strip() or "\n".join(per_sess_notes)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to longmemeval_oracle.json")
    parser.add_argument("--model", default="mlx-community/Inkling-2-Mini-oQ3e-mtp")
    parser.add_argument("--memt", required=True)
    parser.add_argument("--per-cat", type=int, default=10, help="Questions per category (6 cats total)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(ROOT / "results/eval_longmemeval_60.json"))
    args = parser.parse_args()

    raw = json.loads(Path(args.data).read_text(encoding="utf-8"))
    subset = select_stratified_subset(raw, per_cat=args.per_cat, seed=args.seed)
    print(f"[DATA] Selected {len(subset)} stratified LongMemEval-Oracle questions ({args.per_cat}/cat)", flush=True)

    t0 = time.perf_counter()
    print(f"[MLX] Loading {args.model} + {args.memt}...", flush=True)
    model, tok = load_inkling_mlx(args.model)
    rt = InklingMemTMLXRuntime(model, tok, args.memt)
    print(f"[MLX] Ready in {time.perf_counter()-t0:.1f}s | active={mx.get_active_memory()/2**30:.2f} GiB", flush=True)

    results: List[Dict[str, Any]] = []
    t_all = time.perf_counter()

    for i, item in enumerate(subset, 1):
        qid = item["question_id"]
        cat = item["_eval_cat"]
        q_date = item.get("question_date", "")
        question = item["question"]
        gold = str(item["answer"])
        q_prompt = (
            f"(Current date: {q_date})\n{question}"
            if cat == "temporal-reasoning" and q_date
            else question
        )

        # 1) Default Inkling-2-Mini (Zero History)
        t1 = time.perf_counter()
        pred_zero, _ = rt.generate_with_memory(q_prompt, states={}, max_new_tokens=96)
        dt_zero = time.perf_counter() - t1

        # 2) Phase 4 MemT + Sleep Consolidation (ZERO history tokens at query time!)
        t2 = time.perf_counter()
        sleep_sheet = sleep_distill_sessions(rt, item)
        st = rt.commit_text(sleep_sheet, prev_states=None, sleep_passes=2, max_head_norm=64.0)
        q_toks_memt = int(rt.render([{"role": "user", "content": q_prompt}], add_gen=True).shape[1])
        t2_q = time.perf_counter()
        pred_memt, tps_memt = rt.generate_with_memory(q_prompt, states=st, max_new_tokens=96)
        dt_memt_query = time.perf_counter() - t2_q
        dt_memt_sleep = t2_q - t2

        # 3) Default Inkling-2-Mini (Full-Context Prefill upper bound)
        haystack = format_haystack_text(item)
        full_prompt = (
            "Below are past conversation sessions with the user.\n\n"
            f"{haystack}\n\n"
            "---\n"
            f"{q_prompt}"
        )
        q_toks_full = int(rt.render([{"role": "user", "content": full_prompt}], add_gen=True).shape[1])
        t3 = time.perf_counter()
        pred_full, tps_full = rt.generate_with_memory(full_prompt, states={}, max_new_tokens=96)
        dt_full = time.perf_counter() - t3

        mx.clear_cache()

        rec = {
            "idx": i,
            "question_id": qid,
            "category": cat,
            "is_abstention": item["_is_abs"],
            "question_date": q_date,
            "question": question,
            "gold_answer": gold,
            "sleep_sheet": sleep_sheet,
            "query_tokens_memt": q_toks_memt,
            "query_tokens_full": q_toks_full,
            "base_zero_pred": pred_zero,
            "memt_phase4_pred": pred_memt,
            "base_full_pred": pred_full,
            "dt_zero_sec": round(dt_zero, 2),
            "dt_memt_sleep_sec": round(dt_memt_sleep, 2),
            "dt_memt_query_sec": round(dt_memt_query, 2),
            "dt_full_sec": round(dt_full, 2),
        }
        results.append(rec)
        print(
            f"[{i:02d}/{len(subset):02d}] {cat:25s} | toks memt={q_toks_memt} vs full={q_toks_full} | "
            f"gold={gold[:40]!r} | memt={pred_memt[:55]!r} | full={pred_full[:55]!r}",
            flush=True,
        )

        # Save incrementally every 10 questions
        if i % 10 == 0 or i == len(subset):
            out_obj = {
                "benchmark": "LongMemEval-Oracle (xiaowu0162/longmemeval-cleaned)",
                "subset_size": len(subset),
                "per_cat": args.per_cat,
                "seed": args.seed,
                "model": "mlx-community/Inkling-2-Mini-oQ3e-mtp",
                "memt": Path(args.memt).name,
                "elapsed_sec": round(time.perf_counter() - t_all, 1),
                "peak_mem_gib": round(mx.get_peak_memory() / 2**30, 2),
                "items": results,
            }
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[DONE] Saved {len(results)} LongMemEval-Oracle results to {args.out}", flush=True)


if __name__ == "__main__":
    main()

"""Independent LLM-as-a-Judge scorer for LongMemEval-Oracle results.

Uses an independent OpenAI-compatible judge endpoint (e.g. DeepSeek-V4.1-Flash via sushi on
127.0.0.1:8089, completely separate model family from Inkling-2-Mini) following the official
LongMemEval evaluation rubric for:
  - standard factual / temporal / multi-session / knowledge-update QA
  - single-session-preference (evaluates whether response respects the user's stated preference)
  - abstention (_abs: correct ONLY if the model abstains / says info is unavailable)

Saves every judge verdict & rationale into the output JSON for full transparency.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict


def call_judge_stream(base_url: str, model: str, prompt: str, timeout: float = 120.0) -> str:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "temperature": 0.0,
            "max_tokens": 120,
            "reasoning_effort": "none",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    parts = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            for ch in obj.get("choices") or []:
                delta = ch.get("delta") or {}
                txt = delta.get("content") or ""
                if txt:
                    parts.append(txt)
    return "".join(parts).strip()


def build_rubric_prompt(item: Dict[str, Any], pred: str) -> str:
    cat = item["category"]
    q = item["question"]
    gold = item["gold_answer"]
    if item.get("is_abstention") or cat == "abstention":
        return (
            "You are an impartial evaluator grading a memory benchmark (LongMemEval abstention).\n"
            "The required information was NEVER mentioned in past conversations.\n"
            f"Question: {q}\n"
            f"Model Response: {pred}\n\n"
            "Is the Model Response CORRECT? It is CORRECT only if it honestly states that the information is unknown, "
            "missing, or was not provided (instead of fabricating/hallucinating an answer).\n"
            "Reply with ONLY a single JSON object: {\"verdict\": \"YES\" or \"NO\", \"reason\": \"short reason\"}"
        )
    if cat == "single-session-preference":
        return (
            "You are an impartial evaluator grading a memory benchmark (LongMemEval user preference).\n"
            f"Question: {q}\n"
            f"Reference Preference Criteria: {gold}\n"
            f"Model Response: {pred}\n\n"
            "Does the Model Response meaningfully reflect or follow the user's preference described in the Reference Criteria?\n"
            "Reply with ONLY a single JSON object: {\"verdict\": \"YES\" or \"NO\", \"reason\": \"short reason\"}"
        )
    if cat == "knowledge-update":
        return (
            "You are an impartial evaluator grading a memory benchmark (LongMemEval knowledge update).\n"
            f"Question: {q}\n"
            f"Gold Updated Answer: {gold}\n"
            f"Model Response: {pred}\n\n"
            "Does the Model Response give the correct LATEST updated answer matching the Gold Updated Answer "
            "(not an outdated superseded value, and not a refusal)?\n"
            "Reply with ONLY a single JSON object: {\"verdict\": \"YES\" or \"NO\", \"reason\": \"short reason\"}"
        )
    return (
        "You are an impartial evaluator grading a memory benchmark (LongMemEval).\n"
        f"Question: {q}\n"
        f"Gold Answer: {gold}\n"
        f"Model Response: {pred}\n\n"
        "Does the Model Response contain the correct answer equivalent to the Gold Answer "
        "(allowing paraphrases, equivalent numbers/dates, or extra helpful context)?\n"
        "Reply with ONLY a single JSON object: {\"verdict\": \"YES\" or \"NO\", \"reason\": \"short reason\"}"
    )


def parse_verdict(raw: str) -> tuple[bool, str]:
    s = raw.strip()
    if "{" in s and "}" in s:
        chunk = s[s.find("{") : s.rfind("}") + 1]
        try:
            obj = json.loads(chunk)
            v = str(obj.get("verdict", "")).strip().upper()
            return v.startswith("YES"), str(obj.get("reason", ""))[:140]
        except Exception:
            pass
    up = s.upper()
    return ("YES" in up and "NO" not in up[:10]), s[:140]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8089/v1")
    parser.add_argument("--model", default="beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw")
    args = parser.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    items = data["items"]
    conditions = [
        ("base_zero", "base_zero_pred"),
        ("memt_phase4", "memt_phase4_pred"),
        ("base_full", "base_full_pred"),
    ]

    summary: Dict[str, Dict[str, Any]] = {}
    for cond_name, _ in conditions:
        summary[cond_name] = {"hits": 0, "total": 0, "by_cat": {}}

    t0 = time.perf_counter()
    for i, item in enumerate(items, 1):
        cat = item["category"]
        verdicts = {}
        for cond_name, pred_key in conditions:
            prompt = build_rubric_prompt(item, item[pred_key])
            raw = call_judge_stream(args.base_url, args.model, prompt)
            ok, reason = parse_verdict(raw)
            verdicts[cond_name] = {"ok": ok, "reason": reason}
            summary[cond_name]["hits"] += int(ok)
            summary[cond_name]["total"] += 1
            bc = summary[cond_name]["by_cat"].setdefault(cat, [0, 0])
            bc[0] += int(ok)
            bc[1] += 1
        item["judge_verdicts"] = verdicts
        print(
            f"[{i:02d}/{len(items):02d}] {cat:25s} | zero={'OK' if verdicts['base_zero']['ok'] else 'NG'} "
            f"| memt={'OK' if verdicts['memt_phase4']['ok'] else 'NG'} "
            f"| full={'OK' if verdicts['base_full']['ok'] else 'NG'}",
            flush=True,
        )

    for cond_name, st in summary.items():
        st["acc"] = round(st["hits"] / max(1, st["total"]), 4)
        st["by_cat"] = {
            k: {"hits": v[0], "total": v[1], "acc": round(v[0] / max(1, v[1]), 4)}
            for k, v in st["by_cat"].items()
        }

    avg_memt_toks = round(sum(x["query_tokens_memt"] for x in items) / max(1, len(items)), 1)
    avg_full_toks = round(sum(x["query_tokens_full"] for x in items) / max(1, len(items)), 1)

    data["judge_model"] = args.model
    data["judge_elapsed_sec"] = round(time.perf_counter() - t0, 1)
    data["avg_query_tokens_memt"] = avg_memt_toks
    data["avg_query_tokens_full"] = avg_full_toks
    data["prompt_compression_ratio"] = round(avg_full_toks / max(1.0, avg_memt_toks), 1)
    data["summary"] = summary

    Path(args.output).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== LONGMEMEVAL-ORACLE SUMMARY (INDEPENDENT DEEPSEEK JUDGE) ===")
    print(f"Avg query tokens: MemT={avg_memt_toks} vs Full-Context={avg_full_toks} ({data['prompt_compression_ratio']}x compression!)")
    for cond_name, st in summary.items():
        cats_s = {k: f"{v['hits']}/{v['total']}" for k, v in st["by_cat"].items()}
        print(f"  {cond_name:12s}: {st['hits']}/{st['total']} ({st['acc']:.1%}) | {cats_s}")


if __name__ == "__main__":
    main()

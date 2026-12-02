"""Step 1: Introspect Inkling-2-Mini (26.4B Looped MoE) in PyTorch & run KV Layer-Ablation Recall Probe.

Runs on Modal A100-80GB using persistent Volume `inkling-memt-lab-vol`:
1. Inspects exact PyTorch module hierarchy, Global Attention projection shapes, and 48-visit KV cache layout.
2. Runs 20 factual recall probes (short + >1200-tok long-distance beyond SWA window=1024) under surgical KV ablations:
   - Full_All48 (upper bound)
   - Global8_Only (visits 5, 11, 17, 23, 29, 35, 41, 47)
   - SWA40_Only (all 40 SWA visits, Global KV cleared)
   - Global_Pass0_Only (visits 5, 11, 17, 47)
   - Global_CoreLoop_Only (visits 11, 17, 23, 29, 35, 41)
   - No_History (lower bound)
"""

from __future__ import annotations

import json
from pathlib import Path
import modal

app = modal.App("inkling-memt-probe")
vol = modal.Volume.from_name("inkling-memt-lab-vol", create_if_missing=True)
VOL_PATH = Path("/vol")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install(
        "torch>=2.5.0",
        "transformers>=5.24.1",
        "accelerate>=1.3.0",
        "safetensors>=0.4.5",
        "einops>=0.8.0",
        "tiktoken>=0.8.0",
        "pillow>=10.0.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "bitsandbytes>=0.45.0",
    )
    .run_commands(
        # Ensure inkling2_loop is registered (install transformers main if 5.24.1 lacks it)
        "python3 -c \"from transformers.models.auto.configuration_auto import CONFIG_MAPPING; "
        "import sys; sys.exit(0 if 'inkling2_loop' in CONFIG_MAPPING else 1)\" "
        "|| /.uv/uv pip install --system --no-deps 'git+https://github.com/huggingface/transformers.git'"
    )
)

PROBE_EPISODES = [
    # 10 Basic Japanese/English facts
    ("基本", "私の飼い猫の名前はミカンです。誕生日は4月12日です。", "飼い猫の名前は何ですか？名前だけ答えてください。", "ミカン"),
    ("基本", "新しいサーバーのポート番号は 9473 に設定しました。", "新しいサーバーのポート番号は何番ですか？数字だけ答えてください。", "9473"),
    ("基本", "来週の会議は「青葉会議室」で午後3時から行います。", "来週の会議の部屋名はどこですか？部屋名だけ答えてください。", "青葉会議室"),
    ("基本", "友人のタロウが一番好きな果物はマンゴーです。", "タロウが一番好きな果物は何ですか？果物名だけ答えてください。", "マンゴー"),
    ("基本", "プロジェクトのコードネームは「シロクマ計画」に決定しました。", "プロジェクトのコードネームは何ですか？コードネームだけ答えてください。", "シロクマ計画"),
    ("基本", "暗号鍵のプレフィックスは KZX-882 です。厳重に保管してください。", "暗号鍵のプレフィックスは何ですか？そのまま答えてください。", "KZX-882"),
    ("基本", "今週末の旅行先は金沢に決まりました。新幹線で行きます。", "今週末の旅行先はどこですか？地名だけ答えてください。", "金沢"),
    ("基本", "カフェで注文したお気に入りの豆はエチオピア産イルガチェフェです。", "お気に入りのコーヒー豆の産地・銘柄は何ですか？短く答えてください。", "イルガチェフェ"),
    ("基本", "担当エンジニアの名字は高橋さんです。内線は512番です。", "担当エンジニアの名字は何ですか？名字だけ答えてください。", "高橋"),
    ("基本", "新しいアプリのバージョン番号は v2.7.4 です。", "新しいアプリのバージョン番号は何ですか？バージョンだけ答えてください。", "2.7.4"),
    # 5 Overwrite facts
    ("上書き", "最初、好きな色は青でした。でも先月から一番好きな色は深緑に変わりました。", "今一番好きな色は何ですか？色だけ答えてください。", "深緑"),
    ("上書き", "デプロイ先は AWS でしたが、昨日のミーティングで Modal に変更しました。", "現在のデプロイ先はどこですか？サービス名だけ答えてください。", "Modal"),
    ("上書き", "集合時間は午前10時の予定でしたが、雨のため午後2時に変更されました。", "変更後の集合時間は何時ですか？時間だけ答えてください。", "午後2時"),
    ("上書き", "合言葉は「ひまわり」でしたが、セキュリティ更新で「すずらん」に変えました。", "新しい合言葉は何ですか？合言葉だけ答えてください。", "すずらん"),
    ("上書き", "目標メモリ上限は 32GB でしたが、MacBook Air に合わせて 24GB に変更しました。", "変更後の目標メモリ上限は何GBですか？数字と単位だけ答えてください。", "24GB"),
    # 5 Mixed multi-fact
    ("混在", "佐藤さんは大阪出身で紅茶派、鈴木さんは札幌出身でコーヒー派です。", "鈴木さんの出身地はどこですか？地名だけ答えてください。", "札幌"),
    ("混在", "A棟の鍵は金曜日担当の田中さんが持ち、B棟の鍵は月曜日担当の中村さんが持っています。", "B棟の鍵を持っているのは誰ですか？名字だけ答えてください。", "中村"),
    ("混在", "実験1の学習率は 3e-4、実験2の学習率は 1e-5、実験3の学習率は 5e-5 です。", "実験2の学習率はいくつですか？値だけ答えてください。", "1e-5"),
    ("混在", "犬のポチは3歳、猫のタマは7歳、ウサギのモモは2歳です。", "猫のタマは何歳ですか？年齢だけ答えてください。", "7"),
    ("混在", "赤箱にはドライバー、青箱にはハンダごて、白箱にはテスターが入っています。", "白箱に入っているものは何ですか？道具名だけ答えてください。", "テスター"),
]

# ~1300-token neutral filler to push facts strictly outside SWA window=1024
FILLER_UNIT = (
    "【参考メモ】一般的なソフトウェア開発では、要件定義、設計、実装、単体テスト、結合テスト、運用の各工程を丁寧に進めることが重要です。"
    "バージョン管理システムを使い、変更履歴を明確に残すことで、後から原因調査やロールバックが容易になります。"
    "また、計測に基づいた改善サイクルを小さく回すことで、ボトルネックを早期に発見できます。\n"
)


@app.function(
    image=image,
    gpu=["H100", "A100-80GB"],
    memory=65536,
    volumes={str(VOL_PATH): vol},
    timeout=60 * 30,
)
def inspect_and_probe() -> dict:
    import inspect
    import os
    import time

    os.environ["HF_HOME"] = str(VOL_PATH / "hf_cache")

    import torch
    import transformers
    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    t0 = time.perf_counter()
    model_id = "thinkingmachines/Inkling-2-Mini"
    print(f"[INFO] transformers={transformers.__version__}, torch={torch.__version__}, cuda={torch.cuda.get_device_name(0)}", flush=True)

    print(f"[1/3] Loading {model_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    vol.commit()  # Persist downloaded HF cache immediately
    vram_gb = torch.cuda.max_memory_allocated() / 2**30
    print(f"  Loaded {type(model).__name__} in {time.perf_counter() - t0:.1f}s, VRAM={vram_gb:.2f} GiB", flush=True)

    # ---- Introspect architecture & attention modules ----
    print("\n[2/3] Architecture introspection:", flush=True)
    text_model = None
    for attr in ("language_model", "model"):
        cand = getattr(model, attr, None)
        if cand is not None:
            print(f"  model.{attr}: {type(cand).__name__}", flush=True)
            if hasattr(cand, "layers"):
                text_model = cand
            elif hasattr(cand, "language_model") and hasattr(cand.language_model, "layers"):
                text_model = cand.language_model
            elif hasattr(cand, "model") and hasattr(cand.model, "layers"):
                text_model = cand.model
    print(f"  Resolved text_model: {type(text_model).__name__ if text_model else None}", flush=True)
    if text_model is not None:
        print(f"  num layers={len(text_model.layers)}, layer5 type={type(text_model.layers[5]).__name__}", flush=True)
        for li in (0, 5, 11, 17, 23):
            lay = text_model.layers[li]
            attn_mod = getattr(lay, "self_attn", None) or getattr(lay, "attn", None)
            sub_names = [n for n, _ in attn_mod.named_children()] if attn_mod else []
            param_shapes = {
                n: tuple(p.shape)
                for n, p in (attn_mod.named_parameters(recurse=True) if attn_mod else [])
            }
            print(
                f"  layer[{li}] is_sliding={getattr(attn_mod, 'is_sliding', getattr(lay, 'is_sliding', '?'))} "
                f"attn={type(attn_mod).__name__} children={sub_names} shapes={param_shapes}",
                flush=True,
            )
        # Print text_model.forward source snippet to see exact loop & cache structure
        src_lines = inspect.getsource(text_model.forward).splitlines()
        print("  --- text_model.forward (first 70 lines) ---", flush=True)
        for line in src_lines[:70]:
            print("   ", line, flush=True)
        lay5_attn = getattr(text_model.layers[5], "self_attn", None) or getattr(text_model.layers[5], "attn", None)
        if lay5_attn is not None:
            asrc = inspect.getsource(lay5_attn.forward).splitlines()
            print("  --- global attn.forward (first 65 lines) ---", flush=True)
            for line in asrc[:65]:
                print("   ", line, flush=True)

    # ---- Probe cache object on a tiny forward ----
    # Inkling-2-Mini chat_template does NOT append the assistant turn prefix;
    # appending "<|message_model|><|content_text|>" skips <|content_thinking|> cleanly.
    def render(msgs, add_gen=False):
        txt = tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=False,
            reasoning_effort="none",
        )
        if add_gen:
            txt += "<|message_model|><|content_text|>"
        return tok(txt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)

    eos_ids = model.generation_config.eos_token_id
    eos_set = set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids])
    for sp in ("<|end_message|>", "<|content_model_end_sampling|>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)
    print(f"  Stop token IDs: {sorted(eos_set)}", flush=True)

    tiny = render([{"role": "user", "content": "Say OK only."}], add_gen=True)
    with torch.no_grad():
        tiny_gen = model.generate(input_ids=tiny, max_new_tokens=12, do_sample=False, eos_token_id=list(eos_set))
    print(f"\n  Sanity check ('Say OK only.'): {tok.decode(tiny_gen[0, tiny.shape[1]:], skip_special_tokens=False)!r}", flush=True)
    with torch.no_grad():
        out = model(input_ids=tiny, use_cache=True)
    pkv = out.past_key_values

    # ---- Step 3: KV Layer-Ablation Recall Probe ----
    print("\n[3/3] Running KV Layer-Ablation Recall Probe (20 episodes, >1024-tok filler, reasoning_effort='none')...", flush=True)
    # Build filler strictly > SWA window 1024 (~1250 tokens)
    filler_text = FILLER_UNIT * 11
    filler_toks = len(tok(filler_text, add_special_tokens=False)["input_ids"])
    print(f"  Filler length = {filler_toks} tokens (> SWA window 1024)", flush=True)

    # Exact transformers cache.layers indices verified from Inkling2LoopTextModel.forward:
    #   layers[0..23]  = pass 0 of physical layers 0..23 -> Global: 5 (Prelude), 11 (Core p0), 17 (Core p0), 23 (Coda)
    #   layers[24..35] = pass 1 of core layers 6..17     -> Global: 29 (L11 p1), 35 (L17 p1)
    #   layers[36..47] = pass 2 of core layers 6..17     -> Global: 41 (L11 p2), 47 (L17 p2)
    GLOBAL_VISITS = {5, 11, 17, 23, 29, 35, 41, 47}
    PASS0_GLOBAL = {5, 11, 17, 23}
    LOOP_EXTRA_GLOBAL = {29, 35, 41, 47}
    CORELOOP_GLOBAL = {11, 17, 29, 35, 41, 47}

    def zero_cache_visits(cache, keep_visits: set[int]):
        """Zero out stored K/V tensors (keeping seq length / positions intact!) for visits not in keep_visits."""
        for vi, cl in enumerate(cache.layers):
            if vi not in keep_visits:
                if getattr(cl, "keys", None) is not None:
                    cl.keys.zero_()
                if getattr(cl, "values", None) is not None:
                    cl.values.zero_()

    n_visits = len(pkv.layers)
    all_visits = set(range(n_visits))
    swa_visits = all_visits - GLOBAL_VISITS

    conditions = {
        "Full_All48": all_visits,
        "Global8_Only": GLOBAL_VISITS,
        "SWA40_Only": swa_visits,
        "Global_Pass0_Only": PASS0_GLOBAL,
        "Global_Pass12_Only": LOOP_EXTRA_GLOBAL,
        "Global_CoreLoop_Only": CORELOOP_GLOBAL,
        "No_History": None,
    }

    results = {}
    for cond_name, keep_set in conditions.items():
        hits = 0
        by_cat = {}
        samples = []
        t_cond = time.perf_counter()
        for cat, fact, q, ans in PROBE_EPISODES:
            by_cat.setdefault(cat, [0, 0])
            by_cat[cat][1] += 1
            if keep_set is None:
                q_ids = render([{"role": "user", "content": q}], add_gen=True)
                with torch.no_grad():
                    gen = model.generate(input_ids=q_ids, max_new_tokens=16, do_sample=False, eos_token_id=list(eos_set))
                pred = tok.decode(gen[0, q_ids.shape[1]:], skip_special_tokens=True).strip()
            else:
                hist_msgs = [
                    {"role": "user", "content": f"以下の情報を覚えてください。\n{fact}\n\n{filler_text}"},
                    {"role": "assistant", "content": "承知しました。"},
                ]
                hist_ids = render(hist_msgs, add_gen=False)
                full_ids = render(hist_msgs + [{"role": "user", "content": q}], add_gen=True)
                q_suffix = full_ids[:, hist_ids.shape[1]:]

                with torch.no_grad():
                    h_out = model(input_ids=hist_ids, use_cache=True)
                    cache = h_out.past_key_values
                    if keep_set != all_visits:
                        zero_cache_visits(cache, keep_set)
                    q_out = model(input_ids=q_suffix, cache=cache, use_cache=True)
                    next_tok = q_out.logits[:, -1:].argmax(dim=-1)
                    cache = q_out.past_key_values
                    gen_ids = [next_tok.item()]
                    for _ in range(15):
                        if gen_ids[-1] in eos_set:
                            break
                        step_out = model(input_ids=next_tok, cache=cache, use_cache=True)
                        next_tok = step_out.logits[:, -1:].argmax(dim=-1)
                        cache = step_out.past_key_values
                        gen_ids.append(next_tok.item())
                pred = tok.decode(gen_ids, skip_special_tokens=True).strip()

            ok = ans in pred
            hits += int(ok)
            by_cat[cat][0] += int(ok)
            if len(samples) < 4:
                samples.append({"cat": cat, "ans": ans, "pred": pred[:80], "ok": ok})

        results[cond_name] = {
            "score": f"{hits}/{len(PROBE_EPISODES)}",
            "acc": round(hits / len(PROBE_EPISODES), 4),
            "by_cat": {k: f"{v[0]}/{v[1]}" for k, v in by_cat.items()},
            "samples": samples,
            "sec": round(time.perf_counter() - t_cond, 1),
        }
        print(
            f"  [{cond_name:22s}] {hits:2d}/{len(PROBE_EPISODES)} ({hits/len(PROBE_EPISODES):.1%}) "
            f"| {results[cond_name]['by_cat']} | {results[cond_name]['sec']}s | ex={samples[0]['pred']!r}",
            flush=True,
        )

    out_dir = VOL_PATH / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "step1_layer_probe.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    vol.commit()
    print(f"\n[DONE] Total elapsed: {time.perf_counter() - t0:.1f}s", flush=True)
    return results


@app.local_entrypoint()
def main() -> None:
    res = inspect_and_probe.remote()
    print("\n=== SUMMARY ===")
    for k, v in res.items():
        print(f"  {k:22s}: {v['score']} ({v['acc']:.1%})  {v['by_cat']}")

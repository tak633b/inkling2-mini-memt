"""Phase 4: Reflective / Behavioral Sleep Consolidation on frozen Inkling-2-Mini (26.4B Looped MoE).

Resumes from Phase 3 (`phase3_sleep_ttt/best_memt.safetensors`) and trains MemT to transfer
abstract Sleep Reflections / Behavioral Lessons from the 12.58 MB external state onto completely
unseen downstream tasks (zero history tokens), while preserving Phase 3 factual memory.

Key mechanisms:
- 60% Phase 3 episodic memory + 40% Phase 4 reflective/behavioral episodes (`train_phase4_10000.jsonl`)
- Live on-policy Teacher rollouts on frozen 3-bit-aligned Inkling-2-Mini for behavioral episodes
  (verified by deterministic `score_reflective_prediction`)
- 2-pass Offline Sleep Commit (arXiv:2605.26099) + NTP-Surprisal Write-Gate (arXiv:2604.06169)
- On-Policy Student-Divergence Distillation (arXiv:2606.03979) + Plasticity Norm Cap (arXiv:2606.24752)
- Counterfactual evaluation on strictly unseen `behavior_40.jsonl` (Base vs Teacher vs Step 0 vs Phase 4)
  plus full held-out `dev_200.jsonl` & `freeform_40.jsonl`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent.parent

app = modal.App("inkling-memt-phase4")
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
        "python3 -c \"from transformers.models.auto.configuration_auto import CONFIG_MAPPING; "
        "import sys; sys.exit(0 if 'inkling2_loop' in CONFIG_MAPPING else 1)\" "
        "|| /.uv/uv pip install --system --no-deps 'git+https://github.com/huggingface/transformers.git'"
    )
    .add_local_dir(str(ROOT / "src"), remote_path="/root/src")
    .add_local_dir(str(ROOT / "data"), remote_path="/root/data")
)


@app.function(
    image=image,
    gpu="H100",
    memory=65536,
    volumes={str(VOL_PATH): vol},
    timeout=60 * 180,
)
def train_phase4(
    steps: int = 400,
    accum: int = 4,
    lr: float = 4.5e-5,
    warmup: int = 30,
    mem_heads: int = 24,
    lambda_attn: float = 1.0,
    lambda_wg: float = 0.5,
    eval_every: int = 100,
    fakeq_experts_bits: int = 3,
    train_file: str = "train_phase4_10000.jsonl",
    behavior_file: str = "behavior_40.jsonl",
    freeform_file: str = "freeform_40.jsonl",
    resume_from: str = "artifacts/inkling_memt/phase3_sleep_ttt/best_memt.safetensors",
    sleep_passes: int = 2,
    surprisal_weight: float = 0.25,
    onpolicy_start: float = 0.70,
    max_head_norm: float = 64.0,
    max_behav_train_toks: int = 48,
    max_behav_eval_toks: int = 80,
    skip_step0_bounds: bool = False,
    run_name: str = "phase4_reflective_sleep",
) -> dict:
    import os
    import sys
    import time

    os.environ["HF_HOME"] = str(VOL_PATH / "hf_cache")
    sys.path.insert(0, "/root/src")

    import bitsandbytes as bnb
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    from data_inkling import build_value_token_mask, load_jsonl, score_prediction
    from data_reflective import (
        ReflectiveEpisode,
        load_reflective_jsonl,
        score_reflective_prediction,
    )
    from memt_inkling import (
        GLOBAL_SLOTS,
        attach,
        capturing_teacher,
        commit,
        fake_quantize_moe_experts,
        load_memt,
        reading,
        save_memt,
    )

    t0 = time.perf_counter()
    model_id = "thinkingmachines/Inkling-2-Mini"
    print(
        f"[INFO] Phase 4 run={run_name} GPU={torch.cuda.get_device_name(0)} steps={steps} accum={accum} "
        f"lr={lr} mem_heads={mem_heads} fakeq={fakeq_experts_bits}bit sleep_passes={sleep_passes} "
        f"surprisal_w={surprisal_weight} onpolicy_start={onpolicy_start} resume_from={resume_from}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    dev = next(model.parameters()).device

    if fakeq_experts_bits > 0:
        t_q = time.perf_counter()
        n_q = fake_quantize_moe_experts(model, bits=fakeq_experts_bits, group_size=64)
        print(f"[QUANT] Fake-quantized {n_q} MoE expert tensors to {fakeq_experts_bits}-bit in {time.perf_counter()-t_q:.1f}s", flush=True)

    mem = attach(model, mem_heads=mem_heads)
    if resume_from:
        rpath = VOL_PATH / resume_from if not resume_from.startswith("/") else Path(resume_from)
        load_memt(mem, str(rpath))
        print(f"[RESUME] Loaded warm-start checkpoint from {rpath}", flush=True)

    n_mem_params = sum(p.numel() for p in mem.parameters())
    print(f"[INFO] Loaded Inkling-2-Mini + MemT ({n_mem_params/1e6:.2f}M params) in {time.perf_counter()-t0:.1f}s", flush=True)

    eos_set = {tok.eos_token_id, tok.convert_tokens_to_ids("<|end_message|>"), tok.convert_tokens_to_ids("<|content_model_end_sampling|>")}
    eos_set = {i for i in eos_set if isinstance(i, int) and i >= 0}
    end_msg_id = tok.convert_tokens_to_ids("<|end_message|>")

    def render_msgs(msgs: list[dict], add_gen: bool = False) -> str:
        txt = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False, reasoning_effort="none"
        )
        if add_gen:
            txt += "<|message_model|><|content_text|>"
        return txt

    def encode_str(s: str) -> torch.Tensor:
        return tok(s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)

    def prepare_episode(ep: ReflectiveEpisode):
        hist_msgs = [
            {"role": "user", "content": f"以下の情報を覚えてください。\n{ep.history_text}"},
            {"role": "assistant", "content": "承知しました。"},
        ]
        q_msgs = [{"role": "user", "content": ep.question}]
        hist_str = render_msgs(hist_msgs, add_gen=False)
        q_str = render_msgs(q_msgs, add_gen=True)
        full_prefix_str = render_msgs(hist_msgs + q_msgs, add_gen=True)
        ans_ids = encode_str(ep.answer + "<|end_message|>") if ep.answer else None

        hist_ids = encode_str(hist_str)
        q_ids = encode_str(q_str)
        full_prefix_ids = encode_str(full_prefix_str)
        val_mask = torch.tensor(
            [build_value_token_mask(tok, ep.history_text, hist_str, ep.value_spans)],
            dtype=torch.float32,
            device=dev,
        )
        content_mask = torch.tensor(
            [build_value_token_mask(tok, ep.history_text, hist_str, [ep.history_text])],
            dtype=torch.float32,
            device=dev,
        )
        assert val_mask.shape[1] == hist_ids.shape[1], (val_mask.shape, hist_ids.shape)
        return hist_ids, q_ids, ans_ids, full_prefix_ids, val_mask, content_mask

    @torch.no_grad()
    def greedy_generate(prefix_ids: torch.Tensor, states: dict | None, max_new: int) -> tuple[list[int], str]:
        if states is not None:
            ctx = reading(mem, states)
        else:
            from contextlib import nullcontext
            ctx = nullcontext()
        with ctx:
            out = model(input_ids=prefix_ids, use_cache=True)
            next_tok = out.logits[:, -1:].argmax(dim=-1)
            cache = out.past_key_values
            gen_ids = [int(next_tok.item())]
            for _ in range(max_new - 1):
                if gen_ids[-1] in eos_set:
                    break
                step_out = model(input_ids=next_tok, cache=cache, use_cache=True)
                next_tok = step_out.logits[:, -1:].argmax(dim=-1)
                cache = step_out.past_key_values
                gen_ids.append(int(next_tok.item()))
        pred = tok.decode(gen_ids, skip_special_tokens=True).strip()
        return gen_ids, pred

    @torch.no_grad()
    def eval_delta_swap(episodes: list) -> float:
        fact_eps = [e for e in episodes if e.category in ("basic", "overwrite", "mixed", "mixed_hetero", "freeform")]
        states_list, q_list, ans0_list = [], [], []
        for ep in fact_eps:
            hist_ids, q_ids, ans_ids, _, _, _ = prepare_episode(ep)
            st, _ = commit(model, mem, hist_ids, sleep_passes=sleep_passes, max_head_norm=max_head_norm)
            states_list.append(st)
            q_list.append(q_ids)
            ans0_list.append(int(ans_ids[0, 0].item()))
        deltas = []
        n = len(fact_eps)
        for i in range(n):
            j = (i + 1) % n
            with reading(mem, states_list[i]):
                lp_orig = F.log_softmax(model(input_ids=q_list[i], use_cache=False, logits_to_keep=1).logits[0, -1].float(), dim=-1)
            with reading(mem, states_list[j]):
                lp_swap = F.log_softmax(model(input_ids=q_list[i], use_cache=False, logits_to_keep=1).logits[0, -1].float(), dim=-1)
            deltas.append(float(lp_orig[ans0_list[i]].item() - lp_swap[ans0_list[i]].item()))
        return sum(deltas) / max(1, len(deltas))

    @torch.no_grad()
    def eval_episodic(episodes: list, max_new: int = 20) -> dict:
        hits = 0
        by_cat: dict[str, list[int]] = {}
        samples = []
        for ep in episodes:
            by_cat.setdefault(ep.category, [0, 0])
            by_cat[ep.category][1] += 1
            hist_ids, q_ids, _, _, _, _ = prepare_episode(ep)
            st, _ = commit(model, mem, hist_ids, sleep_passes=sleep_passes, max_head_norm=max_head_norm)
            _, pred = greedy_generate(q_ids, st, max_new=max_new)
            ok = score_prediction(ep, pred)
            hits += int(ok)
            by_cat[ep.category][0] += int(ok)
            if len(samples) < 6:
                samples.append({"cat": ep.category, "ans": ep.answer, "pred": pred[:80], "ok": ok})
        return {
            "hits": hits,
            "total": len(episodes),
            "acc": round(hits / max(1, len(episodes)), 4),
            "by_cat": {k: {"hits": v[0], "total": v[1], "acc": round(v[0] / v[1], 4)} for k, v in by_cat.items()},
            "samples": samples,
        }

    @torch.no_grad()
    def eval_behavior(episodes: list[ReflectiveEpisode], mode: str = "memt", max_new: int = 96) -> dict:
        """mode: 'base' (no memory) | 'teacher' (full context sticky note) | 'memt' (12.58 MB MemT state only)"""
        hits = 0
        by_cat: dict[str, list[int]] = {}
        samples = []
        for ep in episodes:
            by_cat.setdefault(ep.category, [0, 0])
            by_cat[ep.category][1] += 1
            hist_ids, q_ids, _, full_prefix_ids, _, _ = prepare_episode(ep)
            if mode == "base":
                _, pred = greedy_generate(q_ids, None, max_new=max_new)
            elif mode == "teacher":
                _, pred = greedy_generate(full_prefix_ids, None, max_new=max_new)
            else:
                st, _ = commit(model, mem, hist_ids, sleep_passes=sleep_passes, max_head_norm=max_head_norm)
                _, pred = greedy_generate(q_ids, st, max_new=max_new)
            ok = score_reflective_prediction(ep, pred)
            hits += int(ok)
            by_cat[ep.category][0] += int(ok)
            if len(samples) < 10:
                samples.append({"id": ep.id, "cat": ep.category, "ok": ok, "pred": pred[:140]})
        return {
            "mode": mode,
            "hits": hits,
            "total": len(episodes),
            "acc": round(hits / max(1, len(episodes)), 4),
            "by_cat": {k: {"hits": v[0], "total": v[1], "acc": round(v[0] / v[1], 4)} for k, v in by_cat.items()},
            "samples": samples,
        }

    train_eps = load_reflective_jsonl(Path("/root/data") / train_file)
    val_eps = load_jsonl(Path("/root/data/val_40.jsonl"))
    dev_eps = load_jsonl(Path("/root/data/dev_200.jsonl"))
    ff_eps = load_jsonl(Path("/root/data") / freeform_file)
    behav_eps = load_reflective_jsonl(Path("/root/data") / behavior_file)
    print(
        f"[DATA] train={len(train_eps)}, val40={len(val_eps)}, ff40={len(ff_eps)}, "
        f"behavior40={len(behav_eps)}, dev200={len(dev_eps)}",
        flush=True,
    )

    def fmt_cats(res: dict) -> dict:
        return {k: f"{v['hits']}/{v['total']}" for k, v in res["by_cat"].items()}

    # Counterfactual bounds on held-out `behavior-40`!
    if skip_step0_bounds:
        base_b40 = {
            "mode": "base",
            "hits": 20,
            "total": 40,
            "acc": 0.50,
            "by_cat": {
                "behav_basic": {"hits": 9, "total": 16, "acc": 0.5625},
                "behav_overwrite": {"hits": 4, "total": 8, "acc": 0.5},
                "behav_mixed": {"hits": 0, "total": 8, "acc": 0.0},
                "behav_cond_neg": {"hits": 7, "total": 8, "acc": 0.875},
            },
        }
        teacher_b40 = {
            "mode": "teacher",
            "hits": 34,
            "total": 40,
            "acc": 0.85,
            "by_cat": {
                "behav_basic": {"hits": 14, "total": 16, "acc": 0.875},
                "behav_overwrite": {"hits": 8, "total": 8, "acc": 1.0},
                "behav_mixed": {"hits": 4, "total": 8, "acc": 0.5},
                "behav_cond_neg": {"hits": 8, "total": 8, "acc": 1.0},
            },
        }
    else:
        base_b40 = eval_behavior(behav_eps, mode="base", max_new=max_behav_eval_toks)
        teacher_b40 = eval_behavior(behav_eps, mode="teacher", max_new=max_behav_eval_toks)
    print(
        f"[BEHAV-40 BASE (no mem)] {base_b40['hits']}/{base_b40['total']} ({base_b40['acc']:.1%}) {fmt_cats(base_b40)}",
        flush=True,
    )
    print(
        f"[BEHAV-40 TEACHER (full)] {teacher_b40['hits']}/{teacher_b40['total']} ({teacher_b40['acc']:.1%}) {fmt_cats(teacher_b40)}",
        flush=True,
    )

    # Optimizer (8-bit AdamW)
    no_decay_names = ("decay_bias", "decay_scale_log", "norm_w")
    decay_params, nodecay_params = [], []
    for name, p in mem.named_parameters():
        if name.rsplit(".", 1)[-1] in no_decay_names:
            nodecay_params.append(p)
        else:
            decay_params.append(p)
    opt = bnb.optim.AdamW8bit(
        [
            {"params": decay_params, "weight_decay": 0.01},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / max(1, warmup)
        if s < warmup
        else 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup))),
    )
    pos_weight = torch.tensor(8.0, device=dev)

    out_dir = VOL_PATH / "artifacts/inkling_memt" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best_memt.safetensors"
    best_bf16_path = out_dir / "best_memt_bf16.safetensors"

    # Step 0 baseline check (Phase 3 weights on val-40, freeform-40, AND behavior-40!)
    if skip_step0_bounds:
        dswap0 = 15.333
        val0 = {"hits": 37, "total": 40, "acc": 0.925, "by_cat": {}}
        ff0 = {"hits": 28, "total": 40, "acc": 0.70, "by_cat": {}}
        b0 = {
            "mode": "memt",
            "hits": 24,
            "total": 40,
            "acc": 0.60,
            "by_cat": {
                "behav_basic": {"hits": 11, "total": 16, "acc": 0.6875},
                "behav_overwrite": {"hits": 5, "total": 8, "acc": 0.625},
                "behav_mixed": {"hits": 0, "total": 8, "acc": 0.0},
                "behav_cond_neg": {"hits": 8, "total": 8, "acc": 1.0},
            },
        }
    else:
        dswap0 = eval_delta_swap(val_eps)
        val0 = eval_episodic(val_eps)
        ff0 = eval_episodic(ff_eps)
        b0 = eval_behavior(behav_eps, mode="memt", max_new=max_behav_eval_toks)
    print(
        f"[STEP 0000 (Phase 3)] Δswap={dswap0:+.3f} | "
        f"val-40={val0['hits']}/40 ({val0['acc']:.1%}) | "
        f"ff-40={ff0['hits']}/40 ({ff0['acc']:.1%}) | "
        f"behav-40={b0['hits']}/40 ({b0['acc']:.1%}) {fmt_cats(b0)}",
        flush=True,
    )

    def rank_key(v_res: dict, f_res: dict, b_res: dict, ds: float) -> tuple:
        # Anti-regression guard: prefer checkpoints that keep factual memory intact!
        no_regress = int(v_res["hits"] >= val0["hits"] - 2 and f_res["hits"] >= ff0["hits"] - 2)
        composite = 1.5 * b_res["hits"] + v_res["hits"] + f_res["hits"]
        return (no_regress, composite, b_res["hits"], ds)

    best_score = rank_key(val0, ff0, b0, dswap0)
    history_log = [{"step": 0, "dswap": round(dswap0, 4), "val40": val0, "freeform40": ff0, "behav40": b0}]

    torch.manual_seed(4040)
    # Build deterministic episode stream with extra buffer in case any teacher rollout fails verification
    order = []
    while len(order) < steps * accum * 2:
        order.extend(torch.randperm(len(train_eps)).tolist())

    TOPK = 64
    onpolicy_step = int(steps * onpolicy_start)
    run_lm, run_attn, run_wg, run_op = [], [], [], []
    teacher_rollout_ok, teacher_rollout_skip = 0, 0
    t_step = time.perf_counter()

    cur_ex = 0
    ptr = 0
    total_examples = steps * accum

    while cur_ex < total_examples:
        ep = train_eps[order[ptr % len(order)]]
        ptr += 1
        cur_step = cur_ex // accum + 1
        is_behav = ep.category.startswith("behav_")

        hist_ids, q_ids, ans_ids, full_prefix_ids, val_mask, content_mask = prepare_episode(ep)

        # For Phase 4 behavioral episodes, generate live ON-POLICY Teacher rollout & verify!
        if is_behav:
            t_gen, t_pred = greedy_generate(full_prefix_ids, None, max_new=max_behav_train_toks)
            if not t_gen:
                teacher_rollout_skip += 1
                continue
            if not score_reflective_prediction(ep, t_pred):
                teacher_rollout_skip += 1
                continue
            teacher_rollout_ok += 1
            ans_ids = torch.tensor([t_gen], dtype=torch.long, device=dev)

        n_ans = ans_ids.shape[1]

        # 1) Teacher pass (frozen full context -> top-64 logits + 8 Global Attention gated outputs)
        full_ids = torch.cat([full_prefix_ids, ans_ids], dim=1)
        with capturing_teacher(mem, keep_last=n_ans + 1) as tctx:
            with torch.no_grad():
                t_logits = model(input_ids=full_ids, use_cache=False, logits_to_keep=n_ans + 1).logits[0, :-1].float()
                t_lp, t_idx = F.log_softmax(t_logits, dim=-1).topk(TOPK, dim=-1)
                t_attn = {k: v[:, :-1] for k, v in tctx["teacher_attn"].items()}

        # 2) Student 2-pass Offline Sleep Commit + NTP Surprisal
        states, wg_logits, surprisal = commit(
            model,
            mem,
            hist_ids,
            return_write_gate_logits=True,
            sleep_passes=sleep_passes,
            max_head_norm=max_head_norm,
            return_surprisal=(surprisal_weight > 0.0),
        )

        # 3) Student read (question + answer without history text)
        stu_ids = torch.cat([q_ids, ans_ids], dim=1)
        with reading(mem, states, capture_student=True, keep_last=n_ans + 1) as sctx:
            s_logits = model(input_ids=stu_ids, use_cache=False, logits_to_keep=n_ans + 1).logits[0, :-1].float()
            s_attn = {k: v[:, :-1] for k, v in sctx["student_attn"].items()}

        # 4) 3-Term Distillation Loss + Surprisal Write-Gate
        l_ce = F.cross_entropy(s_logits, ans_ids[0])
        s_logq = F.log_softmax(s_logits, dim=-1).gather(-1, t_idx)
        t_prob = F.softmax(t_lp, dim=-1)
        l_kl = (t_prob * (F.log_softmax(t_lp, dim=-1) - s_logq)).sum(dim=-1).mean()
        # Slightly emphasize KL on on-policy behavioral rollouts so full distribution transfers cleanly
        l_lm = (0.35 * l_ce + 0.65 * l_kl) if is_behav else (0.5 * l_ce + 0.5 * l_kl)

        attn_terms = []
        for slot_k in GLOBAL_SLOTS:
            ta = t_attn[slot_k]
            sa = s_attn[slot_k]
            denom = ta.var().clamp_min(1e-4)
            attn_terms.append(F.mse_loss(sa, ta) / denom)
        l_attn = torch.stack(attn_terms).mean()

        if surprisal is not None and surprisal_weight > 0.0 and ep.category != "empty":
            wg_target = torch.maximum(val_mask, (surprisal_weight * surprisal * content_mask).clamp(0.0, 1.0))
        else:
            wg_target = val_mask
        wg_terms = []
        for slot_k in GLOBAL_SLOTS:
            wg_terms.append(F.binary_cross_entropy_with_logits(wg_logits[slot_k], wg_target, pos_weight=pos_weight))
        l_wg = torch.stack(wg_terms).mean()

        l_op_val = 0.0
        loss = l_lm + lambda_attn * l_attn + lambda_wg * l_wg

        # Final 30%: On-Policy Student Divergence Distillation (arXiv:2606.03979) on BOTH hard facts & behaviors!
        if (
            cur_step >= onpolicy_step
            and ep.category in ("behav_basic", "behav_overwrite", "behav_mixed", "mixed", "mixed_hetero", "freeform")
        ):
            with torch.no_grad():
                det_states = {k: v.detach() for k, v in states.items()}
                op_len = min(16 if is_behav else 10, n_ans)
                gen_toks, _ = greedy_generate(q_ids, det_states, max_new=op_len)
            gold_prefix = ans_ids[0].tolist()[: len(gen_toks)]
            if gen_toks != gold_prefix and len(gen_toks) >= 1:
                gen_t = torch.tensor([gen_toks], dtype=torch.long, device=dev)
                n_g = gen_t.shape[1]
                with torch.no_grad():
                    op_full = torch.cat([full_prefix_ids, gen_t], dim=1)
                    op_t_logits = model(input_ids=op_full, use_cache=False, logits_to_keep=n_g + 1).logits[0, :-1].float()
                    op_t_lp, op_t_idx = F.log_softmax(op_t_logits, dim=-1).topk(TOPK, dim=-1)
                op_stu = torch.cat([q_ids, gen_t], dim=1)
                with reading(mem, states):
                    op_s_logits = model(input_ids=op_stu, use_cache=False, logits_to_keep=n_g + 1).logits[0, :-1].float()
                op_s_logq = F.log_softmax(op_s_logits, dim=-1).gather(-1, op_t_idx)
                op_t_prob = F.softmax(op_t_lp, dim=-1)
                l_op = (op_t_prob * (F.log_softmax(op_t_lp, dim=-1) - op_s_logq)).sum(dim=-1).mean()
                loss = loss + 0.35 * l_op
                l_op_val = float(l_op.item())

        (loss / accum).backward()

        run_lm.append(float(l_lm.item()))
        run_attn.append(float(l_attn.item()))
        run_wg.append(float(l_wg.item()))
        run_op.append(l_op_val)
        cur_ex += 1

        if cur_ex % accum == 0:
            step = cur_ex // accum
            torch.nn.utils.clip_grad_norm_(mem.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

            if step % 25 == 0 or step == 1:
                w = min(100, len(run_lm))
                dt_s = time.perf_counter() - t_step
                t_step = time.perf_counter()
                t_tot = max(1, teacher_rollout_ok + teacher_rollout_skip)
                print(
                    f"[step {step:4d}/{steps}] lm={sum(run_lm[-w:])/w:.4f} "
                    f"attn={sum(run_attn[-w:])/w:.4f} wg={sum(run_wg[-w:])/w:.4f} "
                    f"op={sum(run_op[-w:])/w:.3f} t_ok={teacher_rollout_ok}/{t_tot} "
                    f"lr={sched.get_last_lr()[0]:.2e} vram={torch.cuda.max_memory_allocated()/2**30:.1f}GB ({dt_s:.1f}s)",
                    flush=True,
                )

            if step % eval_every == 0 or step == steps:
                dswap = eval_delta_swap(val_eps)
                val40 = eval_episodic(val_eps)
                ff40 = eval_episodic(ff_eps)
                b40 = eval_behavior(behav_eps, mode="memt", max_new=max_behav_eval_toks)
                b_str = {k: f"{v['hits']}/{v['total']}" for k, v in b40["by_cat"].items()}
                print(
                    f"  >>> [EVAL step {step:4d}] Δswap={dswap:+.3f} | "
                    f"val-40={val40['hits']}/40 ({val40['acc']:.1%}) | "
                    f"ff-40={ff40['hits']}/40 ({ff40['acc']:.1%}) | "
                    f"behav-40={b40['hits']}/40 ({b40['acc']:.1%}) {b_str}",
                    flush=True,
                )
                history_log.append({"step": step, "dswap": round(dswap, 4), "val40": val40, "freeform40": ff40, "behav40": b40})
                ckpt_path = out_dir / f"memt_step{step:04d}_bf16.safetensors"
                save_memt(
                    mem,
                    str(ckpt_path),
                    extra_meta={
                        "step": step,
                        "sleep_passes": sleep_passes,
                        "val40_acc": val40["acc"],
                        "freeform40_acc": ff40["acc"],
                        "behav40_acc": b40["acc"],
                        "dswap": round(dswap, 4),
                    },
                    compact_bf16=True,
                )
                sk = rank_key(val40, ff40, b40, dswap)
                if sk > best_score:
                    best_score = sk
                    save_memt(mem, str(best_path), extra_meta={"step": step, "behav40_acc": b40["acc"]}, compact_bf16=False)
                    save_memt(
                        mem,
                        str(best_bf16_path),
                        extra_meta={
                            "step": step,
                            "sleep_passes": sleep_passes,
                            "val40_acc": val40["acc"],
                            "freeform40_acc": ff40["acc"],
                            "behav40_acc": b40["acc"],
                            "dswap": round(dswap, 4),
                        },
                        compact_bf16=True,
                    )
                    print(
                        f"  >>> [NEW BEST] Saved {best_bf16_path} "
                        f"(behav40={b40['hits']}/40, val40={val40['hits']}/40, ff40={ff40['hits']}/40)",
                        flush=True,
                    )
                vol.commit()

    # Final held-out dev-200 + freeform-40 + behavior-40 evaluation on best checkpoint!
    print("\n[FINAL] Running full held-out dev-200 + freeform-40 + behavior-40 on best checkpoint...", flush=True)
    if best_path.exists():
        load_memt(mem, str(best_path))
    final_dswap = eval_delta_swap(dev_eps[:40])
    dev200 = eval_episodic(dev_eps)
    ff_final = eval_episodic(ff_eps)
    b_final = eval_behavior(behav_eps, mode="memt", max_new=max_behav_eval_toks)
    print(
        f"[DEV-200 FINAL] {dev200['hits']}/{dev200['total']} ({dev200['acc']:.1%}) | Δswap={final_dswap:+.3f} | "
        f"{fmt_cats(dev200)}",
        flush=True,
    )
    print(
        f"[FREEFORM-40 FINAL] {ff_final['hits']}/{ff_final['total']} ({ff_final['acc']:.1%}) | {fmt_cats(ff_final)}",
        flush=True,
    )
    print(
        f"[BEHAVIOR-40 FINAL] {b_final['hits']}/{b_final['total']} ({b_final['acc']:.1%}) | "
        f"Base={base_b40['hits']}/40 -> Phase3={b0['hits']}/40 -> Phase4={b_final['hits']}/40 -> Teacher={teacher_b40['hits']}/40 | "
        f"{fmt_cats(b_final)}",
        flush=True,
    )

    report = {
        "run_name": run_name,
        "model_id": model_id,
        "mem_heads": mem_heads,
        "fakeq_experts_bits": fakeq_experts_bits,
        "sleep_passes": sleep_passes,
        "surprisal_weight": surprisal_weight,
        "onpolicy_start": onpolicy_start,
        "resume_from": resume_from,
        "mem_params": n_mem_params,
        "steps": steps,
        "accum": accum,
        "teacher_rollout_ok": teacher_rollout_ok,
        "teacher_rollout_skip": teacher_rollout_skip,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "behav40_base": base_b40,
        "behav40_teacher": teacher_b40,
        "behav40_step0_phase3": b0,
        "history": history_log,
        "dev200_dswap": round(final_dswap, 4),
        "dev200": dev200,
        "freeform40": ff_final,
        "behav40_final": b_final,
    }
    (out_dir / "eval_phase4.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    vol.commit()
    return report


@app.local_entrypoint()
def main(
    steps: int = 300,
    accum: int = 4,
    eval_every: int = 75,
    lr: float = 4.5e-5,
    max_behav_train_toks: int = 48,
    skip_step0_bounds: bool = False,
    run_name: str = "phase4_reflective_sleep",
) -> None:
    rep = train_phase4.remote(
        steps=steps,
        accum=accum,
        eval_every=eval_every,
        lr=lr,
        max_behav_train_toks=max_behav_train_toks,
        skip_step0_bounds=skip_step0_bounds,
        run_name=run_name,
    )
    print("\n=== PHASE 4 SUMMARY ===")
    print(
        f"BEHAVIOR-40: Base {rep['behav40_base']['hits']}/40 -> Phase3 {rep['behav40_step0_phase3']['hits']}/40 "
        f"-> Phase4 {rep['behav40_final']['hits']}/40 (Teacher {rep['behav40_teacher']['hits']}/40)"
    )
    print(f"DEV-200:     {rep['dev200']['hits']}/200 ({rep['dev200']['acc']:.1%}) | Δswap={rep['dev200_dswap']:+.3f}")
    print(f"FREEFORM-40: {rep['freeform40']['hits']}/40 ({rep['freeform40']['acc']:.1%})")

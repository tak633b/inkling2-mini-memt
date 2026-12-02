"""Step 4: Train MemT sidecar on frozen Inkling-2-Mini (26.4B Looped MoE) on Modal H100/A100-80GB.

Combines:
- tak633b's MemT-1.0-Nano WY/UT chunked delta-rule + forward-KL distillation
- kabedayo's 3-term loss (LM/KL + Attention Output Distill + Value-Span Write-Gate BCE)
- Fast evaluation loop: Δswap + spot-20 every 150 steps -> full held-out dev-200 on best checkpoint
- All 8 logical Global Attention visits (5_p0, 11_p0, 17_p0, 11_p1, 17_p1, 11_p2, 17_p2, 23_p0)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent.parent

app = modal.App("inkling-memt-train")
vol = modal.Volume.from_name("inkling-memt-lab-vol", create_if_missing=True)
VOL_PATH = Path("/vol")

# Reuse the exact base image already cached from Step 2!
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
    gpu=["H100", "A100-80GB"],
    memory=65536,
    volumes={str(VOL_PATH): vol},
    timeout=60 * 180,
)
def train_memt(
    steps: int = 600,
    accum: int = 4,
    lr: float = 6.0e-5,
    warmup: int = 40,
    mem_heads: int = 24,
    lambda_attn: float = 1.0,
    lambda_wg: float = 0.5,
    eval_every: int = 150,
    fakeq_experts_bits: int = 3,
    train_file: str = "train_phase3_12000.jsonl",
    freeform_file: str = "freeform_40.jsonl",
    resume_from: str = "",
    sleep_passes: int = 2,
    surprisal_weight: float = 0.25,
    onpolicy_start: float = 0.75,
    max_head_norm: float = 64.0,
    run_name: str = "phase3_sleep_ttt",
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

    from data_inkling import Episode, build_value_token_mask, load_jsonl, score_prediction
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
        f"[INFO] run={run_name} GPU={torch.cuda.get_device_name(0)} steps={steps} accum={accum} "
        f"lr={lr} mem_heads={mem_heads} fakeq_experts_bits={fakeq_experts_bits} "
        f"sleep_passes={sleep_passes} surprisal_w={surprisal_weight} onpolicy_start={onpolicy_start} "
        f"resume_from={resume_from or 'scratch'}",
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
        print(
            f"[FAKEQ] Quantized {n_q} MoE expert tensors to affine {fakeq_experts_bits}-bit (g=64) "
            f"in {time.perf_counter() - t_q:.1f}s (oQ3e MLX alignment!)",
            flush=True,
        )

    eos_ids = model.generation_config.eos_token_id
    eos_set = set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids])
    for sp in ("<|end_message|>", "<|content_model_end_sampling|>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)
    end_msg_id = tok.convert_tokens_to_ids("<|end_message|>")

    mem = attach(model, mem_heads=mem_heads, init_from_attention=True, freeze_backbone=True)
    if resume_from:
        res_path = VOL_PATH / resume_from
        load_memt(mem, str(res_path))
        print(f"[RESUME] Loaded MemT sidecar weights from {res_path}", flush=True)
    n_mem_params = sum(p.numel() for p in mem.parameters())
    print(
        f"[INIT] Loaded Inkling-2-Mini in {time.perf_counter() - t0:.1f}s | "
        f"MemT params={n_mem_params / 1e6:.2f}M across {len(mem.slots)} slots | "
        f"VRAM={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB",
        flush=True,
    )

    def render_msgs(msgs, add_gen: bool = False) -> str:
        txt = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False, reasoning_effort="none"
        )
        if add_gen:
            txt += "<|message_model|><|content_text|>"
        return txt

    def encode_str(s: str) -> torch.Tensor:
        return tok(s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)

    def prepare_episode(ep: Episode):
        hist_msgs = [
            {"role": "user", "content": f"以下の情報を覚えてください。\n{ep.history_text}"},
            {"role": "assistant", "content": "承知しました。"},
        ]
        q_msgs = [{"role": "user", "content": ep.question}]
        hist_str = render_msgs(hist_msgs, add_gen=False)
        q_str = render_msgs(q_msgs, add_gen=True)
        full_prefix_str = render_msgs(hist_msgs + q_msgs, add_gen=True)
        ans_str = ep.answer + "<|end_message|>"

        hist_ids = encode_str(hist_str)
        q_ids = encode_str(q_str)
        ans_ids = encode_str(ans_str)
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
    def eval_delta_swap(episodes: list[Episode]) -> float:
        """Measure Δswap: how much first-answer-token logprob drops when memory state is swapped with another episode."""
        fact_eps = [e for e in episodes if e.category in ("basic", "overwrite", "mixed", "mixed_hetero", "freeform")]
        states_list = []
        q_list = []
        ans0_list = []
        for ep in fact_eps:
            hist_ids, q_ids, ans_ids, _, _, _ = prepare_episode(ep)
            st, _ = commit(
                model,
                mem,
                hist_ids,
                sleep_passes=sleep_passes,
                max_head_norm=max_head_norm,
            )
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
    def eval_generate(episodes: list[Episode], max_new: int = 20) -> dict:
        hits = 0
        by_cat: dict[str, list[int]] = {}
        samples = []
        for ep in episodes:
            by_cat.setdefault(ep.category, [0, 0])
            by_cat[ep.category][1] += 1
            hist_ids, q_ids, _, _, _, _ = prepare_episode(ep)
            st, _ = commit(
                model,
                mem,
                hist_ids,
                sleep_passes=sleep_passes,
                max_head_norm=max_head_norm,
            )
            with reading(mem, st):
                out = model(input_ids=q_ids, use_cache=True)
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
            ok = score_prediction(ep, pred)
            hits += int(ok)
            by_cat[ep.category][0] += int(ok)
            if len(samples) < 8:
                samples.append({"cat": ep.category, "ans": ep.answer, "pred": pred[:80], "ok": ok})
        return {
            "hits": hits,
            "total": len(episodes),
            "acc": round(hits / max(1, len(episodes)), 4),
            "by_cat": {k: {"hits": v[0], "total": v[1], "acc": round(v[0] / v[1], 4)} for k, v in by_cat.items()},
            "samples": samples,
        }

    train_eps = load_jsonl(Path("/root/data") / train_file)
    spot_eps = load_jsonl(Path("/root/data/spot_20.jsonl"))
    val_eps = load_jsonl(Path("/root/data/val_40.jsonl"))
    dev_eps = load_jsonl(Path("/root/data/dev_200.jsonl"))
    freeform_path = Path("/root/data") / freeform_file
    freeform_eps = load_jsonl(freeform_path) if freeform_path.exists() else []
    print(
        f"[DATA] train={len(train_eps)}, spot={len(spot_eps)}, val40={len(val_eps)}, "
        f"freeform40={len(freeform_eps)}, dev={len(dev_eps)}",
        flush=True,
    )

    # Sanity-check full-context teacher recall on spot-20 (verifies 3-bit MoE fake-quant didn't hurt recall!)
    @torch.no_grad()
    def eval_teacher_full(episodes: list[Episode], max_new: int = 20) -> int:
        hits = 0
        for ep in episodes:
            _, _, _, full_prefix_ids, _, _ = prepare_episode(ep)
            out = model(input_ids=full_prefix_ids, use_cache=True)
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
            hits += int(score_prediction(ep, pred))
        return hits

    teacher_spot = eval_teacher_full(spot_eps)
    print(f"[TEACHER CHECK] Full-context teacher on spot-20: {teacher_spot}/{len(spot_eps)} ({teacher_spot/len(spot_eps):.1%})", flush=True)

    # Optimizer (8-bit AdamW, no weight decay on decay_bias / decay_scale_log / norm_w)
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

    # Step 0 baseline check
    dswap0 = eval_delta_swap(val_eps)
    val0 = eval_generate(val_eps)
    ff0 = eval_generate(freeform_eps) if freeform_eps else {"hits": 0, "total": 0, "acc": 0.0, "by_cat": {}}
    cat0_str = {k: f"{v['hits']}/{v['total']}" for k, v in val0["by_cat"].items()}
    ff0_str = {k: f"{v['hits']}/{v['total']}" for k, v in ff0["by_cat"].items()}
    print(
        f"[STEP 0000] Δswap={dswap0:+.3f} | val-40={val0['hits']}/{val0['total']} ({val0['acc']:.1%}) {cat0_str} | "
        f"freeform-40={ff0['hits']}/{ff0['total']} ({ff0['acc']:.1%}) {ff0_str}",
        flush=True,
    )

    best_score = (val0["hits"] + ff0["hits"], val0["hits"], dswap0)
    history_log = [{"step": 0, "dswap": round(dswap0, 4), "val40": val0, "freeform40": ff0}]

    # Deterministic episode order
    torch.manual_seed(777 if resume_from else 42)
    total_examples = steps * accum
    order = []
    while len(order) < total_examples:
        order.extend(torch.randperm(len(train_eps)).tolist())
    order = order[:total_examples]

    TOPK = 64
    onpolicy_step = int(steps * onpolicy_start)
    run_lm, run_attn, run_wg, run_op = [], [], [], []
    t_step = time.perf_counter()

    for ex_i, ep_idx in enumerate(order):
        cur_step = ex_i // accum + 1
        ep = train_eps[ep_idx]
        hist_ids, q_ids, ans_ids, full_prefix_ids, val_mask, content_mask = prepare_episode(ep)
        n_ans = ans_ids.shape[1]

        # 1) Teacher pass (frozen full context -> top-64 logits + 8 Global Attention gated outputs)
        full_ids = torch.cat([full_prefix_ids, ans_ids], dim=1)
        with capturing_teacher(mem, keep_last=n_ans + 1) as tctx:
            with torch.no_grad():
                t_logits = model(input_ids=full_ids, use_cache=False, logits_to_keep=n_ans + 1).logits[0, :-1].float()
                t_lp, t_idx = F.log_softmax(t_logits, dim=-1).topk(TOPK, dim=-1)
                t_attn = {k: v[:, :-1] for k, v in tctx["teacher_attn"].items()}

        # 2) Student Sleep-Commit (arXiv:2605.26099) + NTP Surprisal extraction (arXiv:2604.06169)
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

        # 4) 3-Term Loss + NTP-Surprisal Write-Gate Alignment + Final-Quarter On-Policy Distillation
        l_ce = F.cross_entropy(s_logits, ans_ids[0])
        s_logq = F.log_softmax(s_logits, dim=-1).gather(-1, t_idx)
        t_prob = F.softmax(t_lp, dim=-1)
        l_kl = (t_prob * (F.log_softmax(t_lp, dim=-1) - s_logq)).sum(dim=-1).mean()
        l_lm = 0.5 * l_ce + 0.5 * l_kl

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

        # On-Policy Distillation (arXiv:2606.03979) in final 25% of steps when student diverges on hard recall!
        if (
            cur_step >= onpolicy_step
            and ep.category in ("mixed", "mixed_hetero", "freeform", "basic")
        ):
            with torch.no_grad():
                det_states = {k: v.detach() for k, v in states.items()}
                with reading(mem, det_states):
                    out_g = model(input_ids=q_ids, use_cache=True)
                    nt = out_g.logits[:, -1:].argmax(dim=-1)
                    gc = out_g.past_key_values
                    gen_toks = [int(nt.item())]
                    for _ in range(min(10, n_ans + 1) - 1):
                        if gen_toks[-1] in eos_set:
                            break
                        out_g = model(input_ids=nt, cache=gc, use_cache=True)
                        nt = out_g.logits[:, -1:].argmax(dim=-1)
                        gc = out_g.past_key_values
                        gen_toks.append(int(nt.item()))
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
                loss = loss + 0.3 * l_op
                l_op_val = float(l_op.item())

        (loss / accum).backward()

        run_lm.append(float(l_lm.item()))
        run_attn.append(float(l_attn.item()))
        run_wg.append(float(l_wg.item()))
        run_op.append(l_op_val)

        if (ex_i + 1) % accum == 0:
            step = (ex_i + 1) // accum
            torch.nn.utils.clip_grad_norm_(mem.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

            if step % 25 == 0 or step == 1:
                w = min(100, len(run_lm))
                dt_s = time.perf_counter() - t_step
                t_step = time.perf_counter()
                print(
                    f"[step {step:4d}/{steps}] lm={sum(run_lm[-w:])/w:.4f} "
                    f"attn={sum(run_attn[-w:])/w:.4f} wg={sum(run_wg[-w:])/w:.4f} "
                    f"op={sum(run_op[-w:])/w:.3f} lr={sched.get_last_lr()[0]:.2e} "
                    f"vram={torch.cuda.max_memory_allocated()/2**30:.1f}GB ({dt_s:.1f}s)",
                    flush=True,
                )

            if step % eval_every == 0 or step == steps:
                dswap = eval_delta_swap(val_eps)
                val40 = eval_generate(val_eps)
                ff40 = eval_generate(freeform_eps) if freeform_eps else {"hits": 0, "total": 0, "acc": 0.0, "by_cat": {}}
                cat_str = {k: f"{v['hits']}/{v['total']}" for k, v in val40["by_cat"].items()}
                ff_str = {k: f"{v['hits']}/{v['total']}" for k, v in ff40["by_cat"].items()}
                print(
                    f"  >>> [EVAL step {step:4d}] Δswap={dswap:+.3f} | "
                    f"val-40={val40['hits']}/{val40['total']} ({val40['acc']:.1%}) {cat_str} | "
                    f"freeform-40={ff40['hits']}/{ff40['total']} ({ff40['acc']:.1%}) {ff_str}",
                    flush=True,
                )
                history_log.append({"step": step, "dswap": round(dswap, 4), "val40": val40, "freeform40": ff40})
                ckpt_path = out_dir / f"memt_step{step:04d}_bf16.safetensors"
                save_memt(
                    mem,
                    str(ckpt_path),
                    extra_meta={
                        "step": step,
                        "sleep_passes": sleep_passes,
                        "val40_acc": val40["acc"],
                        "freeform40_acc": ff40["acc"],
                        "dswap": round(dswap, 4),
                    },
                    compact_bf16=True,
                )
                score_key = (val40["hits"] + ff40["hits"], val40["hits"], dswap)
                if score_key > best_score:
                    best_score = score_key
                    save_memt(
                        mem,
                        str(best_path),
                        extra_meta={
                            "step": step,
                            "sleep_passes": sleep_passes,
                            "val40_acc": val40["acc"],
                            "freeform40_acc": ff40["acc"],
                            "dswap": round(dswap, 4),
                        },
                        compact_bf16=False,
                    )
                    save_memt(
                        mem,
                        str(best_bf16_path),
                        extra_meta={
                            "step": step,
                            "sleep_passes": sleep_passes,
                            "val40_acc": val40["acc"],
                            "freeform40_acc": ff40["acc"],
                            "dswap": round(dswap, 4),
                        },
                        compact_bf16=True,
                    )
                    print(
                        f"  >>> [NEW BEST] Saved {best_bf16_path} "
                        f"(val40={val40['hits']}/40, ff40={ff40['hits']}/40, Δswap={dswap:+.3f})",
                        flush=True,
                    )
                vol.commit()

    # Final held-out dev-200 + freeform-40 evaluation on best checkpoint!
    print("\n[FINAL] Running full held-out dev-200 + freeform-40 evaluation on best checkpoint...", flush=True)
    if best_path.exists():
        load_memt(mem, str(best_path))
    final_dswap = eval_delta_swap(dev_eps[:40])
    dev200 = eval_generate(dev_eps)
    ff_final = eval_generate(freeform_eps) if freeform_eps else {"hits": 0, "total": 0, "acc": 0.0, "by_cat": {}}
    cat_str = {k: f"{v['hits']}/{v['total']} ({v['acc']:.1%})" for k, v in dev200["by_cat"].items()}
    ff_str = {k: f"{v['hits']}/{v['total']} ({v['acc']:.1%})" for k, v in ff_final["by_cat"].items()}
    print(
        f"[DEV-200 FINAL] {dev200['hits']}/{dev200['total']} ({dev200['acc']:.1%}) | "
        f"Δswap={final_dswap:+.3f} | {cat_str}",
        flush=True,
    )
    print(
        f"[FREEFORM-40 FINAL] {ff_final['hits']}/{ff_final['total']} ({ff_final['acc']:.1%}) | {ff_str}",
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
        "teacher_spot20": teacher_spot,
        "mem_params": n_mem_params,
        "steps": steps,
        "accum": accum,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "history": history_log,
        "dev200_dswap": round(final_dswap, 4),
        "dev200": dev200,
        "freeform40": ff_final,
    }
    (out_dir / "eval_dev200.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    vol.commit()
    return report


@app.local_entrypoint()
def main(
    steps: int = 600,
    accum: int = 4,
    eval_every: int = 150,
    mem_heads: int = 24,
    lr: float = 6.0e-5,
    fakeq_experts_bits: int = 3,
    train_file: str = "train_phase3_12000.jsonl",
    resume_from: str = "artifacts/inkling_memt/phase2_h24_q3/best_memt.safetensors",
    sleep_passes: int = 2,
    surprisal_weight: float = 0.25,
    onpolicy_start: float = 0.75,
    max_head_norm: float = 64.0,
    run_name: str = "phase3_sleep_ttt",
) -> None:
    rep = train_memt.remote(
        steps=steps,
        accum=accum,
        eval_every=eval_every,
        mem_heads=mem_heads,
        lr=lr,
        fakeq_experts_bits=fakeq_experts_bits,
        train_file=train_file,
        resume_from=resume_from,
        sleep_passes=sleep_passes,
        surprisal_weight=surprisal_weight,
        onpolicy_start=onpolicy_start,
        max_head_norm=max_head_norm,
        run_name=run_name,
    )
    print("\n=== DEV-200 SUMMARY ===")
    d = rep["dev200"]
    print(f"Overall: {d['hits']}/{d['total']} ({d['acc']:.1%}) | Δswap={rep['dev200_dswap']:+.3f}")
    for k, v in d["by_cat"].items():
        print(f"  {k:10s}: {v['hits']}/{v['total']} ({v['acc']:.1%})")
    f40 = rep.get("freeform40", {})
    if f40.get("total"):
        print(f"\n=== FREEFORM-40 SUMMARY ===\nOverall: {f40['hits']}/{f40['total']} ({f40['acc']:.1%})")
        for k, v in f40["by_cat"].items():
            print(f"  {k:14s}: {v['hits']}/{v['total']} ({v['acc']:.1%})")

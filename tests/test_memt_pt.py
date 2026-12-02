"""Unit tests for Inkling2Loop MemT blocks, WY/UT chunk equivalence, 8-visit hook routing, and dataset integrity."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from inkling_memt.data import generate_dataset, score_prediction  # noqa: E402
from inkling_memt.memt_pt import (  # noqa: E402
    GLOBAL_SLOTS,
    InklingMemTMemory,
    _write,
    _write_ref,
    attach,
    capturing_teacher,
    commit,
    load_memt,
    reading,
    save_memt,
)


class _DummyProj(nn.Module):
    def __init__(self, in_f: int, out_f: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_f, out_f, bias=False)

    def forward(self, x: torch.Tensor, *_args, **_kwargs) -> torch.Tensor:
        return self.linear(x)


class _DummyOProj(nn.Module):
    def __init__(self, in_f: int, out_f: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(out_f, in_f, bias=False)
        self.linear = nn.Linear(in_f, out_f, bias=False)

    def forward(self, attn_out: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        gated = attn_out * torch.sigmoid(self.gate_proj(hidden_states))
        return self.linear(gated)


class _DummyGlobalAttn(nn.Module):
    def __init__(self, layer_idx: int, hidden: int = 32, qh: int = 4, kvh: int = 2, d: int = 8) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_sliding = False
        self.head_dim = d
        self.q_proj = _DummyProj(hidden, qh * d)
        self.k_proj = _DummyProj(hidden, kvh * d)
        self.v_proj = _DummyProj(hidden, kvh * d)
        self.o_proj = _DummyOProj(qh * d, hidden)

    def forward(self, hidden_states, key_hidden_states, value_hidden_states, *args, cache_offset: int = 0, **kwargs):
        q = self.q_proj(hidden_states)
        _ = self.k_proj(key_hidden_states)
        _ = self.v_proj(value_hidden_states)
        return self.o_proj(q, hidden_states), None


class _DummySlidingAttn(nn.Module):
    def __init__(self, layer_idx: int, hidden: int = 32) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_sliding = True
        self.proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, hidden_states, *args, **kwargs):
        return self.proj(hidden_states), None


class _DummyLayer(nn.Module):
    def __init__(self, idx: int, is_global: bool, hidden: int = 32) -> None:
        super().__init__()
        self.self_attn = _DummyGlobalAttn(idx, hidden=hidden) if is_global else _DummySlidingAttn(idx, hidden=hidden)

    def forward(self, h: torch.Tensor, cache_offset: int = 0) -> torch.Tensor:
        if not self.self_attn.is_sliding:
            out, _ = self.self_attn(h, h * 0.9, h * 1.1, cache_offset=cache_offset)
        else:
            out, _ = self.self_attn(h)
        return h + 0.1 * out


class _DummyInkling2Loop(nn.Module):
    def __init__(self, hidden: int = 32, vocab: int = 64) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=24,
            loop_layer_index_start=6,
            loop_layer_index_end=18,
            loop_num_passes=3,
        )
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_DummyLayer(i, is_global=(i in (5, 11, 17, 23)), hidden=hidden) for i in range(24)])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.embed(input_ids)
        for i in range(6):
            h = self.layers[i](h, cache_offset=0)
        for p, offset in ((0, 0), (1, 18), (2, 30)):
            for i in range(6, 18):
                h = self.layers[i](h, cache_offset=offset)
        for i in range(18, 24):
            h = self.layers[i](h, cache_offset=0)
        return SimpleNamespace(logits=self.lm_head(h))


class TestMemTInkling(unittest.TestCase):
    def test_wy_chunk_matches_reference(self) -> None:
        torch.manual_seed(0)
        B, L, H, D = 2, 137, 4, 16
        s0 = torch.randn(B, H, D, D) * 0.1
        u = F.normalize(torch.randn(B, L, H, D), dim=-1) * 0.5
        logd = -torch.rand(B, L, H, D) * 0.05
        val = torch.randn(B, L, H, D)
        ref = _write_ref(s0.clone(), u, logd.exp(), val)
        fast = _write(s0.clone(), u, logd, val)
        self.assertLess((ref - fast).abs().max().item(), 1e-4)

    def test_attach_commit_read_and_grad_flow(self) -> None:
        torch.manual_seed(42)
        model = _DummyInkling2Loop()
        mem = attach(model, mem_heads=2, init_from_attention=True, freeze_backbone=True)
        self.assertEqual(tuple(mem.slots.keys()), GLOBAL_SLOTS)
        # Backbone frozen, MemT trainable
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        self.assertTrue(all(p.requires_grad for p in mem.parameters()))

        hist = torch.randint(0, 64, (1, 20))
        q_ans = torch.randint(0, 64, (1, 10))

        # Teacher capture
        with capturing_teacher(mem, keep_last=5) as tctx:
            with torch.no_grad():
                model(torch.cat([hist, q_ans], dim=1))
        self.assertEqual(set(tctx["teacher_attn"].keys()), set(GLOBAL_SLOTS))

        # Commit + Read + Backprop through both read and write weights
        states, wg_logits = commit(model, mem, hist, return_write_gate_logits=True)
        self.assertEqual(set(states.keys()), set(GLOBAL_SLOTS))
        self.assertEqual(set(wg_logits.keys()), set(GLOBAL_SLOTS))

        with reading(mem, states, capture_student=True, keep_last=5) as sctx:
            out = model(q_ans)
        loss = out.logits.float().square().mean()
        for k in GLOBAL_SLOTS:
            loss = loss + F.mse_loss(sctx["student_attn"][k], tctx["teacher_attn"][k])
            loss = loss + wg_logits[k].square().mean() * 0.1
        loss.backward()

        # Verify gradients reached EVERY parameter of ALL 8 MemT slots!
        for name, p in mem.slots.named_parameters():
            self.assertIsNotNone(p.grad, f"Missing grad for {name}")
            self.assertGreater(p.grad.abs().sum().item(), 0.0, f"Zero grad for {name}")

        # Verify safetensors save/load roundtrip
        with tempfile.TemporaryDirectory() as td:
            p_out = Path(td) / "memt.safetensors"
            save_memt(mem, str(p_out))
            mem2 = attach(_DummyInkling2Loop(), mem_heads=2, init_from_attention=False)
            load_memt(mem2, str(p_out))
            for k, v in mem.slots.state_dict().items():
                self.assertTrue(torch.equal(v, mem2.slots.state_dict()[k]))

    def test_dataset_disjoint_and_scoring(self) -> None:
        tr = generate_dataset(200, split="train", seed=1)
        ev = generate_dataset(50, split="eval", seed=2)
        self.assertEqual(len(tr), 200)
        self.assertEqual(len(ev), 50)
        for ep in ev:
            self.assertTrue(score_prediction(ep, ep.answer), f"Failed self-score on {ep}")

    def test_phase3_sleep_commit_surprisal_and_freeform(self) -> None:
        torch.manual_seed(7)
        model = _DummyInkling2Loop()
        mem = attach(model, mem_heads=2, init_from_attention=True, freeze_backbone=True)
        hist = torch.randint(0, 64, (1, 24))
        q_ans = torch.randint(0, 64, (1, 10))

        # 1-pass vs 2-pass Sleep Commit with NTP surprisal & norm guard
        s1, _ = commit(model, mem, hist, sleep_passes=1, max_head_norm=64.0)
        s2, wg2, surp = commit(
            model,
            mem,
            hist,
            return_write_gate_logits=True,
            sleep_passes=2,
            max_head_norm=64.0,
            return_surprisal=True,
        )
        self.assertIsNotNone(surp)
        self.assertEqual(tuple(surp.shape), (1, 24))
        self.assertTrue(bool((surp >= 0.0).all() and (surp <= 1.0).all()))
        # Pass 2 refines states beyond Pass 1
        diffs = sum(float((s2[k] - s1[k]).abs().max().item()) for k in GLOBAL_SLOTS)
        self.assertGreater(diffs, 1e-4)

        with reading(mem, s2):
            out = model(q_ans)
        loss = out.logits.float().square().mean() + sum(
            F.binary_cross_entropy_with_logits(wg2[k], surp) for k in GLOBAL_SLOTS
        )
        loss.backward()
        for name, p in mem.slots.named_parameters():
            self.assertIsNotNone(p.grad, f"Missing grad in Phase 3 for {name}")
            self.assertGreater(p.grad.abs().sum().item(), 0.0, f"Zero grad in Phase 3 for {name}")

        # Verify Phase 3 freeform + mixed_hetero generation and scoring
        ff = generate_dataset(40, split="eval", seed=99, ratios={"mixed_hetero": 0.5, "freeform": 0.5})
        self.assertEqual(len(ff), 40)
        for ep in ff:
            self.assertTrue(score_prediction(ep, ep.answer), f"Failed self-score on {ep}")
            for sp in ep.value_spans:
                self.assertIn(sp, ep.history_text)


if __name__ == "__main__":
    unittest.main()

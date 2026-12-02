"""MemT-for-Inkling2Loop: Persistent memory blocks attached to Inkling-2-Mini's 8 logical Global Attention visits.

Key architectural properties verified by Step 1 Layer-Ablation Probe (95.0% recall on Global8_Only vs 95.0% Full_All48):
- Inkling-2-Mini has 24 physical layers (layers 6..17 looped 3x -> 48 visits).
- Exactly 4 physical Global Attention layers (5, 11, 17, 23) execute across 8 logical visits:
    slot_key = f"{phys_layer}_p{pass_idx}"
    GLOBAL_SLOTS = ("5_p0", "11_p0", "17_p0", "11_p1", "17_p1", "11_p2", "17_p2", "23_p0")
- Each Global Attention layer receives 3 Attention-Residual input streams (xq, xk, xv):
    * xq (hidden_states)       -> q_proj, o_proj.gate_proj  --> MemT read (q, g)
    * xk (key_hidden_states)   -> k_proj                    --> MemT write key/erase/forget (k, b, f)
    * xv (value_hidden_states) -> v_proj                    --> MemT write value/write-gate (v, w)
- Readout injects directly before `attn.o_proj.linear` (after `sigmoid(gate)`), matching MLX `Inkling2Attention.output`.
- Write rule is MemTensor MemT-1.0-Nano WY/UT chunked gated delta rule (100% bit-compatible with MLX `gated_delta_kernel`).
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

# Canonical ordering shared between PyTorch (transformers) and Apple Silicon MLX (oMLX inkling2)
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

# PyTorch Inkling2LoopTextModel cache_offset -> loop pass index
# (pass 0: offset=0; pass 1: offset=18 = 24-6; pass 2: offset=30 = 36-6)
CACHE_OFFSET_TO_PASS: Dict[int, int] = {0: 0, 18: 1, 30: 2}

STEP = 64
SOFTCAP = 2.0
FAST_LOGD = 60.0


def _l2(x: torch.Tensor) -> torch.Tensor:
    return x.float() * torch.rsqrt(x.float().square().sum(-1, keepdim=True) + 1e-6)


def _write_ref(s: torch.Tensor, u: torch.Tensor, decay: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
    """Token-by-token reference gated delta rule (for unit tests against _write_chunk)."""
    for i in range(u.shape[1]):
        ui = u[:, i]  # [B, H, dk]
        s = s * decay[:, i].unsqueeze(-1)
        erase = (ui.unsqueeze(-1) * s).sum(-2)  # [B, H, dv]
        s = s + ui.unsqueeze(-1) * (val[:, i] - erase).unsqueeze(-2)
    return s


def _write_chunk(s: torch.Tensor, u: torch.Tensor, logd: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
    """WY/UT chunked gated delta update. s: [B,H,dk,dv], u/logd/val: [B,C,H,d]."""
    u, g, val = (t.transpose(1, 2) for t in (u, logd.cumsum(1), val))  # [B, H, C, d]
    C = u.shape[2]
    if bool(g[:, :, -1].min() > -FAST_LOGD):
        gm = g[:, :, C // 2 : C // 2 + 1]
        A = ((u * (g - gm).exp()) @ (u * (gm - g).exp()).transpose(-1, -2)).tril(-1)
    else:
        low = torch.ones(C, C, dtype=torch.bool, device=u.device).tril(-1)
        E = (g.unsqueeze(-2) - g.unsqueeze(-3)).masked_fill(~low.unsqueeze(-1), float("-inf")).exp()
        A = torch.einsum("bhtk,bhik,bhtik->bhti", u, u, E)
    eye = torch.eye(C, dtype=u.dtype, device=u.device)
    delta = torch.linalg.solve_triangular(eye + A, val - (u * g.exp()) @ s, upper=False, unitriangular=True)
    gl = g[:, :, -1:]
    return s * gl.transpose(-1, -2).exp() + (u * (gl - g).exp()).transpose(-1, -2) @ delta


def _write(s: torch.Tensor, u: torch.Tensor, logd: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
    for i0 in range(0, u.shape[1], STEP):
        seg = (s, u[:, i0 : i0 + STEP], logd[:, i0 : i0 + STEP], val[:, i0 : i0 + STEP])
        s = checkpoint(_write_chunk, *seg, use_reentrant=False) if torch.is_grad_enabled() else _write_chunk(*seg)
    return s


def _rep_heads(t: torch.Tensor, r: int, d: int) -> torch.Tensor:
    if r == 1:
        return t
    return t.reshape(-1, d, *t.shape[1:]).repeat_interleave(r, dim=0).reshape(-1, *t.shape[1:])


class InklingMemTMemory(nn.Module):
    """Single-visit MemT block tailored to Inkling-2-Mini's 3-stream (xq, xk, xv) Global Attention.

    Weights are split cleanly by input stream so init_from_attention matches each AttnRes subspace:
      - read_proj  (on xq): [q (qh*d), g (d)]
      - key_proj   (on xk): [k (h*d), b (h*d), f (d)]
      - val_proj   (on xv): [v (h*d), w (h*d)]
      - f_down:    Linear(d, h*d, bias=False)
      - g_down:    Linear(d, qh*d, bias=False)
      - decay_bias:      [h*d]
      - decay_scale_log: [h]
      - norm_w:          [d]
    """

    def __init__(
        self,
        hidden: int = 2304,
        q_heads: int = 24,
        mem_heads: int = 8,
        head_dim: int = 128,
        eps: float = 1e-6,
        read_scale: float = 1.0,
    ) -> None:
        super().__init__()
        assert q_heads % mem_heads == 0, f"q_heads={q_heads} must be divisible by mem_heads={mem_heads}"
        self.hidden = hidden
        self.qh = q_heads
        self.h = mem_heads
        self.d = head_dim
        self.eps = eps
        self.read_scale = read_scale

        qw = q_heads * head_dim
        kw = mem_heads * head_dim
        self.qw, self.kw = qw, kw

        self.read_proj = nn.Linear(hidden, qw + head_dim, bias=False)
        self.key_proj = nn.Linear(hidden, kw + kw + head_dim, bias=False)
        self.val_proj = nn.Linear(hidden, kw + kw, bias=False)

        self.f_down = nn.Linear(head_dim, kw, bias=False)
        self.g_down = nn.Linear(head_dim, qw, bias=False)
        self.decay_bias = nn.Parameter(torch.empty(kw))
        self.decay_scale_log = nn.Parameter(torch.zeros(mem_heads))
        self.norm_w = nn.Parameter(torch.full((head_dim,), read_scale))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        qw, kw, d = self.qw, self.kw, self.d
        # Q / K / V default Xavier (overwritten by init_from_attention when attached)
        nn.init.xavier_uniform_(self.read_proj.weight[:qw], gain=2**-2.5)
        nn.init.normal_(self.read_proj.weight[qw:], std=0.02)

        nn.init.xavier_uniform_(self.key_proj.weight[:kw], gain=2**-2.5)
        nn.init.normal_(self.key_proj.weight[kw:], std=0.02)

        nn.init.xavier_uniform_(self.val_proj.weight[:kw], gain=2**-2.5)
        # Initialize write-gate projection w from erase projection b (MemT-Nano B.2)
        self.val_proj.weight[kw:].copy_(self.key_proj.weight[kw : 2 * kw])

        nn.init.zeros_(self.f_down.weight)
        nn.init.normal_(self.g_down.weight, std=0.001)
        nn.init.zeros_(self.decay_scale_log)

        # Half-life initialized log-uniformly in [2048, 32768] tokens
        half_life = torch.empty_like(self.decay_bias).uniform_(math.log(2048), math.log(32768)).exp()
        rate = math.log(2) / half_life
        self.decay_bias.copy_(rate + torch.log(-torch.expm1(-rate)))

    @torch.no_grad()
    def init_from_attention(self, attn_mod: nn.Module) -> None:
        """Copy backbone Global Attention Q/K/V weights directly into MemT read/key/val projections."""
        qw, kw, d = self.qw, self.kw, self.d
        wq = attn_mod.q_proj.linear.weight.float()  # [3072, 2304]
        wk = attn_mod.k_proj.linear.weight.float()  # [1024, 2304]
        wv = attn_mod.v_proj.linear.weight.float()  # [1024, 2304]
        kvh = wk.shape[0] // d
        assert self.h % kvh == 0, f"mem_heads={self.h} must be multiple of kv_heads={kvh}"
        rep = self.h // kvh

        self.read_proj.weight[:qw].copy_(wq)
        self.key_proj.weight[:kw].copy_(_rep_heads(wk, rep, d))
        self.val_proj.weight[:kw].copy_(_rep_heads(wv, rep, d))

    def read(self, xq: torch.Tensor, read_state: Optional[torch.Tensor]) -> torch.Tensor:
        """Read from memory state M [B, h, dk, dv] using xq [B, L, hidden]. Returns [B, L, qh*d] in xq.dtype."""
        B, L, _ = xq.shape
        dt = xq.dtype
        if read_state is None:
            return xq.new_zeros(B, L, self.qw)
        qg = self.read_proj(xq.float())
        q, g = qg.split([self.qw, self.d], dim=-1)
        qn = _l2(q.view(B, L, self.qh, self.d))
        st = read_state.float().repeat_interleave(self.qh // self.h, dim=1)  # [B, qh, dk, dv]
        r = torch.einsum("blhk,bhkv->blhv", qn, st) / math.sqrt(self.d)
        r = r * torch.rsqrt(r.square().mean(-1, keepdim=True) + self.eps) * self.norm_w.float()
        gate = F.silu(self.g_down(g).view(B, L, self.qh, self.d))
        out = (r * SOFTCAP * torch.tanh(gate / SOFTCAP)).reshape(B, L, self.qw)
        return out.to(dt)

    def write(
        self,
        xk: torch.Tensor,
        xv: torch.Tensor,
        write_state: Optional[torch.Tensor] = None,
        return_write_gate_logits: bool = False,
        max_decay: float = 1.0,
        max_head_norm: float = 0.0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Commit (xk, xv) [B, L, hidden] into state S [B, h, dk, dv].
        Optionally returns per-token scalar write-gate logits [B, L] for value-span BCE supervision.
        """
        B, L, _ = xk.shape
        d = self.d
        shape = (B, L, self.h, d)

        kbf = self.key_proj(xk.float())
        k, b, f = kbf.split([self.kw, self.kw, d], dim=-1)
        vw = self.val_proj(xv.float())
        v, w = vw.split([self.kw, self.kw], dim=-1)

        u = _l2(k.view(shape)) * (0.5 * F.logsigmoid(b)).exp().view(shape)
        val = torch.sigmoid(w).view(shape) * v.view(shape)
        logd = (
            -self.decay_scale_log.float().exp().view(self.h, 1)
            * F.softplus(self.f_down(f) + self.decay_bias.float()).view(shape)
        )
        if max_decay < 1.0:
            logd = logd.clamp(max=math.log(max_decay))
        s = xk.new_zeros(B, self.h, d, d, dtype=torch.float32) if write_state is None else write_state.float()
        new_s = _write(s, u, logd, val)
        if max_head_norm > 0.0:
            norms = new_s.square().sum(dim=(-2, -1), keepdim=True).add(1e-6).sqrt()
            new_s = new_s * (max_head_norm / norms).clamp(max=1.0)
        wg_logits = w.mean(dim=-1) if return_write_gate_logits else None  # [B, L]
        return new_s, wg_logits


class InklingMemories(nn.Module):
    """Container holding all 8 logical Global Attention MemT blocks + hook runtime state."""

    def __init__(self, mem_heads: int = 8, read_scale: float = 1.0) -> None:
        super().__init__()
        self.mem_heads = mem_heads
        self.read_scale = read_scale
        self.slots = nn.ModuleDict()
        # Runtime mode controlled via context managers:
        #   mode = None | "capture_kv" | "capture_teacher" | "read"
        self.ctx: Optional[dict] = None
        self._current_slot: Dict[int, str] = {}
        self._current_xq: Dict[int, torch.Tensor] = {}
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def _resolve_text_model(model: nn.Module) -> nn.Module:
    for path in (
        ("model", "language_model"),
        ("language_model", "model"),
        ("language_model",),
        ("model",),
    ):
        cur = model
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and hasattr(cur, "layers"):
            return cur
    if hasattr(model, "layers"):
        return model
    raise RuntimeError(f"Could not locate Inkling2LoopTextModel.layers on {type(model).__name__}")


def _pass_from_offset(cache_offset: int, core_start: int, core_end: int, n_layers: int) -> int:
    if cache_offset == 0:
        return 0
    num_core = core_end - core_start
    # pass p >= 1 has cache_offset = n_layers + (p - 1) * num_core - core_start
    rem = cache_offset - (n_layers - core_start)
    if rem >= 0 and rem % num_core == 0:
        return 1 + rem // num_core
    raise ValueError(f"Unexpected cache_offset={cache_offset} for core=[{core_start},{core_end}), n_layers={n_layers}")


def attach(
    model: nn.Module,
    mem_heads: int = 8,
    read_scale: float = 1.0,
    init_from_attention: bool = True,
    freeze_backbone: bool = True,
    slots: Tuple[str, ...] = GLOBAL_SLOTS,
) -> InklingMemories:
    """Attach MemT blocks to Inkling-2-Mini's 4 physical Global Attention layers across all 8 logical visits."""
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad_(False)

    text_model = _resolve_text_model(model)
    cfg = text_model.config
    core_start = int(getattr(cfg, "loop_layer_index_start", 6))
    core_end = int(getattr(cfg, "loop_layer_index_end", 18))
    n_layers = int(getattr(cfg, "num_hidden_layers", len(text_model.layers)))

    mem = InklingMemories(mem_heads=mem_heads, read_scale=read_scale)
    slot_set = set(slots)

    # Identify the 4 physical Global Attention layers (5, 11, 17, 23)
    global_layers: Dict[int, nn.Module] = {}
    for li, dec_layer in enumerate(text_model.layers):
        attn = getattr(dec_layer, "self_attn", None) or getattr(dec_layer, "attn", None)
        if attn is None or getattr(attn, "is_sliding", True):
            continue
        global_layers[li] = attn

    if not global_layers:
        raise RuntimeError("No Inkling2LoopFullAttention layers found!")

    # Instantiate 1 InklingMemTMemory per logical visit in `slots`
    dev = next(iter(global_layers.values())).o_proj.linear.weight.device
    for slot_key in slots:
        phys_str, _ = slot_key.split("_p")
        phys_idx = int(phys_str)
        attn = global_layers[phys_idx]
        d = int(getattr(attn, "head_dim", 128))
        qh = attn.o_proj.linear.in_features // d
        hidden = attn.o_proj.linear.out_features
        block = InklingMemTMemory(
            hidden=hidden,
            q_heads=qh,
            mem_heads=mem_heads,
            head_dim=d,
            read_scale=read_scale,
        ).to(device=dev, dtype=torch.float32)
        if init_from_attention:
            block.init_from_attention(attn)
        mem.slots[slot_key] = block

    # Register hooks on the 4 physical Global Attention modules
    for phys_idx, attn in global_layers.items():
        def _make_attn_pre_hook(p_idx: int):
            def _attn_pre_hook(_mod, args, kwargs):
                ctx = mem.ctx
                if ctx is None:
                    return None
                # Signature: (hidden_states, key_hidden_states, value_hidden_states, ..., cache_offset=0)
                xq = args[0] if len(args) > 0 else kwargs["hidden_states"]
                xk = args[1] if len(args) > 1 else kwargs["key_hidden_states"]
                xv = args[2] if len(args) > 2 else kwargs["value_hidden_states"]
                cache_offset = kwargs.get("cache_offset", 0)
                if len(args) > 7:
                    cache_offset = args[7]
                pass_idx = _pass_from_offset(int(cache_offset), core_start, core_end, n_layers)
                slot_key = f"{p_idx}_p{pass_idx}"
                mem._current_slot[p_idx] = slot_key
                mem._current_xq[p_idx] = xq
                if ctx["mode"] in ("capture_kv", "capture_kv_with_read") and slot_key in slot_set:
                    # Detach because backbone is frozen during commit (no backbone activation VRAM!)
                    ctx["kv_inputs"][slot_key] = (xk.detach(), xv.detach())
                return None
            return _attn_pre_hook

        def _make_oproj_pre_hook(p_idx: int):
            def _oproj_pre_hook(_mod, args):
                ctx = mem.ctx
                if ctx is None:
                    return None
                slot_key = mem._current_slot.get(p_idx)
                if slot_key not in slot_set:
                    return None
                gated_out = args[0]  # [B, L, qh*d], RIGHT after sigmoid(gate), RIGHT before o_proj.linear
                mode = ctx["mode"]
                if mode == "capture_teacher":
                    n_keep = ctx.get("keep_last")
                    t = gated_out[:, -n_keep:] if n_keep is not None else gated_out
                    ctx["teacher_attn"][slot_key] = t.detach().float()
                    return None
                if mode in ("read", "capture_kv_with_read"):
                    xq = mem._current_xq[p_idx]
                    st = ctx["read_states"].get(slot_key)
                    mem_out = mem.slots[slot_key].read(xq, st)
                    combined = gated_out + mem_out
                    if ctx.get("capture_student"):
                        n_keep = ctx.get("keep_last")
                        s = combined[:, -n_keep:] if n_keep is not None else combined
                        ctx["student_attn"][slot_key] = s.float()
                    return (combined, *args[1:])
                return None
            return _oproj_pre_hook

        mem._handles.append(attn.register_forward_pre_hook(_make_attn_pre_hook(phys_idx), with_kwargs=True))
        mem._handles.append(attn.o_proj.linear.register_forward_pre_hook(_make_oproj_pre_hook(phys_idx)))

    return mem


def commit(
    model: nn.Module,
    mem: InklingMemories,
    history_ids: torch.Tensor,
    prev_state: Optional[Dict[str, torch.Tensor]] = None,
    return_write_gate_logits: bool = False,
    sleep_passes: int = 1,
    max_decay: float = 1.0,
    max_head_norm: float = 0.0,
    return_surprisal: bool = False,
):
    """Write history_ids into all 8 MemT states with optional multi-pass Sleep Consolidation.

    - Pass 0: Frozen backbone under torch.no_grad() captures (xk, xv); MemT writes differentiably.
      If `return_surprisal=True`, also extracts per-token NTP surprisal [B, L] from Pass 0 logits
      at ZERO extra backbone forward cost (arXiv:2604.06169).
    - Pass 1..K-1 (arXiv:2605.26099 Offline Recurrence / Sleep): Frozen backbone runs under
      torch.no_grad() WITH MemT reading detached S_{p-1}, capturing memory-informed (xk_p, xv_p),
      then MemT refines S_p = write(xk_p, xv_p, write_state=S_{p-1}) differentiably (gradient flows
      through all K write passes with ZERO extra backbone activation VRAM!).
    """
    cur_states: Dict[str, torch.Tensor] = dict(prev_state) if prev_state else {}
    wg_logits_all: Dict[str, List[torch.Tensor]] = {k: [] for k in mem.slots}
    surprisal_out: Optional[torch.Tensor] = None

    for p in range(max(1, sleep_passes)):
        if p == 0:
            ctx = {"mode": "capture_kv", "kv_inputs": {}}
        else:
            ctx = {
                "mode": "capture_kv_with_read",
                "kv_inputs": {},
                "read_states": {k: v.detach() for k, v in cur_states.items()},
            }
        mem.ctx = ctx
        try:
            with torch.no_grad():
                out = model(input_ids=history_ids, use_cache=False)
                if p == 0 and return_surprisal and hasattr(out, "logits") and out.logits is not None:
                    logits_f = out.logits[:, :-1].float()
                    nll = F.cross_entropy(logits_f.transpose(1, 2), history_ids[:, 1:], reduction="none")
                    nll_full = F.pad(nll, (1, 0), value=0.0)
                    mu = nll_full.mean(dim=-1, keepdim=True)
                    sd = nll_full.std(dim=-1, keepdim=True).clamp_min(1e-4)
                    surprisal_out = torch.sigmoid((nll_full - mu) / sd - 0.75).detach()
        finally:
            mem.ctx = None

        next_states: Dict[str, torch.Tensor] = {}
        for slot_key, block in mem.slots.items():
            xk, xv = ctx["kv_inputs"][slot_key]
            st, wgl = block.write(
                xk,
                xv,
                write_state=cur_states.get(slot_key),
                return_write_gate_logits=return_write_gate_logits,
                max_decay=max_decay,
                max_head_norm=max_head_norm,
            )
            next_states[slot_key] = st
            if return_write_gate_logits and wgl is not None:
                wg_logits_all[slot_key].append(wgl)
        cur_states = next_states

    wg_logits: Dict[str, torch.Tensor] = {}
    if return_write_gate_logits:
        for slot_key, lst in wg_logits_all.items():
            wg_logits[slot_key] = torch.stack(lst, dim=0).mean(dim=0) if len(lst) > 1 else lst[0]

    if return_surprisal:
        return cur_states, wg_logits, surprisal_out
    return cur_states, wg_logits


@contextmanager
def reading(
    mem: InklingMemories,
    states: Dict[str, torch.Tensor],
    capture_student: bool = False,
    keep_last: Optional[int] = None,
):
    """Enable MemT readout across all 8 Global Attention visits."""
    ctx = {
        "mode": "read",
        "read_states": states,
        "capture_student": capture_student,
        "keep_last": keep_last,
        "student_attn": {},
    }
    mem.ctx = ctx
    try:
        yield ctx
    finally:
        mem.ctx = None


@contextmanager
def capturing_teacher(mem: InklingMemories, keep_last: Optional[int] = None):
    """Capture frozen full-context teacher gated attention outputs (before o_proj.linear) on all 8 visits."""
    ctx = {
        "mode": "capture_teacher",
        "keep_last": keep_last,
        "teacher_attn": {},
    }
    mem.ctx = ctx
    try:
        yield ctx
    finally:
        mem.ctx = None


def fake_quantize_moe_experts(model: nn.Module, bits: int = 3, group_size: int = 64) -> int:
    """In-place affine group-wise fake quantization on MoE routed expert weights only.

    Matches `mlx-community/Inkling-2-Mini-oQ3e-mtp` (experts affine 3-bit group_size=64,
    while Attention, embeddings, routers, and loop controllers remain high precision).
    Returns number of quantized parameter tensors.
    """
    qmax = float((1 << bits) - 1)
    n_quant = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "experts" not in name or p.ndim < 2 or p.shape[-1] % group_size != 0:
                continue
            orig_shape = p.shape
            g = p.data.reshape(-1, group_size).float()
            lo = g.amin(dim=-1, keepdim=True)
            hi = g.amax(dim=-1, keepdim=True)
            scale = (hi - lo).clamp_min(1e-8) / qmax
            q = ((g - lo) / scale).round().clamp(0.0, qmax)
            p.data.copy_((q * scale + lo).reshape(orig_shape).to(p.dtype))
            n_quant += 1
    return n_quant


def save_memt(
    mem: InklingMemories,
    path: str,
    extra_meta: Optional[dict] = None,
    compact_bf16: bool = False,
) -> None:
    """Save MemT sidecar weights cleanly as safetensors (shared by PyTorch and Apple Silicon MLX!)."""
    from safetensors.torch import save_file

    keep_fp32_suffixes = ("decay_bias", "decay_scale_log", "norm_w")
    sd = {}
    for k, v in mem.slots.state_dict().items():
        t = v.detach().cpu().contiguous()
        if compact_bf16 and not k.endswith(keep_fp32_suffixes):
            t = t.to(torch.bfloat16)
        sd[k] = t
    meta = {
        "arch": "inkling2_loop_memt_v1",
        "mem_heads": str(mem.mem_heads),
        "read_scale": str(mem.read_scale),
        "compact_bf16": str(compact_bf16),
        "slots": ",".join(mem.slots.keys()),
    }
    if extra_meta:
        meta.update({str(k): str(v) for k, v in extra_meta.items()})
    save_file(sd, str(path), metadata=meta)


def load_memt(mem: InklingMemories, path: str) -> None:
    from safetensors.torch import load_file

    sd = {k: v.float() for k, v in load_file(str(path), device="cpu").items()}
    mem.slots.load_state_dict(sd, strict=True)

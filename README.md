# Inkling-2-Mini + MemT (Sleep & Neural Write-Gate Edition)

**English** | [日本語](README_ja.md)

**A standalone MLX runtime & trained sidecar that equips `thinkingmachines/Inkling-2-Mini` (26.4B Looped MoE, 3-bit MLX) with MemT-inspired rewritable persistent external memory (12.58 MB `.safetensors`), trigger-free Neural Write-Gate filtering, and offline Sleep Consolidation — running natively on 24GB Apple Silicon Macs with zero extra desktop apps.**

- **Hugging Face Sidecar Weights (561 MiB BF16)**: [`tak633b/inkling2-mini-memt`](https://huggingface.co/tak633b/inkling2-mini-memt)
- **Base 3-bit MLX Model (auto-downloaded)**: [`mlx-community/Inkling-2-Mini-oQ3e-mtp`](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ3e-mtp)

---

## Highlights

1. **26.4B Looped MoE Comfortably Running on a 24GB MacBook Air**
   - 3-bit MLX base model + 561 MiB BF16 MemT sidecar fits in **11.55 GiB active / 12.51 GiB peak Metal RAM**.
   - **M4 MacBook Air (24GB)**: **15.4–18.2 tok/s** (4.7s cold load)
   - **M5 MacBook Pro (128GB)**: **44.5–46.5 tok/s** (1.4–1.6s for 2,000-token prefill)
2. **Rewritable 12.58 MB External Persistent Memory (MemT-inspired Gated Delta Rule)**
   - Out of all 48 layer visits in `Inkling-2-Mini`, MemT blocks (`mem_heads=24`, 294M params) are attached **only to the 8 Global Attention visits** that carry 100% of long-range recall.
   - Restores and overwrites facts directly from a portable **12.58 MB `.safetensors` state file** across restarts with **zero chat history tokens** (**97.8%** `overwrite` accuracy).
   - Trained with 3-bit MoE fake-quantization alignment, achieving **0.0% quantization gap** between H100 PyTorch and live 3-bit MLX on M4 Air (`freeform-40`: **70.0%** on both).
3. **Trigger-Free 2-Stage Neural Write-Gate + Offline Sleep Consolidation**
   - **Stage 1 (Pure MemT Neural Gate, ~0.12s)**: Learned Write-Gate activation `wg_max` separates casual chat/questions (`0.27–0.65`) from natural user facts (`0.74–0.94`) automatically — no regex or keyword triggers required.
   - **Stage 2 (Post-Response Extraction + 2-pass Sleep Commit, ~0.7s)**: Runs asynchronously *after* the reply finishes streaming (**+0.00s user-visible latency**), structuring facts and committing them with 2-pass offline recurrence ([arXiv:2605.26099](https://arxiv.org/abs/2605.26099)).
   - **Stage 3 (Auto-Sleep Dreaming + Soft Reset)**: Periodically or during idle time, deduplicates and reconciles updated memories ([arXiv:2606.03979](https://arxiv.org/abs/2606.03979)) and cleanly rebuilds the state matrices to prevent long-term plasticity loss ([arXiv:2606.24752](https://arxiv.org/abs/2606.24752)).
4. **One-Command `uvx` OpenAI-Compatible Server (Zero `oMLX.app` Dependency)**
   - Works out of the box with `pi` (`pi-coding-agent`), Open WebUI, OpenAI SDK, and other OpenAI-compatible clients.
   - Supports native thinking (`reasoning_effort` + `reasoning_content` streaming), tool calling, MemT tool-turn isolation (zero memory bleed into shell/file tools), and countdown tool-loop protection.

---

## Quickstart (Apple Silicon Mac, 24GB+)

On first launch, both the 3-bit base model (13.7 GB) and the MemT sidecar (561 MiB) are automatically downloaded and cached from Hugging Face.

### 1. Start the OpenAI-Compatible Server (Recommended)

```bash
uvx --from git+https://github.com/tak633b/inkling2-mini-memt inkling-memt-server \
  --host 127.0.0.1 --port 8855
```

- **API Endpoint**: `http://127.0.0.1:8855/v1` (model ID: `inkling2-mini-memt`)
- **Persistent Memory File**: `~/.inkling-memt/memory_state.safetensors` (12.58 MB)
- **Built-in Chat Commands** (in addition to automatic trigger-free memory):
  - `#mem` / `記憶確認` — inspect current memory state, stored notes, and latest Neural Write-Gate score
  - `#remember <fact>` — manually run a 2-pass Sleep Commit
  - `#sleep` / `記憶を整理して` — trigger Dreaming consolidation & Soft Reset
  - `#reset` / `記憶をリセットして` — reset persistent memory

### 2. Interactive CLI Chat / Smoke Test

```bash
# Interactive CLI chat
uvx --from git+https://github.com/tak633b/inkling2-mini-memt inkling-memt chat

# Dreaming + 2-pass Sleep Commit smoke test
uvx --from git+https://github.com/tak633b/inkling2-mini-memt inkling-memt smoke --dream
```

### 3. Connecting with `pi` (`pi-coding-agent`)

Add the following provider block to `~/.pi/agent/models.json`:

```json
"inkling-memt": {
  "baseUrl": "http://127.0.0.1:8855/v1",
  "api": "openai-completions",
  "apiKey": "local",
  "authHeader": true,
  "models": [
    {
      "id": "inkling2-mini-memt",
      "name": "Inkling-2-Mini 3-bit MLX + MemT (Sleep)",
      "reasoning": true,
      "thinkingLevelMap": { "off": "none" },
      "compat": { "supportsReasoningEffort": true },
      "input": ["text"],
      "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
      "contextWindow": 65536,
      "maxTokens": 16384
    }
  ]
}
```

```bash
# Coding agent mode (tools + native thinking + isolated MemT)
pi --provider inkling-memt --model inkling2-mini-memt

# Pure chat & memory testing (fastest)
pi --provider inkling-memt --model inkling2-mini-memt --no-tools
```

---

## Benchmarks & Experimental Results

### 1. Step 1: KV-Layer Ablation (Why Only 8 Global Visits Are Needed)
`Inkling-2-Mini` has 24 physical layers with the middle 12 layers looped 3 times (48 total visits). Probing 20 recall queries separated by 1,353 filler tokens (beyond the 1,024-token SWA window):

| Retained KV Cache Scope | Accuracy | Basic | Overwrite | Mixed |
| :--- | :---: | :---: | :---: | :---: |
| All 48 visits (`Full_All48`) | **19/20 (95.0%)** | 9/10 | 5/5 | 5/5 |
| **Global 8 visits only** (`5_p0, 11_p0, 17_p0, 11_p1, 17_p1, 11_p2, 17_p2, 23_p0`) | **19/20 (95.0%)** | 9/10 | 5/5 | 5/5 |
| SWA 40 visits only (`SWA40_Only`) | 3/20 (15.0%) | 2/10 | 1/5 | 0/5 |
| Global Pass 0 only (`{5, 11, 17, 23}`) | 7/20 (35.0%) | 6/10 | 1/5 | 0/5 |
| Global Pass 1&2 only (`{11, 17} x p1,p2`) | 8/20 (40.0%) | 2/10 | 3/5 | 3/5 |
| No history (`No_History`) | 0/20 (0.0%) | 0/10 | 0/5 | 0/5 |

**100% of long-range recall resides in those 8 Global Attention visits**, with a clear division of labor between Pass 0 (direct recall) and Passes 1–2 (overwrite & multi-fact disambiguation). Assigning one independent MemT state slot to each of those 8 visits captures the full capability at minimal memory cost.

### 2. Phase 1 → Phase 2 → Phase 3 Progression (Frozen Held-Out Evaluations)
All evaluations are run with **zero conversation history tokens — external MemT state only** on completely unseen entities and values:

| Benchmark | Phase 1<br>(`h=8`, 400 steps) | Phase 2<br>(`h=24`, 3-bit aligned, 1,000 steps) | **Phase 3 (Released)**<br>(2-pass Sleep + Surprisal + On-Policy) |
| :--- | :---: | :---: | :---: |
| **`dev-200` Overall** | 121/200 (60.5%) | 164/200 (82.0%) | **175/200 (87.5%)** |
| ├ `basic` (single-fact recall) | 31/60 (51.7%) | 50/60 (83.3%) | **52/60 (86.7%)** |
| ├ `mixed` (multi-fact interference) | 12/55 (21.8%) | 29/55 (52.7%) | **39/55 (70.9%)** |
| ├ `overwrite` (fact updates) | 38/45 (84.4%) | 45/45 (100.0%) | **44/45 (97.8%)** |
| ├ `unrelated` (no false recall) | 20/20 (100.0%) | 20/20 (100.0%) | **20/20 (100.0%)** |
| └ `empty` (honest abstention) | 20/20 (100.0%) | 20/20 (100.0%) | **20/20 (100.0%)** |
| **`val-40`** | — | 31/40 (77.5%) | **37/40 (92.5%)** |
| **`freeform-40` (Live M4 Air 3-bit MLX)** | — | 14/40 (35.0%) | **28/40 (70.0%)** |
| ├ `mixed_hetero` (heterogeneous bullet lists) | — | 11/20 (55.0%) | **14/20 (70.0%)** |
| └ `freeform` (unseen-domain natural chat) | — | 3/20 (15.0%) | **14/20 (70.0%)** |
| **`spot-20` (Live M4 Air 3-bit MLX)** | — | 20/20 (100.0%) | **19/20 (95.0%)** |

### 3. Live Neural Write-Gate Separation (M5 MBP, Zero Regex)
| Category | Example Input (No Trigger Keywords) | `wg_max` | Decision (`thr=0.68`) |
| :--- | :--- | :---: | :---: |
| Greeting / Small Talk | `こんにちは` / `了解です、進めてください` / `僕の名前は？` | `0.275–0.400` | **SKIP (0.12s)** |
| General Question | `Pythonでリストを逆順にする方法を教えて` | `0.651` | **SKIP (0.13s)** |
| Natural Fact | `僕のことは、Takって呼んでね。` *(Call me Tak.)* | **`0.811`** | **SAVE** |
| Natural Fact | `昨日からRustで自作ツールを書き始めたんだ。` *(Started writing a Rust tool yesterday.)* | **`0.738`** | **SAVE** |
| Natural Fact | `このリポジトリはBunじゃなくてpnpmを使うルールだよ。` *(This repo uses pnpm, not Bun.)* | **`0.852`** | **SAVE** |
| Natural Fact | `明日の14時から新宿で歯医者の予約がある。` *(Dentist appointment in Shinjuku at 14:00 tomorrow.)* | **`0.890`** | **SAVE** |
| Natural Fact | `本番DBのポート番号は5439に変更した。` *(Changed prod DB port to 5439.)* | **`0.936`** | **SAVE** |

### 4. Apple Silicon Performance
| Hardware | Cold Load | Active / Peak RAM | Prefill (2k tok) | Generation Speed |
| :--- | :---: | :---: | :---: | :---: |
| **M4 MacBook Air (24GB)** | 4.7s | **11.55 / 12.51 GiB** | ~5–8s | **15.4–18.2 tok/s** |
| **M5 MacBook Pro (128GB)** | 1.5–4.0s | **11.55 / 12.14 GiB** | **1.4–1.6s** | **44.5–46.5 tok/s** |

PyTorch ↔ M4 Metal MLX numerical equivalence across all 8 slots (BF16): `max_read_diff = 6.32e-04`, `max_state_diff = 1.39e-03`.

---

## References & Credits
- Base model: `thinkingmachines/Inkling-2-Mini` & `mlx-community/Inkling-2-Mini-oQ3e-mtp`
- Standalone MLX `inkling2` engine (`src/inkling_memt/inkling2/`): adapted from [oMLX](https://github.com/jundot/omlx) (Apache-2.0)
- MemT architecture & inspiration: MemTensor MemT-1.0-Nano / [kabedayo (Qiita)](https://qiita.com/kabedayo/items/da91cdaa747681f68b30)
- Phase 3 Sleep & Neural Write-Gate papers:
  - *Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference* ([arXiv:2605.26099](https://arxiv.org/abs/2605.26099))
  - *In-Place Test-Time Training* ([arXiv:2604.06169](https://arxiv.org/abs/2604.06169))
  - *Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories* ([arXiv:2606.03979](https://arxiv.org/abs/2606.03979))
  - *Can Scale Save Us From Plasticity Loss in Large Language Models?* ([arXiv:2606.24752](https://arxiv.org/abs/2606.24752))

## License
Apache License 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

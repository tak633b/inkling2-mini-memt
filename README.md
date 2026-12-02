# Inkling-2-Mini + MemT (Sleep & Neural Write-Gate Edition)

**24GB メモリの Mac でも動く 26.4B Looped MoE に、MemT にインスパイアされた「書き換え可能な外部永続記憶（12.58 MB）」と「Sleep 自動整理機能」を実装したスタンドアロン MLX ランタイム＆学習済みサイドカーです。**

*A 26.4B Looped MoE (`thinkingmachines/Inkling-2-Mini`, 3-bit MLX) equipped with MemT-inspired rewritable persistent external memory (12.58 MB `.safetensors`), neural Write-Gate filtering, and offline Sleep Consolidation — running natively on 24GB Apple Silicon Macs with zero extra desktop apps.*

- **Hugging Face Weights (561 MB BF16 Sidecar)**: [`tak633b/inkling2-mini-memt`](https://huggingface.co/tak633b/inkling2-mini-memt)
- **Base 3-bit MLX Model (auto-downloaded)**: [`mlx-community/Inkling-2-Mini-oQ3e-mtp`](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ3e-mtp)

---

## 主な特徴 / Highlights

1. **24GB MacBook Air で余裕稼働する 26.4B モデル**
   - 3-bit MLX ベース + 561 MB BF16 MemT サイドカーで、実測 **アクティブ 11.55 GiB / ピーク Metal 12.51 GiB**。
   - **M4 MacBook Air (24GB)**: **16.5 tok/s**（ロード 4.7秒）
   - **M5 MacBook Pro (128GB)**: **45.8 tok/s**（2,000 tok prefill 1.5秒）
2. **書き換え可能な 12.58 MB 外部永続記憶（MemT-inspired Gated Delta Rule）**
   - `Inkling-2-Mini` の全 48 層訪問のうち、長期想起の 100% を担う **8 箇所の Global Attention 訪問のみ** に MemT ブロック（`mem_heads=24`, 294M params）を装着。
   - 会話履歴ゼロ・プロセス再起動後でも、12.58 MB の `.safetensors` ファイルから即座に記憶を復元・上書き可能（`overwrite` 正答率 **97.8%**）。
   - 3-bit MoE 擬似量子化整合学習により、PyTorch (H100) と実 3-bit MLX (M4 Air) 間の **量子化劣化ゼロ（`freeform-40` 両者 70.0% 完全一致）** を達成。
3. **トリガー不要の「2段階・神経 Write-Gate ＋ Sleep 自動整理」**
   - **Stage 1（純 MemT 神経ゲート, ~0.12秒）**: 学習済み Write-Gate 活性値 `wg_max` が雑談・挨拶 (`0.27–0.40`) と自然な事実 (`0.74–0.95`) を自動判定（正規表現トリガー不要）。
   - **Stage 2（裏抽出 ＋ 2-pass Sleep Commit, ~0.7秒）**: ゲート発火時のみ返信完了後の裏処理（体感遅延 **+0.00秒**）で `- 項目：値` に整形し、2パス反復デルタルール（[arXiv:2605.26099](https://arxiv.org/abs/2605.26099)）で記憶を定着。
   - **Stage 3（Auto-Sleep Dreaming ＋ Soft Reset）**: 一定件数ごと・またはアイドル時に重複・上書きを自己整理（[arXiv:2606.03979](https://arxiv.org/abs/2606.03979)）し、状態行列をクリーンに再構築することで長期運用時の可塑性低下（[arXiv:2606.24752](https://arxiv.org/abs/2606.24752)）を防止。
4. **`uvx` 1コマンドで OpenAI 互換 API サーバー起動（`oMLX.app` 不要）**
   - `pi` / OpenWebUI / Cursor など任意の OpenAI 互換クライアントから即利用可能。
   - Native Thinking（`reasoning_effort` + `reasoning_content` ストリーミング）、Tool Calling、ツール実行中の MemT リーク分離、カウントダウン型ツールループブレーカーを搭載。

---

## クイックスタート / Quickstart (Apple Silicon Mac, 24GB+)

初回実行時に Hugging Face から 3-bit ベースモデル（13.7 GB）と MemT サイドカー（561 MB）を自動キャッシュします。

### 1. OpenAI 互換サーバーを起動（おすすめ）

```bash
uvx --from git+https://github.com/tak633b/inkling2-mini-memt inkling-memt-server \
  --host 127.0.0.1 --port 8855
```

- API エンドポイント: `http://127.0.0.1:8855/v1`（モデル名: `inkling2-mini-memt`）
- 永続記憶ファイル: `~/.inkling-memt/memory_state.safetensors`（12.58 MB）
- チャット内で使えるコマンド（通常会話の自動記憶に加えて手動操作も可能）:
  - `#mem` / `記憶確認` … 現在の永続記憶状態とメモ一覧、直前の神経 Write-Gate スコアを確認
  - `#remember <事実>` … 手動で 2-pass Sleep Commit
  - `#sleep` / `記憶を整理して` … 会話ログ＋既存メモを Dreaming 整理＆Soft Reset
  - `#reset` / `記憶をリセットして` … 永続記憶を初期化

### 2. CLI チャット / スモークテスト

```bash
# 対話チャット
uvx --from git+https://github.com/tak633b/inkling2-mini-memt inkling-memt chat

# Dreaming + 2-pass Sleep Commit スモークテスト
uvx --from git+https://github.com/tak633b/inkling2-mini-memt inkling-memt smoke --dream
```

### 3. `pi` (`pi-coding-agent`) との接続例

`~/.pi/agent/models.json` の `providers` に以下を追加するだけです：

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
# ツール＋Thinking あり（コーディング＆記憶）
pi --provider inkling-memt --model inkling2-mini-memt

# 純チャット・記憶テスト（最速）
pi --provider inkling-memt --model inkling2-mini-memt --no-tools
```

---

## 実験・ベンチマーク結果 / Benchmarks

### 1. Step 1: KV 層アブレーション（なぜ 8 Global 訪問だけで十分か）
`Inkling-2-Mini`（24 物理層・中盤 12 層を 3 ループ = 48 訪問）に対し、SWA 窓長（1,024 tok）を超える 1,353 tok フィラーを挟んだ 20 問の想起プローブを実施：

| KV キャッシュ保持対象 | 正答率 | Basic | Overwrite | Mixed |
| :--- | :---: | :---: | :---: | :---: |
| 全 48 訪問 (`Full_All48`) | **19/20 (95.0%)** | 9/10 | 5/5 | 5/5 |
| **Global 8 訪問のみ** (`5_p0, 11_p0, 17_p0, 11_p1, 17_p1, 11_p2, 17_p2, 23_p0`) | **19/20 (95.0%)** | 9/10 | 5/5 | 5/5 |
| SWA 40 訪問のみ (`SWA40_Only`) | 3/20 (15.0%) | 2/10 | 1/5 | 0/5 |
| Global Pass 0 のみ (`{5, 11, 17, 23}`) | 7/20 (35.0%) | 6/10 | 1/5 | 0/5 |
| Global Pass 1&2 のみ (`{11, 17} x p1,p2`) | 8/20 (40.0%) | 2/10 | 3/5 | 3/5 |
| 履歴なし (`No_History`) | 0/20 (0.0%) | 0/10 | 0/5 | 0/5 |

→ **長期記憶の 100% が 8 箇所の Global 訪問に集約**されており、かつ Pass 0（直接想起）と Pass 1&2（上書き・混在の弁別）で役割分担があるため、8 訪問それぞれに独立した MemT 状態を持つ設計を採用しました。

### 2. Phase 1 → Phase 2 → Phase 3 進化（完全凍結の未知評価セット）
すべての評価は **履歴トークンゼロ・MemT 外部状態のみ** で実施（学習と完全分離した未知エンティティ・未知値）：

| 評価項目 | Phase 1<br>(`h=8`, 400 step) | Phase 2<br>(`h=24`, 3-bit整合, 1,000 step) | **Phase 3 (配布版)**<br>(2-pass Sleep + Surprisal + On-Policy) |
| :--- | :---: | :---: | :---: |
| **`dev-200` 総合** | 121/200 (60.5%) | 164/200 (82.0%) | **175/200 (87.5%)** |
| ├ `basic`（基本想起） | 31/60 (51.7%) | 50/60 (83.3%) | **52/60 (86.7%)** |
| ├ `mixed`（複数混在・最難関） | 12/55 (21.8%) | 29/55 (52.7%) | **39/55 (70.9%)** |
| ├ `overwrite`（上書き更新） | 38/45 (84.4%) | 45/45 (100.0%) | **44/45 (97.8%)** |
| ├ `unrelated`（無関係・無干渉） | 20/20 (100.0%) | 20/20 (100.0%) | **20/20 (100.0%)** |
| └ `empty`（空・正直な拒否） | 20/20 (100.0%) | 20/20 (100.0%) | **20/20 (100.0%)** |
| **`val-40`** | — | 31/40 (77.5%) | **37/40 (92.5%)** |
| **`freeform-40`（M4 Air 実 3-bit MLX）** | — | 14/40 (35.0%) | **28/40 (70.0%)** |
| ├ `mixed_hetero`（異種マルチ事実・箇条書き） | — | 11/20 (55.0%) | **14/20 (70.0%)** |
| └ `freeform`（未知ドメイン自由会話） | — | 3/20 (15.0%) | **14/20 (70.0%)** |
| **`spot-20`（M4 Air 実 3-bit MLX）** | — | 20/20 (100.0%) | **19/20 (95.0%)** |

### 3. 神経 Write-Gate 実測分離（M5 実機・正規表現ゼロ）
| カテゴリ | 発話例（トリガー単語なし） | `wg_max` | 判定 (`thr=0.68`) |
| :--- | :--- | :---: | :---: |
| 挨拶・雑談 | `こんにちは` / `了解です、進めてください` / `僕の名前は？` | `0.275–0.400` | **SKIP (0.12s)** |
| 一般質問 | `Pythonでリストを逆順にする方法を教えて` | `0.651` | **SKIP (0.13s)** |
| 自然な事実 | `僕のことは、Takって呼んでね。` | **`0.811`** | **SAVE** |
| 自然な事実 | `昨日からRustで自作ツールを書き始めたんだ。` | **`0.738`** | **SAVE** |
| 自然な事実 | `このリポジトリはBunじゃなくてpnpmを使うルールだよ。` | **`0.852`** | **SAVE** |
| 自然な事実 | `明日の14時から新宿で歯医者の予約がある。` | **`0.890`** | **SAVE** |
| 自然な事実 | `本番DBのポート番号は5439に変更した。` | **`0.936`** | **SAVE** |

### 4. Apple Silicon 実測パフォーマンス
| 環境 | ロード | アクティブ / ピーク RAM | Prefill (2k tok) | 生成速度 |
| :--- | :---: | :---: | :---: | :---: |
| **M4 MacBook Air (24GB)** | 4.7s | **11.55 / 12.51 GiB** | ~5–8s | **15.4–18.2 tok/s** |
| **M5 MacBook Pro (128GB)** | 1.5–4.0s | **11.55 / 12.14 GiB** | **1.4–1.6s** | **44.5–46.5 tok/s** |

PyTorch ↔ M4 Metal MLX 数値等価性（全 8 スロット, BF16）: `max_read_diff = 6.32e-04`, `max_state_diff = 1.39e-03`。

---

## 参考文献・謝辞 / References & Credits
- Base model: `thinkingmachines/Inkling-2-Mini` & `mlx-community/Inkling-2-Mini-oQ3e-mtp`
- MLX `inkling2` engine (`src/inkling_memt/inkling2/`): adapted from [oMLX](https://github.com/jundot/omlx) (Apache-2.0)
- MemT design & Qiita inspiration: MemTensor MemT-1.0-Nano / [kabedayo (Qiita)](https://qiita.com/kabedayo/items/da91cdaa747681f68b30)
- Phase 3 Sleep & Neural Write-Gate papers:
  - *Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference* ([arXiv:2605.26099](https://arxiv.org/abs/2605.26099))
  - *In-Place Test-Time Training* ([arXiv:2604.06169](https://arxiv.org/abs/2604.06169))
  - *Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories* ([arXiv:2606.03979](https://arxiv.org/abs/2606.03979))
  - *Can Scale Save Us From Plasticity Loss in Large Language Models?* ([arXiv:2606.24752](https://arxiv.org/abs/2606.24752))

## License
Apache License 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

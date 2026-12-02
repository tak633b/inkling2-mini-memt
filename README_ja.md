# Inkling-2-Mini + MemT (Reflective Sleep & Neural Write-Gate Edition, v0.4)

[English](README.md) | **日本語**

**24GB メモリの Mac でも動く 26.4B Looped MoE に、MemT にインスパイアされた「書き換え可能な外部永続記憶（12.58 MB）」と「経験・失敗から学ぶ Dual-Channel Reflective Sleep 機能」を実装したスタンドアロン MLX ランタイム＆学習済みサイドカーです。**

- **Hugging Face 重み（561 MiB BF16 サイドカー, Phase 4 Reflective Sleep）**: [`tak633b/inkling2-mini-memt`](https://huggingface.co/tak633b/inkling2-mini-memt)
- **ベース 3-bit MLX モデル（自動ダウンロード）**: [`mlx-community/Inkling-2-Mini-oQ3e-mtp`](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ3e-mtp)

---

## 主な特徴

1. **24GB MacBook Air で余裕稼働する 26.4B モデル**
   - 3-bit MLX ベース + 561 MiB BF16 MemT サイドカーで、実測 **アクティブ 11.55 GiB / ピーク Metal 12.60 GiB**。
   - **M4 MacBook Air (24GB)**: **15.4–18.2 tok/s**（ロード 4.7秒）
   - **M5 MacBook Pro (128GB)**: **44.5–46.5 tok/s**（2,000 tok prefill 1.4–1.6秒）
2. **書き換え可能な 12.58 MB 外部永続記憶（MemT-inspired Gated Delta Rule）**
   - `Inkling-2-Mini` の全 48 層訪問のうち、長期想起の 100% を担う **8 箇所の Global Attention 訪問のみ** に MemT ブロック（`mem_heads=24`, 294M params）を装着。
   - 会話履歴ゼロ・プロセス再起動後でも、12.58 MB の `.safetensors` ファイルから即座に記憶を復元・上書き可能（実機 3-bit MLX で **`dev-200` 94.5% (189/200)**、最難関 `mixed` **98.2% (54/55)**、`overwrite` **95.6%**）。
   - 3-bit MoE 擬似量子化整合学習により、PyTorch (H100) と実 3-bit MLX 間の **量子化劣化ゼロ（`behavior-40` 両者 72.5% 完全一致）** を達成。
3. **Dual-Channel Reflective Sleep ＋ トリガー不要の神経 Write-Gate（Phase 4 / v0.4 新機能）**
   - **Stage 1（純 MemT 神経ゲート, ~0.12秒）**: 学習済み Write-Gate 活性値 `wg_max` が雑談・一般質問 (`0.30–0.69`) と反省教訓 (`0.71–0.75`)・自然な事実 (`0.83–0.95`) を自動判定（正規表現トリガー不要）。
   - **Stage 2（裏抽出 ＋ 2-pass Sleep Commit, ~0.7秒）**: ゲート発火時のみ返信完了後の裏処理（体感遅延 **+0.00秒**）で `- 項目：値` に整形し、2パス反復デルタルール（[arXiv:2605.26099](https://arxiv.org/abs/2605.26099)）で記憶を定着。
   - **Stage 3（Dual-Channel Reflective Sleep ＋ Soft Reset）**:
     - **事実チャンネル**: ユーザー事実の重複・上書きを整理統合。
     - **自己反省チャンネル（NEW）**: ツールエラー・ループブレーカー発動・ユーザーからの指摘などの「つまずき」をオンライン遅延 +0ms で収集し、`#sleep` / `#reflect` / アイドル Auto-Sleep 時に正解フィードバックなしでモデル自身が自己反省して汎用教訓へ抽象化。事実と教訓をまとめて 12.58 MB 状態へ Soft Reset 再構築（[arXiv:2606.03979](https://arxiv.org/abs/2606.03979), [arXiv:2606.24752](https://arxiv.org/abs/2606.24752)）し、生の失敗ログ自体は忘却。
     - 学習で一度も見ていない未知の教訓 × 未知のタスク（`behavior-40`）で、単一教訓の行動転移が **14/16 (87.5%) ＝ 全文付箋 Teacher（14/16）と完全同点**、無関係タスクへのリーク **0%（8/8）** を達成。
4. **`uvx` 1コマンドで OpenAI 互換 API サーバー起動（`oMLX.app` 不要）**
   - `pi` / Open WebUI / OpenAI SDK など任意の OpenAI 互換クライアントから即利用可能。
   - Native Thinking（`reasoning_effort` + `reasoning_content` ストリーミング）、Tool Calling、ツール実行中の MemT リーク分離、カウントダウン型ツールループブレーカーを搭載。

---

## クイックスタート (Apple Silicon Mac, 24GB+)

初回実行時に Hugging Face から 3-bit ベースモデル（13.7 GB）と MemT サイドカー（561 MiB）を自動キャッシュします。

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
  - `#sleep` / `#reflect` / `記憶を整理して` / `反省して` … Dual-Channel Reflective Sleep（事実整理＋つまずきの自己反省・教訓化＋Soft Reset）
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

## 実験・ベンチマーク結果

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

### 2. Phase 1 → Phase 2 → Phase 3 → Phase 4 進化（完全凍結の未知評価セット）
すべての評価は **履歴トークンゼロ・12.58 MB MemT 外部状態のみ** で実施（学習と完全分離した未知エンティティ・未知値・未知教訓）：

| 評価項目 | Phase 1<br>(`h=8`) | Phase 2<br>(`h=24`, 3-bit) | Phase 3<br>(Sleep + Surprisal) | **Phase 4 (v0.4 実機 3-bit MLX)**<br>(Reflective Sleep + On-Policy) |
| :--- | :---: | :---: | :---: | :---: |
| **`dev-200` 総合** | 121/200 (60.5%) | 164/200 (82.0%) | 175/200 (87.5%) | **189/200 (94.5%)** |
| ├ `basic`（基本想起） | 31/60 (51.7%) | 50/60 (83.3%) | 52/60 (86.7%) | **52/60 (86.7%)** |
| ├ `mixed`（複数混在・最難関） | 12/55 (21.8%) | 29/55 (52.7%) | 39/55 (70.9%) | **54/55 (98.2%)** |
| ├ `overwrite`（上書き更新） | 38/45 (84.4%) | 45/45 (100.0%) | 44/45 (97.8%) | **43/45 (95.6%)** |
| ├ `unrelated`（無関係・無干渉） | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | **20/20 (100.0%)** |
| └ `empty`（空・正直な拒否） | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) | **20/20 (100.0%)** |
| **`freeform-40`（実機 3-bit MLX）** | — | 14/40 (35.0%) | 28/40 (70.0%) | **27/40 (67.5%)**（`mixed_hetero` **15/20**） |
| **`behavior-40`（未知の反省・行動転移, 実機 3-bit MLX）** | — | — | 24/40 (60.0%) | **29/40 (72.5%)** *（Base 50.0% / Teacher 85.0%）* |
| ├ `behav_basic`（未知教訓 → 未知タスク） | — | — | 11/16 (68.8%) | **14/16 (87.5%)** *（全文 Teacher 14/16 と完全同点！）* |
| ├ `behav_overwrite`（失敗習慣の上書き） | — | — | 5/8 (62.5%) | **6/8 (75.0%)** *（H100 7/8）* |
| └ `behav_cond_neg`（無関係タスクへの非干渉） | — | — | 8/8 (100.0%) | **8/8 (100.0%)** |

### 3. 神経 Write-Gate 実測分離（Phase 4 3-bit MLX・正規表現ゼロ）
| カテゴリ | 発話例（トリガー単語なし） | `wg_max` | 判定 (`thr=0.70`) |
| :--- | :--- | :---: | :---: |
| 挨拶・雑談 | `こんにちは` / `了解です、進めてください` / `僕の名前は？` | `0.300–0.342` | **SKIP (0.12s)** |
| 一般質問 | `Pythonでリストを逆順にする方法を教えて` | `0.688` | **SKIP (0.13s)** |
| 反省教訓 | `前回の反省：SELECT * を使って壊れた。今後は必ずカラム名を明示する。` | **`0.710–0.746`** | **SAVE** |
| 自然な事実 | `僕のことは、Takって呼んでね。` / `このリポジトリはBunじゃなくてpnpmを使うルールだよ。` | **`0.828–0.870`** | **SAVE** |
| 自然な事実 | `本番DBのポート番号は5439に変更した。` | **`0.945`** | **SAVE** |

### 4. 外部公開ベンチマーク：`LongMemEval-Oracle`（英語ゼロショット・独立 DeepSeek Judge 採点）
学習に一切使っていない外部公開英語ベンチマーク（[`xiaowu0162/longmemeval-cleaned`](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned)）から 6 カテゴリ × 10 問 = 60 問を抽出し、実機 3-bit MLX 上で **別系統の独立 Judge モデル（`DeepSeek-V4.1-Flash`）** による LLM-as-a-Judge 採点を実施しました（全採点ログ：[eval_longmemeval_60_judged.json](results/eval_longmemeval_60_judged.json)）：

| 条件 | 総合 (60問) | 平均クエリ長 | `single-session-user` | `knowledge-update` | `multi-session` | `temporal` | `preference` | `abstention` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| デフォルト（履歴なし） | 10/60 (16.7%) | 34.8 tok | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 | 10/10 |
| **Phase 4 MemT + Sleep** *（履歴トークン 0・12.58 MB 状態のみ）* | **18/60 (30.0%)** | **34.8 tok（66.4倍圧縮）** | **4/10** | **3/10** | 0/10 | 1/10 | 2/10 | **8/10** |
| デフォルト（全文コンテキスト） | 41/60 (68.3%) | 2,309.3 tok | 10/10 | 7/10 | 6/10 | 4/10 | 5/10 | 9/10 |

- 学習の約 9 割が日本語短文だったにも関わらず、英語ゼロショットで **66.4 倍のプロンプト圧縮**、`single-session-user` 40%・`knowledge-update` 30%・`abstention` 80% を達成し、4 問では Sleep 整理がノイズを落としたことで全文コンテキストを上回りました。一方、複数セッション跨ぎのカウント（`multi-session 0/10`）や日時計算（`temporal 1/10`）は今後の英語マルチセッション学習や RAG 併用での伸びしろとして明確になっています。

### 5. `oMLX` 統合（`inkling-memt` 外部エンジンパッチ）
[**jundot/omlx**](https://github.com/jundot/omlx) 向けに、`Splash` と同じ `BaseEngine` 外部エンジン機構を使ったクリーンな統合パッチ（`omlx/engine/memt.py` + `omlx-memt.patch` + ユニットテスト）を [`omlx_integration/`](omlx_integration/README.md) に同梱しています。適用すると oMLX の管理画面から既存の `Inkling-2-Mini` モデルに対して直接 **Inkling MemT** を選択できます。

### 6. Apple Silicon 実測パフォーマンス
| 環境 | ロード | アクティブ / ピーク RAM | Prefill (2k tok) | 生成速度 |
| :--- | :---: | :---: | :---: | :---: |
| **M4 MacBook Air (24GB)** | 4.7s | **11.55 / 12.51 GiB** | ~5–8s | **15.4–18.2 tok/s** |
| **M5 MacBook Pro (128GB)** | 1.5–4.0s | **11.55 / 12.14 GiB** | **1.4–1.6s** | **44.5–46.5 tok/s** |

PyTorch ↔ M4 Metal MLX 数値等価性（全 8 スロット, BF16）: `max_read_diff = 6.32e-04`, `max_state_diff = 1.39e-03`。

---

## 参考文献・謝辞
- Base model: `thinkingmachines/Inkling-2-Mini` & `mlx-community/Inkling-2-Mini-oQ3e-mtp`
- MLX `inkling2` engine (`src/inkling_memt/inkling2/`): adapted from [oMLX](https://github.com/jundot/omlx) (Apache-2.0)
- MemT design & Qiita inspiration: MemTensor MemT-1.0-Nano / [kabedayo (Qiita)](https://qiita.com/kabedayo/items/da91cdaa747681f68b30)
- Phase 3 Sleep & Neural Write-Gate papers:
  - *Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference* ([arXiv:2605.26099](https://arxiv.org/abs/2605.26099))
  - *In-Place Test-Time Training* ([arXiv:2604.06169](https://arxiv.org/abs/2604.06169))
  - *Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories* ([arXiv:2606.03979](https://arxiv.org/abs/2606.03979))
  - *Can Scale Save Us From Plasticity Loss in Large Language Models?* ([arXiv:2606.24752](https://arxiv.org/abs/2606.24752))

## ライセンス
Apache License 2.0（詳細は [LICENSE](LICENSE) および [NOTICE](NOTICE) を参照）。

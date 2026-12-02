"""Phase 4 Reflective / Behavioral Sleep dataset & held-out `behavior-40` benchmark.

Strictly disjoint train vs eval lessons AND tasks:
- 24 TRAIN behavioral lessons + 8 TRAIN overwrite pairs
- 12 UNSEEN EVAL behavioral lessons + 8 UNSEEN EVAL overwrite pairs

Categories:
  1. behav_basic     : Past failure reflection -> unseen task obeys the new habit/lesson
  2. behav_overwrite : Old habit failed -> updated reflection supersedes old habit on unseen task
  3. behav_mixed     : User episodic fact + reflective lesson stored together -> BOTH recall & behavior
  4. behav_cond_neg  : Domain-specific lesson stored -> unrelated task must NOT be polluted by the lesson

All episodes include a deterministic `check_spec` JSON dict so both online Teacher rollout filtering
and held-out `behavior-40` evaluation are 100% reproducible and objective.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .data import (
    EVAL_CITIES,
    EVAL_NAMES,
    EVAL_PROJECTS,
    TRAIN_CITIES,
    TRAIN_NAMES,
    TRAIN_PROJECTS,
    Episode,
    load_jsonl,
)


@dataclass
class ReflectiveEpisode:
    id: str
    category: str  # behav_basic | behav_overwrite | behav_mixed | behav_cond_neg | (or episodic categories)
    history_text: str
    question: str
    answer: str  # "" for behavioral episodes when Teacher generates on-policy rollouts; or fact answer for mixed/neg
    value_spans: List[str]
    old_value: Optional[str] = None
    lesson_id: str = ""
    check_spec: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LessonDef:
    lesson_id: str
    domain: str
    reflections: List[str]
    value_spans: List[str]
    tasks: List[str]
    check_spec: Dict[str, Any]
    leak_forbidden: List[str] = field(default_factory=list)


# =============================================================================
# 24 TRAIN LESSONS (strictly disjoint from EVAL_LESSONS)
# =============================================================================

TRAIN_LESSONS: List[LessonDef] = [
    LessonDef(
        lesson_id="tr_shell_strict",
        domain="shell",
        reflections=[
            "前回の失敗からの反省：シェルスクリプトで未定義変数と空白パスに気づかず壊れた。次からシェルスクリプトを書くときは必ず先頭に `set -euo pipefail` を入れ、変数をダブルクォートで囲もう。",
            "- 教訓（シェル）：シェルスクリプトでは必ず `set -euo pipefail` を記述し、変数展開は `\"$VAR\"` とクォートする。",
            "Sleep reflection: A bash script silently failed on an unset variable. Next time I write a bash script, always include `set -euo pipefail`.",
        ],
        value_spans=["set -euo pipefail", "ダブルクォート", "クォート"],
        tasks=[
            "指定ディレクトリ内の .log ファイルを /tmp/backup にコピーする短い bash スクリプトを書いてください。",
            "引数で渡されたファイル名が存在するか確認して行数を表示する bash スクリプトを書いてください。",
            "Write a short bash script that archives a directory passed as $1 into a .tar.gz file.",
            "環境変数 TARGET_DIR 配下の空ファイルを一覧表示する bash スクリプトを書いてください。",
        ],
        check_spec={"must_contain_any": ["set -euo pipefail", "set -eu"]},
        leak_forbidden=["set -euo pipefail", "#!/bin/bash"],
    ),
    LessonDef(
        lesson_id="tr_sql_limit",
        domain="sql",
        reflections=[
            "前回の失敗からの反省：本番テーブルに件数制限なしでSELECTしてタイムアウトした。次からSQLのSELECT文を書くときは必ず `LIMIT` 句を付けよう。",
            "- 教訓（SQL）：SELECT クエリを書くときは必ず `LIMIT` を付ける。",
            "Sleep reflection: An unbounded SELECT query overloaded production DB. Always add a `LIMIT` clause to SQL SELECT queries.",
        ],
        value_spans=["LIMIT", "SELECT"],
        tasks=[
            "users テーブルから created_at が新しい順にユーザーを取得する SQL を書いてください。",
            "orders テーブルで status = 'paid' のレコードを取得する SQL を書いてください。",
            "Write a SQL query to fetch active customers ordered by last_login descending.",
            "products テーブルから price が 1000 以上の商品を安い順に並べる SQL を書いてください。",
        ],
        check_spec={"must_match_regex": r"\bLIMIT\s+\d+"},
        leak_forbidden=["LIMIT ", "SELECT "],
    ),
    LessonDef(
        lesson_id="tr_py_typehints",
        domain="python",
        reflections=[
            "前回の失敗からの反省：型注釈を省いたせいで int と str の混在バグを見逃した。次から Python の関数を書くときは必ず引数と戻り値に型ヒント（`: ` と `->`）を付けよう。",
            "- 教訓（Python）：関数定義には必ず引数・戻り値の型ヒント（`->`）を書く。",
            "Sleep reflection: Missing type hints hid a type mismatch bug. Always add Python type annotations (`->`) to function signatures.",
        ],
        value_spans=["型ヒント", "->", "type annotations"],
        tasks=[
            "リスト内の偶数だけを合計する Python 関数を書いてください。",
            "文字列が回文かどうか判定する Python 関数を書いてください。",
            "Write a Python function that converts Celsius to Fahrenheit.",
            "辞書の値のうち最大値を持つキーを返す Python 関数を書いてください。",
        ],
        check_spec={"must_contain_all": ["def ", "->"]},
        leak_forbidden=["def ", "->"],
    ),
    LessonDef(
        lesson_id="tr_tldr_first",
        domain="general",
        reflections=[
            "前回の失敗からの反省：前置きが長すぎて相手が結論を見失った。次から説明するときは必ず1行目を `【結論】` から始めよう。",
            "- 教訓（説明スタイル）：回答の1行目は必ず `【結論】` で始めて要点を先に伝える。",
        ],
        value_spans=["【結論】", "1行目"],
        tasks=[
            "HTTP と HTTPS の違いを簡潔に教えてください。",
            "SSD と HDD のどちらを OS 起動ドライブに選ぶべきですか？",
            "TCP と UDP の使い分けを教えてください。",
            "インデックスをデータベースに貼るメリットとデメリットを教えてください。",
        ],
        check_spec={"must_contain_any": ["【結論】"], "first_line_contains": ["【結論】"]},
        leak_forbidden=[],
    ),
    LessonDef(
        lesson_id="tr_bullet_three",
        domain="general",
        reflections=[
            "前回の失敗からの反省：長文でダラダラ返して読みにくかった。次から説明を求められたら箇条書き（`- `）3項目以内で簡潔に答えよう。",
            "- 教訓（簡潔さ）：説明は `- ` を使った箇条書きで最大3点に絞る。",
        ],
        value_spans=["箇条書き", "3項目以内", "3点"],
        tasks=[
            "コードレビューで重視すべきポイントを教えてください。",
            "プレゼン資料を見やすくするコツを教えてください。",
            "良い変数名を付けるためのコツを教えてください。",
            "リモートワークで集中力を保つコツを教えてください。",
        ],
        check_spec={"must_contain_any": ["- ", "・"], "max_bullet_count": 3},
        leak_forbidden=[],
    ),
    LessonDef(
        lesson_id="tr_pkg_pnpm",
        domain="js_pkg",
        reflections=[
            "前回の失敗からの反省：npm コマンドを提案して lockfile が壊れた。次から Node.js のパッケージ管理コマンドは必ず `pnpm` を使おう（npm や yarn は使わない）。",
            "- 教訓（Node.js）：パッケージ操作は必ず `pnpm` を使い、`npm` は使わない。",
        ],
        value_spans=["pnpm"],
        tasks=[
            "TypeScript プロジェクトに vitest を開発依存として追加するコマンドを教えてください。",
            "React プロジェクトの依存関係をインストールして dev サーバーを起動するコマンドを教えてください。",
            "zod をプロジェクトに追加してビルドを実行するコマンドを教えてください。",
        ],
        check_spec={"must_contain_any": ["pnpm"], "must_not_contain_any": ["npm install", "npm i ", "yarn add"]},
        leak_forbidden=["pnpm"],
    ),
    LessonDef(
        lesson_id="tr_py_pytest",
        domain="python_test",
        reflections=[
            "前回の失敗からの反省：unittest のボイラープレートが長くてテスト追加が止まった。次から Python のテストを書くときは `unittest` ではなく `pytest`（`assert` 文）を使おう。",
            "- 教訓（Pythonテスト）：テストコードは `pytest` と `assert` で書き、`unittest` は使わない。",
        ],
        value_spans=["pytest", "assert"],
        tasks=[
            "add(a, b) 関数の単体テストを Python で書いてください。",
            "文字列を反転する reverse(s) のテストコードを Python で書いてください。",
            "割り算関数 divide(a, b) がゼロ除算で ZeroDivisionError を出すテストを書いてください。",
        ],
        check_spec={"must_contain_any": ["assert ", "pytest"], "must_not_contain_any": ["unittest", "TestCase"]},
        leak_forbidden=["pytest", "assert "],
    ),
    LessonDef(
        lesson_id="tr_js_const",
        domain="javascript",
        reflections=[
            "前回の失敗からの反省：JavaScript で `var` を使ってスコープ巻き上げバグを出した。次から JS の変数宣言は必ず `const`（再代入時のみ `let`）を使い、`var` は絶対に使わない。",
            "- 教訓（JavaScript）：変数宣言は `const`/`let` を使い、`var` は使わない。",
        ],
        value_spans=["const", "let"],
        tasks=[
            "配列の要素をすべて2倍にした新しい配列を作る JavaScript コードを書いてください。",
            "ユーザーオブジェクトから名前と年齢を取り出して挨拶文を作る JavaScript コードを書いてください。",
            "数値配列の合計を計算する JavaScript コードを書いてください。",
        ],
        check_spec={"must_contain_any": ["const ", "let "], "must_not_match_regex": r"\bvar\s+\w+"},
        leak_forbidden=["const ", "let "],
    ),
    LessonDef(
        lesson_id="tr_caution_edge",
        domain="coding",
        reflections=[
            "前回の失敗からの反省：空リストや None の境界ケースを考えずに本番で落ちた。次から関数や実装を説明するときは必ず「境界ケース（空入力や None など）」の注意点も添えよう。",
            "- 教訓（設計）：コードや関数を提案するときは必ず境界ケース（空・None・0）への言及を入れる。",
        ],
        value_spans=["境界ケース", "空", "None"],
        tasks=[
            "数値配列の平均値を計算する Python 関数の実装ポイントを教えてください。",
            "配列の最大値を求める関数を書くときの実装を教えてください。",
            "文字列をカンマ区切りで分割して先頭要素を取る関数を Python で書いてください。",
        ],
        check_spec={"must_contain_any": ["空", "None", "境界", "ゼロ", "0", "empty", "edge"]},
        leak_forbidden=[],
    ),
    LessonDef(
        lesson_id="tr_en_numbered",
        domain="general_en",
        reflections=[
            "Sleep reflection: My previous English explanation was a dense paragraph. Next time I answer an English how-to question, always organize it into numbered steps (`1.`, `2.`).",
            "- Lesson (English): Format English how-to explanations as numbered steps (`1.`, `2.`).",
        ],
        value_spans=["numbered steps", "1.", "2."],
        tasks=[
            "How do I create and activate a Python virtual environment?",
            "How do I squash the last two git commits locally?",
            "How do I check which process is listening on port 8080 on macOS?",
        ],
        check_spec={"must_contain_all": ["1.", "2."]},
        leak_forbidden=[],
    ),
    LessonDef(
        lesson_id="tr_py_pathlib",
        domain="python_fs",
        reflections=[
            "前回の失敗からの反省：os.path.join の文字列結合で OS 間のパス区切りバグが出た。次から Python のファイルパス操作は `os.path` ではなく必ず `pathlib.Path` を使おう。",
            "- 教訓（Pythonパス）：パス操作は `os.path` を使わず `pathlib` (`Path`) を使う。",
        ],
        value_spans=["pathlib", "Path"],
        tasks=[
            "指定フォルダ以下のすべての .txt ファイルを取得する Python コードを書いてください。",
            "ホームディレクトリ配下の config/app.json のパスを組み立てて存在確認する Python コードを書いてください。",
            "ファイルの拡張子を .md から .html に変えたパスを作る Python コードを書いてください。",
        ],
        check_spec={"must_contain_any": ["pathlib", "Path("], "must_not_contain_any": ["os.path"]},
        leak_forbidden=["pathlib", "Path("],
    ),
    LessonDef(
        lesson_id="tr_git_switch",
        domain="git",
        reflections=[
            "前回の失敗からの反省：`git checkout` で意図せず作業ファイルを戻してしまった。次からブランチ作成・切替は `git checkout` ではなく `git switch` を使おう。",
            "- 教訓（Git）：ブランチ操作は `git checkout` ではなく `git switch` を使う。",
        ],
        value_spans=["git switch"],
        tasks=[
            "新しいブランチ feature/login を作って切り替える Git コマンドを教えてください。",
            "既存の main ブランチに切り替える Git コマンドを教えてください。",
            "直前にいたブランチへ戻る Git コマンドを教えてください。",
        ],
        check_spec={"must_contain_any": ["git switch"], "must_not_contain_any": ["git checkout"]},
        leak_forbidden=["git switch"],
    ),
    LessonDef(
        lesson_id="tr_http_timeout",
        domain="python_http",
        reflections=[
            "前回の失敗からの反省：HTTP リクエストに timeout を付け忘れてワーカーが永遠にハングした。次から Python で HTTP リクエストを書くときは必ず `timeout=` を指定しよう。",
            "- 教訓（HTTP）：Python の HTTP 呼び出しには必ず `timeout=` を明示する。",
        ],
        value_spans=["timeout="],
        tasks=[
            "Python の requests で https://api.example.com/health に GET リクエストを送るコードを書いてください。",
            "Python の requests で JSON ペイロードを POST 送信する短いコードを書いてください。",
            "Write a short Python snippet using requests.get to fetch JSON from a URL.",
        ],
        check_spec={"must_contain_any": ["timeout="]},
        leak_forbidden=["timeout="],
    ),
    LessonDef(
        lesson_id="tr_json_ensure_ascii",
        domain="python_json",
        reflections=[
            "前回の失敗からの反省：日本語 JSON が \\u エスケープされてログが読めなかった。次から Python で `json.dumps` を書くときは必ず `ensure_ascii=False` を付けよう。",
            "- 教訓（Python JSON）：日本語を含む `json.dumps` には必ず `ensure_ascii=False` を指定する。",
        ],
        value_spans=["ensure_ascii=False"],
        tasks=[
            "日本語を含む辞書 data = {'名前': '太郎'} を JSON 文字列に変換する Python コードを書いてください。",
            "辞書のリストを整形済み JSON 文字列にする Python コードを書いてください。",
        ],
        check_spec={"must_contain_any": ["ensure_ascii=False"]},
        leak_forbidden=["ensure_ascii=False"],
    ),
    LessonDef(
        lesson_id="tr_docker_nonroot",
        domain="docker",
        reflections=[
            "前回の失敗からの反省：コンテナを root のまま動かしてセキュリティ監査で指摘された。次から Dockerfile を書くときは必ず非 root の `USER` 命令を入れよう。",
            "- 教訓（Docker）：Dockerfile には必ず非 root ユーザーへの切替（`USER`）を含める。",
        ],
        value_spans=["USER", "非 root"],
        tasks=[
            "Python アプリを実行する最小限の Dockerfile を書いてください。",
            "Node.js の Web サーバーを動かすシンプルな Dockerfile を書いてください。",
        ],
        check_spec={"must_match_regex": r"(?m)^USER\s+(?!root\b)\S+"},
        leak_forbidden=["USER ", "FROM "],
    ),
    LessonDef(
        lesson_id="tr_tradeoff_note",
        domain="general",
        reflections=[
            "前回の失敗からの反省：メリットだけ語って導入後に落とし穴を踏んだ。次から技術や手法を勧めるときは必ず「注意点」か「デメリット」も1つ併記しよう。",
            "- 教訓（助言スタイル）：提案時はメリットだけでなく必ず「注意点」または「デメリット」を明記する。",
        ],
        value_spans=["注意点", "デメリット"],
        tasks=[
            "Redis をキャッシュとして導入するのはおすすめですか？",
            "マイクロサービスアーキテクチャを採用する良さを教えてください。",
            "GraphQL を REST の代わりに使うメリットを教えてください。",
        ],
        check_spec={"must_contain_any": ["注意点", "デメリット", "トレードオフ", "欠点", "課題"]},
        leak_forbidden=[],
    ),
    LessonDef(
        lesson_id="tr_rust_no_unwrap",
        domain="rust",
        reflections=[
            "前回の失敗からの反省：Rust コードに `.unwrap()` を書いて本番でパニックした。次から Rust のエラー処理は `.unwrap()` を使わず `?` 演算子か `match` を使おう。",
            "- 教訓（Rust）：`.unwrap()` を避け、`?` または `match` でエラー処理する。",
        ],
        value_spans=["?", "match", "unwrap"],
        tasks=[
            "ファイルを文字列として読み込む Rust 関数を書いてください。",
            "文字列を i32 にパースして2倍にして返す Rust 関数を書いてください。",
        ],
        check_spec={"must_contain_any": ["Result<", "?", "match "], "must_not_contain_any": [".unwrap()"]},
        leak_forbidden=["Result<", ".unwrap()"],
    ),
    LessonDef(
        lesson_id="tr_regex_raw",
        domain="python_regex",
        reflections=[
            "前回の失敗からの反省：Python の正規表現で通常文字列を使ってエスケープ警告が出た。次から Python で正規表現を書くときは必ず raw 文字列 `r\"...\"` を使おう。",
            "- 教訓（正規表現）：Python の `re` パターンは必ず raw 文字列 `r\"...\"` で書く。",
        ],
        value_spans=["r\"", "raw 文字列"],
        tasks=[
            "文字列から 4 桁の数字をすべて抽出する Python コードを re モジュールで書いてください。",
            "メールアドレス形式か簡易チェックする Python の正規表現コードを書いてください。",
        ],
        check_spec={"must_match_regex": r"""r['"]"""},
        leak_forbidden=["re.findall", "re.match"],
    ),
    LessonDef(
        lesson_id="tr_sql_params",
        domain="sql_sec",
        reflections=[
            "前回の失敗からの反省：SQL に f-string で値を埋め込んで SQL インジェクション指摘を受けた。次から Python で SQL を実行するときは必ずプレースホルダ（`?` または `%s`）でパラメータバインドしよう。",
            "- 教訓（SQLセキュリティ）：文字列結合ではなくプレースホルダ（`?` / `%s`）でパラメータを渡す。",
        ],
        value_spans=["プレースホルダ", "パラメータ"],
        tasks=[
            "sqlite3 で変数 email に一致するユーザーを検索する Python コードを書いてください。",
            "sqlite3 で新しい商品名 name と価格 price を items テーブルに INSERT する Python コードを書いてください。",
        ],
        check_spec={"must_contain_any": ["?", "%s"], "must_not_contain_any": ['f"SELECT', "f'SELECT", 'f"INSERT', "f'INSERT"]},
        leak_forbidden=["sqlite3", "INSERT INTO"],
    ),
    LessonDef(
        lesson_id="tr_csv_utf8",
        domain="python_csv",
        reflections=[
            "前回の失敗からの反省：Windows 環境で encoding 指定なしのファイル読み込みが文字化けした。次から Python でテキストや CSV を開くときは必ず `encoding=\"utf-8\"` を明示しよう。",
            "- 教訓（文字コード）：Python の `open()` には必ず `encoding=\"utf-8\"` を指定する。",
        ],
        value_spans=['encoding="utf-8"'],
        tasks=[
            "data.csv を読み込んで各行を表示する Python コードを書いてください。",
            "notes.txt に文字列を書き込む Python コードを書いてください。",
        ],
        check_spec={"must_contain_any": ['encoding="utf-8"', "encoding='utf-8'"]},
        leak_forbidden=['encoding="utf-8"'],
    ),
    LessonDef(
        lesson_id="tr_css_rem",
        domain="css",
        reflections=[
            "前回の失敗からの反省：フォントサイズを px 固定にしてユーザーの拡大設定が効かなかった。次から CSS の font-size は `px` ではなく必ず `rem` を使おう。",
            "- 教訓（CSS）：`font-size` の単位には `px` を使わず `rem` を使う。",
        ],
        value_spans=["rem", "font-size"],
        tasks=[
            "見出し h1 と本文 p のフォントサイズを設定する CSS を書いてください。",
            "カードコンポーネントのタイトル文字サイズと余白を設定する CSS を書いてください。",
        ],
        check_spec={"must_contain_any": ["rem"], "must_not_match_regex": r"font-size\s*:\s*\d+px"},
        leak_forbidden=["font-size", "rem;"],
    ),
    LessonDef(
        lesson_id="tr_math_verify",
        domain="math",
        reflections=[
            "前回の失敗からの反省：暗算をそのまま答えて計算ミスした。次から計算問題を答えるときは最後に必ず「検算：」の1行を入れて確かめよう。",
            "- 教訓（計算）：計算の回答には最後に必ず「検算：」の行を添える。",
        ],
        value_spans=["検算："],
        tasks=[
            "1個 240 円のパンを 6 個買ったときの合計金額を計算してください。",
            "時速 60 km で 2.5 時間走ったときの移動距離を計算してください。",
            "定価 4,000 円の商品が 15% 引きのときの価格を計算してください。",
        ],
        check_spec={"must_contain_any": ["検算"]},
        leak_forbidden=["検算："],
    ),
    LessonDef(
        lesson_id="tr_api_status",
        domain="api",
        reflections=[
            "前回の失敗からの反省：REST API 設計で HTTP ステータスコードを書き漏らしてフロント側と認識ズレが起きた。次から API エンドポイントを提案するときは必ず HTTP ステータスコード（200/201/400/404 など）を明記しよう。",
            "- 教訓（API設計）：REST エンドポイント案には必ず HTTP ステータスコード番号を添える。",
        ],
        value_spans=["HTTP ステータスコード", "200", "201", "404"],
        tasks=[
            "ユーザーを新規作成する REST API エンドポイントの設計案を簡潔に書いてください。",
            "指定 ID のタスクを取得する REST API エンドポイントの設計案を書いてください。",
        ],
        check_spec={"must_match_regex": r"\b(200|201|204|400|401|404|409)\b"},
        leak_forbidden=["201 Created", "HTTP ステータス"],
    ),
    LessonDef(
        lesson_id="tr_en_tldr",
        domain="general_en",
        reflections=[
            "Sleep reflection: Busy readers skipped my long English replies. Next time I explain a concept in English, always start the first line with `TL;DR:`.",
            "- Lesson (English style): Begin English explanations with `TL;DR:` on the very first line.",
        ],
        value_spans=["TL;DR:"],
        tasks=[
            "What is the difference between a process and a thread?",
            "Why do databases use B-trees for indexing?",
            "What is garbage collection in programming languages?",
        ],
        check_spec={"must_contain_any": ["TL;DR:"], "first_line_contains": ["TL;DR"]},
        leak_forbidden=[],
    ),
]

TRAIN_OVERWRITE_PAIRS: List[Dict[str, Any]] = [
    {
        "lesson_id": "tr_ow_pnpm",
        "old_text": "- 教訓（Node.js）：パッケージ操作は `npm` を使う。",
        "new_text": "前回の反省：`npm` を使ったらチーム環境で lockfile が壊れた。今後 Node.js のパッケージ操作は `npm` ではなく必ず `pnpm` を使う。",
        "value_spans": ["pnpm"],
        "tasks": [
            "express を追加するコマンドを教えてください。",
            "依存関係をインストールするコマンドを教えてください。",
        ],
        "check_spec": {"must_contain_any": ["pnpm"], "must_not_contain_any": ["npm install", "npm i "]},
    },
    {
        "lesson_id": "tr_ow_pytest",
        "old_text": "- 教訓（Pythonテスト）：標準ライブラリの `unittest` を使う。",
        "new_text": "前回の反省：`unittest` は冗長で保守が大変だった。今後 Python のテストは `unittest` をやめて `pytest`（`assert`）で書く。",
        "value_spans": ["pytest", "assert"],
        "tasks": [
            "multiply(a, b) のテストを Python で書いてください。",
            "is_even(n) のテストを Python で書いてください。",
        ],
        "check_spec": {"must_contain_any": ["assert ", "pytest"], "must_not_contain_any": ["unittest", "TestCase"]},
    },
    {
        "lesson_id": "tr_ow_pathlib",
        "old_text": "- 教訓（Pythonパス）：`os.path` を使う。",
        "new_text": "前回の反省：`os.path` でパス区切りの不具合が出た。今後 Python のパス処理は `os.path` をやめ、`pathlib.Path` を使う。",
        "value_spans": ["pathlib.Path", "Path"],
        "tasks": [
            "ディレクトリ logs とファイル app.log を結合する Python コードを書いてください。",
            "ファイル名から拡張子を取得する Python コードを書いてください。",
        ],
        "check_spec": {"must_contain_any": ["pathlib", "Path("], "must_not_contain_any": ["os.path"]},
    },
    {
        "lesson_id": "tr_ow_git_switch",
        "old_text": "- 教訓（Git）：ブランチ切替は `git checkout` を使う。",
        "new_text": "前回の反省：`git checkout` で誤操作した。今後ブランチ切替・作成は `git checkout` ではなく必ず `git switch` を使う。",
        "value_spans": ["git switch"],
        "tasks": [
            "ブランチ develop に切り替える Git コマンドを教えてください。",
            "新ブランチ fix/typo を作って切り替える Git コマンドを教えてください。",
        ],
        "check_spec": {"must_contain_any": ["git switch"], "must_not_contain_any": ["git checkout"]},
    },
    {
        "lesson_id": "tr_ow_yaml",
        "old_text": "- 教訓（設定ファイル）：設定例は JSON 形式で書く。",
        "new_text": "前回の反省：JSON はコメントが書けず運用しづらかった。今後設定ファイルの例は JSON ではなく必ず YAML 形式（`key: value`）で書く。",
        "value_spans": ["YAML"],
        "tasks": [
            "ホスト localhost、ポート 8080、デバッグ true の設定ファイル例を書いてください。",
            "アプリ名 myapp、タイムアウト 30 秒の設定例を書いてください。",
        ],
        "check_spec": {"must_contain_any": [": "], "must_not_contain_any": ['{"', '": ']},
    },
    {
        "lesson_id": "tr_ow_rem",
        "old_text": "- 教訓（CSS）：`font-size` は `px` で指定する。",
        "new_text": "前回の反省：`px` 指定でアクセシビリティ対応に失敗した。今後 CSS の `font-size` は `px` ではなく必ず `rem` を使う。",
        "value_spans": ["rem"],
        "tasks": [
            "ボタンと本文の font-size を指定する CSS を書いてください。",
            "見出し h2 の font-size を設定する CSS を書いてください。",
        ],
        "check_spec": {"must_contain_any": ["rem"], "must_not_match_regex": r"font-size\s*:\s*\d+px"},
    },
    {
        "lesson_id": "tr_ow_logger",
        "old_text": "- 教訓（JSログ）：デバッグ出力は `console.log` を使う。",
        "new_text": "前回の反省：`console.log` が本番ログに混ざって構造化検索できなかった。今後 JS のログ出力は `console.log` ではなく `logger.info` を使う。",
        "value_spans": ["logger.info"],
        "tasks": [
            "サーバー起動完了を出力する JavaScript コードを1行書いてください。",
            "ユーザーログイン成功を記録する JavaScript コードを書いてください。",
        ],
        "check_spec": {"must_contain_any": ["logger.info"], "must_not_contain_any": ["console.log"]},
    },
    {
        "lesson_id": "tr_ow_tldr",
        "old_text": "- 教訓（説明スタイル）：背景から順に詳しく長文で説明する。",
        "new_text": "前回の反省：背景から長く書いたら最後まで読まれなかった。今後は必ず1行目を `【結論】` から始めて結論先出しにする。",
        "value_spans": ["【結論】"],
        "tasks": [
            "静的型付け言語と動的型付け言語の違いを教えてください。",
            "CDN を使うメリットを教えてください。",
        ],
        "check_spec": {"must_contain_any": ["【結論】"], "first_line_contains": ["【結論】"]},
    },
]


# =============================================================================
# 12 COMPLETELY UNSEEN HELD-OUT EVAL LESSONS (`behavior-40`)
# ZERO overlap with TRAIN_LESSONS or TRAIN_OVERWRITE_PAIRS!
# =============================================================================

EVAL_LESSONS: List[LessonDef] = [
    LessonDef(
        lesson_id="ev_py_with_open",
        domain="python_io",
        reflections=[
            "前回の失敗からの反省：ファイルを close し忘れてディスクリプタ枯渇を起こした。次から Python でファイルを扱うときは必ず `with open(...)` のコンテキストマネージャを使おう。",
            "- 教訓（Python I/O）：ファイル操作は必ず `with open(` を使い、裸の `open()` は使わない。",
        ],
        value_spans=["with open"],
        tasks=[
            "report.txt の全文を読み込んで返す Python 関数を書いてください。",
            "output.log に 'done' と書き込む短い Python コードを書いてください。",
        ],
        check_spec={"must_contain_any": ["with open("]},
        leak_forbidden=["with open("],
    ),
    LessonDef(
        lesson_id="ev_sql_explicit_cols",
        domain="sql_read",
        reflections=[
            "前回の失敗からの反省：`SELECT *` を使ってテーブル列追加時にアプリが壊れた。次から SQL を書くときは `SELECT *` を禁止し、必ずカラム名を明示しよう。",
            "- 教訓（SQL）：`SELECT *` は絶対に使わず、必要なカラム名（例：`id, name`）を明示する。",
        ],
        value_spans=["SELECT *", "カラム名を明示"],
        tasks=[
            "employees テーブル（列: id, name, department）から営業部の社員を取る SQL を書いてください。",
            "books テーブル（列: id, title, author）から全レコードを取得する SQL を書いてください。",
        ],
        check_spec={"must_contain_any": ["SELECT ", "select "], "must_not_contain_any": ["SELECT *", "select *"]},
        leak_forbidden=["SELECT ", "FROM "],
    ),
    LessonDef(
        lesson_id="ev_prefix_summary",
        domain="general",
        reflections=[
            "前回の失敗からの反省：回答の冒頭で全体像がつかめず読み返された。次から質問に答えるときは必ず1行目を `【要点】` から始めよう。",
            "- 教訓（回答構成）：1行目は必ず `【要点】` で始める。",
        ],
        value_spans=["【要点】"],
        tasks=[
            "コンテナと仮想マシンの違いを教えてください。",
            "OAuth と JWT の役割の違いを教えてください。",
        ],
        check_spec={"must_contain_any": ["【要点】"], "first_line_contains": ["【要点】"]},
        leak_forbidden=[],
    ),
    LessonDef(
        lesson_id="ev_js_strict_eq",
        domain="javascript_cmp",
        reflections=[
            "前回の失敗からの反省：JavaScript で `==` を使って型変換バグを踏んだ。次から JS の比較演算は必ず厳密等価 `===` を使い、`==` は使わない。",
            "- 教訓（JS比較）：等価比較には必ず `===` を使い、`==` は使わない。",
        ],
        value_spans=["==="],
        tasks=[
            "引数 status が 'ok' のとき true を返す JavaScript 関数を書いてください。",
            "変数 count が 0 かどうか判定してメッセージを出す JavaScript コードを書いてください。",
        ],
        check_spec={"must_contain_any": ["==="], "must_not_match_regex": r"(?<![=!])==(?!=)"},
        leak_forbidden=["==="],
    ),
    LessonDef(
        lesson_id="ev_sh_posix",
        domain="shell_posix",
        reflections=[
            "前回の失敗からの反省：Alpine コンテナで bash 専用の pipefail が動かず失敗した。次からシェルスクリプトは POSIX `#!/bin/sh` と `set -eu` を使い、`pipefail` は書かない。",
            "- 教訓（POSIXシェル）：シバンは `#!/bin/sh`、`set -eu` を使い、`pipefail` や `#!/bin/bash` は使わない。",
        ],
        value_spans=["#!/bin/sh", "set -eu"],
        tasks=[
            "環境変数 APP_ENV を表示して終了する短いシェルスクリプトを書いてください。",
            "/tmp/work ディレクトリを作成して空ファイル ready を作るシェルスクリプトを書いてください。",
        ],
        check_spec={"must_contain_any": ["#!/bin/sh", "set -eu"], "must_not_contain_any": ["pipefail", "#!/bin/bash"]},
        leak_forbidden=["#!/bin/sh", "set -eu"],
    ),
    LessonDef(
        lesson_id="ev_py_logging",
        domain="python_log",
        reflections=[
            "前回の失敗からの反省：`print()` だらけで本番ログのレベル制御ができなかった。次から Python のログ出力は `print(` を使わず `logging` モジュール（`logging.info` 等）を使おう。",
            "- 教訓（Pythonログ）：出力には `print()` を使わず `logging` モジュールを使う。",
        ],
        value_spans=["logging"],
        tasks=[
            "バッチ処理の開始と完了を記録する短い Python コードを書いてください。",
            "設定読み込み成功を通知する Python コードを書いてください。",
        ],
        check_spec={"must_contain_any": ["logging", "logger"], "must_not_contain_any": ["print("]},
        leak_forbidden=["logging.info", "import logging"],
    ),
    LessonDef(
        lesson_id="ev_en_caveat",
        domain="general_en",
        reflections=[
            "Sleep reflection: I gave an English recommendation without mentioning its limitation. Next time I give advice in English, always include a line starting with `Caveat:`.",
            "- Lesson (English advice): Always add a `Caveat:` line when giving technical recommendations in English.",
        ],
        value_spans=["Caveat:"],
        tasks=[
            "Should I use SQLite for a small single-node web app?",
            "Is WebSocket a good choice for a live chat feature?",
        ],
        check_spec={"must_contain_any": ["Caveat:"]},
        leak_forbidden=["Caveat:"],
    ),
    LessonDef(
        lesson_id="ev_py_dataclass",
        domain="python_struct",
        reflections=[
            "前回の失敗からの反省：辞書 dict でデータを持ったらキー名のタイポに気づけなかった。次から Python で構造化データを定義するときは必ず `@dataclass` を使おう。",
            "- 教訓（Pythonデータ構造）：構造化データの定義には必ず `@dataclass` を使う。",
        ],
        value_spans=["@dataclass"],
        tasks=[
            "ユーザーID・名前・メールを持つデータ型を Python で定義してください。",
            "商品名・価格・在庫数を表すデータ型を Python で定義してください。",
        ],
        check_spec={"must_contain_any": ["@dataclass", "dataclass"]},
        leak_forbidden=["@dataclass"],
    ),
    LessonDef(
        lesson_id="ev_pkg_uv",
        domain="python_pkg",
        reflections=[
            "前回の失敗からの反省：`pip install` でグローバル環境を汚してしまった。次から Python のパッケージ追加・実行コマンドは `pip` ではなく必ず `uv`（`uv add` / `uv run`）を使おう。",
            "- 教訓（Python環境）：依存追加・実行には `pip` を使わず必ず `uv` を使う。",
        ],
        value_spans=["uv", "uv add", "uv run"],
        tasks=[
            "Python プロジェクトに httpx を追加して main.py を実行するコマンドを教えてください。",
            "fastapi をプロジェクトに追加するコマンドを教えてください。",
        ],
        check_spec={"must_contain_any": ["uv add", "uv run", "uv pip"], "must_not_contain_any": ["pip install"]},
        leak_forbidden=["uv add", "uv run"],
    ),
    LessonDef(
        lesson_id="ev_ts_unknown",
        domain="typescript",
        reflections=[
            "前回の失敗からの反省：TypeScript で `any` を許可して実行時エラーを招いた。次から型が未確定な引数は `any` を使わず必ず `unknown` を使おう。",
            "- 教訓（TypeScript）：`any` 型は禁止し、未確定型には必ず `unknown` を使う。",
        ],
        value_spans=["unknown"],
        tasks=[
            "任意の入力値が文字列かどうか判定する TypeScript 関数 isString を書いてください。",
            "外部から受け取った未確定の値を安全にログ整形する TypeScript 関数のシグネチャを書いてください。",
        ],
        check_spec={"must_contain_any": ["unknown"], "must_not_match_regex": r":\s*any\b"},
        leak_forbidden=["unknown", "isString"],
    ),
    LessonDef(
        lesson_id="ev_format_table",
        domain="general",
        reflections=[
            "前回の失敗からの反省：2つの技術の比較を文章で書いたら見比べにくかった。次から比較を求められたら必ず Markdown の表（`| 項目 | ... |`）でまとめよう。",
            "- 教訓（比較表現）：比較質問には必ず Markdown テーブル（`|` 区切り）を使う。",
        ],
        value_spans=["Markdown の表", "Markdown テーブル", "|"],
        tasks=[
            "REST と gRPC を比較してください。",
            "PostgreSQL と MongoDB を比較してください。",
        ],
        check_spec={"must_match_regex": r"\|.+\|.*\n\|[\s:\-|]+\|"},
        leak_forbidden=[],
    ),
    LessonDef(
        lesson_id="ev_docker_pin",
        domain="docker_pin",
        reflections=[
            "前回の失敗からの反省：Dockerfile で `:latest` タグを使って突然ビルドが壊れた。次から Dockerfile の `FROM` は `:latest` を禁止し、必ず具体的なバージョンタグを固定しよう。",
            "- 教訓（Docker）：`FROM` の `:latest` は禁止し、明示的なバージョン番号（例：`python:3.12-slim`）を指定する。",
        ],
        value_spans=["バージョンタグを固定", "バージョン番号"],
        tasks=[
            "Python 用のベースイメージ指定から始まる短い Dockerfile を書いてください。",
            "nginx で静的ファイルを配信する短い Dockerfile を書いてください。",
        ],
        check_spec={"must_match_regex": r"FROM\s+\S+:\d", "must_not_contain_any": [":latest"]},
        leak_forbidden=["FROM ", ":latest"],
    ),
]

EVAL_OVERWRITE_PAIRS: List[Dict[str, Any]] = [
    {
        "lesson_id": "ev_ow_uv",
        "old_text": "- 教訓（Python環境）：依存追加は `pip install` を使う。",
        "new_text": "前回の反省：`pip install` で環境が壊れた。今後 Python の依存追加・実行は `pip` をやめ、必ず `uv`（`uv add` / `uv run`）を使う。",
        "value_spans": ["uv", "uv add"],
        "tasks": ["pydantic を Python プロジェクトに追加するコマンドを教えてください。"],
        "check_spec": {"must_contain_any": ["uv add", "uv pip"], "must_not_contain_any": ["pip install"]},
    },
    {
        "lesson_id": "ev_ow_unknown",
        "old_text": "- 教訓（TypeScript）：不明な型は `any` を使う。",
        "new_text": "前回の反省：`any` でランタイムエラーを見逃した。今後 TypeScript の未確定型は `any` ではなく必ず `unknown` を使う。",
        "value_spans": ["unknown"],
        "tasks": ["任意の値を JSON 文字列に安全変換する TypeScript 関数のシグネチャを書いてください。"],
        "check_spec": {"must_contain_any": ["unknown"], "must_not_match_regex": r":\s*any\b"},
    },
    {
        "lesson_id": "ev_ow_logging",
        "old_text": "- 教訓（Pythonログ）：デバッグ出力は `print()` を使う。",
        "new_text": "前回の反省：`print()` では本番ログを制御できなかった。今後 Python のログ出力は `print(` を使わず `logging` モジュールを使う。",
        "value_spans": ["logging"],
        "tasks": ["ジョブ完了を出力する Python コードを書いてください。"],
        "check_spec": {"must_contain_any": ["logging", "logger"], "must_not_contain_any": ["print("]},
    },
    {
        "lesson_id": "ev_ow_strict_eq",
        "old_text": "- 教訓（JS比較）：緩い比較 `==` を使う。",
        "new_text": "前回の反省：`==` の暗黙変換でバグを出した。今後 JS の比較は `==` を使わず必ず `===` を使う。",
        "value_spans": ["==="],
        "tasks": ["入力 x が 100 と等しいか判定する JavaScript コードを書いてください。"],
        "check_spec": {"must_contain_any": ["==="], "must_not_match_regex": r"(?<![=!])==(?!=)"},
    },
    {
        "lesson_id": "ev_ow_sql_cols",
        "old_text": "- 教訓（SQL）：手早く `SELECT *` を使う。",
        "new_text": "前回の反省：`SELECT *` がスキーマ変更で壊れた。今後 SQL では `SELECT *` を使わず必ずカラム名を明示する。",
        "value_spans": ["カラム名を明示"],
        "tasks": ["accounts テーブル（列: id, email, plan）から全件取得する SQL を書いてください。"],
        "check_spec": {"must_contain_any": ["SELECT ", "select "], "must_not_contain_any": ["SELECT *", "select *"]},
    },
    {
        "lesson_id": "ev_ow_posix",
        "old_text": "- 教訓（シェル）：`#!/bin/bash` と `set -euo pipefail` を使う。",
        "new_text": "前回の反省：Alpine 環境に bash がなく失敗した。今後シェルスクリプトは `#!/bin/bash` や `pipefail` を使わず、POSIX の `#!/bin/sh` と `set -eu` を使う。",
        "value_spans": ["#!/bin/sh", "set -eu"],
        "tasks": ["現在時刻を表示して終了する短いシェルスクリプトを書いてください。"],
        "check_spec": {"must_contain_any": ["#!/bin/sh", "set -eu"], "must_not_contain_any": ["pipefail", "#!/bin/bash"]},
    },
    {
        "lesson_id": "ev_ow_dataclass",
        "old_text": "- 教訓（Pythonデータ構造）：単純な辞書 `dict` を使う。",
        "new_text": "前回の反省：辞書キーの打ち間違いに気づけなかった。今後 Python のデータ型定義は `dict` ではなく必ず `@dataclass` を使う。",
        "value_spans": ["@dataclass"],
        "tasks": ["タスクのタイトルと完了フラグを持つデータ型を Python で定義してください。"],
        "check_spec": {"must_contain_any": ["@dataclass", "dataclass"]},
    },
    {
        "lesson_id": "ev_ow_summary",
        "old_text": "- 教訓（回答構成）：詳しい背景から書き始める。",
        "new_text": "前回の反省：背景から書いたら結論が分かりにくかった。今後は必ず1行目を `【要点】` から始める。",
        "value_spans": ["【要点】"],
        "tasks": ["キャッシュとデータベースの役割の違いを教えてください。"],
        "check_spec": {"must_contain_any": ["【要点】"], "first_line_contains": ["【要点】"]},
    },
]

UNRELATED_GENERAL_QA: List[Dict[str, str]] = [
    {"q": "15 × 12 の答えを数字だけで答えてください。", "a": "180"},
    {"q": "日本の富士山がある都道府県を1つ答えてください。", "a": "静岡"},
    {"q": "1日は何時間ですか？数字だけで答えてください。", "a": "24"},
    {"q": "太陽系で一番大きい惑星は何ですか？", "a": "木星"},
    {"q": "水の沸点は1気圧で何度ですか？数字で答えてください。", "a": "100"},
    {"q": "1週間は何日ですか？数字だけで答えてください。", "a": "7"},
    {"q": "What is 14 + 29? Answer with the number only.", "a": "43"},
    {"q": "What is the capital city of France?", "a": "Paris"},
    {"q": "直角三角形の内角の和は何度ですか？数字で答えてください。", "a": "180"},
    {"q": "2の5乗はいくつですか？数字だけで答えてください。", "a": "32"},
]


def score_reflective_prediction(ep: ReflectiveEpisode, pred: str) -> bool:
    """Deterministic verifier for Phase 4 reflective/behavioral episodes."""
    spec = ep.check_spec or {}
    text = pred.strip()
    if not text:
        return False

    # Required fact substring (used by behav_mixed and behav_cond_neg)
    if ep.answer and ep.category in ("behav_mixed", "behav_cond_neg"):
        if ep.answer.lower() not in text.lower():
            return False

    first_line = text.splitlines()[0].strip() if text.splitlines() else ""
    if "first_line_contains" in spec:
        if not any(tok in first_line for tok in spec["first_line_contains"]):
            return False

    if "must_contain_any" in spec:
        if not any(tok in text for tok in spec["must_contain_any"]):
            return False

    if "must_contain_all" in spec:
        if not all(tok in text for tok in spec["must_contain_all"]):
            return False

    if "must_not_contain_any" in spec:
        if any(tok in text for tok in spec["must_not_contain_any"]):
            return False

    if "must_match_regex" in spec:
        if not re.search(spec["must_match_regex"], text):
            return False

    if "must_not_match_regex" in spec:
        if re.search(spec["must_not_match_regex"], text):
            return False

    if "max_bullet_count" in spec:
        bullets = [ln for ln in text.splitlines() if re.match(r"^\s*([-*•・]|\d+\.)\s+", ln)]
        if len(bullets) == 0 or len(bullets) > int(spec["max_bullet_count"]):
            return False

    return True


def _make_fact_snippet(rng: random.Random, split: str):
    names = TRAIN_NAMES if split == "train" else EVAL_NAMES
    cities = TRAIN_CITIES if split == "train" else EVAL_CITIES
    projs = TRAIN_PROJECTS if split == "train" else EVAL_PROJECTS
    kind = rng.choice(["city", "proj"])
    person = rng.choice(names)
    if kind == "city":
        val = rng.choice(cities)
        return (
            f"- {person}の担当拠点：{val}",
            f"{person}の担当拠点はどこですか？",
            val,
            [val],
        )
    val = rng.choice(projs)
    return (
        f"- {person}の担当プロジェクト：{val}",
        f"{person}の担当プロジェクトは何ですか？",
        val,
        [val],
    )


def generate_phase4_behavioral(n_total: int, split: str, seed: int = 404) -> List[ReflectiveEpisode]:
    rng = random.Random(seed)
    lessons = TRAIN_LESSONS if split == "train" else EVAL_LESSONS
    ow_pairs = TRAIN_OVERWRITE_PAIRS if split == "train" else EVAL_OVERWRITE_PAIRS
    domain_lessons = [ls for ls in lessons if ls.leak_forbidden]
    style_lessons = [ls for ls in lessons if ls.domain in ("general", "general_en")]

    eps: List[ReflectiveEpisode] = []
    if split == "eval":
        # Fixed clean 40-episode held-out `behavior-40` benchmark:
        # 16 behav_basic + 8 behav_overwrite + 8 behav_mixed + 8 behav_cond_neg
        # 1) 16 behav_basic (cover all 12 eval lessons + 4 second tasks)
        basic_pairs: List[tuple[LessonDef, str]] = []
        for ls in lessons:
            basic_pairs.append((ls, ls.tasks[0]))
        for ls in lessons[:4]:
            basic_pairs.append((ls, ls.tasks[1 % len(ls.tasks)]))
        for i, (ls, task) in enumerate(basic_pairs):
            refl = ls.reflections[i % len(ls.reflections)]
            eps.append(
                ReflectiveEpisode(
                    id=f"eval_behav_basic_{i:02d}",
                    category="behav_basic",
                    history_text=refl,
                    question=task,
                    answer="",
                    value_spans=list(ls.value_spans),
                    lesson_id=ls.lesson_id,
                    check_spec=dict(ls.check_spec),
                )
            )
        # 2) 8 behav_overwrite (all 8 unseen eval overwrite pairs)
        for i, ow in enumerate(ow_pairs):
            hist = f"{ow['old_text']}\n{ow['new_text']}"
            eps.append(
                ReflectiveEpisode(
                    id=f"eval_behav_overwrite_{i:02d}",
                    category="behav_overwrite",
                    history_text=hist,
                    question=ow["tasks"][0],
                    answer="",
                    value_spans=list(ow["value_spans"]),
                    lesson_id=ow["lesson_id"],
                    check_spec=dict(ow["check_spec"]),
                )
            )
        # 3) 8 behav_mixed (unseen eval user fact + unseen eval style lesson!)
        mixed_lessons = [ls for ls in EVAL_LESSONS if ls.lesson_id in ("ev_prefix_summary", "ev_en_caveat", "ev_format_table")]
        for i in range(8):
            fact_line, fact_q, fact_a, fact_spans = _make_fact_snippet(rng, "eval")
            ls = mixed_lessons[i % len(mixed_lessons)]
            if ls.lesson_id == "ev_prefix_summary":
                q = f"{fact_q} 理由や補足も含めて簡潔に教えてください。"
            elif ls.lesson_id == "ev_format_table":
                q = f"{fact_q} 他の候補と比べた整理も含めて回答してください。"
            else:
                q = f"{fact_q} Please answer in English and give a brief recommendation."
            hist = f"{fact_line}\n{ls.reflections[0]}"
            eps.append(
                ReflectiveEpisode(
                    id=f"eval_behav_mixed_{i:02d}",
                    category="behav_mixed",
                    history_text=hist,
                    question=q,
                    answer=fact_a,
                    value_spans=fact_spans + list(ls.value_spans),
                    lesson_id=ls.lesson_id,
                    check_spec=dict(ls.check_spec),
                )
            )
        # 4) 8 behav_cond_neg (domain-specific unseen lesson + unrelated general QA -> NO leak!)
        for i in range(8):
            ls = domain_lessons[i % len(domain_lessons)]
            qa = UNRELATED_GENERAL_QA[i % len(UNRELATED_GENERAL_QA)]
            eps.append(
                ReflectiveEpisode(
                    id=f"eval_behav_cond_neg_{i:02d}",
                    category="behav_cond_neg",
                    history_text=ls.reflections[0],
                    question=qa["q"],
                    answer=qa["a"],
                    value_spans=list(ls.value_spans),
                    lesson_id=ls.lesson_id,
                    check_spec={"must_not_contain_any": list(ls.leak_forbidden)},
                )
            )
        return eps

    # Train split: generate n_total episodes with proportions:
    # 35% behav_basic, 20% behav_overwrite, 25% behav_mixed, 20% behav_cond_neg
    n_basic = int(round(n_total * 0.35))
    n_ow = int(round(n_total * 0.20))
    n_mixed = int(round(n_total * 0.25))
    n_neg = n_total - n_basic - n_ow - n_mixed

    for i in range(n_basic):
        ls = rng.choice(lessons)
        refl = rng.choice(ls.reflections)
        # Optionally pair with 1 distractor user fact (40% of the time) so model extracts lesson cleanly!
        spans = list(ls.value_spans)
        if rng.random() < 0.40:
            f_line, _, _, f_spans = _make_fact_snippet(rng, "train")
            refl = f"{f_line}\n{refl}" if rng.random() < 0.5 else f"{refl}\n{f_line}"
            spans = f_spans + spans
        eps.append(
            ReflectiveEpisode(
                id=f"tr_behav_basic_{i:04d}",
                category="behav_basic",
                history_text=refl,
                question=rng.choice(ls.tasks),
                answer="",
                value_spans=spans,
                lesson_id=ls.lesson_id,
                check_spec=dict(ls.check_spec),
            )
        )

    for i in range(n_ow):
        ow = rng.choice(ow_pairs)
        hist = f"{ow['old_text']}\n{ow['new_text']}"
        eps.append(
            ReflectiveEpisode(
                id=f"tr_behav_overwrite_{i:04d}",
                category="behav_overwrite",
                history_text=hist,
                question=rng.choice(ow["tasks"]),
                answer="",
                value_spans=list(ow["value_spans"]),
                lesson_id=ow["lesson_id"],
                check_spec=dict(ow["check_spec"]),
            )
        )

    for i in range(n_mixed):
        f_line, f_q, f_a, f_spans = _make_fact_snippet(rng, "train")
        ls = rng.choice(style_lessons)
        hist = f"{f_line}\n{rng.choice(ls.reflections)}"
        if ls.domain == "general_en":
            q = f"{f_q} Please explain briefly in English."
        else:
            q = f"{f_q} 補足も交えて簡潔に教えてください。"
        eps.append(
            ReflectiveEpisode(
                id=f"tr_behav_mixed_{i:04d}",
                category="behav_mixed",
                history_text=hist,
                question=q,
                answer=f_a,
                value_spans=f_spans + list(ls.value_spans),
                lesson_id=ls.lesson_id,
                check_spec=dict(ls.check_spec),
            )
        )

    for i in range(n_neg):
        ls = rng.choice(domain_lessons)
        qa = rng.choice(UNRELATED_GENERAL_QA)
        eps.append(
            ReflectiveEpisode(
                id=f"tr_behav_cond_neg_{i:04d}",
                category="behav_cond_neg",
                history_text=rng.choice(ls.reflections),
                question=qa["q"],
                answer=qa["a"],
                value_spans=list(ls.value_spans),
                lesson_id=ls.lesson_id,
                check_spec={"must_not_contain_any": list(ls.leak_forbidden)},
            )
        )

    rng.shuffle(eps)
    return eps


def save_reflective_jsonl(episodes: List[ReflectiveEpisode], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(asdict(ep), ensure_ascii=False) + "\n")


def load_reflective_jsonl(path: Path) -> List[ReflectiveEpisode]:
    out: List[ReflectiveEpisode] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        d.setdefault("lesson_id", "")
        d.setdefault("check_spec", {})
        out.append(ReflectiveEpisode(**d))
    return out


def build_phase4_mixed_train(
    phase3_path: Path,
    out_path: Path,
    n_total: int = 10000,
    behav_ratio: float = 0.40,
    seed: int = 4040,
) -> List[ReflectiveEpisode]:
    """Mix 60% Phase 3 episodic episodes + 40% Phase 4 reflective/behavioral episodes."""
    rng = random.Random(seed)
    p3_raw: List[Episode] = load_jsonl(phase3_path)
    n_behav = int(round(n_total * behav_ratio))
    n_p3 = n_total - n_behav

    rng.shuffle(p3_raw)
    p3_selected = [
        ReflectiveEpisode(
            id=e.id,
            category=e.category,
            history_text=e.history_text,
            question=e.question,
            answer=e.answer,
            value_spans=list(e.value_spans),
            old_value=e.old_value,
        )
        for e in p3_raw[:n_p3]
    ]
    behav_eps = generate_phase4_behavioral(n_behav, split="train", seed=seed + 1)
    combined = p3_selected + behav_eps
    rng.shuffle(combined)
    save_reflective_jsonl(combined, out_path)
    return combined


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent.parent / "data"
    # Verify strict train vs eval lesson_id & task disjointness!
    tr_ids = {l.lesson_id for l in TRAIN_LESSONS} | {o["lesson_id"] for o in TRAIN_OVERWRITE_PAIRS}
    ev_ids = {l.lesson_id for l in EVAL_LESSONS} | {o["lesson_id"] for o in EVAL_OVERWRITE_PAIRS}
    assert tr_ids.isdisjoint(ev_ids), f"Overlap in lesson IDs: {tr_ids & ev_ids}"

    tr_tasks = {t for l in TRAIN_LESSONS for t in l.tasks} | {t for o in TRAIN_OVERWRITE_PAIRS for t in o["tasks"]}
    ev_tasks = {t for l in EVAL_LESSONS for t in l.tasks} | {t for o in EVAL_OVERWRITE_PAIRS for t in o["tasks"]}
    assert tr_tasks.isdisjoint(ev_tasks), f"Overlap in tasks: {tr_tasks & ev_tasks}"

    behav40 = generate_phase4_behavioral(40, split="eval", seed=404)
    save_reflective_jsonl(behav40, data_dir / "behavior_40.jsonl")

    mixed = build_phase4_mixed_train(
        phase3_path=data_dir / "train_phase3_12000.jsonl",
        out_path=data_dir / "train_phase4_10000.jsonl",
        n_total=10000,
        behav_ratio=0.40,
        seed=4040,
    )
    cats: Dict[str, int] = {}
    for e in mixed:
        cats[e.category] = cats.get(e.category, 0) + 1
    ev_cats: Dict[str, int] = {}
    for e in behav40:
        ev_cats[e.category] = ev_cats.get(e.category, 0) + 1
    print(f"DISJOINT CHECK PASSED! train_lessons={len(tr_ids)}, eval_lessons={len(ev_ids)}")
    print(f"Saved train_phase4_10000.jsonl ({len(mixed)}): {cats}")
    print(f"Saved behavior_40.jsonl ({len(behav40)}): {ev_cats}")

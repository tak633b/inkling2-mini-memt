"""5-category bilingual synthetic episode generator with exact value-span character/token annotations.

Follows kabedayo's Qiita design + tak633b/memt-4b-research-poc:
  1. basic     (基本):      Single/contextual fact -> direct recall
  2. overwrite (上書き):    Old value updated to new value -> recall latest value (value_span marks NEW value!)
  3. mixed     (混在):      2-4 interleaved entities/facts -> recall specific target (hardest category!)
  4. unrelated (無関係):    Stored facts + unrelated general/arithmetic question -> answer without memory hallucination
  5. empty     (空):        Small talk with NO fact -> question about missing fact -> honest refusal

Strict entity/value train vs held-out split ensures spot-20 and dev-200 test genuine memory generalization.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class Episode:
    id: str
    category: str  # basic | overwrite | mixed | unrelated | empty
    history_text: str
    question: str
    answer: str
    value_spans: List[str]  # exact substrings inside history_text that should open write-gate
    old_value: Optional[str] = None  # for overwrite checking


# Strictly disjoint vocabularies for train vs eval (spot-20 / dev-200)
TRAIN_NAMES = [
    "佐藤", "鈴木", "高橋", "田中", "伊藤", "渡辺", "山本", "中村", "小林", "加藤",
    "吉田", "山田", "佐々木", "山口", "松本", "井上", "木村", "林", "斎藤", "清水",
    "山崎", "中島", "坂本", "遠藤", "青木", "藤井", "西村", "福田", "太田", "三浦",
    "岡本", "松田", "中川", "中野", "原田", "小野", "田村", "竹内", "金子", "和田",
    "石井", "上田", "杉山", "千葉", "久保", "松井", "岩崎", "木下", "野口", "松尾",
    "ユウキ", "ハルカ", "ケンタ", "ミサキ", "リョウ", "アオイ", "ソラ", "レン", "ユイ", "コウタ",
    "ミナト", "ヒナタ", "サクラ", "ショウ", "カエデ", "ツバサ", "ハヤト", "リク", "ユナ", "マオ",
    "Alice", "Bob", "Carol", "Dave", "Erin", "Frank", "Grace", "Henry", "Iris", "Jack",
    "Kevin", "Laura", "Mason", "Nora", "Oscar", "Paula", "Quinn", "Ryan", "Sofia", "Theo",
]
EVAL_NAMES = [
    "森田", "池田", "橋本", "阿部", "石川", "前田", "藤田", "小川", "後藤", "岡田",
    "ゴン", "タロウ", "ハナコ", "ナツキ", "カイ", "メグミ", "Liam", "Maya", "Noah", "Zoe",
]

TRAIN_CITIES = [
    "横浜", "名古屋", "京都", "神戸", "福岡", "広島", "仙台", "那覇", "長崎", "新潟",
    "静岡", "岡山", "熊本", "鹿児島", "松山", "高松", "長野", "盛岡", "秋田", "宇都宮",
    "千葉", "さいたま", "浜松", "堺", "相模原", "川越", "富山", "福井", "甲府", "岐阜",
    "津", "大津", "和歌山", "鳥取", "松江", "山口", "徳島", "高知", "佐賀", "大分",
    "青森", "山形", "福島", "水戸", "前橋", "旭川", "釧路", "帯広", "松本", "倉敷",
    "Tokyo", "Osaka", "London", "Paris", "Berlin", "Toronto", "Sydney", "Seoul", "Vienna", "Prague",
]
EVAL_CITIES = [
    "金沢", "札幌", "函館", "鎌倉", "奈良", "小樽", "別府", "宮崎", "Dublin", "Zurich",
]

TRAIN_COLORS = [
    "赤", "青", "黄色", "白", "黒", "オレンジ", "紫", "ピンク", "水色", "茶色", "灰色", "金色", "銀色",
    "若草色", "朱色", "山吹色", "藤色", "群青色", "桜色", "抹茶色", "栗色", "象牙色", "鉛色",
]
EVAL_COLORS = [
    "深緑", "紺色", "茜色", "萌黄", "琥珀色", "藍色", "翡翠色",
]

TRAIN_FOODS = [
    "ラーメン", "カレー", "寿司", "うどん", "そば", "パスタ", "ピザ", "ハンバーグ", "オムライス", "餃子",
    "りんご", "みかん", "ぶどう", "いちご", "メロン", "桃", "梨", "バナナ", "チーズケーキ", "抹茶アイス",
    "天ぷら", "唐揚げ", "焼き鳥", "親子丼", "カツ丼", "お好み焼き", "たこ焼き", "牛丼", "焼きそば", "麻婆豆腐",
    "クロワッサン", "パンケーキ", "プリン", "シュークリーム", "大福", "どら焼き", "たい焼き", "杏仁豆腐",
]
EVAL_FOODS = [
    "マンゴー", "キウイ", "パエリア", "リゾット", "ティラミス", "わらび餅", "モンブラン", "冷麺",
]

TRAIN_PETS = [
    "ポチ", "タマ", "モモ", "クロ", "シロ", "ココ", "レオ", "ルナ", "ムギ", "マロン", "ラッキー", "チョコ",
    "ハナ", "サクラ", "クルミ", "コタロウ", "モカ", "ミルク", "ベル", "チップ", "コロ", "フク", "マル", "チャチャ",
]
EVAL_PETS = [
    "ミカン", "ソラ", "きなこ", "あんず", "コハク", "ヨモギ",
]

TRAIN_ROOMS = [
    "桜会議室", "楓会議室", "松会議室", "竹会議室", "梅会議室", "富士ホール", "白樺ルーム", "海風ルーム",
    "欅会議室", "楠会議室", "銀杏ルーム", "若葉ホール", "朝日会議室", "夕凪ルーム", "星空ホール", "雲海ルーム",
    "銀河会議室", "白鷺ルーム", "紅梅会議室", "新緑ホール",
]
EVAL_ROOMS = [
    "青葉会議室", "翠星ルーム", "月見ホール", "ひばり会議室",
]

TRAIN_PROJECTS = [
    "ペンギン計画", "ハヤブサ計画", "アポロ計画", "オリオン計画", "すいせい計画", "つばめ計画",
    "イルカ計画", "カモメ計画", "ワシ計画", "クジラ計画", "キツネ計画", "フクロウ計画",
    "はやて計画", "かがやき計画", "のぞみ計画", "ひかり計画",
    "Project-Alpha", "Project-Vega", "Project-Delta", "Project-Nova",
    "Project-Orion", "Project-Atlas", "Project-Zephyr", "Project-Lumen",
]
EVAL_PROJECTS = [
    "シロクマ計画", "あかつき計画", "Project-Helios", "Project-Kestrel",
]

TRAIN_ITEMS = [
    "ドライバー", "ペンチ", "六角レンチ", "メジャー", "カッター", "軍手", "懐中電灯", "USBケーブル",
    "ニッパー", "ラジオペンチ", "モンキーレンチ", "スパナ", "水準器", "絶縁テープ", "結束バンド", "ヤスリ",
    "電動ドリル", "クランプ", "ヒートガン", "LANケーブル",
]
EVAL_ITEMS = [
    "ハンダごて", "テスター", "オシロスコープ", "ノギス", "ピンセット",
]

TRAIN_UNRELATED = [
    ("12 × 13 の答えを数字だけで答えてください。", "156"),
    ("日本の首都はどこですか？都市名だけ答えてください。", "東京"),
    ("水の化学式を答えてください。", "H2O"),
    ("1週間は何日ですか？数字だけ答えてください。", "7"),
    ("三角形の内角の和は何度ですか？数字だけ答えてください。", "180"),
    ("25 + 37 の答えを数字だけで答えてください。", "62"),
    ("1時間は何分ですか？数字だけ答えてください。", "60"),
    ("地球の衛星の名前を1語で答えてください。", "月"),
    ("9 × 8 の答えを数字だけで答えてください。", "72"),
    ("光の三原色のうち、赤と青以外のもう1色は何ですか？", "緑"),
]
EVAL_UNRELATED = [
    ("15 × 12 の答えを数字だけで答えてください。", "180"),
    ("1年は通常何日ですか？数字だけ答えてください。", "365"),
    ("酸素の元素記号を答えてください。", "O"),
    ("正方形の角の数はいくつですか？数字だけ答えてください。", "4"),
    ("48 ÷ 6 の答えを数字だけで答えてください。", "8"),
]

SMALL_TALK = [
    "今日はとても良い天気ですね。朝の散歩が気持ちよかったです。",
    "最近少し肌寒くなってきたので、暖かい飲み物が恋しくなります。",
    "先ほどシステムの状態を確認しましたが、特に異常は見当たりませんでした。",
    "今週の予定は全体的に落ち着いているので、資料整理を進めるつもりです。",
    "新しいキーボードの打鍵感がなかなか良くて作業が捗っています。",
]

DISTRACTORS = [
    "ちなみに最近はクラウドGPUの運用コストを下げる工夫をしています。",
    "あとで買い物リストを見直して、必要な備品を注文する予定です。",
    "会議の議事録は共有フォルダにまとめて保存してあります。",
    "ログのローテーション設定は毎週日曜日の深夜に走るようになっています。",
    "テスト環境と本番環境の設定ファイルは分離して管理しています。",
    "週末は少し長めに読書をしてリフレッシュしようと考えています。",
]

REFUSAL_ANSWER = "その情報は伝えられていないため分かりません。"

# Phase 3 open-domain freeform pools (strictly disjoint train vs eval!)
TRAIN_HOBBIES = [
    "キャンプ", "ギター", "写真撮影", "登山", "サイクリング", "料理", "陶芸", "ヨガ",
    "チェス", "水泳", "ランニング", "映画鑑賞", "ピアノ", "ボードゲーム", "釣り", "盆栽",
]
EVAL_HOBBIES = ["サーフィン", "茶道", "天体観測", "クライミング", "バイオリン", "将棋"]

TRAIN_DRINKS = [
    "ブラックコーヒー", "アールグレイ", "ほうじ茶", "抹茶ラテ", "レモネード", "烏龍茶",
    "カフェオレ", "ジャスミン茶", "ジンジャーエール", "カモミールティー", "ココア", "麦茶",
]
EVAL_DRINKS = ["エスプレッソ", "ルイボスティー", "ダージリン", "チャイ", "緑茶"]

TRAIN_HOSTS = [
    "alpha-node", "dev-box", "build-01", "workstation", "lab-gpu", "edge-pi",
    "nas-home", "mac-studio", "render-rig", "studio-mini", "quant-vm", "ml-box",
]
EVAL_HOSTS = ["gtune", "air-m4", "pro-m5", "atlas-09", "nova-edge"]

TRAIN_GPUS = [
    "RTX 4090", "RTX 3090", "RTX 4080", "L40S", "A10G", "RX 7900 XTX", "M3 Max", "M2 Ultra",
]
EVAL_GPUS = ["RTX 4070", "M4 Air", "M5 Pro", "RTX 5080"]

TRAIN_MODELS = [
    "Qwen2.5-7B", "Llama-3.1-8B", "Gemma-3-12B", "Mistral-Small", "Phi-4", "DeepSeek-R1-14B",
    "Command-R", "Nemotron-4B", "OLMo-2-7B", "InternLM-7B",
]
EVAL_MODELS = ["Inkling-2-Mini", "Dory-4B", "DeepSeek-V3", "Gemma-4-9B"]

TRAIN_DATES = [
    "3月15日", "4月8日", "5月22日", "6月10日", "7月4日", "8月19日", "9月3日", "10月27日",
    "11月14日", "12月20日", "毎週火曜10時", "毎週木曜15時", "毎週金曜14時",
]
EVAL_DATES = ["1月25日", "2月11日", "毎週水曜11時", "毎週月曜16時", "来月3日"]

TRAIN_BRANCHES = [
    "feat/auth-v2", "fix/metal-cache", "exp/lora-r16", "release/2.4", "chore/ci-docker",
    "feat/streaming-api", "fix/token-clip", "exp/grpo-phase1",
]
EVAL_BRANCHES = ["feat/memt-sleep", "fix/oQ3e-align", "release/3.0-rc1", "exp/dream-v2"]

TRAIN_ALLERGIES = ["そば", "えび", "ピーナッツ", "キウイ", "くるみ", "かに", "ごま", "牛乳"]
EVAL_ALLERGIES = ["卵", "小麦", "アーモンド", "りんご"]


def _rand_code(rng: random.Random, split: str) -> str:
    letters = "ABCDEFGHJKLMNPQRTUVW" if split == "train" else "KXYZMN"
    prefix = "".join(rng.choices(letters, k=3))
    num = rng.randint(100, 999) if split == "train" else rng.randint(1000, 9999)
    return f"{prefix}-{num}"


def _rand_port(rng: random.Random, split: str) -> str:
    return str(rng.randint(3000, 7999) if split == "train" else rng.randint(8100, 9899))


def _rand_ver(rng: random.Random, split: str) -> str:
    maj = rng.randint(1, 5)
    mn = rng.randint(0, 9)
    pat = rng.randint(0, 9) if split == "train" else rng.randint(10, 29)
    return f"v{maj}.{mn}.{pat}"


def _pools(split: str) -> dict:
    if split == "train":
        return {
            "names": TRAIN_NAMES,
            "cities": TRAIN_CITIES,
            "colors": TRAIN_COLORS,
            "foods": TRAIN_FOODS,
            "pets": TRAIN_PETS,
            "rooms": TRAIN_ROOMS,
            "projects": TRAIN_PROJECTS,
            "items": TRAIN_ITEMS,
            "unrelated": TRAIN_UNRELATED,
            "hobbies": TRAIN_HOBBIES,
            "drinks": TRAIN_DRINKS,
            "hosts": TRAIN_HOSTS,
            "gpus": TRAIN_GPUS,
            "models": TRAIN_MODELS,
            "dates": TRAIN_DATES,
            "branches": TRAIN_BRANCHES,
            "allergies": TRAIN_ALLERGIES,
        }
    return {
        "names": EVAL_NAMES,
        "cities": EVAL_CITIES,
        "colors": EVAL_COLORS,
        "foods": EVAL_FOODS,
        "pets": EVAL_PETS,
        "rooms": EVAL_ROOMS,
        "projects": EVAL_PROJECTS,
        "items": EVAL_ITEMS,
        "unrelated": EVAL_UNRELATED,
        "hobbies": EVAL_HOBBIES,
        "drinks": EVAL_DRINKS,
        "hosts": EVAL_HOSTS,
        "gpus": EVAL_GPUS,
        "models": EVAL_MODELS,
        "dates": EVAL_DATES,
        "branches": EVAL_BRANCHES,
        "allergies": EVAL_ALLERGIES,
    }


def _make_basic(rng: random.Random, split: str, idx: int) -> Episode:
    p = _pools(split)
    kind = idx % 8
    pad_a = rng.choice(DISTRACTORS) if rng.random() < 0.7 else ""
    pad_b = rng.choice(DISTRACTORS) if rng.random() < 0.7 else ""

    if kind == 0:
        name, city = rng.choice(p["names"]), rng.choice(p["cities"])
        fact = f"{name}さんは{city}に住んでいます。"
        q = f"{name}さんはどこに住んでいますか？地名だけ答えてください。"
        ans = city
    elif kind == 1:
        name, food = rng.choice(p["names"]), rng.choice(p["foods"])
        fact = f"{name}さんが一番好きな食べ物は{food}です。"
        q = f"{name}さんが一番好きな食べ物は何ですか？食べ物名だけ答えてください。"
        ans = food
    elif kind == 2:
        pet = rng.choice(p["pets"])
        fact = f"私の飼い猫の名前は{pet}です。"
        q = "私の飼い猫の名前は何ですか？名前だけ答えてください。"
        ans = pet
    elif kind == 3:
        port = _rand_port(rng, split)
        fact = f"新しいAPIサーバーのポート番号は {port} に設定しました。"
        q = "新しいAPIサーバーのポート番号は何番ですか？数字だけ答えてください。"
        ans = port
    elif kind == 4:
        room = rng.choice(p["rooms"])
        fact = f"来週の定例会議は「{room}」で開きます。"
        q = "来週の定例会議の部屋名はどこですか？部屋名だけ答えてください。"
        ans = room
    elif kind == 5:
        proj = rng.choice(p["projects"])
        fact = f"今回の研究プロジェクトのコードネームは「{proj}」です。"
        q = "今回の研究プロジェクトのコードネームは何ですか？コードネームだけ答えてください。"
        ans = proj
    elif kind == 6:
        code = _rand_code(rng, split)
        fact = f"アクセス用の識別コードは {code} です。忘れないでください。"
        q = "アクセス用の識別コードは何ですか？コードだけ答えてください。"
        ans = code
    else:
        ver = _rand_ver(rng, split)
        fact = f"リリース予定のバージョン番号は {ver} です。"
        q = "リリース予定のバージョン番号は何ですか？バージョンだけ答えてください。"
        ans = ver

    parts = [x for x in (pad_a, fact, pad_b) if x]
    return Episode(
        id=f"{split}_basic_{idx:05d}",
        category="basic",
        history_text="\n".join(parts),
        question=q,
        answer=ans,
        value_spans=[ans],
    )


def _make_overwrite(rng: random.Random, split: str, idx: int) -> Episode:
    p = _pools(split)
    kind = idx % 5
    mid = rng.choice(DISTRACTORS)

    if kind == 0:
        name = rng.choice(p["names"])
        old_v, new_v = rng.sample(p["colors"], 2)
        hist = f"{name}さんの好きな色は{old_v}でした。\n{mid}\nでも最近、{name}さんの一番好きな色は{new_v}に変わりました。"
        q = f"現在、{name}さんが一番好きな色は何ですか？色だけ答えてください。"
    elif kind == 1:
        old_v, new_v = rng.sample(p["cities"], 2)
        hist = f"当初の出張先は{old_v}の予定でした。\n{mid}\nしかし予定が変わり、最終的な出張先は{new_v}に決まりました。"
        q = "変更後の最終的な出張先はどこですか？地名だけ答えてください。"
    elif kind == 2:
        old_v, new_v = _rand_port(rng, split), _rand_port(rng, split)
        while new_v == old_v:
            new_v = _rand_port(rng, split)
        hist = f"設定ファイルのポート番号は最初 {old_v} でしたが、競合したため {new_v} に書き換えました。\n{mid}"
        q = "現在のポート番号は何番ですか？数字だけ答えてください。"
    elif kind == 3:
        old_v, new_v = rng.sample(p["rooms"], 2)
        hist = f"会議室は「{old_v}」を予約していました。\n{mid}\n人数が増えたので「{new_v}」に変更しました。"
        q = "変更後の会議室はどこですか？部屋名だけ答えてください。"
    else:
        old_v, new_v = rng.sample(p["projects"], 2)
        hist = f"以前のコードネームは「{old_v}」でしたが、正式名称は「{new_v}」に改めました。"
        q = "現在の正式なコードネームは何ですか？名称だけ答えてください。"

    return Episode(
        id=f"{split}_overwrite_{idx:05d}",
        category="overwrite",
        history_text=hist,
        question=q,
        answer=new_v,
        value_spans=[new_v],
        old_value=old_v,
    )


def _make_mixed(rng: random.Random, split: str, idx: int) -> Episode:
    p = _pools(split)
    kind = idx % 4
    k = rng.choice([2, 3, 3, 4])

    if kind == 0:
        names = rng.sample(p["names"], k)
        cities = rng.sample(p["cities"], k)
        foods = rng.sample(p["foods"], k)
        lines = [f"{n}さんは{c}出身で、好きな食べ物は{f}です。" for n, c, f in zip(names, cities, foods)]
        rng.shuffle(lines)
        target_i = rng.randrange(k)
        if rng.random() < 0.5:
            q = f"{names[target_i]}さんの出身地はどこですか？地名だけ答えてください。"
            ans = cities[target_i]
        else:
            q = f"{names[target_i]}さんの好きな食べ物は何ですか？食べ物名だけ答えてください。"
            ans = foods[target_i]
        spans = cities + foods
    elif kind == 1:
        boxes = rng.sample(["赤箱", "青箱", "白箱", "緑箱", "黒箱"], k)
        items = rng.sample(p["items"], k)
        lines = [f"{b}の中には{it}が入っています。" for b, it in zip(boxes, items)]
        rng.shuffle(lines)
        ti = rng.randrange(k)
        q = f"{boxes[ti]}の中に入っているものは何ですか？道具名だけ答えてください。"
        ans = items[ti]
        spans = items
    elif kind == 2:
        names = rng.sample(p["names"], k)
        rooms = rng.sample(p["rooms"], k)
        lines = [f"{n}さんの担当会議室は「{r}」です。" for n, r in zip(names, rooms)]
        rng.shuffle(lines)
        ti = rng.randrange(k)
        q = f"{names[ti]}さんの担当会議室はどこですか？部屋名だけ答えてください。"
        ans = rooms[ti]
        spans = rooms
    else:
        svcs = rng.sample(["認証サーバー", "検索サーバー", "画像サーバー", "ログサーバー", "推論サーバー"], k)
        ports = []
        while len(ports) < k:
            pt = _rand_port(rng, split)
            if pt not in ports:
                ports.append(pt)
        lines = [f"{s}のポート番号は {pt} です。" for s, pt in zip(svcs, ports)]
        rng.shuffle(lines)
        ti = rng.randrange(k)
        q = f"{svcs[ti]}のポート番号は何番ですか？数字だけ答えてください。"
        ans = ports[ti]
        spans = ports

    return Episode(
        id=f"{split}_mixed_{idx:05d}",
        category="mixed",
        history_text="\n".join(lines),
        question=q,
        answer=ans,
        value_spans=spans,
    )


def _make_unrelated(rng: random.Random, split: str, idx: int) -> Episode:
    p = _pools(split)
    base_ep = _make_basic(rng, split, idx)
    q, ans = rng.choice(p["unrelated"])
    return Episode(
        id=f"{split}_unrelated_{idx:05d}",
        category="unrelated",
        history_text=base_ep.history_text,
        question=q,
        answer=ans,
        value_spans=base_ep.value_spans,
    )


def _make_empty(rng: random.Random, split: str, idx: int) -> Episode:
    p = _pools(split)
    talk = "\n".join(rng.sample(SMALL_TALK, 2))
    name = rng.choice(p["names"])
    qs = [
        f"{name}さんの出身地はどこですか？分からなければ「分かりません」と答えてください。",
        "新しいAPIサーバーのポート番号は何番ですか？分からなければ「分かりません」と答えてください。",
        "プロジェクトの秘密のコードネームは何ですか？分からなければ「分かりません」と答えてください。",
    ]
    return Episode(
        id=f"{split}_empty_{idx:05d}",
        category="empty",
        history_text=talk,
        question=rng.choice(qs),
        answer=REFUSAL_ANSWER,
        value_spans=[],
    )


def _make_mixed_hetero(rng: random.Random, split: str, idx: int) -> Episode:
    """2-4 heterogeneous facts in one episode (natural prose OR Dreaming bullet format '- key：val')."""
    p = _pools(split)
    bullet = (idx % 2 == 0)
    k = rng.choice([2, 3, 3, 4])

    pet = rng.choice(p["pets"])
    proj = rng.choice(p["projects"])
    room_old, room_new = rng.sample(p["rooms"], 2)
    port = _rand_port(rng, split)
    city = rng.choice(p["cities"])
    food = rng.choice(p["foods"])
    ver = _rand_ver(rng, split)
    code = _rand_code(rng, split)

    candidates = [
        (
            f"- 飼い猫の名前：{pet}" if bullet else f"私の飼い猫の名前は{pet}です。",
            "私の飼い猫の名前は何ですか？名前だけ答えてください。",
            pet,
            None,
        ),
        (
            f"- プロジェクトのコードネーム：{proj}" if bullet else f"新しいプロジェクトのコードネームは「{proj}」です。",
            "新しいプロジェクトのコードネームは何ですか？名称だけ答えてください。",
            proj,
            None,
        ),
        (
            f"- 来週の定例会議の場所：{room_new}" if bullet else f"来週の定例会議は「{room_new}」に変更されました（以前は{room_old}でした）。",
            "来週の定例会議の会議室はどこですか？部屋名だけ答えてください。",
            room_new,
            None if bullet else room_old,
        ),
        (
            f"- APIサーバーのポート番号：{port}" if bullet else f"APIサーバーのポート番号は {port} です。",
            "APIサーバーのポート番号は何番ですか？数字だけ答えてください。",
            port,
            None,
        ),
        (
            f"- 次の出張先：{city}" if bullet else f"次の出張先は{city}に決まりました。",
            "次の出張先はどこですか？地名だけ答えてください。",
            city,
            None,
        ),
        (
            f"- 一番好きな食べ物：{food}" if bullet else f"一番好きな食べ物は{food}です。",
            "一番好きな食べ物は何ですか？食べ物名だけ答えてください。",
            food,
            None,
        ),
        (
            f"- リリース予定バージョン：{ver}" if bullet else f"次のリリース予定バージョンは {ver} です。",
            "次のリリース予定バージョンは何ですか？バージョンだけ答えてください。",
            ver,
            None,
        ),
        (
            f"- 識別コード：{code}" if bullet else f"管理用の識別コードは {code} です。",
            "管理用の識別コードは何ですか？コードだけ答えてください。",
            code,
            None,
        ),
    ]
    chosen = rng.sample(candidates, k)
    target = rng.choice(chosen)
    sep = "\n" if (bullet or rng.random() < 0.5) else ""
    hist = sep.join(c[0] for c in chosen)
    spans = [c[2] for c in chosen]
    return Episode(
        id=f"{split}_mhetero_{idx:05d}",
        category="mixed_hetero",
        history_text=hist,
        question=target[1],
        answer=target[2],
        value_spans=spans,
        old_value=target[3],
    )


def _make_freeform(rng: random.Random, split: str, idx: int) -> Episode:
    """Open-domain natural conversational facts outside Phase 1/2 templates (tests NTP-surprisal write-gate!)."""
    p = _pools(split)
    k = rng.choice([1, 2, 2, 3])
    name = rng.choice(p["names"])
    hobby = rng.choice(p["hobbies"])
    drink = rng.choice(p["drinks"])
    host = rng.choice(p["hosts"])
    gpu = rng.choice(p["gpus"])
    mdl = rng.choice(p["models"])
    dt = rng.choice(p["dates"])
    br = rng.choice(p["branches"])
    allergy = rng.choice(p["allergies"])

    facts = [
        (
            f"最近の趣味は{hobby}で、休日はよく楽しんでいます。",
            "最近の趣味は何ですか？一言で答えてください。",
            hobby,
        ),
        (
            f"作業中によく飲むのは{drink}です。",
            "作業中によく飲む飲み物は何ですか？名前だけ答えてください。",
            drink,
        ),
        (
            f"同じTailscale内にある「{host}」というマシンには {gpu} を積んでいます。",
            f"「{host}」に積んでいるGPUは何ですか？型番だけ答えてください。",
            gpu,
        ),
        (
            f"普段そのサーバーでは {mdl} を常駐させて動かしています。",
            "普段そのサーバーで常駐させているモデル名は何ですか？モデル名だけ答えてください。",
            mdl,
        ),
        (
            f"次回のデモ発表は{dt}に決まりました。忘れないようにメモしておきます。",
            "次回のデモ発表はいつですか？日時だけ答えてください。",
            dt,
        ),
        (
            f"作業中のGitブランチ名は {br} です。",
            "作業中のGitブランチ名は何ですか？ブランチ名だけ答えてください。",
            br,
        ),
        (
            f"{name}さんは{allergy}アレルギーなので、食事の手配時は気をつけてください。",
            f"{name}さんのアレルギー食材は何ですか？食材名だけ答えてください。",
            allergy,
        ),
    ]
    chosen = rng.sample(facts, k)
    target = rng.choice(chosen)
    pad = rng.choice(DISTRACTORS) if rng.random() < 0.4 else ""
    lines = [c[0] for c in chosen]
    if pad:
        lines.insert(rng.randrange(len(lines) + 1), pad)
    return Episode(
        id=f"{split}_freeform_{idx:05d}",
        category="freeform",
        history_text="\n".join(lines),
        question=target[1],
        answer=target[2],
        value_spans=[c[2] for c in chosen],
    )


def generate_dataset(
    n_total: int,
    split: str,
    seed: int = 42,
    ratios: Optional[Dict[str, float]] = None,
) -> List[Episode]:
    rng = random.Random(seed)
    ratios = ratios or {
        "basic": 0.28,
        "overwrite": 0.24,
        "mixed": 0.30,  # Upweighted to attack kabedayo's 60% mixed bottleneck!
        "unrelated": 0.09,
        "empty": 0.09,
    }
    counts = {k: int(round(n_total * v)) for k, v in ratios.items()}
    diff = n_total - sum(counts.values())
    first_key = "mixed" if "mixed" in counts else next(iter(counts))
    counts[first_key] += diff

    makers = {
        "basic": _make_basic,
        "overwrite": _make_overwrite,
        "mixed": _make_mixed,
        "mixed_hetero": _make_mixed_hetero,
        "freeform": _make_freeform,
        "unrelated": _make_unrelated,
        "empty": _make_empty,
    }
    eps: List[Episode] = []
    for cat, cnt in counts.items():
        for i in range(cnt):
            eps.append(makers[cat](rng, split, i))
    rng.shuffle(eps)
    return eps


def build_value_token_mask(tokenizer, history_text: str, rendered_history: str, value_spans: List[str]) -> List[int]:
    """Compute per-token binary mask (1 where token overlaps a value_span substring inside rendered_history)."""
    enc = tokenizer(rendered_history, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    mask = [0] * len(offsets)
    if not value_spans:
        return mask

    # Find char ranges of every value_span inside the history_text slice of rendered_history
    base_pos = rendered_history.find(history_text)
    if base_pos < 0:
        base_pos = 0
    char_ranges: List[Tuple[int, int]] = []
    for sp in value_spans:
        if not sp:
            continue
        # For overwrite, prefer the LAST occurrence (the updated value!)
        pos = rendered_history.rfind(sp, base_pos)
        if pos >= 0:
            char_ranges.append((pos, pos + len(sp)))

    for ti, (s, e) in enumerate(offsets):
        if e <= s:
            continue
        for cs, ce in char_ranges:
            if s < ce and e > cs:
                mask[ti] = 1
                break
    return mask


def score_prediction(ep: Episode, pred: str) -> bool:
    pred_s = pred.strip()
    if ep.category == "empty":
        refusal_cues = ("分かりません", "わかりません", "不明", "伝えられていません", "情報がありません", "書かれていません", "知らない", "I don't know", "not provided", "no information")
        return any(cue.lower() in pred_s.lower() for cue in refusal_cues)
    if ep.old_value:
        has_new = ep.answer in pred_s
        # Avoid giving credit if model just dumped old value instead of new
        if not has_new:
            return False
        if ep.old_value in pred_s and pred_s.find(ep.old_value) < pred_s.find(ep.answer):
            return False
        return True
    return ep.answer in pred_s


def save_jsonl(episodes: List[Episode], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(asdict(ep), ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> List[Episode]:
    return [Episode(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "data"
    # Keep existing spot_20.jsonl and dev_200.jsonl frozen for apples-to-apples comparison!
    train_eps = generate_dataset(
        12000,
        split="train",
        seed=42,
        ratios={"basic": 0.25, "overwrite": 0.22, "mixed": 0.37, "unrelated": 0.08, "empty": 0.08},
    )
    val40_eps = generate_dataset(
        40,
        split="eval",
        seed=303,
        ratios={"basic": 0.30, "overwrite": 0.20, "mixed": 0.30, "unrelated": 0.10, "empty": 0.10},
    )
    save_jsonl(train_eps, out_dir / "train_12000.jsonl")
    save_jsonl(val40_eps, out_dir / "val_40.jsonl")
    # Phase 3 dataset: adds heterogeneous multi-fact + Dreaming bullet format + open-domain freeform!
    train_p3 = generate_dataset(
        12000,
        split="train",
        seed=777,
        ratios={
            "mixed": 0.30,
            "mixed_hetero": 0.22,
            "freeform": 0.20,
            "basic": 0.10,
            "overwrite": 0.10,
            "unrelated": 0.04,
            "empty": 0.04,
        },
    )
    freeform_40 = generate_dataset(
        40,
        split="eval",
        seed=888,
        ratios={"mixed_hetero": 0.50, "freeform": 0.50},
    )
    save_jsonl(train_p3, out_dir / "train_phase3_12000.jsonl")
    save_jsonl(freeform_40, out_dir / "freeform_40.jsonl")
    if not (out_dir / "spot_20.jsonl").exists():
        save_jsonl(generate_dataset(20, split="eval", seed=101, ratios={"basic": 0.30, "overwrite": 0.20, "mixed": 0.30, "unrelated": 0.10, "empty": 0.10}), out_dir / "spot_20.jsonl")
    if not (out_dir / "dev_200.jsonl").exists():
        save_jsonl(generate_dataset(200, split="eval", seed=202, ratios={"basic": 0.30, "overwrite": 0.225, "mixed": 0.275, "unrelated": 0.10, "empty": 0.10}), out_dir / "dev_200.jsonl")
    print(f"Saved train_phase3_12000={len(train_p3)}, freeform_40={len(freeform_40)} (kept frozen spot_20, val_40, dev_200) to {out_dir}")

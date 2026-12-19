"""Upgraded Local Japanese BM25 + Title-Boost + Threshold RAG Engine (50k Wiki + IT/AI Glossary)."""

import json
import math
import pickle
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from datasets import load_dataset

DATA_DIR = Path(r"C:\slm_lab\data")
WIKI_50K_PATH = DATA_DIR / "ja_wiki_50k_rag.jsonl"
INDEX_V2_PATH = DATA_DIR / "wiki_rag_index_v2.pkl"

# Curated high-priority IT / AI / Science / General glossary so core terms never miss
CORE_GLOSSARY = [
    ("LLM（大規模言語モデル）", "LLM（Large Language Model、大規模言語モデル）とは、膨大なテキストデータを用いて事前学習された大規模なニューラルネットワーク（主にTransformerアーキテクチャ）による自然言語処理モデルです。文章の生成、要約、翻訳、質問応答、プログラミング支援など幅広いタスクをこなすことができます。代表的な例にGPT、Gemini、Claude、Llama、Qwenなどがあります。"),
    ("AI（人工知能）", "AI（Artificial Intelligence、人工知能）とは、人間の知的な活動（学習、推論、判断、認識、言語理解など）をコンピュータ上で再現・実現する技術やシステムの総称です。機械学習やディープラーニング（深層学習）の発展により、画像認識、音声認識、自然言語処理、生成AIなど幅広い分野で実用化されています。"),
    ("SLM（小型言語モデル）", "SLM（Small Language Model、小型言語モデル）とは、数千万〜数十億パラメータ規模の軽量な言語モデルのことです。大規模モデル（LLM）に比べて必要なメモリ（VRAM）や計算量が少なく、ノートパソコンやスマートフォンなどのエッジデバイス上で高速・省電力に動作させることができます。知識蒸留や量子化、剪定などの技術で性能を高めます。"),
    ("RAG（検索拡張生成）", "RAG（Retrieval-Augmented Generation、検索拡張生成）とは、言語モデルが回答を生成する前に外部データベースや文書から関連情報を検索（Retrieval）し、その結果を文脈として参照しながら回答を生成（Generation）する手法です。モデルの学習後に発生した最新情報の反映や、ハルシネーション（事実誤認）の低減に効果的です。"),
    ("GPU（グラフィックス処理装置）", "GPU（Graphics Processing Unit）とは、もともと3Dグラフィックスの描画処理を高速化するために開発されたプロセッサですが、大量の並列行列演算を得意とするため、現在ではAI・ディープラーニングの学習や推論の主力計算装置として広く使われています。専用メモリはVRAMと呼ばれます。"),
    ("CPU（中央処理装置）", "CPU（Central Processing Unit、中央処理装置）とは、コンピュータの制御や演算の中心を担う装置です。OSの実行やプログラムの逐次処理、複雑な分岐処理を高速に行うのが得意で、GPUが大量の並列計算を担うのに対し、システム全体の司令塔として機能します。"),
    ("Transformer（トランスフォーマー）", "Transformer（トランスフォーマー）とは、2017年にGoogleの研究者らが発表した深層学習アーキテクチャです。自己注意機構（Self-Attention）を用いて入力系列全体の関係性を並列に計算できるため、従来のRNNに比べて学習効率と長文理解力が飛躍的に向上し、現代のLLMの基盤となっています。"),
    ("量子化（Quantization）", "機械学習における量子化（Quantization）とは、モデルの重みや活性化値の数値精度を32-bitや16-bit浮動小数点数から、8-bit、4-bit、あるいはBitNet b1.58のような1.58-bit（{-1, 0, +1}の三値）へ削減する技術です。モデルサイズとVRAM消費量を大幅に圧縮し、推論を高速化できます。"),
    ("知識蒸留（Knowledge Distillation）", "知識蒸留（Knowledge Distillation）とは、大規模で高性能な教師モデル（Teacher）の出力確率分布（ロジット）や振る舞いを、より小型な生徒モデル（Student）に模倣させて学習する圧縮手法です。通常の正解ラベルのみの学習よりも効率よく小型モデルの性能を引き上げることができます。"),
    ("API（アプリケーションプログラミングインタフェース）", "API（Application Programming Interface）とは、ソフトウェアやWebサービス同士が機能やデータをやり取りするための接続仕様・窓口のことです。開発者はAPIを利用することで、他社サービスの機能やAIモデルなどを自分のアプリケーションに簡単に組み込むことができます。"),
    ("Python（パイソン）", "Python（パイソン）は、シンプルで読みやすい文法を持つ汎用プログラミング言語です。PyTorch、NumPy、pandasなどの豊富なライブラリが揃っており、AI・機械学習、データ分析、Web開発、自動化スクリプトなど幅広い分野で標準的に利用されています。"),
    ("血液型（ABO式血液型）", "人間の代表的な血液型分類であるABO式血液型には、A型・B型・O型・AB型の4種類があります。赤血球の表面にある抗原（A抗原・B抗原）の有無によって決まり、これとは別にRh式血液型（Rhプラス・Rhマイナス）も輸血医療などで重要視されます。"),
    ("光合成", "光合成とは、植物や藻類、シアノバクテリアなどが太陽の光エネルギーを使って、空気中の二酸化炭素と水からブドウ糖などの有機物（栄養分）と酸素を作り出す生化学反応です。植物の葉にある葉緑体（クロロフィル）で行われます。"),
    ("DNA（デオキシリボ核酸）", "DNA（デオキシリボ核酸）は、生物の遺伝情報を担う高分子物質で、アデニン（A）・チミン（T）・グアニン（G）・シトシン（C）の4種類の塩基が対になって二重らせん構造を形成しています。1953年にワトソンとクリックによって二重らせん構造が提唱されました。"),
    ("量子力学", "量子力学とは、原子や電子、光子など極めて小さなミクロの世界の物理現象を記述する現代物理学の基礎理論です。粒子と波の二重性、不確定性原理、重ね合わせ状態などの特徴を持ち、シュレーディンガー方程式などによって状態の時間変化が表されます。"),
    ("太陽系", "太陽系は、恒星である太陽とその周囲を公転する8つの惑星（水星・金星・地球・火星・木星・土星・天王星・海王星）や衛星、小惑星などで構成される天体システムです。太陽系で最も大きい惑星は木星です。"),
    ("日本の四季", "日本には春・夏・秋・冬の四季があり、季節ごとに気候や自然、旬の食材が大きく変化します。春は桜やたけのこ・いちご、夏はスイカや枝豆・うなぎ、秋は紅葉やさんま・栗・さつまいも、冬は雪やみかん・鍋料理・かになどが代表的です。"),
    ("空が青く夕方が赤い理由（レイリー散乱）", "昼間の空が青く見えるのは、太陽光が大気中の空気分子にぶつかって波長の短い青い光が強く散乱される「レイリー散乱」によるものです。夕方は太陽が低い位置にあり光が大気中を通過する距離が長くなるため、青い光は途中で散乱し尽くされ、散乱されにくい波長の長い赤い光が目に届いて空が赤く見えます。"),
]

# Aliases mapping common short acronyms/terms to exact glossary titles for instant exact matching
ALIAS_MAP = {
    "llm": "LLM（大規模言語モデル）",
    "大規模言語モデル": "LLM（大規模言語モデル）",
    "ai": "AI（人工知能）",
    "人工知能": "AI（人工知能）",
    "slm": "SLM（小型言語モデル）",
    "小型言語モデル": "SLM（小型言語モデル）",
    "rag": "RAG（検索拡張生成）",
    "検索拡張生成": "RAG（検索拡張生成）",
    "gpu": "GPU（グラフィックス処理装置）",
    "cpu": "CPU（中央処理装置）",
    "transformer": "Transformer（トランスフォーマー）",
    "トランスフォーマー": "Transformer（トランスフォーマー）",
    "量子化": "量子化（Quantization）",
    "知識蒸留": "知識蒸留（Knowledge Distillation）",
    "api": "API（アプリケーションプログラミングインタフェース）",
    "python": "Python（パイソン）",
    "血液型": "血液型（ABO式血液型）",
    "光合成": "光合成",
    "dna": "DNA（デオキシリボ核酸）",
    "量子力学": "量子力学",
    "太陽系": "太陽系",
    "日本の四季": "日本の四季",
}


def tokenize_ja_ngrams(text: str) -> List[str]:
    """Extract informative Japanese character bigrams + ASCII/alphanumeric words."""
    tokens: List[str] = []
    for w in re.findall(r"[A-Za-z0-9_+#]+", text.lower()):
        if len(w) >= 2:
            tokens.append(w)
    ja_only = re.sub(r"[A-Za-z0-9_+#\s\u3000、。・「」（）()\[\]{}『』！？!?：:；;，,．.\-\n\r]+", " ", text)
    for span in ja_only.split():
        n = len(span)
        if n == 1:
            tokens.append(span)
        else:
            for i in range(n - 1):
                tokens.append(span[i : i + 2])
    return tokens


def ensure_wiki_50k(target_docs: int = 50000):
    if WIKI_50K_PATH.exists():
        cnt = sum(1 for _ in open(WIKI_50K_PATH, encoding="utf-8"))
        if cnt >= target_docs:
            print(f"[RAG-Data] Found existing {WIKI_50K_PATH} ({cnt:,} docs)")
            return

    print(f"[RAG-Data] Streaming {target_docs:,} Japanese Wikipedia articles (title + lead)...")
    ds = load_dataset("wikimedia/wikipedia", "20231101.ja", split="train", streaming=True)
    t0 = time.perf_counter()
    saved = 0
    with open(WIKI_50K_PATH, "w", encoding="utf-8") as f:
        for i, row in enumerate(ds):
            # Skip first 250 articles reserved for ja_eval.jsonl!
            if i < 250:
                continue
            title = (row.get("title") or "").strip()
            text = (row.get("text") or "").strip()
            if not title or len(text) < 120:
                continue
            lead = text[:320].replace("\n", " ").strip()
            f.write(json.dumps({"title": title, "text": lead}, ensure_ascii=False) + "\n")
            saved += 1
            if saved % 10000 == 0:
                print(f"  streamed {saved:,}/{target_docs:,} wiki articles ({time.perf_counter()-t0:.1f}s)...")
            if saved >= target_docs:
                break
    print(f"[RAG-Data] Saved {saved:,} articles to {WIKI_50K_PATH} ({WIKI_50K_PATH.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s")


class LocalJapaneseRAG:
    def __init__(
        self,
        titles: List[str],
        docs: List[str],
        title_lower_map: Dict[str, int],
        postings: Dict[str, List[Tuple[int, int]]],
        title_postings: Dict[str, List[int]],
        doc_lens: List[int],
        avgdl: float,
    ):
        self.titles = titles
        self.docs = docs
        self.title_lower_map = title_lower_map
        self.postings = postings
        self.title_postings = title_postings
        self.doc_lens = doc_lens
        self.avgdl = avgdl
        self.n_docs = len(docs)

    @classmethod
    def build_or_load(cls, target_wiki_docs: int = 50000, index_path: Path = INDEX_V2_PATH) -> "LocalJapaneseRAG":
        if index_path.exists():
            with open(index_path, "rb") as f:
                data = pickle.load(f)
            return cls(
                data["titles"],
                data["docs"],
                data["title_lower_map"],
                data["postings"],
                data["title_postings"],
                data["doc_lens"],
                data["avgdl"],
            )

        ensure_wiki_50k(target_docs=target_wiki_docs)
        t0 = time.perf_counter()

        titles: List[str] = []
        docs: List[str] = []
        title_lower_map: Dict[str, int] = {}
        postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        title_postings: Dict[str, List[int]] = defaultdict(list)
        doc_lens: List[int] = []

        def add_doc(title: str, text: str):
            did = len(docs)
            titles.append(title)
            docs.append(text)
            tl = title.lower().strip()
            if tl not in title_lower_map:
                title_lower_map[tl] = did
            # Also register part before （ or ( as clean title key
            base_t = re.split(r"[（(]", tl)[0].strip()
            if base_t and base_t not in title_lower_map:
                title_lower_map[base_t] = did

            t_toks = set(tokenize_ja_ngrams(title))
            for tt in t_toks:
                title_postings[tt].append(did)

            body_toks = tokenize_ja_ngrams(title + " " + text)
            doc_lens.append(len(body_toks))
            tf = Counter(body_toks)
            for term, cnt in tf.items():
                postings[term].append((did, cnt))

        # 1. Add curated IT/AI/Science glossary FIRST so exact titles take priority
        for g_title, g_text in CORE_GLOSSARY:
            add_doc(g_title, g_text)

        # 2. Add 50,000 Japanese Wikipedia articles
        with open(WIKI_50K_PATH, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                add_doc(obj["title"], obj["text"])

        # Prune ultra-common stop bigrams (> 25% of docs) for speed & precision
        max_df = int(0.25 * len(docs))
        pruned_postings = {t: p for t, p in postings.items() if len(p) <= max_df}
        pruned_title_postings = {t: p for t, p in title_postings.items() if len(p) <= max_df}
        avgdl = sum(doc_lens) / max(len(doc_lens), 1)

        index_path.parent.mkdir(parents=True, exist_ok=True)
        with open(index_path, "wb") as f:
            pickle.dump(
                {
                    "titles": titles,
                    "docs": docs,
                    "title_lower_map": title_lower_map,
                    "postings": pruned_postings,
                    "title_postings": pruned_title_postings,
                    "doc_lens": doc_lens,
                    "avgdl": avgdl,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        dt = time.perf_counter() - t0
        print(
            f"[RAG-v2] Indexed {len(docs):,} docs ({len(pruned_postings):,} terms) in {dt:.1f}s "
            f"({index_path.stat().st_size/1e6:.1f} MB)"
        )
        return cls(titles, docs, title_lower_map, pruned_postings, pruned_title_postings, doc_lens, avgdl)

    def search(self, query: str, top_k: int = 2, max_chars: int = 260, min_score: float = 16.0) -> List[Dict]:
        q_clean = query.strip()
        ql = q_clean.lower()
        scores: Dict[int, float] = defaultdict(float)

        # 1. Exact alias / exact title match (+120 boost!)
        if ql in ALIAS_MAP:
            target_t = ALIAS_MAP[ql].lower()
            if target_t in self.title_lower_map:
                scores[self.title_lower_map[target_t]] += 120.0
        if ql in self.title_lower_map:
            scores[self.title_lower_map[ql]] += 120.0

        # Also check sub-words in query against exact titles / aliases
        for tok in re.split(r"[\s　・、,/]+", ql):
            tok = tok.strip()
            if len(tok) >= 2:
                if tok in ALIAS_MAP:
                    target_t = ALIAS_MAP[tok].lower()
                    if target_t in self.title_lower_map:
                        scores[self.title_lower_map[target_t]] += 90.0
                if tok in self.title_lower_map:
                    scores[self.title_lower_map[tok]] += 80.0

        # 2. Title n-gram boost (+18 per rare title n-gram) & body BM25
        q_terms = list(dict.fromkeys(tokenize_ja_ngrams(q_clean)))
        k1 = 1.5
        b = 0.75
        N = self.n_docs

        for term in q_terms:
            tlist = self.title_postings.get(term)
            if tlist:
                t_idf = math.log((N - len(tlist) + 0.5) / (len(tlist) + 0.5) + 1.0)
                for did in tlist:
                    scores[did] += 3.5 * t_idf

            plist = self.postings.get(term)
            if plist:
                df = len(plist)
                idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
                for did, tf in plist:
                    dl = self.doc_lens[did]
                    denom = tf + k1 * (1.0 - b + b * dl / self.avgdl)
                    scores[did] += idf * (tf * (k1 + 1.0)) / denom

        if not scores:
            return []

        # Filter strictly by min_score + query-term coverage to prevent partial-bigram garbage hits!
        ranked = []
        n_q = max(len(q_terms), 1)
        for did, sc in scores.items():
            if sc < min_score:
                continue
            if sc < 110.0 and n_q >= 3:
                # Require at least 50% of query bigrams/words to actually appear in title+text
                hay = (self.titles[did] + " " + self.docs[did]).lower()
                matched = sum(1 for t in q_terms if t in hay)
                if (matched / n_q) < 0.55:
                    continue
            ranked.append((did, sc))
        ranked.sort(key=lambda x: x[1], reverse=True)
        return [
            {
                "doc_id": did,
                "title": self.titles[did],
                "score": round(sc, 1),
                "text": self.docs[did][:max_chars],
            }
            for did, sc in ranked[:top_k]
        ]


if __name__ == "__main__":
    rag = LocalJapaneseRAG.build_or_load()
    for q in ["LLM", "AI", "マービン・ミンスキー", "血液型", "ゾルバクシオン99"]:
        t0 = time.perf_counter()
        hits = rag.search(q, top_k=2)
        ms = (time.perf_counter() - t0) * 1000
        print(f"\nQuery: '{q}' ({ms:.1f} ms) -> {len(hits)} hits")
        for h in hits:
            print(f"  [{h['title']} | score={h['score']}] {h['text'][:95]}...")

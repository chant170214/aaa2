"""Prepare compact, reproducible Japanese train/eval datasets and 32k BPE tokenizer."""

import json
import random
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

DATA_DIR = Path(r"C:\slm_lab\data")

EVAL_PROMPTS = [
    # 1. 日常会話
    {
        "id": "chat_1",
        "category": "日常会話",
        "prompt": "今日は仕事がとても疲れたよ。何か元気が出る一言をかけてください。",
    },
    {
        "id": "chat_2",
        "category": "日常会話",
        "prompt": "週末に家でリラックスできるおすすめの過ごし方を3つ教えてください。",
    },
    {
        "id": "chat_3",
        "category": "日常会話",
        "prompt": "雨の日に気分が落ち込みやすいのですが、どうすれば楽しく過ごせますか？",
    },
    # 2. 知識・説明
    {
        "id": "know_1",
        "category": "知識・説明",
        "prompt": "「光合成」とは何か、小学生にもわかるようにやさしく説明してください。",
    },
    {
        "id": "know_2",
        "category": "知識・説明",
        "prompt": "AI（人工知能）と従来のプログラムの違いを簡潔に教えてください。",
    },
    {
        "id": "know_3",
        "category": "知識・説明",
        "prompt": "なぜ空は昼間は青く、夕方は赤く見えるのですか？",
    },
    # 3. 要約・文章変換
    {
        "id": "sum_1",
        "category": "要約・文章変換",
        "prompt": "次の文章を1文で要約してください：「最近の小型言語モデルは、量子化技術や知識蒸留の進歩によって、ノートパソコンのGPUでも十分に高速かつ実用的な日本語対話ができるようになってきています。」",
    },
    {
        "id": "sum_2",
        "category": "要約・文章変換",
        "prompt": "次の文を丁寧なビジネスメール調に書き換えてください：「明日の会議だけど、資料がまだできてないから午後にずらしてほしい。」",
    },
    {
        "id": "sum_3",
        "category": "要約・文章変換",
        "prompt": "「読書は知識を広げるだけでなく、集中力や共感力を高める効果がある」を英語に翻訳してください。",
    },
    # 4. 簡単な算数・推論
    {
        "id": "math_1",
        "category": "簡単な算数・推論",
        "prompt": "りんごが12個あります。3人で同じ数ずつ分けると、1人あたり何個になりますか？",
    },
    {
        "id": "math_2",
        "category": "簡単な算数・推論",
        "prompt": "太郎さんは花子さんより背が高く、花子さんは次郎さんより背が高いです。3人の中で一番背が低いのは誰ですか？",
    },
    {
        "id": "math_3",
        "category": "簡単な算数・推論",
        "prompt": "1冊150円のノートを4冊と、1本80円の鉛筆を3本買いました。合計金額はいくらですか？",
    },
    # 5. 指示追従
    {
        "id": "inst_1",
        "category": "指示追従",
        "prompt": "日本の四季を箇条書きで4つ挙げ、それぞれに季節の食べ物を1つずつ添えてください。",
    },
    {
        "id": "inst_2",
        "category": "指示追従",
        "prompt": "「朝」「コーヒー」「時間」の3つの言葉をすべて使って、2文以内の短い文章を作ってください。",
    },
    {
        "id": "inst_3",
        "category": "指示追従",
        "prompt": "朝起きるのが苦手な人に向けて、手順を「1.」「2.」「3.」の番号付きリストでアドバイスしてください。",
    },
]


def prepare_wikipedia(wiki_train_path: Path, eval_wiki_target: int = 200, train_target: int = 12000):
    if wiki_train_path.exists() and sum(1 for _ in open(wiki_train_path, encoding="utf-8")) >= train_target:
        print(f"[Wiki] Found existing {wiki_train_path}, skipping stream.")
        # Still re-collect eval_wiki deterministically if needed
    ds = load_dataset("wikimedia/wikipedia", "20231101.ja", split="train", streaming=True)
    eval_docs = []
    train_docs = []
    seen_titles = set()
    clean_count = 0

    for row in ds:
        text = (row.get("text") or "").strip()
        title = (row.get("title") or "").strip()
        if len(text) < 300:
            continue
        clean_count += 1
        if clean_count <= eval_wiki_target:
            eval_docs.append({"text": text[:800], "source": "wiki", "title": title})
            seen_titles.add(title)
        elif clean_count <= eval_wiki_target + 50:
            # buffer gap
            seen_titles.add(title)
        else:
            if title in seen_titles:
                continue
            train_docs.append({"text": text[:4000], "source": "wiki"})
            if len(train_docs) >= train_target:
                break
        if len(train_docs) % 2000 == 0 and len(train_docs) > 0:
            print(f"  streamed {len(train_docs)}/{train_target} wiki articles...")

    with open(wiki_train_path, "w", encoding="utf-8") as f:
        for d in train_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"[Wiki] Saved {len(train_docs)} train docs to {wiki_train_path} ({wiki_train_path.stat().st_size / 1e6:.2f} MB)")
    return eval_docs


def prepare_dolly(dolly_train_path: Path, eval_dolly_target: int = 100):
    raw_path = hf_hub_download(
        repo_id="kunishou/databricks-dolly-15k-ja",
        filename="databricks-dolly-15k-ja.json",
        repo_type="dataset",
    )
    with open(raw_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    formatted = []
    for item in data:
        inst = (item.get("instruction") or "").strip()
        inp = (item.get("input") or "").strip()
        out = (item.get("output") or "").strip()
        if not inst or not out:
            continue
        if inp:
            text = f"### 指示:\n{inst}\n\n### 入力:\n{inp}\n\n### 回答:\n{out}"
        else:
            text = f"### 指示:\n{inst}\n\n### 回答:\n{out}"
        formatted.append(text)

    rng = random.Random(42)
    rng.shuffle(formatted)

    eval_docs = []
    train_docs = []
    for text in formatted:
        if len(eval_docs) < eval_dolly_target and len(text) >= 80:
            eval_docs.append({"text": text[:800], "source": "dolly"})
        else:
            train_docs.append({"text": text, "source": "dolly"})

    with open(dolly_train_path, "w", encoding="utf-8") as f:
        for d in train_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"[Dolly] Saved {len(train_docs)} train docs to {dolly_train_path} ({dolly_train_path.stat().st_size / 1e6:.2f} MB)")
    return eval_docs


def train_jp_bpe_tokenizer(wiki_path: Path, dolly_path: Path, out_dir: Path, vocab_size: int = 32768):
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.json"

    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    def text_iterator():
        for path in (wiki_path, dolly_path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    yield obj["text"]

    print(f"[Tokenizer] Training {vocab_size}-vocab Japanese ByteLevel BPE...")
    tokenizer.train_from_iterator(text_iterator(), trainer=trainer)
    tokenizer.save(str(tok_path))
    print(f"[Tokenizer] Saved to {tok_path} (vocab_size={tokenizer.get_vocab_size()})")
    return tokenizer


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    wiki_train_path = DATA_DIR / "ja_wiki_train.jsonl"
    dolly_train_path = DATA_DIR / "ja_dolly_train.jsonl"
    eval_path = DATA_DIR / "ja_eval.jsonl"
    prompts_path = DATA_DIR / "eval_prompts.json"

    eval_wiki = prepare_wikipedia(wiki_train_path, eval_wiki_target=200, train_target=12000)
    eval_dolly = prepare_dolly(dolly_train_path, eval_dolly_target=100)

    eval_all = eval_wiki + eval_dolly
    with open(eval_path, "w", encoding="utf-8") as f:
        for d in eval_all:
            f.write(json.dumps({"text": d["text"], "source": d["source"]}, ensure_ascii=False) + "\n")
    print(f"[Eval] Saved {len(eval_all)} eval docs to {eval_path} ({eval_path.stat().st_size / 1e6:.2f} MB)")

    with open(prompts_path, "w", encoding="utf-8") as f:
        json.dump(EVAL_PROMPTS, f, ensure_ascii=False, indent=2)
    print(f"[Prompts] Saved {len(EVAL_PROMPTS)} prompts to {prompts_path}")

    # Verify zero overlap
    eval_prefixes = {d["text"][:120] for d in eval_all}
    overlap = 0
    for p in (wiki_train_path, dolly_train_path):
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                t = json.loads(line)["text"][:120]
                if t in eval_prefixes:
                    overlap += 1
    print(f"[Verify] Train/Eval 120-char prefix overlap count: {overlap}")
    assert overlap == 0, f"Found {overlap} overlapping train/eval docs!"

    tok = train_jp_bpe_tokenizer(wiki_train_path, dolly_train_path, DATA_DIR / "jp_bpe_32k", vocab_size=32768)

    # Quick fertility check on eval_all
    total_chars = sum(len(d["text"]) for d in eval_all)
    total_bytes = sum(len(d["text"].encode("utf-8")) for d in eval_all)
    total_toks = sum(len(tok.encode(d["text"]).ids) for d in eval_all)
    print(f"[Fertility jp_bpe_32k] chars={total_chars}, bytes={total_bytes}, toks={total_toks}, tok/char={total_toks/total_chars:.3f}, bytes/tok={total_bytes/total_toks:.3f}")


if __name__ == "__main__":
    main()

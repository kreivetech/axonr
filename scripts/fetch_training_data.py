#!/usr/bin/env python3
"""Fetch clean, natural-punctuation English datasets directly from Hugging Face
into data/real/ for real axonr end-to-end training:

- Stage A (fluency): roneneldan/TinyStories (TinyStoriesV2-GPT4-valid.txt, ~22k stories)
- Stage B (chat + reasoning): databricks/databricks-dolly-15k (full 15k) + openai/gsm8k
- Held-out evaluation: dedicated unseen stories + unseen chat/GSM8K splits
"""

import json
import re
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CORPUS_DIR = ROOT / "data" / "corpus"

TINYSTORIES_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
    "TinyStoriesV2-GPT4-valid.txt"
)
DOLLY_URL = (
    "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/"
    "databricks-dolly-15k.jsonl"
)
GSM8K_API = "https://datasets-server.huggingface.co/rows"

WS_RE = re.compile(r"[ \t]+")
MULTI_NL_RE = re.compile(r"\n{3,}")


def clean_natural_text(text: str, max_words: int = 160) -> str:
    """Normalizes whitespace while strictly preserving natural punctuation attachment."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u2014", " - ").replace("\u2013", "-")
    lines = [WS_RE.sub(" ", ln).strip() for ln in text.split("\n")]
    joined = " ".join(ln for ln in lines if ln)
    joined = WS_RE.sub(" ", joined).strip()
    words = joined.split(" ")
    if len(words) > max_words:
        joined = " ".join(words[:max_words])
    return joined


def download_if_missing(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        print(f"Cached: {dst.name} ({dst.stat().st_size / (1024 * 1024):.2f} MB)")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dst.name} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "axonr-data-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dst.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
    print(f"Downloaded {dst.name} ({dst.stat().st_size / (1024 * 1024):.2f} MB)")


def fetch_gsm8k_split(split: str, max_rows: int) -> list[str]:
    rows_out: list[str] = []
    offset = 0
    while offset < max_rows:
        length = min(100, max_rows - offset)
        url = (
            f"{GSM8K_API}?dataset=openai%2Fgsm8k&config=main"
            f"&split={split}&offset={offset}&length={length}"
        )
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "axonr-data-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            print(f"  GSM8K {split} stopped at offset={offset}: {exc}")
            break
        batch = data.get("rows", [])
        if not batch:
            break
        for item in batch:
            row = item.get("row", {})
            q = clean_natural_text(str(row.get("question", "")), max_words=80)
            a = clean_natural_text(str(row.get("answer", "")), max_words=100)
            # Clean GSM8K <<calc>> annotations into natural prose
            a = re.sub(r"<<[^<>]*>>", "", a)
            a = WS_RE.sub(" ", a).replace("####", "Answer:").strip()
            if q and a:
                rows_out.append(f"User: {q} Assistant: {a}")
        offset += len(batch)
        if len(batch) < length:
            break
        time.sleep(0.08)
    return rows_out


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. TinyStoriesV2-GPT4-valid.txt (~22,000 clean natural stories)
    ts_raw = RAW_DIR / "TinyStoriesV2-GPT4-valid.txt"
    download_if_missing(TINYSTORIES_URL, ts_raw)
    raw_stories = ts_raw.read_text(encoding="utf-8", errors="ignore").split("<|endoftext|>")
    stories: list[str] = []
    for st in raw_stories:
        cleaned = clean_natural_text(st, max_words=160)
        if len(cleaned.split()) >= 20:
            stories.append(cleaned)

    eval_story_count = min(400, max(100, len(stories) // 40))
    eval_stories = stories[:eval_story_count]
    train_stories = stories[eval_story_count:]

    # 2. databricks-dolly-15k.jsonl (full 15k clean Q&A pairs)
    dolly_raw = RAW_DIR / "databricks-dolly-15k.jsonl"
    download_if_missing(DOLLY_URL, dolly_raw)
    dolly_pairs: list[str] = []
    with dolly_raw.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            instr = clean_natural_text(str(row.get("instruction", "")), max_words=60)
            ctx = clean_natural_text(str(row.get("context", "")), max_words=50)
            resp = clean_natural_text(str(row.get("response", "")), max_words=100)
            if not instr or not resp:
                continue
            if ctx:
                dolly_pairs.append(f"User: {instr} Context: {ctx} Assistant: {resp}")
            else:
                dolly_pairs.append(f"User: {instr} Assistant: {resp}")

    eval_dolly = dolly_pairs[:300]
    train_dolly = dolly_pairs[300:]

    # 3. openai/gsm8k (natural math reasoning train + held-out test)
    print("Fetching openai/gsm8k train (1500) + test (200) ...")
    gsm_train = fetch_gsm8k_split("train", 1500)
    gsm_eval = fetch_gsm8k_split("test", 200)

    stage_b_train = train_dolly + gsm_train
    stage_b_eval = eval_dolly + gsm_eval

    (CORPUS_DIR / "stage_a_stories.txt").write_text("\n".join(train_stories) + "\n", encoding="utf-8")
    (CORPUS_DIR / "eval_stories.txt").write_text("\n".join(eval_stories) + "\n", encoding="utf-8")
    (CORPUS_DIR / "stage_b_chat.txt").write_text("\n".join(stage_b_train) + "\n", encoding="utf-8")
    (CORPUS_DIR / "eval_chat.txt").write_text("\n".join(stage_b_eval) + "\n", encoding="utf-8")

    def stats(name: str, lines: list[str]) -> None:
        words = sum(len(l.split()) for l in lines)
        print(f"  {name}: {len(lines)} sequences, ~{words:,} words")

    print("\nClean natural-punctuation datasets ready in data/corpus/:")
    stats("stage_a_stories.txt", train_stories)
    stats("eval_stories.txt", eval_stories)
    stats("stage_b_chat.txt", stage_b_train)
    stats("eval_chat.txt", stage_b_eval)


if __name__ == "__main__":
    main()

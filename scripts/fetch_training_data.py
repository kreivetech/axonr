#!/usr/bin/env python3
"""Fetch real conversational datasets from Hugging Face into data/corpus/:

- Stage A: roneneldan/TinyStories (TinyStoriesV2-GPT4-valid.txt)
- Stage B: OpenAssistant/oasst1 (en) + HuggingFaceH4/ultrachat_200k (real multi-turn chat)
- Held-out evaluation: unseen stories + unseen real chat conversations
"""

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CORPUS_DIR = ROOT / "data" / "corpus"

TINYSTORIES_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
    "TinyStoriesV2-GPT4-valid.txt"
)
HF_ROWS_API = "https://datasets-server.huggingface.co/rows"
WS_RE = re.compile(r"[ \t]+")


def normalize_text(text: str, max_words: int = 180) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u2014", " - ").replace("\u2013", "-")
    lines = [WS_RE.sub(" ", ln).strip() for ln in text.split("\n")]
    joined = WS_RE.sub(" ", " ".join(ln for ln in lines if ln)).strip()
    words = joined.split(" ")
    if len(words) > max_words:
        joined = " ".join(words[:max_words])
    return joined


def download_if_missing(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "axonr-data-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dst.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)


def fetch_hf_rows(dataset: str, config: str, split: str, max_rows: int) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    retries = 0
    while offset < max_rows:
        length = min(100, max_rows - offset)
        ds_enc = dataset.replace("/", "%2F")
        url = (
            f"{HF_ROWS_API}?dataset={ds_enc}&config={config}"
            f"&split={split}&offset={offset}&length={length}"
        )
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "axonr-data-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            retries = 0
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and retries < 4:
                retries += 1
                wait_s = 2.0 * retries
                print(f"  {dataset} rate-limited at offset={offset}, retrying in {wait_s:.0f}s ...")
                time.sleep(wait_s)
                continue
            print(f"  {dataset} {split} stopped at offset={offset}: {exc}")
            break
        except Exception as exc:
            print(f"  {dataset} {split} stopped at offset={offset}: {exc}")
            break

        batch = data.get("rows", [])
        if not batch:
            break
        for item in batch:
            rows.append(item.get("row", {}))
        offset += len(batch)
        if len(batch) < length:
            break
        time.sleep(0.12)
    return rows


def build_oasst1_conversations(rows: list[dict]) -> list[str]:
    by_id: dict[str, dict] = {}
    for r in rows:
        mid = r.get("message_id")
        if mid:
            by_id[mid] = r

    convs: list[str] = []
    for r in rows:
        if r.get("lang") != "en" or r.get("role") != "assistant":
            continue
        pid = r.get("parent_id")
        parent = by_id.get(pid) if pid else None
        if not parent or parent.get("lang") != "en" or parent.get("role") != "prompter":
            continue
        q = normalize_text(str(parent.get("text", "")), max_words=60)
        a = normalize_text(str(r.get("text", "")), max_words=110)
        if q and a:
            convs.append(f"User: {q} Assistant: {a}")
    return convs


def build_ultrachat_conversations(rows: list[dict]) -> list[str]:
    convs: list[str] = []
    for r in rows:
        msgs = r.get("messages") or []
        parts: list[str] = []
        for m in msgs[:4]:
            role = m.get("role", "")
            txt = normalize_text(str(m.get("content", "")), max_words=75)
            if not txt:
                continue
            tag = "User:" if role == "user" else "Assistant:"
            parts.append(f"{tag} {txt}")
        if len(parts) >= 2:
            joined = normalize_text(" ".join(parts), max_words=180)
            if joined:
                convs.append(joined)
    return convs


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. TinyStoriesV2-GPT4-valid.txt
    ts_raw = RAW_DIR / "TinyStoriesV2-GPT4-valid.txt"
    download_if_missing(TINYSTORIES_URL, ts_raw)
    raw_stories = ts_raw.read_text(encoding="utf-8", errors="ignore").split("<|endoftext|>")
    stories: list[str] = []
    for st in raw_stories:
        cleaned = normalize_text(st, max_words=160)
        if len(cleaned.split()) >= 20:
            stories.append(cleaned)

    eval_stories = stories[:400]
    train_stories = stories[400:]

    # 2. OpenAssistant/oasst1 (real human-assistant dialogues)
    print("Fetching OpenAssistant/oasst1 ...")
    oasst_train = build_oasst1_conversations(
        fetch_hf_rows("OpenAssistant/oasst1", "default", "train", 6000)
    )
    oasst_eval = build_oasst1_conversations(
        fetch_hf_rows("OpenAssistant/oasst1", "default", "validation", 600)
    )

    # 3. HuggingFaceH4/ultrachat_200k (real multi-turn chat)
    print("Fetching HuggingFaceH4/ultrachat_200k ...")
    uc_train = build_ultrachat_conversations(
        fetch_hf_rows("HuggingFaceH4/ultrachat_200k", "default", "train_sft", 4000)
    )
    uc_eval = build_ultrachat_conversations(
        fetch_hf_rows("HuggingFaceH4/ultrachat_200k", "default", "test_sft", 400)
    )

    stage_b_train = oasst_train + uc_train
    stage_b_eval = oasst_eval + uc_eval

    (CORPUS_DIR / "stage_a_stories.txt").write_text("\n".join(train_stories) + "\n", encoding="utf-8")
    (CORPUS_DIR / "eval_stories.txt").write_text("\n".join(eval_stories) + "\n", encoding="utf-8")
    (CORPUS_DIR / "stage_b_chat.txt").write_text("\n".join(stage_b_train) + "\n", encoding="utf-8")
    (CORPUS_DIR / "eval_chat.txt").write_text("\n".join(stage_b_eval) + "\n", encoding="utf-8")

    print("\nConversational corpus ready in data/corpus/:")
    for name, lines in [
        ("stage_a_stories.txt", train_stories),
        ("eval_stories.txt", eval_stories),
        ("stage_b_chat.txt", stage_b_train),
        ("eval_chat.txt", stage_b_eval),
    ]:
        words = sum(len(l.split()) for l in lines)
        print(f"  {name}: {len(lines)} sequences, ~{words:,} words")


if __name__ == "__main__":
    main()

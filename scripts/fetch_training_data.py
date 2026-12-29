#!/usr/bin/env python3
"""Fetch complete conversational chat datasets from Hugging Face into data/corpus/:

- Train: HuggingFaceH4/ultrachat_200k (train_sft, full multi-turn conversations, no truncation)
- Eval:  HuggingFaceH4/ultrachat_200k (test_sft, held-out conversations, no truncation)
"""

import argparse
import json
import re
import time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "data" / "corpus"

HF_ROWS_API = "https://datasets-server.huggingface.co/rows"
WS_RE = re.compile(r"[ \t]+")


def clean_turn_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u2014", " - ").replace("\u2013", "-")
    lines = [WS_RE.sub(" ", ln).strip() for ln in text.split("\n")]
    return WS_RE.sub(" ", " ".join(ln for ln in lines if ln)).strip()


def format_ultrachat_row(row: dict) -> str | None:
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return None

    parts: list[str] = []
    for m in msgs:
        if not isinstance(m, dict):
            return None
        role = m.get("role", "")
        content = m.get("content", "")
        if role not in ("user", "assistant") or not isinstance(content, str):
            return None
        txt = clean_turn_text(content)
        if not txt:
            return None
        tag = "User:" if role == "user" else "Assistant:"
        parts.append(f"{tag} {txt}")

    if len(parts) < 2:
        return None
    return " ".join(parts) + " <eos>"


def stream_hf_split_to_file(
    session: requests.Session,
    dataset: str,
    config: str,
    split: str,
    dst: Path,
    max_rows: int | None,
) -> tuple[int, int]:
    """Streams full rows from Hugging Face datasets-server with resume & 429 backoff."""
    state_path = dst.with_suffix(".state.json")
    offset = 0
    written = 0
    total_words = 0

    if state_path.exists() and dst.exists():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
            offset = int(st.get("offset", 0))
            written = int(st.get("written", 0))
            total_words = int(st.get("total_words", 0))
            print(f"  Resuming {dataset} {split} from offset={offset} (written={written})")
        except Exception:
            offset = 0
            written = 0
            total_words = 0

    mode = "a" if offset > 0 and dst.exists() else "w"
    retries = 0

    with dst.open(mode, encoding="utf-8") as out:
        while max_rows is None or offset < max_rows:
            length = 100 if max_rows is None else min(100, max_rows - offset)
            url = (
                f"{HF_ROWS_API}?dataset={dataset.replace('/', '%2F')}"
                f"&config={config}&split={split}&offset={offset}&length={length}"
            )
            try:
                resp = session.get(url, timeout=30)
                if resp.status_code == 429:
                    retries += 1
                    wait_s = min(30.0, 2.0 * retries)
                    print(f"  Rate-limited at offset={offset}, sleeping {wait_s:.0f}s...")
                    time.sleep(wait_s)
                    continue
                if resp.status_code >= 500 and retries < 6:
                    retries += 1
                    time.sleep(2.0 * retries)
                    continue
                resp.raise_for_status()
                data = resp.json()
                retries = 0
            except requests.RequestException as exc:
                if retries < 6:
                    retries += 1
                    time.sleep(2.0 * retries)
                    continue
                print(f"  {dataset} {split} stopped at offset={offset}: {exc}")
                break

            batch = data.get("rows", [])
            if not batch:
                break

            for item in batch:
                formatted = format_ultrachat_row(item.get("row", {}))
                if formatted is not None:
                    out.write(formatted + "\n")
                    written += 1
                    total_words += len(formatted.split())

            offset += len(batch)
            if offset % 2000 == 0:
                out.flush()
                state_path.write_text(
                    json.dumps(
                        {"offset": offset, "written": written, "total_words": total_words}
                    ),
                    encoding="utf-8",
                )
                print(
                    f"  {dataset} [{split}]: offset={offset:,} written={written:,} words={total_words:,}"
                )

            if len(batch) < length:
                break
            time.sleep(0.10)

    state_path.write_text(
        json.dumps({"offset": offset, "written": written, "total_words": total_words}),
        encoding="utf-8",
    )
    return written, total_words


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch full conversational chat dataset.")
    parser.add_argument("--train-rows", type=int, default=None, help="Optional cap for train_sft")
    parser.add_argument("--eval-rows", type=int, default=2000, help="Rows from test_sft for eval")
    args = parser.parse_args()

    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "axonr-data-fetch/2.0"})

    print("Fetching HuggingFaceH4/ultrachat_200k (test_sft)...")
    eval_n, eval_w = stream_hf_split_to_file(
        session,
        "HuggingFaceH4/ultrachat_200k",
        "default",
        "test_sft",
        CORPUS_DIR / "eval_chat.txt",
        args.eval_rows,
    )

    print("Fetching HuggingFaceH4/ultrachat_200k (train_sft)...")
    train_n, train_w = stream_hf_split_to_file(
        session,
        "HuggingFaceH4/ultrachat_200k",
        "default",
        "train_sft",
        CORPUS_DIR / "stage_b_chat.txt",
        args.train_rows,
    )

    print("\nConversational corpus ready in data/corpus/:")
    print(f"  eval_chat.txt:    {eval_n:,} sequences, ~{eval_w:,} words")
    print(f"  stage_b_chat.txt: {train_n:,} sequences, ~{train_w:,} words")


if __name__ == "__main__":
    main()

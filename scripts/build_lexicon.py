#!/usr/bin/env python3
"""Builds a clean English dictionary string array (data/lexicon/en.json) from
HermitDave's FrequencyWords (en_50k.txt) + closed-class English function words,
contractions, and digits. Zero pre-computed categories, bitmasks, or r.
"""

import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "en_50k.txt"
OUT_DIR = ROOT / "data" / "lexicon"
FREQ_URL = (
    "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/"
    "content/2018/en/en_50k.txt"
)

WORD_RE = re.compile(r"^[a-z]{1,20}$")
MAX_FREQ_WORDS = 32_000

EXTRA_ENGLISH_WORDS = [
    "a", "an", "the", "this", "that", "these", "those", "my", "your", "his", "her",
    "its", "our", "their", "some", "any", "few", "several", "many", "much", "most",
    "all", "every", "each", "both", "either", "neither", "other", "another", "such", "no",
    "i", "me", "myself", "we", "us", "ourselves", "you", "yourself", "yourselves",
    "he", "him", "himself", "she", "herself", "it", "itself", "they", "them", "themselves",
    "who", "whom", "whose", "which", "what", "when", "where", "why", "how",
    "someone", "anyone", "everyone", "nobody", "something", "anything", "everything", "nothing",
    "in", "into", "inside", "within", "on", "onto", "upon", "at", "over", "above",
    "under", "below", "near", "beside", "around", "between", "among", "behind", "outside",
    "beyond", "across", "through", "throughout", "along", "to", "toward", "towards", "from",
    "off", "out", "up", "down", "before", "after", "during", "since", "until", "for",
    "with", "without", "by", "of", "about", "against", "except",
    "and", "or", "nor", "but", "yet", "so", "because", "although", "though", "whereas",
    "if", "unless", "whether", "while", "whenever", "wherever", "than", "as", "then",
    "be", "am", "is", "are", "was", "were", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "done", "doing",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must", "not",
    "yes", "okay", "ok", "please", "thank", "thanks", "hello", "hi", "hey", "bye",
    "i'm", "you're", "he's", "she's", "it's", "we're", "they're",
    "i've", "you've", "we've", "they've", "i'll", "you'll", "he'll", "she'll", "we'll", "they'll",
    "i'd", "you'd", "he'd", "she'd", "we'd", "they'd",
    "don't", "doesn't", "didn't", "can't", "couldn't", "won't", "wouldn't", "shouldn't",
    "isn't", "aren't", "wasn't", "weren't", "haven't", "hasn't", "hadn't",
    "that's", "there's", "what's", "let's",
    "user", "assistant", "system",
] + [str(n) for n in range(0, 101)]


def ensure_frequency_words() -> None:
    if RAW_PATH.exists() and RAW_PATH.stat().st_size > 0:
        return
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(FREQ_URL, headers={"User-Agent": "axonr-lexicon-builder/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, RAW_PATH.open("wb") as out:
        out.write(resp.read())


def main() -> None:
    ensure_frequency_words()
    words: set[str] = set()

    kept = 0
    for line in RAW_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        w = parts[0].lower()
        if WORD_RE.match(w):
            words.add(w)
            kept += 1
            if kept >= MAX_FREQ_WORDS:
                break

    for w in EXTRA_ENGLISH_WORDS:
        words.add(w.lower())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / "en.json"
    sorted_words = sorted(words)
    out_file.write_text(json.dumps(sorted_words, ensure_ascii=True), encoding="utf-8")
    print(f"Clean FrequencyWords dictionary ready: {out_file} ({len(sorted_words)} words, {out_file.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

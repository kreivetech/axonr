#!/usr/bin/env python3
"""Builds a pure English dictionary string array (data/lexicon/en.json) containing
only raw English words (no pre-computed categories, subcategories, bitmasks, or r).

Phase 1 inside axonr (Rust) reads data/lexicon/en.json directly and constructs all
categories, granular subcategories, balanced 32-of-64 bitmasks, and fine coordinates r.
"""

import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WN_URL = (
    "https://huggingface.co/datasets/jon-tow/open-english-wordnet-synset-2023/"
    "resolve/main/open_english_wordnet_2023.jsonl"
)
WN_PATH = ROOT / "data" / "raw" / "open_english_wordnet_2023.jsonl"
OUT_DIR = ROOT / "data" / "lexicon"
SYSTEM_DICTS = [
    Path("/usr/share/dict/american-english"),
    Path("/usr/share/dict/cracklib-small"),
]
WORD_RE = re.compile(r"^[a-z]{1,24}$")

# Closed-class English function words, contractions, and numbers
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
    "yes", "no", "okay", "ok", "please", "thank", "thanks", "hello", "hi", "hey", "bye",
    "i'm", "you're", "he's", "she's", "it's", "we're", "they're",
    "i've", "you've", "we've", "they've", "i'll", "you'll", "he'll", "she'll", "we'll", "they'll",
    "i'd", "you'd", "he'd", "she'd", "we'd", "they'd",
    "don't", "doesn't", "didn't", "can't", "couldn't", "won't", "wouldn't", "shouldn't",
    "isn't", "aren't", "wasn't", "weren't", "haven't", "hasn't", "hadn't",
    "that's", "there's", "what's", "let's",
    "user", "assistant", "system",
] + [str(n) for n in range(0, 101)]


def ensure_wordnet() -> None:
    if WN_PATH.exists() and WN_PATH.stat().st_size > 0:
        return
    WN_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Open English WordNet -> {WN_PATH} ...")
    req = urllib.request.Request(WN_URL, headers={"User-Agent": "axonr-lexicon-builder/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, WN_PATH.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)


def main() -> None:
    ensure_wordnet()
    words: set[str] = set()

    # 1. All single-word English lemmas from Open English WordNet 2023
    with WN_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            members = row.get("@members", "")
            if isinstance(members, str):
                members = members.split()
            for m in members:
                if not m.startswith("oewn-"):
                    continue
                parts = m[5:].rsplit("-", 1)
                if len(parts) != 2:
                    continue
                lemma = parts[0].lower()
                if WORD_RE.match(lemma):
                    words.add(lemma)

    # 2. Inflected and everyday English forms from system English dictionaries (no proper nouns)
    for dict_path in SYSTEM_DICTS:
        if not dict_path.exists():
            continue
        for line in dict_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            raw = line.strip()
            if WORD_RE.match(raw):
                words.add(raw)

    # 3. Closed-class function words, contractions, and digits
    for w in EXTRA_ENGLISH_WORDS:
        words.add(w.lower())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Remove any legacy pre-structured TSV files so Phase 1 ingests pure en.json
    for legacy in ["categories.tsv", "subcategories.tsv", "en.tsv"]:
        p = OUT_DIR / legacy
        if p.exists():
            p.unlink()

    sorted_words = sorted(words)
    out_file = OUT_DIR / "en.json"
    out_file.write_text(json.dumps(sorted_words, ensure_ascii=True), encoding="utf-8")
    size_kb = out_file.stat().st_size / 1024.0
    print(f"Generated pure string-array dictionary: {out_file} ({len(sorted_words)} words, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()

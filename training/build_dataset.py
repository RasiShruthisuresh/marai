"""Build marai's multilingual PERSON/ADDRESS/ORG training set.

Pulls real NER data (WikiANN, Naamapadam) via the Hugging Face `datasets`
library and generates synthetic Arabizi/Hinglish code-mixed examples,
converting everything into marai's canonical span format:

    {"lang": "...", "text": "...", "entities": [{"start", "end", "type"}]}

Only PERSON / ADDRESS / ORG are produced here — EMAIL / PHONE / ID stay with
marai's rules layer and are never part of the model's job.

Real sources map WikiANN/Naamapadam's BIO tags (PER/LOC/ORG) onto marai's
canonical types: PER->PERSON, LOC->ADDRESS, ORG->ORG. LOC in these datasets
covers general places (cities, landmarks, countries), not full postal
addresses -- that's an inherent approximation, not a bug.

Usage:
    python training/build_dataset.py --n 500 --out-dir training/data
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset

# ---------------------------------------------------------------------------
# Real sources: WikiANN + Naamapadam, both BIO-tagged with PER/ORG/LOC/O.
#
# ai4bharat/naamapadam ships a legacy loading *script*, which the current
# `datasets` library (>=4.0) refuses to run ("Dataset scripts are no longer
# supported"). We instead load its auto-converted per-language parquet files
# directly from the `refs/convert/parquet` branch, which HF generates for
# every dataset regardless of loading-script status.
# ---------------------------------------------------------------------------
_TAG_MAP = {"PER": "PERSON", "LOC": "ADDRESS", "ORG": "ORG"}


def _wikiann(cfg: str):
    return load_dataset("unimelb-nlp/wikiann", cfg, split="train", streaming=True)


def _naamapadam(cfg: str):
    url = f"hf://datasets/ai4bharat/naamapadam@refs%2Fconvert%2Fparquet/{cfg}/train/0000.parquet"
    return load_dataset("parquet", data_files=url, split="train", streaming=True)


# (lang, source label, loader) -- --n applies per entry, so "ta" gets up to
# 2*n real examples (naamapadam + wikiann), matching the fact that we have
# two real sources for Tamil but only one each for en/te/ar.
REAL_SOURCES = [
    ("en", "wikiann", lambda: _wikiann("en")),
    ("ta", "wikiann", lambda: _wikiann("ta")),
    ("ta", "naamapadam", lambda: _naamapadam("ta")),
    ("te", "naamapadam", lambda: _naamapadam("te")),
    ("ar", "wikiann", lambda: _wikiann("ar")),
]


def tokens_to_record(lang: str, source: str, tokens: list[str], tag_ids: list[int], tag_names: list[str]):
    """Reconstruct text + char-offset spans from a token + BIO-tag example."""
    text = " ".join(tokens)
    offsets = []
    pos = 0
    for tok in tokens:
        offsets.append((pos, pos + len(tok)))
        pos += len(tok) + 1  # +1 for the joining space

    spans: list[list] = []  # [type, start, end]
    cur = None
    for (start, end), tag_id in zip(offsets, tag_ids):
        tag = tag_names[tag_id]
        if tag == "O":
            if cur:
                spans.append(cur)
                cur = None
            continue
        prefix, raw = tag.split("-", 1)
        etype = _TAG_MAP.get(raw)
        if etype is None:  # e.g. MISC in a scheme that has it -- not our concern
            if cur:
                spans.append(cur)
                cur = None
            continue
        if prefix == "B" or cur is None or cur[0] != etype:
            if cur:
                spans.append(cur)
            cur = [etype, start, end]
        else:  # "I-" continuing the same entity
            cur[2] = end
    if cur:
        spans.append(cur)

    entities = [{"start": s, "end": e, "type": t} for t, s, e in spans]
    return {"lang": lang, "source": source, "text": text, "entities": entities}


def pull_real(lang: str, source: str, loader, n: int):
    records = []
    try:
        ds = loader()
    except Exception as e:
        print(f"  [SKIP] {lang}/{source}: could not open dataset ({e})")
        return records
    tag_names = ds.features["ner_tags"].feature.names
    try:
        for ex in itertools.islice(ds, n):
            if not ex["tokens"]:
                continue
            records.append(tokens_to_record(lang, source, ex["tokens"], ex["ner_tags"], tag_names))
    except Exception as e:
        print(f"  [WARN] {lang}/{source}: stopped early after {len(records)} examples ({e})")
    return records


# ---------------------------------------------------------------------------
# Synthetic Arabizi / Hinglish code-mixed generator (no public dataset
# exists for this). Extends benchmark/gen_data.py's template approach with a
# larger, more varied pool so it's not just a handful of recycled names.
# ---------------------------------------------------------------------------
_ARABIZI_PERSON = [
    "Ahmed", "Mohammed", "Fatima", "Aisha", "Omar Haddad", "Youssef Nasser",
    "Khalid", "Layla", "Sara Nabil", "Noor", "Hassan Karam", "Hussein Aziz",
    "Amina", "Zainab", "Ali Mansour", "Yousef", "Kareem", "Rania Saleh",
    "Huda", "Tariq Rashid", "Bilal", "Salma", "Reem Farouk", "Malak",
    "Adel Ibrahim", "Hana", "Dina Qasim", "Samir Hamdan", "Leila",
    "Rohan Sharma", "Priya Nair", "Amitabh Verma", "Kavya Reddy",
    "Farhan Khan", "Zara Sheikh", "Imran Qureshi", "Ayesha Malik",
    "Rahul Gupta", "Neha Kapoor", "Sanjay Iyer", "Meera Pillai",
]
_ARABIZI_ADDRESS = [
    "shar3 el malek, Dubai", "near Marine Drive, Mumbai", "gali number 5, Karachi",
    "Jumeirah Beach Road, Dubai", "MG Road, Bangalore", "shar3 al jamea, Cairo",
    "sector 21, Noida", "al mantiqa al sinaeya, Sharjah", "Bandra West, Mumbai",
    "downtown, Abu Dhabi", "Model Town, Lahore", "al corniche, Doha",
    "Anna Salai, Chennai", "hayy al nozha, Cairo", "Koramangala, Bangalore",
]
_ARABIZI_ORG = [
    "Al Habtoor Group", "Emirates Airlines", "Larsen & Toubro", "Reliance Industries",
    "Etisalat", "Tata Consultancy", "Almarai", "Infosys", "Orascom", "Emaar Properties",
]
_ARABIZI_TEMPLATES = [
    [("lit", "ana esmi "), ("PERSON", None), ("lit", ", w ana min "), ("ADDRESS", None), ("lit", ".")],
    [("lit", "mera naam "), ("PERSON", None), ("lit", " hai, main "), ("ADDRESS", None), ("lit", " mein rehta hoon.")],
    [("lit", "call "), ("PERSON", None), ("lit", " 3ala rakam el maktab fi "), ("ADDRESS", None), ("lit", ".")],
    [("lit", "customer "), ("PERSON", None), ("lit", " works at "), ("ORG", None), ("lit", ", office "), ("ADDRESS", None), ("lit", ".")],
    [("lit", "mulaqat "), ("PERSON", None), ("lit", " se "), ("ADDRESS", None), ("lit", " mein hui thi."), ],
    [("lit", "shukran "), ("PERSON", None), ("lit", " min "), ("ORG", None), ("lit", " 3ala el musa3ada.")],
    [("lit", "yeh "), ("PERSON", None), ("lit", " ka ghar hai, "), ("ADDRESS", None), ("lit", " ke paas.")],
]
_POOLS = {"PERSON": _ARABIZI_PERSON, "ADDRESS": _ARABIZI_ADDRESS, "ORG": _ARABIZI_ORG}


def gen_arabizi(n: int, rng: random.Random):
    records = []
    for _ in range(n):
        template = rng.choice(_ARABIZI_TEMPLATES)
        text, ents = "", []
        for kind, lit in template:
            if kind == "lit":
                text += lit
            else:
                v = rng.choice(_POOLS[kind])
                start = len(text)
                text += v
                ents.append({"start": start, "end": len(text), "type": kind})
        records.append({"lang": "arabizi", "source": "synthetic", "text": text, "entities": ents})
    return records


# ---------------------------------------------------------------------------
def split_train_val(records: list[dict], val_frac: float, rng: random.Random):
    """Stratify the split per language so validation always has every lang."""
    by_lang = defaultdict(list)
    for r in records:
        by_lang[r["lang"]].append(r)
    train, val = [], []
    for lang, recs in by_lang.items():
        recs = recs[:]
        rng.shuffle(recs)
        n_val = max(1, int(len(recs) * val_frac)) if len(recs) > 1 else 0
        val.extend(recs[:n_val])
        train.extend(recs[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def print_report(records: list[dict]):
    by_lang_source = Counter((r["lang"], r["source"]) for r in records)
    by_lang_type = Counter((r["lang"], e["type"]) for r in records for e in r["entities"])

    print("\n=== examples per language / source ===")
    for (lang, source), count in sorted(by_lang_source.items()):
        print(f"  {lang:8s} {source:12s} {count}")

    print("\n=== entity label counts per language ===")
    for lang in sorted({l for l, _ in by_lang_source}):
        counts = {t: by_lang_type.get((lang, t), 0) for t in ("PERSON", "ADDRESS", "ORG")}
        print(f"  {lang:8s} {counts}")

    print("\n=== sample records (verify offsets bracket the right span) ===")
    seen_langs = set()
    for r in records:
        if r["lang"] in seen_langs or not r["entities"]:
            continue
        seen_langs.add(r["lang"])
        print(f"\n  [{r['lang']}/{r['source']}] {r['text']!r}")
        for e in r["entities"]:
            print(f"      {e['type']:8s} {e['start']:>3}:{e['end']:<3} -> {r['text'][e['start']:e['end']]!r}")
        if len(seen_langs) >= 6:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="examples per (language, source) pull")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", default="training/data")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    all_records = []
    print("Pulling real data (streamed, capped per source)...")
    for lang, source, loader in REAL_SOURCES:
        recs = pull_real(lang, source, loader, args.n)
        print(f"  {lang}/{source}: {len(recs)} examples")
        all_records.extend(recs)

    print("\nGenerating synthetic Arabizi/Hinglish data...")
    arabizi = gen_arabizi(args.n, rng)
    print(f"  arabizi/synthetic: {len(arabizi)} examples")
    all_records.extend(arabizi)

    rng.shuffle(all_records)
    train, val = split_train_val(all_records, args.val_frac, rng)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, recs in (("train.jsonl", train), ("val.jsonl", val)):
        with open(out_dir / name, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(train)} train / {len(val)} val examples to {out_dir}/")
    print_report(all_records)


if __name__ == "__main__":
    main()

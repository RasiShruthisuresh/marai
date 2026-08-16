"""Add real (non-synthetic) held-out Tamil/Arabic NER examples to the gold set.

Pulls from the *test* split of wikiann/naamapadam, never `train` -- so there's
no overlap with training/data/{train,val}.jsonl, which training/build_dataset.py
built from the `train` split. Converts BIO tags to marai's canonical PERSON/
ADDRESS/ORG spans with the same logic training/build_dataset.py uses, so real
and synthetic records share one schema.

Licensing (checked 2026-08-16, see CLAUDE.md):
- ai4bharat/naamapadam: CC0-1.0 (public domain) -- no restrictions.
- unimelb-nlp/wikiann: license "unknown" on HF; built from Wikipedia anchor
  text (Pan et al. 2017), conventionally treated as inheriting Wikipedia's
  CC-BY-SA 3.0 / GFDL (attribution + share-alike) -- NOT non-commercial, but
  share-alike could arguably reach downstream model weights, which is an
  unsettled question for ML training data. Included per explicit user
  decision; revisit before monetizing marai.

Only PERSON/ADDRESS/ORG appear in real records -- EMAIL/PHONE/ID stay
synthetic-only since neither source dataset has that PII.

Usage:
    python benchmark/add_real_data.py --n 15 --out benchmark/gold.jsonl
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "training"))
from build_dataset import tokens_to_record  # noqa: E402

from datasets import load_dataset

REAL_TEST_SOURCES = [
    ("ta", "wikiann", lambda: load_dataset("unimelb-nlp/wikiann", "ta", split="test", streaming=True)),
    ("ta", "naamapadam", lambda: load_dataset(
        "parquet",
        data_files="hf://datasets/ai4bharat/naamapadam@refs%2Fconvert%2Fparquet/ta/test/0000.parquet",
        split="train", streaming=True,
    )),
    ("ar", "wikiann", lambda: load_dataset("unimelb-nlp/wikiann", "ar", split="test", streaming=True)),
]


def pull(lang, source, loader, n):
    records = []
    ds = loader()
    tag_names = ds.features["ner_tags"].feature.names
    for ex in itertools.islice(ds, n):
        if not ex["tokens"]:
            continue
        rec = tokens_to_record(lang, f"{source}-test-real", ex["tokens"], ex["ner_tags"], tag_names)
        if rec["entities"]:  # skip examples with no PII, they add no signal
            records.append(rec)
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15, help="held-out examples to pull per (lang, source)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "gold.jsonl"))
    args = ap.parse_args()

    existing = []
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            existing = [json.loads(line) for line in f if line.strip()]
    existing_texts = {r["text"] for r in existing}

    added = []
    for lang, source, loader in REAL_TEST_SOURCES:
        recs = pull(lang, source, loader, args.n)
        recs = [r for r in recs if r["text"] not in existing_texts]
        print(f"  {lang}/{source}: +{len(recs)} real examples")
        added.extend(recs)

    with open(args.out, "w", encoding="utf-8") as f:
        for r in existing + added:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n{args.out}: {len(existing)} existing + {len(added)} real = {len(existing) + len(added)} total")


if __name__ == "__main__":
    main()

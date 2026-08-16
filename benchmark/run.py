"""Run the benchmark and print comparison tables.

    python benchmark/run.py                          # rules-only vs presidio (if installed)
    python benchmark/run.py --model                  # also run marai + stock GLiNER
    python benchmark/run.py --model --finetuned-model your-name/marai-gliner-v1
                                                       # + a fine-tuned checkpoint, for
                                                       # a direct fine-tuned vs stock row
    python benchmark/run.py --gold benchmark/gold.jsonl --mode overlap

RECALL is highlighted because a missed span = a PII leak.
"""
from __future__ import annotations
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scorer          # noqa: E402
import adapters        # noqa: E402

LANGS = ["en", "ta", "ar", "arabizi"]
TYPES = ["PERSON", "EMAIL", "PHONE", "ID", "ADDRESS"]


def _row(name, cells, w=22):
    return name.ljust(w) + "".join(str(c).ljust(10) for c in cells)


def _pct(x):
    return f"{x * 100:5.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=os.path.join(os.path.dirname(__file__), "gold.jsonl"))
    ap.add_argument("--mode", default="overlap", choices=["overlap", "exact"])
    ap.add_argument("--model", action="store_true", help="also run marai + stock GLiNER")
    ap.add_argument("--finetuned-model", default=None,
                     help="HF repo id or local path of a fine-tuned GLiNER checkpoint; "
                          "adds a second marai row alongside stock GLiNER (implies --model)")
    ap.add_argument("--presidio-lang", default="en")
    args = ap.parse_args()

    if not os.path.exists(args.gold):
        sys.exit(f"gold set not found: {args.gold}\nRun: python benchmark/gen_data.py --out {args.gold}")

    records = scorer.load(args.gold)
    print(f"\nGold set: {len(records)} examples  |  match mode: {args.mode}\n")

    systems = adapters.available(
        use_model=args.model or bool(args.finetuned_model),
        presidio_lang=args.presidio_lang,
        finetuned_model=args.finetuned_model,
    )
    if not systems:
        sys.exit("no systems available to benchmark.")

    results = {name: scorer.evaluate(records, fn, args.mode) for name, fn in systems.items()}

    # 1) overall
    print("=" * 74)
    print("OVERALL (higher = better; RECALL = % of PII caught, i.e. anti-leakage)")
    print("=" * 74)
    print(_row("system", ["prec", "recall", "f1"]))
    print("-" * 74)
    for name, res in results.items():
        p, r, f = res["overall"]
        print(_row(name, [_pct(p), _pct(r), _pct(f)]))

    # 2) recall by language
    print("\n" + "=" * 74)
    print("RECALL BY LANGUAGE  (where the English-first tools fall apart)")
    print("=" * 74)
    print(_row("system", LANGS))
    print("-" * 74)
    for name, res in results.items():
        cells = [_pct(res["by_lang"].get(l, (0, 0, 0))[1]) for l in LANGS]
        print(_row(name, cells))

    # 3) recall by type
    print("\n" + "=" * 74)
    print("RECALL BY PII TYPE  (rules nail structured PII; names need the model)")
    print("=" * 74)
    print(_row("system", TYPES))
    print("-" * 74)
    for name, res in results.items():
        cells = [_pct(res["by_type"].get(t, (0, 0, 0))[1]) for t in TYPES]
        print(_row(name, cells))
    print()


if __name__ == "__main__":
    main()

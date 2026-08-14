# marai benchmark

Proof, not vibes. This measures how well marai (and Microsoft Presidio) catch PII
across **English, Tamil, Arabic, and Arabizi** — with **recall** front and centre,
because a missed span is a real privacy leak.

## What's here

- `gen_data.py` — builds a labelled gold set with **exact ground-truth spans** (synthetic,
  fully fake PII). Same generator seeds your fine-tuning data later.
- `scorer.py` — span-level precision / recall / F1, per language and per PII type.
- `adapters.py` — wraps each system (marai rules, marai+GLiNER, Presidio) to a common format.
- `run.py` — runs everything available and prints the comparison tables.
- `gold.jsonl` — a ready-made 120-example gold set so you can run immediately.

## Run it (3 steps)

```bash
# 1. (optional) regenerate the gold set
python benchmark/gen_data.py --n 40 --out benchmark/gold.jsonl

# 2. rules-only baseline (works with zero extra installs)
python benchmark/run.py

# 3. the real comparison — add the model and Presidio
pip install "marai[ml]"                       # GLiNER
pip install presidio-analyzer presidio-anonymizer
python -m spacy download en_core_web_lg       # Presidio's English model
python benchmark/run.py --model
```

## Reading the results

Three tables print:

1. **Overall** — precision / recall / F1 per system.
2. **Recall by language** — this is the money table. English-first tools (Presidio with an
   English model) collapse on Tamil / Arabic / Arabizi. marai + GLiNER should hold up.
3. **Recall by type** — rules give ~100% on EMAIL / PHONE / ID (structured PII); PERSON and
   ADDRESS only light up once you add the model (`--model`).

The point you're demonstrating: **structured PII is easy and everyone gets it; the gap is
names and addresses in non-English / code-mixed text — and that's where marai wins.**

## Honest notes

- The gold set is **synthetic and small** — good for a demo and a blog post, not a published
  academic claim. For a citable benchmark, expand it and add **human-labelled real-world
  (but consented / public) text**.
- Presidio is run here with an **English** model on purpose — that *is* the realistic default
  most teams use, and it's exactly why it fails on Indic/Arabic text. If you want to be extra
  fair, note that Presidio *can* be configured with other spaCy/transformer models, though
  strong Tamil/Arabizi pipelines mostly don't exist off the shelf (which is the whole point).
- Never put real personal data in the gold set.

## Turn this into the article

Run `--model`, screenshot the "recall by language" table, and you have the figure for:
*"Why PII tools fail on Tamil and code-mixed text — and what I built."*

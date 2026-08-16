# marai benchmark

Proof, not vibes. This measures how well marai (and Microsoft Presidio) catch PII
across **English, Tamil, Arabic, and Arabizi** — with **recall** front and centre,
because a missed span is a real privacy leak.

## What's here

- `gen_data.py` — builds a labelled gold set with **exact ground-truth spans** (synthetic,
  fully fake PII). Same generator seeds your fine-tuning data later.
- `add_real_data.py` — appends real, held-out (test-split, never train-split) Tamil/Arabic
  NER examples from wikiann/naamapadam to the gold set — see **Real data** below.
- `scorer.py` — span-level precision / recall / F1, per language and per PII type.
- `adapters.py` — wraps each system (marai rules, marai+GLiNER stock/fine-tuned, Presidio)
  to a common format.
- `run.py` — runs everything available and prints the comparison tables.
- `gold.jsonl` — a ready-made 162-example gold set (120 synthetic + 42 real) so you can run
  immediately.

## Run it (3 steps)

```bash
# 1. (optional) regenerate the synthetic portion, then re-add real data
python benchmark/gen_data.py --n 40 --out benchmark/gold.jsonl
python benchmark/add_real_data.py --n 15

# 2. rules-only baseline (works with zero extra installs)
python benchmark/run.py

# 3. the real comparison — add the model and Presidio
pip install "marai[ml]"                       # GLiNER
pip install presidio-analyzer presidio-anonymizer
python -m spacy download en_core_web_lg       # Presidio's English model
python benchmark/run.py --model                                          # stock GLiNER
python benchmark/run.py --finetuned-model your-name/marai-gliner-v1      # + your fine-tune
```

## Real data

`add_real_data.py` pulls held-out examples (the dataset's `test` split — training used
`train`, so there's no leakage) from two sources, converted to marai's PERSON/ADDRESS/ORG
span format:

| source | langs used here | license | notes |
|---|---|---|---|
| [`ai4bharat/naamapadam`](https://huggingface.co/datasets/ai4bharat/naamapadam) | ta | **CC0-1.0** | public domain, no restrictions |
| [`unimelb-nlp/wikiann`](https://huggingface.co/datasets/unimelb-nlp/wikiann) | ta, ar | **unclear** — "unknown" on HF | Wikipedia-derived (Pan et al. 2017); conventionally treated as CC-BY-SA 3.0/GFDL (attribution + share-alike), *not* non-commercial, but share-alike arguably reaching model weights trained on it is an unsettled question. Included as a judgment call since marai is MIT and may be monetized — revisit with a lawyer before relying on this. |

Only PERSON/ADDRESS/ORG appear in real records; neither source has EMAIL/PHONE/ID-style PII,
so that stays synthetic-only.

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

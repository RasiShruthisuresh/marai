# marai

**Multilingual PII detection & redaction** for Tamil, Arabic, Arabizi, English, and more.
A zero-dependency rules core plus an optional model layer for names and addresses — runs
**locally**, so your data never leaves your machine.

> **marai** — from Tamil **மறை**, *"to conceal / hide."* The name also carries *ai* inside it.

---

## Why marai

Most PII tools are built English-first and stumble on real-world data: regional scripts,
transliterated "Arabizi" / Hinglish, and numbers written in Eastern-Arabic digits (٠١٢٣).
marai is designed for exactly that messy, mixed-script text — and it runs in your own code,
so sensitive data is never sent to a third-party service.

Two layers:
- **Rules** catch structured PII (emails, phone numbers, national IDs like Aadhaar and
  Emirates ID) — fast, dependency-free, and reliable.
- An optional **model** ([GLiNER](https://github.com/urchade/GLiNER)) catches names and
  addresses, which have no reliable pattern.

## Install

```bash
pip install marai            # core — zero dependencies
pip install "marai[ml]"      # + model layer for names/addresses
```

## Quick start

```python
from marai import redact, detect

redact("Call me on 98765 43210 or mail x@y.com")
# 'Call me on [PHONE] or mail [EMAIL]'

for e in detect("Aadhaar 1234 5678 9012"):
    print(e.type, e.detail, e.text)
# ID aadhaar 1234 5678 9012
```

Redaction styles via `mask=`:

| mask          | output for an email                |
|---------------|------------------------------------|
| `label`       | `[EMAIL]`                          |
| `type_detail` | `[AADHAAR]` (the specific id type) |
| `block`       | `██████████`                       |
| `hash`        | `<EMAIL_3f9a1c>` (stable token)    |

### Names & addresses (model layer)

```python
from marai import Redactor

r = Redactor(use_model=True)          # loads GLiNER on first use
clean, found = r.redact("I'm Sarah Mitchell, call 98765 43210")
# "I'm [PERSON], call [PHONE]"
```

### Using a fine-tuned model

The default checkpoint (`urchade/gliner_multi_pii-v1`) is a general-purpose starting point.
For real Tamil / Arabic / Telugu accuracy, fine-tune it on your own data (see `training/`)
and point `model_name` at the result — a local checkpoint dir or a Hugging Face repo id both
work:

```python
r = Redactor(use_model=True, model_name="training/marai-gliner/final")   # local checkpoint
r = Redactor(use_model=True, model_name="your-username/marai-gliner-v1") # or a pushed HF repo
```

On marai's benchmark, fine-tuning lifted ADDRESS recall from 37.5% to 71.9% and overall
recall from 92.3% to 97.2% — see [Benchmark](#benchmark) below.

### Clean a dataset

```python
from marai import redact
dataset = dataset.map(lambda row: {"text": redact(row["text"])})
```

## Command line

```bash
marai detect "email foo@bar.com or ٠٥٥١٢٣٤٥٦٧"
marai clean ./data/ --mask label            # cleans .txt/.md/.csv/.json/.log in a folder
marai clean "Aadhaar 1234 5678 9012" --model
marai detect "..." --model-name your-username/marai-gliner-v1   # fine-tuned checkpoint
```

## How it works

```
text ─► rules  (emails, phones, Aadhaar, Emirates ID; Western + Eastern digits)
     └► model  (PERSON, ADDRESS, ORG via GLiNER)   — optional
              │
              ▼
        merge overlaps  ─►  detect() / redact()
```

- Rules are pure standard-library `re` — no dependencies, fully local.
- The model is [GLiNER](https://github.com/urchade/GLiNER): small (~200M), CPU-friendly,
  and fine-tunable.
- On overlap, rules always win: rules and the model never legitimately compete for the same
  PII type (rules only ever produce EMAIL/PHONE/ID; the model only ever produces
  PERSON/ADDRESS/ORG), so an overlap means the model mislabelled a span rules already
  matched exactly.

## Benchmark

The `benchmark/` folder compares marai against Microsoft Presidio on a labelled multilingual
gold set (English, Tamil, Arabic, Arabizi) — 162 examples: 120 synthetic + 42 real, held-out
examples from public NER datasets. Scored on recall first (a missed span is a leak):

```bash
python benchmark/run.py                                                  # rules vs presidio
python benchmark/run.py --model                                          # + stock GLiNER
python benchmark/run.py --finetuned-model your-username/marai-gliner-v1  # + your fine-tune
```

Latest result, stock vs. a Tamil/Arabic/Telugu-fine-tuned checkpoint:

| system | precision | recall | F1 |
|---|---|---|---|
| rules only | 100.0 | 51.8 | 68.2 |
| rules + GLiNER (stock) | 96.8 | 92.3 | 94.5 |
| **rules + GLiNER (fine-tuned)** | 92.4 | **97.2** | **94.8** |
| presidio | 86.1 | 59.8 | 70.6 |

Fine-tuning's biggest wins: ADDRESS recall 37.5%→71.9%, Arabic recall 88.9%→98.0%, Tamil
87.0%→93.0%. See `benchmark/README.md` for the full per-language / per-type breakdown and how
the real examples were sourced (and licensed — one source's license is unclear, flagged
there). The gold set is still small enough to be a demonstration, not a formal study.

## Roadmap

- ~~Fine-tune the model layer on Tamil / Arabic / Arabizi / Hinglish PII.~~ Done — see
  [Using a fine-tuned model](#using-a-fine-tuned-model) and the benchmark above.
- Expand the labelled benchmark further with more real (public / consented) text, beyond the
  current 42 held-out examples — and resolve the wikiann licensing question before relying on
  it for a commercial release.
- Fine-tune on Hinglish specifically (current fine-tune covers Tamil / Arabic / Telugu).
- Aadhaar Verhoeff-checksum validation to reduce false positives.
- More national-ID recognisers (PAN, GSTIN, Saudi/UAE IDs).

## Notes

- The rules patterns cover common formats and will benefit from hardening and checksum
  validation for production use.
- The model layer can over-predict names; for high-stakes data, use human review.

## License

MIT — see [LICENSE](LICENSE).

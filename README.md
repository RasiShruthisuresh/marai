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

## Benchmark

The `benchmark/` folder compares marai against Microsoft Presidio on a labelled multilingual
test set (English, Tamil, Arabic, Arabizi), scored on recall (a missed span is a leak):

```bash
python benchmark/run.py --model
```

The gold set is synthetic and intended as a demonstration, not a formal study.

## Roadmap

- Fine-tune the model layer on Tamil / Arabic / Arabizi / Hinglish PII.
- Expand the labelled benchmark with real (public / consented) text.
- Aadhaar Verhoeff-checksum validation to reduce false positives.
- More national-ID recognisers (PAN, GSTIN, Saudi/UAE IDs).

## Notes

- The rules patterns cover common formats and will benefit from hardening and checksum
  validation for production use.
- The model layer can over-predict names; for high-stakes data, use human review.

## License

MIT — see [LICENSE](LICENSE).

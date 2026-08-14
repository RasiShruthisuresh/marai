# marai

**Multilingual PII detection & redaction** — Tamil, Arabic, Arabizi, English, and more.
A zero-dependency rules core plus an optional GLiNER model layer for names & addresses.

> **marai** — from Tamil **மறை**, "to conceal / hide / redact." The name also carries
> *ai* inside it. The tool conceals personal data in your text before it reaches a model,
> a log, or a dataset — and it runs **locally**, so your data never has to leave your machine.

> ⚠️ **Before publishing:** confirm `marai` is free on PyPI by trying to register it
> (a search suggests it's available, but only registration is definitive).

---

## Why this exists

Developers cleaning data for training / RAG / logging don't want to paste sensitive data
into someone's website. They want something that runs **in their own code, as they go**.
`marai` is that: `pip install`, one function call, done.

Structured PII (emails, phones, national IDs — including Eastern-Arabic numerals ٠١٢٣) is
caught by fast, reliable **rules**. Names and addresses — which have no reliable pattern —
are caught by an optional **model** (GLiNER). Nothing is sent anywhere.

Its edge is the messy, mixed-script, non-English text — Tamil, Arabic, Arabizi, Hinglish —
that English-first tools like Presidio and AWS Comprehend handle poorly.

## Install

```bash
pip install -e .              # core only — zero dependencies
pip install -e ".[ml]"        # + GLiNER model layer for names/addresses
```

(Published version would be `pip install marai` / `pip install marai[ml]`.)

## Use it in code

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
| `type_detail` | `[AADHAAR]` (uses the specific id) |
| `block`       | `██████████`                       |
| `hash`        | `<EMAIL_3f9a1c>` (stable token)    |

### With the model layer (names & addresses)

```python
from marai import Redactor

r = Redactor(use_model=True)          # loads GLiNER (first run downloads weights)
clean, found = r.redact("I'm Sarah Mitchell, call 98765 43210")
# 'I'm [PERSON], call [PHONE]'
```

### Clean a whole dataset as it flows

```python
from marai import redact
dataset = dataset.map(lambda row: {"text": redact(row["text"])})
```

## Use it from the terminal

```bash
marai detect "email foo@bar.com or ٠٥٥١٢٣٤٥٦٧"
marai clean ./training_data/ --mask label        # cleans .txt/.md/.csv/.json/.log in a folder
marai clean "Aadhaar 1234 5678 9012" --model     # also catch names with GLiNER
```

## How it works

```
text ──► rules layer   (emails, phones, Aadhaar, Emirates ID; Western + Eastern digits)
     └──► model layer   (PERSON, ADDRESS, ORG via GLiNER)   ← optional, pip install marai[ml]
             │
             ▼
         merge overlaps (Aadhaar stays ID, not phone) ──► detect() / redact()
```

- **Rules** are pure stdlib `re` — no dependencies, fully local, reliable for structured PII.
- **Model** is [GLiNER](https://github.com/urchade/GLiNER): small (~200M), CPU-friendly, fine-tunable.

## Roadmap (the part that becomes the product)

- [ ] **Fine-tune GLiNER** on Tamil / Arabic / Arabizi / Hinglish PII — this is the moat.
- [ ] **Publish an accuracy benchmark** vs. Microsoft Presidio & AWS Comprehend on code-mixed text.
- [ ] Aadhaar **Verhoeff checksum** validation to cut false positives.
- [ ] Per-country ID recognisers (PAN, GSTIN, Saudi/UAE IDs) with validation.
- [ ] A hosted API (FastAPI) built on this same core, for teams who don't want to run the model.
- [ ] Framework plugins: n8n node, LangChain / LlamaIndex component.

## Caveats (be honest with users)

- Rules here are **demo-grade**: phone/ID patterns are tuned for common formats and will need
  hardening + checksum validation for production.
- The model layer can over-predict names (a known GLiNER trait) — use thresholds and, for
  high-stakes data, human-in-the-loop review.

## License

MIT.

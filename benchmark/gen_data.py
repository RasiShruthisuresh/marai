"""Generate a labelled gold test set with EXACT ground-truth PII spans.

Because each example is built by inserting known PII values into templates, we
know every span's offset by construction — no hand-labelling, no offset errors.
This same generator is the seed of your fine-tuning data later.

Output: JSONL, one record per line:
    {"lang": "ta", "text": "...", "entities": [{"start": 12, "end": 25, "type": "PERSON"}, ...]}

Usage:
    python benchmark/gen_data.py --n 40 --out benchmark/gold.jsonl
"""
from __future__ import annotations
import argparse
import json
import random

# --- fake PII pools (all invented — never real people) ---
POOLS = {
    "en": {
        "PERSON":  ["Sarah Mitchell", "John Carter", "Priya Nair", "David Ross", "Ananya Rao"],
        "EMAIL":   ["sarah.m@example.com", "jcarter@test.co", "priya_nair@sample.in"],
        "PHONE":   ["+44 7700 900123", "98765 43210", "+91 98765 43210"],
        "ID":      ["1234 5678 9012", "2345 6789 0123"],           # Aadhaar-style
        "ADDRESS": ["12 MG Road, Chennai", "44 Park Street, Kolkata"],
    },
    "ta": {
        "PERSON":  ["\u0b95\u0bbe\u0baf\u0ba4\u0bcd\u0bb0\u0bbf \u0bb0\u0bbe\u0bae\u0ba9\u0bcd",
                     "\u0b85\u0bb0\u0bc1\u0ba3\u0bcd \u0b95\u0bc1\u0bae\u0bbe\u0bb0\u0bcd",
                     "\u0bae\u0bc0\u0ba9\u0bbe \u0bb2\u0b9f\u0bcd\u0b9a\u0bc1\u0bae\u0bbf",
                     "\u0b9a\u0bc1\u0bb0\u0bc7\u0bb7\u0bcd \u0baa\u0bbe\u0baa\u0bc1"],
        "EMAIL":   ["kayathri@example.com", "arun_k@sample.in"],
        "PHONE":   ["98765 43210", "+91 90000 12345"],
        "ID":      ["1234 5678 9012", "3456 7890 1234"],
        "ADDRESS": ["12, \u0b95\u0bbe\u0ba8\u0bcd\u0ba4\u0bbf \u0ba4\u0bc6\u0bb0\u0bc1, \u0b9a\u0bc6\u0ba9\u0bcd\u0ba9\u0bc8"],
    },
    "ar": {
        "PERSON":  ["\u0623\u062d\u0645\u062f \u0627\u0644\u0641\u0647\u062f",
                     "\u0644\u064a\u0644\u0649 \u062d\u0633\u0646",
                     "\u0645\u062d\u0645\u062f \u0633\u0639\u064a\u062f",
                     "\u0641\u0627\u0637\u0645\u0629 \u0639\u0644\u064a"],
        "EMAIL":   ["ahmed@example.com", "laila.h@sample.ae"],
        "PHONE":   ["\u0660\u0665\u0665\u0661\u0662\u0663\u0664\u0665\u0666\u0667",  # eastern-arabic digits
                     "\u0660\u0665\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667"],
        "ID":      ["\u0667\u0668\u0664-\u0661\u0669\u0669\u0660-\u0661\u0662\u0663\u0664\u0665\u0666\u0667-\u0661"],  # Emirates ID
        "ADDRESS": ["\u0634\u0627\u0631\u0639 \u0627\u0644\u0645\u0644\u0643\u060c \u062f\u0628\u064a"],
    },
    "arabizi": {  # Arabic/Hindi transliterated into Latin script + code-mixing
        "PERSON":  ["Layla", "Kareem", "Omar Haddad", "Sara Nabil"],
        "EMAIL":   ["layla90@example.com", "kareem@sample.co"],
        "PHONE":   ["0501234567", "+971 50 123 4567"],
        "ID":      ["1234 5678 9012"],
        "ADDRESS": ["shar3 el malek, Dubai"],
    },
}

# templates: list of (kind, value) — kind is "lit" (literal text) or a PII type
TEMPLATES = {
    "en": [
        [("lit", "Hi, I'm "), ("PERSON", None), ("lit", ". Reach me at "), ("EMAIL", None),
         ("lit", " or "), ("PHONE", None), ("lit", ".")],
        [("lit", "Customer "), ("PERSON", None), ("lit", ", Aadhaar "), ("ID", None),
         ("lit", ", lives at "), ("ADDRESS", None), ("lit", ".")],
        [("lit", "Please call "), ("PHONE", None), ("lit", " and email "), ("EMAIL", None), ("lit", ".")],
    ],
    "ta": [
        [("lit", "\u0bb5\u0ba3\u0b95\u0bcd\u0b95\u0bae\u0bcd, \u0b8e\u0ba9\u0bcd \u0baa\u0bc6\u0baf\u0bb0\u0bcd "),
         ("PERSON", None), ("lit", ". \u0ba4\u0bca\u0bb2\u0bc8\u0baa\u0bc7\u0b9a\u0bbf "), ("PHONE", None),
         ("lit", ", \u0b86\u0ba4\u0bbe\u0bb0\u0bcd "), ("ID", None), ("lit", ".")],
        [("lit", "\u0bb5\u0bbe\u0b9f\u0bbf\u0b95\u0bcd\u0b95\u0bc8\u0baf\u0bbe\u0bb3\u0bb0\u0bcd "), ("PERSON", None),
         ("lit", " \u0bae\u0bbf\u0e17\u0bcd\u0b95\u0bc7\u0bb2\u0bcd "), ("EMAIL", None), ("lit", ".")],
    ],
    "ar": [
        [("lit", "\u0645\u0631\u062d\u0628\u0627\u060c \u0627\u0633\u0645\u064a "), ("PERSON", None),
         ("lit", ". \u0631\u0642\u0645\u064a "), ("PHONE", None),
         ("lit", " \u0648\u0647\u0648\u064a\u062a\u064a "), ("ID", None), ("lit", ".")],
        [("lit", "\u0627\u0644\u0639\u0645\u064a\u0644 "), ("PERSON", None),
         ("lit", "\u060c \u0627\u0644\u0628\u0631\u064a\u062f "), ("EMAIL", None), ("lit", ".")],
    ],
    "arabizi": [
        [("lit", "ana esmi "), ("PERSON", None), ("lit", ", mobile "), ("PHONE", None),
         ("lit", " w email "), ("EMAIL", None)],
        [("lit", "call "), ("PERSON", None), ("lit", " 3ala "), ("PHONE", None)],
    ],
}


def _val(lang, ptype, rng):
    pool = POOLS.get(lang, {}).get(ptype) or POOLS["en"].get(ptype, ["X"])
    return rng.choice(pool)


def build(lang, template, rng):
    text, ents = "", []
    for kind, _ in template:
        if kind == "lit":
            text += _
        else:
            v = _val(lang, kind, rng)
            start = len(text)
            text += v
            ents.append({"start": start, "end": len(text), "type": kind})
    return {"lang": lang, "text": text, "entities": ents}


def generate(n_per_lang: int, seed: int = 7):
    rng = random.Random(seed)
    out = []
    for lang, templates in TEMPLATES.items():
        for _ in range(n_per_lang):
            out.append(build(lang, rng.choice(templates), rng))
    rng.shuffle(out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="examples per language")
    ap.add_argument("--out", default="benchmark/gold.jsonl")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    data = generate(args.n, args.seed)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in data:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(data)} examples to {args.out}")

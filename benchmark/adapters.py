"""Adapters: wrap each PII system so it returns canonical {start,end,type} spans.

Systems that aren't installed are simply skipped, so the benchmark runs with
whatever you have. marai's rules layer always works (zero deps).
"""
from __future__ import annotations

# canonical types: PERSON, EMAIL, PHONE, ID, ADDRESS, ORG


# ---------- marai (rules only) ----------
def marai_rules():
    from marai import Redactor
    r = Redactor(use_model=False)

    def fn(text):
        return [{"start": e.start, "end": e.end, "type": e.type} for e in r.detect(text)]
    return fn


# ---------- marai (rules + GLiNER) ----------
def marai_full():
    from marai import Redactor
    r = Redactor(use_model=True)   # loads GLiNER (needs marai[ml] + first-run download)

    def fn(text):
        return [{"start": e.start, "end": e.end, "type": e.type} for e in r.detect(text)]
    return fn


# ---------- Microsoft Presidio ----------
_PRESIDIO_MAP = {
    "PERSON": "PERSON", "EMAIL_ADDRESS": "EMAIL", "PHONE_NUMBER": "PHONE",
    "LOCATION": "ADDRESS", "IN_AADHAAR": "ID", "IN_PAN": "ID",
    "AU_ABN": "ID", "US_SSN": "ID", "ORGANIZATION": "ORG", "NRP": "OTHER",
}


def presidio(language="en"):
    from presidio_analyzer import AnalyzerEngine
    engine = AnalyzerEngine()

    def fn(text):
        out = []
        for r in engine.analyze(text=text, language=language):
            t = _PRESIDIO_MAP.get(r.entity_type)
            if t:
                out.append({"start": r.start, "end": r.end, "type": t})
        return out
    return fn


# ---------- registry: only return what actually imports ----------
def available(use_model=False, presidio_lang="en"):
    systems = {}
    try:
        systems["marai (rules)"] = marai_rules()
    except Exception as e:
        print(f"  skip marai rules: {e}")
    if use_model:
        try:
            systems["marai (rules+GLiNER)"] = marai_full()
        except Exception as e:
            print(f"  skip marai+GLiNER: {e}")
    try:
        systems["presidio"] = presidio(presidio_lang)
    except Exception as e:
        print(f"  skip presidio (pip install presidio-analyzer + spacy model): {e}")
    return systems

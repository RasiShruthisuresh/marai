"""Core types and the public API: Entity, Redactor, detect(), redact()."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class Entity:
    """A single piece of detected PII."""
    text: str            # the exact substring
    type: str            # PERSON, EMAIL, PHONE, ID, ADDRESS, ORG, OTHER
    start: int           # char offset (inclusive)
    end: int             # char offset (exclusive)
    source: str = "rule"       # "rule" or "model"
    detail: str | None = None  # e.g. "aadhaar", "emirates_id"
    score: float | None = None # model confidence, when available

    def __repr__(self) -> str:
        return f"Entity({self.type}, {self.start}:{self.end}, {self.text!r}, {self.source})"


def _place(entities: list[Entity], kept: list[Entity]) -> list[Entity]:
    """Greedily add non-overlapping entities (earlier / longer wins ties) to kept,
    skipping any that overlap something already there."""
    ordered = sorted(entities, key=lambda e: (e.start, -(e.end - e.start)))
    for e in ordered:
        if not any(e.start < k.end and e.end > k.start for k in kept):
            kept.append(e)
    return kept


def _merge(ents: list[Entity]) -> list[Entity]:
    """Drop overlapping spans. Rule-sourced entities always win over model-sourced
    ones on overlap: rules and the model never legitimately compete for the same
    PII type (rules only ever produce EMAIL/PHONE/ID, the model only ever produces
    PERSON/ADDRESS/ORG), so an overlap means the model mislabelled a span rules
    already matched exactly -- e.g. an Aadhaar number should stay an ID, not get
    swallowed into a model-predicted ORG span that happens to start earlier.
    Within each source, ties keep the earlier / longer span."""
    kept = _place([e for e in ents if e.source == "rule"], [])
    kept = _place([e for e in ents if e.source != "rule"], kept)
    return sorted(kept, key=lambda e: e.start)


def _token(e: Entity, mask: str) -> str:
    if mask == "label":
        return f"[{e.type}]"
    if mask == "type_detail":
        return f"[{(e.detail or e.type).upper()}]"
    if mask == "block":
        return "\u2588" * max(2, e.end - e.start)
    if mask == "hash":
        import hashlib
        h = hashlib.sha1(e.text.encode("utf-8")).hexdigest()[:6]
        return f"<{e.type}_{h}>"
    return "[REDACTED]"


def _apply(text: str, ents: list[Entity], mask: str) -> str:
    out, i = [], 0
    for e in ents:
        out.append(text[i:e.start])
        out.append(_token(e, mask))
        i = e.end
    out.append(text[i:])
    return "".join(out)


class Redactor:
    """Detect and redact PII. Rules-only by default (no dependencies, runs
    locally). Pass use_model=True to also catch names/addresses with GLiNER.

        r = Redactor()                 # rules only
        r = Redactor(use_model=True)   # + GLiNER (needs `pip install marai[ml]`)
        clean, found = r.redact(text)
    """

    def __init__(
        self,
        use_model: bool = False,
        model_name: str = "urchade/gliner_multi_pii-v1",
        threshold: float = 0.5,
    ):
        self.use_model = use_model
        self._model = None
        if use_model:
            from .model import GlinerDetector
            self._model = GlinerDetector(model_name, threshold=threshold)

    def detect(self, text: str) -> list[Entity]:
        from . import rules
        ents = rules.detect(text)
        if self._model is not None:
            ents = ents + self._model.detect(text)
        return _merge(ents)

    def redact(self, text: str, mask: str = "label") -> tuple[str, list[Entity]]:
        """Return (redacted_text, entities). mask: label | type_detail | block | hash."""
        ents = self.detect(text)
        return _apply(text, ents, mask), ents


# --- module-level convenience (rules-only default engine) ---
_default: Redactor | None = None


def _get_default() -> Redactor:
    global _default
    if _default is None:
        _default = Redactor(use_model=False)
    return _default


def detect(text: str) -> list[Entity]:
    """Detect PII with the default (rules-only) engine."""
    return _get_default().detect(text)


def redact(text: str, mask: str = "label") -> str:
    """Redact PII with the default (rules-only) engine; returns clean text."""
    return _get_default().redact(text, mask=mask)[0]

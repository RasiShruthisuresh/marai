"""Optional model layer: names & addresses via GLiNER.

Kept separate and lazy-imported so the core package installs and runs with
zero dependencies. Enable with:  pip install marai[ml]

GLiNER is a small (~200M) NER model that runs on CPU. For strong Tamil / Arabic
/ code-mixed accuracy you will want to fine-tune it on your own data — the
default checkpoint is a starting point and baseline, not the finished product.
"""
from __future__ import annotations


class GlinerDetector:
    # Ask GLiNER only for the things rules can't do; structured PII stays with rules.
    _LABELS = ["person", "address", "organization"]
    _MAP = {"person": "PERSON", "address": "ADDRESS", "organization": "ORG"}

    def __init__(self, model_name: str = "urchade/gliner_multi_pii-v1", threshold: float = 0.5):
        try:
            from gliner import GLiNER
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "The model layer needs GLiNER. Install it with:\n"
                "    pip install marai[ml]\n"
                "(downloads model weights on first use — needs internet)."
            ) from e
        self.threshold = threshold
        self.model = GLiNER.from_pretrained(model_name)

    def detect(self, text: str):
        from .core import Entity
        preds = self.model.predict_entities(text, self._LABELS, threshold=self.threshold)
        out = []
        for p in preds:
            etype = self._MAP.get(p["label"].lower(), "OTHER")
            out.append(Entity(
                text=p["text"], type=etype,
                start=p["start"], end=p["end"],
                source="model", score=p.get("score"),
            ))
        return out

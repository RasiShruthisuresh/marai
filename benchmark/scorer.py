"""Span-level scoring for PII detection.

For privacy, RECALL is the number that matters: a missed gold span is a PII
leak. So the report leads with recall, and also shows precision and F1.

A predicted span counts as a hit for a gold span when their character ranges
overlap (default) or match exactly (--exact) AND their canonical types agree.
Each gold and each prediction is used at most once (greedy one-to-one match).
"""
from __future__ import annotations
import json
from collections import defaultdict

CANON = {"PERSON", "EMAIL", "PHONE", "ID", "ADDRESS", "ORG"}


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _overlap(a, b):
    return a["start"] < b["end"] and b["start"] < a["end"]


def _exact(a, b):
    return a["start"] == b["start"] and a["end"] == b["end"]


def match(gold, pred, mode="overlap"):
    """Return (tp, fp, fn) counting one-to-one type-aware span matches."""
    same = _exact if mode == "exact" else _overlap
    used = [False] * len(pred)
    tp = 0
    for g in gold:
        for i, p in enumerate(pred):
            if not used[i] and p["type"] == g["type"] and same(g, p):
                used[i] = True
                tp += 1
                break
    fn = len(gold) - tp
    fp = len(pred) - sum(used)
    return tp, fp, fn


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def evaluate(records, detect_fn, mode="overlap"):
    """detect_fn(text) -> list of {start,end,type} (canonical types)."""
    agg = [0, 0, 0]                                   # tp, fp, fn
    by_lang = defaultdict(lambda: [0, 0, 0])
    by_type = defaultdict(lambda: [0, 0, 0])
    for rec in records:
        gold = [e for e in rec["entities"] if e["type"] in CANON]
        pred = [e for e in detect_fn(rec["text"]) if e["type"] in CANON]
        tp, fp, fn = match(gold, pred, mode)
        agg[0] += tp; agg[1] += fp; agg[2] += fn
        L = by_lang[rec["lang"]]
        L[0] += tp; L[1] += fp; L[2] += fn
        # per-type recall: score each gold type separately
        for t in CANON:
            g_t = [e for e in gold if e["type"] == t]
            p_t = [e for e in pred if e["type"] == t]
            a, b, c = match(g_t, p_t, mode)
            T = by_type[t]
            T[0] += a; T[1] += b; T[2] += c
    return {
        "overall": _prf(*agg),
        "by_lang": {k: _prf(*v) for k, v in by_lang.items()},
        "by_type": {k: _prf(*v) for k, v in by_type.items()},
        "counts": tuple(agg),
    }

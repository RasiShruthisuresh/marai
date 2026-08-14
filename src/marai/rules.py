"""Rules layer: fast, dependency-free detectors for *structured* PII.

These handle the things regex does well and reliably — emails, phone numbers,
and national IDs — including Eastern-Arabic numerals (٠١٢٣...). Names and
addresses are NOT handled here; those need the model layer (see model.py),
because there is no reliable pattern for a human name.
"""
from __future__ import annotations
import re
from .core import Entity

# Western digits + Eastern-Arabic digits, so ٠٥٥١٢٣٤٥٦٧ is caught like 0551234567
_D = r"0-9\u0660-\u0669"

# Order matters: more specific / longer patterns first so they win overlap
# resolution over the greedy phone pattern (see core._merge).
_PATTERNS = [
    ("EMAIL",        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    # UAE Emirates ID: 784-YYYY-NNNNNNN-C (15 digits, any separators)
    ("ID_EMIRATES",  re.compile(rf"[{_D}]{{3}}[-\s]?[{_D}]{{4}}[-\s]?[{_D}]{{7}}[-\s]?[{_D}]")),
    # Aadhaar: 12 digits, usually grouped 4-4-4
    ("ID_AADHAAR",   re.compile(rf"(?<![{_D}])[{_D}]{{4}}\s?[{_D}]{{4}}\s?[{_D}]{{4}}(?![{_D}])")),
    # Phone: optional +, then 8+ digits with spaces / dashes / parens
    ("PHONE",        re.compile(rf"\+?[{_D}][{_D} ()\-]{{6,}}[{_D}]")),
]


def detect(text: str) -> list[Entity]:
    """Return structured-PII entities found by the rules layer."""
    out: list[Entity] = []
    for name, pat in _PATTERNS:
        for m in pat.finditer(text):
            frag = m.group(0)
            if name == "ID_EMIRATES":
                # Emirates IDs start with 784; skip anything else this pattern grabs
                if frag[0] not in "7\u0667":
                    continue
                etype, detail = "ID", "emirates_id"
            elif name == "ID_AADHAAR":
                etype, detail = "ID", "aadhaar"
            elif name == "EMAIL":
                etype, detail = "EMAIL", None
            else:
                etype, detail = "PHONE", None
            out.append(Entity(frag, etype, m.start(), m.end(), source="rule", detail=detail))
    return out

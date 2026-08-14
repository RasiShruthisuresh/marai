"""marai — multilingual PII detection & redaction.

Zero-dependency rules core (emails, phones, national IDs incl. Eastern-Arabic
numerals) plus an optional GLiNER model layer for names & addresses.

    from marai import redact, detect
    clean = redact("Call me on 98765 43210")   # -> "Call me on [PHONE]"
"""
from .core import Redactor, Entity, detect, redact

__all__ = ["Redactor", "Entity", "detect", "redact"]
__version__ = "0.1.0"

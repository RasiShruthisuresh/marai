"""Run: python examples/demo.py"""
from marai import Redactor

SAMPLE = """Hi, I'm Sarah Mitchell. Reach me at sarah.mitchell@example.com or +44 7700 900123.
\u0645\u0631\u062d\u0628\u0627\u060c \u0627\u0633\u0645\u064a \u0623\u062d\u0645\u062f \u0627\u0644\u0641\u0647\u062f. \u0631\u0642\u0645\u064a \u0660\u0665\u0665\u0661\u0662\u0663\u0664\u0665\u0666\u0667 \u0648\u0647\u0648\u064a\u062a\u064a \u0627\u0644\u0625\u0645\u0627\u0631\u0627\u062a\u064a\u0629 \u0667\u0668\u0664-\u0661\u0669\u0669\u0660-\u0661\u0662\u0663\u0664\u0665\u0666\u0667-\u0661.
\u0bb5\u0ba3\u0b95\u0bcd\u0b95\u0bae\u0bcd, \u0b8e\u0ba9\u0bcd \u0baa\u0bc6\u0baf\u0bb0\u0bcd \u0b95\u0bbe\u0baf\u0ba4\u0bcd\u0bb0\u0bbf \u0bb0\u0bbe\u0bae\u0ba9\u0bcd. \u0b8e\u0ba9\u0bcd \u0ba4\u0bca\u0bb2\u0bc8\u0baa\u0bc7\u0b9a\u0bbf \u0b8e\u0ba3\u0bcd 98765 43210, \u0b86\u0ba4\u0bbe\u0bb0\u0bcd \u0b8e\u0ba3\u0bcd 1234 5678 9012.
ana esmi Layla, el mobile 0501234567 w el email layla90@example.com"""

# Rules-only (no dependencies). Set use_model=True after `pip install marai[ml]`.
r = Redactor(use_model=False)

print("=== detected ===")
for e in r.detect(SAMPLE):
    d = f" ({e.detail})" if e.detail else ""
    print(f"  {e.type:7}{d:14} {e.source:5} {e.text!r}")

print("\n=== redacted (label) ===")
print(r.redact(SAMPLE, mask="label")[0])

print("\n=== redacted (block) ===")
print(r.redact(SAMPLE, mask="block")[0])

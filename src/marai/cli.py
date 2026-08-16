"""Command-line interface:  marai clean <target>  |  marai detect <target>"""
from __future__ import annotations
import argparse
import os
import sys
from .core import Redactor

_EXTS = (".txt", ".md", ".csv", ".json", ".log")


def _gather(target: str):
    """Yield (name, text). target may be a directory, a file, or literal text."""
    if os.path.isdir(target):
        for root, _, files in os.walk(target):
            for f in sorted(files):
                if f.lower().endswith(_EXTS):
                    fp = os.path.join(root, f)
                    with open(fp, encoding="utf-8", errors="replace") as fh:
                        yield fp, fh.read()
    elif os.path.isfile(target):
        with open(target, encoding="utf-8", errors="replace") as fh:
            yield target, fh.read()
    else:
        yield None, target


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="marai",
        description="Detect & redact PII in multilingual text (Tamil, Arabic, Arabizi, English).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("clean", help="redact PII from text / a file / a folder")
    c.add_argument("target", help="literal text, a file path, or a directory")
    c.add_argument("--mask", default="label",
                   choices=["label", "type_detail", "block", "hash"],
                   help="how to replace PII (default: label)")
    c.add_argument("--model", action="store_true",
                   help="also detect names/addresses with GLiNER (needs marai[ml])")
    c.add_argument("--model-name", default=None,
                   help="local checkpoint dir or HF repo id of a fine-tuned GLiNER model "
                        "(default: marai's stock checkpoint); implies --model")

    d = sub.add_parser("detect", help="list detected PII without redacting")
    d.add_argument("target", help="literal text, a file path, or a directory")
    d.add_argument("--model", action="store_true")
    d.add_argument("--model-name", default=None)

    args = p.parse_args(argv)
    model_name = getattr(args, "model_name", None)
    kwargs = {"model_name": model_name} if model_name else {}
    r = Redactor(use_model=getattr(args, "model", False) or bool(model_name), **kwargs)

    for name, text in _gather(args.target):
        if args.cmd == "clean":
            clean, _ = r.redact(text, mask=args.mask)
            if name:
                print(f"# {name}", file=sys.stderr)
            print(clean)
        else:
            if name:
                print(f"# {name}")
            for e in r.detect(text):
                detail = f" ({e.detail})" if e.detail else ""
                print(f"  {e.type:8}{detail:14} {e.start:>4}:{e.end:<4} {e.source:5} {e.text!r}")


if __name__ == "__main__":
    main()

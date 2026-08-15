"""Fine-tune GLiNER on marai's PERSON/ADDRESS/ORG training data.

Base checkpoint: urchade/gliner_multi-v2.1 (Apache-2.0). Chosen over the
package's current default (urchade/gliner_multi_pii-v1, only fine-tuned on
6 European languages) because v2.1 was trained on translated Pile-NER across
a broader language set, giving better transfer into Tamil/Arabic/Telugu
before our own fine-tune even starts. Both share the same mDeBERTa-v3-base
backbone (subword coverage for ~100 languages).

-----------------------------------------------------------------------------
COLAB SETUP (run this in a Colab notebook, not locally -- your laptop has no
GPU and this will be extremely slow on CPU):

    # 1. Runtime > Change runtime type > T4 GPU
    !git clone https://github.com/<you>/marai.git
    %cd marai
    !pip install -q -e .                          # installs `marai` itself (needed for marai._tokenize)
    !pip install -q datasets gliner accelerate

    # 2. training/data/ is gitignored, so rebuild it inside Colab
    #    (fast -- just streams a few thousand rows from HF, no GPU needed):
    !python training/build_dataset.py

    # 3. train
    !python training/train.py

    # 4. Colab VMs are EPHEMERAL. Before the session ends, persist the
    #    fine-tuned model in training/marai-gliner/final/ -- zip it and
    #    download, copy to a mounted Google Drive, or pass --push-to-hub
    #    (requires `huggingface-cli login` first) so it isn't lost.
-----------------------------------------------------------------------------

Usage:
    python training/train.py --dry-run     # validate span alignment, no GPU/gliner needed
    python training/train.py               # actual fine-tuning (Colab)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Shared with src/marai/model.py's GlinerDetector (passed as GLiNER's
# `words_splitter=` override at inference time) so training and inference
# tokenize identically -- see marai/_tokenize.py for why this exists instead
# of GLiNER's own default splitter (it shatters Tamil/Telugu into
# one-character tokens; verified against the installed gliner package).
from marai._tokenize import tokenize


def convert_record(record: dict):
    """marai's {text, entities:[{start,end,type}]} -> GLiNER's
    {tokenized_text: [...], ner: [[start_tok_idx, end_tok_idx_inclusive, label]]}.

    Returns (gliner_example, n_dropped) -- n_dropped counts entities whose
    char span didn't land cleanly on token boundaries (should be ~0; anything
    non-zero is worth inspecting before training).
    """
    tokens, starts, ends = [], [], []
    for tok, s, e in tokenize(record["text"]):
        tokens.append(tok)
        starts.append(s)
        ends.append(e)

    ner, dropped = [], 0
    for ent in record["entities"]:
        try:
            start_idx = starts.index(ent["start"])
            end_idx = ends.index(ent["end"])
        except ValueError:
            dropped += 1
            continue
        if end_idx < start_idx:
            dropped += 1
            continue
        ner.append([start_idx, end_idx, ent["type"]])

    return {"tokenized_text": tokens, "ner": ner}, dropped


def load_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_gliner_dataset(records: list[dict], label: str):
    out, total_dropped, total_ents = [], 0, 0
    for r in records:
        ex, dropped = convert_record(r)
        total_dropped += dropped
        total_ents += len(r["entities"])
        out.append(ex)
    print(f"  {label}: {len(out)} examples, {total_ents - total_dropped}/{total_ents} entities aligned "
          f"({total_dropped} dropped for misaligned offsets)")
    return out


def print_samples(records: list[dict], gliner_examples: list[dict], n=2):
    print("\n=== sample conversions (verify both columns show the same span) ===")
    seen = set()
    for r, ex in zip(records, gliner_examples):
        if r["lang"] in seen or not ex["ner"]:
            continue
        seen.add(r["lang"])
        print(f"\n  [{r['lang']}] {r['text']!r}")
        for start_idx, end_idx, label in ex["ner"]:
            tok_text = " ".join(ex["tokenized_text"][start_idx:end_idx + 1])
            print(f"      {label:8s} tokens[{start_idx}:{end_idx}] -> {tok_text!r}")
        if len(seen) >= n:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-file", default="training/data/train.jsonl")
    ap.add_argument("--val-file", default="training/data/val.jsonl")
    ap.add_argument("--base-model", default="urchade/gliner_multi-v2.1")
    ap.add_argument("--output-dir", default="training/marai-gliner")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-6, help="encoder learning rate")
    ap.add_argument("--others-lr", type=float, default=1e-5, help="task-head learning rate")
    ap.add_argument("--push-to-hub", default=None, help="HF repo id to push the final model to (requires prior `huggingface-cli login`)")
    ap.add_argument("--dry-run", action="store_true", help="validate data conversion only, no gliner/torch/GPU needed")
    args = ap.parse_args()

    print("Loading + converting data to GLiNER's token-span format...")
    train_records = load_jsonl(Path(args.train_file))
    val_records = load_jsonl(Path(args.val_file))
    train_data = build_gliner_dataset(train_records, "train")
    val_data = build_gliner_dataset(val_records, "val")
    print_samples(train_records, train_data)

    if args.dry_run:
        print("\n--dry-run: stopping before model load/training.")
        return

    import torch
    from gliner import GLiNER

    if not torch.cuda.is_available():
        print("\n*** WARNING: no CUDA GPU detected. Fine-tuning a ~209M param model on CPU ***")
        print("*** will be extremely slow. Run this in a Colab GPU runtime instead. ***\n")

    print(f"\nLoading base model {args.base_model} ...")
    model = GLiNER.from_pretrained(args.base_model)

    trainer = model.train_model(
        train_dataset=train_data,
        eval_dataset=val_data,
        output_dir=args.output_dir,
        learning_rate=args.lr,
        weight_decay=0.01,
        others_lr=args.others_lr,
        others_weight_decay=0.01,
        lr_scheduler_type="linear",
        warmup_ratio=0.1,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        focal_loss_alpha=0.75,
        focal_loss_gamma=2,
        num_train_epochs=args.epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        dataloader_num_workers=0,
        use_cpu=not torch.cuda.is_available(),
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    final_dir = str(Path(args.output_dir) / "final")
    trainer.save_model(final_dir)
    print(f"\nFine-tuned model saved to {final_dir}")
    print("Remember: Colab VMs are ephemeral -- download/persist this before the session ends.")

    if args.push_to_hub:
        print(f"Pushing to hf.co/{args.push_to_hub} ...")
        trainer.model.push_to_hub(args.push_to_hub)
        print("Done. Point Redactor(model_name=...) at that repo id.")


if __name__ == "__main__":
    main()

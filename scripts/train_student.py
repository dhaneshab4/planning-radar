"""Fine-tune the student on the teacher's labels, then measure what it cost.

The comparison this produces is the point of the whole extraction pipeline:
the teacher is accurate and unaffordable, the student is fast, and the table
says exactly how much accuracy the speed bought.

Evaluation is on the 500 uniformly-random held-out descriptions, never on the
keyword-boosted training examples. The boosted set over-represents solar farms
and telecoms masts by design; scoring on it would report accuracy for a corpus
that does not exist.

The teacher's labels are treated as the target, not as truth. The student is
measured on agreement with the teacher, which is the honest framing — nobody
hand-labelled 500 planning applications, and a student that perfectly
reproduces a teacher's mistakes scores 100%. Where the teacher was checked by
hand (14 of 14 categories correct on a read-through) that is stated, not
assumed.

    python scripts/train_student.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from radar.extract.student import (  # noqa: E402
    BOOLEAN_FIELDS,
    CATEGORIES,
    ENCODER,
    MAX_TOKENS,
    MultiTaskExtractor,
    Student,
    class_weights,
    device,
    extract_numbers,
)

log = logging.getLogger("train_student")

LABELS = ROOT / "data" / "labels"
ARTIFACT = ROOT / "data" / "models" / "student"

EPOCHS = 4
BATCH = 32
LR = 3e-5
SEED = 20260814


class Rows(Dataset):
    def __init__(self, records, tokenizer):
        self.records = records
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        enc = self.tokenizer(
            r["text"],
            truncation=True,
            max_length=MAX_TOKENS,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["category"] = torch.tensor(CATEGORIES.index(r["category"]))
        for f in BOOLEAN_FIELDS:
            item[f] = torch.tensor(int(bool(r[f])))
        return item


def load_split(split: str) -> list[dict]:
    """Join teacher labels back to their source text by OBJECTID."""
    sample = json.loads((LABELS / "sample.json").read_text())
    texts = {int(o): t for o, t in sample[split]}
    path = LABELS / f"teacher_{split}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} missing — run scripts/run_teacher.py first")

    rows = []
    with path.open() as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # truncated final line from an interrupted run
            text = texts.get(rec["OBJECTID"])
            if text and rec.get("category") in CATEGORIES:
                rows.append({"text": text, **rec})
    log.info("%s: %d labelled rows", split, len(rows))
    return rows


def train(rows, tokenizer) -> MultiTaskExtractor:
    torch.manual_seed(SEED)
    dev = device()
    model = MultiTaskExtractor().to(dev)
    loader = DataLoader(Rows(rows, tokenizer), batch_size=BATCH, shuffle=True)

    cat_idx = np.array([CATEGORIES.index(r["category"]) for r in rows])
    cat_loss = nn.CrossEntropyLoss(weight=class_weights(cat_idx, len(CATEGORIES)).to(dev))
    bool_losses = {
        f: nn.CrossEntropyLoss(
            weight=class_weights(np.array([int(bool(r[f])) for r in rows]), 2).to(dev)
        )
        for f in BOOLEAN_FIELDS
    }

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
    model.train()
    started = time.time()
    for epoch in range(EPOCHS):
        total = 0.0
        for batch in loader:
            batch = {k: v.to(dev) for k, v in batch.items()}
            out = model(batch["input_ids"], batch["attention_mask"])
            # Equal weighting across tasks: the boolean heads are far easier
            # than the 11-way category, so down-weighting them would leave the
            # category head fighting three nearly-solved objectives.
            loss = cat_loss(out["category"], batch["category"])
            for f in BOOLEAN_FIELDS:
                loss = loss + bool_losses[f](out[f], batch[f])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss)
        log.info(
            "epoch %d/%d  loss %.4f  (%.0fs elapsed)",
            epoch + 1,
            EPOCHS,
            total / len(loader),
            time.time() - started,
        )
    return model


def evaluate(student: Student, rows: list[dict]) -> dict:
    from sklearn.metrics import classification_report, f1_score

    texts = [r["text"] for r in rows]
    t0 = time.time()
    preds = student.predict(texts)
    elapsed = time.time() - t0

    y_true = [r["category"] for r in rows]
    y_pred = [p.category for p in preds]
    report = {
        "n": len(rows),
        "seconds_per_doc": elapsed / max(len(rows), 1),
        "category_accuracy": float(np.mean([a == b for a, b in zip(y_true, y_pred, strict=True)])),
        "category_macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    for f in BOOLEAN_FIELDS:
        t = [bool(r[f]) for r in rows]
        p = [getattr(x, f) for x in preds]
        report[f"{f}_accuracy"] = float(np.mean([a == b for a, b in zip(t, p, strict=True)]))
        report[f"{f}_f1"] = f1_score(t, p, zero_division=0)

    # The rule extractor, scored against the teacher on the same rows.
    for field, index in (("storeys", 0), ("dwelling_units", 1)):
        rule = [extract_numbers(r["text"])[index] for r in rows]
        teach = [r.get(field) for r in rows]
        agree = sum(a == b for a, b in zip(rule, teach, strict=True))
        both = [(a, b) for a, b in zip(rule, teach, strict=True) if a is not None or b is not None]
        report[f"{field}_exact_agreement"] = agree / len(rows)
        report[f"{field}_mentioned_by_either"] = len(both)

    print("\n--- category detail (student vs teacher, held-out random 500) ---")
    print(classification_report(y_true, y_pred, zero_division=0))
    return report


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ENCODER)
    train_rows, test_rows = load_split("train"), load_split("test")

    model = train(train_rows, tokenizer)
    student = Student(model, tokenizer)
    student.save(ARTIFACT)

    report = evaluate(student, test_rows)
    print("\n" + "=" * 62)
    for k, v in report.items():
        print(f"  {k:<34} {v:.4f}" if isinstance(v, float) else f"  {k:<34} {v}")

    per_doc = report["seconds_per_doc"]
    print("\n--- distillation economics ---")
    print(f"  teacher  3.60 s/doc  ->  {3.60 * 501_895 / 86400:6.1f} days for the corpus")
    print(f"  student {per_doc:5.3f} s/doc  ->  {per_doc * 501_895 / 3600:6.2f} hours")
    print(f"  speed-up {3.60 / per_doc:,.0f}x")
    (ROOT / "data" / "models" / "student_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

"""Run the teacher over the sampled descriptions. Resumable; safe to re-run."""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from radar.extract.teacher import label_corpus  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    sample = json.loads((ROOT / "data" / "labels" / "sample.json").read_text())
    for split in ("test", "train"):
        items = [(int(o), t) for o, t in sample[split]]
        logging.info("=== %s: %d items ===", split, len(items))
        label_corpus(items, ROOT / "data" / "labels" / f"teacher_{split}.jsonl")

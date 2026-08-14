"""The teacher: a local LLM that labels a sample of descriptions.

Measured on this machine (M1 Pro, ollama, constrained JSON decoding):

    llama3.2:3b   2.25 s/doc    llama3.1:8b   3.70 s/doc

Concurrency does not help. At 4 and 8 workers throughput was flat or slightly
worse, because ollama serialises requests and a single generation already
saturates the GPU. So the full corpus would take 13 days with the 3B and 24
with the 8B, and that is the entire argument for distillation: the teacher
labels a few thousand examples, a small student learns the mapping, and the
student runs over all 501,895.

Runs are checkpointed to JSONL after every record. A three-hour labelling job
that has to restart from zero because of one timeout is a job that never
finishes, and resuming also means the sample can be extended later without
re-paying for the labels already bought.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import httpx
from pydantic import ValidationError

from radar.extract.schema import CATEGORY_GUIDE, Extraction, json_schema

log = logging.getLogger("radar.teacher")

OLLAMA = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "llama3.1:8b"

#: Descriptions run to 11,193 characters at the extreme but the median is 147.
#: Truncating the long tail costs almost nothing and stops a handful of
#: outliers dominating the runtime.
MAX_CHARS = 1200

_GUIDE = "\n".join(f"- {c.value}: {desc}" for c, desc in CATEGORY_GUIDE.items())

SYSTEM_PROMPT = f"""\
You read planning application descriptions from Irish local authorities and \
extract structured facts.

Choose exactly one category for the PRIMARY development — what is principally \
being built or done:
{_GUIDE}

Rules:
- Demolition, retention and protected-structure status are recorded separately. \
A new apartment block that demolishes an existing house is apartments_multi_unit \
with involves_demolition true, NOT a demolition.
- "Retention" means permission is sought for something already built.
- Record storeys and dwelling units ONLY if the text states them. If the text \
does not say, return null. Never estimate.
- Descriptions are often clipped mid-sentence. Extract what is present and \
return null for the rest.\
"""


class Teacher:
    """Labels descriptions one at a time, validating every response."""

    def __init__(self, model: str = DEFAULT_MODEL, client: httpx.Client | None = None):
        self.model = model
        self._own = client is None
        self.client = client or httpx.Client(timeout=300)
        self.schema = json_schema()
        self.failures = 0

    def close(self):
        if self._own:
            self.client.close()

    def label(self, text: str, retries: int = 2) -> Extraction | None:
        """Label one description, or None if the model will not produce valid output.

        Constrained decoding makes malformed JSON rare but not impossible, and
        the Pydantic bounds (storeys <= 60) still reject nonsense that parses.
        A None here is dropped from the training set rather than guessed at — a
        wrong label is worse than a missing one when the student learns from
        only a few thousand.
        """
        payload = {
            "model": self.model,
            "stream": False,
            "format": self.schema,
            # Temperature 0: this is extraction, not writing. It also makes the
            # labelled set reproducible, which matters when the student's
            # accuracy is being compared across runs.
            "options": {"temperature": 0, "num_predict": 200},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text[:MAX_CHARS]},
            ],
        }
        for attempt in range(retries + 1):
            try:
                r = self.client.post(OLLAMA, json=payload)
                r.raise_for_status()
                return Extraction.model_validate_json(r.json()["message"]["content"])
            except (ValidationError, json.JSONDecodeError, KeyError) as exc:
                if attempt == retries:
                    log.warning("invalid extraction after %d tries: %s", retries + 1, exc)
                    self.failures += 1
                    return None
            except httpx.HTTPError as exc:
                if attempt == retries:
                    log.warning("ollama unreachable: %s", exc)
                    self.failures += 1
                    return None
                time.sleep(2**attempt)
        return None


def label_corpus(
    items: list[tuple[int, str]],
    out: Path,
    model: str = DEFAULT_MODEL,
    log_every: int = 25,
) -> Path:
    """Label `(object_id, description)` pairs into a resumable JSONL file."""
    out.parent.mkdir(parents=True, exist_ok=True)

    done: set[int] = set()
    if out.exists():
        with out.open() as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["OBJECTID"])
                except (json.JSONDecodeError, KeyError):
                    continue  # a half-written final line from a killed run
        log.info("resuming: %d already labelled", len(done))

    todo = [(oid, text) for oid, text in items if oid not in done]
    teacher = Teacher(model)
    started = time.time()
    try:
        with out.open("a") as fh:
            for i, (oid, text) in enumerate(todo, 1):
                extraction = teacher.label(text)
                if extraction is not None:
                    fh.write(
                        json.dumps(
                            {"OBJECTID": oid, "model": model, **extraction.model_dump(mode="json")}
                        )
                        + "\n"
                    )
                    fh.flush()  # survive a kill; the checkpoint is the point
                if i % log_every == 0:
                    rate = (time.time() - started) / i
                    left = (len(todo) - i) * rate / 60
                    log.info(
                        "%d/%d labelled (%.2fs/doc, ~%.0f min left, %d invalid)",
                        i,
                        len(todo),
                        rate,
                        left,
                        teacher.failures,
                    )
    finally:
        teacher.close()
    log.info("wrote %s (%d new, %d invalid)", out, len(todo) - teacher.failures, teacher.failures)
    return out

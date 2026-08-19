"""The student: a small encoder that replaces the teacher at 500x the speed.

The teacher costs 3.6 s/doc, so labelling all 501,895 applications would take 24
days of continuous local inference. The student exists to make that a few
minutes, and the entire question is how much accuracy that costs — which is why
`evaluate.py` reports both numbers side by side rather than just the accuracy.

Two decisions shape this module.

**The model handles semantics; rules handle numbers.** Storeys and dwelling
counts are extracted by regex, not by the network. With ~2,700 training
examples a neural net has no chance of learning reliable integer extraction,
while "4 storey" and "12 no. apartments" are highly regular strings that a
pattern matches exactly. Both approaches are scored against the teacher so the
split is justified by measurement rather than assertion.

**Multi-task, one encoder.** Category, demolition, retention and protected
structure are four questions about one sentence, and they share almost all of
their features. Four separate models would cost four forward passes for no gain.

The encoder is MiniLM (22M parameters) rather than anything larger, because the
whole point is a model that runs over half a million documents on a laptop.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

# Re-exported so every existing `from radar.extract.student import ...` keeps
# working. The definitions moved to rules.py because they are plain regex and
# had no business sitting behind a torch import — see that module's docstring.
from radar.extract.rules import (  # noqa: F401
    BOOLEAN_FIELDS,
    CATEGORIES,
    ENCODER,
    MAX_TOKENS,
    extract_numbers,
)

log = logging.getLogger("radar.student")


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------- rule extractor
#: Written as words-or-digits because councils write "two storey" as often as
#: "2 storey", and "2no." / "2 no." / "2 No." all appear for unit counts.
@dataclass
class StudentPrediction:
    category: str
    category_confidence: float
    involves_demolition: bool
    is_retention: bool
    protected_structure: bool
    storeys: int | None
    dwelling_units: int | None


class MultiTaskExtractor(nn.Module):
    """One shared encoder, four classification heads.

    Mean pooling over token states rather than the CLS token: MiniLM is trained
    as a sentence-embedding model with mean pooling, so CLS carries much less
    signal than the pretraining setup would suggest.
    """

    def __init__(self, encoder_name: str = ENCODER, dropout: float = 0.1):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.category_head = nn.Linear(hidden, len(CATEGORIES))
        # One 2-class head per boolean rather than a single multi-label output,
        # so each keeps its own decision threshold and calibration.
        self.boolean_heads = nn.ModuleDict({name: nn.Linear(hidden, 2) for name in BOOLEAN_FIELDS})

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        pooled = self.dropout(pooled)
        return {
            "category": self.category_head(pooled),
            **{name: head(pooled) for name, head in self.boolean_heads.items()},
        }


class Student:
    """Trained model plus tokeniser, with batch inference over the corpus."""

    def __init__(self, model: MultiTaskExtractor, tokenizer, dev: torch.device | None = None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = dev or device()
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, texts: list[str], batch_size: int = 64) -> list[StudentPrediction]:
        results: list[StudentPrediction] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            batch = self.tokenizer(
                chunk, truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt"
            ).to(self.device)
            out = self.model(batch["input_ids"], batch["attention_mask"])
            cat_probs = torch.softmax(out["category"], dim=-1).cpu().numpy()
            bools = {n: out[n].argmax(-1).cpu().numpy() for n in BOOLEAN_FIELDS}
            for i, text in enumerate(chunk):
                storeys, units = extract_numbers(text)
                results.append(
                    StudentPrediction(
                        category=CATEGORIES[int(cat_probs[i].argmax())],
                        category_confidence=float(cat_probs[i].max()),
                        involves_demolition=bool(bools["involves_demolition"][i]),
                        is_retention=bool(bools["is_retention"][i]),
                        protected_structure=bool(bools["protected_structure"][i]),
                        storeys=storeys,
                        dwelling_units=units,
                    )
                )
        return results

    def save(self, path):
        from pathlib import Path

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path / "student.pt")
        self.tokenizer.save_pretrained(path)
        log.info("saved student to %s", path)

    @classmethod
    def load(cls, path) -> Student:
        from pathlib import Path

        from transformers import AutoTokenizer

        path = Path(path)
        model = MultiTaskExtractor()
        model.load_state_dict(torch.load(path / "student.pt", map_location="cpu"))
        return cls(model, AutoTokenizer.from_pretrained(path))


#: Tempering exponent on the inverse-frequency class weights. 1.0 is full
#: inverse frequency, 0.0 is unweighted.
#:
#: Measured, not guessed. At 1.0 the model overcorrected badly: category
#: accuracy 68.6%, with `extension_alteration` — 47% of the real distribution —
#: scoring 0.93 precision but only 0.61 recall, while `industrial_logistics`
#: reached 0.08 precision at 1.00 recall. Full inverse frequency upweights a
#: class with 71 examples about fifteen times against one with 1,040, and the
#: model duly guessed rare classes at every opportunity.
#:
#: The square root keeps the correction that stops the majority class
#: swallowing everything, without inverting the problem.
WEIGHT_TEMPERING = 0.5


def class_weights(
    labels: np.ndarray, n_classes: int, tempering: float = WEIGHT_TEMPERING
) -> torch.Tensor:
    """Tempered inverse-frequency weights.

    The category distribution is extremely skewed — extensions and dwellings
    dominate, telecoms is a rounding error — and an unweighted loss produces a
    model that predicts "extension_alteration" for everything and scores well
    on accuracy while being useless on the classes anyone had to boost the
    sample to obtain. Full inverse frequency fixes that and creates the mirror
    failure; `tempering` sits between the two.

    Weights are normalised to mean 1 so that changing the exponent does not
    also change the effective learning rate, which would confound any
    comparison between settings.
    """
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    raw = np.where(counts > 0, len(labels) / (n_classes * np.maximum(counts, 1)), 0.0)
    weights = np.where(counts > 0, raw**tempering, 0.0)
    present = weights[counts > 0]
    if present.size:
        weights = weights / present.mean()
    return torch.tensor(weights, dtype=torch.float32)

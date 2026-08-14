"""Metrics for a probability that gets shown to the public.

Accuracy is close to meaningless here. Refusals are 10-13% of decisions, so a
model that answers "granted" every single time scores 88% accurate and is worth
nothing. Worse, it would be *right* about almost every application a user asks
about, which makes the failure invisible until it matters.

What matters instead:

* **PR-AUC** over ROC-AUC, because the positive class is rare and ROC-AUC is
  flattered by the large easy negative class.
* **Calibration.** This is the one that decides whether the number can be
  published at all. If the system says "68% chance of refusal", then across all
  the applications it says 68% about, roughly 68% must actually be refused.
  A model can rank perfectly (AUC 0.9) and still be systematically overconfident,
  and ranking is not what gets displayed — a number is.

Expected Calibration Error is reported with equal-frequency bins rather than
equal-width. With equal-width bins on a base rate this low, almost every
prediction lands in the first two bins and the remaining eight are empty or
near-empty, so the average across bins is dominated by noise from a handful of
points.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


@dataclass
class Report:
    """Everything needed to judge whether a probability is publishable."""

    name: str
    n: int
    base_rate: float
    roc_auc: float
    pr_auc: float
    brier: float
    ece: float
    mce: float
    lift_at_10: float
    """Refusal rate among the 10% of applications ranked most at risk, divided
    by the base rate. The plainest statement of whether the model is useful:
    2.0 means the flagged tenth contains twice as many refusals as chance."""

    def row(self) -> str:
        return (
            f"{self.name:<26}{self.n:>8,}{self.base_rate:>9.3f}{self.roc_auc:>9.3f}"
            f"{self.pr_auc:>9.3f}{self.brier:>9.4f}{self.ece:>8.4f}{self.lift_at_10:>8.2f}"
        )

    @staticmethod
    def header() -> str:
        return (
            f"{'model':<26}{'n':>8}{'base':>9}{'ROC-AUC':>9}{'PR-AUC':>9}"
            f"{'Brier':>9}{'ECE':>8}{'lift@10':>8}"
        )


def expected_calibration_error(
    y: np.ndarray, p: np.ndarray, bins: int = 15
) -> tuple[float, float, list[tuple[float, float, int]]]:
    """ECE, max calibration error, and the reliability curve.

    Equal-frequency binning: each bin holds the same number of predictions, so
    a bin's gap is estimated from a usable sample rather than from the three
    points that happened to fall in a high-probability slice.
    """
    order = np.argsort(p)
    y, p = y[order], p[order]
    chunks = np.array_split(np.arange(len(p)), bins)

    ece, mce, curve = 0.0, 0.0, []
    for idx in chunks:
        if len(idx) == 0:
            continue
        confidence, observed = float(p[idx].mean()), float(y[idx].mean())
        gap = abs(confidence - observed)
        ece += gap * len(idx) / len(p)
        mce = max(mce, gap)
        curve.append((confidence, observed, len(idx)))
    return ece, mce, curve


def lift_at_k(y: np.ndarray, p: np.ndarray, k: float = 0.10) -> float:
    """How concentrated real refusals are in the top-k riskiest predictions."""
    n = max(1, int(len(p) * k))
    top = np.argsort(p)[::-1][:n]
    base = y.mean()
    return float(y[top].mean() / base) if base > 0 else float("nan")


def evaluate(name: str, y: np.ndarray, p: np.ndarray) -> Report:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype=int)
    ece, mce, _ = expected_calibration_error(y, p)
    # A constant-prediction baseline has no ranking, so AUC is undefined rather
    # than 0.5; reporting it as 0.5 would imply a coin flip was measured.
    single_valued = len(np.unique(p)) == 1
    return Report(
        name=name,
        n=len(y),
        base_rate=float(y.mean()),
        roc_auc=float("nan") if single_valued else roc_auc_score(y, p),
        pr_auc=float("nan") if single_valued else average_precision_score(y, p),
        brier=brier_score_loss(y, p),
        ece=ece,
        mce=mce,
        lift_at_10=float("nan") if single_valued else lift_at_k(y, p),
    )


def reliability_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> str:
    """The calibration curve as text: predicted vs actually observed."""
    _, _, curve = expected_calibration_error(np.asarray(y), np.asarray(p), bins)
    lines = [f"{'predicted':>10}{'observed':>10}{'n':>9}{'gap':>9}"]
    for confidence, observed, n in curve:
        lines.append(f"{confidence:>10.3f}{observed:>10.3f}{n:>9,}{observed - confidence:>+9.3f}")
    return "\n".join(lines)

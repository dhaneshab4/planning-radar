"""Scoring one live application, including deciding not to.

This is where a number gets attached to a real person's neighbour's extension,
so the interesting behaviour is the abstention rather than the prediction.

The model was fitted on applications up to 2023 and calibrated on 2024. It has
no useful opinion about an authority it never saw, a description too short to
read, or an application whose calibrated probability lands beyond the range
isotonic regression actually observed. In each of those cases the honest output
is "I don't know", not a plausible-looking percentage. `IsotonicRegression` with
`out_of_bounds="clip"` will happily return a confident value for inputs outside
its fitted range, which makes silent extrapolation the default unless something
checks for it.

The reported figure is always paired with the relevant base rate. "23%" means
little on its own; "23%, against 10% for this council" is a statement a person
can act on, and it degrades gracefully — if the model is somewhat wrong, the
comparison is still directionally useful.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from radar.model import Application

log = logging.getLogger("radar.risk")

MODEL_PATH = Path(__file__).resolve().parents[3] / "data" / "models" / "refusal_risk.pkl"

#: Below this many characters there is no development description to read —
#: just a fragment like "Dwellinghouse" — and the text model contributes noise.
MIN_DESCRIPTION_CHARS = 20


@dataclass
class RiskAssessment:
    """What the model is willing to say about one application."""

    probability: float | None
    """Calibrated probability of refusal, or None when abstaining."""

    authority_rate: float
    """This authority's historical refusal rate — the comparison that gives the
    probability meaning."""

    corpus_rate: float

    drivers: list[tuple[str, float]] = field(default_factory=list)
    """Phrases in this description pushing the estimate up or down, largest
    absolute contribution first."""

    abstained: bool = False
    reason: str | None = None

    @property
    def relative(self) -> float | None:
        """How many times the authority's own base rate this is."""
        if self.probability is None or self.authority_rate <= 0:
            return None
        return self.probability / self.authority_rate

    def summary(self) -> str:
        """A sentence safe to show a member of the public."""
        if self.abstained:
            return f"No estimate: {self.reason}"
        pct, base = 100 * self.probability, 100 * self.authority_rate
        if self.relative >= 1.5:
            shape = "higher than usual"
        elif self.relative <= 0.67:
            shape = "lower than usual"
        else:
            shape = "about average"
        return (
            f"Roughly {pct:.0f}% chance of refusal — {shape} for this authority, "
            f"which refuses {base:.0f}% of applications."
        )


class RiskModel:
    """Loads the trained artefacts and scores applications."""

    def __init__(self, path: Path = MODEL_PATH):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found — run `python -m radar.risk.train` first")
        with path.open("rb") as fh:
            a = pickle.load(fh)
        self.tfidf = a["tfidf"]
        self.model = a["model"]
        self.calibrator = a["calibrator"]
        self.scaler = a["scaler"]
        self.authority = a["authority"]
        self.feature_names = a["feature_names"]
        self.type_columns = [n for n in self.feature_names if n.startswith("type_")]
        self._coefs = self.model.coef_[0]
        self._n_structured = len(self.feature_names) - len(self.type_columns)
        self._vocab = self.tfidf.get_feature_names_out()
        # The range isotonic actually saw. Anything outside it is extrapolation
        # dressed up as a calibrated number.
        self._cal_lo = float(np.min(self.calibrator.X_thresholds_))
        self._cal_hi = float(np.max(self.calibrator.X_thresholds_))

    # ------------------------------------------------------------------ score
    def assess(self, app: Application) -> RiskAssessment:
        corpus_rate = self.authority.prior
        known_authority = app.source in self.authority.rates
        auth_rate = self.authority.transform(_series([app.source]))[0]

        def abstain(reason: str) -> RiskAssessment:
            return RiskAssessment(None, auth_rate, corpus_rate, abstained=True, reason=reason)

        if not known_authority:
            return abstain(
                f"{app.source} is not in the training data, so there is no "
                "history to compare this against"
            )
        description = (app.description or "").strip()
        if len(description) < MIN_DESCRIPTION_CHARS:
            return abstain("the published description is too short to assess")

        X = self._features(app, auth_rate)
        raw = float(self.model.predict_proba(X)[0, 1])
        if not (self._cal_lo <= raw <= self._cal_hi):
            return abstain(
                "this application is unlike anything in the calibration data, "
                "so any percentage would be extrapolation"
            )

        probability = float(self.calibrator.predict([raw])[0])
        return RiskAssessment(
            probability=probability,
            authority_rate=float(auth_rate),
            corpus_rate=float(corpus_rate),
            drivers=self._drivers(description),
        )

    # --------------------------------------------------------------- internals
    def _features(self, app: Application, auth_rate: float):
        from scipy.sparse import csr_matrix, hstack

        description = app.description or ""
        # `or 0` does not guard this: float('nan') is truthy, so a NaN passed
        # straight through into the feature vector and sklearn raised
        # "Input X contains NaN" from deep inside predict_proba. None was fine
        # and NaN crashed, which is the difference between a JSON source and a
        # pandas one — so scoring the corpus in bulk failed while scoring the
        # same application from the API worked. _num maps both to 0.
        units = int(_num(app.residential_units))
        area = _num(app.raw.get("AreaofSite"))
        floor = _num(app.raw.get("FloorArea"))
        one_off = str(app.raw.get("OneOffHouse") or "").upper().startswith("Y")
        month = app.received.month if app.received else 0

        structured = {
            "authority_refusal_rate": auth_rate,
            "log_area": np.log1p(max(area, 0.0)),
            "log_floor": np.log1p(max(floor, 0.0)),
            "units": min(units, 5000),
            "has_units": int(units > 0),
            "one_off": int(one_off),
            "log_desc_len": np.log1p(len(description)),
            "desc_words": min(len(description.split()), 2000),
            "month": month,
            "has_coords": int(app.has_coordinates),
        }
        type_key = f"type_{_normalise_type(app.application_type)}"
        types = [1.0 if c == type_key else 0.0 for c in self.type_columns]

        X = np.array([[*structured.values(), *types]], dtype=float)
        X = self.scaler.transform(X)
        return hstack([csr_matrix(X), self.tfidf.transform([description])]).tocsr()

    def _drivers(self, description: str, k: int = 6) -> list[tuple[str, float]]:
        """Which phrases in *this* description moved the estimate.

        Contribution is coefficient times the term's TF-IDF weight, so a strong
        coefficient on a term that barely appears does not get credit for a
        prediction it did not drive.
        """
        vec = self.tfidf.transform([description]).tocoo()
        contributions = [
            (str(self._vocab[j]), float(v * self._coefs[self._n_structured + j]))
            for j, v in zip(vec.col, vec.data, strict=True)
        ]
        contributions.sort(key=lambda kv: abs(kv[1]), reverse=True)
        return contributions[:k]


def _normalise_type(value: str | None) -> str:
    from radar.risk.dataset import normalise_type

    return normalise_type(value)


def _series(values):
    import pandas as pd

    return pd.Series(values)


def _num(value) -> float:
    try:
        f = float(value)
        return 0.0 if np.isnan(f) else f
    except (TypeError, ValueError):
        return 0.0

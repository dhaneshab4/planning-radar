"""Building a training set that does not lie about how good the model is.

Three decisions here matter more than anything in the model itself.

**The split is temporal, not random.** Planning is a policy environment: the
2021 apartment guidelines, changing wastewater standards and rotating council
staff all shift what gets refused. A random split lets the model train on 2025
applications and be tested on 2019 ones, learning the future to predict the
past. Reported accuracy would be real and also useless, because in production
the model only ever sees applications newer than everything it trained on. So:
train on receipts up to 2023, calibrate on 2024, test on 2025.

**2026 is excluded entirely.** Only 46.7% of 2026 receipts have a decision yet,
against 73-81% for every year from 2015 to 2025. Testing on the 2026 records
that *do* have decisions would select for applications decided quickly, and
quickly-decided applications are not a random sample of applications.

**Authority target encoding is fit on training rows only.** "What share of this
council's applications get refused" is the single strongest feature available,
and computing it over the full dataset would fold test-set outcomes into a
training feature. That kind of leakage produces a model that looks excellent
until the day it meets an application it has not already seen the answer to.

The refusal rate is stable at 10-13% across the decade, so a temporal split
does not have to contend with a shifting base rate on top of everything else.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from radar.taxonomy import binary_label

log = logging.getLogger("radar.risk")

ROOT = Path(__file__).resolve().parents[3]
CORPUS = ROOT / "data" / "corpus" / "applications.parquet"

TRAIN_MAX_YEAR = 2023
VALID_YEAR = 2024
TEST_YEAR = 2025

#: Held out of everything: too few decisions in yet to test on honestly.
EXCLUDED_YEARS = (2026,)

COLUMNS = [
    "OBJECTID",
    "PlanningAuthority",
    "ApplicationNumber",
    "ApplicationType",
    "DevelopmentDescription",
    "ReceivedDate",
    "Decision",
    "NumResidentialUnits",
    "AreaofSite",
    "FloorArea",
    "OneOffHouse",
    "latitude",
    "longitude",
]


@dataclass
class Split:
    """One temporal slice, with its text kept alongside for embedding."""

    frame: pd.DataFrame
    text: pd.Series
    y: np.ndarray

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def base_rate(self) -> float:
        return float(self.y.mean())


def normalise_type(value: str | None) -> str:
    """Collapse `ApplicationType` variants into a small set.

    The raw column repeats "Permission" three times with different trailing
    padding (95,382 / 16,508 / 3,581 rows). Left alone, one-hot encoding gives
    each padding variant its own coefficient and splits the same signal three
    ways.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    t = re.sub(r"\s+", " ", str(value)).strip().upper()
    if not t:
        return "unknown"
    if "OUTLINE" in t:
        return "outline"
    if "RETENTION" in t or "RETAIN" in t:
        return "retention"
    if "EXTENSION OF DURATION" in t or "DURATION" in t:
        return "duration"
    if "CONSEQUENT" in t:
        return "consequent"
    if "PERMISSION" in t or t == "PERMISSON":
        return "permission"
    return "other"


def load() -> pd.DataFrame:
    """Load the corpus, keep merit decisions, attach the binary label."""
    df = pd.read_parquet(CORPUS, columns=COLUMNS)

    # The feed repeats 384 application references under two OBJECTIDs each. Of
    # those, 166 span two receipt years, which would put the same application on
    # both sides of a temporal split. At 0.04% of the training set this does not
    # move any metric, but a leak that is known and left in place is not a leak
    # that stays small. Keep the newest row per reference.
    before = len(df)
    df = df.sort_values("OBJECTID").drop_duplicates(
        subset=["PlanningAuthority", "ApplicationNumber"], keep="last"
    )
    if before > len(df):
        log.info("dropped %d duplicate application references", before - len(df))

    df["year"] = pd.to_datetime(df.ReceivedDate, errors="coerce").dt.year
    df["month"] = pd.to_datetime(df.ReceivedDate, errors="coerce").dt.month

    df["label"] = df.Decision.map(binary_label)
    df = df.dropna(subset=["label", "year"])
    df = df[~df.year.isin(EXCLUDED_YEARS)]
    df["label"] = df.label.astype(int)

    df["app_type"] = df.ApplicationType.map(normalise_type)
    df["authority"] = df.PlanningAuthority.astype(str).str.strip()
    df["desc"] = df.DevelopmentDescription.fillna("").astype(str)
    df["desc_len"] = df.desc.str.len()
    df["desc_words"] = df.desc.str.split().str.len()

    log.info("loaded %d labelled applications (%.2f%% refused)", len(df), 100 * df.label.mean())
    return df


def split(df: pd.DataFrame) -> tuple[Split, Split, Split]:
    """Train / calibrate / test, by year of receipt."""

    def make(mask) -> Split:
        f = df[mask].copy()
        return Split(frame=f, text=f.desc, y=f.label.to_numpy())

    train = make(df.year <= TRAIN_MAX_YEAR)
    valid = make(df.year == VALID_YEAR)
    test = make(df.year == TEST_YEAR)

    # A silent empty split turns every downstream metric into nan.
    for name, s in (("train", train), ("valid", valid), ("test", test)):
        if len(s) == 0:
            raise ValueError(f"{name} split is empty — check the year boundaries")
        log.info(
            "%-6s %7d rows  %.2f%% refused  (%s)",
            name,
            len(s),
            100 * s.base_rate,
            f"<= {TRAIN_MAX_YEAR}"
            if name == "train"
            else str(VALID_YEAR if name == "valid" else TEST_YEAR),
        )
    return train, valid, test


class AuthorityRate:
    """Historical refusal rate per authority, smoothed, fit on training rows only.

    Small authorities with a handful of applications would otherwise get a rate
    of 0.0 or 1.0 from a couple of cases. Smoothing pulls them toward the global
    rate in proportion to how little evidence they have.
    """

    def __init__(self, smoothing: float = 50.0):
        self.smoothing = smoothing
        self.rates: dict[str, float] = {}
        self.prior = 0.0

    def fit(self, authorities: pd.Series, y: np.ndarray) -> AuthorityRate:
        self.prior = float(y.mean())
        stats = pd.DataFrame({"a": authorities.to_numpy(), "y": y}).groupby("a")["y"]
        counts, means = stats.count(), stats.mean()
        smoothed = (means * counts + self.prior * self.smoothing) / (counts + self.smoothing)
        self.rates = smoothed.to_dict()
        return self

    def transform(self, authorities: pd.Series) -> np.ndarray:
        # An authority absent from training gets the global prior, which is the
        # honest answer: nothing is known about it yet.
        return authorities.map(self.rates).fillna(self.prior).to_numpy()


def structured_features(
    s: Split, authority_rate: AuthorityRate, type_columns: list[str] | None = None
) -> tuple[np.ndarray, list[str]]:
    """Numeric feature block: authority prior, application type, size, timing."""
    f = s.frame
    types = pd.get_dummies(f.app_type, prefix="type")
    if type_columns is not None:
        types = types.reindex(columns=type_columns, fill_value=0)
    else:
        type_columns = list(types.columns)

    blocks = {
        "authority_refusal_rate": authority_rate.transform(f.authority),
        # log1p because site areas span square metres to hundreds of hectares
        # and the raw value would let a single quarry dominate the scale.
        "log_area": np.log1p(f.AreaofSite.fillna(0).clip(lower=0)),
        "log_floor": np.log1p(f.FloorArea.fillna(0).clip(lower=0)),
        "units": f.NumResidentialUnits.fillna(0).clip(0, 5000),
        "has_units": f.NumResidentialUnits.fillna(0).gt(0).astype(int),
        "one_off": f.OneOffHouse.astype(str).str.upper().str.startswith("Y").astype(int),
        "log_desc_len": np.log1p(f.desc_len),
        "desc_words": f.desc_words.fillna(0).clip(0, 2000),
        "month": f.month.fillna(0),
        "has_coords": f.latitude.notna().astype(int),
    }
    names = list(blocks) + type_columns
    X = np.column_stack(
        [np.asarray(v, dtype=float) for v in blocks.values()] + [types.to_numpy(dtype=float)]
    )
    return X, names

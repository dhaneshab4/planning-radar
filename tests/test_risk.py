"""Tests for the risk model's data handling and metrics.

These target the failures that produce *good-looking wrong numbers*, which are
the dangerous kind. A model that crashes gets fixed; a model that reports
ROC-AUC 0.95 because the test labels leaked into a feature gets published.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from radar.risk.dataset import (
    EXCLUDED_YEARS,
    TEST_YEAR,
    TRAIN_MAX_YEAR,
    VALID_YEAR,
    AuthorityRate,
    normalise_type,
)
from radar.risk.metrics import (
    evaluate,
    expected_calibration_error,
    lift_at_k,
)


# ------------------------------------------------------------------ splitting
def test_split_years_do_not_overlap_and_run_forward():
    """Train must end before calibration, which must end before test.

    Reversing these silently trains on the future and reports excellent
    accuracy that production will never reproduce.
    """
    assert TRAIN_MAX_YEAR < VALID_YEAR < TEST_YEAR
    assert TEST_YEAR not in EXCLUDED_YEARS
    assert 2026 in EXCLUDED_YEARS, "2026 is only 46.7% decided; testing on it selects for speed"


# ----------------------------------------------------------- type normalising
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("PERMISSION", "permission"),
        ("Permission", "permission"),
        ("Permission            ", "permission"),
        ("RETENTION", "retention"),
        ("Permission for Retention", "retention"),
        ("OUTLINE PERMISSION", "outline"),
        ("EXTENSION OF DURATION", "duration"),
        ("PERMISSION CONSEQUENT", "consequent"),
        ("", "unknown"),
        (None, "unknown"),
    ],
)
def test_application_type_variants_collapse(raw, expected):
    assert normalise_type(raw) == expected


def test_padding_variants_are_one_category():
    """The raw column holds "Permission" three times with different padding
    (95,382 / 16,508 / 3,581 rows). Three one-hot columns would split one
    signal three ways."""
    variants = ["Permission", "Permission ", "Permission            "]
    assert len({normalise_type(v) for v in variants}) == 1


def test_retention_beats_permission_when_both_appear():
    # "Permission for Retention" is a retention application, not a permission.
    assert normalise_type("Permission for Retention") == "retention"


# -------------------------------------------------------- authority encoding
def test_authority_rate_is_smoothed_toward_the_prior():
    """A council with two applications must not be handed a rate of 1.0."""
    authorities = pd.Series(["Big"] * 1000 + ["Tiny"] * 2)
    y = np.array([0] * 900 + [1] * 100 + [1, 1])
    ar = AuthorityRate(smoothing=50).fit(authorities, y)
    assert ar.rates["Tiny"] < 0.35, "tiny sample was trusted far too much"
    assert abs(ar.rates["Big"] - 0.1) < 0.02, "large sample should be near its own rate"


def test_unseen_authority_falls_back_to_the_prior():
    """Nothing is known about a council absent from training; say so."""
    ar = AuthorityRate().fit(pd.Series(["A"] * 100), np.array([0] * 90 + [1] * 10))
    out = ar.transform(pd.Series(["Somewhere New"]))
    assert out[0] == pytest.approx(ar.prior)
    assert not np.isnan(out).any()


def test_authority_encoding_cannot_see_test_labels():
    """Regression guard for the leak that would most flatter this model.

    Fitting on train only means a council whose behaviour changes in the test
    period is *not* tracked — the encoder keeps the training-era rate. That is
    the correct, honest behaviour, and this test pins it.
    """
    train_auth = pd.Series(["Council X"] * 100)
    train_y = np.zeros(100, dtype=int)  # never refuses during training
    ar = AuthorityRate().fit(train_auth, train_y)

    test_auth = pd.Series(["Council X"] * 100)  # refuses everything at test time
    encoded = ar.transform(test_auth)
    assert encoded.max() < 0.05, "test-period outcomes leaked into the feature"


# ------------------------------------------------------------------- metrics
def test_ece_is_near_zero_for_a_perfectly_calibrated_predictor():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.99, 40_000)
    y = (rng.uniform(size=40_000) < p).astype(int)  # true by construction
    ece, _, _ = expected_calibration_error(y, p)
    assert ece < 0.02


def test_ece_catches_systematic_overconfidence():
    """The exact failure mode the calibration step exists to fix."""
    rng = np.random.default_rng(1)
    y = (rng.uniform(size=20_000) < 0.10).astype(int)
    p = np.full(20_000, 0.70)  # claims 70%, reality 10%
    ece, _, _ = expected_calibration_error(y, p)
    assert ece > 0.55


def test_equal_frequency_bins_are_actually_equal():
    """Equal-width bins would leave most bins empty at a 10% base rate."""
    y = np.zeros(1000, dtype=int)
    p = np.concatenate([np.full(990, 0.01), np.linspace(0.5, 0.99, 10)])
    _, _, curve = expected_calibration_error(y, p, bins=10)
    sizes = [n for _, _, n in curve]
    assert max(sizes) - min(sizes) <= 1


def test_lift_measures_concentration_in_the_top_decile():
    y = np.array([1] * 100 + [0] * 900)
    perfect = np.concatenate([np.ones(100), np.zeros(900)])
    assert lift_at_k(y, perfect, 0.10) == pytest.approx(10.0)  # all refusals in top 10%

    useless = np.full(1000, 0.5)
    # With no ranking, the top decile is an arbitrary slice: lift near 1.
    assert 0.0 <= lift_at_k(y, useless, 0.10) <= 2.0


def test_constant_predictor_reports_nan_auc_not_a_coin_flip():
    """A model that ranks nothing has undefined AUC; 0.5 would imply a measurement."""
    y = np.array([0, 1] * 50)
    r = evaluate("constant", y, np.full(100, 0.1))
    assert np.isnan(r.roc_auc) and np.isnan(r.pr_auc) and np.isnan(r.lift_at_10)
    assert not np.isnan(r.brier)


def test_accuracy_would_have_hidden_this():
    """Why accuracy is not in the report at all.

    Predicting "granted" for everything is 90% accurate on this base rate and
    finds not one refusal.
    """
    y = np.array([0] * 900 + [1] * 100)
    always_granted = np.zeros(1000)
    accuracy = ((always_granted > 0.5).astype(int) == y).mean()
    assert accuracy == 0.9
    r = evaluate("always granted", y, always_granted)
    assert np.isnan(r.pr_auc)  # ranks nothing
    assert r.base_rate == 0.1

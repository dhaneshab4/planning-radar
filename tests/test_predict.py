"""Tests for scoring a live application, focused on when it refuses to.

The live run over 53 open Dublin applications abstained zero times, which means
the abstention logic was entirely unexercised by real traffic. These tests
construct the conditions deliberately, because the abstention path is the one
that protects someone from acting on a number the model had no business
producing.

Skipped when the model artefact is absent, so a fresh clone can still run the
rest of the suite before spending five minutes on training.
"""

from __future__ import annotations

import datetime as dt

import pytest

from radar.model import Application
from radar.risk.predict import MIN_DESCRIPTION_CHARS, MODEL_PATH, RiskModel

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists(), reason="run `python -m radar.risk.train` to build the model"
)


@pytest.fixture(scope="module")
def model() -> RiskModel:
    return RiskModel()


def make(**kw) -> Application:
    base = dict(
        source="Dublin City Council",
        reference="WEB1234/26",
        address="1 Test Street, Dublin 2",
        description=(
            "Permission for demolition of an existing single storey structure and "
            "construction of a four storey building comprising 12 no. apartments "
            "with associated site works and landscaping."
        ),
        received=dt.date(2026, 7, 30),
        application_type="PERMISSION",
        raw={"AreaofSite": 1200.0, "FloorArea": 900.0, "OneOffHouse": "N"},
    )
    return Application(**{**base, **kw})


def test_returns_a_calibrated_probability(model):
    r = model.assess(make())
    assert not r.abstained
    assert 0.0 <= r.probability <= 1.0
    assert 0.0 < r.authority_rate < 1.0


def test_abstains_on_an_authority_it_never_trained_on(model):
    """No history means no comparison, and no basis for a percentage."""
    r = model.assess(make(source="Isle of Avalon County Council"))
    assert r.abstained
    assert r.probability is None
    assert "not in the training data" in r.reason
    assert "No estimate" in r.summary()


def test_abstains_when_the_description_is_too_short(model):
    """Real values in the feed include bare fragments like "Dwellinghouse"."""
    r = model.assess(make(description="Dwellinghouse"))
    assert r.abstained
    assert "too short" in r.reason
    assert len("Dwellinghouse") < MIN_DESCRIPTION_CHARS


def test_abstention_still_reports_the_authority_base_rate(model):
    """Abstaining on the specific application does not mean saying nothing.

    The council's historical refusal rate is a fact about the council, not a
    prediction about this application, so it survives the abstention.
    """
    r = model.assess(make(description="Shed"))
    assert r.abstained
    assert r.authority_rate > 0


def test_probability_is_expressed_relative_to_the_authority(model):
    """A bare percentage is not interpretable; the comparison is the point."""
    r = model.assess(make())
    assert r.relative == pytest.approx(r.probability / r.authority_rate)
    summary = r.summary()
    assert "%" in summary and "this authority" in summary


def test_drivers_come_from_this_description(model):
    """Explanations must reflect the text at hand, not the global coefficients."""
    r = model.assess(make())
    assert r.drivers, "no drivers returned for a substantial description"
    text = make().description.lower()
    for term, weight in r.drivers:
        assert isinstance(weight, float)
        # Every driver phrase must actually occur in the description.
        assert all(word in text for word in term.split())


def test_identical_applications_score_identically(model):
    """No hidden state between calls."""
    a, b = model.assess(make()), model.assess(make())
    assert a.probability == b.probability


def test_missing_optional_fields_do_not_crash(model):
    """Councils omit area, floor area and unit counts constantly."""
    r = model.assess(make(raw={}, residential_units=None, received=None))
    assert r.abstained or 0.0 <= r.probability <= 1.0


def test_a_missing_unit_count_does_not_crash_the_model():
    """`units = app.residential_units or 0` did not guard this: float('nan')
    is truthy, so a NaN went straight into the feature vector and sklearn
    raised "Input X contains NaN" from inside predict_proba.

    None was fine and NaN crashed — which is the difference between a JSON
    source and a pandas one, so scoring the corpus in bulk failed while
    scoring the same application through the API worked. A model that abstains
    on unknowns by design must not die on a missing optional field.
    """
    import datetime

    from radar.risk.predict import MODEL_PATH, Application, RiskModel

    if not MODEL_PATH.exists():
        pytest.skip("model not trained in this checkout")

    model = RiskModel()
    common = dict(
        source="Dublin City Council",
        reference="TEST/1",
        address="",
        received=datetime.date(2026, 6, 1),
        description=(
            "Construction of a two storey extension to the rear of an "
            "existing dwelling with associated site works."
        ),
        application_type="Permission",
        raw={},
    )
    absent = model.assess(Application(**common, residential_units=None))
    nan = model.assess(Application(**common, residential_units=float("nan")))

    assert nan.probability == absent.probability, "NaN and None must score identically"
    assert not nan.abstained

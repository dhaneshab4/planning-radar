"""Tests for the text a person actually reads.

No network here: findings are constructed directly so the assertions are about
wording and ordering rather than whatever happens to be open in Dublin today.

The wording is tested because it is where the honesty lives. A sentence that
says "most of the window had already passed" when 18 of 35 days remain is a
factual error even though every number behind it is correct — and that exact
sentence shipped before this file existed.
"""

from __future__ import annotations

import datetime as dt

import pytest

from radar.model import Application
from radar.service import Finding, Location, RadarResult

TODAY = dt.date(2026, 8, 14)


def app(received: dt.date | None, published: dt.date | None = None, **kw) -> Application:
    base = dict(
        source="Dublin City Council",
        reference="WEB1/26",
        address="1 Test Street",
        description="Construction of a two storey extension to the rear.",
        received=received,
        first_published=published,
    )
    return Application(**{**base, **kw})


def finding(received, published=None, **kw) -> Finding:
    # `today` is pinned, not defaulted. Without it these tests would read the
    # system clock and pass only on the day they were written.
    return Finding(application=app(received, published, **kw), risk=None, today=TODAY)


def location() -> Location:
    return Location("Rathmines", 53.3265, -6.2649, "Rathmines", "nominatim")


# ------------------------------------------------------------------- wording
def test_lag_note_states_the_arithmetic_rather_than_characterising_it():
    """Regression: 17 of 35 days is not "most of the window"."""
    f = finding(dt.date(2026, 7, 28), dt.date(2026, 8, 14))  # 17-day lag
    sentence = f.deadline_sentence()
    assert "17 days after the council received it" in sentence
    assert "leaving 18 of the 35 days" in sentence
    assert "most of" not in sentence


def test_no_lag_note_when_publication_was_prompt():
    f = finding(dt.date(2026, 8, 12), dt.date(2026, 8, 13))  # 1-day lag
    assert "after the council received it" not in f.deadline_sentence()


def test_unknown_received_date_says_so_instead_of_inventing_a_deadline():
    f = finding(None)
    assert "unknown" in f.deadline_sentence().lower()
    assert f.days_left is None
    assert not f.urgent


def test_closed_window_is_reported_as_closed():
    f = finding(dt.date(2026, 1, 1))
    assert "closed" in f.deadline_sentence().lower()


def test_singular_day_is_not_pluralised():
    f = finding(TODAY - dt.timedelta(days=34))  # exactly one day left
    assert "in 1 day," in f.deadline_sentence()


# ------------------------------------------------------------------ ordering
def test_findings_are_ordered_by_deadline_not_by_risk():
    """The reader's constraint is time, so the soonest deadline leads."""
    result = RadarResult(
        location=location(),
        radius_m=1500,
        findings=[
            finding(TODAY - dt.timedelta(days=10)),  # 25 left
            finding(TODAY - dt.timedelta(days=34)),  # 1 left
            finding(TODAY - dt.timedelta(days=20)),  # 15 left
        ],
    )
    result.findings.sort(key=lambda f: (f.days_left is None, f.days_left))
    assert [f.days_left for f in result.findings] == [1, 15, 25]


def test_applications_without_a_date_sort_last_but_are_not_dropped():
    """An unknown deadline is not a reason to hide a development."""
    findings = [finding(None), finding(TODAY - dt.timedelta(days=30))]
    findings.sort(key=lambda f: (f.days_left is None, f.days_left))
    assert findings[0].days_left == 5
    assert findings[-1].days_left is None
    assert len(findings) == 2


# ------------------------------------------------------------------ headline
def test_empty_result_does_not_claim_nothing_is_happening():
    """A radius is a search parameter, not a guarantee about the world."""
    text = RadarResult(location=location(), radius_m=1500).headline()
    assert "1500m" in text
    assert "not the same as nothing being proposed" in text


def test_headline_counts_and_flags_the_soonest():
    result = RadarResult(
        location=location(),
        radius_m=1500,
        findings=[
            finding(TODAY - dt.timedelta(days=35)),  # 0 left — today
            finding(TODAY - dt.timedelta(days=31)),  # 4 left
            finding(TODAY - dt.timedelta(days=5)),  # 30 left
        ],
    )
    text = result.headline()
    assert "3 applications" in text
    assert "2 close within a week" in text
    assert "today" in text


def test_urgent_is_a_week_or_less():
    assert finding(TODAY - dt.timedelta(days=28)).urgent  # 7 left
    assert not finding(TODAY - dt.timedelta(days=27)).urgent  # 8 left


@pytest.mark.parametrize("days_ago,expected", [(35, 0), (34, 1), (0, 35)])
def test_days_left_arithmetic(days_ago, expected):
    f = finding(TODAY - dt.timedelta(days=days_ago))
    assert f.application.days_left(today=TODAY) == expected


# ------------------------------------------------------ unfiltered (--all) mode
def test_expired_applications_are_not_urgent():
    """Regression: `urgent` had no lower bound.

    With --all the headline read "475 close within a week — the soonest in
    -2716 days", because every long-closed application counted as urgent.
    """
    closed = finding(TODAY - dt.timedelta(days=2751))
    assert closed.days_left < 0
    assert not closed.urgent
    assert not closed.open


def test_unfiltered_headline_does_not_claim_everything_is_open():
    """Regression: the wording was hardcoded regardless of the filter."""
    result = RadarResult(
        location=location(),
        radius_m=400,
        only_open=False,
        findings=[
            finding(TODAY - dt.timedelta(days=2751)),  # long closed
            finding(TODAY - dt.timedelta(days=30)),  # 5 left
        ],
    )
    text = result.headline()
    assert "2 applications" in text
    assert "of which 1 is still open" in text
    assert "1 close within a week" in text


def test_filtered_headline_keeps_the_direct_wording():
    result = RadarResult(
        location=location(),
        radius_m=1500,
        only_open=True,
        findings=[finding(TODAY - dt.timedelta(days=30))],
    )
    assert "is still open for observations" in result.headline()


# ------------------------------------------------------------ structured facts
class _Facts:
    """Stands in for a StudentPrediction without importing torch."""

    def __init__(self, **kw):
        self.category = kw.get("category", "dwelling_new")
        self.storeys = kw.get("storeys")
        self.dwelling_units = kw.get("dwelling_units")
        self.involves_demolition = kw.get("involves_demolition", False)
        self.is_retention = kw.get("is_retention", False)
        self.protected_structure = kw.get("protected_structure", False)


def test_facts_sentence_states_only_what_was_extracted():
    """A missing storey count is not a claim of one storey."""
    f = Finding(
        application=app(TODAY),
        risk=None,
        today=TODAY,
        facts=_Facts(category="extension_alteration"),
    )
    assert f.facts_sentence() == "extension alteration"


def test_facts_sentence_includes_the_flags_that_are_set():
    f = Finding(
        application=app(TODAY),
        risk=None,
        today=TODAY,
        facts=_Facts(
            category="apartments_multi_unit",
            storeys=6,
            dwelling_units=24,
            involves_demolition=True,
            protected_structure=True,
        ),
    )
    text = f.facts_sentence()
    assert "apartments multi unit" in text
    assert "6 storeys" in text
    assert "24 units" in text
    assert "involves demolition" in text
    assert "protected structure" in text
    assert "retention" not in text


def test_singular_units_are_not_pluralised():
    f = Finding(
        application=app(TODAY),
        risk=None,
        today=TODAY,
        facts=_Facts(storeys=1, dwelling_units=1),
    )
    assert "1 storey ·" in f.facts_sentence()
    assert "1 unit" in f.facts_sentence()


def test_no_facts_line_when_no_extractor_ran():
    """The product must work with no student trained."""
    assert Finding(application=app(TODAY), risk=None, today=TODAY).facts_sentence() is None


def test_radar_passes_extracted_facts_through_to_findings(monkeypatch):
    """Regression: the extractor loaded but was never called.

    `_extract` existed, `Radar.extractor` was populated, and `/api/health`
    reported the model as loaded — but the wiring in `at()` had silently failed
    to apply, so every finding carried facts=None and the "What it is" line
    never rendered. Nothing raised; the feature was simply absent.
    """
    from radar import service as svc

    class FakeApp:
        description = "A two storey extension."
        reference, source, address = "X/26", "Dublin City Council", "1 Test St"
        received = TODAY - dt.timedelta(days=10)
        first_published = None
        raw: dict = {}

        def days_left(self, today=None):
            return 25

        @property
        def observation_deadline(self):
            return TODAY + dt.timedelta(days=25)

        @property
        def publication_lag_days(self):
            return None

        @property
        def has_coordinates(self):
            return False

    class FakeDB:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def open_for_observations(self, **kw):
            return [FakeApp()], None

    monkeypatch.setattr(svc, "NPADB", lambda *a, **k: FakeDB())

    radar = svc.Radar.__new__(svc.Radar)
    radar.risk = None
    radar.extractor = type("E", (), {"predict": lambda self, texts: [_Facts(storeys=2)]})()

    result = radar.at(location(), radius_m=1000)
    assert result.findings[0].facts is not None, "extractor ran but its output was dropped"
    assert "2 storeys" in result.findings[0].facts_sentence()


def test_radar_degrades_when_no_extractor_is_present():
    """A missing student must not break a query about a legal deadline."""
    from radar import service as svc

    radar = svc.Radar.__new__(svc.Radar)
    radar.risk = None
    radar.extractor = None
    assert radar._extract(["a", "b"]) == [None, None]


def test_headline_does_not_say_one_days():
    """Regression: pluralisation was fixed in deadline_sentence and missed here."""
    result = RadarResult(
        location=location(),
        radius_m=1500,
        findings=[finding(TODAY - dt.timedelta(days=34))],  # exactly one day left
    )
    text = result.headline()
    assert "the soonest in 1 day." in text
    assert "1 days" not in text


@pytest.mark.parametrize("query", [" ", "   ", ".", "-", "!!!", "\x00", "", "\t\n"])
def test_a_query_with_nothing_in_it_is_not_a_place(query):
    """No network call is needed to know these are not place names, and asking
    a geocoder to interpret them is how you get a country centroid back."""
    from radar.service import _searchable

    assert _searchable(query) is None


@pytest.mark.parametrize("query", ["Rathmines", "D02 XY45", "  Cork  ", "Dún Laoghaire", "0"])
def test_a_real_query_survives_normalisation(query):
    from radar.service import _searchable

    assert _searchable(query) == " ".join(query.split())


@pytest.mark.parametrize("address", ["IRL", "irl", " Ireland ", "IE", "Éire"])
def test_a_country_level_match_is_refused(address, monkeypatch):
    """ArcGIS resolves anything it cannot parse to the country centroid and
    returns it with score 100 and Addr_type=Locality, so neither field gives it
    away — the giveaway is the bare country token as the address.

    A query of " " used to return HTTP 200, a location called "IRL" at
    53.176,-8.146 (a field in County Galway) and "0 applications near you".
    For a product promising "what is being built near me", a reader takes that
    as "nothing near you, you are fine". It meant "I did not understand you".
    """
    import httpx

    from radar import service

    class FakeResponse:
        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    class FakeClient:
        def get(self, url, **_kw):
            if "nominatim" in url:
                return FakeResponse([])
            return FakeResponse(
                {"candidates": [{"address": address, "location": {"x": -8.146, "y": 53.176}}]}
            )

        def close(self):
            pass

    monkeypatch.setattr(httpx, "Client", lambda **_kw: FakeClient())
    assert service.geocode("whatever") is None


def test_a_genuine_locality_is_still_accepted(monkeypatch):
    """Quietening the fallback must not reject real places."""
    import httpx

    from radar import service

    class FakeResponse:
        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    class FakeClient:
        def get(self, url, **_kw):
            if "nominatim" in url:
                return FakeResponse([])
            return FakeResponse(
                {"candidates": [{"address": "Rathmines", "location": {"x": -6.26, "y": 53.32}}]}
            )

        def close(self):
            pass

    monkeypatch.setattr(httpx, "Client", lambda **_kw: FakeClient())
    location = service.geocode("Rathmines")
    assert location is not None
    assert location.display_name == "Rathmines"

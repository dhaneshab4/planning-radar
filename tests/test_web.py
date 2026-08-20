"""Tests for the HTTP API, with the data layer stubbed out.

No network: `radar.web.app.radar()` is replaced with a fake so the shape of the
response and the error handling can be asserted without depending on what
happens to be open in Dublin today.

The escaping test matters more than it looks. `/api/summary` interpolates the
reference and authority into an ArcGIS WHERE clause, which is a query language
with string literals — so a quote in user input is an injection vector in
exactly the way SQL is.
"""

from __future__ import annotations

import datetime as dt

import pytest

pytest.importorskip("fastapi", reason="web extra not installed")

from fastapi.testclient import TestClient  # noqa: E402

from radar.model import Application  # noqa: E402
from radar.service import Finding, Location, RadarResult  # noqa: E402
from radar.web import app as web  # noqa: E402

TODAY = dt.date(2026, 8, 14)


class FakeRadar:
    """Returns a fixed result; records nothing, hits nothing."""

    risk = None
    extractor = None

    def __init__(self, findings=None, geocodes=True):
        self.findings = findings if findings is not None else [_finding(5)]
        self.geocodes = geocodes

    def search(self, address, radius_m=1500, only_open=True):
        if not self.geocodes:
            return None
        return self._result(radius_m, only_open)

    def at(self, location, radius_m=1500, only_open=True):
        return self._result(radius_m, only_open)

    def _result(self, radius_m, only_open):
        return RadarResult(
            location=Location("q", 53.3, -6.2, "Rathmines", "nominatim"),
            radius_m=radius_m,
            findings=self.findings,
            only_open=only_open,
        )


def _finding(days_ago_received: int, published_lag: int | None = None) -> Finding:
    received = TODAY - dt.timedelta(days=days_ago_received)
    app = Application(
        source="Dublin City Council",
        reference="WEB1/26",
        address="1 Test Street",
        description="A two storey extension to the rear.",
        received=received,
        first_published=(
            received + dt.timedelta(days=published_lag) if published_lag is not None else None
        ),
    )
    return Finding(application=app, risk=None, today=TODAY)


@pytest.fixture
def client(monkeypatch):
    fake = FakeRadar()
    monkeypatch.setattr(web, "radar", lambda: fake)
    return TestClient(web.app)


# --------------------------------------------------------------------- search
def test_search_returns_the_expected_shape(client):
    r = client.get("/api/search", params={"q": "Rathmines", "radius": 1500})
    assert r.status_code == 200
    d = r.json()
    assert d["count"] == 1
    assert d["window_days"] == 35
    assert d["location"]["name"] == "Rathmines"
    f = d["findings"][0]
    for key in ("reference", "council", "days_left", "deadline_sentence", "lag_days", "open"):
        assert key in f


def test_search_without_a_location_is_a_client_error(client):
    assert client.get("/api/search").status_code == 400


def test_unresolvable_address_is_404_not_an_empty_result(client, monkeypatch):
    """An empty list would read as "nothing is being built near you"."""
    monkeypatch.setattr(web, "radar", lambda: FakeRadar(geocodes=False))
    r = client.get("/api/search", params={"q": "Nowhere At All"})
    assert r.status_code == 404


def test_radius_is_bounded(client):
    assert client.get("/api/search", params={"q": "x", "radius": 5}).status_code == 422
    assert client.get("/api/search", params={"q": "x", "radius": 999999}).status_code == 422


def test_coordinates_bypass_geocoding(client, monkeypatch):
    monkeypatch.setattr(web, "radar", lambda: FakeRadar(geocodes=False))
    r = client.get("/api/search", params={"lat": 53.3498, "lon": -6.2603})
    assert r.status_code == 200


def test_medians_are_computed_over_findings(client, monkeypatch):
    monkeypatch.setattr(
        web, "radar", lambda: FakeRadar(findings=[_finding(30, 20), _finding(10, 4)])
    )
    d = client.get("/api/search", params={"q": "x"}).json()
    assert d["median_days_left"] in (5, 25)
    assert d["median_lag_days"] in (4, 20)


def test_medians_are_null_rather_than_zero_when_unknown(client, monkeypatch):
    """Zero would render as "0 days left", which is a claim, not an absence."""
    monkeypatch.setattr(web, "radar", lambda: FakeRadar(findings=[]))
    d = client.get("/api/search", params={"q": "x"}).json()
    assert d["median_days_left"] is None
    assert d["median_lag_days"] is None
    assert d["count"] == 0


# -------------------------------------------------------------------- summary
def test_summary_escapes_quotes_in_the_where_clause(monkeypatch):
    """A quote in the reference must not break out of the ArcGIS string literal.

    Council names legitimately contain apostrophes, so this fires on ordinary
    input as well as hostile input.
    """
    seen = {}

    class Recorder:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def fetch(self, where="", **kw):
            seen["where"] = where
            return [], None

    monkeypatch.setattr("radar.sources.npadb.NPADB", lambda *a, **k: Recorder())
    client = TestClient(web.app)
    r = client.get("/api/summary", params={"reference": "X'/26", "council": "O'Brien Council"})

    assert r.status_code == 404  # no rows, but no crash and no injection
    assert "X''/26" in seen["where"]
    assert "O''Brien Council" in seen["where"]


def test_health_reports_which_models_are_loaded(client):
    d = client.get("/api/health").json()
    assert d["ok"] is True
    # Both stubbed to None here; the point is that the endpoint tells the truth
    # about what is loaded rather than always claiming to be fully operational.
    assert d["risk_model"] is False
    assert d["extractor"] is False


def test_index_serves_the_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Planning" in r.text


@pytest.mark.parametrize(
    "reference,council,expected",
    [
        ("x" * 3000, "Dublin City Council", 422),
        ("x", "y" * 3000, 422),
        ("", "Dublin City Council", 422),
        ("x", "", 422),
    ],
)
def test_an_oversized_identifier_is_refused_not_a_server_error(
    reference, council, expected, client
):
    """Unbounded, a 3,000-character reference built a query URL the ArcGIS
    service answered with 404; raise_for_status turned that into an exception
    and this endpoint returned 500 — reporting an internal fault for a request
    that was simply nonsense. No planning reference is anywhere near that long.
    """
    r = client.get("/api/summary", params={"reference": reference, "council": council})
    assert r.status_code == expected


@pytest.mark.parametrize(
    "reference",
    ["x' OR '1'='1", "x' OR 1=1 --", "'; DROP TABLE apps; --", "x' UNION SELECT * FROM y --"],
)
def test_the_where_clause_cannot_be_escaped(reference, monkeypatch, client):
    """The clause is built by interpolation, so this is the test that keeps it
    honest. Quote-doubling is the correct escape for a SQL string literal: the
    payload comes back as a value that matches nothing, not as a condition."""
    seen = {}

    def fake_fetch(self, where, limit=1, **_kw):
        seen["where"] = where
        return [], None

    from radar.sources.npadb import NPADB

    monkeypatch.setattr(NPADB, "fetch", fake_fetch)
    r = client.get(
        "/api/summary", params={"reference": reference, "council": "Dublin City Council"}
    )
    assert r.status_code == 404

    clause = seen["where"]
    # Every quote the caller supplied is doubled, so the payload stays inside
    # the string literal it was meant to break out of.
    payload = clause.split("ApplicationNumber = '", 1)[1].rsplit("' AND PlanningAuthority", 1)[0]
    assert payload == reference.replace("'", "''")


def test_a_planning_feed_outage_is_reported_as_upstream(monkeypatch, client):
    """An outage in a government service is not a fault in this one, and
    answering 500 sends whoever is on call to the wrong system."""
    import httpx

    from radar.sources.npadb import NPADB

    def boom(self, **_kw):
        raise httpx.ConnectError("feed down")

    monkeypatch.setattr(NPADB, "fetch", boom)
    r = client.get(
        "/api/summary", params={"reference": "WEB1/26", "council": "Dublin City Council"}
    )
    assert r.status_code == 502
    assert "not responding" in r.json()["detail"]


@pytest.mark.parametrize("query", [" ", "  ", "\t"])
def test_a_blank_search_is_a_bad_request_not_a_location(query, client):
    """`q=" "` used to geocode to the centroid of Ireland and answer 200 with
    "0 applications near you"."""
    assert client.get("/api/search", params={"q": query}).status_code == 400

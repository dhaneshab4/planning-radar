"""Tests for the live data client, without touching the network.

This module is the one everything else rests on, and its failure modes are
quiet rather than loud: a dropped page is a hole in the corpus, a silently
capped response looks like "that is all the data", and an ArcGIS error arrives
as HTTP 200 with an error body. None of those raise on their own.

Responses are stubbed through a fake transport so the pagination and error
handling can be driven deterministically.
"""

from __future__ import annotations

import datetime as dt

import httpx
import pytest

from radar.model import Application
from radar.sources.npadb import NPADB, PAGE, _deduplicate, _epoch_to_date


def feature(oid: int, ref: str = "A/26", **attrs) -> dict:
    base = {
        "OBJECTID": oid,
        "PlanningAuthority": "Dublin City Council",
        "ApplicationNumber": ref,
        "DevelopmentAddress": "1 Test Street",
        "DevelopmentDescription": "A two storey extension.",
        # 2026-07-30 in epoch milliseconds, which is how ArcGIS sends dates.
        "ReceivedDate": 1785369600000,
    }
    base.update(attrs)
    return {"attributes": base, "geometry": {"x": -6.26, "y": 53.34}}


def client_returning(*payloads: dict) -> httpx.Client:
    """A client that replays the given JSON bodies in order."""
    remaining = list(payloads)

    def handler(request: httpx.Request) -> httpx.Response:
        body = remaining.pop(0) if remaining else {"features": []}
        return httpx.Response(200, json=body)

    return httpx.Client(transport=httpx.MockTransport(handler))


# ------------------------------------------------------------------- errors
def test_an_arcgis_error_body_raises_rather_than_reading_as_no_results():
    """ArcGIS returns HTTP 200 with an error payload.

    Untreated, a malformed WHERE clause reads as "zero applications near you",
    which in this product is a false all-clear rather than a visible failure.
    """
    db = NPADB(client=client_returning({"error": {"message": "Invalid WHERE clause"}}))
    with pytest.raises(RuntimeError, match="Invalid WHERE"):
        db.fetch()


def test_empty_result_is_not_an_error():
    db = NPADB(client=client_returning({"features": []}))
    apps, report = db.fetch()
    assert apps == []
    assert report.returned == 0
    assert report.newest_received is None


# --------------------------------------------------------------- pagination
def test_paging_continues_while_the_transfer_limit_is_exceeded():
    """A capped response must not be mistaken for the end of the data."""
    first = {
        "features": [feature(i, f"REF{i}") for i in range(PAGE)],
        "exceededTransferLimit": True,
    }
    second = {"features": [feature(PAGE, "REF-LAST")]}
    db = NPADB(client=client_returning(first, second))
    apps, report = db.fetch()
    assert report.returned == PAGE + 1
    assert any(a.reference == "REF-LAST" for a in apps)


def test_paging_stops_on_a_short_page():
    db = NPADB(client=client_returning({"features": [feature(1), feature(2, "B/26")]}))
    apps, _ = db.fetch()
    assert len(apps) == 2


def test_limit_is_respected_and_reported_as_truncated():
    """A bounded result must say it was bounded."""
    full = {"features": [feature(i, f"R{i}") for i in range(PAGE)], "exceededTransferLimit": True}
    db = NPADB(client=client_returning(full, full, full))
    apps, report = db.fetch(limit=PAGE)
    assert len(apps) <= PAGE
    assert report.truncated


# ------------------------------------------------------------- normalisation
def test_epoch_milliseconds_become_dates():
    assert _epoch_to_date(1785369600000) == dt.date(2026, 7, 30)


@pytest.mark.parametrize("junk", [None, "", "not-a-number", float("nan")])
def test_unparseable_dates_become_none_rather_than_an_epoch(junk):
    assert _epoch_to_date(junk) is None


def test_records_without_a_reference_or_authority_are_dropped():
    """A summary must be traceable to a named authority and a quotable reference."""
    db = NPADB(
        client=client_returning(
            {
                "features": [
                    feature(1, ""),  # no reference
                    feature(2, "OK/26"),
                    feature(3, "C/26", PlanningAuthority=""),  # no authority
                ]
            }
        )
    )
    apps, _ = db.fetch()
    assert [a.reference for a in apps] == ["OK/26"]


def test_geometry_becomes_coordinates():
    db = NPADB(client=client_returning({"features": [feature(1)]}))
    apps, report = db.fetch()
    assert apps[0].latitude == pytest.approx(53.34)
    assert apps[0].longitude == pytest.approx(-6.26)
    assert report.with_coordinates == 1


def test_personal_data_is_never_requested():
    """The feed carries applicant name and home address; this code must not ask."""
    from radar.sources.npadb import FIELDS

    requested = " ".join(FIELDS).lower()
    for field in ("applicantforename", "applicantsurname", "applicantaddress"):
        assert field not in requested


# ------------------------------------------------------------ deduplication
def test_duplicate_references_collapse_to_the_newest_record():
    """The feed carries 384 references under two OBJECTIDs each.

    Where the twins disagree — 150 of them do — the higher OBJECTID is the more
    recently loaded row and wins.
    """

    def app(oid: int, decision: str) -> Application:
        return Application(
            source="Dublin City Council",
            reference="WEB2875/26",
            address="x",
            description="y",
            received=dt.date(2026, 7, 28),
            decision=decision,
            raw={"OBJECTID": oid},
        )

    out = _deduplicate(
        [app(180479, "Granted (Unconditional)"), app(181882, "Granted (Conditional)")]
    )
    assert len(out) == 1
    assert out[0].decision == "Granted (Conditional)"


def test_deduplication_is_per_authority():
    """References repeat across councils; identity is authority plus reference."""

    def app(source: str) -> Application:
        return Application(
            source=source,
            reference="24/12345",
            address="x",
            description="y",
            received=None,
            raw={"OBJECTID": 1},
        )

    out = _deduplicate([app("Cork City Council"), app("Galway County Council")])
    assert len(out) == 2


def test_report_counts_are_computed_after_deduplication():
    db = NPADB(
        client=client_returning(
            {
                "features": [
                    feature(1, "SAME/26"),
                    feature(2, "SAME/26"),
                    feature(3, "OTHER/26"),
                ]
            }
        )
    )
    apps, report = db.fetch()
    assert report.returned == 2 == len(apps)

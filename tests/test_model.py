"""Tests for the deadline arithmetic.

This is the highest-stakes code in the project. Everything else degrades
gracefully — a bad summary is a bad summary — but a wrong number here tells a
person they have two weeks to object when the window shut on Tuesday. So the
cases below are mostly about the ways it can be quietly wrong rather than the
happy path.

`today` is injected everywhere. An earlier draft let `days_left()` read the
system clock and the tests passed regardless of what the arithmetic did, since
expected and actual both moved with the clock.
"""

from __future__ import annotations

import datetime as dt

import pytest

from radar.model import OBSERVATION_WINDOW_DAYS, Application, clean_text, parse_date


def make(**kw) -> Application:
    base = dict(
        source="Dublin City Council",
        reference="WEB2893/26",
        address="1 Tara Street, Dublin 2",
        description="Demolition and construction of an eight-storey building.",
        received=dt.date(2026, 7, 30),
    )
    return Application(**{**base, **kw})


def test_window_is_the_statutory_five_weeks():
    # Planning and Development Regulations 2001, art. 29. If this constant is
    # ever "tidied" to 30 or 28, every deadline in the system silently shifts.
    assert OBSERVATION_WINDOW_DAYS == 35


def test_deadline_counts_from_received():
    app = make(received=dt.date(2026, 7, 30))
    assert app.observation_deadline == dt.date(2026, 9, 3)
    assert app.days_left(today=dt.date(2026, 8, 14)) == 20


def test_deadline_is_not_counted_from_publication():
    """The failure that would have shipped: counting from the feed date.

    This application was received 18 days before it was published. Counting
    from publication would report 34 days remaining instead of 17 — telling
    someone they have five weeks when they have two and a half.
    """
    app = make(received=dt.date(2026, 7, 13), first_published=dt.date(2026, 7, 31))
    today = dt.date(2026, 8, 14)
    assert app.publication_lag_days == 18
    assert app.days_left(today=today) == 3
    naive = (app.first_published + dt.timedelta(days=OBSERVATION_WINDOW_DAYS) - today).days
    assert naive == 21
    assert app.days_left(today=today) < naive


def test_unknown_received_date_is_not_an_open_deadline():
    """A missing date must not read as "no deadline" or as "still open"."""
    app = make(received=None)
    assert app.observation_deadline is None
    assert app.days_left(today=dt.date(2026, 8, 14)) is None
    assert app.is_open_for_observations(today=dt.date(2026, 8, 14)) is False


def test_last_day_is_still_open():
    """Zero days left means today is the final day, not that it has passed."""
    app = make(received=dt.date(2026, 7, 10))
    today = app.observation_deadline
    assert app.days_left(today=today) == 0
    assert app.is_open_for_observations(today=today) is True
    assert app.is_open_for_observations(today=today + dt.timedelta(days=1)) is False


def test_key_is_namespaced_by_authority():
    # References repeat across authorities; a bare reference is not an identity.
    a = make(source="Cork City Council", reference="24/12345")
    b = make(source="Galway County Council", reference="24/12345")
    assert a.key != b.key


def test_evidence_never_includes_applicant_identity():
    """A summary may only rest on facts about the development.

    The feed carries applicant forename, surname and home address. Those are
    not needed to answer "what is being built near me" and must not leak into
    generated text, so they never enter the evidence dictionary.
    """
    app = make(
        raw={
            "ApplicantForename": "Jane",
            "ApplicantSurname": "Doe",
            "ApplicantAddress": "12 Somewhere Lane",
        }
    )
    blob = str(app.evidence()).lower()
    for leak in ("jane", "doe", "somewhere lane", "applicant"):
        assert leak not in blob


def test_decision_is_not_collapsed_into_a_boolean():
    """Refused and undecided are different answers, and both are not "granted"."""
    assert make(decision="REFUSED").decision == "REFUSED"
    assert make(decision=None).decision is None


@pytest.mark.parametrize(
    "text,expected",
    [
        ("2026-07-30", dt.date(2026, 7, 30)),
        ("30/07/2026", dt.date(2026, 7, 30)),
        ("2026-07-30T00:00:00", dt.date(2026, 7, 30)),
        ("", None),
        (None, None),
        ("not a date", None),
    ],
)
def test_parse_date_returns_none_rather_than_guessing(text, expected):
    assert parse_date(text) == expected


def test_clean_text_collapses_embedded_whitespace():
    assert clean_text("  Demolition   of\n a\tshed ") == "Demolition of a shed"

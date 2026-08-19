"""Tests for the data contract.

The canonicalisation test is the point. On its first real run against a
changed feed the check reported "10 new decision values" and, in the same
breath, ten that had disappeared — the upstream feed had merely changed its
whitespace padding, so 'ADDITIONAL INFORMATION   ' became 'ADDITIONAL
INFORMATION'. The taxonomy normalises, so nothing downstream was affected.

A monitor that cries drift over cosmetics is a monitor people learn to ignore,
which leaves you in the same place as having no monitor at all.
"""

from __future__ import annotations

from radar.monitoring.contract import (
    BREAKING,
    DEGRADED,
    DRIFT,
    MAX_DAYS_SINCE_NEWEST,
    MIN_TOTAL_ROWS,
    OK,
    REQUIRED_FIELDS,
    Breach,
    ContractReport,
    canonical,
)


def test_padding_changes_are_not_drift():
    """The exact false positive that prompted this."""
    assert canonical("ADDITIONAL INFORMATION   ") == canonical("ADDITIONAL INFORMATION")
    assert canonical("Grant  Permission") == canonical("GRANT PERMISSION")
    assert canonical(None) == ""


def test_genuinely_new_values_still_differ():
    assert canonical("REFUSE PERMISSION") != canonical("GRANT PERMISSION")


def test_severity_ordering_picks_the_worst():
    report = ContractReport(
        checked_at="2026-08-19",
        total_rows=500_000,
        newest_received="2026-08-17",
        days_since_newest=2,
        breaches=[Breach(DRIFT, "a", ""), Breach(BREAKING, "b", ""), Breach(DEGRADED, "c", "")],
    )
    assert report.worst == BREAKING
    assert report.safe_to_refresh is False


def test_only_breaking_stops_a_refresh():
    """Stale data that is honest about being stale beats no data."""
    degraded = ContractReport(
        checked_at="x",
        total_rows=1,
        newest_received=None,
        days_since_newest=None,
        breaches=[Breach(DEGRADED, "feed is stale", "")],
    )
    assert degraded.worst == DEGRADED
    assert degraded.safe_to_refresh is True


def test_a_clean_report_is_ok():
    clean = ContractReport(
        checked_at="x", total_rows=1, newest_received=None, days_since_newest=None
    )
    assert clean.worst == OK and clean.safe_to_refresh


def test_the_fields_the_system_cannot_work_without_are_declared():
    """Each carries the reason it is required, so removing one is a decision
    rather than an edit."""
    assert "ReceivedDate" in REQUIRED_FIELDS  # every deadline comes from this
    assert "Decision" in REQUIRED_FIELDS  # the training label
    assert all(why for why in REQUIRED_FIELDS.values())


def test_thresholds_are_set_from_observed_behaviour():
    """The feed batch-loads roughly monthly, so a fortnight is normal."""
    assert MAX_DAYS_SINCE_NEWEST >= 35
    assert MIN_TOTAL_ROWS > 400_000

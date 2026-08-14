"""Tests for the decision taxonomy, pinned against the real vocabulary.

`data/reference/vocabulary.json` is a snapshot of every distinct value the live
feed actually contains. The important test here is not that a handful of
hand-picked strings classify correctly — it is that *all 154* do, and that the
build fails the day an authority introduces a 155th that nobody has considered.

Without that, a new decision string would fall through to UNMAPPED, silently
drop out of the training set, and nobody would notice until the base rate
drifted.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from radar.taxonomy import (
    MERIT_OUTCOMES,
    Outcome,
    binary_label,
    classify,
    is_merit_decision,
    normalise,
)

VOCAB_PATH = Path(__file__).resolve().parents[1] / "data" / "reference" / "vocabulary.json"
VOCAB: dict[str, int] = json.loads(VOCAB_PATH.read_text())["Decision"]


def test_vocabulary_snapshot_is_present_and_complete():
    assert len(VOCAB) == 154, "vocabulary snapshot changed; re-review the taxonomy"
    assert sum(VOCAB.values()) == 501_895


@pytest.mark.parametrize("raw", sorted(VOCAB))
def test_every_live_value_is_deliberately_classified(raw):
    """No value in the feed may fall through to UNMAPPED."""
    assert classify(raw) is not Outcome.UNMAPPED, f"unclassified decision value: {raw!r}"


def test_unseen_value_is_unmapped_rather_than_guessed():
    """The escape hatch must stay loud for genuinely new text.

    The probe deliberately contains no decision vocabulary. An earlier version
    used "REFERRED TO THE GALACTIC SENATE", which the procedural rule caught on
    "REFERRED TO" — a fair catch, and a reminder that this test proves nothing
    unless the string is genuinely foreign.
    """
    assert classify("ZORBLAX MANDATE ISSUED") is Outcome.UNMAPPED


# ------------------------------------------------------ the load-bearing calls
def test_conditional_is_a_grant():
    """47.5% of the dataset. Getting this wrong inverts the base rate."""
    assert classify("CONDITIONAL") is Outcome.GRANTED
    assert classify("Granted (Conditional)") is Outcome.GRANTED
    assert classify("Conditional Permission        ") is Outcome.GRANTED
    assert binary_label("CONDITIONAL") == 0


def test_invalid_and_withdrawn_are_not_refusals():
    """These never reached a planning judgement and must not train the model.

    An application killed by a defective site notice says nothing about whether
    the development was acceptable.
    """
    for raw in (
        "APPLICATION DECLARED INVALID",
        "Invalid - Site Notice",
        "WITHDRAW THE APPLICATION",
        "Declared Withdrawn",
        "App withdrawn as no AI recd in 6 months",
    ):
        assert classify(raw) is not Outcome.REFUSED
        assert binary_label(raw) is None
        assert not is_merit_decision(raw)


def test_truncated_values_match_their_full_length_twins():
    """The source system truncates at 25 characters; both forms are one class."""
    pairs = [
        ("APPLICATION DECLARED INVA", "APPLICATION DECLARED INVALID"),
        ("GRANT RETENTION PERMISSIO", "GRANT RETENTION PERMISSION"),
        ("SPLIT DECISION(PERMISSION", "SPLIT DECISION(PERMISSION & REFUSAL)"),
        ("WITHDRAWN ARTICLE 33 (NO", "WITHDRAWN ARTICLE 33 (NO SUB)"),
    ]
    for truncated, full in pairs:
        assert classify(truncated) is classify(full), f"{truncated!r} != {full!r}"


def test_trailing_padding_is_irrelevant():
    assert classify("Grant Permission              ") is classify("Grant Permission")


def test_split_decisions_are_not_forced_into_a_binary():
    """Genuinely both. Assigning either side would corrupt the base rate."""
    for raw in (
        "GRANT PERMISSION & REFUSE PERMISSION",
        "Grant Permission & Refuse Retention",
        "REFUSE PERMISSION & GRANT RETENTION",
        "SPLIT DECISION(PERMISSION & REFUSAL)",
    ):
        assert classify(raw) is Outcome.SPLIT
        assert binary_label(raw) is None


def test_refuse_approval_is_a_refusal_not_a_split():
    """Regression: "APPROVAL" is a grant token, so this read as granted+refused.

    A split needs two things being decided, which needs a conjunction.
    """
    assert classify("REFUSE APPROVAL") is Outcome.REFUSED
    assert binary_label("REFUSE APPROVAL") == 1
    # ...without breaking the value that motivated keeping "APPROVAL" as a token
    assert classify("APPROVAL FOR THE PROPOSAL TO PROCEED") is Outcome.GRANTED


def test_same_verb_on_both_elements_is_not_a_split():
    assert classify("GRANT PERMISSION & GRANT RETENTION") is Outcome.GRANTED
    assert classify("REFUSE PERMISSION & REFUSE RETENTION") is Outcome.REFUSED


def test_duration_and_exemption_are_separate_processes():
    """Both contain grant/refuse verbs but decide a different legal question."""
    assert classify("GRANT EXTENSION OF DURATION OF PERM.") is Outcome.DURATION
    assert classify("REFUSE EXT. OF DURATION OF PERMISSION") is Outcome.DURATION
    assert classify("Declared Not Exempt") is Outcome.DECLARATION
    assert classify("REFUSE CERTIFICATE OF EXEMPTION") is Outcome.DECLARATION
    for raw in ("GRANT EXTENSION OF DURATION OF PERM.", "Declared Not Exempt"):
        assert binary_label(raw) is None


def test_withdrawn_duration_application_is_withdrawn():
    """Regression: the duration rule claimed this before the override ran."""
    assert classify("Ext Dur no ai recd 1mth WD") is Outcome.WITHDRAWN


def test_requests_for_information_are_not_decisions():
    for raw in (
        "REQUEST ADDITIONAL INFORMATION",
        "ADDITIONAL INFORMATION",
        "Seek Clarification of Additional Information",
        "DECISION QUASHED BY HIGH COURT",
    ):
        assert classify(raw) is Outcome.PROCEDURAL
        assert not is_merit_decision(raw)


def test_referral_is_not_read_as_a_refusal():
    """ "REFERRED" starts with "REF"; it must not trip the refusal tokens."""
    assert classify("Referred to An Coimisiún Pleanála for Determination") is Outcome.PROCEDURAL


def test_blank_and_na_are_no_decision():
    for raw in ("", "   ", "N/A", None):
        assert classify(raw) is Outcome.NO_DECISION
        assert binary_label(raw) is None


# --------------------------------------------------------- dataset properties
def test_refusal_is_the_positive_class():
    assert binary_label("REFUSED") == 1
    assert binary_label("Grant Permission") == 0


def test_training_set_size_and_base_rate_are_stable():
    """Pins the numbers the model's calibration is judged against.

    If a taxonomy change moves the base rate, every reported probability moves
    with it, so a change here should be a deliberate act with a failing test.
    """
    granted = sum(n for v, n in VOCAB.items() if classify(v) is Outcome.GRANTED)
    refused = sum(n for v, n in VOCAB.items() if classify(v) is Outcome.REFUSED)
    assert granted == 338_984
    assert refused == 49_447
    assert 0.127 < refused / (granted + refused) < 0.128


def test_merit_outcomes_are_only_the_three():
    assert MERIT_OUTCOMES == {Outcome.GRANTED, Outcome.REFUSED, Outcome.SPLIT}


def test_normalise_is_idempotent():
    for raw in list(VOCAB)[:40]:
        assert normalise(normalise(raw)) == normalise(raw)

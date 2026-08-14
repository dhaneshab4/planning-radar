"""Tests for the groundedness gate.

Every failing case here was a real false negative found by running the checker
against live output and reading the result, not by imagining what a model might
invent. The checker passed all six live summaries on its first run, which
looked like success and was actually four undetected holes.
"""

from __future__ import annotations

import datetime as dt

import pytest

from radar.llm.groundedness import (
    check,
    evidence_numbers,
    extract_claims,
    normalise_number,
    quantity_numbers,
    split_sentences,
)
from radar.model import Application

#: Chosen because its Eircode (D08R3K0) and received date (2026-07-30) between
#: them contribute 0, 3, 7, 8, 9 and 30 to the permissive number set.
APP = Application(
    source="Dublin City Council",
    reference="WEB2740/26",
    address="3, Sandford Gardens, Dublin 8, D08R3K0",
    description=(
        "Construction of a part two-storey, part first-floor side "
        "extension; a first floor rear extension."
    ),
    received=dt.date(2026, 7, 30),
)
EVIDENCE = APP.evidence()
ALLOWED = {"20", "35"}  # the computed countdown and the statutory window


def grounded(text: str) -> bool:
    return check(text, EVIDENCE, allowed_numbers=ALLOWED).grounded


# ------------------------------------------------------- it accepts the truth
def test_accepts_a_faithful_summary():
    assert grounded("A two-storey side extension is proposed.")


def test_accepts_the_computed_countdown():
    """days_left is derived by this system and is not in the source row."""
    assert grounded("You have 20 days left to object.")


def test_accepts_an_address_number():
    """A house number is not a quantity claim and must still ground."""
    assert grounded("The site is 3 Sandford Gardens, Dublin 8.")


def test_accepts_a_summary_with_no_numbers_at_all():
    assert grounded("An extension will be built at the side and rear of the house.")


# ---------------------------------------------- regressions: false negatives
def test_a_storey_count_may_not_ground_against_a_date():
    """Regression: "9 storeys" passed because the received month was 09."""
    assert not grounded("A 9 storey block is proposed.")


def test_a_storey_count_may_not_ground_against_an_eircode():
    """Regression: "8 storeys" passed via "Dublin 8, D08R3K0".

    Fixed by dropping `address` from the quantity sources — an address number
    is never followed by a scale noun, so it still grounds as a plain number.
    """
    assert not grounded("An 8 storey block is proposed.")


def test_word_numbers_are_checked():
    """Regression: only digits were examined, so "twelve flats" was invisible."""
    assert not grounded("The scheme has twelve flats.")
    assert not grounded("The scheme has 24 flats.")


def test_an_intervening_number_does_not_hide_the_outer_quantity():
    """Regression: "Thirty two-storey blocks" captured only "two".

    "Thirty" was then checked as a plain number and grounded against the 30 in
    the received date — a fabricated scale claim validated by a day of the month.
    """
    assert not grounded("Thirty two-storey blocks are proposed.")


def test_abbreviated_counts_are_not_split_apart():
    """Regression: the sentence splitter broke "3 no. apartments" at the stop.

    The claim became the fragment "3 no.", severing the number from its noun,
    so the quantity was never checked — on the single most common way Irish
    planning applications state a count.
    """
    assert split_sentences("3 no. two-storey blocks are proposed.") == [
        "3 no. two-storey blocks are proposed."
    ]
    assert not grounded("3 no. two-storey blocks are proposed.")


def test_reg_and_ref_abbreviations_survive_splitting():
    assert len(split_sentences("Near Reg. Ref. 3266/21. Done.")) == 2


# ---------------------------------------------------------------- status claims
def test_invented_decisions_are_caught():
    """The record has no decision, so no decision may be reported."""
    assert not grounded("The council granted permission.")
    assert not grounded("This was refused by the council.")


def test_a_description_referencing_a_prior_grant_is_not_a_false_alarm():
    """Regression: descriptions cite earlier permissions constantly.

    "CHANGE OF HOUSE TYPE GRANTED UNDER PLANNING REF 05/123" made every
    faithful summary quoting it fail, at an 8% false-positive rate. A status
    word is now supported by its exact form in the description as well as by
    its stem in a status field.
    """
    prior = Application(
        source="Donegal County Council",
        reference="Y/26",
        address="A field",
        description="CHANGE OF HOUSE TYPE GRANTED UNDER PLANNING REF 05/123.",
        received=dt.date(2026, 1, 1),
    )
    assert check(
        "The house type granted under a previous permission is changing.", prior.evidence()
    ).grounded


def test_refuse_storage_does_not_validate_a_claimed_refusal():
    """The asymmetry that makes the previous test safe.

    "Refuse" is household waste in planning prose. Stem matching on the
    description would let a bin store back a fabricated refusal — exact-word
    matching does not, because "refuse" is not "refused".
    """
    bins = Application(
        source="Dublin City Council",
        reference="Z/26",
        address="1 Test St",
        description="Provision of a refuse storage area and bicycle parking.",
        received=dt.date(2026, 1, 1),
    )
    assert not check("The application was refused.", bins.evidence()).grounded


def test_a_real_decision_is_accepted():
    decided = Application(
        source="Dublin City Council",
        reference="X/26",
        address="1 Test St",
        description="A shed.",
        received=dt.date(2026, 1, 1),
        decision="GRANT PERMISSION",
    )
    assert check("Permission was granted.", decided.evidence()).grounded


# ------------------------------------------------------------------ mechanics
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("1,200", "1200"),
        ("12", "12"),
        ("3.0", "3"),
        ("twelve", "12"),
        ("Single", "1"),
        ("thirty", "30"),
    ],
)
def test_number_normalisation(raw, expected):
    assert normalise_number(raw) == expected


def test_quantity_set_is_stricter_than_the_permissive_set():
    """The whole basis of the fix: quantities see fewer sources.

    This fixture was received on 2026-07-30, so the month contributes "7" to
    the permissive set. It must not be available to back a storey count.
    """
    assert quantity_numbers(EVIDENCE) < evidence_numbers(EVIDENCE)
    assert "7" in evidence_numbers(EVIDENCE)  # month 07
    assert "7" not in quantity_numbers(EVIDENCE)
    assert not grounded("A 7 storey block is proposed.")


def test_claims_record_quantities_separately():
    claim = extract_claims("A 6 storey block with 24 flats.")[0]
    assert set(claim.quantities) == {"6", "24"}


def test_lexical_support_is_reported_not_gated():
    """It must not be a gate: a fabrication reusing source vocabulary scores
    higher than an honest paraphrase.

    Measured on a real record — the invented "12 storey tower" scored 0.60
    against 0.40 for the faithful summary.
    """
    invented = check("A 12 storey tower will replace the building.", EVIDENCE)
    assert not invented.grounded  # caught on numbers
    assert invented.lexical_support > 0.0  # despite scoring well lexically


# ------------------------------------------------------------ output cleaning
@pytest.mark.parametrize(
    "raw,expected",
    [
        # Observed live: the 3B narrates its own output despite the prompt.
        (
            "Here are the rewritten sentences: A new lift will be installed.",
            "A new lift will be installed.",
        ),
        (
            "Proposal: Demolish garages. Neighbour concern: No. 26 is protected.",
            "Demolish garages. No. 26 is protected.",
        ),
        ("Sure, here you go: A shed.", "A shed."),
        ('"A quoted summary."', "A quoted summary."),
        ("A normal summary with no preamble.", "A normal summary with no preamble."),
    ],
)
def test_model_scaffolding_is_stripped(raw, expected):
    from radar.llm.summarise import _clean

    assert _clean(raw) == expected


def test_cleaning_does_not_eat_real_content():
    """The label patterns must not match ordinary prose."""
    from radar.llm.summarise import _clean

    text = "The site is near a road. Concerns were raised about parking."
    assert _clean(text) == text

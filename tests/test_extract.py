"""Tests for the extraction schema and the rule-based number extractor.

Numbers are extracted by pattern rather than by the neural student, so this is
where that decision gets held to account. Every case below came from reading
real corpus text, not from imagining what councils might write.
"""

from __future__ import annotations

import pytest

from radar.extract.schema import Category, Extraction, json_schema
from radar.extract.student import CATEGORIES, extract_numbers


# ------------------------------------------------------------------- numbers
@pytest.mark.parametrize(
    "text,storeys,units",
    [
        (
            "Demolition of existing dwelling and construction of a 4 storey building "
            "comprising 12 no. apartments",
            4,
            12,
        ),
        ("single storey extension to the rear", 1, None),
        ("two-storey dwelling house", 2, None),
        ("Construction of 45 no. dwellings and creche", None, 45),
        ("Permission for 3 no. apartments over 2 storeys", 2, 3),
        ("1no. dwelling", None, 1),
        ("erection of a dwellinghouse", None, None),
        ("10 storey office block with 250 apartments", 10, 250),
    ],
)
def test_extracts_stated_numbers(text, storeys, units):
    assert extract_numbers(text) == (storeys, units)


def test_takes_the_tallest_when_several_heights_are_mentioned():
    """ "A two storey extension to a four storey building" is four storeys.

    The height a neighbour cares about is the tallest part, not the first one
    the sentence happens to mention.
    """
    assert extract_numbers("a two storey extension to a four storey building")[0] == 4


def test_one_and_a_half_storey_is_recognised():
    """Regression: the standard description of a dormer bungalow returned None.

    The number and the word "storey" are four words apart, so the plain pattern
    missed it entirely — on a phrasing that is everywhere in rural applications.
    """
    text = "construct a one and a half storey dwelling house, domestic garage, septic tank"
    assert extract_numbers(text)[0] == 1


def test_list_numbering_is_not_mistaken_for_a_storey_count():
    """ "1. New storey dormer style dwelling" is item one, not one storey."""
    assert extract_numbers("1. New storey dormer style dwelling house")[0] is None


def test_absent_numbers_are_none_rather_than_zero():
    """Zero would read downstream as a measured value."""
    storeys, units = extract_numbers("Retention of boundary wall")
    assert storeys is None and units is None


# -------------------------------------------------------------------- schema
def test_zero_is_treated_as_the_model_declining_to_answer():
    """No description says "0 storeys"; a 0 means the model had nothing."""
    e = Extraction(category=Category.OTHER, storeys=0, dwelling_units=0)
    assert e.storeys is None
    assert e.dwelling_units is None


@pytest.mark.parametrize("junk", ["", "null", "unknown", "N/A", "not stated"])
def test_non_numeric_strings_become_none(junk):
    assert Extraction(category=Category.OTHER, storeys=junk).storeys is None


def test_absurd_values_are_rejected():
    """Bounds catch a model that emits a floor area into the storeys field."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Extraction(category=Category.OTHER, storeys=900)


def test_booleans_default_to_false_not_none():
    """A description that does not mention demolition is not demolishing."""
    e = Extraction(category=Category.DWELLING_NEW)
    assert e.involves_demolition is False
    assert e.is_retention is False
    assert e.protected_structure is False


def test_json_schema_requires_every_field():
    """Without this, the model omits the fields it is least sure about —
    exactly the ones worth having as an explicit null."""
    schema = json_schema()
    assert set(schema["required"]) == set(Extraction.model_fields)


def test_student_categories_match_the_schema():
    """The head width is len(CATEGORIES); drift here silently misaligns labels."""
    assert CATEGORIES == [c.value for c in Category]


def test_demolition_is_separate_from_category():
    """The failure that motivated the split.

    Asked to categorise a demolition-and-rebuild, the teacher answered
    "demolition" — true but useless, since the development is an apartment
    block. The two facts must be recordable at once.
    """
    e = Extraction(category=Category.APARTMENTS_MULTI_UNIT, involves_demolition=True)
    assert e.category is Category.APARTMENTS_MULTI_UNIT
    assert e.involves_demolition is True

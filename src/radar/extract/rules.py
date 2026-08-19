"""Pattern-based extraction, with no model behind it.

Storeys and dwelling units are pulled out by regex rather than by the neural
student, because a council writing "two storey" means two storeys and a model
is a strictly worse way to read that. The rules are here rather than beside the
student for a practical reason: `student.py` imports torch at module scope, so
anything living there costs a two-gigabyte dependency to reach.

That was not theoretical. `tests/test_extract.py` imported these pure-python
helpers from `student.py`, torch is not in the `dev` extra, and CI could not
even collect the file — the whole suite stopped on an import error for code
that has no use for a tensor.
"""

from __future__ import annotations

import re

from radar.extract.schema import Category

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 192

CATEGORIES = [c.value for c in Category]
BOOLEAN_FIELDS = ["involves_demolition", "is_retention", "protected_structure"]


_WORD_NUMBERS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "single": 1,
    "double": 2,
}
_NUM = r"(\d{1,4}|" + "|".join(_WORD_NUMBERS) + r")"

_STOREY_RE = re.compile(rf"{_NUM}[\s\-]*(?:no\.?\s*)?stor(?:e?y|ies)", re.I)

#: "One and a half storey" is the standard Irish description of a dormer
#: bungalow and appears constantly. The plain pattern misses it, because the
#: number and the word "storey" are four words apart. It counts as 1: the half
#: is roof accommodation within the pitch, not a second full storey, and
#: rounding it up would overstate the height in exactly the field a neighbour
#: reads first.
_HALF_STOREY_RE = re.compile(r"one\s+and\s+a\s+half\s+stor(?:e?y|ies)", re.I)
_UNIT_RE = re.compile(
    rf"{_NUM}\s*(?:no\.?|number|nr\.?)?\s*"
    r"(?:apartments?|dwellings?|houses?|units?|duplexes?)",
    re.I,
)


def _to_int(token: str) -> int | None:
    token = token.lower().strip()
    if token.isdigit():
        return int(token)
    return _WORD_NUMBERS.get(token)


def extract_numbers(text: str) -> tuple[int | None, int | None]:
    """Storeys and dwelling units by pattern, or None when not stated.

    Takes the maximum where a description mentions several — "a two storey
    extension to a four storey building" is a four storey building — because
    the height that matters to a neighbour is the tallest part.
    """
    storeys = [v for m in _STOREY_RE.finditer(text) if (v := _to_int(m.group(1)))]
    if _HALF_STOREY_RE.search(text):
        storeys.append(1)
    units = [v for m in _UNIT_RE.finditer(text) if (v := _to_int(m.group(1)))]
    return (max(storeys) if storeys else None, max(units) if units else None)


# ------------------------------------------------------------------ the model

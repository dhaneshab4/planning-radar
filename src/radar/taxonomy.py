"""Turning 154 decision strings into labels a model can learn from.

The `Decision` column is free text entered by 31 planning authorities across
three decades of different case-management systems. It holds 154 distinct
values for what are really a handful of outcomes, and the noise is structural
rather than incidental:

* **Truncation at 25 characters.** `APPLICATION DECLARED INVA`,
  `GRANT RETENTION PERMISSIO`, `SPLIT DECISION(PERMISSION` and
  `WITHDRAWN ARTICLE 33 (NO` are not different outcomes from their full-length
  twins — some upstream system had a 25-char field. Matching on exact strings
  would split one class into two and quietly halve its training data.
* **Trailing padding.** `'Grant Permission              '` and
  `'Grant Permission'` are the same decision from different councils.
* **Four different legal processes in one column.** Permission decisions,
  Section 5 exemption declarations, extension-of-duration applications and
  administrative invalidations all land here. They are not comparable outcomes.

Two judgement calls determine whether everything downstream is meaningful.

**`CONDITIONAL` is a grant.** It is the single largest value in the dataset at
238,319 records — 47.5% of everything. In Irish planning practice "grant
permission subject to conditions" is the *normal* approval, not a hedge or a
partial refusal. Treating it as its own negative-ish class, or dropping it,
would discard nearly half the corpus and invert the base rate the model learns.

**Invalid, withdrawn and pending applications are excluded from training, not
counted as refusals.** An application declared invalid over a defective site
notice was never assessed on its planning merits; a withdrawn one was pulled by
the applicant. Folding those into "not granted" would train the model to
predict administrative mishaps and applicant cold feet, then report the result
to a resident as the likelihood their neighbour's extension gets refused. The
model must only ever learn from decisions an authority actually made on merit.

The mapping is a short ordered rule list rather than 154 hand-written entries,
because the combinations (`GRANT PERMISSION & REFUSE RETENTION`) multiply out
faster than anyone can enumerate. Rules are a fuzzy-matching risk, so the
safeguard is `test_taxonomy.py`: it asserts that every one of the 154 values
actually present in the feed resolves to a deliberate class, and fails if the
feed ever introduces one this file has not considered. Ordering matters and is
load-bearing — `REFUSE EXT. OF DURATION OF PERMISSION` contains "REFUSE" but is
a duration decision, so the duration rule must run first.
"""

from __future__ import annotations

import enum
import re


class Outcome(enum.StrEnum):
    """What an authority actually decided, on merit or otherwise."""

    GRANTED = "granted"
    """Permission granted, with or without conditions."""

    REFUSED = "refused"
    """Permission refused on merit."""

    SPLIT = "split"
    """Partly granted and partly refused — genuinely both, kept separate rather
    than forced into a binary that would misrepresent either half."""

    INVALID = "invalid"
    """Rejected on procedure (usually a defective site or newspaper notice)
    without ever being assessed."""

    WITHDRAWN = "withdrawn"
    """Pulled by the applicant, or deemed withdrawn for non-response."""

    DECLARATION = "declaration"
    """Section 5 exemption declarations and exemption certificates: a separate
    statutory question ("is this even development?") that shares the column."""

    DURATION = "duration"
    """Applications to extend the life of an existing permission. A decision
    about time, not about what may be built."""

    PROCEDURAL = "procedural"
    """Not an outcome: requests for further information, revised notices,
    compliance submissions, referrals, court quashings."""

    NO_DECISION = "no_decision"
    """Blank or N/A — most often an application still in progress."""

    UNMAPPED = "unmapped"
    """A value this module has never seen. Loud on purpose."""


#: Outcomes that reflect a planning authority weighing an application on its
#: merits. Only these may enter a training set for outcome prediction.
MERIT_OUTCOMES = frozenset({Outcome.GRANTED, Outcome.REFUSED, Outcome.SPLIT})


def normalise(value: str | None) -> str:
    """Upper-case, strip padding, collapse internal whitespace and punctuation.

    Councils write `GRANT PERM.`, `GRANT PERM`, and `Grant Perm .`. Periods are
    dropped rather than mapped because they never distinguish two outcomes.
    """
    if value is None:
        return ""
    text = re.sub(r"\s+", " ", str(value)).strip().upper()
    return text.replace(".", "").strip()


# Token groups. Written as substring probes because the 25-character truncation
# means the tail of a value is frequently missing — anchoring on the prefix is
# the only thing that survives it.
_GRANT = (
    "GRANT",
    "GRNT",
    "APPROVE",
    "APPROVAL",
    "APPROVED",
    "CONDITIONAL",
    "UNCONDITIONAL",
    "PERMISSION GRANTED",
    "GRANTED",
)
_REFUSE = ("REFUSE", "REFUSAL", "REFUSED", "DISAPPROVE", "REJECTED")


def _has(text: str, tokens) -> bool:
    return any(t in text for t in tokens)


#: Values the token rules get wrong, keyed by their normalised form. Kept small
#: and explicit: an override list that grows past a dozen entries means the
#: rules underneath it are wrong and should be rewritten instead of patched.
_OVERRIDES = {
    # "APPROVAL" is a grant token, so this reads as granted-and-refused. It is
    # an approval being refused.
    "REFUSE APPROVAL": Outcome.REFUSED,
    # Abbreviated to the point that neither GRANT nor REFUSE appears in full:
    # "GRNT AND REF PER., GRANT AND REF. RETENT" — granted and refused across
    # both permission and retention.
    "GRNT AND REF PER,GRANT AND REF RETENT": Outcome.SPLIT,
    # Three verbs, no conjunction: grant retention, refuse retention, refuse
    # permission.
    "GRANT RET REFUSE RET REFUSE PERM": Outcome.SPLIT,
    # A duration application withdrawn for non-response ("no AI recd"), which
    # the duration rule would otherwise claim.
    "EXT DUR NO AI RECD 1MTH WD": Outcome.WITHDRAWN,
}


def classify(decision: str | None) -> Outcome:
    """Map one raw `Decision` string to an outcome class.

    Rules are evaluated in order and the order is deliberate; see module
    docstring. Each branch names the values it is there to catch.
    """
    t = normalise(decision)

    if not t or t == "N/A":
        return Outcome.NO_DECISION

    # 0. Values the token rules demonstrably misread, checked before any of
    #    them. Placing this later does not work: an override for a withdrawn
    #    duration application never fires if the duration rule has already
    #    claimed it.
    if t in _OVERRIDES:
        return _OVERRIDES[t]

    # 1. Administrative invalidity, before anything else. `INVALID - SITE
    #    NOTICE` and the truncated `APPLICATION DECLARED INVA` land here.
    if "INVALID" in t or "DECLARED INVA" in t or "INVALIDATE" in t:
        return Outcome.INVALID

    # 2. Withdrawals, including `App withdrawn as no AI recd in 6 months` and
    #    the truncated `WITHDRAWN ARTICLE 33 (NO`. "WITHERED" is not a typo on
    #    my part — `Section 179A Derogation Withered` is in the feed.
    if "WITHDRAW" in t or "WITHERED" in t:
        return Outcome.WITHDRAWN

    # 3. Section 5 declarations and exemption certificates. Must precede the
    #    grant/refuse rules: `GRANT CERTIFICATE OF EXEMPTION` is not a planning
    #    permission, and `Declared Not Exempt` is not a refusal.
    if "EXEMPT" in t or t.startswith("S5 ") or "IS EXEMPTED DEVELOPMENT" in t:
        return Outcome.DECLARATION
    if "CANNOT DETERMINE" in t:
        return Outcome.DECLARATION

    # 4. Extension-of-duration decisions. Must precede grant/refuse for the
    #    same reason: `REFUSE EXT OF DURATION OF PERMISSION` contains REFUSE.
    if "DURATION" in t or "EXT DUR" in t or re.search(r"\bEXT\b.*\bPERM", t):
        return Outcome.DURATION

    # 5. Procedural steps that are not decisions at all.
    if _has(
        t,
        (
            "REQUEST",
            "CLARIFICATION",
            "ADDITIONAL INFORMATION",
            "REVISED DRAWINGS",
            "REVISED PUBLIC NOTICE",
            "REVISED NEWSPAPER",
            "COMPLIANCE",
            "PAC ",
            "FILE CLOSED",
            "QUASHED",
            "RETURNED APPLICATION",
            "PRECLUDED",
            "CANNOT BE CONSIDERED",
            "NO FEE",
            "REDIII",
            "TIME EXTENSION",
            "EXTENSION OF TIME",
            "REFERRED TO",
            "REPORT RETURNED",
            "DECISION TO BE MADE BY OTHER BODY",
            "ADDITIONS/REVISIONS",
            "S179A PROCESS COMPLETE",
            "FURTHER PARTICULARS",
        ),
    ):
        return Outcome.PROCEDURAL

    # 6. Genuinely mixed decisions: one element granted, another refused.
    #    Checked before the single-sided rules so `GRANT PERMISSION & REFUSE
    #    PERMISSION` is not silently recorded as a grant. A conjunction is
    #    required — two decisions need two things being decided. Without it,
    #    `REFUSE APPROVAL` reads as a split when it is simply a refusal.
    if "SPLIT DECISION" in t:
        return Outcome.SPLIT
    if _has(t, _GRANT) and _has(t, _REFUSE) and _has(t, ("&", " AND ", ",")):
        return Outcome.SPLIT

    if _has(t, _REFUSE):
        return Outcome.REFUSED
    if _has(t, _GRANT):
        return Outcome.GRANTED

    return Outcome.UNMAPPED


def is_merit_decision(decision: str | None) -> bool:
    """Whether this row may be used as a supervised training label."""
    return classify(decision) in MERIT_OUTCOMES


def binary_label(decision: str | None) -> int | None:
    """1 for refused, 0 for granted, None for anything not a clean binary.

    Refusal is the positive class because it is the minority event (~12.5%) and
    the one a resident is actually asking about. `SPLIT` returns None: it is a
    real outcome but not a binary one, and quietly assigning it to either side
    would corrupt the base rate the model calibrates against.
    """
    outcome = classify(decision)
    if outcome is Outcome.REFUSED:
        return 1
    if outcome is Outcome.GRANTED:
        return 0
    return None

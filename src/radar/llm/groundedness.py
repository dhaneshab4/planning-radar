"""Verifying that a generated summary only says what the record supports.

The harm model here is specific, which makes the checker specific too. A
summary that reads a little awkwardly costs nothing. A summary that says "you
have 14 days to object" when the window shut last Tuesday, or "a two storey
extension" when the application is for six, causes someone to act on a fact
that does not exist. Both of those failures are *numeric*, and numbers are the
one thing that can be checked exactly rather than approximately.

So the checker runs in two stages, cheapest and strictest first:

1. **Numeric grounding.** Every number, date and quantity in the generated text
   must appear in the evidence. This is a hard gate: it is deterministic, it
   has no threshold to tune, and it catches the class of error that actually
   hurts. A model that invents "35 units" where the record says 12 fails here
   with no ambiguity.

2. **Lexical support.** Remaining claims are checked for overlap with the
   evidence text. This is deliberately weak — it catches inventions like
   "granted permission" appearing where the record has no decision — and it is
   reported as a score rather than used as a gate, because a strict lexical
   threshold on paraphrased prose rejects correct summaries.

Stage 1 is the one that decides. Stage 2 informs.

An earlier design put a semantic similarity gate first and tuned its threshold
against a labelled set. That approach failed in the sibling project on this
machine: every threshold that admitted valid paraphrase also admitted at least
one confident invention, because paraphrase and fabrication are both
"semantically close" to the source. Checking numbers exactly sidesteps the
problem rather than tuning against it.

**Known limitation.** The check weakens as a record accumulates numbers. Of 200
sampled applications, 107 have six or more numbers in the description — large
mixed-use schemes cite site areas, sub-sector codes, plan references and unit
counts — and any small integer a model invents stands a fair chance of
appearing somewhere in that list. Measured against the adversarial evaluation
this accounts for essentially all of the residual 1.2% miss rate, and every
observed miss was on a long, number-dense description. It is a property of
exact matching rather than a bug, and the honest mitigation is that these are
also the applications where the fallback template is least readable — so the
gate is weakest exactly where the generated text is most valuable. That
trade-off is stated rather than hidden.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

#: Numbers as written in planning prose: 12, 1,200, 3.5, 12th, 2026.
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")

#: Models write "three storey" as readily as "3 storey", and an earlier version
#: of this checker saw only digits — so "thirty two-storey blocks" would have
#: passed unexamined. Word forms are normalised to digits before comparison.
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
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "hundred": 100,
    "single": 1,
    "double": 2,
}
_WORD_NUMBER_RE = re.compile(r"\b(" + "|".join(_WORD_NUMBERS) + r")\b", re.I)

#: Nouns that make a number a claim about the development's scale. These are
#: the numbers that must never ground against a date or a reference number: a
#: summary saying "9 storeys" must not be waved through because the month
#: happened to be 09.
_QUANTITY_NOUNS = (
    r"stor(?:e?y|ies)|floors?|units?|apartments?|flats?|dwellings?|houses?|"
    r"bedrooms?|beds?|blocks?|metres?|m2|sq\.?\s*m|hectares?|spaces?|"
    r"turbines?|panels?|classrooms?|storeys"
)
#: One optional intervening number is allowed between the count and the noun,
#: because "3 no. two-storey blocks" and "thirty two-storey blocks" both put a
#: second number in the way. Without it the outer count is never captured as a
#: quantity, and "thirty" then grounded against the 30 in a received date of
#: 2026-07-30 — a fabricated scale claim validated by a day of the month.
_NUM_ALT = rf"\d[\d,]*(?:\.\d+)?|{'|'.join(_WORD_NUMBERS)}"
_QUANTITY_RE = re.compile(
    rf"({_NUM_ALT})[\s\-]*(?:no\.?\s*)?(?:(?:{_NUM_ALT})[\s\-]*)?"
    rf"(?:{_QUANTITY_NOUNS})",
    re.I,
)

#: Tokens that carry a factual commitment about the application's status. If
#: the summary uses one, the evidence must support it.
_STATUS_TERMS = {
    "granted",
    "refused",
    "approved",
    "rejected",
    "withdrawn",
    "invalid",
    "appealed",
    "decided",
}

#: Status claims are checked against these fields only, never against the
#: description. In Irish planning "refuse" is household waste: a description
#: mentioning "refuse storage" — a bin store — contains the stem "refus" and
#: was validating summaries that claimed permission had been refused. The
#: adversarial eval caught this at a 66% detection rate for invented refusals
#: while everything else scored above 98%.
_STATUS_FIELDS = ("decision", "status", "appeal_status", "decision_date")

#: Words that are numbers but never facts about the development.
_STOPNUMBERS = {"1", "2"}  # ordinals in "1." / "2." list markers


@dataclass
class Claim:
    """One checkable assertion pulled out of the generated text."""

    text: str
    numbers: list[str] = field(default_factory=list)
    quantities: list[str] = field(default_factory=list)
    """Numbers attached to a scale noun — "6 storeys", "24 flats". Held apart
    because they are checked against a stricter set of sources."""
    status_terms: list[str] = field(default_factory=list)


@dataclass
class GroundednessResult:
    """Whether a summary may be shown, and why not if not."""

    grounded: bool
    unsupported_numbers: list[str] = field(default_factory=list)
    unsupported_status: list[str] = field(default_factory=list)
    lexical_support: float = 0.0
    claims_checked: int = 0

    @property
    def reason(self) -> str:
        if self.grounded:
            return "all numeric and status claims trace to the record"
        parts = []
        if self.unsupported_numbers:
            parts.append(f"numbers not in the record: {', '.join(self.unsupported_numbers)}")
        if self.unsupported_status:
            parts.append(f"unsupported status claims: {', '.join(self.unsupported_status)}")
        return "; ".join(parts)


def normalise_number(token: str) -> str:
    """Strip separators and resolve word forms, so "1,200", "1200" and
    "twelve" all compare as they should."""
    token = token.strip().lower()
    if token in _WORD_NUMBERS:
        return str(_WORD_NUMBERS[token])
    token = token.replace(",", "").rstrip(".")
    if token.endswith(".0"):
        token = token[:-2]
    return token


def evidence_text(evidence: dict) -> str:
    """Flatten an evidence dict into searchable text."""
    return " ".join(str(v) for v in evidence.values() if v is not None)


def evidence_numbers(evidence: dict) -> set[str]:
    """Every number the record contains, including inside dates.

    Dates are decomposed as well as kept whole: "2026-09-03" contributes
    "2026", "09", "9", "03" and "3", so a summary writing "3 September 2026"
    grounds correctly without the checker having to parse prose dates.

    This set is deliberately permissive and must not be used for quantities —
    see `quantity_numbers`.
    """
    text = evidence_text(evidence)
    numbers = {normalise_number(m) for m in _NUMBER_RE.findall(text)}
    # Word forms too: a record saying "two storey" must ground a summary that
    # says "2 storey", and vice versa.
    numbers |= {normalise_number(m) for m in _WORD_NUMBER_RE.findall(text)}
    for part in re.findall(r"\d+", text):
        numbers.add(part)
        numbers.add(part.lstrip("0") or "0")
    return numbers


#: Fields whose digits describe the development itself. Everything else —
#: dates, the application reference, the Eircode — is excluded, because those
#: contribute stray digits that whitelist quantities they have nothing to do
#: with. Observed live: an Eircode of D08R3K0 and a month of 09 between them
#: admitted 0, 3, 8 and 9, so a claim of "9 storeys" would have grounded
#: against a date.
#: `address` is deliberately absent. It was included at first so that "3
#: Sandford Gardens" would ground, but "Dublin 8, D08R3K0" then admitted 8 as a
#: storey count — the same class of false negative the date exclusion was meant
#: to close. It is not needed: an address number is not followed by a scale
#: noun, so it is checked as a general number against the permissive set and
#: grounds there.
_QUANTITY_FIELDS = ("description", "residential_units")


def quantity_numbers(evidence: dict) -> set[str]:
    """Numbers that may legitimately back a claim about scale."""
    parts = [str(evidence.get(f)) for f in _QUANTITY_FIELDS if evidence.get(f) is not None]
    text = " ".join(parts)
    numbers = {normalise_number(m) for m in _NUMBER_RE.findall(text)}
    numbers |= {normalise_number(m) for m in _WORD_NUMBER_RE.findall(text)}
    return numbers


#: Abbreviations whose full stop is not a sentence end. "3 no. apartments" is
#: the standard Irish phrasing, and a naive split on ". " cut it into "3 no."
#: and "apartments...", severing every quantity from its noun and silently
#: skipping the check that matters most.
_ABBREVIATIONS = (
    "no",
    "nos",
    "reg",
    "ref",
    "sq",
    "approx",
    "incl",
    "est",
    "max",
    "min",
    "st",
    "rd",
    "ave",
    "co",
)
_PROTECT_RE = re.compile(rf"\b({'|'.join(_ABBREVIATIONS)})\.\s", re.I)
#: One-dot leader: a character that is not a full stop, so the splitter ignores
#: it, and is restored afterwards. A null byte was used first, which made the
#: module unimportable.
_SENTINEL = "․"


def split_sentences(text: str) -> list[str]:
    """Sentence split that survives planning abbreviations."""
    protected = _PROTECT_RE.sub(lambda m: f"{m.group(1)}{_SENTINEL} ", text.strip())
    parts = re.split(r"(?<=[.!?])\s+", protected)
    return [p.replace(_SENTINEL, ".").strip() for p in parts if p.strip()]


def extract_claims(summary: str) -> list[Claim]:
    """Split a summary into sentence-level claims with their commitments."""
    claims = []
    for sentence in split_sentences(summary):
        # Word-numbers are collected as general numbers as well as quantities.
        # "Thirty two-storey blocks" captures only "two" as a quantity, because
        # "Thirty" is followed by another number rather than a scale noun — so
        # without this the invented thirty was never examined at all.
        numbers = [normalise_number(n) for n in _NUMBER_RE.findall(sentence)]
        numbers += [normalise_number(w) for w in _WORD_NUMBER_RE.findall(sentence)]
        quantities = [normalise_number(m.group(1)) for m in _QUANTITY_RE.finditer(sentence)]
        status = [w for w in _STATUS_TERMS if re.search(rf"\b{w}\b", sentence, re.I)]
        claims.append(
            Claim(text=sentence, numbers=numbers, quantities=quantities, status_terms=status)
        )
    return claims


def check(
    summary: str, evidence: dict, allowed_numbers: set[str] | None = None
) -> GroundednessResult:
    """Verify a summary against one application's evidence.

    `allowed_numbers` admits values the system computed itself rather than read
    from the record — the days-remaining countdown, most importantly. That
    number is derived by `Application.days_left`, is not present in the source
    row, and would otherwise be flagged as an invention.
    """
    allowed = {normalise_number(a) for a in (allowed_numbers or set())}
    known = evidence_numbers(evidence) | allowed
    # Quantities are held to the stricter set: a storey count may not ground
    # against a month, a year or a reference number.
    known_quantities = quantity_numbers(evidence) | allowed
    status_text = " ".join(
        str(evidence.get(f)) for f in _STATUS_FIELDS if evidence.get(f) is not None
    ).lower()
    description = str(evidence.get("description") or "").lower()

    claims = extract_claims(summary)
    bad_numbers, bad_status = [], []
    for claim in claims:
        quantities = set(claim.quantities)
        for number in quantities:
            if number not in known_quantities:
                bad_numbers.append(number)
        for number in claim.numbers:
            if number in _STOPNUMBERS or number in quantities:
                continue
            if number not in known:
                bad_numbers.append(number)
        for term in claim.status_terms:
            if not _status_supported(term, status_text, description):
                bad_status.append(term)

    support = _lexical_support(summary, evidence_text(evidence).lower())
    return GroundednessResult(
        grounded=not bad_numbers and not bad_status,
        unsupported_numbers=sorted(set(bad_numbers)),
        unsupported_status=sorted(set(bad_status)),
        lexical_support=support,
        claims_checked=len(claims),
    )


def _status_supported(term: str, status_text: str, description: str) -> bool:
    """Whether a status word in a summary is backed by the record.

    Two routes, and the asymmetry between them is the point.

    *Stem match against the status fields.* "granted" is supported by a
    Decision of "GRANT PERMISSION", so the stem is what matters there.

    *Exact word match against the description.* Descriptions constantly
    reference a previous permission — "CHANGE OF HOUSE TYPE GRANTED UNDER
    PLANNING REF 05/123" — and a summary echoing that is not inventing a
    decision. Stem matching here would be too loose: in Irish planning "refuse"
    means household waste, so a description mentioning "refuse storage" shares
    the stem "refus" with "refused" and would validate a fabricated refusal.
    Requiring the exact inflected word keeps "granted" and rejects that,
    because "refuse" is not "refused".
    """
    stem = term.rstrip("ed").rstrip("n").lower()
    if stem and stem in status_text:
        return True
    return re.search(rf"\b{re.escape(term)}\b", description) is not None


def _lexical_support(summary: str, ev_text: str) -> float:
    """Share of the summary's content words that appear in the evidence.

    Reported, never gated on. Valid summaries routinely score low because
    plain-English rewriting is the entire point — "a block of flats" shares no
    words with "apartments" — so a threshold here would reject the good output
    along with the bad.
    """
    words = {w for w in re.findall(r"[a-z]{4,}", summary.lower())}
    if not words:
        return 1.0
    common = {
        "that",
        "this",
        "with",
        "from",
        "have",
        "will",
        "been",
        "than",
        "your",
        "they",
        "there",
        "which",
        "would",
        "could",
        "about",
        "days",
        "close",
        "object",
        "objection",
        "application",
        "planning",
    }
    content = words - common
    if not content:
        return 1.0
    return len([w for w in content if w in ev_text]) / len(content)

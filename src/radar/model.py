"""The canonical planning application, and the deadline arithmetic on it.

Records come from the national planning database (see `sources.npadb`), which
covers every planning authority under one schema. That spares this model the
job of reconciling four councils' incompatible CSV headers, and leaves it a
harder one: getting the dates right.

The system's whole promise is "you have N days left to object". N is wrong in
two directions if this file is careless. Counting from the date an application
entered the feed rather than the date the authority *received* it overstates the
remaining time by a median of 47 days — longer than the window itself. Treating an
unknown received date as "no deadline" silently converts a live application
into an expired one. Both failures are quiet and both cause the specific harm
this product exists to prevent, so the deadline is computed from `received`
only, and an absent `received` yields None rather than a number.

`decision` is deliberately a free string rather than an enum. Authorities use
"GRANT PERMISSION", "Granted", "CONDITIONAL", "Refuse" and blanks, and
collapsing that into a tidy enum in the model layer would silently discard the
distinction between *refused* and *not yet decided* — which is exactly the
distinction a resident needs.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field

#: Statutory window for third-party observations on a planning application in
#: Ireland: five weeks from the date the application is received by the
#: authority. Getting this wrong is the most harmful thing this system could do,
#: so it is a named constant with a citation rather than a magic number.
#: Planning and Development Regulations 2001, art. 29.
OBSERVATION_WINDOW_DAYS = 35


@dataclass(frozen=True)
class Application:
    """One planning application, normalised across councils."""

    source: str
    """Which council feed this came from — provenance is never dropped."""

    reference: str
    """The council's own application reference, as published."""

    address: str
    description: str
    """Free prose written by the applicant. The material the LLM works on."""

    received: dt.date | None
    status: str | None = None
    decision: str | None = None
    appeal_status: str | None = None

    latitude: float | None = None
    longitude: float | None = None

    residential_units: int | None = None
    application_type: str | None = None
    detail_url: str | None = None

    decision_date: dt.date | None = None
    decision_due: dt.date | None = None

    first_published: dt.date | None = None
    """When this record reached the public feed, which is not when it was
    received. The gap between the two is the reason this product is useful and
    the reason its deadlines must never be derived from this field."""

    raw: dict = field(default_factory=dict, repr=False)
    """The untouched source row, kept so a summary can always be traced back."""

    @property
    def key(self) -> str:
        """Stable identity: council plus its own reference.

        References are only unique within a council — Cork and Galway both issue
        numbers like 24/12345 — so the source has to be part of the key.
        """
        return f"{self.source}:{self.reference}"

    @property
    def observation_deadline(self) -> dt.date | None:
        """Last date a third party may lodge an observation.

        None when the received date is unknown, which is not the same as "no
        deadline" and must not be rendered as one.
        """
        if self.received is None:
            return None
        return self.received + dt.timedelta(days=OBSERVATION_WINDOW_DAYS)

    def days_left(self, today: dt.date | None = None) -> int | None:
        if self.observation_deadline is None:
            return None
        return (self.observation_deadline - (today or dt.date.today())).days

    def is_open_for_observations(self, today: dt.date | None = None) -> bool:
        """Whether an observation can still be lodged.

        Takes `today` so that callers and tests can be deterministic. It is a
        method rather than a property because a property that silently reads
        the system clock is the kind of thing that passes every test at
        midnight and fails in production the next morning.
        """
        left = self.days_left(today)
        return left is not None and left >= 0

    @property
    def publication_lag_days(self) -> int | None:
        """Days between the authority receiving this and it becoming public.

        Named for what it measures: the gap before a record entered *this
        national dataset*. That is not the same as when the public could first
        learn of the application — councils publish on their own portals
        sooner — and the feed is batch-loaded, with four distinct load dates in
        its history. Across applications received since the feed launched the
        median is 47 days against a 35-day window.

        Surfaced rather than buried, because it is the honest caveat on every
        deadline this system reports.
        """
        if self.received is None or self.first_published is None:
            return None
        return (self.first_published - self.received).days

    @property
    def has_coordinates(self) -> bool:
        return self.latitude is not None and self.longitude is not None

    def evidence(self) -> dict:
        """The fields a generated summary is allowed to rest on.

        Anything the model says has to be checkable against this, and nothing
        here is inferred — it is all as published.
        """
        return {
            "reference": self.reference,
            "council": self.source,
            "address": self.address,
            "description": self.description,
            "received": self.received.isoformat() if self.received else None,
            "status": self.status,
            "decision": self.decision,
            "decision_date": self.decision_date.isoformat() if self.decision_date else None,
            "decision_due": self.decision_due.isoformat() if self.decision_due else None,
            "appeal_status": self.appeal_status,
            "residential_units": self.residential_units,
            "application_type": self.application_type,
        }


# ------------------------------------------------------------------ parsing
_DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d", "%d %b %Y", "%Y-%m-%dT%H:%M:%S")


def parse_date(value: str | None) -> dt.date | None:
    """Parse a council date, or return None rather than guessing.

    Four publishers, at least four formats. A wrong date here becomes a wrong
    objection deadline, so an unrecognised value fails to None and is reported
    as unknown instead of being coerced into something plausible.
    """
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    for fmt in _DATE_FORMATS:
        try:
            return dt.datetime.strptime(text[: len(fmt) + 6], fmt).date()
        except ValueError:
            continue
    return None


def parse_float(value: str | None) -> float | None:
    try:
        f = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    # Councils publish 0 or 0.0 for "we did not record this". Treating that as
    # a real coordinate puts every such application in the Gulf of Guinea.
    return None if f == 0 else f


def parse_int(value: str | None) -> int | None:
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None


def clean_text(value: str | None) -> str:
    """Collapse the whitespace councils embed in free-text fields."""
    if not value:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()

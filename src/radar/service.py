"""Address in, answer out — the layer a person actually touches.

Everything else in this project is machinery; this is the part that has to be
honest. It answers two questions — what is proposed near here, and how long is
left to object — and it has to answer them without overstating what it knows.

Three things it deliberately does not do:

**It does not hide the abstentions.** When the risk model declines to score an
application, that application still appears with its deadline. A missing
probability is not a reason to hide a development from someone who lives beside
it, and quietly dropping it would make the list look cleaner than the evidence
is.

**It does not present the search radius as a boundary.** "Nothing within 1km"
is not "nothing that affects you", so the radius is reported alongside the
result rather than implied by it.

**It does not smooth over dataset lag.** The national feed is batch-loaded, and
64% of recent applications entered it only after their objection window had
closed. Where that gap is large enough to matter it is stated on the finding,
and it is described as this dataset's lag rather than as the council's — their
own portal publishes sooner, and overstating the delay would be its own
inaccuracy.
"""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass, field

import httpx

from radar.model import OBSERVATION_WINDOW_DAYS, Application
from radar.risk.predict import RiskAssessment, RiskModel
from radar.sources.npadb import NPADB

log = logging.getLogger("radar.service")

USER_AGENT = "planning-radar/0.1 (portfolio project; contact via repository)"

#: Wide enough to catch a development across a main road, narrow enough that a
#: city-centre query does not return the whole borough.
DEFAULT_RADIUS_M = 1500

#: Below this the publication lag is unremarkable; above it, the applicant had
#: a meaningful head start and the reader should be told.
NOTABLE_LAG_DAYS = 14


@dataclass(frozen=True)
class Location:
    """A resolved place, with the provenance of how it was resolved."""

    query: str
    latitude: float
    longitude: float
    display_name: str
    source: str


@dataclass
class Finding:
    """One nearby application, with its deadline and — sometimes — its risk."""

    application: Application
    risk: RiskAssessment | None
    today: dt.date = field(default_factory=dt.date.today)
    """The date the countdown is measured from.

    Carried explicitly rather than read from the clock inside `days_left`. The
    first version of this class did the latter, and its tests passed only on
    the day they were written — expected and actual both moved with the clock,
    so the arithmetic was never actually checked.
    """

    facts: object | None = None
    """Structured facts from the distilled extractor, when one is trained.

    Typed loosely on purpose: importing StudentPrediction here would drag torch
    and transformers into every import of this module, including the CLI paths
    that never touch a model.
    """

    @property
    def days_left(self) -> int | None:
        return self.application.days_left(self.today)

    @property
    def open(self) -> bool:
        left = self.days_left
        return left is not None and left >= 0

    @property
    def urgent(self) -> bool:
        """Closing within a week — and not already closed.

        The lower bound is load-bearing. Without it every expired application
        counts as urgent, and with `--all` the headline read "475 close within
        a week — the soonest in -2716 days".
        """
        left = self.days_left
        return left is not None and 0 <= left <= 7

    def facts_sentence(self) -> str | None:
        """The structured facts as one line, or None when nothing is known.

        Only states what was actually extracted. A missing storey count means
        the description never gave one, which is not the same as one storey.
        """
        f = self.facts
        if f is None:
            return None
        parts = [str(getattr(f, "category", "")).replace("_", " ")]
        if getattr(f, "storeys", None):
            parts.append(f"{f.storeys} storey{'s' if f.storeys != 1 else ''}")
        if getattr(f, "dwelling_units", None):
            parts.append(f"{f.dwelling_units} unit{'s' if f.dwelling_units != 1 else ''}")
        if getattr(f, "involves_demolition", False):
            parts.append("involves demolition")
        if getattr(f, "is_retention", False):
            parts.append("already built (retention)")
        if getattr(f, "protected_structure", False):
            parts.append("protected structure")
        parts = [p for p in parts if p]
        return " · ".join(parts) if parts else None

    def deadline_sentence(self) -> str:
        left = self.days_left
        if left is None:
            return "No received date published, so the objection deadline is unknown."
        if left < 0:
            return "The observation period has closed."
        deadline = self.application.observation_deadline
        when = "today" if left == 0 else f"in {left} day{'s' if left != 1 else ''}"
        lag = self.application.publication_lag_days
        note = ""
        if lag is not None and lag >= NOTABLE_LAG_DAYS:
            # State the arithmetic rather than characterising it. An earlier
            # version said "most of the window had already passed" for every
            # lag over 14 days, which is simply untrue at 17 of 35.
            remaining = max(OBSERVATION_WINDOW_DAYS - lag, 0)
            # "this dataset", not "the public data". The council's own portal
            # publishes sooner; this measures the national aggregate's lag.
            note = (
                f" It entered this national dataset {lag} days after the council "
                f"received it, leaving {remaining} of the "
                f"{OBSERVATION_WINDOW_DAYS} days."
            )
        return f"Observations close {when}, on {deadline:%-d %B %Y}.{note}"


@dataclass
class RadarResult:
    """Everything found for one query, including what was not answerable."""

    location: Location
    radius_m: int
    findings: list[Finding] = field(default_factory=list)
    searched_at: dt.date = field(default_factory=dt.date.today)
    only_open: bool = True
    """Whether the retrieval was filtered to the statutory window. The headline
    must not describe an unfiltered result as 'still open for observations'."""

    @property
    def urgent(self) -> list[Finding]:
        return [f for f in self.findings if f.urgent]

    @property
    def scored(self) -> list[Finding]:
        return [f for f in self.findings if f.risk and not f.risk.abstained]

    def headline(self) -> str:
        n = len(self.findings)
        if n == 0:
            return (
                f"No planning applications are open for observations within "
                f"{self.radius_m}m of {self.location.display_name}. That is not "
                f"the same as nothing being proposed nearby — try a wider radius."
            )

        still_open = [f for f in self.findings if f.open]
        if self.only_open:
            line = (
                f"{n} application{'s' if n != 1 else ''} near "
                f"{self.location.display_name} {'are' if n != 1 else 'is'} still open "
                f"for observations."
            )
        else:
            # Must not claim these are open: with --all most of them are not.
            line = (
                f"{n} application{'s' if n != 1 else ''} near "
                f"{self.location.display_name}, of which {len(still_open)} "
                f"{'are' if len(still_open) != 1 else 'is'} still open for observations."
            )

        urgent = self.urgent
        if urgent:
            soonest = min(f.days_left for f in urgent)
            # Pluralisation was fixed in deadline_sentence and missed here, so
            # the headline read "the soonest in 1 days".
            when = "today" if soonest == 0 else f"in {soonest} day{'s' if soonest != 1 else ''}"
            line += f" {len(urgent)} close within a week — the soonest {when}."
        return line


#: A geocoder answer this coarse is not a location. ArcGIS resolves anything it
#: cannot parse to the country centroid and returns it with score 100 and
#: `Addr_type=Locality`, so neither of those fields distinguishes it — the
#: giveaway is that the address it hands back is the bare country token.
#:
#: This mattered more than it sounds. A query of " " or "." returned HTTP 200,
#: a location called "IRL" at 53.176,-8.146 — a field in County Galway — and
#: "0 applications near you". For a product whose entire promise is "what is
#: being built near me", a reader takes that as "nothing near you, you are
#: fine". It meant "I did not understand your query", which is a different
#: sentence and the one this project is supposed to say out loud.
COUNTRY_LEVEL = {"irl", "ireland", "ie", "éire", "eire"}


def _searchable(query: str) -> str | None:
    """The query, or None if there is nothing in it to search for.

    Checked before any network call: whitespace, punctuation and control
    characters are not a place name, and asking a geocoder to interpret them
    is how you get a country centroid back.
    """
    cleaned = " ".join((query or "").replace("\x00", " ").split())
    return cleaned if any(ch.isalnum() for ch in cleaned) else None


def geocode(query: str, client: httpx.Client | None = None) -> Location | None:
    """Resolve a place name to coordinates, trying OSM then ArcGIS.

    Two providers because a single geocoder failing means the whole product
    fails, and they disagree in useful ways — Nominatim is better on Irish
    townlands, ArcGIS on Eircodes.

    Returns None rather than a guess. A wrong location is worse than no
    location here: every deadline and every distance downstream is computed
    from it.
    """
    searchable = _searchable(query)
    if searchable is None:
        return None
    query = searchable
    own = client is None
    client = client or httpx.Client(
        follow_redirects=True, timeout=25, headers={"User-Agent": USER_AGENT}
    )
    try:
        try:
            r = client.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": query, "format": "json", "limit": 1, "countrycodes": "ie"},
            )
            hits = r.json()
            if hits:
                h = hits[0]
                return Location(
                    query,
                    float(h["lat"]),
                    float(h["lon"]),
                    h["display_name"].split(",")[0],
                    "nominatim",
                )
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            log.warning("nominatim failed for %r: %s", query, exc)

        try:
            r = client.get(
                "https://geocode.arcgis.com/arcgis/rest/services/World/"
                "GeocodeServer/findAddressCandidates",
                params={"SingleLine": query, "f": "json", "maxLocations": 1, "countryCode": "IRL"},
            )
            cands = r.json().get("candidates", [])
            if cands:
                c = cands[0]
                address = str(c.get("address") or "")
                if address.strip().lower() in COUNTRY_LEVEL:
                    log.info("arcgis returned a country-level match for %r — rejected", query)
                    return None
                return Location(query, c["location"]["y"], c["location"]["x"], address, "arcgis")
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            log.warning("arcgis geocode failed for %r: %s", query, exc)
        return None
    finally:
        if own:
            client.close()


class Radar:
    """The assembled product: geocode, retrieve, score."""

    def __init__(self, risk: RiskModel | None = None, extractor=None):
        # Both models are optional so the deadline half of the product still
        # works on a machine where nobody has trained either.
        self.extractor = extractor
        if extractor is None:
            self.extractor = _load_extractor()
        self.risk = risk
        if risk is None:
            try:
                self.risk = RiskModel()
            except FileNotFoundError:
                log.warning("no risk model found; deadlines only, no probabilities")

    def search(
        self, address: str, radius_m: int = DEFAULT_RADIUS_M, only_open: bool = True
    ) -> RadarResult | None:
        location = geocode(address)
        if location is None:
            log.error("could not geocode %r", address)
            return None
        return self.at(location, radius_m, only_open=only_open)

    def _extract(self, descriptions: list[str]) -> list[object | None]:
        """Batch-extract structured facts, or a list of Nones if unavailable.

        Batched in one call rather than per application: the whole point of the
        distilled student is that a page of results costs one forward pass over
        a batch instead of a page of sequential LLM calls.
        """
        if self.extractor is None or not descriptions:
            return [None] * len(descriptions)
        try:
            return list(self.extractor.predict(descriptions))
        except Exception as exc:
            log.warning("extraction failed (%s); continuing without facts", exc)
            return [None] * len(descriptions)

    def at(
        self,
        location: Location,
        radius_m: int = DEFAULT_RADIUS_M,
        only_open: bool = True,
    ) -> RadarResult:
        """Retrieve and score applications near `location`.

        `only_open` filters to the statutory window server-side. Turning it off
        answers a different and also reasonable question — "what has been
        proposed around here recently" — but it is not the default, because a
        list mixing live deadlines with expired ones invites acting on one that
        has already closed.
        """
        near = (location.latitude, location.longitude)
        with NPADB() as db:
            if only_open:
                apps, _ = db.open_for_observations(near=near, radius_m=radius_m)
            else:
                apps, _ = db.fetch(near=near, radius_m=radius_m, limit=500)
        today = dt.date.today()
        facts = self._extract([a.description for a in apps])
        findings = [
            Finding(
                application=a,
                risk=self.risk.assess(a) if self.risk else None,
                today=today,
                facts=fact,
            )
            for a, fact in zip(apps, facts, strict=True)
        ]
        # Soonest deadline first: the ordering that matches what the reader has
        # to do about it. Risk ranking would bury a low-risk application closing
        # tomorrow beneath a contentious one with a month to run.
        findings.sort(key=lambda f: (f.days_left is None, f.days_left))
        return RadarResult(
            location=location, radius_m=radius_m, findings=findings, only_open=only_open
        )


def _load_extractor():
    """Load the distilled extractor if it has been trained, else None.

    Imported lazily and failures are swallowed deliberately: torch is a heavy
    optional dependency, and a missing student must degrade the output rather
    than break a query about a legal deadline.
    """
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "data" / "models" / "student"
    if not (path / "student.pt").exists():
        return None
    try:
        from radar.extract.student import Student

        return Student.load(path)
    except Exception as exc:  # torch missing, checkpoint mismatch, anything
        log.warning("extractor present but unusable (%s); continuing without it", exc)
        return None


def render(result: RadarResult, limit: int = 8) -> str:
    """Plain-text report — the reference rendering of a result."""
    lines = [result.headline(), ""]
    for f in result.findings[:limit]:
        a = f.application
        lines.append(f"{a.reference} — {a.address}" if a.address else a.reference)
        lines.append(f"    {a.description[:180]}")
        lines.append(f"    {f.deadline_sentence()}")
        if f.risk:
            # summary() already renders the abstention case as "No estimate: ...",
            # so both paths are the same call.
            lines.append(f"    {f.risk.summary()}")
        lines.append(f"    Source: {a.source}" + (f" — {a.detail_url}" if a.detail_url else ""))
        lines.append("")
    if len(result.findings) > limit:
        lines.append(f"... and {len(result.findings) - limit} more.")
    return "\n".join(lines)

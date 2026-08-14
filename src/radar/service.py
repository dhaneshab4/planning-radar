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

**It does not smooth over publication lag.** An application received 20 days
ago and published today has 15 of its 35 days left, and saying "15 days" alone
implies the system could have told you sooner. Where the lag is large enough to
matter it is stated.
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
            note = (
                f" It reached the public data {lag} days after the council "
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
            line += (
                f" {len(urgent)} close within a week — the soonest "
                f"{'today' if soonest == 0 else f'in {soonest} days'}."
            )
        return line


def geocode(query: str, client: httpx.Client | None = None) -> Location | None:
    """Resolve a place name to coordinates, trying OSM then ArcGIS.

    Two providers because a single geocoder failing means the whole product
    fails, and they disagree in useful ways — Nominatim is better on Irish
    townlands, ArcGIS on Eircodes.
    """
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
                return Location(
                    query, c["location"]["y"], c["location"]["x"], c["address"], "arcgis"
                )
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            log.warning("arcgis geocode failed for %r: %s", query, exc)
        return None
    finally:
        if own:
            client.close()


class Radar:
    """The assembled product: geocode, retrieve, score."""

    def __init__(self, risk: RiskModel | None = None):
        # The risk model is optional so the deadline half of the product still
        # works on a machine where nobody has trained one yet.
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
        findings = [
            Finding(application=a, risk=self.risk.assess(a) if self.risk else None, today=today)
            for a in apps
        ]
        # Soonest deadline first: the ordering that matches what the reader has
        # to do about it. Risk ranking would bury a low-risk application closing
        # tomorrow beneath a contentious one with a month to run.
        findings.sort(key=lambda f: (f.days_left is None, f.days_left))
        return RadarResult(
            location=location, radius_m=radius_m, findings=findings, only_open=only_open
        )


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

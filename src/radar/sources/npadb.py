"""The National Planning Application Database, queried live.

This module exists because the obvious approach failed. The first version of
this project read four councils' open-data CSV dumps from data.gov.ie. They
share a domain and almost no schema: Cork ships `ApplicationNumber`, Dún
Laoghaire-Rathdown ships `Plan_Ref` and a `Descrptn` field misspelled in the
published header. Two of the four had not been refreshed in years. The one that
data.gov.ie reported as "updated yesterday" turned out to have a catalogue
record touched daily and a newest application 262 days old — the *record* was
fresh, the *data* was not. A deadline product built on that would have told
people they had time to object to applications decided last winter.

The national database solves all of it at once: every planning authority, one
schema, ~502,000 applications, and a `ReceivedDate` that reaches to within days
of today. It is an ArcGIS feature service, so filtering happens server-side —
"applications within 2km of here, received in the last five weeks" is one
request, not a 500,000-row download filtered locally.

Two properties of this feed drive the whole design:

**`ETL_DATE` is a batch stamp, and it is not a publication date.** The feed has
four distinct load dates in its entire history, each loading tens of thousands
of rows. So the gap between `ReceivedDate` and `ETL_DATE` measures how stale
this aggregate is, not how quickly the public could learn of a development —
council eplanning portals carry applications sooner.

The first measurement of that gap was wrong, and the way it was wrong is worth
recording. Sampling the 2,000 most recent applications by receipt date gave a
median of 18 days, which looked reassuring. But sorting by receipt date and
taking the newest selects exactly the rows most recently loaded. Measured across
every application received since the feed launched, the median is 47 days and
64% arrived after their 35-day window had already closed.

That is why `days_left` is computed from `ReceivedDate` and never from
`ETL_DATE`: using the latter would overstate the remaining time by more than
the window itself.

**Dates arrive as epoch milliseconds and some are null.** A null received date
is not "no deadline", and this module refuses to invent one.
"""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass

import httpx

from radar.model import Application, clean_text

log = logging.getLogger("radar")

#: The layer Westmeath County Council registered on data.gov.ie, which despite
#: the publisher is national in scope — the first row returned is a Wicklow
#: application. Held as a constant because it is the single point of failure
#: for the entire system and deserves to be visible as one.
SERVICE = (
    "https://services.arcgis.com/NzlPQPKn5QF9v2US/arcgis/rest/services/"
    "IrishPlanningApplications/FeatureServer/0"
)

#: ArcGIS silently caps every response. Ask for more than the service's
#: maxRecordCount and it returns the cap with `exceededTransferLimit`, which is
#: easy to mistake for "that is all the data". Pagination below is not optional.
PAGE = 1000

#: Fields read into the canonical model. Requesting `*` also drags in the
#: applicant's name and home address for every record. That is personal data
#: this product has no use for — it answers questions about developments, not
#: about people — so it is never requested in the first place.
FIELDS = [
    "OBJECTID",
    "PlanningAuthority",
    "ApplicationNumber",
    "DevelopmentDescription",
    "DevelopmentAddress",
    "DevelopmentPostcode",
    "ApplicationStatus",
    "ApplicationType",
    "Decision",
    "NumResidentialUnits",
    "AreaofSite",
    "FloorArea",
    "OneOffHouse",
    "ReceivedDate",
    "DecisionDate",
    "DecisionDueDate",
    "GrantDate",
    "WithdrawnDate",
    "AppealStatus",
    "AppealDecision",
    "AppealRefNumber",
    "LinkAppDetails",
    "ETL_DATE",
]


def _deduplicate(apps: list[Application]) -> list[Application]:
    """Collapse repeated application references, keeping the newest record.

    The feed carries the same application under two OBJECTIDs 508 times across
    501,895 records — WEB2875/26 in Dublin City is one, filed identically under
    181882 and 180479. Rare, but visible: a resident shown the same proposal
    twice reasonably concludes the tool is broken.

    The higher OBJECTID wins because these are append-ordered, so the later row
    is the more recently loaded one. Where the twins disagree — 150 of the 384
    duplicated references do, usually "Granted (Conditional)" against "Granted
    (Unconditional)" — that makes the newer record authoritative rather than
    picking arbitrarily.
    """
    best: dict[str, Application] = {}
    for a in apps:
        seen = best.get(a.key)
        if seen is None or (a.raw.get("OBJECTID") or 0) > (seen.raw.get("OBJECTID") or 0):
            best[a.key] = a
    if len(best) < len(apps):
        log.info("deduplicated %d repeated references", len(apps) - len(best))
    return list(best.values())


def _epoch_to_date(value) -> dt.date | None:
    """ArcGIS dates are epoch milliseconds, UTC, or null."""
    if value is None:
        return None
    try:
        return dt.datetime.fromtimestamp(value / 1000, dt.UTC).date()
    except (TypeError, ValueError, OSError):
        return None


@dataclass(frozen=True)
class FeedReport:
    """What the fetch actually saw, so staleness is never silent."""

    requested: str
    returned: int
    with_received_date: int
    with_coordinates: int
    newest_received: dt.date | None
    oldest_received: dt.date | None
    truncated: bool
    """True when the service capped the response and paging stopped early."""


class NPADB:
    """A thin, honest client for the national planning feature service."""

    def __init__(self, client: httpx.Client | None = None, service: str = SERVICE):
        self._own = client is None
        self.client = client or httpx.Client(follow_redirects=True, timeout=90)
        self.service = service

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._own:
            self.client.close()

    # ---------------------------------------------------------------- query
    def _query(self, params: dict) -> dict:
        params = {"f": "json", **params}
        r = self.client.get(f"{self.service}/query", params=params)
        r.raise_for_status()
        payload = r.json()
        # ArcGIS returns HTTP 200 with an error body. Without this check a bad
        # WHERE clause reads as "zero applications near you", which in this
        # product is a false all-clear rather than a visible failure.
        if "error" in payload:
            raise RuntimeError(f"feature service error: {payload['error'].get('message')}")
        return payload

    def count(self, where: str = "1=1") -> int:
        return int(self._query({"where": where, "returnCountOnly": "true"}).get("count", 0))

    def fetch(
        self,
        *,
        where: str = "1=1",
        near: tuple[float, float] | None = None,
        radius_m: int = 2000,
        limit: int = 5000,
    ) -> tuple[list[Application], FeedReport]:
        """Fetch applications, optionally within `radius_m` of a (lat, lon).

        The spatial filter runs on the server. Pulling the national table down
        to filter it locally would move ~500,000 records to answer a question
        about one neighbourhood.
        """
        params: dict = {
            "where": where,
            "outFields": ",".join(FIELDS),
            "returnGeometry": "true",
            "outSR": 4326,
            "orderByFields": "ReceivedDate DESC",
            "resultRecordCount": PAGE,
        }
        if near is not None:
            lat, lon = near
            params.update(
                {
                    "geometry": f"{lon},{lat}",  # ArcGIS takes x,y — longitude first
                    "geometryType": "esriGeometryPoint",
                    "inSR": 4326,
                    "spatialRel": "esriSpatialRelIntersects",
                    "distance": radius_m,
                    "units": "esriSRUnit_Meter",
                }
            )

        apps: list[Application] = []
        offset, truncated = 0, False
        while len(apps) < limit:
            page = self._query({**params, "resultOffset": offset})
            feats = page.get("features", [])
            if not feats:
                break
            apps.extend(a for a in (self._to_application(f) for f in feats) if a)
            offset += len(feats)
            if not page.get("exceededTransferLimit") and len(feats) < PAGE:
                break
            if len(apps) >= limit:
                truncated = True
                break

        apps = _deduplicate(apps)

        dated = [a.received for a in apps if a.received]
        report = FeedReport(
            requested=where if near is None else f"{where} within {radius_m}m of {near}",
            returned=len(apps),
            with_received_date=len(dated),
            with_coordinates=sum(1 for a in apps if a.has_coordinates),
            newest_received=max(dated) if dated else None,
            oldest_received=min(dated) if dated else None,
            truncated=truncated,
        )
        log.info("npadb: %d applications (newest %s)", len(apps), report.newest_received)
        return apps, report

    def open_for_observations(self, **kw) -> tuple[list[Application], FeedReport]:
        """Applications still inside the 35-day statutory window.

        Filtered server-side on `ReceivedDate` rather than by fetching recent
        applications and discarding the expired ones, so the count is the count.
        """
        from radar.model import OBSERVATION_WINDOW_DAYS

        cutoff = dt.date.today() - dt.timedelta(days=OBSERVATION_WINDOW_DAYS)
        return self.fetch(where=f"ReceivedDate >= DATE '{cutoff}'", **kw)

    # ------------------------------------------------------------ normalise
    @staticmethod
    def _to_application(feature: dict) -> Application | None:
        a = feature.get("attributes", {})
        reference = clean_text(a.get("ApplicationNumber"))
        council = clean_text(a.get("PlanningAuthority"))
        if not reference or not council:
            # Uncitable: a summary must be traceable to a named authority and a
            # reference the reader can quote back to that authority.
            return None

        geom = feature.get("geometry") or {}
        lon, lat = geom.get("x"), geom.get("y")

        return Application(
            source=council,
            reference=reference,
            address=clean_text(a.get("DevelopmentAddress")),
            description=clean_text(a.get("DevelopmentDescription")),
            received=_epoch_to_date(a.get("ReceivedDate")),
            status=clean_text(a.get("ApplicationStatus")) or None,
            decision=clean_text(a.get("Decision")) or None,
            appeal_status=clean_text(a.get("AppealStatus")) or None,
            latitude=lat if isinstance(lat, (int, float)) and lat != 0 else None,
            longitude=lon if isinstance(lon, (int, float)) and lon != 0 else None,
            residential_units=a.get("NumResidentialUnits"),
            application_type=clean_text(a.get("ApplicationType")) or None,
            detail_url=clean_text(a.get("LinkAppDetails")) or None,
            decision_date=_epoch_to_date(a.get("DecisionDate")),
            decision_due=_epoch_to_date(a.get("DecisionDueDate")),
            first_published=_epoch_to_date(a.get("ETL_DATE")),
            raw=a,
        )

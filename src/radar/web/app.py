"""HTTP API behind the web interface.

The API mirrors what the CLI prints, with one addition: it always reports how
the answer was produced. `summary_source` distinguishes a model rewrite from
the council's own wording, `risk.abstained` says when no probability was
offered, and `lag_days` exposes how much of the objection window was already
spent before the application was public. A reader deciding whether to act on
this deserves to know which parts are generated and which are quoted.

Summarisation is opt-in per request. It costs roughly two seconds per
application through a local model, and a page of ten would take twenty seconds
before anything rendered — so the page loads with the councils' wording and
fetches rewrites afterwards.
"""

from __future__ import annotations

import logging
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from radar.model import OBSERVATION_WINDOW_DAYS
from radar.service import DEFAULT_RADIUS_M, Location, Radar

log = logging.getLogger("radar.web")

STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Planning Radar",
    description="What is being built near you, and how long you have to object.",
    version="0.1.0",
)

#: Built once. Loading the risk model per request would add a second of pickle
#: work to every query for no benefit.
_radar: Radar | None = None
_summariser = None


def radar() -> Radar:
    global _radar
    if _radar is None:
        _radar = Radar()
    return _radar


def summariser():
    global _summariser
    if _summariser is None:
        from radar.llm.summarise import Summariser

        _summariser = Summariser()
    return _summariser


def _finding_json(f) -> dict:
    a = f.application
    risk = None
    if f.risk:
        risk = {
            "probability": f.risk.probability,
            "authority_rate": f.risk.authority_rate,
            "relative": f.risk.relative,
            "abstained": f.risk.abstained,
            "reason": f.risk.reason,
            "summary": f.risk.summary(),
            "drivers": [{"term": t, "weight": w} for t, w in f.risk.drivers[:5]],
        }
    return {
        "reference": a.reference,
        "council": a.source,
        "address": a.address,
        "description": a.description,
        "received": a.received.isoformat() if a.received else None,
        "deadline": a.observation_deadline.isoformat() if a.observation_deadline else None,
        "days_left": f.days_left,
        "urgent": f.urgent,
        "open": f.open,
        "lag_days": a.publication_lag_days,
        "window_days": OBSERVATION_WINDOW_DAYS,
        "deadline_sentence": f.deadline_sentence(),
        "facts": f.facts_sentence(),
        "risk": risk,
        "detail_url": a.detail_url,
    }


#: Planning references and authority names are short. The bound is generous
#: enough for any real value and small enough that no query URL can overflow.
REFERENCE_Q = Query(..., min_length=1, max_length=100)
COUNCIL_Q = Query(..., min_length=1, max_length=120)


@app.get("/api/search")
def search(
    q: str | None = Query(None, description="address or place name"),
    lat: float | None = None,
    lon: float | None = None,
    radius: int = Query(DEFAULT_RADIUS_M, ge=100, le=20000),
    include_closed: bool = False,
) -> dict:
    """Applications near a place, ordered by how soon they close."""
    if lat is not None and lon is not None:
        location = Location(q or f"{lat},{lon}", lat, lon, f"{lat:.4f}, {lon:.4f}", "coordinates")
        result = radar().at(location, radius_m=radius, only_open=not include_closed)
    elif q and q.strip():
        result = radar().search(q, radius_m=radius, only_open=not include_closed)
        if result is None:
            raise HTTPException(404, f"Could not find a location for {q!r}")
    else:
        raise HTTPException(400, "provide q, or lat and lon")

    findings = [_finding_json(f) for f in result.findings]
    lags = [f["lag_days"] for f in findings if f["lag_days"] is not None]
    left = [f["days_left"] for f in findings if f["days_left"] is not None]
    return {
        "location": {
            "query": result.location.query,
            "name": result.location.display_name,
            "lat": result.location.latitude,
            "lon": result.location.longitude,
            "source": result.location.source,
        },
        "radius_m": result.radius_m,
        "headline": result.headline(),
        "count": len(findings),
        "urgent_count": len(result.urgent),
        # Reported so the page can show the median rather than recomputing it
        # from a truncated list and quietly disagreeing with the API.
        "median_days_left": sorted(left)[len(left) // 2] if left else None,
        "median_lag_days": sorted(lags)[len(lags) // 2] if lags else None,
        "window_days": OBSERVATION_WINDOW_DAYS,
        "findings": findings,
    }


@app.get("/api/summary")
def summary(reference: str = REFERENCE_Q, council: str = COUNCIL_Q) -> dict:
    """A verified plain-English rewrite for one application.

    Separate from /api/search so the page renders immediately and fills in
    summaries as they arrive.

    Both parameters are length-bounded. Unbounded, a 3,000-character reference
    built a query URL the ArcGIS service answered with 404, `raise_for_status`
    turned that into an exception, and this endpoint returned 500 — reporting
    an internal fault for a request that was simply nonsense. No planning
    reference is anywhere near that long.

    Quote-doubling is the right escape for a SQL string literal and it holds:
    `x' OR '1'='1` comes back as "application not found" rather than every row.
    """
    from radar.sources.npadb import NPADB

    safe_ref = reference.replace("'", "''")
    safe_council = council.replace("'", "''")
    try:
        with NPADB() as db:
            apps, _ = db.fetch(
                where=(
                    f"ApplicationNumber = '{safe_ref}' AND PlanningAuthority = '{safe_council}'"
                ),
                limit=1,
            )
    except httpx.HTTPError as exc:
        # The national feed being down is not a fault in this service, and
        # saying 500 sends whoever is on call to the wrong system.
        log.warning("planning feed unavailable: %s", exc)
        raise HTTPException(502, "the national planning service is not responding") from exc
    if not apps:
        raise HTTPException(404, "application not found")

    application = apps[0]
    text, grounded, source = summariser().summarise(application, days_left=application.days_left())
    return {
        "reference": application.reference,
        "text": text,
        # The page labels council wording as such. A generated sentence and a
        # quoted one must never look identical to a reader.
        "source": source,
        "grounded": None if grounded is None else grounded.grounded,
        "reason": None if grounded is None else grounded.reason,
    }


@app.get("/api/health")
def health() -> dict:
    r = radar()
    return {
        "ok": True,
        "risk_model": r.risk is not None,
        "extractor": r.extractor is not None,
    }


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


if STATIC.exists():
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

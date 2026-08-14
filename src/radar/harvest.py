"""Pull the full national corpus to local Parquet.

Half a million records over an ArcGIS service that returns 1,000 at a time, so
this is ~500 requests and needs to survive all of them.

Paging is by `OBJECTID` keyset (`WHERE OBJECTID > last`), not by
`resultOffset`. Offset paging on a large feature service degrades — the server
re-scans from the start for every page, so page 400 is far slower than page 4 —
and worse, it is not stable: any reordering between requests silently skips or
duplicates records. Keyset paging is O(1) per page and cannot skip a row.

Applicant names and home addresses are never requested. They are in the source
and are irrelevant to every question this system answers.

    python -m radar.harvest
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import httpx

from radar.sources.npadb import FIELDS, SERVICE

log = logging.getLogger("radar.harvest")

PAGE = 1000
OUT = Path(__file__).resolve().parents[2] / "data" / "corpus" / "applications.parquet"


def _page(client: httpx.Client, last_oid: int, retries: int = 4) -> list[dict]:
    """One keyset page, with backoff. A dropped page is a hole in the corpus."""
    params = {
        "where": f"OBJECTID > {last_oid}",
        "outFields": ",".join(FIELDS),
        "returnGeometry": "true",
        "outSR": 4326,
        "orderByFields": "OBJECTID ASC",
        "resultRecordCount": PAGE,
        "f": "json",
    }
    for attempt in range(retries):
        try:
            r = client.get(f"{SERVICE}/query", params=params, timeout=120)
            r.raise_for_status()
            payload = r.json()
            if "error" in payload:
                raise RuntimeError(payload["error"].get("message"))
            return payload.get("features", [])
        except Exception as exc:
            if attempt == retries - 1:
                raise
            wait = 2**attempt
            log.warning("page after oid=%d failed (%s); retrying in %ds", last_oid, exc, wait)
            time.sleep(wait)
    return []


def harvest(out: Path = OUT, limit: int | None = None) -> Path:
    import pandas as pd

    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    last_oid, pages, started = 0, 0, time.time()

    with httpx.Client(follow_redirects=True) as client:
        while True:
            feats = _page(client, last_oid)
            if not feats:
                break
            for f in feats:
                a = dict(f.get("attributes", {}))
                g = f.get("geometry") or {}
                # Flattened here rather than downstream: keeping geometry nested
                # would force every consumer to know the ArcGIS response shape.
                a["longitude"], a["latitude"] = g.get("x"), g.get("y")
                rows.append(a)
            last_oid = max(f["attributes"]["OBJECTID"] for f in feats)
            pages += 1
            if pages % 25 == 0:
                rate = len(rows) / max(time.time() - started, 1)
                log.info(
                    "%d pages, %d rows, %.0f rows/s (oid %d)", pages, len(rows), rate, last_oid
                )
            if limit and len(rows) >= limit:
                break

    df = pd.DataFrame(rows)
    # Epoch-millisecond columns become real dates once, here, so that no
    # consumer has to remember which of the eleven date fields are integers.
    for col in [c for c in df.columns if c.endswith("Date") or c == "ETL_DATE"]:
        df[col] = pd.to_datetime(df[col], unit="ms", errors="coerce", utc=True).dt.date

    df.to_parquet(out, index=False)
    log.info(
        "wrote %s: %d rows, %d cols, %.1f MB in %.0fs",
        out,
        len(df),
        len(df.columns),
        out.stat().st_size / 1e6,
        time.time() - started,
    )
    return out


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # httpx logs every request at INFO; 500 pages of full ArcGIS query strings
    # buries the progress lines this script exists to print.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None, help="stop after N rows (smoke test)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    harvest(args.out, args.limit)


if __name__ == "__main__":
    main()

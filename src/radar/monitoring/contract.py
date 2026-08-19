"""A data contract for the upstream feed, checked on every refresh.

This project has been misled by its own data source twice, and both times the
failure was silent.

The first source — four councils' open CSV dumps — reported a fresh
`metadata_modified` every day while its newest application stayed 262 days old.
The catalogue record was being touched, not the data. Nothing errored; the
numbers were simply describing a world that had stopped existing.

The second was `ETL_DATE`, which reads like a publication timestamp and is
actually a batch stamp. The whole project's headline statistic was wrong for
weeks because a plausible column name went unexamined.

Neither would have been caught by a pipeline that only checks whether the HTTP
request succeeded. Both would have been caught by this file.

A contract states what the feed is *supposed* to look like, and the check runs
against the live service before anything downstream trusts it. Breaches are
graded, because "the feed added a column" and "the feed lost the column every
deadline is computed from" are not the same event and must not produce the same
alert:

* `BREAKING` — the pipeline must stop. A required field is gone, or a type
  changed under us.
* `DEGRADED` — the pipeline may continue but the output is worse than it looks.
  Freshness slipping, a field's null rate jumping, row count collapsing.
* `DRIFT` — worth a human eye, not worth a page. New enum values, cardinality
  moving.

The freshness check deserves its own note. It asserts on the newest
*application*, never on the feed's own metadata, precisely because the first
failure was a feed whose metadata was fresh and whose data was not.

    python -m radar.monitoring.contract
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

from radar.sources.npadb import SERVICE

log = logging.getLogger("radar.contract")

CONTRACT_PATH = Path(__file__).resolve().parents[3] / "data" / "reference" / "contract.json"

BREAKING, DEGRADED, DRIFT, OK = "BREAKING", "DEGRADED", "DRIFT", "OK"


def canonical(value: str) -> str:
    """The comparable form of a decision string: trimmed, collapsed, folded.

    Matches what `radar.taxonomy` does before classifying, so the monitor and
    the classifier agree on what counts as a distinct value.
    """
    return " ".join(str(value or "").split()).upper()


#: Fields the system cannot function without, and why. Losing any of these is a
#: pipeline-stopping event rather than a degradation.
REQUIRED_FIELDS = {
    "OBJECTID": "primary key; deduplication and keyset paging both need it",
    "PlanningAuthority": "half of the application's identity, and the model's best feature",
    "ApplicationNumber": "the other half; a summary must be traceable to a quotable reference",
    "DevelopmentDescription": "the text every model in the project reads",
    "ReceivedDate": "every statutory deadline is computed from this and nothing else",
    "Decision": "the training label for the refusal model",
    "ApplicationType": "outline permission is refused at 44.8% against 12.9% overall",
}

#: Present and used, but the system degrades rather than fails without them.
EXPECTED_FIELDS = {
    "DecisionDate",
    "ETL_DATE",
    "NumResidentialUnits",
    "AreaofSite",
    "FloorArea",
    "OneOffHouse",
    "AppealStatus",
    "LinkAppDetails",
    "DevelopmentAddress",
    "ApplicationStatus",
}

#: The newest application must be at least this recent. Set from observed
#: behaviour: the feed loads in batches roughly monthly, so a fortnight is
#: normal and two months means a batch was missed.
MAX_DAYS_SINCE_NEWEST = 60

#: Below this the feed has lost data rather than simply not gained any.
MIN_TOTAL_ROWS = 450_000


@dataclass
class Breach:
    severity: str
    check: str
    detail: str

    def row(self) -> str:
        return f"  {self.severity:<9} {self.check:<34} {self.detail}"


@dataclass
class ContractReport:
    checked_at: str
    total_rows: int
    newest_received: str | None
    days_since_newest: int | None
    breaches: list[Breach] = field(default_factory=list)

    @property
    def worst(self) -> str:
        for level in (BREAKING, DEGRADED, DRIFT):
            if any(b.severity == level for b in self.breaches):
                return level
        return OK

    @property
    def safe_to_refresh(self) -> bool:
        return not any(b.severity == BREAKING for b in self.breaches)


class ContractCheck:
    """Validates the live feed against the declared contract."""

    def __init__(self, service: str = SERVICE, client: httpx.Client | None = None):
        self.service = service
        self._own = client is None
        self.client = client or httpx.Client(follow_redirects=True, timeout=90)

    def close(self):
        if self._own:
            self.client.close()

    def _get(self, path: str, **params) -> dict:
        r = self.client.get(f"{self.service}{path}", params={"f": "json", **params})
        r.raise_for_status()
        payload = r.json()
        if "error" in payload:
            raise RuntimeError(payload["error"].get("message", "feature service error"))
        return payload

    def run(self, baseline: dict | None = None) -> ContractReport:
        meta = self._get("")
        fields = {f["name"]: f["type"] for f in meta.get("fields", [])}
        total = int(self._get("/query", where="1=1", returnCountOnly="true").get("count", 0))

        breaches: list[Breach] = []

        # -- schema ---------------------------------------------------------
        for name, why in REQUIRED_FIELDS.items():
            if name not in fields:
                breaches.append(Breach(BREAKING, "required field missing", f"{name} — {why}"))
        missing_expected = EXPECTED_FIELDS - set(fields)
        if missing_expected:
            breaches.append(
                Breach(DEGRADED, "expected field missing", ", ".join(sorted(missing_expected)))
            )

        if baseline:
            new_fields = set(fields) - set(baseline.get("fields", {}))
            if new_fields:
                breaches.append(Breach(DRIFT, "new field appeared", ", ".join(sorted(new_fields))))
            for name, kind in fields.items():
                was = baseline.get("fields", {}).get(name)
                if was and was != kind:
                    breaches.append(
                        Breach(BREAKING, "field type changed", f"{name}: {was} -> {kind}")
                    )

        # -- volume ---------------------------------------------------------
        if total < MIN_TOTAL_ROWS:
            breaches.append(
                Breach(
                    BREAKING,
                    "row count collapsed",
                    f"{total:,} rows, below the {MIN_TOTAL_ROWS:,} floor",
                )
            )
        elif baseline and total < baseline.get("total_rows", 0) * 0.99:
            # A feed that shrinks has lost records. Applications are withdrawn,
            # not deleted, so the row count should only ever climb.
            breaches.append(
                Breach(
                    DEGRADED,
                    "row count fell",
                    f"{total:,} against {baseline['total_rows']:,} last time",
                )
            )

        # -- freshness ------------------------------------------------------
        # Asserted on the newest application, never on the feed's own metadata.
        # The first data source this project used reported a fresh timestamp
        # every day while its newest record stayed 262 days old.
        newest_raw = self._get(
            "/query",
            where="1=1",
            outStatistics='[{"statisticType":"max","onStatisticField":"ReceivedDate",'
            '"outStatisticFieldName":"mx"}]',
        )
        newest, days_since = None, None
        features = newest_raw.get("features") or []
        stamp = features[0]["attributes"].get("mx") if features else None
        if stamp:
            newest_date = dt.datetime.fromtimestamp(stamp / 1000, dt.UTC).date()
            newest = newest_date.isoformat()
            days_since = (dt.date.today() - newest_date).days
            if days_since > MAX_DAYS_SINCE_NEWEST:
                breaches.append(
                    Breach(
                        DEGRADED,
                        "feed is stale",
                        f"newest application is {days_since} days old "
                        f"(limit {MAX_DAYS_SINCE_NEWEST})",
                    )
                )
        else:
            breaches.append(
                Breach(
                    BREAKING,
                    "no ReceivedDate available",
                    "cannot establish freshness or compute any deadline",
                )
            )

        # -- vocabulary -----------------------------------------------------
        # New decision strings are the taxonomy's blind spot: an unmapped value
        # silently drops out of the training set and nobody notices until the
        # base rate drifts.
        #
        # Compared in canonical form. The first run of this check reported "10
        # new decision values" and, in the same breath, ten that had
        # disappeared — the upstream feed had simply changed its whitespace
        # padding, and 'ADDITIONAL INFORMATION   ' became 'ADDITIONAL
        # INFORMATION'. The taxonomy normalises, so nothing downstream cared.
        # A monitor that cries drift over cosmetics is a monitor people learn
        # to ignore, which is the same failure as not having one.
        if baseline and baseline.get("decision_values"):
            observed = {canonical(v) for v in self._distinct_decisions()}
            unseen = observed - {canonical(v) for v in baseline["decision_values"]}
            if unseen:
                from radar.taxonomy import Outcome, classify

                unclassified = {v for v in unseen if classify(v) is Outcome.UNMAPPED}
                if unclassified:
                    breaches.append(
                        Breach(
                            BREAKING,
                            "unmapped decision value",
                            f"{sorted(unclassified)[:3]} — would drop out of training",
                        )
                    )
                else:
                    breaches.append(
                        Breach(
                            DRIFT,
                            "new decision value",
                            f"{len(unseen)} new, all classifiable: {sorted(unseen)[:3]}",
                        )
                    )

        return ContractReport(
            checked_at=dt.date.today().isoformat(),
            total_rows=total,
            newest_received=newest,
            days_since_newest=days_since,
            breaches=breaches,
        )

    def _distinct_decisions(self) -> set[str]:
        payload = self._get(
            "/query",
            where="1=1",
            groupByFieldsForStatistics="Decision",
            outStatistics='[{"statisticType":"count","onStatisticField":"OBJECTID",'
            '"outStatisticFieldName":"n"}]',
            resultRecordCount=500,
        )
        return {(f["attributes"].get("Decision") or "") for f in payload.get("features", [])}

    def snapshot(self) -> dict:
        """Capture the current shape of the feed as the next run's baseline."""
        meta = self._get("")
        return {
            "captured_at": dt.date.today().isoformat(),
            "fields": {f["name"]: f["type"] for f in meta.get("fields", [])},
            "total_rows": int(
                self._get("/query", where="1=1", returnCountOnly="true").get("count", 0)
            ),
            "decision_values": sorted(self._distinct_decisions()),
        }


def main():
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--update-baseline",
        action="store_true",
        help="record the current feed shape as the comparison baseline",
    )
    args = ap.parse_args()

    check = ContractCheck()
    try:
        if args.update_baseline:
            CONTRACT_PATH.parent.mkdir(parents=True, exist_ok=True)
            CONTRACT_PATH.write_text(json.dumps(check.snapshot(), indent=1))
            print(f"baseline written to {CONTRACT_PATH}")
            return

        baseline = json.loads(CONTRACT_PATH.read_text()) if CONTRACT_PATH.exists() else None
        if baseline is None:
            print("no baseline; run with --update-baseline first (schema-only checks apply)")
        report = check.run(baseline)
    finally:
        check.close()

    print(f"\nDATA CONTRACT — {report.checked_at}")
    print("=" * 88)
    print(f"  rows            {report.total_rows:,}")
    print(f"  newest received {report.newest_received}  ({report.days_since_newest} days ago)")
    print(f"  breaches        {len(report.breaches)}")
    if report.breaches:
        print()
        for b in report.breaches:
            print(b.row())
    print("=" * 88)
    print(
        f"  VERDICT: {report.worst} — "
        f"{'safe to refresh' if report.safe_to_refresh else 'REFRESH BLOCKED'}"
    )

    out = CONTRACT_PATH.parent / "contract_report.json"
    out.write_text(json.dumps(asdict(report), indent=1, default=str))
    # Non-zero only on BREAKING. A degraded feed should still refresh — stale
    # data that is honest about being stale beats no data at all.
    raise SystemExit(0 if report.safe_to_refresh else 1)


if __name__ == "__main__":
    main()

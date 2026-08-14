"""Data quality, validation and reconciliation for the reporting mart.

A dashboard is only worth what its numbers are worth, and the way a BI layer
fails is not by breaking — it is by rendering a plausible figure that does not
match the source. Nobody notices until someone reconciles by hand, usually in
a meeting.

So the mart is checked in four ways, ordered by how badly each failure would
mislead a reader:

**Reconciliation** — do the mart's totals equal the source's? Row counts,
per-authority counts, and the refusal numerator and denominator, compared
against the raw corpus rather than against another derived table. This is the
only check that can catch a transformation that silently drops rows, and it is
the one a regulated environment asks for first. Comparing two derived tables to
each other proves only that they were derived the same way.

**Referential integrity** — every foreign key in the fact resolves to a
dimension row. An unmatched key becomes a blank row in a Power BI visual, which
looks like a data gap rather than a modelling bug.

**Validity** — values within their plausible domain: coordinates inside
Ireland, dates inside the window, refusal flags in {0, 1, null}.

**Consistency** — relationships that must hold between fields. A decision dated
before the application was received is the clearest example, and there are real
ones in this source.

Checks carry a severity. `CRITICAL` means the mart must not be published;
`WARNING` means a known data-source characteristic that a reader should be told
about rather than a defect to fix. Distinguishing the two is the whole job —
a quality report where everything is an error gets ignored within a week.

    python bi/quality.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CORPUS = ROOT / "data" / "corpus" / "applications.parquet"
MART = ROOT / "bi" / "out"
REPORT = ROOT / "bi" / "out" / "quality_report.json"

CRITICAL, WARNING, INFO = "CRITICAL", "WARNING", "INFO"

#: Rough bounding box for the island of Ireland. Anything outside is a bad
#: coordinate, and the usual culprit is a 0/0 pair that plots in the Gulf of
#: Guinea — which on a Power BI map is a single dot a very long way from Cork.
IRELAND_BBOX = (51.2, 55.6, -11.0, -5.3)


@dataclass
class Check:
    name: str
    severity: str
    passed: bool
    detail: str
    metrics: dict = field(default_factory=dict)

    def row(self) -> str:
        mark = "PASS" if self.passed else "FAIL"
        sev = "" if self.passed else f" [{self.severity}]"
        return f"  {mark}{sev:<12} {self.name:<44} {self.detail}"


class QualitySuite:
    def __init__(self):
        self.source = pd.read_parquet(CORPUS)
        self.fact = pd.read_parquet(MART / "fact_application.parquet")
        self.dims = {
            n: pd.read_parquet(MART / f"dim_{n}.parquet")
            for n in ("authority", "date", "decision", "type")
        }
        self.checks: list[Check] = []

    def add(self, name, severity, passed, detail, **metrics):
        self.checks.append(Check(name, severity, bool(passed), detail, metrics))

    # ------------------------------------------------------- reconciliation
    def reconcile(self):
        """Mart totals against the source, not against another derived table."""
        src = self.source.sort_values("OBJECTID").drop_duplicates(
            subset=["PlanningAuthority", "ApplicationNumber"], keep="last"
        )
        self.add(
            "Reconciliation: row count",
            CRITICAL,
            len(self.fact) == len(src),
            f"mart {len(self.fact):,} vs source {len(src):,} (deduplicated)",
            mart=len(self.fact),
            source=len(src),
        )

        # Per-authority, because a total can reconcile while two authorities
        # have swapped rows between them.
        src_by = src.PlanningAuthority.str.strip().value_counts().sort_index()
        mart_by = (
            self.fact.merge(self.dims["authority"], on="authority_key")
            .authority_name.value_counts()
            .sort_index()
        )
        diff = (mart_by - src_by).fillna(0)
        worst = diff.abs().max() if len(diff) else 0
        self.add(
            "Reconciliation: per authority",
            CRITICAL,
            worst == 0,
            f"largest per-authority difference {int(worst)} across {len(src_by)} authorities",
            authorities=len(src_by),
            max_difference=int(worst),
        )

        from radar.taxonomy import binary_label

        src_labels = src.Decision.map(binary_label)
        src_refused = int((src_labels == 1).sum())
        src_decided = int(src_labels.notna().sum())
        mart_refused = int((self.fact.is_refused == 1).sum())
        mart_decided = int(self.fact.is_refused.notna().sum())
        self.add(
            "Reconciliation: refusal numerator",
            CRITICAL,
            src_refused == mart_refused,
            f"mart {mart_refused:,} vs source {src_refused:,}",
            mart=mart_refused,
            source=src_refused,
        )
        self.add(
            "Reconciliation: refusal denominator",
            CRITICAL,
            src_decided == mart_decided,
            f"mart {mart_decided:,} vs source {src_decided:,}",
            mart=mart_decided,
            source=src_decided,
        )

    # -------------------------------------------------- referential integrity
    def referential_integrity(self):
        for key, dim_name, dim_key in [
            ("authority_key", "authority", "authority_key"),
            ("decision_key", "decision", "decision_key"),
            ("type_key", "type", "type_key"),
        ]:
            valid = set(self.dims[dim_name][dim_key])
            present = self.fact[key].dropna()
            orphans = int((~present.isin(valid)).sum())
            missing = int(self.fact[key].isna().sum())
            self.add(
                f"Referential integrity: {key}",
                CRITICAL,
                orphans == 0 and missing == 0,
                f"{orphans:,} orphaned, {missing:,} null",
                orphans=orphans,
                nulls=missing,
            )

        dates = set(self.dims["date"].date_key)
        for key in ("received_date_key", "decision_date_key", "published_date_key"):
            present = self.fact[key].dropna()
            orphans = int((~present.isin(dates)).sum())
            self.add(
                f"Referential integrity: {key}",
                CRITICAL,
                orphans == 0,
                f"{orphans:,} keys absent from dim_date",
                orphans=orphans,
            )

    # ---------------------------------------------------------------- validity
    def validity(self):
        lat, lon = self.fact.latitude, self.fact.longitude
        lo_lat, hi_lat, lo_lon, hi_lon = IRELAND_BBOX
        located = lat.notna() & lon.notna()
        outside = int(
            (located & ~(lat.between(lo_lat, hi_lat) & lon.between(lo_lon, hi_lon))).sum()
        )
        self.add(
            "Validity: coordinates within Ireland",
            WARNING,
            outside == 0,
            f"{outside:,} of {int(located.sum()):,} located rows fall outside the bounding box",
            outside=outside,
            located=int(located.sum()),
        )

        bad_flag = int((~self.fact.is_refused.isin([0, 1]) & self.fact.is_refused.notna()).sum())
        self.add(
            "Validity: is_refused in {0,1,null}",
            CRITICAL,
            bad_flag == 0,
            f"{bad_flag} values outside the domain",
            offenders=bad_flag,
        )

        negative = int((self.fact.residential_units.fillna(0) < 0).sum())
        self.add(
            "Validity: no negative unit counts",
            CRITICAL,
            negative == 0,
            f"{negative} negative values",
            offenders=negative,
        )

    # ------------------------------------------------------------- consistency
    def consistency(self):
        both = self.fact.days_to_decision.notna()
        before = int((self.fact.days_to_decision < 0).sum())
        self.add(
            "Consistency: decided on or after receipt",
            WARNING,
            before == 0,
            f"{before:,} of {int(both.sum()):,} decided applications are dated before receipt",
            offenders=before,
            decided=int(both.sum()),
        )

        lag_negative = int((self.fact.feed_load_lag_days < 0).sum())
        self.add(
            "Consistency: feed load on or after receipt",
            WARNING,
            lag_negative == 0,
            f"{lag_negative:,} loaded before the council received them",
            offenders=lag_negative,
        )

        # A merit decision with no decision date is not wrong, but it breaks any
        # time-to-decision visual, so the reader needs the count.
        merit_no_date = int(
            ((self.fact.is_merit_decision == 1) & self.fact.decision_date_key.isna()).sum()
        )
        self.add(
            "Consistency: merit decisions carry a date",
            WARNING,
            merit_no_date == 0,
            f"{merit_no_date:,} merit decisions have no decision date",
            offenders=merit_no_date,
        )

    # ------------------------------------------------------------ completeness
    def completeness(self):
        expectations = {
            "application_number": 1.00,
            "authority_key": 1.00,
            "received_date_key": 0.99,
            "decision_key": 1.00,
            "latitude": 0.95,
        }
        for column, required in expectations.items():
            present = float(self.fact[column].notna().mean())
            self.add(
                f"Completeness: {column}",
                CRITICAL if required == 1.00 else WARNING,
                present >= required,
                f"{present:.2%} populated, expected at least {required:.0%}",
                completeness=round(present, 4),
                threshold=required,
            )

    # ------------------------------------------------------------------- run
    def run(self) -> dict:
        self.reconcile()
        self.referential_integrity()
        self.validity()
        self.consistency()
        self.completeness()

        failed = [c for c in self.checks if not c.passed]
        critical = [c for c in failed if c.severity == CRITICAL]

        print(f"\n{'DATA QUALITY REPORT':<60}{len(self.checks)} checks")
        print("=" * 96)
        for c in self.checks:
            print(c.row())
        print("=" * 96)
        print(
            f"  {len(self.checks) - len(failed)} passed, {len(failed)} failed "
            f"({len(critical)} critical)"
        )
        print("  VERDICT:", "publishable" if not critical else "BLOCKED — critical checks failed")

        report = {
            "checks": [
                {
                    "name": c.name,
                    "severity": c.severity,
                    "passed": c.passed,
                    "detail": c.detail,
                    "metrics": c.metrics,
                }
                for c in self.checks
            ],
            "passed": len(self.checks) - len(failed),
            "failed": len(failed),
            "critical_failures": len(critical),
            "publishable": not critical,
        }
        REPORT.write_text(json.dumps(report, indent=1))
        return report


def main():
    report = QualitySuite().run()
    # Non-zero exit on a critical failure so this can gate a refresh pipeline
    # rather than print into a log nobody reads.
    raise SystemExit(0 if report["publishable"] else 1)


if __name__ == "__main__":
    main()

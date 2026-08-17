"""A single denormalised table, for building the report in a browser.

The star schema is the right model and `PlanningRadar.pbit` carries it. But
Power BI Desktop is Windows-only, and Power BI Service — which does run on
macOS — is awkward at authoring multi-table models with inactive relationships
through a browser. Asking someone to reproduce six relationships and a marked
date table in a web editor is a good way to have them give up.

So this emits one flat table instead. The dimensions are joined in, the date
parts are pre-computed as columns, and every measure the report needs can be
written against a single source. It is the wrong shape for a 500,000-row
production model and the right shape for getting a working report on screen in
twenty minutes.

Two things are deliberately kept from the star schema rather than flattened
away:

**`is_refused` stays null for undecided applications.** Flattening tempts you
to fill nulls with zero to make the CSV tidier. That folds 113,000 invalid,
withdrawn and undecided applications into the refusal denominator and
understates every rate on the report by about a quarter.

**`outcome_sort` comes along.** Without it a Power BI axis orders outcomes
alphabetically, which puts "granted" between "duration" and "invalid".

    python bi/flat_export.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MART = ROOT / "bi" / "out"
OUT = MART / "planning_flat.csv"
SUMMARY = MART / "planning_by_authority.csv"

COLUMNS = [
    "application_number",
    "authority_name",
    "authority_type",
    "is_dublin",
    "type_label",
    "decision_raw",
    "outcome",
    "outcome_sort",
    "is_merit_decision",
    "is_refused",
    "received_date",
    "received_year",
    "received_year_month",
    "decision_date",
    "days_to_decision",
    "feed_load_lag_days",
    "days_of_window_remaining_at_feed_load",
    "residential_units",
    "site_area_ha",
    "latitude",
    "longitude",
]


def build() -> pd.DataFrame:
    fact = pd.read_parquet(MART / "fact_application.parquet")
    authority = pd.read_parquet(MART / "dim_authority.parquet")
    decision = pd.read_parquet(MART / "dim_decision.parquet")
    app_type = pd.read_parquet(MART / "dim_type.parquet")
    dates = pd.read_parquet(MART / "dim_date.parquet")[["date_key", "date", "year", "year_month"]]

    df = (
        fact.merge(authority, on="authority_key", how="left")
        .merge(decision.drop(columns=["is_merit_decision"]), on="decision_key", how="left")
        .merge(app_type, on="type_key", how="left")
        .merge(
            dates.rename(
                columns={
                    "date_key": "received_date_key",
                    "date": "received_date",
                    "year": "received_year",
                    "year_month": "received_year_month",
                }
            ),
            on="received_date_key",
            how="left",
        )
        .merge(
            dates[["date_key", "date"]].rename(
                columns={"date_key": "decision_date_key", "date": "decision_date"}
            ),
            on="decision_date_key",
            how="left",
        )
    )
    return df[COLUMNS]


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Per-authority aggregate, small enough to open in Excel.

    Useful on its own: it is the table behind the headline chart, and someone
    reviewing the numbers should not have to load 500,000 rows to check them.
    """
    grouped = df.groupby("authority_name")
    out = pd.DataFrame(
        {
            "applications": grouped.size(),
            "decided": grouped.is_refused.count(),
            "refusals": grouped.is_refused.sum(),
            "median_days_to_decision": grouped.days_to_decision.median(),
            "median_feed_load_lag_days": grouped.feed_load_lag_days.median(),
        }
    ).reset_index()
    # Blanked below 30 decisions for the same reason the DAX measure is: a
    # council with six decided applications showing 50% is noise, and it is
    # invariably the number that ends up in a slide.
    out["refusal_rate"] = (out.refusals / out.decided).where(out.decided >= 30)
    return out.sort_values("applications", ascending=False)


def main():
    df = build()
    df.to_csv(OUT, index=False)
    summary = summarise(df)
    summary.to_csv(SUMMARY, index=False)

    size = OUT.stat().st_size / 1e6
    print(f"{OUT.relative_to(ROOT)}   {len(df):,} rows x {len(df.columns)} cols  ({size:.0f} MB)")
    print(f"{SUMMARY.relative_to(ROOT)}   {len(summary):,} rows")

    # Same control totals the mart reconciles on. If the flatten dropped or
    # duplicated rows through a bad join, it shows here rather than as a
    # slightly-off percentage on a dashboard nobody re-checks.
    fact = pd.read_parquet(MART / "fact_application.parquet")
    checks = [
        ("rows", len(df), len(fact)),
        ("refusals", int(df.is_refused.sum()), int(fact.is_refused.sum())),
        ("decided", int(df.is_refused.count()), int(fact.is_refused.count())),
    ]
    print("\nreconciliation against the star schema:")
    for name, flat, star in checks:
        mark = "PASS" if flat == star else "FAIL"
        print(f"  {mark}  {name:<10} flat {flat:>9,}  star {star:>9,}")
    assert all(f == s for _, f, s in checks), "flatten changed the totals"
    print(f"\nnull is_refused (undecided, correctly excluded): {int(df.is_refused.isna().sum()):,}")


if __name__ == "__main__":
    main()

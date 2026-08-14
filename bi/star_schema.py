"""Build a Power BI–ready star schema from the planning corpus.

A star schema rather than one wide table, because Power BI's engine is built
for one. VertiPaq compresses low-cardinality dimension columns far better than
the same strings repeated across half a million fact rows, and relationships
between a slim fact and small dimensions let the engine filter before it
aggregates. Dropping 501,895 denormalised rows into a single table is the most
common reason a Power BI report is slow, and it is a modelling decision, not a
hardware problem.

Four dimensions and one fact:

    dim_authority   31 planning authorities
    dim_date        every date the fact table references, with fiscal columns
    dim_decision    the 154 raw decision strings mapped to nine outcomes
    dim_type        application type, normalised from its padded variants
    fact_application  one row per application, keys plus measures

Two modelling decisions worth stating.

**The grain is one application, not one decision event.** An application has a
received date, possibly a decision date, possibly an appeal. Modelling those as
separate rows would be a proper accumulating snapshot and would also make
"how many applications" require a distinct count, which is slower and easier to
get wrong. One row per application, with role-playing dates, keeps the common
question cheap.

**`is_refused` is null, not zero, when no merit decision exists.** 113,000
applications are invalid, withdrawn or undecided. Storing zero would fold them
into the denominator and report a refusal rate that is quietly too low —
exactly the kind of error that survives review because the number looks
plausible. A null is excluded by DAX aggregations automatically.

    python bi/star_schema.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from radar.risk.dataset import normalise_type  # noqa: E402
from radar.taxonomy import Outcome, classify  # noqa: E402

CORPUS = ROOT / "data" / "corpus" / "applications.parquet"
OUT = ROOT / "bi" / "out"

#: Statutory window, repeated here so the mart is self-describing: a report
#: reader should not have to open the Python package to learn where 35 came from.
OBSERVATION_WINDOW_DAYS = 35

#: ETL_DATE is when a row entered *this national aggregate*, not when the
#: council first published it. The feed has only four distinct load dates
#: (2026-05-16, 07-31, 08-06, 08-11), so it is refreshed in batches of tens of
#: thousands of rows, roughly monthly.
#:
#: That makes `feed_load_lag_days` a measure of this dataset's staleness, not of
#: how quickly the public could learn about a development — council eplanning
#: portals carry applications sooner. The distinction is load-bearing: 64.4% of
#: applications received since the feed launched were loaded only after their
#: 35-day objection window had already closed, which would be a damning fact
#: about Irish planning transparency if the number meant what its old name
#: ("publication_lag_days") implied. It does not. It is a fact about this feed.
FEED_IS_BATCH_LOADED = True

#: Dates outside this window are treated as corrupt and nulled, with a count
#: reported. Three decision dates in the source read 1900-01-01 and 2075-12-03
#: — placeholder values from some upstream system. Left in, they stretched the
#: date dimension from roughly 13,000 rows to 64,255 and gave every Power BI
#: date axis a 176-year span. The lower bound sits before the earliest genuine
#: receipt (1991); the upper allows for legitimately future decision-due dates.
PLAUSIBLE_DATES = (pd.Timestamp("1985-01-01"), pd.Timestamp("2032-12-31"))

#: Fields already warned about, so the message appears once per run.
_REPORTED: set[str] = set()


def load() -> pd.DataFrame:
    df = pd.read_parquet(CORPUS)
    before = len(df)
    # Same deduplication as the model pipeline. A mart that disagrees with the
    # model about how many applications exist is a mart nobody will trust.
    df = df.sort_values("OBJECTID").drop_duplicates(
        subset=["PlanningAuthority", "ApplicationNumber"], keep="last"
    )
    print(f"loaded {before:,} rows, {before - len(df):,} duplicate references dropped")
    return df


def build_dim_authority(df: pd.DataFrame) -> pd.DataFrame:
    names = sorted(df.PlanningAuthority.dropna().str.strip().unique())
    dim = pd.DataFrame({"authority_key": range(1, len(names) + 1), "authority_name": names})
    # A council/county split is the slicer every stakeholder asks for first.
    dim["authority_type"] = np.where(
        dim.authority_name.str.contains("City and County", case=False),
        "City and County",
        np.where(dim.authority_name.str.contains("City", case=False), "City", "County"),
    )
    dim["is_dublin"] = dim.authority_name.str.contains("Dublin|Laoghaire|Fingal", case=False)
    return dim


def decision_label(value) -> str:
    """Canonical form of a decision string: trimmed, collapsed, case-folded.

    The source holds 208 distinct decision strings. Trimming whitespace gets
    that to 178; folding case gets it to 154, which is the number of decisions
    that actually exist. Councils write "Grant Permission", "GRANT PERMISSION"
    and "Grant Permission            " for one outcome, and keying on the raw
    value puts all three in a Power BI legend with the counts split between
    them.

    Title case for display rather than the shouted original, because a report
    axis reading "GRANT PERMISSION FOR RETENTION" is doing nothing for anyone.
    """
    text = " ".join(str(value or "").split())
    return text.upper().title() if text else ""


def build_dim_decision(df: pd.DataFrame) -> pd.DataFrame:
    raw = sorted(df.Decision.map(decision_label).unique())
    dim = pd.DataFrame({"decision_key": range(1, len(raw) + 1), "decision_raw": raw})
    dim["outcome"] = [classify(v).value for v in raw]
    dim["is_merit_decision"] = [
        classify(v) in (Outcome.GRANTED, Outcome.REFUSED, Outcome.SPLIT) for v in raw
    ]
    dim["is_refusal"] = [classify(v) is Outcome.REFUSED for v in raw]
    # Sort order so a Power BI axis reads granted → refused → not-decided rather
    # than alphabetically, which puts "granted" between "duration" and "invalid".
    order = {
        "granted": 1,
        "refused": 2,
        "split": 3,
        "invalid": 4,
        "withdrawn": 5,
        "duration": 6,
        "declaration": 7,
        "procedural": 8,
        "no_decision": 9,
    }
    dim["outcome_sort"] = dim.outcome.map(order).fillna(99).astype(int)
    return dim


def build_dim_type(df: pd.DataFrame) -> pd.DataFrame:
    normalised = sorted({normalise_type(v) for v in df.ApplicationType.unique()})
    return pd.DataFrame(
        {
            "type_key": range(1, len(normalised) + 1),
            "application_type": normalised,
            "type_label": [t.replace("_", " ").title() for t in normalised],
        }
    )


def build_dim_date(dates: pd.Series) -> pd.DataFrame:
    """A contiguous date dimension covering every date the fact table uses.

    Contiguous matters: Power BI's time-intelligence functions need an unbroken
    range marked as a date table, and gaps make period-over-period comparisons
    silently wrong rather than raise.
    """
    valid = pd.to_datetime(dates.dropna(), errors="coerce").dropna()
    full = pd.date_range(valid.min().normalize(), valid.max().normalize(), freq="D")
    d = pd.DataFrame({"date": full})
    d["date_key"] = d.date.dt.strftime("%Y%m%d").astype(int)
    d["year"] = d.date.dt.year
    d["quarter"] = "Q" + d.date.dt.quarter.astype(str)
    d["month"] = d.date.dt.month
    d["month_name"] = d.date.dt.strftime("%b")
    d["year_month"] = d.date.dt.strftime("%Y-%m")
    d["day_of_week"] = d.date.dt.strftime("%a")
    d["is_weekend"] = d.date.dt.dayofweek >= 5
    # Irish public financial year runs to 31 December, so fiscal == calendar.
    # Stated rather than assumed, because a UK-trained reader will expect April.
    d["fiscal_year"] = d.year
    return d[
        [
            "date_key",
            "date",
            "year",
            "quarter",
            "month",
            "month_name",
            "year_month",
            "day_of_week",
            "is_weekend",
            "fiscal_year",
        ]
    ]


def clean_dates(series: pd.Series, label: str) -> pd.Series:
    """Parse to datetime and null anything outside the plausible window.

    Reported rather than silently dropped: a placeholder date that vanishes
    without comment is indistinguishable from one that was never recorded, and
    the difference matters when reconciling against the source.
    """
    dt = pd.to_datetime(series, errors="coerce")
    lo, hi = PLAUSIBLE_DATES
    implausible = dt.notna() & ((dt < lo) | (dt > hi))
    # Reported once per field. This runs from two call sites, and printing the
    # same warning twice reads as two separate data problems.
    if implausible.any() and label not in _REPORTED:
        _REPORTED.add(label)
        offenders = sorted(dt[implausible].dt.date.unique())[:5]
        print(f"  {label}: {implausible.sum()} implausible date(s) nulled, e.g. {offenders}")
    return dt.mask(implausible)


def _date_key(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce")
    return dt.dt.strftime("%Y%m%d").astype("Int64")


def build_fact(df: pd.DataFrame, authority, decision, app_type) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    f["application_key"] = df.OBJECTID.astype("int64")
    f["application_number"] = df.ApplicationNumber.astype(str).str.strip()

    f["authority_key"] = (
        df.PlanningAuthority.str.strip()
        .map(dict(zip(authority.authority_name, authority.authority_key, strict=True)))
        .astype("Int64")
    )
    f["decision_key"] = (
        df.Decision.map(decision_label)
        .map(dict(zip(decision.decision_raw, decision.decision_key, strict=True)))
        .astype("Int64")
    )
    f["type_key"] = (
        df.ApplicationType.map(normalise_type)
        .map(dict(zip(app_type.application_type, app_type.type_key, strict=True)))
        .astype("Int64")
    )

    received = clean_dates(df.ReceivedDate, "ReceivedDate")
    decided = clean_dates(df.DecisionDate, "DecisionDate")
    published = clean_dates(df.ETL_DATE, "ETL_DATE")

    f["received_date_key"] = _date_key(received)
    f["decision_date_key"] = _date_key(decided)
    f["published_date_key"] = _date_key(published)

    f["days_to_decision"] = (decided - received).dt.days
    f["feed_load_lag_days"] = (published - received).dt.days
    f["days_of_window_remaining_at_feed_load"] = OBSERVATION_WINDOW_DAYS - f["feed_load_lag_days"]

    f["residential_units"] = df.NumResidentialUnits.astype("Int64")
    f["site_area_ha"] = pd.to_numeric(df.AreaofSite, errors="coerce")
    f["floor_area_sqm"] = pd.to_numeric(df.FloorArea, errors="coerce")

    # Null, not zero, where no merit decision exists — see module docstring.
    outcome = df.Decision.map(decision_label).map(classify)
    f["is_refused"] = pd.Series(
        np.where(outcome.eq(Outcome.REFUSED), 1, np.where(outcome.eq(Outcome.GRANTED), 0, np.nan)),
        index=df.index,
    ).astype("Int64")
    f["is_merit_decision"] = outcome.isin([Outcome.GRANTED, Outcome.REFUSED, Outcome.SPLIT]).astype(
        int
    )

    f["latitude"] = pd.to_numeric(df.latitude, errors="coerce")
    f["longitude"] = pd.to_numeric(df.longitude, errors="coerce")
    f["application_count"] = 1  # explicit additive measure; avoids COUNTROWS in every visual
    return f.reset_index(drop=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()

    dim_authority = build_dim_authority(df)
    dim_decision = build_dim_decision(df)
    dim_type = build_dim_type(df)
    fact = build_fact(df, dim_authority, dim_decision, dim_type)

    all_dates = pd.concat(
        [
            clean_dates(df.ReceivedDate, "ReceivedDate"),
            clean_dates(df.DecisionDate, "DecisionDate"),
            clean_dates(df.ETL_DATE, "ETL_DATE"),
        ]
    )
    dim_date = build_dim_date(all_dates)

    tables = {
        "dim_authority": dim_authority,
        "dim_date": dim_date,
        "dim_decision": dim_decision,
        "dim_type": dim_type,
        "fact_application": fact,
    }
    print(f"\n{'table':<22}{'rows':>10}{'cols':>7}{'MB':>8}")
    print("-" * 47)
    for name, table in tables.items():
        # Both formats on purpose: Parquet for a Fabric Lakehouse or Databricks
        # mount, CSV because Power BI Desktop on a locked-down machine may not
        # have the Parquet connector enabled.
        table.to_parquet(OUT / f"{name}.parquet", index=False)
        table.to_csv(OUT / f"{name}.csv", index=False)
        size = (OUT / f"{name}.parquet").stat().st_size / 1e6
        print(f"{name:<22}{len(table):>10,}{len(table.columns):>7}{size:>8.1f}")

    print(f"\nwritten to {OUT}")
    return tables


if __name__ == "__main__":
    main()

# Building the Power BI report

Two routes. Pick by what machine you have.

| | route | what you get |
|---|---|---|
| **Windows** | open `PlanningRadar.pbit` | the full star schema, 27 measures, 2 pages, already built |
| **macOS** | Power BI Service in a browser + `planning_flat.csv` | one flat table, ~18 measures, report built by hand in about 30 minutes |

Both produce a real report you can screenshot. The browser route loses the star
schema, which is a genuine modelling compromise and worth being able to explain
— see *What the flat table costs* at the bottom.

---

## First: make the data

```bash
python -m radar.harvest      # 501,895 applications -> parquet (~11 min)
python bi/star_schema.py     # star schema -> bi/out/*.csv
python bi/quality.py         # 21 checks; non-zero exit on a critical failure
python bi/flat_export.py     # single flat table for the browser route
```

`bi/quality.py` should end **19 passed, 2 failed (0 critical), VERDICT:
publishable**. The two warnings are real characteristics of the source, not
defects: 136 applications are dated as decided before they were received, and
386 merit decisions carry no decision date.

---

## Route A — Windows, `PlanningRadar.pbit`

1. Copy `bi/out/*.csv` to the Windows machine.
2. Open `PlanningRadar.pbit` in Power BI Desktop.
3. When prompted for **DataFolder**, give the directory holding those CSVs —
   for example `C:\PlanningRadar\data`. Backslashes.
4. Load. The fact table is 501,387 rows; first import takes a minute or two.

**This template has never been opened in Power BI.** It was authored on macOS,
where Desktop does not run. Verified: part names, UTF-16 LE encoding with BOM,
JSON validity, every modelled column present in the data, every relationship
endpoint real, exactly one active relationship to `dim_date`, every measure a
visual references actually defined. Not verified: whether Power BI accepts the
schema.

If it refuses to open, Route B loses nothing. The measures are the substance
and they are plain text either way.

---

## Route B — macOS, Power BI Service

Free tier, browser, no Windows needed. `app.powerbi.com` with a Microsoft
work or school account.

### 1. Upload the data

**Workspace → New → Semantic model → Local file →** `bi/out/planning_flat.csv`
(90 MB; the free tier allows 1 GB).

Check it landed: 501,387 rows, 21 columns.

### 2. Fix the column types

The browser guesses types from a sample and gets two wrong every time:

| column | must be | why it matters |
|---|---|---|
| `is_refused` | Whole number | it is blank for 113,312 undecided rows, and the sampler sees only 0s and blanks at first |
| `received_date`, `decision_date` | Date | otherwise they are text and no date filtering works |
| `latitude`, `longitude` | Decimal number | otherwise the map visual refuses them |

Getting `is_refused` wrong is the one that silently corrupts every rate.

### 3. Add the measures, top to bottom

Open `bi/measures_flat.dax` and paste them **one at a time, in file order**,
checking each renders before the next.

That ordering is the point. Tier 2 measures reference Tier 1, so a failure at
measure 9 tells you 1–8 are sound and the fault is in the line you just pasted.
Pasting all eighteen and finding the report blank tells you nothing.

- **Tier 1** (5 measures) — plain counts. If one of these fails, the table did
  not load properly; go back to step 2.
- **Tier 2** (11 measures) — rates, medians, data quality. These are the report.
- **Tier 3** (3 measures) — need a date table; see step 4.

Stopping after Tier 2 gives you a complete, honest report.

### 4. Optional — a date table for Tier 3

**Modeling → New table:**

```dax
Date =
CALENDAR ( DATE ( 1985, 1, 1 ), DATE ( 2032, 12, 31 ) )
```

Then relate `Date[Date]` to `planning_flat[received_date]`, and mark it as a
date table on `Date[Date]`. Without the mark, `SAMEPERIODLASTYEAR` and
`DATESINPERIOD` return wrong answers **silently** rather than erroring — the
worst failure mode a report has.

### 5. Build the pages

**Overview**

| visual | field / measure |
|---|---|
| Card ×4 | `Applications`, `Refusal Rate`, `Median Days to Decision`, `Median Feed Load Lag` |
| Bar chart | axis `authority_name`, value `Refusal Rate (Reliable)` |
| Column chart | axis `type_label`, value `Applications` |
| Column chart | axis `outcome`, value `Applications` — sort by `outcome_sort`, not alphabetically |
| Slicers | `received_year`, `authority_name` |

**Data quality** — the page that makes the report trustworthy rather than
merely tidy:

| visual | measure |
|---|---|
| Card | `Decided Without a Decision Date` |
| Card | `Coverage of Decision Dates` |
| Card | `Loaded With Under 3 Days Left` |
| Card | `Loaded After Window Closed` |
| Bar chart | axis `authority_name`, value `Median Feed Load Lag` |

### 6. Two formatting things that matter

**Sort outcomes by `outcome_sort`.** Alphabetically, "granted" sits between
"duration" and "invalid", which reads as nonsense.

**Set `Refusal Rate` to percentage with one decimal.** It defaults to a raw
decimal, and `0.1273` on a card is not a number anyone reads as 12.7%.

---

## What the flat table costs

Worth being able to say out loud, because it is a real trade-off and an
interviewer may well ask:

- **Size.** 501,387 rows × 21 columns with repeated authority and decision
  strings, against a star schema where those live once in a dimension.
  VertiPaq compresses the repetition well, but the model is bigger and slower.
- **Role-playing dates are gone.** The star schema has three relationships to
  `dim_date` — received, decided, published — with two inactive and activated
  per-measure via `USERELATIONSHIP`. A flat table can only filter on one date
  at a time without extra work.
- **One place to change things becomes many.** Renaming an outcome in the star
  schema is one row in `dim_decision`; here it is a transformation over half a
  million rows.

It is the right shape for getting a working report on screen quickly, and the
wrong shape for production. Both statements are true, and knowing which is
which is the actual skill.

---

## Numbers your report should reproduce

If your figures disagree with these, something is wrong in the model rather
than in the data. All four reconcile exactly against source in `bi/quality.py`.

| | |
|---|---|
| Applications | 501,387 |
| Decided (denominator) | 388,075 |
| Refusals | 49,369 |
| Refusal rate, national | 12.7% |
| Highest authority (≥30 decisions) | Kildare, 19.1% |
| Lowest | Leitrim, 3.5% |

Note these are **raw** per-authority rates. The risk model in `src/radar/risk/`
uses a *smoothed* authority rate — pulled toward the national mean in
proportion to how little evidence a council has — so it reports Tipperary at
3.4% rather than Leitrim at 3.5% as the lowest. Two different measures, both
correct, and quoting one where the other applies is an easy way to look wrong
in a review. This table is the BI figure.

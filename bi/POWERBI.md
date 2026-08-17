# Opening the Power BI model

`PlanningRadar.pbit` is a Power BI template: the model definition, measures and
report pages, without the data. Open it on Windows and point it at the CSVs.

## Steps

1. Build the data if you have not already:
   ```
   python -m radar.harvest      # 501,895 applications -> parquet
   python bi/star_schema.py     # star schema -> bi/out/*.csv
   python bi/quality.py         # 21 checks; exits non-zero on a critical failure
   ```
2. Copy `bi/out/*.csv` to the Windows machine.
3. Open `PlanningRadar.pbit` in Power BI Desktop.
4. When prompted for **DataFolder**, give the directory holding those CSVs
   (for example `C:\PlanningRadar\data`). Use backslashes.
5. Load. The fact table is 501,387 rows and takes a minute or two on first
   import.

## What arrives already built

| | |
|---|---|
| Tables | 5 — one fact, four dimensions |
| Relationships | 6, of which 2 are inactive role-playing dates |
| Measures | 27 |
| Report pages | Overview, Data quality |

`dim_date` is marked as a date table on `[date]`, which the time-intelligence
measures need. Surrogate keys are hidden from the field list.

## If it does not open

**This template was authored on macOS and has never been opened in Power BI**,
because Power BI Desktop does not run there. The container is verified — part
names, UTF-16 LE encoding, JSON validity, every modelled column present in the
data, every relationship endpoint real, exactly one active relationship to
`dim_date`, and every measure a visual references actually defined. What is not
verified is whether Power BI accepts the schema.

If it refuses to open, the fallback costs about ten minutes and loses nothing:

1. New Power BI file, **Get Data > Text/CSV**, load the five CSVs.
2. **Model view**: draw the six relationships in the table above. Set the
   decision and published date links to inactive.
3. Select `dim_date` > **Mark as date table** > `date`.
4. Paste the measures from `measures.dax` one at a time.

The measures are the substance and they are plain text either way.

## Free alternative on macOS

Power BI Service (app.powerbi.com) runs in a browser and will accept the CSVs
directly, though it cannot open a `.pbit`. The model has to be rebuilt by hand
there, following the four steps above.

/* =============================================================================
   Planning Radar — analytical views

   These are the queries a Power BI semantic model or a paginated report sits
   on. Written as views rather than as report-level SQL so the definition of
   "refusal rate" lives in one place: the moment two dashboards each compute it
   inline, they drift, and reconciling them becomes somebody's week.

   Every rate below shares the same denominator rule — merit decisions only.
   Invalid, withdrawn and undecided applications are excluded, because they were
   never judged on planning grounds and including them understates every rate.
   ============================================================================= */

/* ---------------------------------------------------------------------------
   Refusal rate by authority, with a reliability guard.

   Small samples produce dramatic rates. An authority with six decided
   applications showing 50% refusal is noise, and it is invariably the number
   that ends up in a slide. NULLIF plus the HAVING-style filter keeps the row
   but blanks the rate, so the authority still appears in a table with its
   count visible rather than vanishing without explanation.
   --------------------------------------------------------------------------- */
CREATE OR ALTER VIEW mart.vw_refusal_by_authority AS
SELECT
    a.authority_name,
    a.authority_type,
    a.is_dublin,
    COUNT(*)                                              AS applications,
    COUNT(f.is_refused)                                   AS decided,
    SUM(CAST(f.is_refused AS INT))                        AS refusals,
    CASE WHEN COUNT(f.is_refused) >= 30
         THEN CAST(SUM(CAST(f.is_refused AS INT)) AS DECIMAL(10,4))
              / NULLIF(COUNT(f.is_refused), 0)
    END                                                   AS refusal_rate,
    CAST(AVG(CAST(f.days_to_decision AS FLOAT)) AS DECIMAL(10,1)) AS mean_days_to_decision
FROM mart.fact_application AS f
JOIN mart.dim_authority    AS a ON a.authority_key = f.authority_key
GROUP BY a.authority_name, a.authority_type, a.is_dublin;
GO


/* ---------------------------------------------------------------------------
   Monthly trend by receipt date, with a rolling twelve-month rate.

   Planning receipts are strongly seasonal — filings collapse over Christmas and
   in August — so a month-on-month rate is mostly calendar noise. The window
   function gives the smoothed series the report should actually plot.
   --------------------------------------------------------------------------- */
CREATE OR ALTER VIEW mart.vw_monthly_trend AS
WITH monthly AS (
    SELECT
        d.year_month,
        MIN(d.[date])                  AS month_start,
        COUNT(*)                       AS applications,
        COUNT(f.is_refused)            AS decided,
        SUM(CAST(f.is_refused AS INT)) AS refusals
    FROM mart.fact_application AS f
    JOIN mart.dim_date         AS d ON d.date_key = f.received_date_key
    GROUP BY d.year_month
)
SELECT
    year_month,
    month_start,
    applications,
    decided,
    refusals,
    CAST(refusals AS DECIMAL(10,4)) / NULLIF(decided, 0) AS refusal_rate,
    /* ROWS, not RANGE. With RANGE and a non-unique ordering column the frame
       includes every peer row, which silently widens the window. */
    SUM(refusals) OVER (ORDER BY month_start ROWS BETWEEN 11 PRECEDING AND CURRENT ROW)
        * 1.0
        / NULLIF(SUM(decided) OVER (ORDER BY month_start ROWS BETWEEN 11 PRECEDING AND CURRENT ROW), 0)
        AS refusal_rate_rolling_12m,
    LAG(applications, 12) OVER (ORDER BY month_start) AS applications_same_month_last_year
FROM monthly;
GO


/* ---------------------------------------------------------------------------
   Publication lag: how much of the 35-day objection window is gone before the
   application is public. The measure this whole project exists to expose.
   --------------------------------------------------------------------------- */
CREATE OR ALTER VIEW mart.vw_publication_lag AS
WITH percentiles AS (
    /* PERCENTILE_CONT is a window function in T-SQL, with no GROUP BY form, so
       it produces one row per input row. SELECT DISTINCT over the partition key
       collapses that back to one row per authority — the standard idiom, and
       considerably less fragile than the CROSS APPLY this replaced. */
    SELECT DISTINCT
        authority_key,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY publication_lag_days)
            OVER (PARTITION BY authority_key) AS median_lag_days,
        PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY publication_lag_days)
            OVER (PARTITION BY authority_key) AS p90_lag_days
    FROM mart.fact_application
    WHERE publication_lag_days IS NOT NULL
),
aggregates AS (
    SELECT
        authority_key,
        COUNT(*)                    AS applications_with_lag,
        MIN(publication_lag_days)   AS min_lag_days,
        MAX(publication_lag_days)   AS max_lag_days,
        SUM(CASE WHEN days_of_window_remaining_at_publication BETWEEN 0 AND 3
                 THEN 1 ELSE 0 END) AS published_with_under_3_days_left,
        SUM(CASE WHEN days_of_window_remaining_at_publication < 0
                 THEN 1 ELSE 0 END) AS published_after_window_closed
    FROM mart.fact_application
    WHERE publication_lag_days IS NOT NULL
    GROUP BY authority_key
)
SELECT
    a.authority_name,
    g.applications_with_lag,
    g.min_lag_days,
    p.median_lag_days,
    p.p90_lag_days,
    g.max_lag_days,
    g.published_with_under_3_days_left,
    g.published_after_window_closed
FROM aggregates       AS g
JOIN percentiles      AS p ON p.authority_key = g.authority_key
JOIN mart.dim_authority AS a ON a.authority_key = g.authority_key;
GO


/* ---------------------------------------------------------------------------
   Applications still inside the statutory observation window.

   The operational view: what a resident can still object to today. Uses
   CAST(GETDATE() AS DATE) so the boundary is a whole day and an application
   does not drop out mid-afternoon.
   --------------------------------------------------------------------------- */
CREATE OR ALTER VIEW mart.vw_open_for_observations AS
SELECT
    f.application_number,
    a.authority_name,
    dr.[date]                                        AS received_date,
    DATEADD(DAY, 35, dr.[date])                      AS observation_deadline,
    DATEDIFF(DAY, CAST(GETDATE() AS DATE), DATEADD(DAY, 35, dr.[date])) AS days_left,
    f.publication_lag_days,
    f.residential_units,
    t.type_label,
    f.latitude,
    f.longitude
FROM mart.fact_application AS f
JOIN mart.dim_authority    AS a  ON a.authority_key = f.authority_key
JOIN mart.dim_type         AS t  ON t.type_key      = f.type_key
JOIN mart.dim_date         AS dr ON dr.date_key     = f.received_date_key
WHERE DATEADD(DAY, 35, dr.[date]) >= CAST(GETDATE() AS DATE);
GO


/* ---------------------------------------------------------------------------
   Reconciliation view: mart against source control totals.

   Exposed as a view so the check is runnable by anyone with read access rather
   than living only inside the Python pipeline. In a regulated environment the
   person asking "does this tie out" is rarely the person who can run the ETL.
   --------------------------------------------------------------------------- */
CREATE OR ALTER VIEW mart.vw_reconciliation AS
SELECT 'fact row count'      AS measure_name, CAST(COUNT(*) AS BIGINT) AS mart_value FROM mart.fact_application
UNION ALL
SELECT 'distinct authorities', COUNT(DISTINCT authority_key) FROM mart.fact_application
UNION ALL
SELECT 'merit decisions',      SUM(CAST(is_merit_decision AS INT)) FROM mart.fact_application
UNION ALL
SELECT 'refusals',             SUM(CAST(is_refused AS INT)) FROM mart.fact_application
UNION ALL
SELECT 'decided (denominator)', COUNT(is_refused) FROM mart.fact_application
UNION ALL
SELECT 'orphaned authority keys',
       COUNT(*) FROM mart.fact_application f
       LEFT JOIN mart.dim_authority a ON a.authority_key = f.authority_key
       WHERE a.authority_key IS NULL;
GO

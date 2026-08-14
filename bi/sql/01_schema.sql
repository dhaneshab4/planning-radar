/* =============================================================================
   Planning Radar — reporting mart, T-SQL DDL
   Target: Azure SQL / SQL Server 2019+ / Microsoft Fabric Warehouse

   Written as a Kimball star: one fact at application grain, four conformed
   dimensions. The clustered columnstore index on the fact is the decision that
   matters most here — 501,387 rows scanned for aggregate queries is exactly the
   workload columnstore exists for, and it is what lets a Power BI Import
   refresh or a DirectQuery aggregate finish in seconds rather than minutes.

   Surrogate integer keys rather than natural keys throughout. The natural key
   for an application is (authority, reference), a pair of strings, and joining
   half a million rows on a composite varchar key is both slower and larger in
   the columnstore dictionary than a 4-byte int.
   ============================================================================= */

IF SCHEMA_ID('mart') IS NULL EXEC('CREATE SCHEMA mart');
GO

/* ------------------------------------------------------------- dimensions */

DROP TABLE IF EXISTS mart.fact_application;
DROP TABLE IF EXISTS mart.dim_authority;
DROP TABLE IF EXISTS mart.dim_date;
DROP TABLE IF EXISTS mart.dim_decision;
DROP TABLE IF EXISTS mart.dim_type;
GO

CREATE TABLE mart.dim_authority (
    authority_key   INT           NOT NULL PRIMARY KEY,
    authority_name  NVARCHAR(120) NOT NULL,
    authority_type  NVARCHAR(20)  NOT NULL,   -- City / County / City and County
    is_dublin       BIT           NOT NULL
);
GO

CREATE TABLE mart.dim_date (
    date_key     INT          NOT NULL PRIMARY KEY,   -- yyyymmdd
    [date]       DATE         NOT NULL,
    [year]       SMALLINT     NOT NULL,
    [quarter]    CHAR(2)      NOT NULL,
    [month]      TINYINT      NOT NULL,
    month_name   CHAR(3)      NOT NULL,
    year_month   CHAR(7)      NOT NULL,
    day_of_week  CHAR(3)      NOT NULL,
    is_weekend   BIT          NOT NULL,
    fiscal_year  SMALLINT     NOT NULL
);
GO

CREATE TABLE mart.dim_decision (
    decision_key      INT           NOT NULL PRIMARY KEY,
    decision_raw      NVARCHAR(200) NOT NULL,
    /* Nine outcomes derived from 154 raw strings. CONDITIONAL is mapped to
       'granted' — it is 47.5% of the corpus and is the normal Irish approval,
       not a hedge. */
    outcome           NVARCHAR(20)  NOT NULL,
    /* Merit decisions only may enter a refusal rate. Invalid and withdrawn
       applications were never assessed on planning grounds. */
    is_merit_decision BIT           NOT NULL,
    is_refusal        BIT           NOT NULL,
    outcome_sort      TINYINT       NOT NULL
);
GO

CREATE TABLE mart.dim_type (
    type_key         INT          NOT NULL PRIMARY KEY,
    application_type NVARCHAR(40) NOT NULL,
    type_label       NVARCHAR(40) NOT NULL
);
GO

/* ------------------------------------------------------------------- fact */

CREATE TABLE mart.fact_application (
    application_key    BIGINT        NOT NULL,
    application_number NVARCHAR(60)  NOT NULL,

    authority_key      INT           NOT NULL,
    decision_key       INT           NOT NULL,
    type_key           INT           NOT NULL,

    /* Three role-playing dates. Nullable because an application may not be
       decided, and a sentinel "unknown date" row would quietly appear in every
       date-filtered visual. */
    received_date_key  INT           NULL,
    decision_date_key  INT           NULL,
    published_date_key INT           NULL,

    days_to_decision                          INT NULL,
    publication_lag_days                      INT NULL,
    days_of_window_remaining_at_publication   INT NULL,

    residential_units  INT           NULL,
    site_area_ha       DECIMAL(12,4) NULL,
    floor_area_sqm     DECIMAL(12,2) NULL,

    /* NULL where no merit decision exists. Storing 0 would fold 113,000
       undecided applications into the refusal denominator and understate every
       rate on the report. */
    is_refused         TINYINT       NULL,
    is_merit_decision  BIT           NOT NULL,

    latitude           DECIMAL(9,6)  NULL,
    longitude          DECIMAL(9,6)  NULL,
    application_count  TINYINT       NOT NULL DEFAULT 1,

    CONSTRAINT pk_fact_application PRIMARY KEY NONCLUSTERED (application_key),
    CONSTRAINT fk_fact_authority FOREIGN KEY (authority_key) REFERENCES mart.dim_authority(authority_key),
    CONSTRAINT fk_fact_decision  FOREIGN KEY (decision_key)  REFERENCES mart.dim_decision(decision_key),
    CONSTRAINT fk_fact_type      FOREIGN KEY (type_key)      REFERENCES mart.dim_type(type_key),
    CONSTRAINT fk_fact_received  FOREIGN KEY (received_date_key)  REFERENCES mart.dim_date(date_key),
    CONSTRAINT fk_fact_decided   FOREIGN KEY (decision_date_key)  REFERENCES mart.dim_date(date_key),
    CONSTRAINT fk_fact_published FOREIGN KEY (published_date_key) REFERENCES mart.dim_date(date_key),
    /* Domain constraint rather than a trust-me convention: the DAX refusal rate
       sums this column, so anything other than 0/1/NULL corrupts every rate. */
    CONSTRAINT ck_is_refused CHECK (is_refused IN (0, 1))
);
GO

/* Columnstore for the analytic scans, plus a rowstore index on the foreign keys
   most reports slice by. The PK is NONCLUSTERED so the clustered columnstore
   can be the storage layout. */
CREATE CLUSTERED COLUMNSTORE INDEX cci_fact_application ON mart.fact_application;
GO
CREATE NONCLUSTERED INDEX ix_fact_authority_received
    ON mart.fact_application (authority_key, received_date_key)
    INCLUDE (is_refused, is_merit_decision);
GO

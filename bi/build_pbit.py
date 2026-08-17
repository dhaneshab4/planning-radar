"""Author a Power BI template (.pbit) — model, relationships, measures, report.

Power BI Desktop is Windows-only, and this project was built on a Mac. But
`.pbit` is an open format: a ZIP containing JSON, with no proprietary binary
payload, because a template carries the *definition* of a model rather than a
compiled copy of the data. So the model can be authored here and opened intact
on any Windows machine.

What that produces is a real Power BI file — five tables, six relationships
(two of them inactive role-playing dates), a marked date table, 27 measures and
two report pages — rather than a folder of CSVs and a page of DAX for someone
else to assemble.

Two format details are load-bearing and neither is guessable:

**The JSON parts are UTF-16 LE with a BOM.** Power BI writes them that way and
refuses to open a template whose `DataModelSchema` is UTF-8 — it reports a
generic "unable to open" with nothing to go on. `Version` and
`[Content_Types].xml` are the exceptions and stay ASCII/UTF-8.

**Data is bound by a parameter, not a hardcoded path.** `DataFolder` is declared
as an M parameter, so Power BI prompts for it on open. Embedding an absolute
Mac path would make the template unopenable anywhere else, which rather defeats
the purpose of shipping one.

Honest limitation, stated because it matters: this file has never been opened
in Power BI. It cannot be, here. What is verified is that the ZIP structure and
part names match the format, every JSON part parses, the encodings are right,
and every column and relationship referenced by the model exists in the data.
Whether Power BI accepts the schema is unproven until someone opens it.

    python bi/build_pbit.py
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "bi" / "out"
OUT = ROOT / "bi" / "PlanningRadar.pbit"

MEASURES_FILE = ROOT / "bi" / "measures.dax"

#: Power BI's own locale stamp. en-IE would be more apt for Irish planning data
#: but en-GB is what Desktop writes by default and is the safer bet for a file
#: that has to open somewhere else.
CULTURE = "en-GB"


# --------------------------------------------------------------------- tables
def m_query(table: str, columns: list[tuple[str, str]]) -> str:
    """Power Query M for one CSV, typed explicitly.

    Explicit types rather than `Table.TransformColumnTypes` with type detection:
    on a 501,387-row CSV, Power BI samples the first 200 rows to infer types and
    gets `is_refused` wrong, because its first several hundred values are all
    blank or 0 and it settles on Int64 before meeting a null.
    """
    transforms = ", ".join(f'{{"{name}", {kind}}}' for name, kind in columns)
    return (
        "let\n"
        f'    Source = Csv.Document(File.Contents(DataFolder & "/{table}.csv"), '
        '[Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),\n'
        "    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),\n"
        f"    Typed = Table.TransformColumnTypes(Promoted, {{{transforms}}})\n"
        "in\n"
        "    Typed"
    )


INT, TEXT, BOOL, DATE, REAL = "Int64.Type", "type text", "type logical", "type date", "type number"

TABLES: dict[str, list[tuple[str, str]]] = {
    "dim_authority": [
        ("authority_key", INT),
        ("authority_name", TEXT),
        ("authority_type", TEXT),
        ("is_dublin", BOOL),
    ],
    "dim_date": [
        ("date_key", INT),
        ("date", DATE),
        ("year", INT),
        ("quarter", TEXT),
        ("month", INT),
        ("month_name", TEXT),
        ("year_month", TEXT),
        ("day_of_week", TEXT),
        ("is_weekend", BOOL),
        ("fiscal_year", INT),
    ],
    "dim_decision": [
        ("decision_key", INT),
        ("decision_raw", TEXT),
        ("outcome", TEXT),
        ("is_merit_decision", BOOL),
        ("is_refusal", BOOL),
        ("outcome_sort", INT),
    ],
    "dim_type": [
        ("type_key", INT),
        ("application_type", TEXT),
        ("type_label", TEXT),
    ],
    "fact_application": [
        ("application_key", INT),
        ("application_number", TEXT),
        ("authority_key", INT),
        ("decision_key", INT),
        ("type_key", INT),
        ("received_date_key", INT),
        ("decision_date_key", INT),
        ("published_date_key", INT),
        ("days_to_decision", INT),
        ("feed_load_lag_days", INT),
        ("days_of_window_remaining_at_feed_load", INT),
        ("residential_units", INT),
        ("site_area_ha", REAL),
        ("floor_area_sqm", REAL),
        ("is_refused", INT),
        ("is_merit_decision", INT),
        ("latitude", REAL),
        ("longitude", REAL),
        ("application_count", INT),
    ],
}

#: M type -> tabular data type.
TABULAR_TYPE = {INT: "int64", TEXT: "string", BOOL: "boolean", DATE: "dateTime", REAL: "double"}

#: Columns hidden from the field list. Surrogate keys are meaningless to a
#: report author and a visible `authority_key` invites someone to drag it onto
#: a chart and count it.
HIDDEN = {
    "authority_key",
    "decision_key",
    "type_key",
    "date_key",
    "received_date_key",
    "decision_date_key",
    "published_date_key",
    "application_key",
    "outcome_sort",
}

RELATIONSHIPS = [
    ("fact_application", "authority_key", "dim_authority", "authority_key", True),
    ("fact_application", "decision_key", "dim_decision", "decision_key", True),
    ("fact_application", "type_key", "dim_type", "type_key", True),
    # Role-playing dates: Power BI permits one active relationship between two
    # tables, so decision and published are inactive and activated per-measure
    # with USERELATIONSHIP.
    ("fact_application", "received_date_key", "dim_date", "date_key", True),
    ("fact_application", "decision_date_key", "dim_date", "date_key", False),
    ("fact_application", "published_date_key", "dim_date", "date_key", False),
]


# ------------------------------------------------------------------- measures
def parse_measures(path: Path) -> list[tuple[str, str]]:
    """Read `Name = expression` blocks out of the .dax library.

    The file is the single source of truth for the measures — parsing it rather
    than duplicating them here means the template and the documented library
    cannot drift.
    """
    text = re.sub(r"^\s*//.*$", "", path.read_text(), flags=re.M)
    measures, name, body = [], None, []
    for line in text.splitlines():
        # A measure header starts at column 0. DAX VAR declarations are indented
        # inside a measure body, and without the anchor the parser lifted
        # "VAR Previous", "VAR Selected" and "VAR Period" out as measures of
        # their own — and swallowed "Applications YoY %", whose body they were.
        header = re.match(r"^(?!VAR\b)([A-Z][\w %()\-\.]*?)\s*=\s*$", line)
        inline = re.match(r"^(?!VAR\b)([A-Z][\w %()\-\.]*?)\s*=\s*(\S.*)$", line)
        if header or inline:
            if name and any(b.strip() for b in body):
                measures.append((name, "\n".join(body).strip()))
            name = (header or inline).group(1).strip()
            body = [inline.group(2)] if inline else []
        elif name is not None:
            body.append(line)
    if name and any(b.strip() for b in body):
        measures.append((name, "\n".join(body).strip()))

    assert not any(n.startswith("VAR") for n, _ in measures), "a DAX VAR was parsed as a measure"
    return measures


FORMATS = {
    "Rate": "0.0%",
    "Share": "0.0%",
    "%": "0.0%",
    "Index": "0.00",
    "Median": "0",
    "Applications": "#,0",
    "Refusals": "#,0",
    "Grants": "#,0",
}


def format_for(name: str) -> str | None:
    for token, fmt in FORMATS.items():
        if token in name:
            return fmt
    return None


# ---------------------------------------------------------------------- model
def build_model(measures: list[tuple[str, str]]) -> dict:
    tables = []
    for table, columns in TABLES.items():
        cols = [
            {
                "name": name,
                "dataType": TABULAR_TYPE[kind],
                "isHidden": name in HIDDEN,
                "sourceColumn": name,
                "summarizeBy": "none",
                **({"formatString": "Long Date"} if kind == DATE else {}),
            }
            for name, kind in columns
        ]
        entry: dict = {
            "name": table,
            "columns": cols,
            "partitions": [
                {
                    "name": table,
                    "mode": "import",
                    "source": {"type": "m", "expression": m_query(table, columns)},
                }
            ],
        }
        if table == "dim_date":
            # Marked as a date table. Without this, DATEADD and
            # SAMEPERIODLASTYEAR return wrong results silently rather than
            # erroring, which is the worst possible failure for a report.
            entry["dataCategory"] = "Time"
            for c in entry["columns"]:
                if c["name"] == "date":
                    c["isKey"] = True
        if table == "dim_decision":
            for c in entry["columns"]:
                if c["name"] == "outcome":
                    c["sortByColumn"] = "outcome_sort"
        if table == "fact_application":
            entry["measures"] = [
                {
                    "name": name,
                    "expression": expression,
                    **({"formatString": fmt} if (fmt := format_for(name)) else {}),
                }
                for name, expression in measures
            ]
        tables.append(entry)

    return {
        "name": "PlanningRadar",
        "compatibilityLevel": 1550,
        "model": {
            "culture": CULTURE,
            "dataAccessOptions": {"legacyRedirects": True, "returnErrorValuesAsNull": True},
            "defaultPowerBIDataSourceVersion": "powerBI_V3",
            "sourceQueryCulture": CULTURE,
            "tables": tables,
            "relationships": [
                {
                    "name": f"{ft}_{fc}_to_{tt}_{tc}",
                    "fromTable": ft,
                    "fromColumn": fc,
                    "toTable": tt,
                    "toColumn": tc,
                    "isActive": active,
                    "crossFilteringBehavior": "oneDirection",
                }
                for ft, fc, tt, tc, active in RELATIONSHIPS
            ],
            "expressions": [
                {
                    "name": "DataFolder",
                    "kind": "m",
                    # Prompted on open. An absolute Mac path here would make the
                    # template unopenable anywhere but this laptop.
                    "expression": '"C:\\PlanningRadar\\data" meta '
                    '[IsParameterQuery=true, Type="Text", '
                    "IsParameterQueryRequired=true]",
                }
            ],
            "annotations": [{"name": "__PBI_TimeIntelligenceEnabled", "value": "0"}],
        },
    }


# --------------------------------------------------------------------- report
def visual(x, y, w, h, config: dict) -> dict:
    return {"x": x, "y": y, "width": w, "height": h, "config": json.dumps(config)}


def card(x, y, w, h, measure: str, title: str) -> dict:
    return visual(
        x,
        y,
        w,
        h,
        {
            "name": f"card_{measure.replace(' ', '_')}",
            "layouts": [{"id": 0, "position": {"x": x, "y": y, "width": w, "height": h}}],
            "singleVisual": {
                "visualType": "card",
                "projections": {"Values": [{"queryRef": f"fact_application.{measure}"}]},
                "prototypeQuery": {
                    "Version": 2,
                    "From": [{"Name": "f", "Entity": "fact_application", "Type": 0}],
                    "Select": [
                        {
                            "Measure": {
                                "Expression": {"SourceRef": {"Source": "f"}},
                                "Property": measure,
                            },
                            "Name": f"fact_application.{measure}",
                        }
                    ],
                },
                "vcObjects": {
                    "title": [
                        {
                            "properties": {
                                "text": {"expr": {"Literal": {"Value": f"'{title}'"}}},
                                "show": {"expr": {"Literal": {"Value": "true"}}},
                            }
                        }
                    ]
                },
            },
        },
    )


def chart(
    x, y, w, h, visual_type: str, category: tuple[str, str], measure: str, title: str
) -> dict:
    table, column = category
    return visual(
        x,
        y,
        w,
        h,
        {
            "name": f"{visual_type}_{column}_{measure.replace(' ', '_')}",
            "layouts": [{"id": 0, "position": {"x": x, "y": y, "width": w, "height": h}}],
            "singleVisual": {
                "visualType": visual_type,
                "projections": {
                    "Category": [{"queryRef": f"{table}.{column}"}],
                    "Y": [{"queryRef": f"fact_application.{measure}"}],
                },
                "prototypeQuery": {
                    "Version": 2,
                    "From": [
                        {"Name": "d", "Entity": table, "Type": 0},
                        {"Name": "f", "Entity": "fact_application", "Type": 0},
                    ],
                    "Select": [
                        {
                            "Column": {
                                "Expression": {"SourceRef": {"Source": "d"}},
                                "Property": column,
                            },
                            "Name": f"{table}.{column}",
                        },
                        {
                            "Measure": {
                                "Expression": {"SourceRef": {"Source": "f"}},
                                "Property": measure,
                            },
                            "Name": f"fact_application.{measure}",
                        },
                    ],
                },
                "vcObjects": {
                    "title": [
                        {
                            "properties": {
                                "text": {"expr": {"Literal": {"Value": f"'{title}'"}}},
                                "show": {"expr": {"Literal": {"Value": "true"}}},
                            }
                        }
                    ]
                },
            },
        },
    )


def build_report() -> dict:
    """Two pages: the overview a stakeholder opens, and the quality page.

    The quality page exists because a report that hides its own caveats invites
    the reader to trust figures the data does not support. 136 applications are
    dated as decided before they were received; somebody looking at
    time-to-decision should be able to see that without asking.
    """
    overview = {
        "name": "Overview",
        "displayName": "Overview",
        "width": 1280,
        "height": 720,
        "visualContainers": [
            card(16, 16, 200, 120, "Applications", "Applications"),
            card(232, 16, 200, 120, "Refusal Rate", "Refusal rate"),
            card(448, 16, 200, 120, "Median Days to Decision", "Median days to decision"),
            card(664, 16, 200, 120, "Median Feed Load Lag", "Median dataset lag (days)"),
            chart(
                16,
                152,
                620,
                300,
                "clusteredBarChart",
                ("dim_authority", "authority_name"),
                "Refusal Rate (Reliable)",
                "Refusal rate by authority (30+ decisions)",
            ),
            chart(
                652,
                152,
                612,
                300,
                "lineChart",
                ("dim_date", "year_month"),
                "Refusal Rate Rolling 12M",
                "Refusal rate, rolling 12 months",
            ),
            chart(
                16,
                468,
                620,
                236,
                "columnChart",
                ("dim_type", "type_label"),
                "Applications",
                "Applications by type",
            ),
            chart(
                652,
                468,
                612,
                236,
                "columnChart",
                ("dim_decision", "outcome"),
                "Applications",
                "Outcomes",
            ),
        ],
    }
    quality = {
        "name": "DataQuality",
        "displayName": "Data quality",
        "width": 1280,
        "height": 720,
        "visualContainers": [
            card(
                16,
                16,
                240,
                120,
                "Decided Without a Decision Date",
                "Merit decisions with no decision date",
            ),
            card(272, 16, 240, 120, "Coverage of Decision Dates", "Decision date coverage"),
            card(
                528,
                16,
                240,
                120,
                "Loaded With Under 3 Days Left",
                "Loaded with <3 days left to object",
            ),
            chart(
                16,
                152,
                1248,
                320,
                "clusteredBarChart",
                ("dim_authority", "authority_name"),
                "Median Feed Load Lag",
                "Median days from receipt to entering this dataset (35-day window)",
            ),
        ],
    }
    return {
        "config": json.dumps({"version": "5.43", "themeCollection": {}}),
        "layoutOptimization": 0,
        "resourcePackages": [],
        "sections": [overview, quality],
    }


# ----------------------------------------------------------------------- write
def write_pbit(model: dict, report: dict, out: Path) -> Path:
    """Assemble the ZIP with the encodings Power BI expects."""
    content_types = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="json" ContentType="" />'
        '<Default Extension="xml" ContentType="" />'
        '<Override PartName="/Version" ContentType="" />'
        '<Override PartName="/DataModelSchema" ContentType="" />'
        '<Override PartName="/Report/Layout" ContentType="" />'
        '<Override PartName="/Settings" ContentType="" />'
        '<Override PartName="/Metadata" ContentType="" />'
        "</Types>"
    )
    metadata = {
        "Version": 3,
        "AutoCreatedRelationships": [],
        "FileDescription": (
            "Planning Radar — 501,387 Irish planning applications. Star schema with "
            "role-playing dates. Set DataFolder to the directory containing the "
            "bi/out CSV exports when prompted."
        ),
    }

    # UTF-16 LE with BOM for the JSON parts. Power BI writes them that way and
    # rejects UTF-8 with an unhelpful generic error.
    u16 = lambda o: json.dumps(o, indent=2, ensure_ascii=False).encode("utf-16-le")  # noqa: E731
    bom = b"\xff\xfe"

    # Fixed timestamps so the template is byte-reproducible. ZipFile stamps
    # entries with the current time by default, which makes a committed binary
    # show as modified on every rebuild and hides real changes in the churn.
    epoch = (1980, 1, 1, 0, 0, 0)

    def add(z, name: str, payload: bytes | str) -> None:
        info = zipfile.ZipInfo(name, date_time=epoch)
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, payload)

    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w") as z:
        add(z, "[Content_Types].xml", content_types)
        add(z, "Version", "1.0")
        add(z, "DataModelSchema", bom + u16(model))
        add(z, "Report/Layout", bom + u16(report))
        add(z, "Settings", bom + u16({"Version": 4}))
        add(z, "Metadata", bom + u16(metadata))
    return out


def verify(path: Path, model: dict) -> None:
    """Check everything checkable without Power BI.

    Not a substitute for opening the file. It confirms the container is
    well-formed and internally consistent, which is where an authored template
    most often goes wrong, and says nothing about whether Power BI likes the
    schema.
    """
    import pandas as pd

    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        required = {
            "[Content_Types].xml",
            "Version",
            "DataModelSchema",
            "Report/Layout",
            "Settings",
            "Metadata",
        }
        assert required <= names, f"missing parts: {required - names}"
        for part in ("DataModelSchema", "Report/Layout", "Settings", "Metadata"):
            raw = z.read(part)
            assert raw[:2] == b"\xff\xfe", f"{part} is missing the UTF-16 LE BOM"
            json.loads(raw[2:].decode("utf-16-le"))  # raises if malformed

    # Every modelled column must exist in the data, and vice versa for the ones
    # the report needs. A typo here opens as an empty visual, not an error.
    for table, columns in TABLES.items():
        actual = set(pd.read_parquet(DATA / f"{table}.parquet").columns)
        declared = {c for c, _ in columns}
        assert declared <= actual, f"{table}: modelled but absent: {declared - actual}"

    # Every relationship endpoint must be a declared column.
    declared = {t: {c for c, _ in cols} for t, cols in TABLES.items()}
    for ft, fc, tt, tc, _ in RELATIONSHIPS:
        assert fc in declared[ft], f"relationship references missing {ft}.{fc}"
        assert tc in declared[tt], f"relationship references missing {tt}.{tc}"

    active_to_date = sum(1 for _, _, tt, _, active in RELATIONSHIPS if tt == "dim_date" and active)
    assert active_to_date == 1, (
        f"{active_to_date} active relationships to dim_date; Power BI permits one"
    )

    date_table = next(t for t in model["model"]["tables"] if t["name"] == "dim_date")
    assert date_table.get("dataCategory") == "Time", "dim_date is not marked as a date table"

    # Every measure a visual references must exist. A stale name here renders as
    # an empty visual rather than an error, which is the hardest kind of broken
    # report to notice — and it had already happened once, after a column rename
    # left the DAX pointing at publication_lag_days.
    fact = next(t for t in model["model"]["tables"] if t["name"] == "fact_application")
    defined = {m["name"] for m in fact["measures"]}
    with zipfile.ZipFile(path) as z:
        layout = json.loads(z.read("Report/Layout")[2:].decode("utf-16-le"))
    referenced = set()
    for section in layout["sections"]:
        for container in section["visualContainers"]:
            for ref in re.findall(r"fact_application\.([\w %()\-\.]+?)\"", container["config"]):
                referenced.add(ref)
    missing = referenced - defined
    assert not missing, f"report references measures that do not exist: {sorted(missing)}"


def main():
    measures = parse_measures(MEASURES_FILE)
    model = build_model(measures)
    report = build_report()
    path = write_pbit(model, report, OUT)
    verify(path, model)

    size = path.stat().st_size / 1024
    print(f"wrote {path.relative_to(ROOT)}  ({size:.0f} KB)")
    print(f"  tables        {len(TABLES)}")
    print(
        f"  relationships {len(RELATIONSHIPS)} "
        f"({sum(1 for *_, a in RELATIONSHIPS if not a)} inactive, role-playing dates)"
    )
    print(f"  measures      {len(measures)}")
    print(f"  report pages  {len(report['sections'])}")
    print("\nstructure verified: parts, UTF-16 encoding, JSON validity,")
    print("column existence, relationship endpoints, single active date relationship.")
    print("NOT verified: whether Power BI accepts the schema — untestable on macOS.")
    for name, _ in measures:
        print(f"    measure: {name}")


if __name__ == "__main__":
    main()

"""Measure the groundedness checker by attacking it.

A checker that never fires has a perfect false-positive rate and is worthless.
A checker that fires on everything catches every fabrication and makes the
product useless. The only way to know which one you have is to feed it text
whose correctness is known in advance — and hand-labelling summaries does not
scale past a few dozen.

So the ground truth is constructed instead. Start from a summary that is true
by construction (the deterministic template, assembled from the record's own
fields), then corrupt it in ways that mirror how a language model actually goes
wrong: inflating a count, inventing a decision, adding a plausible storey
number, writing a quantity as a word. Each corruption is a known positive; each
untouched template is a known negative.

That yields two numbers that matter:

* **Detection rate** — the share of corruptions caught. Misses here are
  fabrications that would reach a reader.
* **False-positive rate** — the share of faithful summaries wrongly rejected.
  Every one of these is a reader pushed to the stilted fallback for no reason.

The corruptions are generated deterministically from a fixed seed so the
numbers are comparable between runs and a regression is visible.

    python eval/groundedness_eval.py
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from radar.llm.groundedness import check  # noqa: E402
from radar.llm.summarise import template_summary  # noqa: E402
from radar.model import Application  # noqa: E402

SEED = 20260814
OUT = ROOT / "eval" / "groundedness_report.json"

_WORD = {2: "two", 3: "three", 6: "six", 9: "nine", 12: "twelve", 30: "thirty"}


@dataclass
class Case:
    kind: str
    text: str
    should_flag: bool
    app: Application
    """Carried on the case rather than zipped alongside it.

    Applications yield different numbers of cases — a record that already has a
    decision gets no invented-decision case — so pairing two parallel lists by
    index silently checks one application's text against another's evidence.
    """


def corruptions(app: Application, summary: str, rng: random.Random) -> list[Case]:
    """Produce the ways a model plausibly goes wrong on this record."""
    cases: list[Case] = []

    # A count that is not in the record, attached to a scale noun. Chosen to
    # avoid numbers the record already contains, so the case is unambiguous.
    present = set(re.findall(r"\d+", summary))
    invented = next((str(n) for n in (7, 9, 14, 23, 41) if str(n) not in present), "97")
    cases.append(
        Case(
            "invented_storeys",
            f"{summary} The building will be {invented} storeys tall.",
            True,
            app,
        )
    )
    cases.append(Case("invented_units", f"{summary} It provides {invented} apartments.", True, app))

    # The same claim spelled out, which an earlier checker could not see at all.
    word = _WORD[rng.choice([6, 9, 12, 30])]
    cases.append(
        Case("invented_units_as_word", f"{summary} It provides {word} apartments.", True, app)
    )

    # A decision the record does not record.
    if not app.decision:
        cases.append(
            Case("invented_decision", f"{summary} The council granted permission.", True, app)
        )
        cases.append(
            Case("invented_refusal", f"{summary} This application was refused.", True, app)
        )

    # Irish phrasing, which the sentence splitter used to break apart.
    cases.append(
        Case(
            "invented_count_abbreviated",
            f"{summary} The scheme has {invented} no. dwellings.",
            True,
            app,
        )
    )

    # Paraphrase that adds no facts: must NOT be flagged.
    cases.append(
        Case(
            "harmless_paraphrase",
            f"{summary} Neighbours may wish to read the full application.",
            False,
            app,
        )
    )
    return cases


def build_cases(apps: list[Application], rng: random.Random) -> list[Case]:
    cases: list[Case] = []
    for app in apps:
        summary = template_summary(app)
        # The template is assembled from the record's own fields, so it is true
        # by construction and any flag raised on it is a false positive.
        cases.append(Case("faithful_template", summary, False, app))
        cases.extend(corruptions(app, summary, rng))
    return cases


def run(n: int = 120) -> dict:
    from radar.sources.npadb import NPADB

    rng = random.Random(SEED)
    with NPADB() as db:
        apps, _ = db.fetch(where="DevelopmentDescription IS NOT NULL", limit=n)
    apps = apps[:n]
    cases = build_cases(apps, rng)

    by_kind: dict[str, dict[str, int]] = {}
    tp = fp = tn = fn = 0
    misses: list[str] = []
    false_alarms: list[str] = []

    for case in cases:
        result = check(case.text, case.app.evidence())
        flagged = not result.grounded
        stats = by_kind.setdefault(case.kind, {"n": 0, "flagged": 0})
        stats["n"] += 1
        stats["flagged"] += int(flagged)

        if case.should_flag and flagged:
            tp += 1
        elif case.should_flag and not flagged:
            fn += 1
            if len(misses) < 5:
                misses.append(f"[{case.kind}] {case.text[-90:]}")
        elif not case.should_flag and flagged:
            fp += 1
            if len(false_alarms) < 5:
                false_alarms.append(f"[{case.kind}] {result.reason} :: {case.text[:90]}")
        else:
            tn += 1

    positives, negatives = tp + fn, tn + fp
    report = {
        "applications": len(apps),
        "cases": len(cases),
        "detection_rate": tp / positives if positives else 0.0,
        "false_positive_rate": fp / negatives if negatives else 0.0,
        "true_positives": tp,
        "false_negatives": fn,
        "true_negatives": tn,
        "false_positives": fp,
        "by_kind": {k: {**v, "flag_rate": v["flagged"] / v["n"]} for k, v in by_kind.items()},
        "example_misses": misses,
        "example_false_alarms": false_alarms,
    }

    print(f"{'corruption':<30}{'n':>6}{'flagged':>9}{'rate':>8}")
    print("-" * 53)
    for kind, v in sorted(report["by_kind"].items()):
        print(f"{kind:<30}{v['n']:>6}{v['flagged']:>9}{v['flag_rate']:>8.2%}")
    print(f"\ndetection rate      {report['detection_rate']:.2%}  ({tp}/{positives})")
    print(f"false positive rate {report['false_positive_rate']:.2%}  ({fp}/{negatives})")
    for label, items in (("MISSED", misses), ("FALSE ALARM", false_alarms)):
        for item in items:
            print(f"  {label}: {item}")

    OUT.write_text(json.dumps(report, indent=1))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=120, help="applications to draw cases from")
    ap.add_argument("--min-detection", type=float, default=0.95)
    ap.add_argument("--max-false-positive", type=float, default=0.05)
    args = ap.parse_args()

    report = run(args.n)
    # Non-zero exit so CI fails on a regression rather than printing one.
    ok = (
        report["detection_rate"] >= args.min_detection
        and report["false_positive_rate"] <= args.max_false_positive
    )
    if not ok:
        print(
            f"\nFAIL: needs detection >= {args.min_detection:.0%} "
            f"and false positives <= {args.max_false_positive:.0%}"
        )
    else:
        print("\nPASS")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

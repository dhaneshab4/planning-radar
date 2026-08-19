"""Score the held-out split through the public API and save the results.

The point of going through `RiskModel.assess` rather than calling the estimator
directly is that `assess` is what callers actually use: it applies the
authority rate, the calibrator, and the abstention rules. Scoring the raw
estimator would measure a model nobody can invoke, and would have hidden the
bug this script found — a NaN unit count crashed `assess` while `None` scored
fine, so bulk scoring from pandas failed where the API path succeeded.

Output feeds `make_charts.py`. Kept separate because scoring takes ~40 seconds
and drawing takes under one, and nobody should wait for the former to adjust
the latter.

Usage:
    python scripts/score_test_split.py --out data/models/test_scores.npz
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from radar.risk import dataset  # noqa: E402
from radar.risk.metrics import evaluate, reliability_table  # noqa: E402
from radar.risk.predict import Application, RiskModel  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/models/test_scores.npz")
    args = ap.parse_args()

    frame = dataset.load()
    _, _, test = dataset.split(frame)
    model = RiskModel()
    rows = test.frame.reset_index(drop=True)

    started = time.time()
    predictions: list[float] = []
    labels: list[int] = []
    abstained = 0

    for i, r in rows.iterrows():
        result = model.assess(
            Application(
                source=r.PlanningAuthority,
                reference=str(r.ApplicationNumber),
                address="",
                received=r.ReceivedDate,
                description=r.DevelopmentDescription,
                application_type=r.ApplicationType,
                residential_units=r.NumResidentialUnits,
                raw={
                    "AreaofSite": r.AreaofSite,
                    "FloorArea": r.FloorArea,
                    "OneOffHouse": r.OneOffHouse,
                },
            )
        )
        if result.abstained or result.probability is None:
            abstained += 1
            continue
        predictions.append(result.probability)
        labels.append(int(test.y[i]))

    p, y = np.asarray(predictions), np.asarray(labels)
    print(
        f"scored {len(p):,} of {len(rows):,} in {time.time() - started:.0f}s "
        f"({abstained:,} abstained)"
    )

    report = evaluate("test", y, p)
    print(report.header())
    print(report.row())
    print()
    print(reliability_table(y, p))

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, y=y, p=p)
    print(f"\nwrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

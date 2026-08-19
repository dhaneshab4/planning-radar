"""Render the three findings this project exists to report.

Every number here is computed from the corpus and the held-out test split at
run time — nothing is typed in. If a figure in the README disagrees with a
chart, the chart is right and the README is stale.

The three were chosen because each answers a question a reader will actually
ask, and none of them can be answered by looking at the code:

1. **Can this power a timely alert?** No, and the lag distribution shows why.
   This is the finding that constrains what the product can honestly claim.
2. **Is the risk number trustworthy?** A probability is only meaningful if
   things predicted at 20% happen 20% of the time. That is calibration, and it
   is the difference between a number and a guess.
3. **Is there anything to predict?** Refusal rates vary by authority, so a
   model that only learned the national average would still look reasonable.

Usage:
    python scripts/make_charts.py --out docs/media
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FACT = ROOT / "bi" / "out" / "fact_application.parquet"

#: The statutory window. Repeated from the mart so a chart is self-describing.
OBSERVATION_WINDOW_DAYS = 35

#: The feed's first batch load. "Since the feed launched" means received on or
#: after this date — an application received earlier was part of the historical
#: backfill, and its lag measures how old the back catalogue was, not how long
#: a resident waited.
FEED_LAUNCH = pd.Timestamp("2026-05-16")

# Palette shared with the quorum repo, so the two read as one body of work.
BG, PANEL, EDGE = "#0b1220", "#131c2e", "#24314c"
INK, MUTED = "#e8ecf4", "#8b96ad"
ACCENT, WARN, GOOD = "#7fb2ff", "#e05252", "#4ec98a"


def style() -> None:
    """One hue per chart, recessive axes, no chartjunk."""
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "savefig.facecolor": BG,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": EDGE,
            "grid.color": EDGE,
            "grid.linewidth": 0.6,
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "figure.dpi": 130,
        }
    )


def recede(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(EDGE)
    ax.spines["bottom"].set_color(EDGE)
    ax.tick_params(length=0)


def lag_frame() -> pd.Series:
    f = pd.read_parquet(FACT)
    received = pd.to_datetime(
        f["received_date_key"].astype("Int64").astype(str), format="%Y%m%d", errors="coerce"
    )
    lag = f["feed_load_lag_days"]
    keep = (received >= FEED_LAUNCH) & lag.notna() & (lag >= 0)
    return lag[keep]


def chart_lag(out: Path) -> Path:
    """The finding that decides what this product may claim."""
    lag = lag_frame()
    median, late = lag.median(), (lag > OBSERVATION_WINDOW_DAYS).mean()

    fig, ax = plt.subplots(figsize=(9, 4.6))
    top = int(np.percentile(lag, 99))
    ax.hist(lag, bins=np.arange(0, top + 4, 3), color=ACCENT, edgecolor=BG, linewidth=0.8)

    # The window is a threshold, not a series — a shaded region and a rule,
    # rather than a second colour competing with the distribution.
    ax.axvspan(OBSERVATION_WINDOW_DAYS, top + 4, color=WARN, alpha=0.10, zorder=0)
    ax.axvline(OBSERVATION_WINDOW_DAYS, color=WARN, linewidth=2)
    ax.axvline(median, color=INK, linewidth=1.5, linestyle=(0, (4, 3)))

    # Headroom for the labels, so none of them sits on a bar. Red annotation
    # text over blue bars was the first draft and it was unreadable — the kind
    # of thing only rendering the chart and looking at it will tell you.
    ymax = ax.get_ylim()[1] * 1.30
    ax.set_ylim(0, ymax)
    box = {"boxstyle": "round,pad=0.42", "facecolor": PANEL, "edgecolor": EDGE}

    ax.text(
        OBSERVATION_WINDOW_DAYS - 2,
        ymax * 0.97,
        "35-day window closes",
        color=WARN,
        ha="right",
        va="top",
        fontsize=10,
        fontweight="bold",
        bbox=box,
    )
    ax.text(
        median + 2,
        ymax * 0.97,
        f"median {median:.0f} days",
        color=INK,
        ha="left",
        va="top",
        fontsize=10,
        bbox=box,
    )
    ax.text(
        top * 0.99,
        ymax * 0.78,
        f"{late:.1%} of applications entered the feed\nafter the window had already closed",
        color=WARN,
        fontsize=11.5,
        fontweight="bold",
        ha="right",
        va="top",
        bbox=box,
    )

    ax.set_title("This feed cannot power a timely alert", pad=14)
    ax.set_xlabel("days between the council receiving an application and it entering the feed")
    ax.set_ylabel("applications")
    ax.set_xlim(0, top + 4)
    ax.grid(axis="y", alpha=0.5)
    ax.set_axisbelow(True)
    recede(ax)
    fig.text(
        0.5,
        -0.02,
        f"n = {len(lag):,} applications received on or after the feed's first load "
        f"({FEED_LAUNCH:%d %B %Y}). Source: National Planning Applications Database.",
        color=MUTED,
        fontsize=9,
        ha="center",
    )
    return save(fig, out / "feed-load-lag.png")


def chart_calibration(out: Path, y: np.ndarray, p: np.ndarray, bins: int = 10) -> Path:
    """A probability is only worth having if it means what it says."""
    from radar.risk.metrics import expected_calibration_error

    ece, _, curve = expected_calibration_error(y, p, bins)
    predicted = np.array([c[0] for c in curve])
    observed = np.array([c[1] for c in curve])

    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    lim = max(predicted.max(), observed.max()) * 1.12

    ax.plot(
        [0, lim],
        [0, lim],
        color=MUTED,
        linewidth=1.4,
        linestyle=(0, (4, 3)),
        label="perfect calibration",
        zorder=1,
    )
    ax.plot(
        predicted,
        observed,
        color=ACCENT,
        linewidth=2,
        marker="o",
        markersize=8,
        markeredgecolor=BG,
        markeredgewidth=1.5,
        label="this model",
        zorder=2,
    )

    ax.set_title("Predicted refusal risk matches what happened", pad=14)
    ax.set_xlabel("predicted probability of refusal")
    ax.set_ylabel("observed refusal rate")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.grid(alpha=0.45)
    ax.set_axisbelow(True)
    recede(ax)
    legend = ax.legend(frameon=False, loc="upper left", fontsize=10)
    for text in legend.get_texts():
        text.set_color(MUTED)

    ax.text(
        lim * 0.97,
        lim * 0.06,
        f"ECE {ece:.3f}",
        color=GOOD,
        fontsize=13,
        fontweight="bold",
        ha="right",
    )
    fig.text(
        0.5,
        0.005,
        f"n = {len(y):,} held-out applications, split by year of receipt so the model "
        f"never sees the future.",
        color=MUTED,
        fontsize=9,
        ha="center",
    )
    return save(fig, out / "calibration.png")


def chart_authorities(out: Path, minimum: int = 2000) -> Path:
    """If every authority refused at the same rate there would be little to learn."""
    f = pd.read_parquet(FACT)
    merit = f[f["is_merit_decision"] == 1].dropna(subset=["is_refused"])
    by = (
        merit.groupby("authority_key")["is_refused"]
        .agg(rate="mean", n="size")
        .query("n >= @minimum")
        .sort_values("rate", ascending=False)
    )
    dim = pd.read_parquet(ROOT / "bi" / "out" / "dim_authority.parquet")
    names = dim.set_index("authority_key")["authority_name"].to_dict()
    # Every qualifying authority, not the top slice. Showing only the highest
    # fifteen cut off the low end, which is precisely the half that
    # demonstrates the spread — and left the chart contradicting its own title.
    by = by.iloc[::-1]
    national = merit["is_refused"].mean()
    spread = by["rate"].max() / by["rate"].min()

    fig, ax = plt.subplots(figsize=(9.5, 0.32 * len(by) + 2.4))
    labels = [str(names.get(k, k)) for k in by.index]
    bars = ax.barh(labels, by["rate"] * 100, color=ACCENT, height=0.72)

    for bar, (_, row) in zip(bars, by.iterrows(), strict=True):
        ax.text(
            bar.get_width() + 0.35,
            bar.get_y() + bar.get_height() / 2,
            f"{row['rate'] * 100:.1f}%",
            va="center",
            color=INK,
            fontsize=10,
        )

    ax.axvline(national * 100, color=WARN, linewidth=1.6, linestyle=(0, (4, 3)), zorder=3)
    ax.text(
        national * 100,
        len(by) - 0.2,
        f" national {national * 100:.1f}%",
        color=WARN,
        fontsize=10,
        fontweight="bold",
        va="bottom",
    )

    ax.set_title(f"Refusal rates differ {spread:.1f}-fold between planning authorities", pad=16)
    ax.set_xlabel("share of merit decisions that were refusals (%)")
    ax.set_xlim(0, by["rate"].max() * 100 * 1.14)
    ax.set_ylim(-0.8, len(by) + 0.4)
    ax.grid(axis="x", alpha=0.45)
    ax.set_axisbelow(True)
    recede(ax)
    fig.text(
        0.5,
        0.005,
        f"Authorities with at least {minimum:,} merit decisions. "
        f"Withdrawn and invalid applications are excluded, not counted as grants.",
        color=MUTED,
        fontsize=9,
        ha="center",
    )
    return save(fig, out / "refusal-by-authority.png")


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  {path.relative_to(ROOT)}  ({path.stat().st_size // 1024} KB)")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="docs/media")
    ap.add_argument(
        "--scores",
        default="",
        help="npz of held-out y/p; without it the calibration chart is skipped",
    )
    args = ap.parse_args()

    style()
    out = ROOT / args.out
    chart_lag(out)
    chart_authorities(out)

    if args.scores and Path(args.scores).exists():
        d = np.load(args.scores)
        chart_calibration(out, d["y"], d["p"])
    else:
        print("  calibration chart skipped — pass --scores from scripts/score_test_split.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

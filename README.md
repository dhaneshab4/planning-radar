# Planning Radar

A grounded assistant for Irish planning applications. It answers two questions
about an address — **what is being proposed near here, and how long is left to
object** — and adds a third that nobody can currently answer for a resident:
**how likely is this to be refused, and what drives that.**

```
$ python -m radar.cli "Rathmines, Dublin"

15 applications near Rathmines are still open for observations.
6 close within a week — the soonest today.

WEB2721/26 — Royal Victoria Eye & Ear Hospital, Adelaide Road, Dublin 2
    A new passenger lift will be installed in the hospital building.
    Observations close today, on 14 August 2026. It reached the public data
    21 days after the council received it, leaving 14 of the 35 days.
    Roughly 9% chance of refusal — about average for this authority,
    which refuses 12% of applications.
    Source: Dublin City Council
```

## Why this exists

Anyone may object to a planning application within **35 days of the council
receiving it**. After that the right is gone. Nobody is told; you are expected
to notice a site notice on a lamp post.

The gap is worse than it sounds, and measuring it properly took two attempts.

The national dataset this runs on is **batch-loaded, not streamed** — it has
four distinct load dates in its entire history. Of applications received since
the feed launched, **64% entered it only after their 35-day objection window
had already closed.** The median gap between a council receiving an application
and it appearing in this dataset is **47 days**, against a 35-day window.

![distribution of feed load lag against the 35-day objection window](docs/media/feed-load-lag.png)

An earlier version of this README claimed a median of 18 days. That figure came
from sorting by receipt date and taking the 2,000 most recent applications —
which selects precisely the rows most recently loaded. I measured the freshest
slice of the data and reported it as the general case. The corrected numbers are
above, and they are worse.

What that means honestly: **this feed cannot on its own power a timely alerting
product.** The deadline arithmetic is sound and the risk model is unaffected,
but for alerts you would need the councils' own eplanning portals, which publish
sooner. That limitation is stated rather than designed around.

## The data

The national planning database: **501,895 applications, every planning
authority, one schema**, with receipts to within days of today.

This was not the first attempt. The obvious route — four councils' open CSV
dumps on data.gov.ie — turned out to be unusable. The freshest of them had a
newest application **262 days old** despite the catalogue reporting daily
updates: the *record* was being touched, not the data. A deadline product built
on that would have been fiction. Finding that out before building on it is the
single most valuable thing in this repository's history.

## What's in it

| Component | What it does |
|---|---|
| `sources/npadb.py` | Live client. Server-side geo and date filtering, keyset pagination, no applicant personal data requested. |
| `taxonomy.py` | Maps **154 distinct decision strings** to nine outcomes. Yields 388,431 binary labels at a 12.7% refusal rate. |
| `risk/` | Calibrated refusal-risk model with a temporal split and an honest baseline ladder. |
| `extract/` | Teacher–student distillation: a local 8B labels 3,249 descriptions, a 22M encoder learns them and runs 1,600× faster. |
| `llm/` | Plain-English summarisation behind a numeric groundedness gate. |
| `service.py` | Address → geocode → retrieve → score → render. |
| `eval/` | Adversarial evaluation of the groundedness checker. |
| `web/` | FastAPI backend and a single-page front end. |

## Two decisions that determine whether any of it means anything

**`CONDITIONAL` is a grant.** It is 47.5% of the entire corpus. In Irish
practice "grant permission subject to conditions" is the normal approval, not a
hedge. Treating it otherwise inverts the base rate.

**Invalid and withdrawn applications are excluded from training, not counted as
refusals.** An application killed by a defective site notice was never assessed
on planning merits. Folding those into "not granted" trains a model to predict
paperwork failures, then reports the result to a resident as their neighbour's
odds of refusal.

## Results

**Refusal risk** — trained on receipts to 2023, calibrated on 2024, tested on
2025. The split is temporal because a random one lets the model train on the
future; 2026 is excluded because only 46.7% of it has been decided, so testing
there would select for applications decided quickly.

| model | PR-AUC | ECE | lift@10% |
|---|---|---|---|
| base rate (10.3%) | — | 0.037 | — |
| authority rate only | 0.132 | 0.026 | 1.54 |
| structured features | 0.157 | 0.324 | 1.81 |
| **+ TF-IDF text** | **0.242** | 0.235 | **2.62** |
| **+ isotonic calibration** | 0.235 | **0.0126** | 2.60 |

The top-ranked 10% contains 2.6× the base refusal rate. Calibration matters
more than ranking here: uncalibrated, the model claims 76% where reality is
27%. Afterwards the largest gap in any decile is 0.046.

![reliability diagram: predicted refusal probability against observed rate](docs/media/calibration.png)

Calibration is the difference between a number and a guess. A resident told
"9% chance of refusal" is owed the fact that applications like theirs are
refused about 9% of the time — and that is a claim you can only make by
checking. The curve above is scored through the same public API a caller uses,
not the raw estimator, so it measures the model anybody can actually invoke.

There is something to predict, too. If every authority refused at the national
rate a model could learn nothing beyond that average:

![refusal rate by planning authority, 3.6% to 19.1%](docs/media/refusal-by-authority.png)

Reproduce both:

```bash
python scripts/score_test_split.py            # ~40s, writes held-out scores
python scripts/make_charts.py --scores data/models/test_scores.npz
```

Every figure in those charts is computed at run time from the corpus and the
held-out split. Nothing is typed in, so a chart cannot quietly disagree with
the code that produced it.

The learned terms are planning signal, not filing artefacts — *advertising,
mobile [homes], glamping, fingerpost [signs]* push toward refusal; *classroom,
slatted house, porch, rooflight* toward approval.

**Extraction by distillation** — a local 8B teacher labelled 3,249
descriptions (zero invalid outputs), and a 22M-parameter MiniLM student learned
the mapping. Scored on 500 uniformly-random held-out descriptions, against the
teacher's labels rather than against hand-annotated truth.

| field | student vs teacher | how it is produced |
|---|---|---|
| protected_structure | 99.6% acc, 0.929 F1 | neural |
| involves_demolition | 98.6% acc, 0.947 F1 | neural |
| is_retention | 90.6% acc, 0.827 F1 | neural |
| dwelling_units | 92.8% exact | rules |
| storeys | 85.6% exact | rules |
| category (11-way) | 80.2% acc, 0.630 macro F1 | neural |

| | teacher | student |
|---|---|---|
| per document | 3.60 s | **0.0022 s** |
| full 501,895 corpus | 20.9 days | **19 minutes** |

That is the point of the exercise: a 1,600× speed-up for a few points of
accuracy on the hardest field, and none at all on the three easy ones.

The class weighting was set by measurement. Full inverse frequency scored 68.6%
accuracy with `extension_alteration` — 47% of the real distribution — at 0.61
recall, while `industrial_logistics` hit 0.08 precision: the mirror image of
the majority-class collapse the weighting existed to prevent. Sweeping the
tempering exponent showed rare-class recall saturating at 0.5, with 0.75 and
1.0 costing up to 13 accuracy points for nothing.

**Groundedness** — measured by corrupting summaries that are true by
construction, then checking what the gate catches.

| | |
|---|---|
| detection rate | **98.77%** (800/810) |
| false positive rate | **0.00%** (0/400) |

## Design notes

**The model abstains.** Unknown authority, a description under 20 characters,
or a prediction outside the calibrated range all produce "no estimate" rather
than a number. `IsotonicRegression(out_of_bounds="clip")` returns confident
values for inputs it never saw, so extrapolation is the default unless
something checks. Abstaining applications still appear with their deadlines — a
missing probability is no reason to hide a development from someone living
beside it.

**Numbers are the gate, not semantics.** A wrong deadline or storey count makes
someone act on a fact that does not exist, and a number can be checked exactly.
Lexical similarity is reported but never gated on, because it does not work: on
a real record an invented "12 storey tower" scored **0.60** lexical support
against **0.40** for the faithful summary. A similarity threshold would have
preferred the fabrication.

**Rules for numbers, a network for meaning.** With ~2,700 training examples a
neural net cannot learn reliable integer extraction, while "4 storey" and "12
no. apartments" are regular enough to match exactly.

**Accessibility is measured, not eyeballed.** White on the palette's `#D97706`
accent is 3.19:1 — fine for bars at the 3:1 threshold, and I first checked it
against exactly that. But it is the urgency badge, at 12px bold, which is not
"large text" and needs 4.5:1. Badges use `#B45309` (5.02:1); graphics keep
`#D97706`. All ten checked pairs pass AA in both light and dark.

**Known limitation.** The numeric gate weakens as a record accumulates numbers.
107 of 200 sampled descriptions carry six or more, and a small invented integer
may coincide with one. This accounts for essentially all the residual miss rate.

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,web]"

python -m radar.harvest              # 501,895 applications -> parquet (~11 min)
python -m radar.risk.train           # baselines, model, calibration (~2 min)

python -m radar.cli "Rathmines, Dublin"          # terminal
uvicorn radar.web.app:app --port 8000            # web, then open localhost:8000

pytest tests -q                      # 318 tests
python eval/groundedness_eval.py     # adversarial evaluation, exits non-zero on regression
```

The web interface needs the optional extra: `pip install -e ".[web]"`. It
renders the councils' own wording first and fills in verified rewrites as they
arrive, and it labels which is which — a generated sentence and a quoted one
must never look identical to someone deciding whether to object.

The summariser and the extraction teacher need a local
[ollama](https://ollama.com) (`ollama pull llama3.1:8b llama3.2:3b`). Nothing
in this project calls a paid API; it all runs on a laptop.

Install the hook with `git config core.hooksPath .githooks` — it runs exactly
what CI runs.

## Data source

[National planning application database](https://data.gov.ie), published as an
ArcGIS feature service. Public data, used for a public-interest purpose.
Applicant names and home addresses are present in the source and are never
requested by this code.

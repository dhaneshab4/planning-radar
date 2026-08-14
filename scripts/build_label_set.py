"""Choose which descriptions the teacher labels, and hold out an honest test set.

Two competing needs, resolved by splitting the sample in two.

**Training wants rare categories.** A uniform random draw of 3,000 from this
corpus yields roughly 30 energy applications and 18 telecoms, because the
corpus is overwhelmingly houses and extensions. A student trained on that never
learns the rare classes at all.

**Evaluation wants the real distribution.** If the test set is also enriched
with rare cases, the reported accuracy describes a corpus that does not exist,
and it will be wrong in whichever direction the rare classes are easier or
harder than average.

So: the test set is drawn purely at random and enriched with nothing, and the
keyword-boosted examples go only into training. Reported accuracy is then the
accuracy a user would actually experience. The boost list is keyword-based,
which is a crude proxy for category — that is acceptable for *selecting* what
to label, since the teacher assigns the real label afterwards, and no keyword
ever becomes a training target.

    python scripts/build_label_set.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus" / "applications.parquet"
OUT = ROOT / "data" / "labels" / "sample.json"

SEED = 20260814
N_RANDOM = 2000
N_TEST = 500
N_BOOST_EACH = 125

#: Terms that select for categories a uniform sample would barely contain.
BOOST_TERMS = {
    "energy": ["solar", "wind turbine", "photovoltaic", "substation", "battery storage"],
    "telecoms": ["telecommunication", "antenna", "mast ", "monopole"],
    "industrial": ["warehouse", "data centre", "quarry", "factory", "waste facility"],
    "apartments": ["apartment", "duplex", "build to rent"],
    "civic": ["school", "church", "sports", "community centre", "health centre"],
    "commercial": ["retail", "hotel", "restaurant", "filling station", "creche"],
}


def main():
    df = pd.read_parquet(CORPUS, columns=["OBJECTID", "DevelopmentDescription"])
    df = df[df.DevelopmentDescription.str.strip().str.len() >= 20]
    text = df.DevelopmentDescription.str.lower()

    # Test set first, so nothing selected for training can leak into it.
    test = df.sample(N_TEST, random_state=SEED)
    remaining = df.drop(test.index)

    train = remaining.sample(N_RANDOM, random_state=SEED)
    picked = set(train.OBJECTID)

    boosted = {}
    pool = remaining.drop(train.index)
    pool_text = text.loc[pool.index]
    for group, terms in BOOST_TERMS.items():
        hit = pool[pool_text.str.contains("|".join(terms), regex=True, na=False)]
        take = hit.sample(min(N_BOOST_EACH, len(hit)), random_state=SEED)
        take = take[~take.OBJECTID.isin(picked)]
        picked.update(take.OBJECTID)
        boosted[group] = len(take)
        train = pd.concat([train, take])

    def pairs(frame):
        return [
            [int(o), t] for o, t in zip(frame.OBJECTID, frame.DevelopmentDescription, strict=True)
        ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "seed": SEED,
                "test": pairs(test),
                "train": pairs(train),
                "boosted_counts": boosted,
            }
        )
    )

    assert not (set(test.OBJECTID) & set(train.OBJECTID)), "test/train overlap"
    print(f"test  {len(test):>5}  (uniform random — the honest evaluation set)")
    print(f"train {len(train):>5}  ({N_RANDOM} random + {len(train) - N_RANDOM} boosted)")
    for g, n in boosted.items():
        print(f"    boost {g:<12} {n:>4}")
    print(f"total to label: {len(test) + len(train):,}  ->  {OUT}")


if __name__ == "__main__":
    main()

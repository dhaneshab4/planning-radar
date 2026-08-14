"""Train the refusal-risk model against baselines that could embarrass it.

The ladder exists so that every increment has to justify itself:

0. **Base rate.** Predict 12.8% for everything. Perfectly calibrated by
   construction and completely useless — it ranks nothing. Any model that
   cannot beat this on PR-AUC has learned nothing at all.
1. **Authority rate.** Predict each council's historical refusal rate and
   nothing else. Councils range from 3.4% to 19.1%, so this alone is a real
   predictor, and it is the number to beat before claiming the text matters.
2. **Structured features.** Authority, application type, size, timing. Outline
   applications are refused 44.8% of the time against 12.9% for standard
   permission, so this should be a large jump.
3. **+ TF-IDF text.** Does the wording of the description add anything once
   the structured facts are known?

Calibration is fitted on 2024 and evaluated on 2025 — never on the training
data, where the model is overconfident by construction, and never on the test
data, which would be marking its own homework.

Isotonic regression is the calibrator. Platt scaling assumes the miscalibration
has a particular sigmoid shape; isotonic only assumes it is monotone, and with
28,556 calibration rows there is enough data to afford the weaker assumption.

    python -m radar.risk.train
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from radar.risk.dataset import AuthorityRate, load, split, structured_features
from radar.risk.metrics import Report, evaluate, reliability_table

log = logging.getLogger("radar.risk")

ARTIFACTS = Path(__file__).resolve().parents[3] / "data" / "models"


def _fit_logistic(X, y, **kw) -> LogisticRegression:
    # class_weight balanced: with a 13% positive rate an unweighted fit puts
    # almost all its effort into the majority class and produces a model that
    # ranks poorly at the top, which is the only part anyone looks at.
    return LogisticRegression(max_iter=2000, class_weight="balanced", **kw).fit(X, y)


def run(quick: bool = False) -> list[Report]:
    df = load()
    if quick:
        df = df.sample(40_000, random_state=0)
        log.warning("QUICK MODE: 40k sample, numbers are indicative only")
    train, valid, test = split(df)

    authority = AuthorityRate().fit(train.frame.authority, train.y)
    reports: list[Report] = []

    # -- 0. base rate ------------------------------------------------------
    reports.append(evaluate("0 base rate", test.y, np.full(len(test), train.base_rate)))

    # -- 1. authority rate only -------------------------------------------
    reports.append(evaluate("1 authority rate", test.y, authority.transform(test.frame.authority)))

    # -- 2. structured features -------------------------------------------
    Xtr, names = structured_features(train, authority)
    Xva, _ = structured_features(valid, authority, names[10:])
    Xte, _ = structured_features(test, authority, names[10:])
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xva_s, Xte_s = (scaler.transform(x) for x in (Xtr, Xva, Xte))

    t0 = time.time()
    structured_model = _fit_logistic(Xtr_s, train.y)
    log.info("structured model fitted in %.1fs", time.time() - t0)
    p_struct_va = structured_model.predict_proba(Xva_s)[:, 1]
    p_struct_te = structured_model.predict_proba(Xte_s)[:, 1]
    reports.append(evaluate("2 structured", test.y, p_struct_te))

    # -- 3. structured + tf-idf -------------------------------------------
    # Word 1-2 grams: planning prose is formulaic and the informative signal is
    # phrases ("retention of", "material contravention"), not single words.
    tfidf = TfidfVectorizer(
        max_features=60_000,
        ngram_range=(1, 2),
        min_df=5,
        strip_accents="unicode",
        sublinear_tf=True,
    )
    t0 = time.time()
    Ttr = tfidf.fit_transform(train.text)
    Tva, Tte = tfidf.transform(valid.text), tfidf.transform(test.text)
    log.info("tf-idf: %d features in %.1fs", Ttr.shape[1], time.time() - t0)

    from scipy.sparse import csr_matrix, hstack

    Ctr = hstack([csr_matrix(Xtr_s), Ttr]).tocsr()
    Cva = hstack([csr_matrix(Xva_s), Tva]).tocsr()
    Cte = hstack([csr_matrix(Xte_s), Tte]).tocsr()

    t0 = time.time()
    text_model = _fit_logistic(Ctr, train.y)
    log.info("text model fitted in %.1fs", time.time() - t0)
    p_text_va = text_model.predict_proba(Cva)[:, 1]
    p_text_te = text_model.predict_proba(Cte)[:, 1]
    reports.append(evaluate("3 structured + tfidf", test.y, p_text_te))

    # -- calibration -------------------------------------------------------
    # Fitted on 2024, applied to 2025. class_weight="balanced" deliberately
    # distorts the probability scale — it trains as though refusals were half
    # of all applications — so the raw output is badly calibrated on purpose
    # and this step is what makes it publishable.
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_text_va, valid.y)
    p_cal_te = iso.predict(p_text_te)
    reports.append(evaluate("4 calibrated (isotonic)", test.y, p_cal_te))

    iso_struct = IsotonicRegression(out_of_bounds="clip").fit(p_struct_va, valid.y)
    reports.append(evaluate("  structured calibrated", test.y, iso_struct.predict(p_struct_te)))

    # -- report ------------------------------------------------------------
    print("\n" + Report.header())
    print("-" * 86)
    for r in reports:
        print(r.row())

    print("\nreliability, uncalibrated text model (2025 test):")
    print(reliability_table(test.y, p_text_te))
    print("\nreliability, after isotonic calibration (2025 test):")
    print(reliability_table(test.y, p_cal_te))

    _top_terms(tfidf, text_model, len(names))

    if not quick:
        _persist(tfidf, text_model, iso, scaler, authority, names)
    return reports


def _top_terms(tfidf, model, n_structured: int, k: int = 12):
    """The phrases pushing hardest toward refusal and toward approval.

    A sanity check as much as an explanation: if the strongest refusal terms
    are administrative boilerplate rather than planning substance, the model is
    reading the council's filing habits instead of the development.
    """
    vocab = np.array(tfidf.get_feature_names_out())
    coefs = model.coef_[0][n_structured:]
    order = np.argsort(coefs)
    print(f"\ntop {k} terms pushing toward REFUSAL:")
    print("   " + ", ".join(f"{vocab[i]} ({coefs[i]:+.2f})" for i in order[::-1][:k]))
    print(f"top {k} terms pushing toward GRANT:")
    print("   " + ", ".join(f"{vocab[i]} ({coefs[i]:+.2f})" for i in order[:k]))


def _persist(tfidf, model, iso, scaler, authority, names):
    import pickle

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS / "refusal_risk.pkl"
    with path.open("wb") as fh:
        pickle.dump(
            {
                "tfidf": tfidf,
                "model": model,
                "calibrator": iso,
                "scaler": scaler,
                "authority": authority,
                "feature_names": names,
            },
            fh,
        )
    log.info("saved %s (%.1f MB)", path, path.stat().st_size / 1e6)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="40k sample for a fast check")
    run(**vars(ap.parse_args()))


if __name__ == "__main__":
    main()

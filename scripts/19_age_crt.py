"""Step 19: age-adjusted test calibrated by re-running the whole cross-validation (Section 4.5 (iii)).

The likelihood-ratio (LR) test of 11_age_adjusted.py treats out-of-fold scores as fixed covariates, although they
come from models trained on overlapping participants. Here the null distribution of the
same LR statistic is obtained by simulation, so that the dependence created by cross-validation is part of it:

  H0: the diagnosis depends on age only.
  1. Fit diagnosis ~ age (logistic, participant level) on the real data -> p0(age).
  2. For b = 1..B, draw new participant-level labels y*_b ~ Bernoulli(p0(age)) (constant within a participant),
     rebuild the subject-wise folds with the same seed, re-run the complete pipeline (inner validation, grid search,
     training) and compute the LR statistic T*_b of score-beyond-age with the labels y*_b.
  3. p = (1 + #{T*_b >= T_obs}) / (B + 1), where T_obs is the statistic of the real run (seed 0).

This is a parametric bootstrap under H0 (a conditional randomization test with a simulated outcome). It is valid as
long as the age-only logistic model describes the age-diagnosis relation; with B = 200 the smallest attainable p is
about 0.005. Feature-based pipelines only (a network would need B retrainings). Resumable: each T*_b is appended to
results/tables/age_crt_draws.csv. Summary: results/tables/age_crt.csv.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression

from _common import load_cfg, need, out
from hwleak.classical import run_protocol
from hwleak.splits import make_splits

CLASSICAL = {"P1_svm": "svm", "P1_rf": "rf", "P2_xgb": "xgb"}

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
ap.add_argument("--datasets", nargs="+", default=["newhandpd", "newhandpdsig", "pahaw", "pahawpart"])
ap.add_argument("--pipelines", nargs="+", default=["P1_rf", "P1_svm", "P2_xgb"])
ap.add_argument("--B", type=int, default=200)
args = ap.parse_args()
cfg = load_cfg(args.config)


def lr_stat(subj_scores: pd.DataFrame) -> float:
    """Same statistic as 11_age_adjusted.py: LR of diagnosis ~ age + logit(score) vs diagnosis ~ age."""
    s = subj_scores.dropna()
    a = ((s["age"] - s["age"].mean()) / s["age"].std()).to_numpy()[:, None]
    sc = np.clip(s["score"].to_numpy(), 1e-4, 1 - 1e-4)
    lg = np.log(sc / (1 - sc))[:, None]
    lg = (lg - lg.mean()) / (lg.std() + 1e-9)
    y = s["y"].to_numpy()

    def ll(X):
        m = LogisticRegression(C=1e6, max_iter=5000).fit(X, y)
        p = np.clip(m.predict_proba(X)[:, 1], 1e-9, 1 - 1e-9)
        return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return 2 * (ll(np.hstack([a, lg])) - ll(a))


def subject_scores(pred: pd.DataFrame, age: pd.Series) -> pd.DataFrame:
    return pred.groupby("subject_id").agg(y=("y_true", "first"), score=("prob", "mean")).join(age, how="inner")


draws_fn = out(cfg, "tables", "age_crt_draws.csv")
done = pd.read_csv(draws_fn) if os.path.exists(draws_fn) else pd.DataFrame(columns=["dataset", "pipeline", "b", "T"])
summary = []
for ds in args.datasets:
    mp = out(cfg, f"manifest_{ds}.csv")
    if not os.path.exists(mp):
        continue
    man = pd.read_csv(mp)
    feats = pd.read_csv(need(out(cfg, f"features_{ds}.csv"), "scripts/02b_extract_features.py"))
    X = man[["sample_id"]].merge(feats, on="sample_id", how="left").drop(columns="sample_id").to_numpy(float)
    subj = man.groupby("subject_id").agg(label=("label", "first"), age=("age", "first"))
    if subj["age"].isna().all():
        continue
    a = ((subj["age"] - subj["age"].mean()) / subj["age"].std()).to_numpy()[:, None]
    p0 = LogisticRegression(C=1e6, max_iter=5000).fit(a, subj["label"]).predict_proba(a)[:, 1]
    for pl in args.pipelines:
        pf = out(cfg, "predictions", "audit", f"{ds}_{pl}_subject_s0.csv")
        if not os.path.exists(pf):
            print(f"missing {pf}: run 03_run_audit.py first")
            continue
        t_obs = lr_stat(subject_scores(pd.read_csv(pf), subj["age"]))
        have = set(done[(done.dataset == ds) & (done.pipeline == pl)]["b"].astype(int))
        t0 = time.time()
        for b in range(args.B):
            if b in have:
                continue
            rng = np.random.default_rng(10_000 + b)
            while True:
                ys = pd.Series((rng.random(len(subj)) < p0).astype(int), index=subj.index)
                if ys.sum() >= 5 and (1 - ys).sum() >= 5:
                    break
            m2 = man.copy()
            m2["label"] = m2["subject_id"].map(ys).to_numpy()
            sp2 = make_splits(m2, seeds=(0,))
            pred = run_protocol(X, m2, sp2, CLASSICAL[pl], "subject", 0, pl)
            t = lr_stat(subject_scores(pred, subj["age"]))
            pd.DataFrame([dict(dataset=ds, pipeline=pl, b=b, T=t)]).to_csv(
                draws_fn, mode="a", header=not os.path.exists(draws_fn), index=False)
            if b % 20 == 0:
                print(f"{ds} {pl}: draw {b}/{args.B} T*={t:.2f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        done = pd.read_csv(draws_fn)
        T = done[(done.dataset == ds) & (done.pipeline == pl)]["T"].to_numpy()
        summary.append(dict(dataset=ds, pipeline=pl, T_obs=t_obs, p_chi2=float(chi2.sf(t_obs, 1)), B=len(T),
                            null_mean=float(np.mean(T)), null_q95=float(np.quantile(T, 0.95)),
                            p_crt=float((1 + np.sum(T >= t_obs)) / (len(T) + 1))))
        print(summary[-1], flush=True)
res = pd.DataFrame(summary)
res.to_csv(out(cfg, "tables", "age_crt.csv"), index=False)
print(res.round(4).to_string(index=False))

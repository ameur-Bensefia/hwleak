"""Step 11: does a model's score predict the diagnosis beyond age? (Section 4.5 (iii), uncalibrated statistic)

For every subject-wise prediction set, participant-level scores (mean probability over a participant's samples,
out-of-fold) are combined with age in two logistic regressions:
    M0: diagnosis ~ age          M1: diagnosis ~ age + logit(score)
The likelihood-ratio test of M1 vs M0 asks whether the score carries diagnostic information once age is accounted for.
Run per seed; the table reports the median statistic and p-value over seeds and the age-adjusted odds ratio of the score.
The chi-squared p-value treats the out-of-fold scores as fixed; script 19 calibrates the same statistic by simulation.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression

from _common import load_cfg, manifests, out


def loglik(X, y):
    m = LogisticRegression(C=1e6, max_iter=5000).fit(X, y)
    p = np.clip(m.predict_proba(X)[:, 1], 1e-9, 1 - 1e-9)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))), m


ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
cfg = load_cfg(ap.parse_args().config)
rows = []
for f in manifests(cfg):
    man = pd.read_csv(f)
    if man.empty:
        continue
    ds = man["dataset"].iloc[0]
    age = man.groupby("subject_id")["age"].first().dropna()
    if age.empty:
        continue
    for pf in sorted(glob.glob(os.path.join(cfg["output_dir"], "predictions", "*", f"{ds}_*.csv"))):
        p = pd.read_csv(pf)
        p = p[p["protocol"] == "subject"]
        if p.empty:
            continue
        for seed, g in p.groupby("seed"):
            s = g.groupby("subject_id").agg(y=("y_true", "first"), score=("prob", "mean")).join(age, how="inner")
            if s["y"].nunique() < 2 or len(s) < 20:
                continue
            a = ((s["age"] - s["age"].mean()) / s["age"].std()).to_numpy()[:, None]
            sc = np.clip(s["score"].to_numpy(), 1e-4, 1 - 1e-4)
            lg = np.log(sc / (1 - sc))[:, None]
            lg = (lg - lg.mean()) / (lg.std() + 1e-9)
            y = s["y"].to_numpy()
            l0, _ = loglik(a, y)
            l1, m1 = loglik(np.hstack([a, lg]), y)
            lr = 2 * (l1 - l0)
            rows.append(dict(dataset=ds, pipeline=g["pipeline"].iloc[0], seed=seed, n=len(s), lr_stat=lr,
                             p_value=float(chi2.sf(lr, 1)), or_score_per_sd=float(np.exp(m1.coef_[0][1])),
                             or_age_per_sd=float(np.exp(m1.coef_[0][0]))))
res = pd.DataFrame(rows)
res.to_csv(out(cfg, "tables", "age_adjusted_per_seed.csv"), index=False)
summ = res.groupby(["dataset", "pipeline"]).agg(n=("n", "first"), seeds=("seed", "nunique"), lr_stat=("lr_stat", "median"),
                                                p_value=("p_value", "median"), or_score_per_sd=("or_score_per_sd", "median"),
                                                or_age_per_sd=("or_age_per_sd", "median")).reset_index()
summ.to_csv(out(cfg, "tables", "age_adjusted.csv"), index=False)
print(summ.round(4).to_string(index=False))

"""Step 9: age analyses (i) and (ii) of Section 4.5. Ages come from New*.csv (NewHandPD) and the PaHaW corpus file.

(a) Age-only baseline: balanced accuracy of a logistic regression that sees only age, under subject-wise CV.
(b) Age-matched re-scoring: patients and controls are matched 1:1 on age (Hungarian algorithm, caliper in years;
    hwleak/agematch.py) and every saved subject-wise prediction is re-scored on the matched participants only.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from _common import load_cfg, manifests, out
from hwleak.agematch import match
from hwleak.metrics import basic, subject_level

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
ap.add_argument("--caliper", type=float, default=3.0)
args = ap.parse_args()
cfg = load_cfg(args.config)
rows_a, rows_b = [], []
for f in manifests(cfg):
    man = pd.read_csv(f)
    if man.empty:
        continue
    ds = man["dataset"].iloc[0]
    if ds.endswith("agem") or "rs" in ds[-4:]:
        continue  # derived cohorts
    subj = man.groupby("subject_id").agg(label=("label", "first"), age=("age", "first")).dropna()
    if len(subj) < 20:
        continue
    X, y = subj[["age"]].to_numpy(float), subj["label"].to_numpy()
    accs = []
    for seed in range(5):
        pred = np.zeros_like(y)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            pred[te] = LogisticRegression(class_weight="balanced").fit(X[tr], y[tr]).predict(X[te])
        accs.append(balanced_accuracy_score(y, pred))
    rows_a.append(dict(dataset=ds, n_subjects=len(subj), age_only_bacc=np.mean(accs),
                       age_patients=subj[subj.label == 1].age.mean(), age_controls=subj[subj.label == 0].age.mean()))
    # deterministic global 1:1 age matching (Hungarian algorithm, caliper in years)
    pairs = match(subj, args.caliper)
    pairs.to_csv(out(cfg, "tables", f"age_matched_pairs_{ds}.csv"), index=False)
    matched = set(pairs["patient"]) | set(pairs["control"])
    pd.Series(sorted(matched)).to_csv(out(cfg, "tables", f"age_matched_subjects_{ds}.csv"), index=False)
    print(f"{ds}: {len(pairs)} pairs; mean age patients {pairs.age_patient.mean():.1f}, controls "
          f"{pairs.age_control.mean():.1f}; mean |diff| {pairs.age_diff.abs().mean():.2f}, max {pairs.age_diff.abs().max():.1f}")
    for pf in glob.glob(os.path.join(cfg["output_dir"], "predictions", "*", f"{ds}_*.csv")):
        p = pd.read_csv(pf)
        p = p[p["protocol"] == "subject"]
        if p.empty:
            continue
        for seed, g in p.groupby("seed"):
            full, sub = subject_level(g), subject_level(g[g.subject_id.isin(matched)])
            rows_b.append(dict(dataset=ds, pipeline=g["pipeline"].iloc[0], seed=seed,
                               bacc_all=basic(full.y_true.values, full.prob.values)["bacc"],
                               bacc_age_matched=basic(sub.y_true.values, sub.prob.values)["bacc"],
                               n_matched=len(sub)))
a = pd.DataFrame(rows_a)
a.to_csv(out(cfg, "tables", "age_only_baseline.csv"), index=False)
print("== Age-only baseline (subject-wise CV)\n", a.round(3).to_string(index=False))
if rows_b:
    b = pd.DataFrame(rows_b).groupby(["dataset", "pipeline"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    b.to_csv(out(cfg, "tables", "age_matched_reevaluation.csv"), index=False)
    print("\n== Subject-level balanced accuracy, all vs age-matched subjects\n", b.round(3).to_string(index=False))

"""Step 13: training-set-size control for the age-matched retraining (Section 4.5).

Draws random subsets of NewHandPD with the SAME size and class balance as the age-matched cohort
(20 PD + 20 controls on NewHandPD) but without age matching. The same persons are used for images and pen signals.
If a model trained on these random subsets loses as much accuracy as on the age-matched cohort, the drop is
due to the smaller training set; if it keeps its full-cohort accuracy, the drop is due to age balance.

Writes manifests, splits and features for newhandpdrs<k> and newhandpdsigrs<k>, k = 0..draws-1.
"""
import argparse
import os

import numpy as np
import pandas as pd

from _common import load_cfg, need, out
from hwleak.splits import make_splits

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
ap.add_argument("--draws", type=int, default=20)
ap.add_argument("--per-class", type=int, default=None, help="default: number of age-matched pairs")
ap.add_argument("--seed", type=int, default=2026)
args = ap.parse_args()
cfg = load_cfg(args.config)
rng = np.random.default_rng(args.seed)
if args.per_class is None:
    args.per_class = len(pd.read_csv(need(out(cfg, "tables", "age_matched_pairs_newhandpd.csv"), "scripts/09_age_control.py")))
print(f"random subsets of {args.per_class} patients + {args.per_class} controls (same size as the age-matched cohort)")
img = pd.read_csv(need(out(cfg, "manifest_newhandpd.csv")))
subj = img.groupby("subject_id").agg(label=("label", "first"), age=("age", "first"))
rows = []
for k in range(args.draws):
    pick = []
    for c in (1, 0):
        pool = subj[subj.label == c].index.to_numpy()
        pick += list(rng.choice(pool, args.per_class, replace=False))
    pick = set(pick)
    sub = subj.loc[sorted(pick)]
    gap = sub[sub.label == 1].age.mean() - sub[sub.label == 0].age.mean()
    for base in ("newhandpd", "newhandpdsig"):
        man = pd.read_csv(need(out(cfg, f"manifest_{base}.csv")))
        m = man[man.subject_id.isin(pick)].reset_index(drop=True).copy()
        name = f"{base}rs{k}"
        m["dataset"] = name
        m.to_csv(out(cfg, f"manifest_{name}.csv"), index=False)
        make_splits(m, seeds=tuple(range(5))).to_csv(out(cfg, f"splits_{name}.csv"), index=False)
        fp = out(cfg, f"features_{base}.csv")
        if os.path.exists(fp):
            pd.read_csv(fp).to_csv(out(cfg, f"features_{name}.csv"), index=False)
    rows.append(dict(draw=k, participants=len(sub), pd=int((sub.label == 1).sum()), controls=int((sub.label == 0).sum()),
                     age_pd=sub[sub.label == 1].age.mean(), age_ctrl=sub[sub.label == 0].age.mean(), age_gap=gap))
info = pd.DataFrame(rows)
info.to_csv(out(cfg, "tables", "size_control_draws.csv"), index=False)
print(info.round(1).to_string(index=False))
print(f"Full cohort age gap: {subj[subj.label == 1].age.mean() - subj[subj.label == 0].age.mean():.1f} years "
      "(the age-matched cohort has a gap close to 0)")

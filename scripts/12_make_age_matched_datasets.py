"""Step 12: age-matched cohorts for retraining (training and test folds both age-matched; Section 4.5 (iv)).

Writes manifests, splits and features for <ds>agem (newhandpdagem, newhandpdsigagem, pahawagem) that contain only
the age-matched participants found by 09_age_control.py. Then run 03_run_audit.py on these datasets, e.g.
    python scripts/03_run_audit.py --dataset newhandpdagem --pipelines P1_svm P1_rf P2_xgb
"""
import argparse
import os

import pandas as pd

from _common import load_cfg, need, out
from hwleak.splits import make_splits

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
cfg = load_cfg(ap.parse_args().config)
for ds in ("newhandpd", "newhandpdsig", "pahaw"):
    pf = out(cfg, "tables", f"age_matched_pairs_{ds}.csv")
    if not os.path.exists(pf):
        print(f"{ds}: no matched pairs, run scripts/09_age_control.py first")
        continue
    pairs = pd.read_csv(pf)
    if len(pairs) < 5:
        print(f"{ds}: only {len(pairs)} age-matched pairs, cohort not created")
        continue
    pair_of = {**dict(zip(pairs.patient, pairs.pair)), **dict(zip(pairs.control, pairs.pair))}
    keep = set(pair_of)
    man = pd.read_csv(need(out(cfg, f"manifest_{ds}.csv")))
    sub = man[man["subject_id"].isin(keep)].reset_index(drop=True).copy()
    name = f"{ds}agem"
    sub["dataset"] = name
    sub.to_csv(out(cfg, f"manifest_{name}.csv"), index=False)
    # both members of a pair are kept in the same fold, so every fold stays age-balanced
    make_splits(sub, seeds=tuple(range(5)), groups=sub["subject_id"].map(pair_of).to_numpy()).to_csv(
        out(cfg, f"splits_{name}.csv"), index=False)
    fp = out(cfg, f"features_{ds}.csv")
    if os.path.exists(fp):
        pd.read_csv(fp).to_csv(out(cfg, f"features_{name}.csv"), index=False)
    subj = sub.groupby("subject_id")["label"].first()
    print(f"{name}: {subj.size} participants ({int((subj == 1).sum())} PD / {int((subj == 0).sum())} controls), {len(sub)} samples")

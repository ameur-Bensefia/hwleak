"""Step 17: participant-level PaHaW pipeline (one sample per participant, Section 4.2).

In the audit, each PaHaW recording is one sample and the eight tasks are pooled. Here each participant is ONE
sample: the 38 kinematic features of each of the eight tasks are concatenated (8 x 38 = 304 features; a missing
recording gives missing values, imputed inside the training fold). With one sample per participant, sample-wise and
subject-wise splits coincide and no identity leakage is possible. The same SVM / RF / XGBoost pipelines, grids and
inner validation are used (hwleak/classical.py).

Creates manifest_pahawpart.csv, features_pahawpart.csv and splits_pahawpart.csv; then run
    python scripts/03_run_audit.py --dataset pahawpart --pipelines P1_svm P1_rf P2_xgb --protocols subject
"""
import argparse

import pandas as pd

from _common import load_cfg, need, out
from hwleak.splits import make_splits

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
cfg = load_cfg(ap.parse_args().config)
man = pd.read_csv(need(out(cfg, "manifest_pahaw.csv")))
feats = pd.read_csv(need(out(cfg, "features_pahaw.csv"), "scripts/02b_extract_features.py"))
d = man[["sample_id", "subject_id", "task"]].merge(feats, on="sample_id", how="inner")
fcols = [c for c in feats.columns if c != "sample_id"]
wide = d.pivot_table(index="subject_id", columns="task", values=fcols, aggfunc="first")
wide.columns = [f"{t}__{f}" for f, t in wide.columns]
wide = wide.reindex(sorted(wide.columns), axis=1)
subj = man.groupby("subject_id").agg(label=("label", "first"), code=("code", "first"), clinic_id=("clinic_id", "first"),
                                     age=("age", "first"), sex=("sex", "first")).loc[wide.index]
pm = pd.DataFrame(dict(sample_id="pahawpart/" + subj.index.astype(str), dataset="pahawpart", subject_id=subj.index,
                       label=subj["label"].to_numpy(), task="all_tasks", modality="table", path="",
                       code=subj["code"].to_numpy(), clinic_id=subj["clinic_id"].to_numpy(),
                       age=subj["age"].to_numpy(), sex=subj["sex"].to_numpy())).reset_index(drop=True)
pm.to_csv(out(cfg, "manifest_pahawpart.csv"), index=False)
f = wide.reset_index(drop=True)
f.insert(0, "sample_id", pm["sample_id"])
f.to_csv(out(cfg, "features_pahawpart.csv"), index=False)
make_splits(pm, seeds=tuple(range(5))).to_csv(out(cfg, "splits_pahawpart.csv"), index=False)
print(f"pahawpart: {len(pm)} participants ({int(pm.label.sum())} PD), {f.shape[1] - 1} features, "
      f"{int(f.isna().any(axis=1).sum())} participants with at least one missing task")

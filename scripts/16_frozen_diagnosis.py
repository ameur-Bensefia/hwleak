"""Step 16: controls for the identity-only network (Sections 4.4 and 5.3).

The identity-only network is trained on writer labels; a logistic regression on its frozen embeddings then predicts
the diagnosis. Two controls use exactly the same downstream classifier and folds but an embedding that was never
trained on these drawings at all:
  frozen_imagenet  ResNet-50 with ImageNet weights (emb_frozen_<ds>.npz from 04a)
  frozen_random    the same ResNet-50 with random weights (emb_random_<ds>.npz from 04a --weights random)
If writer training is what makes the embedding diagnostic, the identity-only network should beat both controls.

Downstream classifier, identical to the identity-only pipeline (hwleak/deep/train.py run_fold): fitted on the training
fold minus the writer-probe samples, standardized, logistic regression with balanced class weights. The 2048-d
embedding is first reduced to 128 principal components fitted on the training fold (the identity-only embedding has
128 dimensions). The writer probe of Section 4.4 is computed on the same split for comparison.
Writes results/predictions/controls/<ds>_P4_frozen_<w>_<protocol>_s<seed>.csv and tables/controls_writer_probe.csv.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from _common import load_cfg, need, out
from hwleak.probes import verification_eer, writer_probe
from hwleak.splits import fold_indices, matched_holdout

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
ap.add_argument("--datasets", nargs="+", default=["newhandpd", "handpd"])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
args = ap.parse_args()
cfg = load_cfg(args.config)
probe_rows = []
for ds in args.datasets:
    man = pd.read_csv(need(out(cfg, f"manifest_{ds}.csv")))
    sp = pd.read_csv(need(out(cfg, f"splits_{ds}.csv"), "scripts/02_make_splits.py"))
    for w in ("imagenet", "random"):
        fn = out(cfg, f"emb_{'frozen' if w == 'imagenet' else 'random'}_{ds}.npz")
        if not os.path.exists(fn):
            print(f"missing {fn}: run 04a_frozen_embeddings.py --dataset {ds} --weights {w}")
            continue
        e = np.load(fn, allow_pickle=True)
        pos = pd.Series(range(len(e["sample_id"])), index=e["sample_id"])
        Z = e["Z"][pos.loc[man["sample_id"]].to_numpy()]
        name = f"P4_frozen_{w}"
        for protocol in ("sample", "subject"):
            for seed in args.seeds:
                dest = out(cfg, "predictions", "controls", f"{ds}_{name}_{protocol}_s{seed}.csv")
                col = f"{protocol}_s{seed}"
                preds = []
                for k in sorted(sp[col].unique()):
                    tr, te = fold_indices(sp, col, int(k))
                    rtr = man.iloc[tr].reset_index(drop=True)
                    held = matched_holdout(rtr, man, protocol, seed)
                    fit = tr[~held]
                    nc = min(128, len(fit) - 1, Z.shape[1])
                    clf = make_pipeline(StandardScaler(), PCA(nc, random_state=seed), StandardScaler(),
                                        LogisticRegression(max_iter=3000, class_weight="balanced"))
                    clf.fit(Z[fit], man["label"].to_numpy()[fit])
                    m = man.iloc[te]
                    preds.append(pd.DataFrame(dict(dataset=ds, pipeline=name, protocol=protocol, seed=seed, fold=k,
                                                   sample_id=m["sample_id"].to_numpy(),
                                                   subject_id=m["subject_id"].to_numpy(), task=m["task"].to_numpy(),
                                                   y_true=m["label"].to_numpy(),
                                                   prob=clf.predict_proba(Z[te])[:, 1])))
                    if protocol == "subject" and held.any():
                        red = make_pipeline(StandardScaler(), PCA(nc, random_state=seed)).fit(Z[fit])
                        r = dict(dataset=ds, pipeline=name, seed=seed, fold=int(k))
                        r.update(writer_probe(red.transform(Z[fit]), man["subject_id"].to_numpy()[fit],
                                              red.transform(Z[tr[held]]), man["subject_id"].to_numpy()[tr[held]]))
                        r.update(verification_eer(red.transform(Z[te]), man["subject_id"].to_numpy()[te]))
                        probe_rows.append(r)
                pd.concat(preds, ignore_index=True).to_csv(dest, index=False)
            print("saved", ds, name)
if probe_rows:
    p = pd.DataFrame(probe_rows)
    p.to_csv(out(cfg, "tables", "controls_writer_probe_per_fold.csv"), index=False)
    agg = p.groupby(["dataset", "pipeline"]).agg(writer_top1=("writer_top1", "mean"), sd=("writer_top1", "std"),
                                                 chance=("chance", "mean"), eer=("eer", "mean")).reset_index()
    agg.to_csv(out(cfg, "tables", "controls_writer_probe.csv"), index=False)
    print(agg.round(3).to_string(index=False))

"""Step 3: leakage audit (Section 4.3). Out-of-fold predictions under sample-wise and subject-wise folds.

Each (dataset, pipeline, protocol, seed) run writes <output_dir>/predictions/audit/<tag>.csv and is skipped if that
file exists, so an interrupted job can be restarted.

Pipelines: P1_svm, P1_rf, P2_xgb (feature-based), P4 (ResNet-50, images), P8 (CNN-BiGRU, pen signals).

Examples
  python scripts/03_run_audit.py --dataset pahaw --pipelines P1_svm P1_rf P2_xgb
  python scripts/03_run_audit.py --dataset newhandpd --pipelines P4 --seeds 0 1 2
  python scripts/03_run_audit.py --dataset newhandpd --pipelines P4 --identity-only --seeds 0 1 2   # Section 4.4
"""
import argparse
import os

import pandas as pd

from _common import load_cfg, need, out

CLASSICAL = {"P1_svm": "svm", "P1_rf": "rf", "P2_xgb": "xgb"}

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
ap.add_argument("--dataset", required=True)
ap.add_argument("--pipelines", nargs="+", required=True)
ap.add_argument("--protocols", nargs="+", default=["sample", "subject"])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--tasks", nargs="*", default=None, help="restrict to tasks, e.g. spiral meander")
ap.add_argument("--identity-only", action="store_true")
ap.add_argument("--preproc", default="minimal", choices=["minimal", "harmonized"],
                help="image preprocessing; results of the two modes are stored separately")
args = ap.parse_args()
cfg = load_cfg(args.config)

man = pd.read_csv(need(out(cfg, f"manifest_{args.dataset}.csv")))
sp = pd.read_csv(need(out(cfg, f"splits_{args.dataset}.csv"), "scripts/02_make_splits.py"))
assert (man["sample_id"].to_numpy() == sp["sample_id"].to_numpy()).all(), "manifest and splits misaligned"
if args.tasks:
    keep = man["task"].isin(args.tasks).to_numpy()
    man, sp = man[keep].reset_index(drop=True), sp[keep].reset_index(drop=True)

for pl in args.pipelines:
    for protocol in args.protocols:
        if f"{protocol}_s{args.seeds[0]}" not in sp.columns:
            print(f"skip {protocol}: no such split column")
            continue
        for seed in args.seeds:
            tag = f"{args.dataset}_{pl}{'_idonly' if args.identity_only else ''}{'_harm' if args.preproc == 'harmonized' else ''}_{protocol}_s{seed}"
            dest = out(cfg, "predictions", "audit", tag + ".csv")
            if os.path.exists(dest):
                print("done:", tag)
                continue
            if pl in CLASSICAL:
                from hwleak.classical import run_protocol
                feats = pd.read_csv(need(out(cfg, f"features_{args.dataset}.csv"), "scripts/02b_extract_features.py"))
                X = man[["sample_id"]].merge(feats, on="sample_id", how="left").drop(columns="sample_id")
                pred = run_protocol(X.to_numpy(float), man, sp, CLASSICAL[pl], protocol, seed, pl)
            else:
                from hwleak.deep.train import DEFAULTS, run_fold
                DEFAULTS["preproc"] = args.preproc
                col = f"{protocol}_s{seed}"
                emb_dir = out(cfg, "embeddings", "audit", "x")[:-2]
                pred = pd.concat([run_fold(man, sp, pl, protocol, seed, int(k), emb_dir,
                                           identity_only=args.identity_only)
                                  for k in sorted(sp[col].unique())], ignore_index=True)
            pred.to_csv(dest, index=False)
            from hwleak.metrics import basic, subject_level
            s = subject_level(pred)
            print(f"{tag}: sample BAcc={basic(pred.y_true.values, pred.prob.values)['bacc']:.3f} "
                  f"subject BAcc={basic(s.y_true.values, s.prob.values)['bacc']:.3f}")

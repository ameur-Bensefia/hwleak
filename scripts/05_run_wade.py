"""Step 5: writer-adversarial encoder (WADE) and baselines on subject-wise folds (Section 4.6).

Variants: erm, dann, controls_only, wade_nocon (no contrastive loss), wade. Embeddings are saved to
<output_dir>/embeddings/wade/ for the writer probes of step 4.

  python scripts/05_run_wade.py --dataset newhandpd --pipelines P4 --variants erm dann controls_only wade_nocon wade
  python scripts/05_run_wade.py --dataset newhandpd --pipelines P4 --variants wade --lam-max 0.1 1.0   # sensitivity
  python scripts/05_run_wade.py --dataset newhandpd --pipelines P4 --variants wade --alpha 1.0
"""
import argparse
import os

import numpy as np
import pandas as pd

from _common import load_cfg, need, out
from hwleak.deep.train import DEFAULTS, make_ds, predict
from hwleak.deep.wade import train_variant
from hwleak.splits import fold_indices, inner_split, probe_holdout

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
ap.add_argument("--dataset", required=True)
ap.add_argument("--pipelines", nargs="+", default=["P4"])
ap.add_argument("--variants", nargs="+", default=["erm", "dann", "controls_only", "wade_nocon", "wade"])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--lam-max", type=float, nargs="+", default=[0.3])
ap.add_argument("--alpha", type=float, default=0.5)
ap.add_argument("--tag-lam", action="store_true", help="always write the lambda in the run name (sensitivity grid)")
ap.add_argument("--tasks", nargs="*", default=None)
ap.add_argument("--preproc", default="minimal", choices=["minimal", "harmonized"],
                help="image preprocessing; results of the two modes are stored separately")
args = ap.parse_args()
cfg = load_cfg(args.config)
man = pd.read_csv(need(out(cfg, f"manifest_{args.dataset}.csv")))
sp = pd.read_csv(need(out(cfg, f"splits_{args.dataset}.csv"), "scripts/02_make_splits.py"))
if args.tasks:
    keep = man["task"].isin(args.tasks).to_numpy()
    man, sp = man[keep].reset_index(drop=True), sp[keep].reset_index(drop=True)
DEFAULTS["preproc"] = args.preproc
emb_dir = os.path.dirname(out(cfg, "embeddings", "wade", "x"))

for pl in args.pipelines:
    for var in args.variants:
        for lam in (args.lam_max if var != "erm" else [0.0]):
            name = (f"{pl}_{var}" + (f"_lam{lam}" if len(args.lam_max) > 1 or args.tag_lam else "")
                    + (f"_a{args.alpha}" if args.alpha != 0.5 and var == "wade" else "")
                    + ("_harm" if args.preproc == "harmonized" else ""))
            for seed in args.seeds:
                dest = out(cfg, "predictions", "wade", f"{args.dataset}_{name}_subject_s{seed}.csv")
                if os.path.exists(dest):
                    continue
                col, preds = f"subject_s{seed}", []
                for k in sorted(sp[col].unique()):
                    tr, te = fold_indices(sp, col, int(k))
                    rtr, rte = man.iloc[tr].reset_index(drop=True), man.iloc[te].reset_index(drop=True)
                    held = probe_holdout(rtr, seed)
                    rfit = rtr[~held].reset_index(drop=True)
                    itr, iva = inner_split(rfit, "subject", seed)
                    model = train_variant(rfit.iloc[itr], rfit.iloc[iva], pl, var, seed, lam_max=lam, alpha=args.alpha)
                    prob, z_te = predict(model, make_ds(rte, pl, False, seed))
                    _, z_fit = predict(model, make_ds(rfit, pl, False, seed))
                    _, z_held = predict(model, make_ds(rtr[held].reset_index(drop=True), pl, False, seed))
                    np.savez_compressed(os.path.join(emb_dir, f"emb_{args.dataset}_{name}_subject_s{seed}_f{k}.npz"),
                                        z_fit=z_fit, s_fit=rfit["subject_id"].to_numpy(), z_held=z_held,
                                        s_held=rtr[held]["subject_id"].to_numpy(), z_test=z_te,
                                        s_test=rte["subject_id"].to_numpy(), y_test=rte["label"].to_numpy())
                    preds.append(pd.DataFrame(dict(dataset=args.dataset, pipeline=name, protocol="subject", seed=seed,
                                                   fold=k, sample_id=rte["sample_id"], subject_id=rte["subject_id"],
                                                   task=rte["task"], y_true=rte["label"], prob=prob)))
                pd.concat(preds).to_csv(dest, index=False)
                print("saved", dest)

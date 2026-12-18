"""Step 6: train on one dataset, test on another, same task only (Section 4.7).

Participants shared by HandPD and NewHandPD (overlap file of script 01b) are excluded automatically:
  --exclude-from test   removed from the test set only; training keeps every participant (NewHandPD -> HandPD)
  --exclude-from both   removed from both sets (NewHandPD + HandPD -> PaHaW)
  --keep-shared         not removed, to measure their effect
PaHaW trajectories are rendered to images and every image goes through the same harmonized preprocessing.

  python scripts/06_run_crossdataset.py --train newhandpd --test handpd --task spiral --pipelines P4 \
      --variants erm dann wade --exclude-from test
  python scripts/06_run_crossdataset.py --train newhandpd handpd --test pahaw --task spiral --pipelines P4 \
      --variants erm dann wade
"""
import argparse
import os

import pandas as pd

from _common import load_cfg, need, out
from hwleak.deep.train import DEFAULTS, make_ds, predict
from hwleak.deep.wade import train_variant
from hwleak.splits import inner_split

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
ap.add_argument("--train", nargs="+", required=True)
ap.add_argument("--test", required=True)
ap.add_argument("--task", required=True, help="spiral or meander")
ap.add_argument("--pipelines", nargs="+", default=["P4"])
ap.add_argument("--variants", nargs="+", default=["erm", "dann", "wade"])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--exclude", nargs="*", default=[], help="subject_ids to drop; default: the overlap file of 01b")
ap.add_argument("--keep-shared", action="store_true", help="keep the shared participants (to measure their effect)")
ap.add_argument("--exclude-from", default="both", choices=["both", "test"],
                help="both: shared participants removed from the training and test sets; test: removed from the test set only")
ap.add_argument("--preproc", default="harmonized", choices=["minimal", "harmonized"],
                help="image preprocessing; results of the two modes are stored separately")
args = ap.parse_args()
cfg = load_cfg(args.config)

ov = out(cfg, "overlap_subjects_handpd_newhandpd.csv")
if not args.exclude and not args.keep_shared and os.path.exists(ov) and {"handpd", "newhandpd"} & (set(args.train) | {args.test}):
    o = pd.read_csv(ov)
    args.exclude = sorted(set(o["subject_a"]) | set(o["subject_b"]))
    print(f"excluding {len(args.exclude)} subject IDs shared between HandPD and NewHandPD")


def load(ds, exclude=True):
    m = pd.read_csv(need(out(cfg, f"manifest_{ds}.csv")))
    keep = (m["task"] == args.task) & (~m["subject_id"].isin(args.exclude) if exclude else True)
    return m[keep].reset_index(drop=True)


DEFAULTS["preproc"] = args.preproc
tr_all = pd.concat([load(d, exclude=args.exclude_from == "both") for d in args.train], ignore_index=True)
te = load(args.test)
tag = "+".join(args.train) + "->" + args.test
suffix = ("_shared" if args.keep_shared else "") + ("_testexcl" if args.exclude_from == "test" else "")
protocol = f"cross:{tag}" + ("+shared" if args.keep_shared else "") + ("+testexcl" if args.exclude_from == "test" else "")
for pl in args.pipelines:
    for var in args.variants:
        for seed in args.seeds:
            dest = out(cfg, "predictions", "cross",
                       f"{tag.replace('->', '_to_')}_{args.task}{suffix}_{pl}_{var}_s{seed}.csv")
            if os.path.exists(dest):
                continue
            itr, iva = inner_split(tr_all, "subject", seed)
            model = train_variant(tr_all.iloc[itr], tr_all.iloc[iva], pl, var, seed)
            prob, _ = predict(model, make_ds(te, pl, False, seed))
            pd.DataFrame(dict(dataset=args.test, pipeline=f"{pl}_{var}", protocol=protocol, seed=seed, fold=0,
                              sample_id=te["sample_id"], subject_id=te["subject_id"], task=te["task"],
                              y_true=te["label"], prob=prob)).to_csv(dest, index=False)
            print("saved", dest)

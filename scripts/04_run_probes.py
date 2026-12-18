"""Step 4: identity probes (Section 4.4).

(a) Writer probe and verification EER on every saved embedding file of a subject-wise run (audit networks and, after
    step 5, the adversarial variants) -> <output_dir>/tables/probes_writer.csv
(b) Representation-level probes on handcrafted features and frozen ImageNet embeddings: nearest-neighbour
    same-subject rate (sample-wise split) and the label-permutation test -> tables/probes_representation.csv
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

from _common import load_cfg, manifests, out
from hwleak.probes import nn_same_subject_rate, permutation_test, verification_eer, writer_probe

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
ap.add_argument("--n-perm", type=int, default=200)
args = ap.parse_args()
cfg = load_cfg(args.config)

# (a) writer probe and EER from per-fold embeddings
rows = []
for f in sorted(glob.glob(os.path.join(cfg["output_dir"], "embeddings", "*", "emb_*_subject_s*_f*.npz"))):
    d = np.load(f, allow_pickle=True)
    m = re.match(r"emb_(?P<ds>[^_]+)_(?P<pl>.+)_subject_s(?P<seed>\d+)_f(?P<fold>\d+)\.npz", os.path.basename(f))
    r = dict(source=os.path.basename(os.path.dirname(f)), dataset=m["ds"], pipeline=m["pl"],
             seed=int(m["seed"]), fold=int(m["fold"]))
    if len(d["z_held"]):
        r.update(writer_probe(d["z_fit"], d["s_fit"], d["z_held"], d["s_held"]))
    r.update(verification_eer(d["z_test"], d["s_test"]))
    rows.append(r)
if rows:
    w = pd.DataFrame(rows)
    w.to_csv(out(cfg, "tables", "probes_writer_per_fold.csv"), index=False)
    agg = w.groupby(["source", "dataset", "pipeline"]).agg(
        writer_top1=("writer_top1", "mean"), chance=("chance", "mean"), eer=("eer", "mean"), n=("fold", "size"))
    agg.reset_index().to_csv(out(cfg, "tables", "probes_writer.csv"), index=False)
    print(agg.round(3))

# (b) representation-level probes
rep = []
for f in manifests(cfg):
    ds = os.path.basename(f)[9:-4]
    if ds.endswith(("agem", "part")) or re.search(r"rs\d+$", ds):
        continue  # derived cohorts: representation probes are reported for the full datasets only
    man = pd.read_csv(f)
    sp = pd.read_csv(out(cfg, f"splits_{ds}.csv"))
    reps = {}
    fp = out(cfg, f"features_{ds}.csv")
    if os.path.exists(fp):
        X = man[["sample_id"]].merge(pd.read_csv(fp), on="sample_id", how="left").drop(columns="sample_id")
        reps["handcrafted"] = X.fillna(X.median()).to_numpy(float)
    ep = out(cfg, f"emb_frozen_{ds}.npz")
    if os.path.exists(ep):
        e = np.load(ep, allow_pickle=True)
        order = pd.Series(range(len(e["sample_id"])), index=e["sample_id"])
        reps["imagenet_frozen"] = e["Z"][order.loc[man["sample_id"]].to_numpy()]
    for name, Z in reps.items():
        r = dict(dataset=ds, representation=name)
        r.update(nn_same_subject_rate(Z, man, sp["sample_s0"].to_numpy()))
        r.update(permutation_test(Z, man, n_perm=args.n_perm))
        rep.append(r)
        print(r)
if rep:
    pd.DataFrame(rep).to_csv(out(cfg, "tables", "probes_representation.csv"), index=False)

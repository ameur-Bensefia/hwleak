"""Step 2b: handcrafted features for the feature-based pipelines (P1, P2).
  pahaw         kinematic, pressure, in-air and spectral features from the tablet trajectories
  newhandpdsig  channel statistics from the six sensor channels of the pen
  newhandpd     the nine image features released with the dataset (NewSpiral.csv, NewMeander.csv)
"""
import argparse
import glob
import os
import re

import pandas as pd
from tqdm import tqdm

from _common import load_cfg, manifests, out
from hwleak.features import kinematic_features, multichannel_features
from hwleak.signals import load_signal

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
args = ap.parse_args()
cfg = load_cfg(args.config)
fs = cfg.get("signals", {})
for f in manifests(cfg):
    ds = os.path.basename(f)[9:-4]
    man = pd.read_csv(f)
    mod = man["modality"].iloc[0]
    if ds.endswith(("agem", "part")) or re.search(r"rs\d+$", ds):
        continue  # derived cohorts: their feature files are written by scripts 12, 13 and 17
    if mod in ("signal_xy", "signal_bisp"):
        rows, failed = [], []
        for r in tqdm(man.itertuples(), total=len(man), desc=ds):
            try:
                sig = load_signal(r.path)
                fx = kinematic_features(sig) if mod == "signal_xy" else multichannel_features(sig, fs.get("newhandpd_fs", 100))
                rows.append(dict(sample_id=r.sample_id, **fx))
            except Exception as e:  # unreadable or too short recording: report, do not stop
                failed.append((r.path, str(e)[:80]))
        feats = pd.DataFrame(rows)
        qc_cols = [c for c in feats.columns if c.startswith("n_clock")]
        if qc_cols:  # quality-control counters describe the device, not the writing: kept out of the features
            feats[["sample_id"] + qc_cols].to_csv(out(cfg, f"qc_{ds}.csv"), index=False)
            feats = feats.drop(columns=qc_cols)
        if failed:
            pd.DataFrame(failed, columns=["path", "error"]).to_csv(out(cfg, f"features_{ds}_failed.csv"), index=False)
            print(f"  {len(failed)} files could not be read -> {out(cfg, f'features_{ds}_failed.csv')}")
    elif ds == "newhandpd":
        # the dataset's own released image features (New*.csv), linked to each image by file name
        root = cfg["datasets"]["newhandpd"]["root"]
        parts = []
        for x in glob.glob(os.path.join(root, "New*.csv")):
            t = pd.read_csv(x)
            if "spiral" in os.path.basename(x).lower():
                # The patient rows of NewSpiral.csv carry meander file names (mea*-P*.jpg) although their values
                # differ from NewMeander.csv; they are assigned to the spiral drawings (sp*-P*.jpg). See script 18.
                t["IMAGE_NAME"] = t["IMAGE_NAME"].str.replace(r"^mea", "sp", regex=True)
            parts.append(t)
        rel = pd.concat(parts, ignore_index=True)
        first = list(rel.columns).index("RMS")
        feats = rel[["IMAGE_NAME"] + list(rel.columns[first:])].copy()
        feats.insert(0, "sample_id", "newhandpd/image/" + feats.pop("IMAGE_NAME"))
        feats = feats.drop_duplicates("sample_id")
    else:
        print(f"{ds}: image dataset, no handcrafted features")
        continue
    feats.to_csv(out(cfg, f"features_{ds}.csv"), index=False)
    print(f"{ds}: {feats.shape[1] - 1} features for {len(feats)} samples")

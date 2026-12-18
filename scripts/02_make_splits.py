"""Step 2: fixed sample-wise and subject-wise folds (5 folds, seeds 0-4) for every dataset."""
import argparse
import os

import pandas as pd

from _common import load_cfg, manifests, out
from hwleak.splits import make_splits

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
args = ap.parse_args()
cfg = load_cfg(args.config)
for f in manifests(cfg):
    ds = os.path.basename(f)[9:-4]
    man = pd.read_csv(f)
    sp = make_splits(man, seeds=args.seeds)
    sp.to_csv(out(cfg, f"splits_{ds}.csv"), index=False)
    print(f"{ds}: {len(sp)} samples, columns {[c for c in sp.columns if '_s' in c]}")

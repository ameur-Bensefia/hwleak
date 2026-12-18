"""Step 1: one manifest per dataset (NewHandPD images and NewHandPD pen signals are kept separate).

Exact copies within a dataset (identical decoded content) are removed first; see hwleak/dedup.py. The removed files
are listed in <output_dir>/tables/within_duplicates_<dataset>.csv.

Writes <output_dir>/manifest_{handpd,newhandpd,newhandpdsig,pahaw}.csv and prints a summary (Table 2).
"""
import argparse

import pandas as pd

from _common import load_cfg, out
from hwleak import manifest as M
from hwleak.dedup import drop_exact_duplicates, summarize_report

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
ap.add_argument("--no-dedup", action="store_true", help="keep exact within-dataset copies")
args = ap.parse_args()
cfg = load_cfg(args.config)
d = cfg["datasets"]
built = {}
if d.get("handpd"):
    built["handpd"] = M.build_handpd(d["handpd"]["root"])
if d.get("newhandpd"):
    nh = M.build_newhandpd(d["newhandpd"]["root"])
    built["newhandpd"] = nh[nh["modality"] == "image"].reset_index(drop=True)
    sig = nh[nh["modality"] == "signal_bisp"].reset_index(drop=True).copy()
    sig["dataset"] = "newhandpdsig"
    built["newhandpdsig"] = sig
if d.get("pahaw"):
    built["pahaw"] = M.build_pahaw(d["pahaw"]["root"])

for name, df in list(built.items()):
    if len(df) == 0:
        print(f"{name}: no samples found; check the path in the configuration file")
        continue
    if not args.no_dedup:
        df, rep = drop_exact_duplicates(df)
        rep.to_csv(out(cfg, "tables", f"within_duplicates_{name}.csv"), index=False)
        print(f"{name}: exact-duplicate check\n" + summarize_report(rep))
        built[name] = df
    df.to_csv(out(cfg, f"manifest_{name}.csv"), index=False)
found = [df for df in built.values() if len(df)]
if not found:
    raise SystemExit("No dataset found. Check the paths in the configuration file.")
print(M.summarize(pd.concat(found, ignore_index=True)))

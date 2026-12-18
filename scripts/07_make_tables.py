"""Step 7: Tables 4, 8 and 9 from the saved predictions (balanced accuracy, AUC, sensitivity, specificity with
participant-bootstrap intervals; sample-wise minus subject-wise gap with paired intervals) and the probe tables."""
import argparse
import glob
import json
import os

import pandas as pd

from _common import load_cfg, out
from hwleak.metrics import delta_ci, leakage_gap, summarize_runs

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
ap.add_argument("--n-boot", type=int, default=2000)
args = ap.parse_args()
cfg = load_cfg(args.config)


def read(sub):
    files = glob.glob(os.path.join(cfg["output_dir"], "predictions", sub, "*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


audit = read("audit")
if len(audit):
    for level in ("sample", "subject"):
        s = summarize_runs(audit, level, args.n_boot)
        s.to_csv(out(cfg, "tables", f"table4_audit_{level}level.csv"), index=False)
        gap = leakage_gap(s)
        ci = delta_ci(audit[audit.protocol.isin(["sample", "subject"])], level, n_boot=args.n_boot)
        attrs = gap.attrs
        gap = gap.merge(ci.drop(columns="level"), on=["dataset", "pipeline"], how="left")
        gap.attrs = attrs
        gap.to_csv(out(cfg, "tables", f"table4_gap_{level}level.csv"), index=False)
        print(f"\n== Table 4 ({level}-level balanced accuracy)\n", gap.round(3).to_string(index=False))
        if "wilcoxon" in gap.attrs:
            print("Wilcoxon sample > subject:", gap.attrs["wilcoxon"])
            json.dump(gap.attrs["wilcoxon"], open(out(cfg, "tables", f"table4_wilcoxon_{level}.json"), "w"), indent=1)

wade = read("wade")
if len(wade):
    s = summarize_runs(wade, "subject", args.n_boot)
    probes = out(cfg, "tables", "probes_writer.csv")
    if os.path.exists(probes):
        p = pd.read_csv(probes)
        p = p[p["source"] == "wade"][["dataset", "pipeline", "writer_top1", "chance", "eer"]]
        s = s.merge(p, on=["dataset", "pipeline"], how="left")
    s.to_csv(out(cfg, "tables", "table8_adversarial_subjectlevel.csv"), index=False)
    print("\n== Table 8 (subject-level, subject-wise CV)\n", s.round(3).to_string(index=False))

cross = read("cross")
if len(cross):
    s = summarize_runs(cross, "subject", args.n_boot)
    s.to_csv(out(cfg, "tables", "table9_cross_subjectlevel.csv"), index=False)
    print("\n== Table 9 (cross-dataset, subject-level)\n", s.round(3).to_string(index=False))

for f in ("probes_writer.csv", "probes_representation.csv"):
    p = out(cfg, "tables", f)
    if os.path.exists(p):
        print(f"\n== Table 5 source: {f}\n", pd.read_csv(p).round(3).to_string(index=False))

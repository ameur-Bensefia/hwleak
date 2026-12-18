"""Step 14: summary of the size control: full cohort vs random subsets of the same size vs age-matched cohort.

Reads results/tables/table4_audit_subjectlevel.csv (run 07_make_tables.py first) and reports participant-level
subject-wise balanced accuracy for each pipeline: full cohort, mean +- SD (min-max) over random-subset draws,
and the age-matched cohort.
"""
import argparse

import pandas as pd

from _common import load_cfg, need, out

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
cfg = load_cfg(ap.parse_args().config)
t = pd.read_csv(need(out(cfg, "tables", "table4_audit_subjectlevel.csv"), "scripts/07_make_tables.py"))
t = t[t.protocol == "subject"]
rows = []
for base in ("newhandpd", "newhandpdsig"):
    rs = t[t.dataset.str.fullmatch(rf"{base}rs\d+")]
    for pl, g in rs.groupby("pipeline"):
        full = t[(t.dataset == base) & (t.pipeline == pl)]
        agem = t[(t.dataset == f"{base}agem") & (t.pipeline == pl)]
        rows.append(dict(dataset=base, pipeline=pl, draws=len(g),
                         full_cohort=float(full.bacc.iloc[0]) if len(full) else float("nan"),
                         random_mean=g.bacc.mean(), random_sd=g.bacc.std(ddof=1) if len(g) > 1 else float("nan"),
                         random_min=g.bacc.min(), random_max=g.bacc.max(),
                         age_matched=float(agem.bacc.iloc[0]) if len(agem) else float("nan")))
res = pd.DataFrame(rows)
res.to_csv(out(cfg, "tables", "size_control.csv"), index=False)
pd.set_option("display.width", 200)
print((res.set_index(["dataset", "pipeline"]) * 1).round(3).to_string())
print("\nReading: if random_mean is close to age_matched, the drop on the matched cohort is explained by the "
      "smaller training set; if random_mean is close to full_cohort, it is explained by age balance.")

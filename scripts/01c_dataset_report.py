"""Step 1c: Table 2 (participants, samples per participant, age and sex by class) from the manifests."""
import argparse

import pandas as pd

from _common import load_cfg, manifests, out

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
cfg = load_cfg(ap.parse_args().config)
rows = []
for f in manifests(cfg):
    m = pd.read_csv(f)
    subj = m.groupby("subject_id").agg(label=("label", "first"), age=("age", "first"), sex=("sex", "first"),
                                       n=("sample_id", "size"))
    r = dict(dataset=m["dataset"].iloc[0], modality=m["modality"].iloc[0], samples=len(m),
             subjects=len(subj), patients=int((subj.label == 1).sum()), controls=int((subj.label == 0).sum()),
             samples_per_subject=f"{subj.n.min()}-{subj.n.max()}", tasks=", ".join(sorted(m["task"].unique())))
    for lab, name in ((1, "patients"), (0, "controls")):
        a = subj[subj.label == lab]["age"].dropna()
        r[f"age_{name}"] = f"{a.mean():.1f} ± {a.std():.1f}" if len(a) else "n/a"
        s = subj[subj.label == lab]["sex"].dropna()
        r[f"male_{name}"] = f"{(s.astype(str).str.upper() == 'M').mean():.0%}" if len(s) else "n/a"
    rows.append(r)
t = pd.DataFrame(rows)
t.to_csv(out(cfg, "tables", "table2_datasets.csv"), index=False)
print(t.to_string(index=False))

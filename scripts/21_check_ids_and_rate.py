"""Step 21: two data checks (Sections 3.2 and 6.4).

1. HandPD participant identifiers. The image file names carry a four-digit number (0002-1.jpg). The HandPD release
   may also contain CSV files with IMAGE_NAME, ID_EXAM, ID_PATIENT (and AGE). This script looks for such files
   under the HandPD root, joins them to the 736 images of the manifest and reports whether the file-name number is
   the exam or the patient identifier, and whether any patient has more than one file-name number (which would
   place one person in two groups of a subject-wise split).
2. NewHandPD pen sampling rate. Prints the number of samples per recording by task and the first lines of one
   file, so that the rate can be checked against any time column or the known duration of the tasks.

    python scripts/21_check_ids_and_rate.py --config configs/paths.yaml
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from _common import load_cfg, out

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
args = ap.parse_args()
cfg = load_cfg(args.config)

# ---- 1. HandPD
man = pd.read_csv(out(cfg, "manifest_handpd.csv"))
man["file"] = man["path"].map(os.path.basename).str.lower()
hroot = cfg["datasets"]["handpd"]["root"]
if not os.path.isdir(hroot):
    hroot = os.path.dirname(os.path.dirname(os.path.dirname(man["path"].iloc[0])))
print(f"== HandPD root: {hroot}")
print(f"manifest: {len(man)} images, {man['subject_id'].nunique()} groups by file-name number")
tables = []
for f in glob.glob(os.path.join(hroot, "**", "*.csv"), recursive=True) + \
        glob.glob(os.path.join(hroot, "**", "*.xls*"), recursive=True):
    try:
        t = pd.read_excel(f) if f.lower().endswith(("xls", "xlsx")) else pd.read_csv(f, sep=None, engine="python")
    except Exception as e:  # noqa: BLE001
        print(f"  cannot read {f}: {e}")
        continue
    cols = {c.upper().strip(): c for c in t.columns}
    print(f"  {os.path.relpath(f, hroot)}: {len(t)} rows, columns {list(t.columns)[:12]}")
    if "IMAGE_NAME" in cols and "ID_PATIENT" in cols:
        t = t.rename(columns={cols[k]: k for k in cols})
        tables.append(t)
if not tables:
    print("  No table with IMAGE_NAME and ID_PATIENT was found under the HandPD root.\n"
          "  If the release you downloaded contains such CSV files elsewhere, copy them into the HandPD folder and "
          "run again.")
else:
    t = pd.concat(tables, ignore_index=True)
    t["file"] = t["IMAGE_NAME"].astype(str).map(os.path.basename).str.lower()
    t["file"] = t["file"].where(t["file"].str.contains(r"\.jpe?g$"), t["file"] + ".jpg")
    t = t.drop_duplicates("file")
    j = man.merge(t, on="file", how="left")
    print(f"  joined: {j['ID_PATIENT'].notna().sum()} of {len(man)} images matched")
    if j["ID_PATIENT"].notna().any():
        jj = j[j["ID_PATIENT"].notna()]
        num = jj["file"].str.extract(r"^(\d+)-")[0].astype(int)
        print(f"  unique ID_PATIENT: {jj['ID_PATIENT'].nunique()}; unique ID_EXAM: "
              f"{jj['ID_EXAM'].nunique() if 'ID_EXAM' in jj else 'n/a'}; unique file-name numbers: {num.nunique()}")
        if "ID_EXAM" in jj:
            print(f"  file-name number equals ID_EXAM for {(num == jj['ID_EXAM'].astype(int)).mean():.1%} of images")
        print(f"  file-name number equals ID_PATIENT for {(num == jj['ID_PATIENT'].astype(int)).mean():.1%} of images")
        per_patient = jj.assign(num=num).groupby("ID_PATIENT")["num"].nunique()
        multi = per_patient[per_patient > 1]
        print(f"  patients with more than one file-name number: {len(multi)}")
        if len(multi):
            print(jj.assign(num=num)[jj["ID_PATIENT"].isin(multi.index)]
                  .groupby(["ID_PATIENT", "num"]).size().to_string())
        lab = jj.groupby("ID_PATIENT")["label"].nunique()
        print(f"  patients with conflicting labels: {(lab > 1).sum()}")
        if "AGE" in jj:
            print(f"  AGE available for {jj['AGE'].notna().mean():.1%} of images")
        j.to_csv(out(cfg, "tables", "handpd_id_join.csv"), index=False)
        print(f"  saved {out(cfg, 'tables', 'handpd_id_join.csv')}")

# ---- 2. NewHandPD pen
ms = pd.read_csv(out(cfg, "manifest_newhandpdsig.csv"))
print(f"\n== NewHandPD pen recordings: {len(ms)}")
lens = []
for _, r in ms.iterrows():
    try:
        with open(r["path"], "rb") as fh:
            n = sum(1 for _ in fh)
    except OSError:
        n = np.nan
    lens.append(n)
ms["n_lines"] = lens
print(ms.groupby("task")["n_lines"].describe()[["count", "min", "50%", "max"]].round(0).to_string())
f0 = ms["path"].iloc[0]
print(f"\nfirst lines of {f0}:")
with open(f0, errors="replace") as fh:
    for i, line in enumerate(fh):
        print("   ", line.rstrip()[:160])
        if i >= 5:
            break
print("\nIf the spiral recordings last about 10-30 s, a median of a few thousand lines indicates ~100 Hz and "
      "a few tens of thousands indicates ~1000 Hz.")

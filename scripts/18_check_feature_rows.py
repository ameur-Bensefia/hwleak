"""Step 18: check of the reassigned rows of NewSpiral.csv (Section 3.2, rule iii; supplementary Table S4).

In the release, the 124 patient rows of NewSpiral.csv carry meander file names (mea*-P*.jpg). The curation treats
them as spiral features. This step tests that decision with the controls, whose rows are correctly named:
  1. a classifier learns "spiral vs meander" from the nine released features of the CONTROL rows of NewSpiral.csv
     and NewMeander.csv (participant-grouped 5-fold CV gives its accuracy on controls);
  2. it is applied to the 124 disputed patient rows and to the patient rows of NewMeander.csv.
If the disputed rows are spiral features, they should be classified as spirals and the NewMeander patient rows as
meanders. The step also counts disputed rows whose values are identical to a NewMeander row.
Writes results/tables/feature_row_check.csv.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from _common import load_cfg, out

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
cfg = load_cfg(ap.parse_args().config)
root = cfg["datasets"]["newhandpd"]["root"]
tabs = {}
for f in glob.glob(os.path.join(root, "New*.csv")):
    k = "spiral" if "spiral" in os.path.basename(f).lower() else "meander"
    tabs[k] = pd.read_csv(f)
first = list(tabs["spiral"].columns).index("RMS")
F = list(tabs["spiral"].columns[first:])
for k, t in tabs.items():
    t["group"] = t["IMAGE_NAME"].str.extract(r"-([HPhp])\d+")[0].str.upper()
    t["code"] = t["IMAGE_NAME"].str.extract(r"-([HPhp]\d+)")[0].str.upper()
    t["named_as"] = np.where(t["IMAGE_NAME"].str.lower().str.startswith("mea"), "meander", "spiral")
sp, me = tabs["spiral"], tabs["meander"]
ctrl = pd.concat([sp[sp.group == "H"].assign(y=1), me[me.group == "H"].assign(y=0)], ignore_index=True)
disputed = sp[sp.group == "P"]
me_pat = me[me.group == "P"]
rows = []
for name, clf in (("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))),
                  ("random_forest", RandomForestClassifier(500, random_state=0))):
    cv = cross_val_predict(clf, ctrl[F], ctrl["y"], groups=ctrl["code"], cv=GroupKFold(5))
    clf.fit(ctrl[F], ctrl["y"])
    rows.append(dict(classifier=name, cv_accuracy_controls=float(np.mean(cv == ctrl["y"])),
                     n_disputed=len(disputed),
                     disputed_classified_spiral=float(clf.predict(disputed[F]).mean()),
                     n_meander_patients=len(me_pat),
                     meander_patients_classified_spiral=float(clf.predict(me_pat[F]).mean())))
key = lambda t: t[F].round(8).astype(str).agg("|".join, axis=1)  # noqa: E731
identical = int(key(disputed).isin(set(key(me))).sum())
res = pd.DataFrame(rows)
res["disputed_rows_identical_to_a_meander_row"] = identical
res["disputed_rows_named_as_meander"] = int((disputed.named_as == "meander").sum())
res.to_csv(out(cfg, "tables", "feature_row_check.csv"), index=False)
print(res.round(3).to_string(index=False))

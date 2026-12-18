"""Step 1d: near-duplicate drawings within HandPD and within NewHandPD, between different participants.

Same search as 01b (256-bit difference hash after Otsu binarization and cropping; mutual nearest neighbours within
--max-dist bits and --margin bits closer than the runner-up; confirmed if the raw grey-level correlation is at least
--min-corr), but applied inside one release. Exact copies were already removed by 01_build_manifest.py; this step
looks for rescans or re-exports of the same sheet under another participant code. Report only, nothing is removed.
Writes results/tables/within_near_duplicates.csv.
"""
import argparse

import numpy as np
import pandas as pd
from PIL import Image

from _common import load_cfg, out
from hwleak.deep_free import harmonize_np, read_gray

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
ap.add_argument("--max-dist", type=int, default=12)
ap.add_argument("--margin", type=int, default=6)
ap.add_argument("--min-corr", type=float, default=0.95)
args = ap.parse_args()
cfg = load_cfg(args.config)


def dhash(path, n=16):
    img = harmonize_np(read_gray(path), 128)
    small = np.asarray(Image.fromarray(img).resize((n + 1, n), Image.BILINEAR)).astype(int)
    return (small[:, 1:] > small[:, :-1]).flatten()


def raw(path, n=128):
    return np.asarray(Image.open(path).convert("L").resize((n, n), Image.BILINEAR), dtype=float).ravel()


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


rows = []
for ds in ("handpd", "newhandpd"):
    try:
        man = pd.read_csv(out(cfg, f"manifest_{ds}.csv"))
    except FileNotFoundError:
        continue
    for task in sorted(man.task.unique()):
        m = man[man.task == task].reset_index(drop=True)
        H = np.array([dhash(p) for p in m.path])
        D = (H[:, None, :] != H[None, :, :]).sum(2).astype(float)
        same = m.subject_id.to_numpy()[:, None] == m.subject_id.to_numpy()[None, :]
        D[same] = np.inf                      # compare only drawings of different participants
        nn = D.argmin(1)
        srt = np.sort(D, axis=1)
        for x in range(len(m)):
            y = nn[x]
            if x > y or nn[y] != x or D[x, y] > args.max_dist or srt[x, 1] - srt[x, 0] < args.margin:
                continue
            r = corr(raw(m.path[x]), raw(m.path[y]))
            rows.append(dict(dataset=ds, task=task, sample_a=m.sample_id[x], subject_a=m.subject_id[x],
                             sample_b=m.sample_id[y], subject_b=m.subject_id[y], hamming=int(D[x, y]),
                             pixel_corr=round(r, 4), confirmed=r >= args.min_corr,
                             same_label=int(m.label[x]) == int(m.label[y])))
res = pd.DataFrame(rows, columns=["dataset", "task", "sample_a", "subject_a", "sample_b", "subject_b", "hamming",
                                  "pixel_corr", "confirmed", "same_label"])
res.to_csv(out(cfg, "tables", "within_near_duplicates.csv"), index=False)
for ds, g in res.groupby("dataset"):
    c = g[g.confirmed]
    print(f"{ds}: {len(g)} candidates, {len(c)} confirmed; participant pairs: "
          f"{c.groupby(['subject_a', 'subject_b']).size().to_dict()}")
if res.empty:
    print("no candidate near-duplicate between different participants")

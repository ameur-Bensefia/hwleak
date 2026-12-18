"""Create a synthetic PaHaW-format dataset to test the pipeline end to end (no real data needed).

Each writer has a strong personal style (size, slant, speed, pressure, an idiosyncratic
oscillation); patients add a weak 5 Hz tremor and slower movement. A correct audit must
show: sample-wise accuracy > subject-wise accuracy, nearest neighbours from the same
writer, and a permutation-test null distribution above 0.5.
"""
import argparse
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="synthetic_data")
ap.add_argument("--subjects", type=int, default=40)
ap.add_argument("--reps", type=int, default=8)
ap.add_argument("--disease-effect", type=float, default=0.25, help="tremor strength relative to writer style")
args = ap.parse_args()
rng = np.random.default_rng(0)
root = os.path.join(args.out, "PaHaW_public")
os.makedirs(root, exist_ok=True)
meta = []
for s in range(args.subjects):
    sid = f"{s + 1:05d}"
    pd_flag = s % 2
    style = dict(scale=rng.uniform(0.6, 1.6), slant=rng.uniform(-0.4, 0.4), speed=rng.uniform(0.6, 1.6),
                 press=rng.uniform(300, 900), wob_f=rng.uniform(1.0, 2.5), wob_a=rng.uniform(0.0, 0.08),
                 tilt=rng.uniform(30, 70))
    os.makedirs(os.path.join(root, sid), exist_ok=True)
    for rep in range(args.reps):
        dur = 6.0 / style["speed"] * (1.15 if pd_flag else 1.0) * rng.uniform(0.95, 1.05)
        t = np.arange(0, dur, 0.005)
        th = np.linspace(0, 6 * np.pi, len(t))
        r = style["scale"] * (0.2 + th / (6 * np.pi)) * (1 + style["wob_a"] * np.sin(2 * np.pi * style["wob_f"] * t))
        trem = args.disease_effect * 0.02 * pd_flag * rng.uniform(0.5, 1.5) * np.sin(2 * np.pi * 5 * t)
        x = (r + trem) * np.cos(th) + style["slant"] * (r * np.sin(th)) + rng.normal(0, 0.003, len(t))
        y = (r + trem) * np.sin(th) + rng.normal(0, 0.003, len(t))
        pen = np.ones(len(t))
        pen[(t > dur * 0.5) & (t < dur * 0.5 + 0.15)] = 0
        p = pen * (style["press"] + 60 * np.sin(2 * np.pi * 0.7 * t) + rng.normal(0, 15, len(t)))
        az = np.full(len(t), 900.0) + rng.normal(0, 5, len(t))
        al = np.full(len(t), style["tilt"] * 10) + rng.normal(0, 5, len(t))
        arr = np.stack([x * 1e4 + 5e4, y * 1e4 + 5e4, t * 1000, pen, az, al, p], 1)
        with open(os.path.join(root, sid, f"{sid}__1_{rep + 1}.svc"), "w") as fh:
            fh.write(f"{len(arr)}\n")
            for row in arr[:, [1, 0, 2, 3, 4, 5, 6]]:  # PaHaW order: Y, X, t, ...
                fh.write(" ".join(f"{v:.0f}" for v in row) + "\n")
    meta.append(dict(ID=int(sid), Disease="PD" if pd_flag else "H", Sex="M", Age=60))
pd.DataFrame(meta).to_excel(os.path.join(args.out, "corpus_PaHaW.xlsx"), index=False)  # found recursively
with open(os.path.join(args.out, "paths.yaml"), "w") as fh:
    fh.write(f"output_dir: {args.out}/results\ndatasets:\n  pahaw:\n    root: {args.out}\n")
print("synthetic dataset written to", args.out)

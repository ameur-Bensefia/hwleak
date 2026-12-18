"""Step 15: sensitivity and validation of the HandPD / NewHandPD duplicate search (supplementary Table S2, Fig. S1).

Hashes every drawing once, then evaluates a grid of thresholds:
    Hamming distance (bits/256), margin to the runner-up, pixel correlation, minimum confirmed drawings per person.
For each setting it reports confirmed drawings, shared persons, and two indicators of false positives:
the fraction of confirmed pairs with the same clinic number and the fraction with the same diagnosis.
Negative control: the same search between HandPD spirals and NewHandPD meanders, which cannot be identical.
Also saves a figure with confirmed pairs and rejected near-threshold candidates side by side.
"""
import argparse
import itertools

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

from _common import load_cfg, need, out
from hwleak.deep_free import harmonize_np, read_gray

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
cfg = load_cfg(ap.parse_args().config)
A = pd.read_csv(need(out(cfg, "manifest_handpd.csv")))
B = pd.read_csv(need(out(cfg, "manifest_newhandpd.csv")))


def dhash(path, n=16):
    img = harmonize_np(read_gray(path), 128)
    small = np.asarray(Image.fromarray(img).resize((n + 1, n), Image.BILINEAR)).astype(int)
    return (small[:, 1:] > small[:, :-1]).flatten()


def raw(path, n=128):
    return np.asarray(Image.open(path).convert("L").resize((n, n), Image.BILINEAR), dtype=float).ravel()


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


H = {r.sample_id: dhash(r.path) for r in pd.concat([A, B]).itertuples()}
RAW = {}


def rawc(row):
    if row.sample_id not in RAW:
        RAW[row.sample_id] = raw(row.path)
    return RAW[row.sample_id]


def candidates(a, b, max_dist, margin):
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    Ha, Hb = np.array([H[x] for x in a.sample_id]), np.array([H[x] for x in b.sample_id])
    D = (Ha[:, None, :] != Hb[None, :, :]).sum(2)
    nab, nba, srt = D.argmin(1), D.argmin(0), np.sort(D, axis=1)
    out_ = []
    for x in range(len(a)):
        y = nab[x]
        if nba[y] == x and D[x, y] <= max_dist and (srt[x, 1] - srt[x, 0] if D.shape[1] > 1 else 99) >= margin:
            out_.append((a.iloc[x], b.iloc[y], int(D[x, y])))
    return out_


grid, examples = [], None
pairs_by_task = {}
for md, mg in itertools.product((8, 12, 16), (4, 6, 8)):
    cand = []
    for task in ("spiral", "meander"):
        cand += candidates(A[A.task == task], B[B.task == task], md, mg)
    scored = [(ra, rb, h, corr(rawc(ra), rawc(rb))) for ra, rb, h in cand]
    neg = candidates(A[A.task == "spiral"], B[B.task == "meander"], md, mg)
    neg_conf = sum(corr(rawc(ra), rawc(rb)) >= 0.90 for ra, rb, _ in neg)
    for mc, mind in itertools.product((0.90, 0.95, 0.98), (2, 3, 4)):
        conf = [(ra, rb, h, r) for ra, rb, h, r in scored if r >= mc]
        cnt = pd.Series([(ra.subject_id, rb.subject_id) for ra, rb, _, _ in conf]).value_counts() if conf else pd.Series(dtype=int)
        keep = cnt[cnt >= mind].index
        persons = len({b for _, b in keep})  # distinct NewHandPD participants
        persons_a = len({a for a, _ in keep})  # distinct HandPD participants
        same_id = np.mean([float(ra.clinic_id) == float(rb.clinic_id) for ra, rb, _, _ in conf]) if conf else np.nan
        same_dx = np.mean([ra.label == rb.label for ra, rb, _, _ in conf]) if conf else np.nan
        grid.append(dict(max_dist=md, margin=mg, min_corr=mc, min_drawings=mind, candidates=len(cand),
                         confirmed_drawings=len(conf), shared_persons=persons, shared_handpd=persons_a, subject_pairs=len(keep), same_clinic_id=same_id,
                         same_diagnosis=same_dx, negative_control_confirmed=int(neg_conf)))
    if md == 12 and mg == 6:
        examples = scored
g = pd.DataFrame(grid)
g.to_csv(out(cfg, "tables", "duplicate_sensitivity.csv"), index=False)
pd.set_option("display.width", 200)
print(g.round(3).to_string(index=False))

# figure: 4 confirmed pairs (lowest correlations among confirmed) and up to 2 rejected candidates
if examples:
    ex = sorted(examples, key=lambda t: t[3])
    conf = [e for e in ex if e[3] >= 0.95][:4]
    rej = [e for e in ex if e[3] < 0.95][-2:]
    rows = conf + rej
    fig, axs = plt.subplots(len(rows), 2, figsize=(3.4, 1.6 * len(rows)))
    axs = np.atleast_2d(axs)
    for i, (ra, rb, h, r) in enumerate(rows):
        for j, rr in enumerate((ra, rb)):
            axs[i, j].imshow(read_gray(rr.path), cmap="gray")
            axs[i, j].axis("off")
            axs[i, j].set_title(f"{rr.dataset} {rr.sample_id.split('/')[-1]}", fontsize=5)
        axs[i, 0].text(-0.08, 0.5, f"{'confirmed' if r >= 0.95 else 'rejected'}\nHamming {h}\nr = {r:.3f}",
                       transform=axs[i, 0].transAxes, ha="right", va="center", fontsize=5)
    fig.tight_layout()
    fig.savefig(out(cfg, "figures", "duplicate_examples.png"), dpi=250)
    print("saved figures/duplicate_examples.png")

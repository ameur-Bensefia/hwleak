"""Step 1b: participants present in both HandPD and NewHandPD (Section 3.3).

(1) Clinic numbers: HandPD file numbers vs NewHandPD ID_PATIENT, with label agreement.
(2) Image evidence: 256-bit difference hash of every drawing after Otsu binarization and cropping; mutual nearest
    neighbours within --max-dist bits and at least --margin bits closer than the runner-up are candidates, confirmed
    when the raw grey-level correlation is at least --min-corr (the same scan in both releases).
Participants confirmed by (2) are written to overlap_subjects_handpd_newhandpd.csv and excluded from
cross-dataset tests by script 06.
"""
import argparse

import numpy as np
import pandas as pd

from _common import load_cfg, need, out
from PIL import Image

from hwleak.deep_free import harmonize_np, read_gray

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
ap.add_argument("--max-dist", type=int, default=12, help="Hamming distance threshold out of 256 bits")
ap.add_argument("--margin", type=int, default=6, help="required gap to the second-nearest drawing (bits)")
ap.add_argument("--min-corr", type=float, default=0.95, help="pixel correlation needed to confirm a duplicate")
ap.add_argument("--skip-images", action="store_true")
args = ap.parse_args()
cfg = load_cfg(args.config)
A = pd.read_csv(need(out(cfg, "manifest_handpd.csv")))
B = pd.read_csv(need(out(cfg, "manifest_newhandpd.csv")))

ida = A.groupby("clinic_id")["label"].first()
idb = B.dropna(subset=["clinic_id"]).groupby("clinic_id")["label"].first()
common = sorted(set(ida.index) & set(idb.index.astype(int)))
agree = np.mean([ida[i] == idb[float(i)] if float(i) in idb.index else ida[i] == idb[i] for i in common]) if common else np.nan
print(f"(1) clinic IDs in both releases: {len(common)}; label agreement {agree:.2f}")
pd.DataFrame({"clinic_id": common}).to_csv(out(cfg, "overlap_clinic_ids.csv"), index=False)

if not args.skip_images:
    def dhash(path, n=16):
        img = harmonize_np(read_gray(path), 128)
        small = np.asarray(Image.fromarray(img).resize((n + 1, n), Image.BILINEAR)).astype(int)
        return (small[:, 1:] > small[:, :-1]).flatten()

    def raw(path, n=128):
        return np.asarray(Image.open(path).convert("L").resize((n, n), Image.BILINEAR), dtype=float).ravel()

    def corr(a, b):
        a, b = a - a.mean(), b - b.mean()
        return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

    pairs = []
    for task in ("spiral", "meander"):
        a, b = A[A.task == task].reset_index(drop=True), B[B.task == task].reset_index(drop=True)
        Ha = np.array([dhash(p) for p in a.path])
        Hb = np.array([dhash(p) for p in b.path])
        D = (Ha[:, None, :] != Hb[None, :, :]).sum(2)
        nn_ab, nn_ba = D.argmin(1), D.argmin(0)
        srt = np.sort(D, axis=1)
        n_cand = 0
        for x in range(len(a)):
            y = nn_ab[x]
            # candidate duplicate: mutual nearest neighbours, close, and clearly closer than the runner-up
            if nn_ba[y] != x or D[x, y] > args.max_dist or srt[x, 1] - srt[x, 0] < args.margin:
                continue
            n_cand += 1
            r = corr(raw(a.path[x]), raw(b.path[y]))
            pairs.append(dict(task=task, sample_a=a.sample_id[x], subject_a=a.subject_id[x], clinic_a=a.clinic_id[x],
                              sample_b=b.sample_id[y], subject_b=b.subject_id[y], clinic_b=b.clinic_id[y],
                              hamming=int(D[x, y]), pixel_corr=round(r, 4), confirmed=r >= args.min_corr))
        print(f"{task}: {n_cand} candidate duplicates (mutual nearest, <= {args.max_dist}/256 bits, margin >= {args.margin})")
    res = pd.DataFrame(pairs)
    res.to_csv(out(cfg, "overlap_images_pairs.csv"), index=False)
    conf = res[res.confirmed] if len(res) else res
    print(f"(2) drawings confirmed identical at pixel level (corr >= {args.min_corr}): {len(conf)}")
    if len(conf):
        same_id = (conf.clinic_a.astype(float) == conf.clinic_b.astype(float)).mean()
        print(f"    of which with the same clinic ID in both releases: {same_id:.0%}")
        subj = conf.groupby(["subject_a", "subject_b"]).size().reset_index(name="identical_drawings")
        subj = subj[subj.identical_drawings >= 2].sort_values("identical_drawings", ascending=False)
        subj.to_csv(out(cfg, "overlap_subjects_handpd_newhandpd.csv"), index=False)
        print(f"    subject pairs with >= 2 identical drawings: {len(subj)}; distinct HandPD participants: "
              f"{subj.subject_a.nunique()}, distinct NewHandPD participants: {subj.subject_b.nunique()}")
        print(subj.head(20).to_string(index=False))

"""Step 20: statistics computed from the saved predictions only.

Outputs in <output_dir>/tables/:
  stats_wilcoxon.json             one-sided Wilcoxon over the 13 diagnostic pipeline-dataset pairs (identity-only
                                  networks and controls excluded)
  stats_paired_vs_erm.csv         every adversarial variant and sensitivity setting minus ERM: participant-level
                                  balanced accuracy, paired participant bootstrap, 95% CI, two-sided bootstrap p,
                                  Holm correction within dataset (Table 8, supplementary Table S7)
  stats_identity_controls.csv     identity-only network vs disease-trained ResNet-50 vs frozen ImageNet vs random
                                  ResNet-50 (same downstream classifier), with paired differences (Section 5.3)
  stats_matched_pairs.csv         age-matched pairs: fraction of pairs in which the patient receives the higher score,
                                  the same fraction for age itself, and the count among pairs in which the patient is
                                  not older than the control with a one-sided sign test (Table 6)
  stats_age_lr_holm.csv           per model: range of the LR statistic over seeds, largest p over seeds, Holm-adjusted
  stats_cross_dataset.csv         transfer: balanced accuracy, sensitivity and specificity with participant-bootstrap
                                  95% intervals (Table 9)
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

from _common import load_cfg, out

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
ap.add_argument("--n-boot", type=int, default=2000)
args = ap.parse_args()
cfg = load_cfg(args.config)
BASE = ("handpd", "newhandpd", "newhandpdsig", "pahaw", "pahawpart")


def read(sub):
    fs = glob.glob(os.path.join(cfg["output_dir"], "predictions", sub, "*.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def subj_matrix(pred):
    """participants x seeds matrix of participant-level mean probability, and labels."""
    s = pred.groupby(["subject_id", "seed"])["prob"].mean().unstack("seed")
    y = pred.groupby("subject_id")["y_true"].first().loc[s.index]
    return s, y


def bacc_w(P, y, w):
    """seed-mean balanced accuracy with participant weights w (bootstrap multiplicities). P: n x seeds."""
    yh = (P >= 0.5).astype(float)
    pos, neg = w * (y == 1), w * (y == 0)
    sens = (pos[:, None] * yh).sum(0) / max(pos.sum(), 1e-12)
    spec = (neg[:, None] * (1 - yh)).sum(0) / max(neg.sum(), 1e-12)
    return float(np.nanmean(0.5 * (sens + spec)))


def paired(pa, pb, n_boot, seed=0):
    """Delta = BAcc(a) - BAcc(b) on common participants, paired bootstrap."""
    A, y = subj_matrix(pa)
    B, _ = subj_matrix(pb)
    common = A.index.intersection(B.index)
    A, B, y = A.loc[common].to_numpy(), B.loc[common].to_numpy(), y.loc[common].to_numpy()
    n = len(y)
    one = np.ones(n)
    a0, b0 = bacc_w(A, y, one), bacc_w(B, y, one)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        if (w * y).sum() == 0 or (w * (1 - y)).sum() == 0:
            continue
        d.append(bacc_w(A, y, w) - bacc_w(B, y, w))
    d = np.array(d)
    p = float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
    return dict(bacc_a=a0, bacc_b=b0, delta=a0 - b0, lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                p_boot=p, n_participants=n, seeds_a=A.shape[1], seeds_b=B.shape[1])


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj



audit, wade, ctrl, cross = read("audit"), read("wade"), read("controls"), read("cross")

# 1. Wilcoxon over diagnostic pairs only
res_w = {}
for level in ("sample", "subject"):
    f = out(cfg, "tables", f"table4_gap_{level}level.csv")
    if not os.path.exists(f):
        continue
    t = pd.read_csv(f)
    t = t[t.dataset.isin(BASE[:4]) & ~t.pipeline.str.contains("identity_only")]
    st, p = wilcoxon(t["sample"], t["subject"], alternative="greater")
    res_w[level] = dict(n_pairs=len(t), positive=int((t["delta"] > 0).sum()), statistic=float(st), p_value=float(p))
json.dump(res_w, open(out(cfg, "tables", "stats_wilcoxon.json"), "w"), indent=1)
print("Wilcoxon (diagnostic pairs):", res_w)

# 2. adversarial variants and sensitivity grid vs ERM
rows = []
if len(wade):
    for ds, g in wade.groupby("dataset"):
        if ds not in BASE:
            continue
        for bb in sorted({re.match(r"(P\d)_", p).group(1) for p in g.pipeline.unique()}):
            erm = g[g.pipeline == f"{bb}_erm"]
            if erm.empty:
                continue
            for pl in sorted(set(g.pipeline) - {f"{bb}_erm"}):
                if not pl.startswith(bb + "_"):
                    continue
                r = paired(g[g.pipeline == pl], erm, args.n_boot)
                rows.append(dict(dataset=ds, variant=pl, **r))
pv = pd.DataFrame(rows)
if len(pv):
    pv["p_holm_within_dataset"] = pv.groupby("dataset")["p_boot"].transform(lambda s: holm(s.to_numpy()))
    pv.to_csv(out(cfg, "tables", "stats_paired_vs_erm.csv"), index=False)
    print("\n== variants minus ERM\n", pv.round(3).to_string(index=False))

# 3. identity-only network vs controls
rows = []
for ds in ("newhandpd", "handpd"):
    cand = {"identity_only": audit[(audit.dataset == ds) & (audit.pipeline == "P4_identity_only") & (audit.protocol == "subject")],
            "disease_trained": audit[(audit.dataset == ds) & (audit.pipeline == "P4") & (audit.protocol == "subject")]}
    if len(ctrl):
        for w in ("imagenet", "random"):
            cand[f"frozen_{w}"] = ctrl[(ctrl.dataset == ds) & (ctrl.pipeline == f"P4_frozen_{w}") & (ctrl.protocol == "subject")]
    cand = {k: v for k, v in cand.items() if len(v)}
    if "identity_only" not in cand:
        continue
    for k, v in cand.items():
        if k == "identity_only":
            continue
        r = paired(cand["identity_only"], v, args.n_boot)
        rows.append(dict(dataset=ds, comparison=f"identity_only - {k}", **r))
ic = pd.DataFrame(rows)
if len(ic):
    ic.to_csv(out(cfg, "tables", "stats_identity_controls.csv"), index=False)
    print("\n== identity-only vs controls\n", ic.round(3).to_string(index=False))

# 4. age-matched pair concordance; an age-only score has the concordance of the age ordering of the pairs
rows = []
allp = pd.concat([d for d in (audit, wade, ctrl) if len(d)], ignore_index=True)
for ds in ("newhandpd", "newhandpdsig", "pahaw", "pahawpart"):
    pf = out(cfg, "tables", f"age_matched_pairs_{ds}.csv")
    if not os.path.exists(pf) or allp.empty:
        continue
    pairs = pd.read_csv(pf)
    sub = allp[(allp.dataset == ds) & (allp.protocol == "subject")]
    for pl, g in sub.groupby("pipeline"):
        S = g.groupby("subject_id")["prob"].mean()          # mean over samples and seeds
        ok = pairs.patient.isin(S.index) & pairs.control.isin(S.index)
        pp = pairs[ok]
        if len(pp) < 5:
            continue
        d = S.loc[pp.patient].to_numpy() - S.loc[pp.control].to_numpy()
        c = np.where(d > 0, 1.0, np.where(d < 0, 0.0, 0.5))
        rng = np.random.default_rng(0)
        bs = [c[rng.integers(0, len(c), len(c))].mean() for _ in range(args.n_boot)]
        k, n = int((d > 0).sum()), int((d != 0).sum())
        da = (pp.age_patient - pp.age_control).to_numpy()
        age_conc = float(np.where(da > 0, 1.0, np.where(da < 0, 0.0, 0.5)).mean())
        no = da <= 0                                       # pairs in which age cannot favour the patient
        k0, n0 = int((d[no] > 0).sum()), int(no.sum())
        rows.append(dict(dataset=ds, pipeline=pl, pairs=len(pp), concordance=float(c.mean()),
                         lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                         patient_higher=k, untied=n, p_sign=float(binomtest(k, n, 0.5).pvalue) if n else np.nan,
                         age_only_concordance=age_conc, pairs_patient_not_older=n0, patient_higher_not_older=k0,
                         p_sign_not_older=float(binomtest(k0, n0, 0.5, alternative="greater").pvalue) if n0 else np.nan))
mp = pd.DataFrame(rows)
if len(mp):
    mp.to_csv(out(cfg, "tables", "stats_matched_pairs.csv"), index=False)
    print("\n== age-matched pair concordance\n", mp.round(3).to_string(index=False))

# 5. likelihood-ratio test: largest p over seeds, Holm across models
f = out(cfg, "tables", "age_adjusted_per_seed.csv")
if os.path.exists(f):
    a = pd.read_csv(f)
    a = a[a.dataset.isin(BASE)]
    h = a.groupby(["dataset", "pipeline"]).agg(seeds=("seed", "nunique"), lr_min=("lr_stat", "min"),
                                                lr_max=("lr_stat", "max"), p_max=("p_value", "max"),
                                                p_min=("p_value", "min")).reset_index()
    h["p_max_holm"] = holm(h["p_max"].to_numpy())
    h["n_models_holm"] = len(h)
    h.to_csv(out(cfg, "tables", "stats_age_lr_holm.csv"), index=False)
    print("\n== age-adjusted LR (largest p over seeds, Holm)\n", h.round(5).to_string(index=False))

# 6. cross-dataset transfer with sensitivity and specificity
rows = []
if len(cross):
    for (pr, pl), g in cross.groupby(["protocol", "pipeline"]):
        P, y = subj_matrix(g)
        yv = y.to_numpy()
        Pm = P.to_numpy()
        yh = (Pm >= 0.5)
        sens = yh[yv == 1].mean(0)
        spec = (~yh[yv == 0]).mean(0)
        npos, nneg = int((yv == 1).sum()), int((yv == 0).sum())
        s_m, c_m = float(np.mean(sens)), float(np.mean(spec))
        # participant bootstrap of the seed-averaged rates (same resample for all seeds)
        rng = np.random.default_rng(0)
        bs_s, bs_c = [], []
        for _ in range(args.n_boot):
            w = np.bincount(rng.integers(0, len(yv), len(yv)), minlength=len(yv)).astype(float)
            wp, wn = w * (yv == 1), w * (yv == 0)
            bs_s.append(float(np.mean((wp[:, None] * yh).sum(0) / max(wp.sum(), 1e-12))))
            bs_c.append(float(np.mean((wn[:, None] * ~yh).sum(0) / max(wn.sum(), 1e-12))))
        slo, shi = np.percentile(bs_s, [2.5, 97.5])
        clo, chi = np.percentile(bs_c, [2.5, 97.5])
        rows.append(dict(direction=pr, pipeline=pl, seeds=P.shape[1], n_pd=npos, n_ctrl=nneg,
                         bacc=float(np.mean(0.5 * (sens + spec))), sens=s_m, sens_lo=slo, sens_hi=shi,
                         spec=c_m, spec_lo=clo, spec_hi=chi))
cd = pd.DataFrame(rows)
if len(cd):
    cd.to_csv(out(cfg, "tables", "stats_cross_dataset.csv"), index=False)
    print("\n== cross-dataset\n", cd.round(3).to_string(index=False))

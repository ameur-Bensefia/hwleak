"""Metrics on out-of-fold predictions.

Prediction files share one schema:
    dataset, pipeline, protocol, seed, fold, sample_id, subject_id, task, y_true, prob
Confidence intervals resample SUBJECTS (not samples), because samples of one
subject are not independent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def basic(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    yh = (p >= thr).astype(int)
    tp, tn = np.sum((yh == 1) & (y == 1)), np.sum((yh == 0) & (y == 0))
    fp, fn = np.sum((yh == 1) & (y == 0)), np.sum((yh == 0) & (y == 1))
    return dict(bacc=balanced_accuracy_score(y, yh) if len(np.unique(y)) > 1 else np.nan,
                auc=roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
                sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1), acc=(tp + tn) / max(len(y), 1))


def subject_level(pred: pd.DataFrame) -> pd.DataFrame:
    """Average sample probabilities per subject (one decision per person)."""
    return pred.groupby("subject_id").agg(y_true=("y_true", "first"), prob=("prob", "mean")).reset_index()


def bootstrap_ci(pred: pd.DataFrame, level: str = "sample", metric: str = "bacc", n_boot: int = 2000,
                 seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    df = subject_level(pred) if level == "subject" else pred
    subjects = pred["subject_id"].unique()
    by_subj = {s: g.index.to_numpy() for s, g in df.groupby("subject_id")}
    point = basic(df["y_true"].to_numpy(), df["prob"].to_numpy())[metric]
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(subjects, len(subjects), replace=True)
        idx = np.concatenate([by_subj[s] for s in pick])
        sub = df.loc[idx]
        if sub["y_true"].nunique() < 2:
            continue
        vals.append(basic(sub["y_true"].to_numpy(), sub["prob"].to_numpy())[metric])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def _seed_mean_bacc(groups, level):
    vals = []
    for g in groups:
        d = subject_level(g) if level == "subject" else g
        if d["y_true"].nunique() > 1:
            vals.append(basic(d["y_true"].to_numpy(), d["prob"].to_numpy())["bacc"])
    return float(np.mean(vals)) if vals else np.nan


def summarize_runs(pred: pd.DataFrame, level: str = "sample", n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """One row per (dataset, pipeline, protocol).

    Point estimate: balanced accuracy averaged over seeds. 95% CI: subjects are resampled with replacement
    (the same resample for every seed) and the seed-averaged balanced accuracy is recomputed, so the
    interval refers to exactly the same quantity as the point estimate.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for (ds, pl, pr), g in pred.groupby(["dataset", "pipeline", "protocol"]):
        seeds = sorted(g["seed"].unique())
        per_seed = [g[g["seed"] == s].reset_index(drop=True) for s in seeds]
        m = []
        for d in per_seed:
            d2 = subject_level(d) if level == "subject" else d
            m.append(basic(d2["y_true"].to_numpy(), d2["prob"].to_numpy()))
        m = pd.DataFrame(m).mean()
        subjects = g["subject_id"].unique()
        idx = [{s: d.index[d["subject_id"] == s].to_numpy() for s in subjects} for d in per_seed]
        boots = []
        for _ in range(n_boot):
            pick = rng.choice(subjects, len(subjects), replace=True)
            groups = []
            for d, ix in zip(per_seed, idx):
                rows_ = np.concatenate([ix[s] for s in pick])
                sub = d.loc[rows_].copy()
                # keep resampled copies of a subject distinct for subject-level aggregation
                rep = np.concatenate([np.full(len(ix[s]), k) for k, s in enumerate(pick)])
                sub["subject_id"] = sub["subject_id"].astype(str) + "#" + rep.astype(str)
                groups.append(sub)
            boots.append(_seed_mean_bacc(groups, level))
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        rows.append(dict(dataset=ds, pipeline=pl, protocol=pr, level=level, n_seeds=len(seeds),
                         bacc=m["bacc"], bacc_lo=lo, bacc_hi=hi, auc=m["auc"], sens=m["sens"], spec=m["spec"]))
    return pd.DataFrame(rows)


def leakage_gap(summary: pd.DataFrame, a: str = "sample", b: str = "subject") -> pd.DataFrame:
    """Delta = BAcc(protocol a) - BAcc(protocol b) per (dataset, pipeline), plus a Wilcoxon test over pairs."""
    piv = summary.pivot_table(index=["dataset", "pipeline"], columns="protocol", values="bacc")
    piv = piv.dropna(subset=[a, b])
    piv["delta"] = piv[a] - piv[b]
    if len(piv) >= 6:
        stat, p = wilcoxon(piv[a], piv[b], alternative="greater")
        piv.attrs["wilcoxon"] = dict(statistic=float(stat), p_value=float(p), n_pairs=len(piv))
    return piv.reset_index()


def delta_ci(pred: pd.DataFrame, level: str, a: str = "sample", b: str = "subject", n_boot: int = 1000,
             seed: int = 0) -> pd.DataFrame:
    """Paired bootstrap CI of Delta = BAcc(a) - BAcc(b): one subject resample is applied to both protocols."""
    rng = np.random.default_rng(seed)
    rows = []
    for (ds, pl), g in pred.groupby(["dataset", "pipeline"]):
        if not {a, b} <= set(g["protocol"]):
            continue
        sets = {pr: [g[(g.protocol == pr) & (g.seed == s)].reset_index(drop=True) for s in sorted(g[g.protocol == pr].seed.unique())]
                for pr in (a, b)}
        subjects = g["subject_id"].unique()
        idx = {pr: [{s: d.index[d["subject_id"] == s].to_numpy() for s in subjects} for d in sets[pr]] for pr in sets}
        vals = []
        for _ in range(n_boot):
            pick = rng.choice(subjects, len(subjects), replace=True)
            est = {}
            for pr in (a, b):
                groups = []
                for d, ix in zip(sets[pr], idx[pr]):
                    r = np.concatenate([ix[s] for s in pick])
                    sub = d.loc[r].copy()
                    rep = np.concatenate([np.full(len(ix[s]), k) for k, s in enumerate(pick)])
                    sub["subject_id"] = sub["subject_id"].astype(str) + "#" + rep.astype(str)
                    groups.append(sub)
                est[pr] = _seed_mean_bacc(groups, level)
            vals.append(est[a] - est[b])
        lo, hi = np.nanpercentile(vals, [2.5, 97.5])
        rows.append(dict(dataset=ds, pipeline=pl, level=level, delta_lo=lo, delta_hi=hi))
    return pd.DataFrame(rows)

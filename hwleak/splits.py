"""Frozen evaluation splits shared by every pipeline.

Protocols
  sample   : StratifiedKFold over samples (what much of the literature does)
  subject  : StratifiedGroupKFold over subjects (every test subject is unseen)

The fold assignment is stored as one column per (protocol, seed) so that every
method is evaluated on exactly the same partitions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


def make_splits(man: pd.DataFrame, n_folds: int = 5, seeds=(0, 1, 2, 3, 4), groups=None) -> pd.DataFrame:
    out = man[["sample_id", "subject_id", "label"]].copy().reset_index(drop=True)
    y = out["label"].to_numpy()
    g = out["subject_id"].to_numpy() if groups is None else np.asarray(groups)
    for seed in seeds:
        col = np.full(len(out), -1)
        for k, (_, te) in enumerate(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(out, y)):
            col[te] = k
        out[f"sample_s{seed}"] = col
        col = np.full(len(out), -1)
        for k, (_, te) in enumerate(StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(out, y, g)):
            col[te] = k
        out[f"subject_s{seed}"] = col
    check_splits(out)
    return out


def check_splits(sp: pd.DataFrame) -> None:
    """Raise if a subject appears in more than one subject-wise fold."""
    for col in [c for c in sp.columns if c.startswith("subject_s")]:
        n = sp.groupby("subject_id")[col].nunique()
        assert (n == 1).all(), f"{col}: subjects spread over folds"


def fold_indices(sp: pd.DataFrame, col: str, k: int):
    te = np.where(sp[col].to_numpy() == k)[0]
    tr = np.where(sp[col].to_numpy() != k)[0]
    return tr, te


def inner_split(sub: pd.DataFrame, protocol: str, seed: int, frac: float = 0.2):
    """Validation split inside a training fold, mirroring the outer protocol.

    For the subject protocol, validation subjects are unseen during training, so
    model selection itself cannot exploit identity.
    """
    rng = np.random.default_rng(seed)
    if protocol == "sample":
        idx = rng.permutation(len(sub))
        n = int(round(frac * len(sub)))
        return idx[n:], idx[:n]
    subs = sub.groupby("subject_id")["label"].first()
    val = []
    for lab in (0, 1):
        s = subs[subs == lab].index.to_numpy()
        rng.shuffle(s)
        val += list(s[: max(1, int(round(frac * len(s))))])
    m = sub["subject_id"].isin(val).to_numpy()
    return np.where(~m)[0], np.where(m)[0]


def probe_holdout(sub: pd.DataFrame, seed: int, per_subject: int = 1) -> np.ndarray:
    """Boolean mask of samples withheld from disease training for the writer probe.

    One sample per (subject, task) is held back where the subject has >= 2 samples of that task.
    """
    rng = np.random.default_rng(1000 + seed)
    sub = sub.reset_index(drop=True)
    mask = np.zeros(len(sub), bool)
    for _, grp in sub.groupby(["subject_id", "task"]):
        if len(grp) >= 2:
            mask[rng.choice(grp.index.to_numpy(), per_subject, replace=False)] = True
    if not mask.any():
        # one sample per task (e.g. PaHaW): withhold one sample per subject, any task
        for _, grp in sub.groupby("subject_id"):
            if len(grp) >= 2:
                mask[rng.choice(grp.index.to_numpy(), per_subject, replace=False)] = True
    return mask


def matched_holdout(rows_tr: pd.DataFrame, man: pd.DataFrame, protocol: str, seed: int) -> np.ndarray:
    """Samples withheld from disease training, with the same training-set size under both protocols.

    Subject-wise: probe_holdout (one sample per training participant and task). Sample-wise: probe_holdout on the
    training rows, then samples are added to or released from the held-out set at random until the held-out
    fraction equals the subject-wise fraction, probe_holdout(man).mean(), so both protocols train on the same
    number of samples.
    """
    mask = probe_holdout(rows_tr, seed)
    if protocol == "subject":
        return mask
    target = int(round(probe_holdout(man.reset_index(drop=True), seed).mean() * len(rows_tr)))
    rng = np.random.default_rng(2000 + seed)
    held, free = np.where(mask)[0], np.where(~mask)[0]
    if len(held) > target:
        mask[rng.choice(held, len(held) - target, replace=False)] = False
    elif len(held) < target:
        mask[rng.choice(free, target - len(held), replace=False)] = True
    return mask

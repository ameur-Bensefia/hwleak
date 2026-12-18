"""Probes for writer identity in a representation (features or frozen embeddings).

All probes take a matrix Z (n_samples x d) plus the manifest rows aligned with it.

writer_probe          linear classifier predicts the writer of withheld samples (top-1 vs chance)
verification_eer      same-writer vs different-writer decision on UNSEEN subjects (cosine similarity)
nn_same_subject_rate  under a sample-wise split, how often the nearest training sample is the same person
permutation_test      Chaibub Neto et al.: fit subject-level random labels under a sample-wise split;
                      accuracy far above 0.5 on random labels can only come from recognizing subjects
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def _l2(Z: np.ndarray) -> np.ndarray:
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)


def writer_probe(Z_fit: np.ndarray, s_fit: np.ndarray, Z_held: np.ndarray, s_held: np.ndarray) -> dict:
    sc = StandardScaler().fit(Z_fit)
    clf = LogisticRegression(max_iter=3000, C=1.0).fit(sc.transform(Z_fit), s_fit)
    acc = float(np.mean(clf.predict(sc.transform(Z_held)) == s_held))
    return dict(writer_top1=acc, chance=1.0 / len(np.unique(s_fit)), n_writers=int(len(np.unique(s_fit))))


def verification_eer(Z: np.ndarray, subjects: np.ndarray, max_pairs: int = 200_000, seed: int = 0) -> dict:
    """Equal error rate of 'same writer?' from cosine similarity, on subjects never seen in training."""
    rng = np.random.default_rng(seed)
    Zn = _l2(Z)
    n = len(Z)
    i, j = np.triu_indices(n, 1)
    if len(i) > max_pairs:
        keep = rng.choice(len(i), max_pairs, replace=False)
        i, j = i[keep], j[keep]
    sim = np.sum(Zn[i] * Zn[j], axis=1)
    same = (subjects[i] == subjects[j]).astype(int)
    if same.sum() == 0:
        return dict(eer=np.nan)
    fpr, tpr, _ = roc_curve(same, sim)
    fnr = 1 - tpr
    k = np.nanargmin(np.abs(fnr - fpr))
    return dict(eer=float((fpr[k] + fnr[k]) / 2), n_pairs=int(len(i)), n_same=int(same.sum()))


def nn_same_subject_rate(Z: np.ndarray, meta: pd.DataFrame, sample_fold: np.ndarray) -> dict:
    """Fraction of test samples whose nearest training neighbour belongs to the same subject (sample-wise split)."""
    Zs = StandardScaler().fit_transform(Z)
    rates, label_agree = [], []
    subj, lab = meta["subject_id"].to_numpy(), meta["label"].to_numpy()
    for k in np.unique(sample_fold):
        tr, te = np.where(sample_fold != k)[0], np.where(sample_fold == k)[0]
        nn = NearestNeighbors(n_neighbors=1).fit(Zs[tr])
        idx = tr[nn.kneighbors(Zs[te], return_distance=False)[:, 0]]
        rates.append(np.mean(subj[idx] == subj[te]))
        label_agree.append(np.mean(lab[idx] == lab[te]))
    return dict(nn_same_subject=float(np.mean(rates)), nn_label_accuracy=float(np.mean(label_agree)),
                chance_same_subject=float(np.sum((meta.groupby("subject_id").size() / len(meta)) ** 2)))


def _cv_bacc(Z: np.ndarray, y: np.ndarray, folds: np.ndarray) -> float:
    pred = np.zeros_like(y)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        sc = StandardScaler().fit(Z[tr])
        clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(sc.transform(Z[tr]), y[tr])
        pred[te] = clf.predict(sc.transform(Z[te]))
    return balanced_accuracy_score(y, pred)


def permutation_test(Z: np.ndarray, meta: pd.DataFrame, n_perm: int = 200, n_folds: int = 5, seed: int = 0) -> dict:
    """Subject-level label permutation under a SAMPLE-wise split (Chaibub Neto et al., arXiv:1712.03120).

    Each permutation assigns random disease labels to subjects (constant within subject).
    If the representation lets a classifier recognize subjects, it will fit these random
    labels on held-out samples of the same subjects, and the null distribution sits above 0.5.
    """
    rng = np.random.default_rng(seed)
    subj = meta["subject_id"].to_numpy()
    uniq = np.unique(subj)
    true_lab = meta.groupby("subject_id")["label"].first().reindex(uniq).to_numpy()
    folds = np.zeros(len(Z), int)
    for k, (_, te) in enumerate(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(Z, meta["label"])):
        folds[te] = k
    observed = _cv_bacc(Z, meta["label"].to_numpy(), folds)
    null = []
    pos = {s: i for i, s in enumerate(uniq)}
    for _ in range(n_perm):
        perm = rng.permutation(true_lab)
        y = perm[[pos[s] for s in subj]]
        null.append(_cv_bacc(Z, y, folds))
    null = np.array(null)
    return dict(observed_bacc=float(observed), null_mean=float(null.mean()), null_sd=float(null.std()),
                null_p95=float(np.percentile(null, 95)),
                # fraction of random-label runs at or below chance; ~0 means random labels are fitted -> identity
                frac_null_at_or_below_chance=float(np.mean(null <= 0.5)),
                p_observed_vs_null=float((1 + np.sum(null >= observed)) / (1 + n_perm)))

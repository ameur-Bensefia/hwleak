"""Classical pipelines on feature tables (P1: SVM / random forest, P2: XGBoost).

Everything that learns from data (imputation, scaling, hyperparameter search)
is fitted inside the training fold only; the inner validation split mirrors the
outer protocol (see splits.inner_split).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .splits import fold_indices, inner_split

GRIDS = {
    "svm": [dict(C=c, gamma=g) for c, g in itertools.product([0.1, 1, 10, 100], ["scale", 0.01, 0.001])],
    "rf": [dict(n_estimators=n, max_depth=d) for n, d in itertools.product([300], [None, 5, 10])],
    "xgb": [dict(n_estimators=n, max_depth=d, learning_rate=lr)
            for n, d, lr in itertools.product([200, 400], [2, 4], [0.05, 0.1])],
}


def _make(kind: str, params: dict, seed: int):
    if kind == "svm":
        clf = SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=seed, **params)
    elif kind == "rf":
        clf = RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=-1, **params)
    elif kind == "xgb":
        from xgboost import XGBClassifier
        clf = XGBClassifier(subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=seed,
                            n_jobs=-1, **params)
    else:
        raise ValueError(kind)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)


def run_fold(X: np.ndarray, meta: pd.DataFrame, tr: np.ndarray, te: np.ndarray, kind: str, protocol: str,
             seed: int) -> np.ndarray:
    mtr = meta.iloc[tr].reset_index(drop=True)
    itr, iva = inner_split(mtr, protocol, seed)
    best, best_score = None, -1.0
    for params in GRIDS[kind]:
        model = _make(kind, params, seed).fit(X[tr][itr], mtr["label"].to_numpy()[itr])
        score = balanced_accuracy_score(mtr["label"].to_numpy()[iva], model.predict(X[tr][iva]))
        if score > best_score:
            best, best_score = params, score
    model = _make(kind, best, seed).fit(X[tr], meta["label"].to_numpy()[tr])
    return model.predict_proba(X[te])[:, 1]


def run_protocol(X: np.ndarray, meta: pd.DataFrame, splits: pd.DataFrame, kind: str, protocol: str, seed: int,
                 pipeline_name: str) -> pd.DataFrame:
    """Out-of-fold predictions for one (pipeline, protocol, seed). `meta` and `splits` are row-aligned."""
    col = f"{protocol}_s{seed}"
    rows = []
    for k in sorted(splits[col].unique()):
        tr, te = fold_indices(splits, col, k)
        prob = run_fold(X, meta, tr, te, kind, protocol, seed)
        m = meta.iloc[te]
        rows.append(pd.DataFrame(dict(dataset=m["dataset"].to_numpy(), pipeline=pipeline_name, protocol=protocol,
                                      seed=seed, fold=k, sample_id=m["sample_id"].to_numpy(),
                                      subject_id=m["subject_id"].to_numpy(), task=m["task"].to_numpy(),
                                      y_true=m["label"].to_numpy(), prob=prob)))
    return pd.concat(rows, ignore_index=True)

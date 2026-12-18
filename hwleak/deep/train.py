"""Training and evaluation of the networks for the leakage audit and the identity probes."""
from __future__ import annotations

import copy
import os
import platform

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..metrics import basic, subject_level
from ..splits import fold_indices, inner_split, matched_holdout
from .data import ImageDataset, SignalDataset
from .models import INPUT_KIND, DiseaseNet

# macOS starts DataLoader workers with "spawn", which re-runs the calling script: use 0 workers there.
_WORKERS = 4 if platform.system() == "Linux" else 0
DEFAULTS = dict(preproc="minimal", epochs=int(os.environ.get("HWLEAK_EPOCHS", 40)),
                batch_size=int(os.environ.get("HWLEAK_BATCH", 32)), patience=8, weight_decay=1e-4, emb_dim=128,
                num_workers=_WORKERS,
                lr={"P4": 1e-4, "P8": 1e-3})


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_ds(rows: pd.DataFrame, pipeline: str, train: bool, seed: int):
    if INPUT_KIND[pipeline] == "image":
        return ImageDataset(rows, train=train, seed=seed, preproc=DEFAULTS["preproc"])
    return SignalDataset(rows, train=train, seed=seed)


@torch.no_grad()
def predict(model, ds, bs=64, nw=None):
    model.eval()
    if len(ds) == 0:
        return np.zeros(0), np.zeros((0, model.emb_dim))
    nw = DEFAULTS["num_workers"] if nw is None else nw
    probs, embs = [], []
    for x, _, _ in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw):
        logits, z = model(x.to(device()))
        probs.append(torch.softmax(logits, 1)[:, 1].cpu().numpy() if logits.shape[1] == 2 else np.zeros(len(x)))
        embs.append(z.cpu().numpy())
    return np.concatenate(probs), np.concatenate(embs)


def _val_score(model, val_rows, val_ds):
    p, _ = predict(model, val_ds)
    d = val_rows.assign(prob=p, y_true=val_rows["label"].to_numpy())
    s = subject_level(d)
    return basic(s["y_true"].to_numpy(), s["prob"].to_numpy())["bacc"]


def train_disease(rows_tr: pd.DataFrame, rows_va: pd.DataFrame, pipeline: str, seed: int, cfg=DEFAULTS):
    """Standard (ERM) disease training with early stopping on validation subject-level balanced accuracy."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = DiseaseNet(pipeline, cfg["emb_dim"]).to(device())
    ds_tr, ds_va = make_ds(rows_tr, pipeline, True, seed), make_ds(rows_va, pipeline, False, seed)
    w = torch.tensor(len(rows_tr) / (2 * np.bincount(rows_tr["label"], minlength=2) + 1e-6), dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=w.to(device()))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"][pipeline], weight_decay=cfg["weight_decay"])
    dl = DataLoader(ds_tr, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"], drop_last=True)
    best, best_state, bad = -1.0, None, 0
    for ep in range(cfg["epochs"]):
        model.train()
        for x, y, _ in dl:
            logits, _ = model(x.to(device()))
            loss = crit(logits, y.to(device()))
            opt.zero_grad()
            loss.backward()
            opt.step()
        score = _val_score(model, rows_va, ds_va)
        score = -1.0 if np.isnan(score) else score
        if best_state is None or score > best:
            best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return model


def train_identity(rows_tr: pd.DataFrame, pipeline: str, seed: int, cfg=DEFAULTS, epochs: int = 25):
    """Identity-only model: trained on WRITER labels only (no disease labels)."""
    torch.manual_seed(seed)
    subs = {s: i for i, s in enumerate(sorted(rows_tr["subject_id"].unique()))}
    model = DiseaseNet(pipeline, cfg["emb_dim"], n_out=len(subs)).to(device())
    ds = make_ds(rows_tr, pipeline, True, seed)
    sid = torch.tensor(rows_tr["subject_id"].map(subs).to_numpy())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"][pipeline], weight_decay=cfg["weight_decay"])
    crit = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for x, _, idx in DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"],
                                    drop_last=True):
            logits, _ = model(x.to(device()))
            loss = crit(logits, sid[idx].to(device()))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def run_fold(man: pd.DataFrame, splits: pd.DataFrame, pipeline: str, protocol: str, seed: int, k: int,
             out_dir: str, cfg=DEFAULTS, identity_only: bool = False) -> pd.DataFrame:
    """Train on folds != k, test on fold k. Saves embeddings for the probes. `man` and `splits` are row-aligned."""
    col = f"{protocol}_s{seed}"
    tr, te = fold_indices(splits, col, k)
    rows_tr_all, rows_te = man.iloc[tr].reset_index(drop=True), man.iloc[te].reset_index(drop=True)
    # The same samples per participant and task are withheld under both protocols, so that sample-wise and
    # subject-wise networks are trained on the same fraction of each training participant's samples.
    held = matched_holdout(rows_tr_all, man, protocol, seed)
    rows_fit = rows_tr_all[~held].reset_index(drop=True)
    itr, iva = inner_split(rows_fit, protocol, seed)
    if identity_only:
        model = train_identity(rows_fit, pipeline, seed, cfg)
        _, z_fit = predict(model, make_ds(rows_fit, pipeline, False, seed))
        _, z_te = predict(model, make_ds(rows_te, pipeline, False, seed))
        sc = StandardScaler().fit(z_fit)
        clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(sc.transform(z_fit), rows_fit["label"])
        prob = clf.predict_proba(sc.transform(z_te))[:, 1]
        name = f"{pipeline}_identity_only"
    else:
        model = train_disease(rows_fit.iloc[itr], rows_fit.iloc[iva], pipeline, seed, cfg)
        prob, z_te = predict(model, make_ds(rows_te, pipeline, False, seed))
        _, z_fit = predict(model, make_ds(rows_fit, pipeline, False, seed))
        name = pipeline
    z_held = predict(model, make_ds(rows_tr_all[held].reset_index(drop=True), pipeline, False, seed))[1]
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, f"emb_{man['dataset'].iloc[0]}_{name}_{protocol}_s{seed}_f{k}.npz"),
                        z_fit=z_fit, s_fit=rows_fit["subject_id"].to_numpy(), z_held=z_held,
                        s_held=rows_tr_all[held]["subject_id"].to_numpy(), z_test=z_te,
                        s_test=rows_te["subject_id"].to_numpy(), y_test=rows_te["label"].to_numpy())
    return pd.DataFrame(dict(dataset=rows_te["dataset"], pipeline=name, protocol=protocol, seed=seed, fold=k,
                             sample_id=rows_te["sample_id"], subject_id=rows_te["subject_id"], task=rows_te["task"],
                             y_true=rows_te["label"], prob=prob))

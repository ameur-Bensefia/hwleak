"""Writer-adversarial disease encoder (WADE) and adversarial baselines (Section 4.6).

Variants (all share backbone, data, sampler and early stopping):
  erm           disease loss only (subject-balanced batches)
  dann          + UNCONDITIONAL writer adversary through a gradient reversal layer [Ganin et al.]
  controls_only + writer adversary trained on control subjects only (confounder-free idea of Zhao et al.)
  wade_nocon    + CLASS-CONDITIONAL writer adversary (one head per class)
  wade          + class-conditional adversary + cross-subject supervised contrastive loss  (proposed)

Why class-conditional: the disease label is constant within a writer, so an
unconditional writer classifier partly encodes the label; reversing its gradient
would erase disease information. Within one class, writer identity carries no
label information, so removing it is safe.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import SubjectBalancedSampler
from .models import DiseaseNet
from .train import DEFAULTS, _val_score, device, make_ds


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def grl(x, lam: float):
    return _GradReverse.apply(x, lam)


def lambda_schedule(progress: float, lam_max: float) -> float:
    """Ganin et al. ramp: 0 -> lam_max as training progresses (progress in [0, 1])."""
    return lam_max * (2.0 / (1.0 + np.exp(-10.0 * progress)) - 1.0)


class ConditionalWriterAdversary(nn.Module):
    """One writer-classification head per disease class, over the training writers of that class."""

    def __init__(self, emb_dim: int, writers_per_class: dict[int, int], hidden: int = 128):
        super().__init__()
        self.heads = nn.ModuleDict({str(c): nn.Sequential(nn.Linear(emb_dim, hidden), nn.ReLU(), nn.Linear(hidden, n))
                                    for c, n in writers_per_class.items() if n > 1})

    def loss(self, z, y, w_idx):
        total, n = z.new_zeros(()), 0
        for c, head in self.heads.items():
            m = y == int(c)
            if m.sum() > 1:
                total = total + F.cross_entropy(head(z[m]), w_idx[m])
                n += 1
        return total / max(n, 1)


class UnconditionalWriterAdversary(nn.Module):
    def __init__(self, emb_dim: int, n_writers: int, hidden: int = 128):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(emb_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_writers))

    def loss(self, z, s_idx, mask=None):
        if mask is not None:
            if mask.sum() < 2:
                return z.new_zeros(())
            z, s_idx = z[mask], s_idx[mask]
        return F.cross_entropy(self.head(z), s_idx)


def cross_subject_supcon(z, y, s, tau: float = 0.1):
    """Supervised contrastive loss whose positives are same-label samples from DIFFERENT subjects."""
    z = F.normalize(z, dim=1)
    sim = z @ z.t() / tau
    n = len(z)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    pos = (y[:, None] == y[None, :]) & (s[:, None] != s[None, :])
    sim = sim.masked_fill(eye, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n_pos = pos.sum(1)
    valid = n_pos > 0
    if valid.sum() == 0:
        return z.new_zeros(())
    return -((log_prob * pos).sum(1)[valid] / n_pos[valid]).mean()


def train_variant(rows_tr: pd.DataFrame, rows_va: pd.DataFrame, pipeline: str, variant: str, seed: int,
                  lam_max: float = 0.3, alpha: float = 0.5, tau: float = 0.1, P: int = 8, K: int = 4, cfg=DEFAULTS):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device()
    rows_tr = rows_tr.reset_index(drop=True)
    model = DiseaseNet(pipeline, cfg["emb_dim"]).to(dev)

    writers = sorted(rows_tr["subject_id"].unique())
    s_global = torch.tensor(rows_tr["subject_id"].map({w: i for i, w in enumerate(writers)}).to_numpy())
    lab_of = rows_tr.groupby("subject_id")["label"].first()
    within = {}
    for c in (0, 1):
        ws = sorted(lab_of[lab_of == c].index)
        within.update({w: i for i, w in enumerate(ws)})
    s_within = torch.tensor(rows_tr["subject_id"].map(within).to_numpy())

    adv = None
    if variant == "dann":
        adv = UnconditionalWriterAdversary(cfg["emb_dim"], len(writers))
    elif variant == "controls_only":
        adv = UnconditionalWriterAdversary(cfg["emb_dim"], len(writers))
    elif variant in ("wade", "wade_nocon"):
        adv = ConditionalWriterAdversary(cfg["emb_dim"], {c: int((lab_of == c).sum()) for c in (0, 1)})
    if adv is not None:
        adv.to(dev)
    params = list(model.parameters()) + (list(adv.parameters()) if adv is not None else [])
    opt = torch.optim.AdamW(params, lr=cfg["lr"][pipeline], weight_decay=cfg["weight_decay"])

    ds_tr, ds_va = make_ds(rows_tr, pipeline, True, seed), make_ds(rows_va, pipeline, False, seed)
    sampler = SubjectBalancedSampler(rows_tr, P=P, K=K, seed=seed)
    dl = DataLoader(ds_tr, batch_sampler=sampler, num_workers=cfg["num_workers"])
    best, best_state, bad = -1.0, None, 0
    total_steps, step = cfg["epochs"] * len(sampler), 0
    for ep in range(cfg["epochs"]):
        model.train()
        for x, y, idx in dl:
            x, y = x.to(dev), y.to(dev)
            lam = lambda_schedule(step / max(total_steps, 1), lam_max)
            step += 1
            logits, z = model(x)
            loss = F.cross_entropy(logits, y)
            if variant == "wade":
                loss = loss + alpha * cross_subject_supcon(z, y, s_global[idx].to(dev), tau)
            if adv is not None:
                zr = grl(z, lam)
                if variant == "dann":
                    loss = loss + adv.loss(zr, s_global[idx].to(dev))
                elif variant == "controls_only":
                    loss = loss + adv.loss(zr, s_global[idx].to(dev), mask=(y == 0))
                elif variant in ("wade", "wade_nocon"):
                    loss = loss + adv.loss(zr, y, s_within[idx].to(dev))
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

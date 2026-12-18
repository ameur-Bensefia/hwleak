"""Backbones: P4 (ResNet-50, images) and P8 (CNN-BiGRU, pen signals), with a common interface:

    logits, z = model(x)      z = L2-normalizable embedding used by probes, adversary and contrastive loss
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _torchvision(name: str):
    import torchvision.models as tvm
    if name == "resnet50":
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
        d = m.fc.in_features
        m.fc = nn.Identity()
    else:
        raise ValueError(name)
    m.out_dim = d
    return m


class CNNBiGRU(nn.Module):
    """P8: 1D convolutions followed by a bidirectional GRU, mean-pooled over time."""

    def __init__(self, in_ch: int = 6, hid: int = 96):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(in_ch, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                                  nn.Conv1d(64, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2))
        self.gru = nn.GRU(64, hid, batch_first=True, bidirectional=True)
        self.out_dim = 2 * hid

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.gru(h)
        return out.mean(1)


BACKBONES = {"P4": lambda: _torchvision("resnet50"), "P8": CNNBiGRU}
INPUT_KIND = {"P4": "image", "P8": "signal"}


class DiseaseNet(nn.Module):
    def __init__(self, pipeline: str, emb_dim: int = 128, n_out: int = 2, dropout: float = 0.3):
        super().__init__()
        self.backbone = BACKBONES[pipeline]()
        self.proj = nn.Sequential(nn.Linear(self.backbone.out_dim, emb_dim), nn.BatchNorm1d(emb_dim), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(emb_dim, n_out))
        self.emb_dim = emb_dim

    def forward(self, x):
        z = self.proj(self.backbone(x))
        return self.head(z), z


def normalized(z: torch.Tensor) -> torch.Tensor:
    return F.normalize(z, dim=1)

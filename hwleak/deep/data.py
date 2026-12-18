"""PyTorch datasets for image and signal pipelines.

Harmonized image preprocessing (identical for every dataset, used for cross-dataset tests):
grayscale -> Otsu binarization -> crop to ink bounding box -> pad to square ->
optional stroke-width normalization (skeletonize + dilate) -> resize -> 3 channels.
Stroke-width normalization removes pen/scanner thickness, a strong dataset and
writer cue that is unrelated to disease.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from ..signals import bisp_model_input, load_signal, render, to_model_input

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def harmonize(gray: np.ndarray, size: int = 224, stroke_norm: bool = True, stroke_px: int = 3) -> np.ndarray:
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)  # ink = 255
    ys, xs = np.nonzero(bw)
    if len(xs) > 10:
        bw = bw[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = bw.shape
    s = max(h, w)
    canvas = np.zeros((s + 16, s + 16), np.uint8)
    canvas[8 + (s - h) // 2: 8 + (s - h) // 2 + h, 8 + (s - w) // 2: 8 + (s - w) // 2 + w] = bw
    canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    if stroke_norm:
        from skimage.morphology import skeletonize
        sk = skeletonize(canvas > 127).astype(np.uint8) * 255
        canvas = cv2.dilate(sk, np.ones((stroke_px, stroke_px), np.uint8))
    return 255 - canvas  # back to dark ink on white


def minimal(gray: np.ndarray, size: int = 224) -> np.ndarray:
    """Minimal, fit-free preprocessing (what most published pipelines do): pad to square with white, resize."""
    h, w = gray.shape
    s = max(h, w)
    canvas = np.full((s, s), 255, np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = gray
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mild geometric augmentation, applied to TRAINING samples only."""
    h, w = img.shape
    ang, sc = rng.uniform(-10, 10), rng.uniform(0.9, 1.1)
    tx, ty = rng.uniform(-0.05, 0.05) * w, rng.uniform(-0.05, 0.05) * h
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[:, 2] += (tx, ty)
    return cv2.warpAffine(img, M, (w, h), borderValue=255)


class ImageDataset(Dataset):
    """Rows of the manifest with modality 'image' or 'signal' (signals are rendered to images)."""

    def __init__(self, rows: pd.DataFrame, train: bool, size: int = 224, preproc: str = "minimal",
                 cache_dir: str | None = "cache/img", seed: int = 0):
        """preproc: 'minimal' (pad + resize) or 'harmonized' (binarize, crop, stroke-width normalization)."""
        self.rows = rows.reset_index(drop=True)
        self.train, self.size, self.preproc = train, size, preproc
        self.cache_dir = cache_dir
        self.rng = np.random.default_rng(seed)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    def __len__(self):
        return len(self.rows)

    def _load(self, r) -> np.ndarray:
        key = None
        if self.cache_dir:
            key = os.path.join(self.cache_dir, r.sample_id.replace("/", "__") + f"_{self.size}_{self.preproc}.png")
            if os.path.exists(key):
                return cv2.imread(key, cv2.IMREAD_GRAYSCALE)
        if r.modality == "signal_xy":
            gray = render(load_signal(r.path), size=512, width=3)
        elif r.modality == "image":
            gray = cv2.imread(r.path, cv2.IMREAD_GRAYSCALE)
        else:
            raise ValueError(f"{r.modality} recordings have no pen position and cannot be rendered as images")
        img = harmonize(gray, self.size, True) if self.preproc == "harmonized" else minimal(gray, self.size)
        if key:
            cv2.imwrite(key, img)
        return img

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        img = self._load(r)
        if self.train:
            img = augment(img, self.rng)
        x = np.repeat((img.astype(np.float32) / 255.0)[..., None], 3, axis=2)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(x.transpose(2, 0, 1)), int(r.label), i


class SignalDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, train: bool, length: int = 512, seed: int = 0):
        self.rows = rows.reset_index(drop=True)
        self.train, self.length = train, length
        self.rng = np.random.default_rng(seed)
        self._cache: dict[int, np.ndarray] = {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        if i not in self._cache:
            sig = load_signal(r.path)
            self._cache[i] = (bisp_model_input(sig, self.length) if r.modality == "signal_bisp"
                              else to_model_input(sig, self.length))
        x = self._cache[i].copy()
        if self.train:  # amplitude jitter and small time shift
            x[:, :3] *= self.rng.uniform(0.9, 1.1)
            x = np.roll(x, int(self.rng.integers(-8, 9)), axis=0)
        return torch.from_numpy(x), int(r.label), i


class SubjectBalancedSampler(Sampler):
    """Batches of P subjects x K samples, half patients / half controls.

    Every batch then contains same-writer pairs (needed by the writer adversary and
    the cross-subject contrastive loss) and both classes.
    """

    def __init__(self, rows: pd.DataFrame, P: int = 8, K: int = 4, n_batches: int | None = None, seed: int = 0):
        self.rows = rows.reset_index(drop=True)
        self.P, self.K = P, K
        self.rng = np.random.default_rng(seed)
        self.by_subj = {s: g.index.to_numpy() for s, g in self.rows.groupby("subject_id")}
        lab = self.rows.groupby("subject_id")["label"].first()
        self.subj_by_class = {c: lab[lab == c].index.to_numpy() for c in (0, 1)}
        self.n_batches = n_batches or max(1, len(self.rows) // (P * K))

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        for _ in range(self.n_batches):
            batch = []
            for c in (0, 1):
                pool = self.subj_by_class[c]
                subs = self.rng.choice(pool, min(self.P // 2, len(pool)), replace=False)
                for s in subs:
                    idx = self.by_subj[s]
                    batch.extend(self.rng.choice(idx, self.K, replace=len(idx) < self.K))
            yield [int(b) for b in batch]

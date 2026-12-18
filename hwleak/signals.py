"""Online handwriting signals: loading, normalization, resampling, rendering.

Internal format: float array of shape (T, 7) with columns
    x, y, t (ms), pen_down (0/1), azimuth, altitude, pressure
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COLS = ["x", "y", "t", "pen_down", "azimuth", "altitude", "pressure"]


def load_svc(path: str) -> np.ndarray:
    """PaHaW .svc: first line = number of points, then 7 columns in the order given by the dataset's info.txt:
    Y, X, time stamp, button state, azimuth, altitude, pressure. Returned in the internal order x, y, t, ...
    """
    with open(path) as fh:
        lines = fh.read().strip().splitlines()
    start = 1 if len(lines[0].split()) == 1 else 0
    arr = np.array([[float(v) for v in ln.split()] for ln in lines[start:] if ln.strip()])[:, :7]
    return arr[:, [1, 0, 2, 3, 4, 5, 6]]


def load_bisp(path: str) -> np.ndarray:
    """NewHandPD smart-pen (BiSP) recording: numeric columns, one row per time step.

    Expected channels (Pereira et al., 2016): microphone, finger grip, axial pressure of the ink refill,
    tilt/acceleration in X, Y, Z. Non-numeric header lines are skipped. VERIFY the column count on one file
    (run: python -c "from hwleak.signals import load_bisp; print(load_bisp('<file>').shape)").
    """
    rows = []
    with open(path, errors="ignore") as fh:
        for ln in fh:
            parts = ln.replace(",", " ").split()
            try:
                rows.append([float(v) for v in parts])
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"no numeric rows in {path}")
    width = max(set(len(r) for r in rows), key=[len(r) for r in rows].count)
    return np.array([r for r in rows if len(r) == width], dtype=float)


def load_generic(path: str, columns: list[str]) -> np.ndarray:
    """Whitespace/CSV numeric signal file whose columns are named in `columns` (map to COLS)."""
    df = pd.read_csv(path, sep=None, engine="python", header=None, comment="#")
    df.columns = columns[: df.shape[1]]
    out = np.zeros((len(df), 7))
    for j, c in enumerate(COLS):
        if c in df.columns:
            out[:, j] = df[c].to_numpy(float)
    if "pen_down" not in df.columns and "pressure" in df.columns:
        out[:, 3] = (df["pressure"].to_numpy(float) > 0).astype(float)
    return out


def load_signal(path: str) -> np.ndarray:
    if path.lower().endswith(".svc"):
        return load_svc(path)
    if path.lower().endswith(".txt"):
        return load_bisp(path)
    raise ValueError(f"No loader for {path}")


def bisp_model_input(sig: np.ndarray, length: int = 512, n_channels: int = 6) -> np.ndarray:
    """(length, n_channels) for sequence models: last n_channels sensor columns, resampled and z-normalized."""
    x = sig[:, -n_channels:] if sig.shape[1] >= n_channels else np.pad(sig, ((0, 0), (0, n_channels - sig.shape[1])))
    idx = np.linspace(0, len(x) - 1, length)
    res = np.stack([np.interp(idx, np.arange(len(x)), x[:, j]) for j in range(n_channels)], axis=1)
    return ((res - res.mean(0)) / (res.std(0) + 1e-6)).astype(np.float32)


def to_model_input(sig: np.ndarray, length: int = 512) -> np.ndarray:
    """(length, 6) channels for sequence models: dx, dy, pressure, pen_down, azimuth, altitude.

    Per-sample z-normalization removes absolute position and scale, which are
    trivially writer- and device-specific.
    """
    x, y, t, pen, az, al, p = (sig[:, i] for i in range(7))
    dx = np.diff(x, prepend=x[0])
    dy = np.diff(y, prepend=y[0])
    feats = np.stack([dx, dy, p, pen, az, al], axis=1)
    idx = np.linspace(0, len(feats) - 1, length)
    res = np.stack([np.interp(idx, np.arange(len(feats)), feats[:, j]) for j in range(feats.shape[1])], axis=1)
    mu, sd = res.mean(0), res.std(0) + 1e-6
    res = (res - mu) / sd
    res[:, 3] = np.interp(idx, np.arange(len(pen)), pen)  # keep pen state binary-ish
    return res.astype(np.float32)


def render(sig: np.ndarray, size: int = 256, width: int = 2, margin: int = 8) -> np.ndarray:
    """Draw pen-down strokes as a white-background uint8 image (for image pipelines and cross-dataset tests)."""
    import cv2

    img = np.full((size, size), 255, np.uint8)
    x, y, pen = sig[:, 0], sig[:, 1], sig[:, 3] > 0
    if pen.sum() < 2:
        return img
    xs, ys = x[pen], y[pen]
    span = max(xs.max() - xs.min(), ys.max() - ys.min(), 1e-6)
    s = (size - 2 * margin) / span
    px = ((x - xs.min()) * s + margin).astype(int)
    py = (size - 1 - ((y - ys.min()) * s + margin)).astype(int)  # tablet y grows upward
    for i in range(1, len(x)):
        if pen[i] and pen[i - 1]:
            cv2.line(img, (px[i - 1], py[i - 1]), (px[i], py[i]), 0, width, cv2.LINE_AA)
    return img

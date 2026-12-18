"""Preprocessing helpers that need only numpy + Pillow (no OpenCV), for the CPU steps."""
import numpy as np
from PIL import Image


def read_gray(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))


def otsu(gray: np.ndarray) -> int:
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    p = hist / hist.sum()
    omega, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
    sigma = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega) + 1e-12)
    return int(np.argmax(sigma))


def harmonize_np(gray: np.ndarray, size: int = 224) -> np.ndarray:
    """Binarize (Otsu), crop to the ink, pad to square, resize. Dark ink on white, uint8."""
    ink = gray < otsu(gray)
    ys, xs = np.nonzero(ink)
    if len(xs) > 10:
        ink = ink[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = ink.shape
    s = max(h, w) + 16
    canvas = np.zeros((s, s), np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = ink * 255
    small = Image.fromarray(canvas).resize((size, size), Image.BILINEAR)
    return 255 - np.asarray(small)

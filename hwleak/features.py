"""Handcrafted features for pipelines P1/P2 (one vector per sample).

Covers the families used in the literature (Drotár et al., Galaz et al.):
kinematics (velocity, acceleration, jerk), pressure, in-air behaviour, stroke
structure and tremor-band spectral content. Units follow the device: positions
in tablet units, time in ms.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch


def _stats(v: np.ndarray, prefix: str) -> dict:
    if v.size == 0:
        v = np.zeros(1)
    return {f"{prefix}_mean": float(np.mean(v)), f"{prefix}_std": float(np.std(v)),
            f"{prefix}_p95": float(np.percentile(v, 95)), f"{prefix}_median": float(np.median(v))}


MAX_GAP_S = 5.0          # longer gaps between two samples are clock glitches, not pen pauses
MAX_RESAMPLED = 200_000  # hard cap on the resampled length (memory safety)


def clean_time(t_ms: np.ndarray, fs_nominal: float = 150.0) -> tuple[np.ndarray, int]:
    """Seconds from 0, robust to clock jumps, resets and corrupted rows. Returns (t, n_fixed_steps)."""
    dt = np.diff(t_ms.astype(float)) / 1000.0
    ok = (dt > 0) & (dt <= MAX_GAP_S)
    typical = np.median(dt[ok]) if ok.any() else 1.0 / fs_nominal
    n_fixed = int((~ok).sum())
    dt = np.where(ok, dt, typical)
    return np.concatenate([[0.0], np.cumsum(dt)]), n_fixed


def kinematic_features(sig: np.ndarray, fs_resample: float = 100.0) -> dict:
    x, y, t, pen, az, al, p = (sig[:, i] for i in range(7))
    t, n_fixed = clean_time(t)
    dt = np.diff(t)
    vx, vy = np.diff(x) / dt, np.diff(y) / dt
    v = np.hypot(vx, vy)
    a = np.diff(v) / dt[1:] if v.size > 1 else np.zeros(1)
    j = np.diff(a) / dt[2:] if a.size > 1 else np.zeros(1)
    down = pen[1:] > 0
    f = {}
    f.update(_stats(v[down], "vel_onsurf"))
    f.update(_stats(v[~down], "vel_inair"))
    f.update(_stats(np.abs(a), "acc"))
    f.update(_stats(np.abs(j), "jerk"))
    f.update(_stats(p[pen > 0], "pressure"))
    f["pressure_rate_std"] = float(np.std(np.diff(p) / dt))
    f["duration_s"] = float(t[-1] - t[0])
    f["onsurf_ratio"] = float(np.sum(dt[down]) / max(np.sum(dt), 1e-6))
    f["n_pen_lifts"] = int(np.sum(np.diff((pen > 0).astype(int)) == -1))
    f["path_len_onsurf"] = float(np.sum(np.hypot(np.diff(x), np.diff(y))[down]))
    f["n_vel_peaks_per_s"] = float(np.sum((v[1:-1] > v[:-2]) & (v[1:-1] > v[2:])) / max(f["duration_s"], 1e-6))
    f.update(_stats(az, "azimuth"))
    f.update(_stats(al, "altitude"))
    # Tremor band (3-7 Hz) of the on-surface velocity, after uniform resampling.
    f["n_clock_glitches"] = n_fixed
    if t[-1] > 1.0:
        tu = np.linspace(0, t[-1], int(min(t[-1] * fs_resample, MAX_RESAMPLED)))
        vu = np.interp(tu, t[1:], v)
        fr, pw = welch(vu - vu.mean(), fs=fs_resample, nperseg=min(256, len(vu)))
        tot = pw.sum() + 1e-12
        f["tremor_band_ratio"] = float(pw[(fr >= 3) & (fr <= 7)].sum() / tot)
        f["high_band_ratio"] = float(pw[(fr > 7) & (fr <= 15)].sum() / tot)
        pn = pw / tot
        f["spectral_entropy"] = float(-(pn * np.log(pn + 1e-12)).sum())
        f["peak_freq"] = float(fr[np.argmax(pw)])
    else:
        f.update(tremor_band_ratio=0.0, high_band_ratio=0.0, spectral_entropy=0.0, peak_freq=0.0)
    return f


def multichannel_features(sig: np.ndarray, fs: float = 100.0, n_channels: int = 6) -> dict:
    """Channel-generic features for sensor-pen recordings without pen position (NewHandPD BiSP signals).

    Per channel: mean, SD, RMS, peak-to-peak, skewness, kurtosis, mean |derivative|, tremor-band (3-7 Hz)
    and high-band (7-15 Hz) power ratios, peak frequency, spectral entropy; plus duration.
    `fs` is the assumed sampling rate of the pen. The release does not state it; the band limits, the peak
    frequency and the duration are expressed for this value (see the README).
    """
    from scipy.stats import kurtosis, skew
    x = sig[:, -n_channels:]
    f = {"duration_s": len(x) / fs}
    for j in range(x.shape[1]):
        c = x[:, j].astype(float)
        p = f"ch{j + 1}"
        f.update({f"{p}_mean": c.mean(), f"{p}_std": c.std(), f"{p}_rms": float(np.sqrt(np.mean(c ** 2))),
                  f"{p}_ptp": float(np.ptp(c)), f"{p}_skew": float(skew(c)), f"{p}_kurt": float(kurtosis(c)),
                  f"{p}_mad": float(np.mean(np.abs(np.diff(c)))) if len(c) > 1 else 0.0})
        if len(c) > 32:
            fr, pw = welch(c - c.mean(), fs=fs, nperseg=min(256, len(c)))
            tot = pw.sum() + 1e-12
            pn = pw / tot
            f.update({f"{p}_tremor_ratio": float(pw[(fr >= 3) & (fr <= 7)].sum() / tot),
                      f"{p}_high_ratio": float(pw[(fr > 7) & (fr <= 15)].sum() / tot),
                      f"{p}_peak_freq": float(fr[np.argmax(pw)]),
                      f"{p}_spec_entropy": float(-(pn * np.log(pn + 1e-12)).sum())})
    return f

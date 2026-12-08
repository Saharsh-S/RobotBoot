"""Spec 08B: execution shim between policy output and robot command. Pure functions, no state.

All functions take an action stream `a` of shape [T, D] (one row per 20 Hz control step) and
return a new array; inputs are never modified. Dims listed in `dims` are processed, others pass
through unchanged (used to keep the binary gripper out of rate limiting and smoothing).

Parameters come from `configs/control_shim.yaml`, each with provenance. A bound that is unknown
(None) disables its step with a warning instead of inventing a value.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np


def _dims(D: int, dims: Sequence[int] | None) -> np.ndarray:
    return np.arange(D) if dims is None else np.asarray(list(dims), int)


def clamp(a: np.ndarray, low: Sequence[float | None] | None, high: Sequence[float | None] | None) -> np.ndarray:
    """Clip each dim into [low, high]. A None bound (unknown) leaves that side unclamped, with a warning."""
    a = np.array(a, np.float64, copy=True)
    D = a.shape[1]
    if low is None or high is None:
        warnings.warn("clamp: limits unknown -> clamp disabled (no limit invented)", stacklevel=2)
        return a
    if len(low) != D or len(high) != D:
        raise ValueError(f"limits must have {D} entries")
    unknown = [i for i in range(D) if low[i] is None or high[i] is None]
    if unknown:
        warnings.warn(f"clamp: limits unknown for dims {unknown} -> not clamped there", stacklevel=2)
    for i in range(D):
        lo, hi = low[i], high[i]
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"dim {i}: low {lo} > high {hi}")
        a[:, i] = np.clip(a[:, i], -np.inf if lo is None else lo, np.inf if hi is None else hi)
    return a


def rate_limit(a: np.ndarray, max_delta: Sequence[float], dims: Sequence[int] | None = None,
               prev: np.ndarray | None = None) -> np.ndarray:
    """|out[t] - out[t-1]| <= max_delta per dim; `prev` = last command before this stream (else a[0] is kept)."""
    a = np.asarray(a, np.float64)
    out = a.copy()
    idx = _dims(a.shape[1], dims)
    md = np.asarray(max_delta, np.float64)
    if md.shape != idx.shape or np.any(md < 0):
        raise ValueError("max_delta must be non-negative, one per processed dim")
    last = a[0, idx].copy() if prev is None else np.asarray(prev, np.float64)[idx]
    start = 0 if prev is not None else 1
    for t in range(start, a.shape[0]):
        last = last + np.clip(a[t, idx] - last, -md, md)
        out[t, idx] = last
    return out


def ema_smooth(a: np.ndarray, alpha: float, dims: Sequence[int] | None = None,
               prev: np.ndarray | None = None) -> np.ndarray:
    """a_s[t] = α a[t] + (1 − α) a_s[t−1]; a_s[−1] = prev (else a[0]). α = 1 is the identity."""
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    a = np.asarray(a, np.float64)
    out = a.copy()
    idx = _dims(a.shape[1], dims)
    s = a[0, idx].copy() if prev is None else np.asarray(prev, np.float64)[idx]
    for t in range(a.shape[0]):
        s = alpha * a[t, idx] + (1 - alpha) * s
        out[t, idx] = s
    return out


def ema_lag_theory(alpha: float, omega_rad_per_step: float) -> float:
    """Phase delay of the EMA in steps for a sinusoid of angular frequency ω (rad per step)."""
    b = 1 - alpha
    phase = np.arctan2(b * np.sin(omega_rad_per_step), 1 - b * np.cos(omega_rad_per_step))
    return float(phase / omega_rad_per_step)


def temporal_ensemble(chunks: np.ndarray, starts: np.ndarray, length: int, m: float = 0.01,
                      valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """ACT-style temporal ensembling (Zhao et al. 2023): at each step average every chunk that covers it,
    weights w_i = exp(−m·i) with i = 0 for the OLDEST chunk (ACT's convention).

    chunks [K, H, D] predicted at steps `starts` [K] (ascending). Returns (actions [length, D], covered [length]).
    """
    K, H, D = chunks.shape
    if valid is None:
        valid = np.ones((K, H), bool)
    out, covered = np.zeros((length, D)), np.zeros(length, bool)
    for t in range(length):
        ks = [k for k in range(K) if starts[k] <= t < starts[k] + H and valid[k, t - starts[k]]]
        if not ks:
            continue
        w = np.exp(-m * np.arange(len(ks)))  # ks is oldest-first because starts ascend
        out[t] = (w[:, None] * np.stack([chunks[k, t - starts[k]] for k in ks])).sum(0) / w.sum()
        covered[t] = True
    return out, covered


# ---- metrics -------------------------------------------------------------------------------------

def smoothness(a: np.ndarray, dims: Sequence[int] | None = None) -> float:
    """Mean |a[t+1] − 2a[t] + a[t−1]| (second difference, a jerk proxy)."""
    idx = _dims(a.shape[1], dims)
    if a.shape[0] < 3:
        return float("nan")
    return float(np.abs(np.diff(a[:, idx], n=2, axis=0)).mean())


def limit_violations(a: np.ndarray, low: Sequence[float], high: Sequence[float]) -> dict:
    bad = (a < np.asarray(low)) | (a > np.asarray(high))
    return {"steps": int(bad.any(1).sum()), "fraction_steps": float(bad.any(1).mean()),
            "values": int(bad.sum())}


def tracking_mae(a: np.ndarray, ref: np.ndarray, dims: Sequence[int] | None = None) -> float:
    idx = _dims(a.shape[1], dims)
    return float(np.abs(a[:, idx] - ref[:, idx]).mean())


def best_lag(x: np.ndarray, y: np.ndarray, max_lag: int = 15) -> float | None:
    """Lag L >= 0 (in steps, sub-step via parabolic interpolation of the peak) maximizing
    corr(x[t], y[t+L]): how late y follows x. None if either signal is constant."""
    x, y = np.asarray(x, float) - np.mean(x), np.asarray(y, float) - np.mean(y)
    if np.allclose(x, 0) or np.allclose(y, 0):
        return None
    n_l = min(max_lag, len(x) - 3)
    cs = []
    for L in range(0, n_l + 1):
        xs, ys = x[:len(x) - L], y[L:]
        cs.append(float(np.dot(xs, ys) / (np.linalg.norm(xs) * np.linalg.norm(ys) + 1e-12)))
    cs = np.array(cs)
    k = int(np.argmax(cs))
    if 0 < k < len(cs) - 1:
        den = cs[k - 1] - 2 * cs[k] + cs[k + 1]
        if den < 0:
            return float(k + 0.5 * (cs[k - 1] - cs[k + 1]) / den)
    if k == 0 and len(cs) > 1:  # peak at the edge: fit a parabola symmetric about 0 using c(-1) = corr at lag -1
        xs, ys = x[1:], y[:-1]
        cm = float(np.dot(xs, ys) / (np.linalg.norm(xs) * np.linalg.norm(ys) + 1e-12))
        den = cm - 2 * cs[0] + cs[1]
        if den < 0:
            return float(max(0.0, 0.5 * (cm - cs[1]) / den))
    return float(k)

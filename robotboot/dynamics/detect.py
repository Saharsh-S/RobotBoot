"""Spec 08: anomaly scores from prediction residuals, AUROC, validation-chosen thresholds."""

from __future__ import annotations

import numpy as np


def residual_scale(residual: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Per-dim std of a model's TRAIN residuals (Δs - Δs_hat)."""
    return residual.std(0) + eps


def scores(residual: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Per-step score: RMS over dims of the residual divided by its train std."""
    return np.sqrt(np.mean((residual / scale) ** 2, axis=1))


def window_max(score: np.ndarray, window: int = 5) -> float:
    """Episode score: the largest moving average over `window` consecutive steps."""
    if score.shape[0] < window:
        return float(score.mean())
    c = np.convolve(score, np.ones(window) / window, mode="valid")
    return float(c.max())


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """Area under the ROC curve = P(score_pos > score_neg) + 0.5 P(tie) (Mann-Whitney U)."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    n_pos, n_neg = int(label.sum()), int((~label).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), float)
    sorted_s = score[order]
    # average ranks for ties
    i = 0
    while i < len(score):
        j = i
        while j + 1 < len(score) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    u = ranks[label].sum() - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * n_neg))


def precision_recall(score: np.ndarray, label: np.ndarray, threshold: float) -> dict:
    pred = score > threshold
    tp, fp, fn = int((pred & label).sum()), int((pred & ~label).sum()), int((~pred & label).sum())
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * p * r / (p + r) if (tp and p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn,
            "flag_rate": float(pred.mean())}


def best_f1_threshold(score: np.ndarray, label: np.ndarray, n_candidates: int = 400) -> float:
    """Threshold maximizing F1 (use on VALIDATION data only); candidates = score quantiles."""
    cands = np.unique(np.quantile(score, np.linspace(0.5, 0.9995, n_candidates)))
    f1 = [precision_recall(score, label, c)["f1"] for c in cands]
    return float(cands[int(np.argmax(f1))])

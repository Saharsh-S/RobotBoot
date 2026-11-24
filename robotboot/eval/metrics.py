"""Offline (open-loop) action metrics. Definitions: docs/metrics.md. METRICS_VERSION bumps on change.

Shapes: pred, gt: [N, H, D] (N evaluation points, H chunk positions, D action dims);
valid: [N, H] bool (False = chunk position past the episode end; excluded everywhere);
episodes: [N] episode id of each point.
"""

from __future__ import annotations

import numpy as np

METRICS_VERSION = 1


def to_normalized(x: np.ndarray, mean: np.ndarray, std: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """(x - mean) / std with TRAIN-split stats; same epsilon as LeRobot's normalizer."""
    return (x - mean) / (std + eps)


def _check(pred, gt, valid):
    if pred.shape != gt.shape or pred.ndim != 3:
        raise ValueError(f"pred {pred.shape} and gt {gt.shape} must both be [N, H, D]")
    if valid.shape != pred.shape[:2]:
        raise ValueError(f"valid {valid.shape} must be [N, H] = {pred.shape[:2]}")


def _masked_mean(x: np.ndarray, m: np.ndarray, axis=None):
    """Mean of x over entries where m; NaN when nothing is valid."""
    s = np.where(m, x, 0.0).sum(axis=axis)
    c = m.sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / c


def error_summary(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, episodes: np.ndarray) -> dict:
    """MAE/MSE overall (episode-weighted and pooled), per dim, per chunk position, per episode."""
    _check(pred, gt, valid)
    err = pred - gt
    m3 = np.broadcast_to(valid[:, :, None], err.shape)
    out: dict = {}
    for name, e in (("mae", np.abs(err)), ("mse", err**2)):
        per_ep = {}
        per_ep_dim = []
        for ep in np.unique(episodes):
            sel = episodes == ep
            per_ep[int(ep)] = float(_masked_mean(e[sel], m3[sel]))
            per_ep_dim.append(_masked_mean(e[sel], m3[sel], axis=(0, 1)))
        per_ep_dim = np.stack(per_ep_dim)  # [E, D]
        out[name] = {
            "overall_episode_mean": float(np.mean(list(per_ep.values()))),
            "overall_pooled": float(_masked_mean(e, m3)),
            "per_dim_episode_mean": per_ep_dim.mean(0).tolist(),
            "per_dim_episode_std": per_ep_dim.std(0).tolist(),
            "per_position_pooled": _masked_mean(e, m3, axis=(0, 2)).tolist(),
            "per_episode": per_ep,
        }
    out["valid_entries_per_position"] = valid.sum(0).tolist()
    out["n_points"] = int(pred.shape[0])
    out["n_episodes"] = int(np.unique(episodes).size)
    out["n_valid_steps"] = int(valid.sum())
    return out


def gripper_sign_agreement(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, dim: int) -> float:
    """Fraction of valid steps where sign(pred gripper) == sign(gt gripper) (raw space; 0 counts as wrong)."""
    _check(pred, gt, valid)
    agree = np.sign(pred[:, :, dim]) == np.sign(gt[:, :, dim])
    agree &= pred[:, :, dim] != 0
    return float(agree[valid].mean())


def seed_spread(values_by_seed: dict[int, float]) -> dict:
    """Spread of one metric across sampling seeds."""
    v = np.array(list(values_by_seed.values()), dtype=np.float64)
    return {"n_seeds": int(v.size), "mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max()), "range": float(v.max() - v.min())}

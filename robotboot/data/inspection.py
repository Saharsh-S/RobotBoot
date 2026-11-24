"""Pure functions for Spec 02 dataset inspection: per-dimension stats and timestamp audits.

Observation only: nothing here drops, repairs or fills data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


def per_dim_stats(x: np.ndarray, names: list[str] | None = None) -> list[dict]:
    """min/max/mean/std and NaN/inf counts per column of a (frames, dims) array."""
    if x.ndim != 2:
        raise ValueError(f"expected (frames, dims), got {x.shape}")
    names = names or [f"dim_{i}" for i in range(x.shape[1])]
    if len(names) != x.shape[1]:
        raise ValueError(f"{len(names)} names for {x.shape[1]} dims")
    out = []
    for i, name in enumerate(names):
        col = x[:, i].astype(np.float64)
        finite = col[np.isfinite(col)]
        out.append(
            {
                "index": i,
                "name": name,
                "min": float(finite.min()) if finite.size else None,
                "max": float(finite.max()) if finite.size else None,
                "mean": float(finite.mean()) if finite.size else None,
                "std": float(finite.std()) if finite.size else None,
                "nan": int(np.isnan(col).sum()),
                "inf": int(np.isinf(col).sum()),
                "n_unique": int(np.unique(finite).size),
            }
        )
    return out


@dataclass
class TimestampAudit:
    """Timestamp checks for one episode's table timestamps (seconds from episode start)."""

    episode_index: int
    n_frames: int
    strictly_increasing: bool
    n_duplicates: int
    first_timestamp: float
    interval_mean: float
    interval_std: float
    interval_min: float
    interval_max: float
    expected_interval: float
    max_abs_interval_error: float


def audit_timestamps(episode_index: int, ts: np.ndarray, fps: float) -> TimestampAudit:
    """Check monotonicity and spacing of table timestamps against 1/fps."""
    ts = np.asarray(ts, dtype=np.float64).reshape(-1)
    if ts.size < 2:
        raise ValueError(f"episode {episode_index}: need >= 2 frames, got {ts.size}")
    d = np.diff(ts)
    expected = 1.0 / fps
    return TimestampAudit(
        episode_index=episode_index,
        n_frames=int(ts.size),
        strictly_increasing=bool(np.all(d > 0)),
        n_duplicates=int(np.sum(d == 0)),
        first_timestamp=float(ts[0]),
        interval_mean=float(d.mean()),
        interval_std=float(d.std()),
        interval_min=float(d.min()),
        interval_max=float(d.max()),
        expected_interval=expected,
        max_abs_interval_error=float(np.max(np.abs(d - expected))),
    )


def video_offsets(requested_s: np.ndarray, decoded_pts_s: np.ndarray) -> dict:
    """Summary of |decoded frame time - requested time| for sampled frames."""
    err = np.abs(np.asarray(decoded_pts_s, dtype=np.float64) - np.asarray(requested_s, dtype=np.float64))
    return {
        "n_sampled": int(err.size),
        "max_abs_s": float(err.max()),
        "mean_abs_s": float(err.mean()),
    }


def audit_to_dict(a: TimestampAudit) -> dict:
    return asdict(a)

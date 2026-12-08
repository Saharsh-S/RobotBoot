"""Spec 08: synthetic corruptions with exact per-frame labels (a TEST PROXY, not real failures).

Every corruption works on a COPY of one episode's (state, action) and returns per-frame flags:
  state_bad[i]  - s_i was altered
  action_bad[i] - a_i was altered
  gap_before[i] - one or more frames were removed right before frame i
A transition t (s_t, a_t -> s_{t+1}) is labeled anomalous iff
  state_bad[t] or state_bad[t+1] or action_bad[t] or gap_before[t+1].
History features (a_{t-1}, Δs_{t-1}) do not enter the label: a history model that fires one step
late is counted as a false positive.

Magnitudes are in units of TRAIN-split std (action / state) or in frames, see KINDS.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robotboot.dynamics.data import FIRST_T

WINDOW = 20  # frames affected by windowed corruptions (1.0 s at the 20 Hz control rate)
MARGIN = 5  # corruption windows start at least this far from either end

# kind -> magnitudes (documented in reports/outcome_predictor.md)
KINDS: dict[str, tuple[float, ...]] = {
    "action_noise": (0.5, 1.0, 2.0),  # Gaussian noise, σ = m × train action std, dims 0-5, WINDOW frames
    "frozen_state": (5, 20),  # one random state dim held at its last value for m frames
    "offset_step": (0.05, 0.2, 1.0),  # one random state dim += m × train state std, from frame k to the end
    "timestamp_shift": (1, 3, 5),  # action stream shifted by m frames (a'_t = a_{t+m}) for WINDOW frames
    "dropped_frames": (1, 3, 5),  # m consecutive frames removed
}


@dataclass
class Corrupted:
    state: np.ndarray
    action: np.ndarray
    state_bad: np.ndarray
    action_bad: np.ndarray
    gap_before: np.ndarray
    info: dict

    def transition_labels(self) -> np.ndarray:
        """Labels aligned with `episode_transitions` rows (t = FIRST_T .. n-2)."""
        n = self.state.shape[0]
        t = np.arange(FIRST_T, n - 1)
        return self.state_bad[t] | self.state_bad[t + 1] | self.action_bad[t] | self.gap_before[t + 1]


def _flags(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)


def _start(n: int, length: int, rng: np.random.Generator) -> int:
    hi = n - length - MARGIN
    if hi <= MARGIN:
        raise ValueError(f"episode too short ({n} frames) for a {length}-frame corruption")
    return int(rng.integers(MARGIN, hi))


def inject(state: np.ndarray, action: np.ndarray, kind: str, magnitude: float, rng: np.random.Generator,
           state_std: np.ndarray, action_std: np.ndarray) -> Corrupted:
    """Return a corrupted copy. Inputs are never modified."""
    s, a = np.array(state, np.float64, copy=True), np.array(action, np.float64, copy=True)
    n = s.shape[0]
    sb, ab, gb = _flags(n)
    if kind == "action_noise":
        k = _start(n, WINDOW, rng)
        w = slice(k, k + WINDOW)
        a[w, :6] += rng.normal(size=(WINDOW, 6)) * magnitude * action_std[:6]
        ab[w] = True
        info = {"start": k, "length": WINDOW, "dims": list(range(6))}
    elif kind == "frozen_state":
        L = int(magnitude)
        k = _start(n, L, rng)
        d = int(rng.integers(0, s.shape[1]))
        s[k:k + L, d] = s[k - 1, d]
        sb[k:k + L] = True
        info = {"start": k, "length": L, "dim": d}
    elif kind == "offset_step":
        k = _start(n, 1, rng)
        d = int(rng.integers(0, s.shape[1]))
        s[k:, d] += magnitude * state_std[d]
        sb[k:] = True
        info = {"start": k, "dim": d, "offset": float(magnitude * state_std[d])}
    elif kind == "timestamp_shift":
        m = int(magnitude)
        k = _start(n, WINDOW + m, rng)
        a[k:k + WINDOW] = action[k + m:k + m + WINDOW]
        ab[k:k + WINDOW] = True
        info = {"start": k, "length": WINDOW, "shift_frames": m}
    elif kind == "dropped_frames":
        m = int(magnitude)
        k = _start(n, m, rng)
        keep = np.r_[0:k, k + m:n]
        s, a = s[keep], a[keep]
        sb, ab, gb = _flags(n - m)
        gb[k] = True  # new frame k is old frame k+m: a gap precedes it
        info = {"start": k, "removed": m}
    else:
        raise ValueError(f"unknown corruption kind {kind}")
    info.update(kind=kind, magnitude=magnitude)
    return Corrupted(s, a, sb, ab, gb, info)

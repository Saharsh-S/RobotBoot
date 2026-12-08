"""Spec 08: (s_t, a_t, Δs_t) transitions for a state-level forward dynamics model.

Target is the residual Δs_t = s_{t+1} - s_t (not s_{t+1}): consecutive LIBERO states differ by
~1e-3, so predicting s_{t+1} would let a copy model look near-perfect.

Optional history h ∈ {0, 1}: with h=1 the features also hold a_{t-1} and Δs_{t-1} (measured: the
action/Δstate correlation peaks one frame later for x/y; reports/outcome_predictor.md).
Every model is evaluated on the SAME transition set (t >= 1), whatever its history, so numbers compare.

All arrays are float64. Episodes are never concatenated across boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FIRST_T = 1  # first transition index used for every model (h=1 needs t-1)


@dataclass(frozen=True)
class Transitions:
    """Stacked transitions of several episodes. Row i belongs to episode `episode[i]`, step `t[i]`."""

    s: np.ndarray  # [N, S] state s_t
    a: np.ndarray  # [N, A] action a_t
    a_prev: np.ndarray  # [N, A] a_{t-1}
    ds_prev: np.ndarray  # [N, S] Δs_{t-1}
    ds: np.ndarray  # [N, S] target Δs_t
    episode: np.ndarray  # [N] int
    t: np.ndarray  # [N] int

    def __len__(self) -> int:
        return int(self.s.shape[0])


def episode_transitions(state: np.ndarray, action: np.ndarray, episode: int = -1) -> Transitions:
    """Transitions t = FIRST_T .. n-2 of one episode (n frames -> n-1-FIRST_T rows)."""
    state, action = np.asarray(state, np.float64), np.asarray(action, np.float64)
    if state.shape[0] != action.shape[0]:
        raise ValueError("state and action must have the same number of frames")
    n = state.shape[0]
    if n < FIRST_T + 2:
        raise ValueError(f"episode {episode} too short for transitions: {n} frames")
    d = np.diff(state, axis=0)  # d[t] = s_{t+1} - s_t, t = 0..n-2
    t = np.arange(FIRST_T, n - 1)
    return Transitions(s=state[t], a=action[t], a_prev=action[t - 1], ds_prev=d[t - 1], ds=d[t],
                       episode=np.full(t.shape, episode, dtype=np.int64), t=t)


def concat(parts: list[Transitions]) -> Transitions:
    return Transitions(*(np.concatenate([getattr(p, f) for p in parts]) for f in
                         ("s", "a", "a_prev", "ds_prev", "ds", "episode", "t")))


def build_transitions(episodes) -> Transitions:
    """From `robotboot.data.ingest.Episode` objects (or anything with .state/.action/.episode_index)."""
    return concat([episode_transitions(e.state, e.action, e.episode_index) for e in episodes])


@dataclass(frozen=True)
class Normalizer:
    """Per-dim mean/std of the TRAIN transitions; used for model inputs and targets."""

    s_mean: np.ndarray
    s_std: np.ndarray
    a_mean: np.ndarray
    a_std: np.ndarray
    ds_mean: np.ndarray
    ds_std: np.ndarray

    @classmethod
    def fit(cls, tr: Transitions, eps: float = 1e-8) -> "Normalizer":
        return cls(tr.s.mean(0), tr.s.std(0) + eps, tr.a.mean(0), tr.a.std(0) + eps,
                   tr.ds.mean(0), tr.ds.std(0) + eps)

    def features(self, tr: Transitions, history: int) -> np.ndarray:
        cols = [(tr.s - self.s_mean) / self.s_std, (tr.a - self.a_mean) / self.a_std]
        if history >= 1:
            cols += [(tr.a_prev - self.a_mean) / self.a_std, (tr.ds_prev - self.ds_mean) / self.ds_std]
        if history > 1:
            raise ValueError("history > 1 not implemented (kept small on purpose)")
        return np.concatenate(cols, axis=1)

    def target(self, tr: Transitions) -> np.ndarray:
        return (tr.ds - self.ds_mean) / self.ds_std

    def to_raw(self, ds_norm: np.ndarray) -> np.ndarray:
        return ds_norm * self.ds_std + self.ds_mean

    def to_dict(self) -> dict:
        return {k: getattr(self, k).tolist() for k in ("s_mean", "s_std", "a_mean", "a_std", "ds_mean", "ds_std")}

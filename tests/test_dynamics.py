"""Spec 08: residual targets, linear system ID on known dynamics, anomaly labels, AUROC."""

from __future__ import annotations

import numpy as np
import pytest

from robotboot.dynamics.anomalies import KINDS, inject
from robotboot.dynamics.data import FIRST_T, Normalizer, concat, episode_transitions
from robotboot.dynamics.detect import auroc, best_f1_threshold, precision_recall, scores, window_max
from robotboot.dynamics.models import MLP, LinearLS, MLPConfig, ZeroChange


def test_transitions_are_residuals_within_one_episode():
    s = np.arange(10, dtype=float)[:, None] ** 2 * np.ones((1, 2))
    a = np.arange(10, dtype=float)[:, None] * np.ones((1, 3))
    tr = episode_transitions(s, a, episode=7)
    assert len(tr) == 10 - 1 - FIRST_T
    assert np.allclose(tr.ds, s[tr.t + 1] - s[tr.t])
    assert np.allclose(tr.ds_prev, s[tr.t] - s[tr.t - 1])
    assert np.allclose(tr.a_prev, a[tr.t - 1])
    assert set(tr.episode) == {7}
    two = concat([tr, episode_transitions(s, a, episode=8)])
    assert len(two) == 2 * len(tr)  # no transition crosses the episode boundary


def known_system(seed=0, n_eps=20, T=60):
    rng = np.random.default_rng(seed)
    A = np.array([[-0.05, 0.01], [0.0, -0.02]])
    B = np.array([[0.3, 0.0, 0.1], [0.0, -0.2, 0.05]])
    c = np.array([0.01, -0.02])
    parts = []
    for e in range(n_eps):
        s = np.zeros((T, 2))
        s[0] = rng.normal(size=2)
        a = rng.normal(size=(T, 3))
        for t in range(T - 1):
            s[t + 1] = s[t] + A @ s[t] + B @ a[t] + c
        parts.append(episode_transitions(s, a, e))
    return concat(parts), A, B, c


def test_linear_least_squares_recovers_A_B_c():
    tr, A, B, c = known_system()
    lin = LinearLS(Normalizer.fit(tr), history=0).fit(tr)
    co = lin.coefficients_raw()
    assert np.allclose(co["A"], A, atol=1e-8)
    assert np.allclose(co["B"], B, atol=1e-8)
    assert np.allclose(co["c"], c, atol=1e-8)
    assert np.allclose(lin.predict(tr), tr.ds, atol=1e-8)


def test_zero_change_predicts_zero_and_mlp_beats_it_on_known_system():
    tr, *_ = known_system()
    val, *_ = known_system(seed=1, n_eps=5)
    assert not ZeroChange().predict(tr).any()
    mlp = MLP(Normalizer.fit(tr), 0, MLPConfig(hidden=(32,), max_epochs=30, patience=5)).fit(tr, val)
    err_mlp = np.abs(mlp.predict(val) - val.ds).mean()
    assert err_mlp < 0.5 * np.abs(val.ds).mean()


def ep(n=120, seed=0):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(size=(n, 8)) * 0.01, axis=0), rng.uniform(-1, 1, size=(n, 7))


@pytest.mark.parametrize("kind", list(KINDS))
def test_injection_labels_match_changed_frames(kind):
    s, a = ep()
    s0, a0 = s.copy(), a.copy()
    for m in KINDS[kind]:
        c = inject(s, a, kind, m, np.random.default_rng(3), np.ones(8), np.ones(7))
        assert np.array_equal(s, s0) and np.array_equal(a, a0)  # inputs untouched
        lab = c.transition_labels()
        assert lab.shape[0] == c.state.shape[0] - 1 - FIRST_T and lab.any() and not lab.all()
        k = c.info["start"]
        if kind == "dropped_frames":
            assert c.state.shape[0] == s.shape[0] - m
            assert np.where(c.gap_before)[0].tolist() == [k]
            assert np.where(lab)[0].tolist() == [k - 1 - FIRST_T]  # only the transition across the gap
            assert np.array_equal(c.state[k], s[k + m])
            continue
        changed_s = np.any(c.state != s, axis=1)
        changed_a = np.any(c.action != a, axis=1)
        assert not (changed_s & ~c.state_bad).any() and not (changed_a & ~c.action_bad).any()
        if kind in ("action_noise", "timestamp_shift"):
            assert np.array_equal(changed_a, c.action_bad) and not c.state_bad.any()
        if kind == "offset_step":
            assert np.array_equal(changed_s, c.state_bad) and c.state_bad[-1]
        if kind == "frozen_state":
            d = c.info["dim"]
            assert np.all(c.state[c.state_bad, d] == s[k - 1, d])
        t = np.arange(FIRST_T, c.state.shape[0] - 1)
        expect = c.state_bad[t] | c.state_bad[t + 1] | c.action_bad[t]
        assert np.array_equal(lab, expect)


def test_auroc_known_values_and_ties():
    assert auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1], bool)) == 1.0
    assert auroc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1], bool)) == 0.0
    assert auroc(np.array([0.5, 0.5, 0.5, 0.5]), np.array([0, 1, 0, 1], bool)) == 0.5
    assert auroc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1], bool)) == 0.75
    assert np.isnan(auroc(np.array([0.1, 0.2]), np.array([0, 0], bool)))


def test_scores_threshold_and_precision_recall():
    r = np.array([[0.0, 0.0], [3.0, 4.0]])
    assert np.allclose(scores(r, np.array([1.0, 1.0])), [0.0, np.sqrt(12.5)])
    rng = np.random.default_rng(0)
    lab = np.r_[np.zeros(900, bool), np.ones(100, bool)]
    sc = np.r_[rng.normal(size=900), rng.normal(size=100) + 6]
    th = best_f1_threshold(sc, lab)
    pr = precision_recall(sc, lab, th)
    assert pr["precision"] > 0.95 and pr["recall"] > 0.95
    assert window_max(np.array([0, 0, 5, 5, 5, 5, 5, 0.0]), 5) == 5.0

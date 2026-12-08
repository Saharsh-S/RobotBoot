"""Spec 08B: execution shim functions (robotboot/control/shim.py)."""

from __future__ import annotations

import numpy as np
import pytest

from robotboot.control.shim import (best_lag, clamp, ema_lag_theory, ema_smooth, limit_violations, rate_limit,
                                    smoothness, temporal_ensemble, tracking_mae)


def stream(T=200, D=3, seed=0):
    return np.random.default_rng(seed).normal(scale=2.0, size=(T, D))


def test_clamp_never_exceeds_limits_and_keeps_inputs():
    a = stream()
    a0 = a.copy()
    c = clamp(a, [-1, -0.5, -2], [1, 0.5, 2])
    assert (c >= [-1, -0.5, -2]).all() and (c <= [1, 0.5, 2]).all()
    inside = (a >= [-1, -0.5, -2]) & (a <= [1, 0.5, 2])
    assert np.array_equal(c[inside], a[inside])  # values inside the limits are untouched
    assert np.array_equal(a, a0)
    assert limit_violations(c, [-1, -0.5, -2], [1, 0.5, 2])["values"] == 0


def test_unknown_limits_disable_clamp_with_warning():
    a = stream()
    with pytest.warns(UserWarning, match="unknown"):
        assert np.array_equal(clamp(a, None, None), a)
    with pytest.warns(UserWarning, match="dims \\[1\\]"):
        c = clamp(a, [-1, None, -1], [1, None, 1])
    assert np.array_equal(c[:, 1], a[:, 1]) and np.abs(c[:, [0, 2]]).max() <= 1
    with pytest.raises(ValueError):
        clamp(a, [1, 1, 1], [0, 0, 0])


def test_rate_limit_bounds_every_delta_and_passes_other_dims():
    a = stream()
    md = [0.1, 0.3]
    r = rate_limit(a, md, dims=[0, 1])
    d = np.abs(np.diff(r[:, :2], axis=0))
    assert (d <= np.array(md) + 1e-12).all()
    assert np.array_equal(r[:, 2], a[:, 2])
    r2 = rate_limit(a, md, dims=[0, 1], prev=np.zeros(3))
    assert np.all(np.abs(r2[0, :2]) <= md)
    slow = np.cumsum(np.full((50, 1), 0.01), axis=0)
    assert np.allclose(rate_limit(slow, [0.1], dims=[0]), slow)  # within limits -> unchanged


def test_ema_identity_and_constant():
    a = stream()
    assert np.allclose(ema_smooth(a, 1.0), a)
    const = np.ones((20, 2))
    assert np.allclose(ema_smooth(const, 0.3), const)
    with pytest.raises(ValueError):
        ema_smooth(a, 0.0)


@pytest.mark.parametrize("alpha", [0.9, 0.7, 0.5, 0.3])
def test_ema_lag_on_sine_matches_theory(alpha):
    omega = 2 * np.pi / 80  # 80-step period (4 s at 20 Hz)
    t = np.arange(4000)
    x = np.sin(omega * t)[:, None]
    y = ema_smooth(x, alpha)
    # steady state: discard the start-up transient
    measured = best_lag(x[400:, 0], y[400:, 0], max_lag=15)
    theory = ema_lag_theory(alpha, omega)
    assert measured == pytest.approx(theory, abs=0.05)
    assert theory == pytest.approx((1 - alpha) / alpha, rel=0.05)  # low-frequency group delay


def test_smoothing_reduces_second_difference_but_adds_tracking_error_on_a_step():
    step = np.r_[np.zeros(20), np.ones(20)][:, None]
    noisy = step + np.random.default_rng(1).normal(scale=0.05, size=step.shape)
    s = ema_smooth(noisy, 0.3)
    assert smoothness(s) < smoothness(noisy)
    assert tracking_mae(s, step) > tracking_mae(noisy, step)  # lag on a step change costs tracking


def test_temporal_ensemble_weights_and_coverage():
    chunks = np.zeros((2, 4, 1))
    chunks[0] += 1.0
    chunks[1] += 3.0
    out, cov = temporal_ensemble(chunks, np.array([0, 2]), 7, m=0.0)
    assert cov.tolist() == [True] * 6 + [False]
    assert np.allclose(out[:2, 0], 1.0) and np.allclose(out[2:4, 0], 2.0) and np.allclose(out[4:6, 0], 3.0)
    out_m, _ = temporal_ensemble(chunks, np.array([0, 2]), 7, m=1.0)
    w = np.exp(-np.arange(2))
    assert out_m[2, 0] == pytest.approx((w[0] * 1 + w[1] * 3) / w.sum())  # oldest chunk weighs most


def test_best_lag_recovers_integer_shift():
    x = np.random.default_rng(2).normal(size=500)
    y = np.r_[np.zeros(3), x[:-3]]
    assert best_lag(x, y) == pytest.approx(3, abs=0.2)
    assert best_lag(np.ones(10), x[:10]) is None

"""Tests for Spec 02 inspection helpers on hand-built arrays."""

from __future__ import annotations

import numpy as np
import pytest

from robotboot.data.inspection import audit_timestamps, per_dim_stats, video_offsets


def test_per_dim_stats_counts_nan_inf_and_ignores_them_in_moments() -> None:
    x = np.array([[1.0, 5.0], [3.0, np.nan], [np.inf, 5.0]])
    s = per_dim_stats(x, ["a", "b"])
    assert s[0]["nan"] == 0 and s[0]["inf"] == 1
    assert s[0]["min"] == 1.0 and s[0]["max"] == 3.0 and s[0]["mean"] == 2.0
    assert s[1]["nan"] == 1 and s[1]["n_unique"] == 1  # constant dimension is visible


def test_per_dim_stats_rejects_wrong_names() -> None:
    with pytest.raises(ValueError):
        per_dim_stats(np.zeros((3, 2)), ["only_one"])


def test_audit_timestamps_clean_10fps() -> None:
    a = audit_timestamps(0, np.arange(5) * 0.1, fps=10)
    assert a.strictly_increasing and a.n_duplicates == 0
    assert a.max_abs_interval_error < 1e-9


def test_audit_timestamps_detects_duplicate_and_gap() -> None:
    a = audit_timestamps(1, np.array([0.0, 0.1, 0.1, 0.4]), fps=10)
    assert not a.strictly_increasing
    assert a.n_duplicates == 1
    assert a.interval_max == pytest.approx(0.3)


def test_video_offsets() -> None:
    o = video_offsets(np.array([0.0, 0.1]), np.array([0.0, 0.13]))
    assert o["max_abs_s"] == pytest.approx(0.03)

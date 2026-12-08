"""Spec 07: aggregation on toy data (robotboot/eval/aggregate.py)."""

from __future__ import annotations

import pytest

from robotboot.eval.aggregate import overfit_gap, step_changes, summarize


def rows():
    r = [{"demos_per_task": 0, "seed": None, "normalized_mae": 1.09}]
    for s, (a, b, c) in enumerate([(0.80, 0.60, 0.50), (0.85, 0.62, 0.52), (0.90, 0.58, 0.55)]):
        r += [{"demos_per_task": 5, "seed": s, "normalized_mae": a},
              {"demos_per_task": 10, "seed": s, "normalized_mae": b},
              {"demos_per_task": 25, "seed": s, "normalized_mae": c}]
    return r


def test_summary_mean_std_min_max():
    s = {x["demos_per_task"]: x for x in summarize(rows())}
    assert s[5]["n_runs"] == 3
    assert s[5]["normalized_mae"]["mean"] == pytest.approx(0.85)
    assert s[5]["normalized_mae"]["std"] == pytest.approx(0.05)
    assert (s[5]["normalized_mae"]["min"], s[5]["normalized_mae"]["max"]) == (0.80, 0.90)
    assert s[0]["normalized_mae"]["std"] == 0.0
    assert s[5]["rollout_success_rate"]["n"] == 0  # missing metric -> empty, not zero


def test_step_changes_claim_only_without_overlap():
    ch = {(c["from"], c["to"]): c for c in step_changes(summarize(rows()))}
    assert ch[(0, 5)]["claim"] == "lower" and not ch[(0, 5)]["ranges_overlap"]
    assert ch[(5, 10)]["claim"] == "lower"
    assert ch[(10, 25)]["ranges_overlap"] is False  # 0.58-0.62 vs 0.50-0.55
    toy = rows() + [{"demos_per_task": 25, "seed": 3, "normalized_mae": 0.60}]
    ch2 = {(c["from"], c["to"]): c for c in step_changes(summarize(toy))}
    assert ch2[(10, 25)]["claim"] == "no claim of a difference"


def test_overfit_gap_uses_train_window_at_or_before_step():
    losses = [{"kind": "train", "step": 950, "loss": 0.30}, {"kind": "train", "step": 1000, "loss": 0.20},
              {"kind": "val", "step": 1000, "loss": 0.50}, {"kind": "train", "step": 1050, "loss": 0.10}]
    assert overfit_gap(losses, 1000) == pytest.approx(0.30)
    assert overfit_gap(losses, 2000) is None

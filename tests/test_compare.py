"""Spec 06: comparison rule between two offline evaluations (robotboot/eval/compare.py)."""

from __future__ import annotations

import copy

import pytest

from robotboot.eval.compare import compare, paired_bootstrap, verdict


def doc(per_episode: dict[str, float], floor: float = 0.005, split: str = "test") -> dict:
    mean = sum(per_episode.values()) / len(per_episode)
    block = {"overall_episode_mean": mean, "per_episode": per_episode, "per_dim_episode_mean": [mean] * 7,
             "per_position_pooled": [mean] * 50}
    return {"split": split, "gripper_sign_agreement": 0.6,
            "metrics": {s: {m: copy.deepcopy(block) for m in ("mae", "mse")} for s in ("normalized", "raw")},
            "noise_floor": {"per_space": {"normalized": {"mae": {"std": floor}}}},
            "reference_constant_mean": {"normalized": {"mae": {"overall_episode_mean": 0.744}}}}


EPS = [str(800 + i) for i in range(20)]


def test_identical_runs_show_no_difference():
    b = doc({e: 1.0 + 0.01 * i for i, e in enumerate(EPS)})
    c = compare(b, copy.deepcopy(b))
    assert c["paired_normalized_mae"]["mean_delta"] == 0
    assert c["paired_normalized_mae"]["verdict"] == "no detectable difference"
    assert c["regressions"] == {"dims": [], "positions": []}


def test_clear_improvement_is_detected():
    b = doc({e: 1.0 + 0.01 * i for i, e in enumerate(EPS)})
    r = doc({e: 0.5 + 0.01 * i for i, e in enumerate(EPS)})
    c = compare(b, r)
    assert c["paired_normalized_mae"]["verdict"] == "better"
    assert c["paired_normalized_mae"]["n_improved"] == 20
    assert c["summary"]["normalized_mae"]["delta"] == pytest.approx(-0.5)


def test_tiny_consistent_change_below_noise_floor_is_not_a_win():
    b = doc({e: 1.0 + 0.01 * i for i, e in enumerate(EPS)}, floor=0.005)
    r = doc({e: 0.995 + 0.01 * i for i, e in enumerate(EPS)})  # -0.005 on every episode: CI excludes 0
    pb = compare(b, r)["paired_normalized_mae"]
    assert pb["ci95"][1] < 0
    assert pb["verdict"] == "no detectable difference"  # |Δ| = 0.005 < 2 x 0.005


def test_regression_is_flagged_per_dim():
    b = doc({e: 1.0 for e in EPS})
    r = copy.deepcopy(b)
    r["metrics"]["normalized"]["mae"]["per_dim_episode_mean"][6] = 1.5
    assert compare(b, r)["regressions"]["dims"] == [6]


def test_unpaired_runs_are_refused():
    b, r = doc({"1": 1.0, "2": 1.0}), doc({"1": 1.0, "3": 1.0})
    with pytest.raises(ValueError):
        paired_bootstrap(b["metrics"]["normalized"]["mae"]["per_episode"],
                         r["metrics"]["normalized"]["mae"]["per_episode"])
    with pytest.raises(ValueError):
        compare(doc({"1": 1.0}), doc({"1": 1.0}, split="val"))


def test_verdict_needs_both_conditions():
    assert verdict(-0.1, [-0.2, -0.05], 0.01) == "better"
    assert verdict(0.1, [0.05, 0.2], 0.01) == "worse"
    assert verdict(-0.1, [-0.2, 0.01], 0.01) == "no detectable difference"
    assert verdict(-0.015, [-0.02, -0.01], 0.01) == "no detectable difference"

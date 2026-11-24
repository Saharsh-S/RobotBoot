"""Spec 05: metric functions on hand-computed toy arrays, truncation, and split refusal."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from robotboot.data.splits import LeakageError, make_splits
from robotboot.eval.metrics import (
    METRICS_VERSION, error_summary, gripper_sign_agreement, seed_spread, to_normalized,
)
from robotboot.eval.offline import EvalConfig, check_split, chunk_noise, eval_points


def toy():
    """2 episodes, 3 points, H=2, D=2. Hand-computable errors."""
    gt = np.zeros((3, 2, 2))
    pred = np.array([
        [[1, 0], [2, 0]],   # ep 10, point 0: abs errors 1,0,2,0
        [[0, 1], [0, 3]],   # ep 10, point 1: abs errors 0,1,0,3
        [[4, 4], [9, 9]],   # ep 20, point 0: second step is past the episode end
    ], dtype=float)
    valid = np.array([[True, True], [True, True], [True, False]])
    episodes = np.array([10, 10, 20])
    return pred, gt, valid, episodes


def test_mae_mse_episode_weighted_and_pooled():
    pred, gt, valid, eps = toy()
    s = error_summary(pred, gt, valid, eps)
    # ep 10: abs errors {1,0,2,0,0,1,0,3} -> MAE 7/8; squared {1,0,4,0,0,1,0,9} -> 15/8
    # ep 20: only step 0 valid -> abs {4,4} -> MAE 4; MSE 16
    assert s["mae"]["per_episode"] == {10: 7 / 8, 20: 4.0}
    assert s["mse"]["per_episode"] == {10: 15 / 8, 20: 16.0}
    assert s["mae"]["overall_episode_mean"] == pytest.approx((7 / 8 + 4) / 2)
    assert s["mae"]["overall_pooled"] == pytest.approx((7 + 8) / 10)  # 10 valid entries
    assert s["mse"]["overall_pooled"] == pytest.approx((15 + 32) / 10)


def test_masked_steps_never_count():
    pred, gt, valid, eps = toy()
    pred2 = pred.copy()
    pred2[2, 1] = 1e9  # only touches the masked (past-the-end) step
    assert error_summary(pred, gt, valid, eps) == error_summary(pred2, gt, valid, eps)


def test_per_position_and_per_dim():
    pred, gt, valid, eps = toy()
    s = error_summary(pred, gt, valid, eps)
    # position 0: abs {1,0, 0,1, 4,4} -> 10/6 ; position 1 (valid only for points 0,1): {2,0,0,3} -> 5/4
    assert s["mae"]["per_position_pooled"] == pytest.approx([10 / 6, 5 / 4])
    # dim 0: ep10 {1,2,0,0} -> 0.75, ep20 {4} -> 4 ; mean 2.375. dim 1: ep10 {0,0,1,3} -> 1, ep20 {4} -> 4 ; mean 2.5
    assert s["mae"]["per_dim_episode_mean"] == pytest.approx([2.375, 2.5])
    assert s["valid_entries_per_position"] == [3, 2]
    assert s["n_valid_steps"] == 5 and s["n_episodes"] == 2 and s["n_points"] == 3


def test_shape_errors():
    pred, gt, valid, eps = toy()
    with pytest.raises(ValueError):
        error_summary(pred[:, :, :1], gt, valid, eps)
    with pytest.raises(ValueError):
        error_summary(pred, gt, valid[:, :1], eps)


def test_normalized_space():
    x = np.array([[[3.0, 10.0]]])
    z = to_normalized(x, np.array([1.0, 10.0]), np.array([2.0, 5.0]))
    assert z[0, 0] == pytest.approx([1.0, 0.0])


def test_normalized_and_raw_never_mixed():
    """The same error in raw units scales by 1/std in normalized space."""
    pred, gt, valid, eps = toy()
    mean, std = np.zeros(2), np.array([2.0, 4.0])
    raw = error_summary(pred, gt, valid, eps)
    nrm = error_summary(to_normalized(pred, mean, std), to_normalized(gt, mean, std), valid, eps)
    assert nrm["mae"]["per_dim_episode_mean"] == pytest.approx(np.array(raw["mae"]["per_dim_episode_mean"]) / std)


def test_gripper_sign_agreement():
    gt = np.array([[[1.0], [-1.0]], [[1.0], [1.0]]])
    pred = np.array([[[0.5], [0.2]], [[0.0], [2.0]]])  # agree, disagree, zero (wrong), agree
    valid = np.ones((2, 2), bool)
    assert gripper_sign_agreement(pred, gt, valid, 0) == pytest.approx(0.5)
    valid[1, 0] = False
    assert gripper_sign_agreement(pred, gt, valid, 0) == pytest.approx(2 / 3)


def test_seed_spread():
    s = seed_spread({0: 1.0, 1: 2.0, 2: 3.0})
    assert s["mean"] == 2.0 and s["std"] == pytest.approx(1.0) and s["range"] == 2.0 and s["n_seeds"] == 3


def test_eval_points_stride():
    fr = np.array([0, 1, 2, 3, 0, 1, 2])
    assert eval_points(np.zeros(7), fr, 2).tolist() == [0, 2, 4, 6]


def test_chunk_noise_depends_only_on_seed_episode_frame():
    a = chunk_noise(0, 807, 10, 50, 32)
    assert torch.equal(a, chunk_noise(0, 807, 10, 50, 32))
    assert not torch.equal(a, chunk_noise(1, 807, 10, 50, 32))
    assert not torch.equal(a, chunk_noise(0, 807, 20, 50, 32))
    assert a.shape == (50, 32)


def splits():
    return make_splits({e: e // 100 for e in range(100, 120)} | {e: e // 100 for e in range(200, 220)}, {},
                       seed=0, test_per_task=5, val_per_task=3)


def test_split_test_refuses_non_test_episodes():
    sp = splits()
    check_split(sp.test, "test", sp)  # fine
    with pytest.raises(ValueError, match="not in it"):
        check_split(sp.test + [sp.train[0]], "test", sp)
    with pytest.raises(ValueError, match="not in it"):
        check_split(sp.val[:1], "test", sp)
    with pytest.raises(ValueError, match="must be 'test' or 'val'"):
        check_split(sp.train, "train", sp)


def test_split_val_refuses_train():
    sp = splits()
    check_split(sp.val, "val", sp)
    with pytest.raises(ValueError):
        check_split(sp.train[:2], "val", sp)


def test_leakage_assertion_still_fires():
    sp = splits()
    sp.test.append(sp.train[0])  # corrupt the split object itself
    with pytest.raises(LeakageError):
        check_split(sp.test, "test", sp)


def test_eval_config_is_frozen_and_versioned():
    cfg = EvalConfig()
    assert (cfg.horizon, cfg.stride, cfg.batch_size, cfg.truncation) == (50, 10, 4, "mask_past_episode_end")
    assert cfg.metrics_version == METRICS_VERSION == 1
    with pytest.raises(Exception):
        cfg.stride = 5  # frozen dataclass

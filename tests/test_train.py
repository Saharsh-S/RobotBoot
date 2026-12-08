"""Spec 06: training wrapper. Split restriction, command line, loss log, best-val choice, reload.

The reload test needs a checkpoint from `python scripts/train.py --smoke` (outputs/train/smoke);
it is skipped when that is missing or ROBOTBOOT_SKIP_MODEL_TESTS=1.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict
from pathlib import Path

import pytest

from robotboot.data.ingest import DatasetSpec
from robotboot.data.splits import LeakageError, load_splits
from robotboot.model import CheckpointSpec
from robotboot.train.run import LossLog, TrainRequest, best_val_step, build_argv, check_train_ids

ROOT = Path(__file__).resolve().parents[1]
# Any saved fine-tuned checkpoint works for the reload test: the Mac smoke run, else the Spec 06 best one.
SMOKE = next((p for p in (ROOT / "outputs" / "train" / "smoke" / "checkpoints" / "last" / "pretrained_model",
                          ROOT / "outputs" / "finetune_full" / "best" / "pretrained_model") if (p / "model.safetensors").exists()),
             ROOT / "outputs" / "train" / "smoke" / "checkpoints" / "last" / "pretrained_model")
SKIP_MODEL = os.environ.get("ROBOTBOOT_SKIP_MODEL_TESTS") == "1"


@pytest.fixture(scope="module")
def splits():
    return load_splits()


def test_train_split_is_accepted(splits):
    check_train_ids(splits.train, splits)
    check_train_ids(splits.train[:5], splits)


@pytest.mark.parametrize("which", ["test", "val"])
def test_any_heldout_episode_is_refused(splits, which):
    held = getattr(splits, which)
    with pytest.raises(LeakageError):
        check_train_ids(list(splits.train[:10]) + [held[0]], splits)


def test_episode_outside_every_split_is_refused(splits):
    every = set(splits.train) | set(splits.val) | set(splits.test)
    stranger = max(every) + 1
    with pytest.raises(LeakageError):
        check_train_ids(list(splits.train[:3]) + [stranger], splits)


def test_empty_and_duplicate_lists_are_refused(splits):
    with pytest.raises(ValueError):
        check_train_ids([], splits)
    with pytest.raises(ValueError):
        check_train_ids([splits.train[0], splits.train[0]], splits)


def test_argv_pins_everything_and_lists_only_train_episodes(splits):
    req = TrainRequest(train_ids=tuple(splits.train[:7]), output_dir="/tmp/x", steps=100)
    ck, spec = CheckpointSpec.from_yaml(), DatasetSpec.from_yaml()
    argv = build_argv(req, spec, ck, "/local/backbone", {"a": "b"})
    args = dict(a.split("=", 1) for a in argv[1:])
    assert args["--policy.pretrained_revision"] == ck.policy_revision
    assert args["--dataset.revision"] == spec.revision
    assert args["--policy.vlm_model_name"] == "/local/backbone"
    assert json.loads(args["--dataset.episodes"]) == sorted(splits.train[:7])
    assert not set(json.loads(args["--dataset.episodes"])) & (set(splits.test) | set(splits.val))
    assert args["--accelerator.mixed_precision"] == "fp16"  # recipe v2 default
    no = build_argv(TrainRequest(train_ids=(1,), output_dir="/tmp/x", steps=1, mixed_precision="no"),
                    spec, ck, "/b", {})
    assert not any(a.startswith("--accelerator.mixed_precision") for a in no)  # "no" would parse as False
    bf16 = build_argv(TrainRequest(train_ids=(1,), output_dir="/tmp/x", steps=1, mixed_precision="bf16"),
                      spec, ck, "/b", {})
    assert "--accelerator.mixed_precision=bf16" in bf16


def test_request_round_trips_and_checks_checkpoint_alignment():
    req = TrainRequest(train_ids=(3, 1, 2), output_dir="o", steps=10, eval_steps=5, save_freq=10)
    assert TrainRequest(**asdict(req)) == req
    with pytest.raises(ValueError):
        TrainRequest(train_ids=(1,), output_dir="o", steps=10, eval_steps=4, save_freq=10)


def test_loss_log_parses_lerobot_lines(tmp_path):
    path = tmp_path / "l.jsonl"
    h = LossLog(path, log_freq=50)
    rec = lambda m: logging.LogRecord("x", logging.INFO, "f", 1, m, None, None)  # noqa: E731
    h.emit(rec("step:50 smpl:2K ep:11 epch:0.03 loss:0.812 grdn:3.1 lr:1.0e-04 data_s:0.01"))
    h.emit(rec("step:100 smpl:3K ep:22 epch:0.06 loss:0.700 grdn:3.0 lr:1.0e-04"))
    h.emit(rec("step 100: eval_loss=0.9001"))
    h.emit(rec("unrelated message with loss:9"))
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    assert [(r["kind"], r["step"], r["loss"]) for r in rows] == [
        ("train", 50, 0.812), ("train", 100, 0.7), ("val", 100, 0.9001)]


def test_best_val_step_uses_only_saved_steps(tmp_path):
    path = tmp_path / "l.jsonl"
    rows = [{"kind": "val", "step": s, "loss": v} for s, v in [(500, 0.9), (1000, 0.5), (1500, 0.7)]]
    rows.append({"kind": "train", "step": 1000, "loss": 0.1})
    path.write_text("\n".join(json.dumps(r) for r in rows))
    assert best_val_step(path, [500, 1000, 1500]) == (1000, 0.5)
    assert best_val_step(path, [500, 1500]) == (1500, 0.7)
    with pytest.raises(ValueError):
        best_val_step(path, [2000])


@pytest.mark.skipif(SKIP_MODEL or not (SMOKE / "model.safetensors").exists(), reason="needs saved checkpoint weights (scripts/train.py --smoke, or Spec 06 outputs/finetune_full)")
def test_checkpoint_reload_gives_identical_predictions(splits):
    import torch
    import yaml

    from robotboot.data.stats import load_train_stats
    from robotboot.embodiment.adapter import smolvla_features
    from robotboot.embodiment.load import load_robot_config
    from robotboot.eval.offline import chunk_noise, open_eval_dataset, predict
    from robotboot.model import load_policy_for_robot

    rename = yaml.safe_load((ROOT / "configs" / "dataset.yaml").read_text())["rename_map"]
    inp, outp = smolvla_features(load_robot_config(ROOT / "configs/robots/libero_panda.yaml"), rename)
    ds = open_eval_dataset(DatasetSpec.from_yaml(), [splits.val[0]], horizon=50)
    item = ds[0]
    noise = chunk_noise(0, splits.val[0], 0, 50, 32)[None]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    outs = []
    for _ in range(2):
        loaded = load_policy_for_robot(input_features=inp, output_features=outp, rename_map=rename,
                                       stats=load_train_stats(), device=device, checkpoint_dir=SMOKE)
        loaded.policy.eval()
        outs.append(predict(loaded, [item], noise, device))
        del loaded
    assert outs[0].shape == (1, 50, 7)
    assert torch.equal(outs[0], outs[1])


def test_policy_dtype_is_validated_and_recorded():
    req = TrainRequest(train_ids=(807,), output_dir="x", steps=10, policy_dtype="float32", mixed_precision="fp16")
    assert asdict(req)["policy_dtype"] == "float32"  # lands in manifest.json via asdict
    with pytest.raises(ValueError):
        TrainRequest(train_ids=(807,), output_dir="x", steps=10, policy_dtype="fp16")

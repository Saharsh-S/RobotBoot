"""Launch LeRobot's own training loop (`lerobot-train`) restricted to OUR frozen episodes.

Recipe and reasons: docs/training_recipe.md. What LeRobot 0.7.0 would do on its own, and what we change:

| LeRobot default (lerobot/scripts/lerobot_train.py)            | Why it is wrong here                 | Our seam |
|---------------------------------------------------------------|--------------------------------------|----------|
| `make_train_eval_datasets`: all episodes, val = last          | ignores splits.json; val/test would  | `_datasets` |
|   ceil(eval_split * n) per task                               | leak into training                   |          |
| normalization stats = `dataset.meta.stats` (meta/stats.json)  | computed over ALL episodes incl. test | `_datasets` |
| `make_policy` keeps the checkpoint's input features (6-D)     | misdescribes the robot (Spec 04)     | `_make_policy` |
| tokenizer from the saved processor (Hub "latest" backbone)    | unpinned revision (Spec 01)          | `_make_processors` |

Everything else (optimizer, scheduler, loss, checkpointing, eval-loss loop) is LeRobot's, unchanged.
The three seams are swapped in only for the duration of `run_training` with `unittest.mock.patch`.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from unittest import mock

import yaml

from robotboot.data.ingest import DatasetSpec
from robotboot.data.splits import SPLITS_PATH, LeakageError, Splits, assert_no_leakage, load_splits
from robotboot.data.stats import STATS_PATH, file_sha256, load_train_stats
from robotboot.embodiment.adapter import smolvla_features
from robotboot.embodiment.load import load_robot_config
from robotboot.model import CheckpointSpec, pinned_backbone_path
from robotboot.repro import environment_info

ROOT = Path(__file__).resolve().parents[2]
RECIPE_VERSION = 2  # v2: fp32 weights + fp16 AMP (v1 = bf16, no AMP; never run in full). docs/training_recipe.md

# Satisfies LeRobot's config check "eval_steps > 0 requires dataset.eval_split > 0"
# (lerobot/configs/train.py validate). The value itself is never used: `_datasets` replaces LeRobot's
# split with our frozen validation split.
_EVAL_SPLIT_PLACEHOLDER = 0.1


@dataclass(frozen=True)
class TrainRequest:
    """One fine-tuning run. Defaults = docs/training_recipe.md v2 (on CUDA)."""

    train_ids: tuple[int, ...]
    output_dir: str
    steps: int
    batch_size: int = 32
    seed: int = 1000
    device: str = "cuda"
    mixed_precision: str = "fp16"  # "no" | "fp16" | "bf16" (accelerate); fp16 needs CUDA
    policy_dtype: str = "float32"  # "float32" (cast after load) | "native" (SmolVLA loads VLM + expert in bf16)
    num_workers: int = 4
    log_freq: int = 50
    eval_steps: int = 500  # validation loss every N steps (val split only)
    save_freq: int = 1000  # multiple of eval_steps; best-val is chosen among saved steps
    max_eval_samples: int = 0  # 0 = all validation frames
    stats_source: str = "train_split"  # "train_split" (results/stats/train_stats.json) | "train_ids"
    robot_config: str = "configs/robots/libero_panda.yaml"
    run_label: str = ""
    extra_args: tuple[str, ...] = field(default_factory=tuple)  # e.g. smoke-test overrides

    def __post_init__(self) -> None:
        if self.policy_dtype not in ("native", "float32"):
            raise ValueError(f"policy_dtype must be 'native' or 'float32', got {self.policy_dtype!r}")
        if self.eval_steps and self.save_freq % self.eval_steps:
            raise ValueError("save_freq must be a multiple of eval_steps so the best-val step has a checkpoint")


def check_train_ids(train_ids: Sequence[int], splits: Splits) -> None:
    """Training may only see TRAIN episodes (project rule 10; Spec 06 step 2). Raises otherwise."""
    ids = list(train_ids)
    if not ids:
        raise ValueError("no training episodes")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate episode ids in the training list")
    assert_no_leakage(ids, splits.test)
    assert_no_leakage(ids, splits.val)
    outside = sorted(set(ids) - set(splits.train))
    if outside:
        raise LeakageError(f"episodes {outside[:10]} are not in the train split")


def stats_for(req: TrainRequest, spec: DatasetSpec, splits: Splits) -> dict:
    """Normalization stats: the frozen train-split file, or recomputed from exactly `train_ids`."""
    if req.stats_source == "train_split":
        return load_train_stats()
    if req.stats_source == "train_ids":
        import torch

        from robotboot.data.stats import compute_train_stats

        raw = compute_train_stats(spec, list(req.train_ids), splits.test)
        return {k: {s: torch.tensor(v, dtype=torch.float32) for s, v in d.items()} for k, d in raw.items()}
    raise ValueError(f"unknown stats_source {req.stats_source!r}")


def build_argv(req: TrainRequest, spec: DatasetSpec, ckpt: CheckpointSpec, backbone: str,
               rename_map: dict[str, str]) -> list[str]:
    """The `lerobot-train` command line. Our episodes are passed explicitly as well (belt and braces)."""
    argv = [
        "lerobot-train",
        f"--policy.path={ckpt.policy_repo_id}",
        f"--policy.pretrained_revision={ckpt.policy_revision}",
        f"--policy.vlm_model_name={backbone}",
        f"--policy.device={req.device}",
        "--policy.push_to_hub=false",
        f"--dataset.repo_id={spec.repo_id}",
        f"--dataset.revision={spec.revision}",
        f"--dataset.episodes={json.dumps(sorted(req.train_ids))}",
        f"--dataset.eval_split={_EVAL_SPLIT_PLACEHOLDER}",
        f"--rename_map={json.dumps(rename_map)}",
        f"--output_dir={req.output_dir}",
        f"--job_name={req.run_label or Path(req.output_dir).name}",
        f"--steps={req.steps}",
        f"--batch_size={req.batch_size}",
        f"--seed={req.seed}",
        f"--num_workers={req.num_workers}",
        f"--log_freq={req.log_freq}",
        f"--eval_steps={req.eval_steps}",
        f"--save_freq={req.save_freq}",
        f"--max_eval_samples={req.max_eval_samples}",
        "--env_eval_freq=0",
        "--trackio.enable=false",
    ]
    if req.mixed_precision != "no":  # "no" is LeRobot's default; the YAML parser would read it as False
        argv.append(f"--accelerator.mixed_precision={req.mixed_precision}")
    return argv + list(req.extra_args)


_TRAIN_RE = re.compile(r"^step:\S+ smpl:\S+ ep:\S+ epch:([0-9.]+) loss:([0-9.]+)")
_EVAL_RE = re.compile(r"step (\d+): eval_loss=([0-9.]+)")


class LossLog(logging.Handler):
    """Collect LeRobot's train-loss and eval-loss log lines into a JSONL file.

    LeRobot prints the step rounded ('step:1K'), but logs exactly when step % log_freq == 0
    (lerobot_train.py), so the n-th train line is step n * log_freq. Train loss is the window average.
    """

    def __init__(self, path: Path, log_freq: int) -> None:
        super().__init__(level=logging.INFO)
        self.path, self.log_freq, self.n_train = path, log_freq, 0

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        row = None
        if (m := _EVAL_RE.search(msg)) is not None:
            row = {"kind": "val", "step": int(m.group(1)), "loss": float(m.group(2))}
        elif (m := _TRAIN_RE.search(msg)) is not None:
            self.n_train += 1
            row = {"kind": "train", "step": self.n_train * self.log_freq, "epochs": float(m.group(1)),
                   "loss": float(m.group(2))}
        if row is not None:
            row["t"] = time.time()
            with self.path.open("a") as f:
                f.write(json.dumps(row) + "\n")


def run_training(req: TrainRequest) -> Path:
    """Validate the request, write a manifest, and run LeRobot training with our three seams."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.scripts import lerobot_train as lt

    spec, splits = DatasetSpec.from_yaml(), load_splits()
    check_train_ids(req.train_ids, splits)
    val_ids = sorted(splits.val)
    assert_no_leakage(val_ids, splits.test)

    rename_map = yaml.safe_load((ROOT / "configs" / "dataset.yaml").read_text())["rename_map"]
    robot = load_robot_config(ROOT / req.robot_config)
    in_feats, out_feats = smolvla_features(robot, rename_map)
    stats = stats_for(req, spec, splits)
    ckpt = CheckpointSpec.from_yaml()
    backbone = pinned_backbone_path(ckpt)

    out = Path(req.output_dir)
    if out.exists():
        raise FileExistsError(f"{out} exists; LeRobot would refuse too. Pick a new output_dir.")
    side = out.parent / f"{out.name}_robotboot"  # our files live next to LeRobot's run dir
    side.mkdir(parents=True, exist_ok=False)
    argv = build_argv(req, spec, ckpt, backbone, rename_map)
    manifest = {
        "recipe_version": RECIPE_VERSION,
        "request": asdict(req) | {"train_ids": sorted(req.train_ids)},
        "n_train_episodes": len(req.train_ids),
        "val_ids": val_ids,
        "splits_sha256": file_sha256(SPLITS_PATH),
        "train_stats_sha256": file_sha256(STATS_PATH) if req.stats_source == "train_split" else None,
        "checkpoint": asdict(ckpt),
        "dataset": {"repo_id": spec.repo_id, "revision": spec.revision},
        "input_features": {k: list(v.shape) for k, v in in_feats.items()},
        "output_features": {k: list(v.shape) for k, v in out_feats.items()},
        "argv": argv,
        "environment": environment_info(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (side / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")

    def _datasets(cfg):
        """Our train/val episodes, each with TRAIN-only state/action stats."""
        from lerobot.datasets.factory import resolve_delta_timestamps

        # force_cache_sync: fetch exactly the files of these episodes. Without it, LeRobot 0.7.0 tries the
        # local cache first and, when the cache holds some parquet files but none with these episodes
        # (e.g. after a rollout loaded one other episode), `datasets` raises ValueError("... corresponds to
        # no data") which LeRobot's fallback (FileNotFoundError only) does not catch. Cached files are reused.
        delta = resolve_delta_timestamps(cfg.trainable_config, LeRobotDataset(
            spec.repo_id, revision=spec.revision, episodes=sorted(req.train_ids)[:1],
            force_cache_sync=True).meta, cfg.rename_map)
        common = dict(revision=spec.revision, delta_timestamps=delta, return_uint8=True, force_cache_sync=True,
                      tolerance_s=cfg.tolerance_s, video_backend=cfg.dataset.video_backend)
        train_ds = LeRobotDataset(spec.repo_id, episodes=sorted(req.train_ids), **common)
        val_ds = LeRobotDataset(spec.repo_id, episodes=val_ids, **common)
        for ds in (train_ds, val_ds):
            for k, v in stats.items():
                ds.meta.stats[k] = {s: t.numpy() for s, t in v.items()}
        got = set(int(e) for e in train_ds.episodes)
        if got != set(req.train_ids):
            raise RuntimeError("LeRobot opened a different set of training episodes than requested")
        check_train_ids(sorted(got), splits)
        manifest["n_train_frames"] = int(train_ds.num_frames)
        manifest["epochs_equivalent"] = req.steps * req.batch_size / train_ds.num_frames
        logging.info("robotboot: %d train episodes (%d frames), %d val episodes, stats=%s",
                     len(got), train_ds.num_frames, len(val_ids), req.stats_source)
        return train_ds, val_ds

    orig_make_policy = lt.make_policy

    def _make_policy(*, cfg, **kw):
        cfg.input_features = dict(in_feats)  # make_policy keeps input features that are already set
        policy = orig_make_policy(cfg=cfg, **kw)
        if {k: tuple(v.shape) for k, v in policy.config.output_features.items()} != \
                {k: tuple(v.shape) for k, v in out_feats.items()}:
            raise RuntimeError(f"unexpected output features {policy.config.output_features}")
        if req.policy_dtype == "float32":  # before LeRobot builds the optimizer (lerobot_train.py order)
            import torch

            policy = policy.to(torch.float32)
        return policy

    orig_processors = lt.make_pre_post_processors

    def _make_processors(*args, **kw):
        pre = dict(kw.get("preprocessor_overrides") or {})
        pre["tokenizer_processor"] = {"tokenizer_name": backbone}
        kw["preprocessor_overrides"] = pre
        return orig_processors(*args, **kw)

    handler = LossLog(side / "losses.jsonl", req.log_freq)
    orig_init_logging = lt.init_logging

    def _init_logging(*args, **kw):
        # LeRobot's init_logging clears the root logger's handlers (lerobot/utils/utils.py), so ours
        # is attached right after it.
        orig_init_logging(*args, **kw)
        logging.getLogger().addHandler(handler)

    try:
        with mock.patch.object(lt, "make_train_eval_datasets", _datasets), \
                mock.patch.object(lt, "make_policy", _make_policy), \
                mock.patch.object(lt, "make_pre_post_processors", _make_processors), \
                mock.patch.object(lt, "init_logging", _init_logging), \
                mock.patch.object(sys, "argv", argv):
            lt.main()
    finally:
        logging.getLogger().removeHandler(handler)
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (side / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return out


def best_val_step(losses_jsonl: Path, saved_steps: Sequence[int]) -> tuple[int, float]:
    """Step with the lowest VALIDATION loss among steps that have a checkpoint (never uses test)."""
    rows = [json.loads(l) for l in Path(losses_jsonl).read_text().splitlines() if l.strip()]
    val = {r["step"]: r["loss"] for r in rows if r["kind"] == "val" and r["step"] in set(saved_steps)}
    if not val:
        raise ValueError("no validation loss recorded at a saved step")
    step = min(val, key=lambda s: (val[s], s))
    return step, val[step]

"""Spec 05 offline (open-loop) evaluation harness, reused unchanged by Specs 06-07.

At every evaluation point (every `stride`-th frame of each held-out episode) the policy sees the
RECORDED observation (both cameras, state, instruction) and predicts an H-step action chunk, which is
compared with the RECORDED next H actions. This measures imitation fidelity, not task success.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from robotboot.data.ingest import DatasetSpec
from robotboot.data.splits import Splits, assert_no_leakage
from robotboot.eval.metrics import METRICS_VERSION, error_summary, gripper_sign_agreement, to_normalized
from robotboot.model import LoadedPolicy

ACTION, PAD = "action", "action_is_pad"


@dataclass(frozen=True)
class EvalConfig:
    """Fixed after Spec 05 (docs/metrics.md). Changing any field invalidates comparisons."""

    horizon: int = 50  # = SmolVLA chunk_size
    stride: int = 10  # evaluate frames 0, 10, 20, ... of every episode
    seed: int = 0
    batch_size: int = 4
    device: str = "mps"
    truncation: str = "mask_past_episode_end"
    metrics_version: int = METRICS_VERSION
    spaces: tuple[str, ...] = ("normalized", "raw")


@dataclass
class EvalResult:
    config: dict
    split: str
    episode_ids: list[int]
    metrics: dict  # space -> error_summary
    gripper_sign_agreement: float
    seconds: float
    seconds_per_chunk: float
    arrays: dict = field(repr=False, default_factory=dict)  # pred_raw, gt_raw, valid, episode, frame


def check_split(episode_ids: list[int], split: str, splits: Splits) -> None:
    """Refuse to evaluate anything outside the named split; never touch train for evaluation."""
    allowed = {"test": splits.test, "val": splits.val}.get(split)
    if allowed is None:
        raise ValueError(f"evaluation split must be 'test' or 'val', got {split!r}")
    outside = sorted(set(episode_ids) - set(allowed))
    if outside:
        raise ValueError(f"split={split!r} but episodes {outside[:10]} are not in it")
    assert_no_leakage(splits.train, episode_ids)


def eval_points(episode_index: np.ndarray, frame_index: np.ndarray, stride: int) -> np.ndarray:
    """Positions (rows of the subset dataset) whose frame_index is a multiple of stride."""
    return np.where(frame_index % stride == 0)[0]


def chunk_noise(seed: int, episode: int, frame: int, horizon: int, dim: int) -> torch.Tensor:
    """Sampling noise that depends only on (seed, episode, frame): batching cannot change results."""
    s = np.random.SeedSequence([seed, episode, frame]).generate_state(1, dtype=np.uint64)[0]
    g = torch.Generator().manual_seed(int(s) & 0x7FFF_FFFF_FFFF_FFFF)
    return torch.randn(horizon, dim, generator=g)


def _sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def open_eval_dataset(spec: DatasetSpec, episode_ids: list[int], horizon: int):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    probe = LeRobotDataset(spec.repo_id, revision=spec.revision, episodes=sorted(episode_ids)[:1])
    fps = probe.fps
    return LeRobotDataset(spec.repo_id, revision=spec.revision, episodes=sorted(episode_ids),
                          delta_timestamps={ACTION: [k / fps for k in range(horizon)]})


@torch.no_grad()
def predict(loaded: LoadedPolicy, items: list[dict], noise: torch.Tensor, device: str) -> torch.Tensor:
    """Raw-unit action chunks [B, H, D] for a list of dataset items (recorded observations)."""
    obs_keys = [k for k in items[0] if k.startswith("observation.")]
    batch = {k: torch.stack([it[k] for it in items]) for k in obs_keys}
    batch["task"] = [it["task"] for it in items]
    b = loaded.preprocessor(batch)
    chunk = loaded.policy.predict_action_chunk(b, noise=noise.to(device))
    return loaded.postprocessor(chunk).float().cpu()


def evaluate(loaded: LoadedPolicy, spec: DatasetSpec, episode_ids: list[int], cfg: EvalConfig, *,
             split: str, splits: Splits, stats: dict, ds=None, progress: bool = True) -> EvalResult:
    check_split(episode_ids, split, splits)
    loaded.policy.eval()
    ds = ds if ds is not None else open_eval_dataset(spec, episode_ids, cfg.horizon)
    cols = ds.hf_dataset.select_columns(["episode_index", "frame_index"]).with_format("numpy")[:]
    ep_col, fr_col = np.asarray(cols["episode_index"]), np.asarray(cols["frame_index"])
    if set(np.unique(ep_col).tolist()) != set(episode_ids):
        raise RuntimeError("dataset subset does not contain exactly the requested episodes")
    pts = eval_points(ep_col, fr_col, cfg.stride)
    max_dim = loaded.config.max_action_dim
    preds, gts, valids, eps, frs = [], [], [], [], []
    t0 = time.time()
    model_s = 0.0
    for i in range(0, len(pts), cfg.batch_size):
        idx = pts[i : i + cfg.batch_size]
        items = [ds[int(j)] for j in idx]
        noise = torch.stack([chunk_noise(cfg.seed, int(ep_col[j]), int(fr_col[j]), cfg.horizon, max_dim) for j in idx])
        _sync(cfg.device)
        t1 = time.time()
        p = predict(loaded, items, noise, cfg.device)
        _sync(cfg.device)
        model_s += time.time() - t1
        preds.append(p.numpy())
        gts.append(torch.stack([it[ACTION] for it in items]).float().numpy())
        valids.append(~torch.stack([it[PAD] for it in items]).numpy())
        eps.append(ep_col[idx])
        frs.append(fr_col[idx])
        if progress and (i // cfg.batch_size) % 20 == 0:
            print(f"  {i + len(idx)}/{len(pts)} chunks, {time.time() - t0:.0f}s", flush=True)
    pred, gt = np.concatenate(preds), np.concatenate(gts)
    valid, ep, fr = np.concatenate(valids), np.concatenate(eps), np.concatenate(frs)
    mean = stats[ACTION]["mean"].numpy()
    std = stats[ACTION]["std"].numpy()
    metrics = {}
    if "raw" in cfg.spaces:
        metrics["raw"] = error_summary(pred, gt, valid, ep)
    if "normalized" in cfg.spaces:
        metrics["normalized"] = error_summary(to_normalized(pred, mean, std), to_normalized(gt, mean, std), valid, ep)
    return EvalResult(
        config=asdict(cfg), split=split, episode_ids=sorted(episode_ids), metrics=metrics,
        gripper_sign_agreement=gripper_sign_agreement(pred, gt, valid, spec.gripper_action_index),
        seconds=time.time() - t0, seconds_per_chunk=model_s / len(pts),
        arrays={"pred_raw": pred, "gt_raw": gt, "valid": valid, "episode": ep, "frame": fr},
    )


@torch.no_grad()
def measure_latency(loaded: LoadedPolicy, item: dict, device: str, n_warmup: int = 3, n: int = 30) -> dict:
    """Warm per-chunk latency, batch 1, realistic call: preprocess -> predict chunk -> postprocess."""
    times = []
    for i in range(n_warmup + n):
        noise = chunk_noise(0, 0, i, loaded.config.chunk_size, loaded.config.max_action_dim)[None]
        _sync(device)
        t = time.time()
        predict(loaded, [item], noise, device)
        _sync(device)
        if i >= n_warmup:
            times.append(time.time() - t)
    t = np.array(times)
    return {"n": n, "warmup": n_warmup, "p50_s": float(np.percentile(t, 50)), "p95_s": float(np.percentile(t, 95)),
            "mean_s": float(t.mean()), "device": device, "batch_size": 1}

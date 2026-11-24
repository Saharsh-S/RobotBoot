"""Spec 01 steps 10-11: one inference call through the official processors, then latency.

The input batch is SYNTHETIC (random images/state, fixed instruction) with the shapes the
checkpoint declares in its config. Its outputs are meaningless as actions; this script only
proves the pipeline runs and measures timing. Writes docs/latency_baseline.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from robotboot.model import CheckpointSpec, LoadedPolicy, load_policy, stats_coverage
from robotboot.repro import environment_info, set_seed

DOCS = Path(__file__).resolve().parents[1] / "docs"
TASK = "Pick up the cube and place it in the box."  # synthetic instruction


def synthetic_observation(loaded: LoadedPolicy, seed: int) -> dict[str, Any]:
    """Unbatched observation matching the checkpoint's declared input_features.

    Images: float32 in [0, 1], (C, H, W) — the format LeRobot datasets yield and that
    prepare_images() expects (modeling_smolvla.py:385-413). State: float32 (state_dim,).
    """
    g = torch.Generator().manual_seed(seed)
    obs: dict[str, Any] = {}
    for key, feat in loaded.config.input_features.items():
        if key.startswith("observation.images."):
            obs[key] = torch.rand(tuple(feat.shape), generator=g, dtype=torch.float32)
        elif key == "observation.state":
            obs[key] = torch.randn(tuple(feat.shape), generator=g, dtype=torch.float32)
        else:
            raise KeyError(f"Unexpected input feature {key}; update this script.")
    obs["task"] = TASK
    return obs


def describe(batch: dict[str, Any]) -> dict[str, str]:
    """key -> 'shape dtype device' (or the python type for non-tensors)."""
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = f"{tuple(v.shape)} {v.dtype} {v.device}"
        else:
            out[k] = f"{type(v).__name__}: {v!r}"[:120]
    return out


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def infer(loaded: LoadedPolicy, obs: dict[str, Any], device: str) -> tuple[torch.Tensor, float, float]:
    """Full call: preprocess -> predict_action_chunk -> postprocess.

    Returns (actions, end_to_end_seconds, model_only_seconds).
    """
    t0 = time.perf_counter()
    batch = loaded.preprocessor(dict(obs))
    sync(device)
    t1 = time.perf_counter()
    chunk = loaded.policy.predict_action_chunk(batch)
    sync(device)
    t2 = time.perf_counter()
    actions = loaded.postprocessor(chunk)
    t3 = time.perf_counter()
    return actions, t3 - t0, t2 - t1


def pct(xs: list[float], q: float) -> float:
    """Percentile with numpy's default linear interpolation (q in [0, 100])."""
    return float(np.percentile(xs, q))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--timed", type=int, default=30)
    args = parser.parse_args()

    set_seed(args.seed)
    t_load = time.perf_counter()
    loaded = load_policy(CheckpointSpec.from_yaml(), device=args.device)
    load_s = time.perf_counter() - t_load
    obs = synthetic_observation(loaded, args.seed)

    coverage = stats_coverage(loaded)
    print("== normalization stats coverage (False = feature passes through UN-normalized)")
    for step, cov in coverage.items():
        print(f"  {step}: {cov}")
    if not all(all(c.values()) for c in coverage.values()):
        print("  WARNING: output actions are NOT in joint units; see docs/model_io.md#normalization")

    print("== raw observation (synthetic)")
    for k, v in describe(obs).items():
        print(f"  {k}: {v}")
    batch = loaded.preprocessor(dict(obs))
    print("== after preprocessor")
    for k, v in describe(batch).items():
        print(f"  {k}: {v}")

    # Cold call (first inference after load), timed separately.
    actions, cold_e2e, cold_model = infer(loaded, obs, args.device)
    cfg = loaded.config
    expected = (1, cfg.chunk_size, cfg.output_features["action"].shape[0])
    print("== output (after postprocessor)")
    print(f"  action chunk: {tuple(actions.shape)} {actions.dtype} {actions.device}; expected {expected}")
    assert tuple(actions.shape) == expected, "action chunk shape mismatch"
    assert torch.isfinite(actions).all(), "non-finite actions"

    for _ in range(args.warmup):
        infer(loaded, obs, args.device)
    e2e, model = [], []
    for _ in range(args.timed):
        _, a, b = infer(loaded, obs, args.device)
        e2e.append(a)
        model.append(b)

    def summary(xs: list[float]) -> dict[str, float]:
        return {
            "p50_s": round(statistics.median(xs), 4),
            "p95_s": round(pct(xs, 95), 4),
            "mean_s": round(statistics.mean(xs), 4),
            "min_s": round(min(xs), 4),
            "max_s": round(max(xs), 4),
        }

    result = {
        "label": "measured",
        "what": "one action-chunk prediction per call, batch size 1, synthetic input",
        "device": args.device,
        "dtype_note": "weights as stored in checkpoint (bf16 VLM/expert, fp32 projections)",
        "num_denoising_steps": cfg.num_steps,
        "chunk_size": cfg.chunk_size,
        "cameras": [k for k in obs if k.startswith("observation.images.")],
        "image_shape_in": list(cfg.input_features["observation.images.camera1"].shape),
        "warmup_calls": args.warmup,
        "timed_calls": args.timed,
        "load_seconds_excluding_download": round(load_s, 2),
        "normalization_stats_coverage": coverage,
        "cold_call": {"end_to_end_s": round(cold_e2e, 4), "model_only_s": round(cold_model, 4)},
        "end_to_end": summary(e2e),
        "model_only": summary(model),
        "environment": environment_info(),
        "checkpoint": CheckpointSpec.from_yaml().__dict__,
        "caveats": [
            "Measured on a laptop with other applications running; memory pressure/swap varies.",
            "Synthetic input; real input differs only in pixel/state values, not shapes.",
            "Checkpoint ships no stats for observation.state/action, so normalization is a no-op;"
            " output values are not in joint units (see normalization_stats_coverage).",
        ],
    }
    out = DOCS / "latency_baseline.json"
    out.write_text(json.dumps(result, indent=2, default=list) + "\n")
    print(json.dumps({k: result[k] for k in ("cold_call", "end_to_end", "model_only")}, indent=2))
    print(f"-> wrote {out}")


if __name__ == "__main__":
    main()

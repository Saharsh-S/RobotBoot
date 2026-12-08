"""Compare two offline evaluations made with the frozen Spec 05 harness (Specs 06-07).

Comparison rule (fixed, documented in docs/metrics.md "Comparing runs"):
a difference between two checkpoints counts as real only if BOTH
  1. the paired per-episode 95 % bootstrap interval of (run - base) excludes 0, and
  2. |delta| > 2 x the seed noise floor (std of normalized MAE across 5 sampling seeds, Spec 05).
Paired = the same test episodes, same evaluation points, same sampling seed.
"""

from __future__ import annotations

import numpy as np

N_BOOT = 10_000
BOOT_SEED = 0
FLOOR_MULT = 2.0


def paired_bootstrap(base: dict[str, float], run: dict[str, float], n_boot: int = N_BOOT,
                     seed: int = BOOT_SEED) -> dict:
    """Mean of per-episode (run - base) with a 95 % percentile bootstrap interval over episodes."""
    if set(base) != set(run):
        raise ValueError("runs were evaluated on different episodes; they cannot be paired")
    keys = sorted(base, key=int)
    d = np.array([run[k] - base[k] for k in keys], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean_delta": float(d.mean()), "ci95": [float(lo), float(hi)], "n_episodes": len(d),
            "n_improved": int((d < 0).sum()), "n_worse": int((d > 0).sum())}


def verdict(delta: float, ci95: list[float], floor_std: float) -> str:
    """'better' / 'worse' only when the interval excludes 0 AND the size beats 2 x noise floor."""
    outside_zero = ci95[1] < 0 or ci95[0] > 0
    big = abs(delta) > FLOOR_MULT * floor_std
    if outside_zero and big:
        return "better" if delta < 0 else "worse"
    return "no detectable difference"


def compare(base: dict, run: dict) -> dict:
    """Base and run are metrics.json documents from scripts/eval.py on the same split."""
    if base["split"] != run["split"]:
        raise ValueError("different evaluation splits")
    floor = base["noise_floor"]["per_space"]["normalized"]["mae"]["std"]
    out: dict = {"split": base["split"], "noise_floor_std_normalized_mae": floor,
                 "rule": f"95% paired bootstrap CI excludes 0 AND |delta| > {FLOOR_MULT} x noise floor"}
    summary = {}
    for space in ("normalized", "raw"):
        for metric in ("mae", "mse"):
            b = base["metrics"][space][metric]["overall_episode_mean"]
            r = run["metrics"][space][metric]["overall_episode_mean"]
            summary[f"{space}_{metric}"] = {"base": b, "run": r, "delta": r - b,
                                            "rel": (r - b) / b if b else float("nan")}
    out["summary"] = summary
    pb = paired_bootstrap(base["metrics"]["normalized"]["mae"]["per_episode"],
                          run["metrics"]["normalized"]["mae"]["per_episode"])
    out["paired_normalized_mae"] = pb | {"verdict": verdict(pb["mean_delta"], pb["ci95"], floor)}
    bd = np.array(base["metrics"]["normalized"]["mae"]["per_dim_episode_mean"])
    rd = np.array(run["metrics"]["normalized"]["mae"]["per_dim_episode_mean"])
    out["per_dim_normalized_mae"] = {"base": bd.tolist(), "run": rd.tolist(), "delta": (rd - bd).tolist()}
    bp = np.array(base["metrics"]["normalized"]["mae"]["per_position_pooled"])
    rp = np.array(run["metrics"]["normalized"]["mae"]["per_position_pooled"])
    out["per_position_normalized_mae"] = {"base": bp.tolist(), "run": rp.tolist(), "delta": (rp - bp).tolist()}
    # Regression check (Spec 06 step 8): any dim or chunk position worse by more than 2 x the floor.
    out["regressions"] = {
        "dims": [int(i) for i in np.where(rd - bd > FLOOR_MULT * floor)[0]],
        "positions": [int(i) + 1 for i in np.where(rp - bp > FLOOR_MULT * floor)[0]],
    }
    out["gripper_sign_agreement"] = {"base": base["gripper_sign_agreement"], "run": run["gripper_sign_agreement"]}
    ref = base.get("reference_constant_mean")
    if ref:
        out["reference_constant_mean_normalized_mae"] = ref["normalized"]["mae"]["overall_episode_mean"]
    return out

"""Aggregate the demo-count experiment (Spec 07): per-run rows -> per-condition summary.

Pre-registered reporting (experiments/demo_efficiency/config.yaml): mean, std, min, max over chains;
two conditions are only called different when their min-max ranges do not overlap.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

SUMMARY_METRICS = ("normalized_mae", "raw_mae", "normalized_mse", "raw_mse", "gripper_sign_agreement",
                   "val_minus_train_loss", "wall_hours", "epochs_equivalent", "rollout_success_rate")


def _stats(xs: Sequence[float]) -> dict:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
    return {"n": len(xs), "mean": m, "std": sd, "min": min(xs), "max": max(xs)}


def summarize(rows: list[dict]) -> list[dict]:
    """One dict per demos_per_task with _stats for each metric (std = sample std, n-1)."""
    out = []
    for n in sorted({r["demos_per_task"] for r in rows}):
        sel = [r for r in rows if r["demos_per_task"] == n]
        out.append({"demos_per_task": n, "n_runs": len(sel),
                    **{m: _stats([r.get(m) for r in sel]) for m in SUMMARY_METRICS}})
    return out


def step_changes(summary: list[dict], metric: str = "normalized_mae") -> list[dict]:
    """Change between consecutive conditions, with whether their min-max ranges overlap."""
    out = []
    for a, b in zip(summary, summary[1:]):
        sa, sb = a[metric], b[metric]
        if not sa["n"] or not sb["n"]:
            continue
        overlap = not (sb["max"] < sa["min"] or sb["min"] > sa["max"])
        out.append({"from": a["demos_per_task"], "to": b["demos_per_task"], "metric": metric,
                    "mean_change": sb["mean"] - sa["mean"],
                    "range_from": [sa["min"], sa["max"]], "range_to": [sb["min"], sb["max"]],
                    "ranges_overlap": overlap,
                    "claim": "no claim of a difference" if overlap else ("lower" if sb["mean"] < sa["mean"] else "higher")})
    return out


def overfit_gap(losses: list[dict], step: int) -> float | None:
    """Validation loss at `step` minus the train-loss window logged at or just before it."""
    val = [r["loss"] for r in losses if r["kind"] == "val" and r["step"] == step]
    tr = [r for r in losses if r["kind"] == "train" and r["step"] <= step]
    if not val or not tr:
        return None
    return val[0] - max(tr, key=lambda r: r["step"])["loss"]

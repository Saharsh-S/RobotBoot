"""Spec 10: registry of the artifacts the dashboard shows, and loaders that never invent data.

Every loader returns either `Present(data, path)` or `Missing(path, produced_by)`. The dashboard
renders `Missing` as "Not yet run - produced by Spec XX". Paths are under results/, reports/,
experiments/ or configs/ (plus PROJECT_STATUS.md for the overview); nothing here computes a result.
No Streamlit import: tests use this module directly.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Artifact:
    key: str
    path: str  # relative to the repo root
    kind: str  # json | jsonl | csv | md | yaml | png
    spec: str  # which spec produces it
    section: str


@dataclass
class Present:
    data: Any
    path: str

    ok = True


@dataclass
class Missing:
    path: str
    spec: str
    reason: str = "file not found"

    ok = False

    def message(self) -> str:
        return f"Not yet run — produced by Spec {self.spec} (`{self.path}`: {self.reason})"


A = Artifact
REGISTRY: dict[str, Artifact] = {a.key: a for a in [
    A("status", "PROJECT_STATUS.md", "md", "00", "overview"),
    A("readme", "README.md", "md", "11", "overview"),
    A("robot_libero", "configs/robots/libero_panda.yaml", "yaml", "04", "compat"),
    A("robot_so101", "configs/robots/so101_follower.yaml", "yaml", "04", "compat"),
    A("compat_libero_panda", "reports/compat_libero_panda.json", "json", "04", "compat"),
    A("compat_so101_follower", "reports/compat_so101_follower.json", "json", "04", "compat"),
    A("dataset_cfg", "configs/dataset.yaml", "yaml", "02", "dataset"),
    A("dataset_inspection", "reports/dataset_inspection.json", "json", "02", "dataset"),
    A("validation", "reports/validation_report.json", "json", "03", "validation"),
    A("validation_summary", "reports/validation_summary.md", "md", "03", "validation"),
    A("fig_sync", "reports/figures/validation/sync_offsets.png", "png", "03", "validation"),
    A("fig_issues", "reports/figures/validation/issues_per_rule.png", "png", "03", "validation"),
    A("recipe", "docs/training_recipe.md", "md", "06", "adaptation"),
    A("losses", "results/finetune_full/training/losses.jsonl", "jsonl", "06", "adaptation"),
    A("selection", "results/finetune_full/training/selection.json", "json", "06", "adaptation"),
    A("plan", "results/finetune_full/training/plan.json", "json", "06", "adaptation"),
    A("manifest", "results/finetune_full/training/manifest.json", "json", "06", "adaptation"),
    A("baseline_metrics", "results/baseline/metrics.json", "json", "05", "evaluation"),
    A("finetuned_metrics", "results/finetune_full/metrics.json", "json", "06", "evaluation"),
    A("comparison", "results/finetune_full/comparison.json", "json", "06", "evaluation"),
    A("baseline_rollouts", "results/baseline/rollouts.json", "json", "05", "evaluation"),
    A("finetuned_rollouts", "results/finetune_full/rollouts.json", "json", "06", "evaluation"),
    A("de_config", "experiments/demo_efficiency/config.yaml", "yaml", "07", "demo_efficiency"),
    A("de_results", "experiments/demo_efficiency/results.csv", "csv", "07", "demo_efficiency"),
    A("de_summary", "experiments/demo_efficiency/summary.csv", "csv", "07", "demo_efficiency"),
    A("de_report", "reports/demo_efficiency.md", "md", "07", "demo_efficiency"),
    A("fig_de_mae", "reports/figures/demo_efficiency/mae_vs_n.png", "png", "07", "demo_efficiency"),
    A("fig_de_success", "reports/figures/demo_efficiency/success_vs_n.png", "png", "07", "demo_efficiency"),
    A("fig_de_gap", "reports/figures/demo_efficiency/gap_vs_n.png", "png", "07", "demo_efficiency"),
    A("fig_de_wall", "reports/figures/demo_efficiency/wall_vs_n.png", "png", "07", "demo_efficiency"),
    A("fig_de_dims", "reports/figures/demo_efficiency/per_dim_vs_n.png", "png", "07", "demo_efficiency"),
    A("fig_de_val", "reports/figures/demo_efficiency/val_loss_curves.png", "png", "07", "demo_efficiency"),
    A("op_metrics", "results/outcome_predictor/metrics.json", "json", "08", "extensions"),
    A("op_report", "reports/outcome_predictor.md", "md", "08", "extensions"),
    A("fig_op_auroc", "reports/figures/outcome_predictor/auroc_vs_magnitude.png", "png", "08", "extensions"),
    A("fig_op_pred", "reports/figures/outcome_predictor/pred_vs_actual.png", "png", "08", "extensions"),
    A("control_metrics", "results/control/metrics.json", "json", "08B", "extensions"),
    A("timing_report", "reports/timing_budget.md", "md", "08B", "extensions"),
    A("control_report", "reports/control_layer.md", "md", "08B", "extensions"),
    A("fig_control", "reports/figures/control/smoothness_lag_tracking.png", "png", "08B", "extensions"),
    A("fig_control_example", "reports/figures/control/example_trajectory.png", "png", "08B", "extensions"),
    A("planner_trace", "reports/planner_trace.jsonl", "jsonl", "09", "extensions"),
    A("planner_summary", "results/planner/replay_summary.json", "json", "09", "extensions"),
    A("skills", "configs/skills.yaml", "yaml", "09", "extensions"),
]}


def _read(path: Path, kind: str) -> Any:
    if kind == "json":
        return json.loads(path.read_text())
    if kind == "jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if kind == "csv":
        with path.open(newline="") as f:
            return list(csv.DictReader(f))
    if kind == "yaml":
        return yaml.safe_load(path.read_text())
    if kind == "md":
        return path.read_text()
    if kind == "png":
        return path.read_bytes()
    raise ValueError(f"unknown kind {kind}")


def load(key: str, root: Path = ROOT) -> Present | Missing:
    a = REGISTRY[key]
    p = root / a.path
    if not p.exists():
        return Missing(a.path, a.spec)
    try:
        data = _read(p, a.kind)
    except Exception as e:  # unreadable file: say so, never substitute values
        return Missing(a.path, a.spec, f"unreadable: {type(e).__name__}: {e}")
    if a.kind in ("csv", "jsonl") and not data:
        return Missing(a.path, a.spec, "file is empty")
    return Present(data, a.path)


def section_keys(section: str) -> list[str]:
    return [k for k, a in REGISTRY.items() if a.section == section]


def status(root: Path = ROOT) -> dict[str, bool]:
    """key -> present?"""
    return {k: (root / a.path).exists() for k, a in REGISTRY.items()}


def markdown_section(md: str, heading: str) -> str | None:
    """Text of the `## <heading>` section (up to the next `## `), or None."""
    out, on = [], False
    for line in md.splitlines():
        if line.startswith("## "):
            if on:
                break
            on = line[3:].strip().lower().startswith(heading.lower())
            continue
        if on:
            out.append(line)
    return "\n".join(out).strip() or None

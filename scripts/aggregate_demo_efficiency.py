"""Spec 07: collect every run, write results.csv / summary.csv, figures and reports/demo_efficiency.md.

  python scripts/aggregate_demo_efficiency.py

Reads: results/baseline/ (N = 0), results/demo_efficiency/<run>/{metrics,rollouts}.json (eval output),
outputs/demo_efficiency/<run>/{selection,manifest,wall}.json + losses.jsonl (Kaggle training output).
Only runs that exist are reported; missing ones are listed as missing, never filled in.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robotboot.eval.aggregate import overfit_gap, step_changes, summarize  # noqa: E402

EXP = ROOT / "experiments" / "demo_efficiency"
FIG = ROOT / "reports" / "figures" / "demo_efficiency"
BLUE, INK2, GRID, ORANGE = "#2a78d6", "#52514e", "#e4e3df", "#d9711c"
NAMES = ["Δx", "Δy", "Δz", "Δrx", "Δry", "Δrz", "gripper"]
plt.rcParams.update({"axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 8, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb"})


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def success_rate(doc) -> float | None:
    if not doc or doc.get("smoke_test"):
        return None
    ov = doc.get("overall") or {}
    n, k = ov.get("n_episodes"), ov.get("n_success")
    return k / n if n else None


def metric_row(m: dict) -> dict:
    s = m["summary_episode_mean"]
    return {"normalized_mae": s["normalized"]["mae"], "raw_mae": s["raw"]["mae"],
            "normalized_mse": s["normalized"]["mse"], "raw_mse": s["raw"]["mse"],
            "gripper_sign_agreement": m["gripper_sign_agreement"],
            "per_dim_normalized_mae": m["metrics"]["normalized"]["mae"]["per_dim_episode_mean"]}


def collect(cfg: dict) -> tuple[list[dict], list[str]]:
    base = load(ROOT / "results" / "baseline" / "metrics.json")
    rows, missing = [], []
    if base:
        rows.append({"run_id": "baseline", "demos_per_task": 0, "chain": None, "train_episodes": 0,
                     **metric_row(base), "rollout_success_rate": success_rate(load(ROOT / "results/baseline/rollouts.json"))})
    for n in cfg["conditions"]["demos_per_task"]:
        if n == 0:
            continue
        for s in cfg["seeds"]["chains"]:
            rid = f"n{n:02d}_s{s}"
            m = load(ROOT / "results" / "demo_efficiency" / rid / "metrics.json")
            # run records: tracked copy under results/ (written by scripts/process_spec07_zip.sh), else outputs/
            tdir = ROOT / "results" / "demo_efficiency" / rid / "training"
            if not (tdir / "selection.json").exists():
                tdir = ROOT / "outputs" / "demo_efficiency" / rid
            sel, man, wall = load(tdir / "selection.json"), load(tdir / "manifest.json"), load(tdir / "wall.json")
            if m is None or sel is None:
                missing.append(rid)
                continue
            losses = [json.loads(l) for l in (tdir / "losses.jsonl").read_text().splitlines() if l.strip()] \
                if (tdir / "losses.jsonl").exists() else []
            rows.append({"run_id": rid, "demos_per_task": n, "chain": s,
                         "train_episodes": man["n_train_episodes"] if man else None,
                         **metric_row(m),
                         "selected_step": sel["best_step"], "best_val_loss": sel["best_val_loss"],
                         "val_minus_train_loss": overfit_gap(losses, sel["best_step"]),
                         "epochs_equivalent": (man or {}).get("epochs_equivalent"),
                         "wall_hours": wall["wall_seconds"] / 3600 if wall else None,
                         "gpu": ((man or {}).get("environment") or {}).get("gpu"),
                         "recipe_version": (man or {}).get("recipe_version"),
                         "rollout_success_rate": success_rate(load(ROOT / "results/demo_efficiency" / rid / "rollouts.json"))})
    return rows, missing


def xpos(ns):
    """Even spacing for the conditions, labelled with their real values (log-like axis)."""
    order = sorted(set(ns))
    return {n: i for i, n in enumerate(order)}, order


def fig_metric(rows, summary, key, ylabel, fname, base_floor=None):
    have = [r for r in rows if r.get(key) is not None]
    if not have:
        return None
    pos, order = xpos([r["demos_per_task"] for r in have])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    sm = [s for s in summary if s[key]["n"] and s["demos_per_task"] in pos]
    x = [pos[s["demos_per_task"]] for s in sm]
    ax.fill_between(x, [s[key]["min"] for s in sm], [s[key]["max"] for s in sm], color=BLUE, alpha=0.15,
                    label="min–max over chains")
    ax.plot(x, [s[key]["mean"] for s in sm], color=BLUE, lw=2, label="mean")
    for r in have:
        ax.plot(pos[r["demos_per_task"]], r[key], "o", color=INK2, ms=3)
    if base_floor is not None:
        b, f = base_floor
        ax.axhline(b, color=ORANGE, lw=1, ls="--", label="pretrained baseline (N=0)")
        ax.axhspan(b - 2 * f, b + 2 * f, color=ORANGE, alpha=0.12, label="baseline ± 2 × noise floor")
    ax.set_xticks(range(len(order)), [str(n) for n in order])
    ax.set_xlabel("demos per task (N)")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / fname, dpi=110)
    plt.close(fig)
    return f"figures/demo_efficiency/{fname}"


def fig_per_dim(rows):
    if not rows:
        return None
    pos, order = xpos([r["demos_per_task"] for r in rows])
    fig, axes = plt.subplots(1, 7, figsize=(14, 2.4), sharey=True)
    for d, ax in enumerate(axes):
        for n in order:
            v = [r["per_dim_normalized_mae"][d] for r in rows if r["demos_per_task"] == n]
            ax.plot([pos[n]] * len(v), v, "o", color=INK2, ms=2.5)
            ax.plot(pos[n], np.mean(v), "_", color=BLUE, ms=12, mew=2)
        ax.set_title(NAMES[d])
        ax.set_xticks(range(len(order)), [str(n) for n in order])
    axes[0].set_ylabel("normalized MAE (test)")
    fig.tight_layout()
    fig.savefig(FIG / "per_dim_vs_n.png", dpi=110)
    plt.close(fig)
    return "figures/demo_efficiency/per_dim_vs_n.png"


def fig_val_curves(cfg):
    """Validation loss vs training step for every run (one colour per condition): shows where each N overfits."""
    fig, ax = plt.subplots(figsize=(6, 3.2))
    cols = {5: "#d9711c", 10: "#8a5cc2", 25: "#2a78d6", 34: "#1d9a6c"}
    any_run = False
    for n in cfg["conditions"]["demos_per_task"]:
        for s in cfg["seeds"]["chains"]:
            p = ROOT / "results" / "demo_efficiency" / f"n{n:02d}_s{s}" / "training" / "losses.jsonl"
            if n == 0 or not p.exists():
                continue
            v = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
            v = [r for r in v if r["kind"] == "val"]
            ax.plot([r["step"] for r in v], [r["loss"] for r in v], color=cols.get(n, INK2), lw=1, alpha=0.8,
                    label=f"N = {n}" if s == cfg["seeds"]["chains"][0] else None)
            any_run = True
    if not any_run:
        plt.close(fig)
        return None
    for x in range(1000, 6001, 1000):
        ax.axvline(x, color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel("training step (grey lines: saved checkpoints)")
    ax.set_ylabel("validation loss")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "val_loss_curves.png", dpi=110)
    plt.close(fig)
    return "figures/demo_efficiency/val_loss_curves.png"


def rollout_table(rows) -> list[str]:
    """Per-run success counts with the Wilson 95 % CI stored by the rollout harness."""
    out = ["| run | selected step | normalized MAE | successes / 100 | 95 % CI (%) |", "|---|---|---|---|---|"]
    for r in rows:
        if r["demos_per_task"] == 0:
            continue
        doc = load(ROOT / "results" / "demo_efficiency" / r["run_id"] / "rollouts.json")
        ov = (doc or {}).get("overall") or {}
        ci = ov.get("pc_success_ci95")
        out.append(f"| {r['run_id']} | {r.get('selected_step')} | {r['normalized_mae']:.4f} | "
                   + (f"{ov['n_success']} / {ov['n_episodes']} | {ci[0]:.1f}–{ci[1]:.1f} |" if ci else "not yet run | — |"))
    return out


def fmt(st, nd=4, total=None):
    """mean ± std [min, max]; marks a cell that covers fewer runs than its row (e.g. rollouts still missing)."""
    if not st["n"]:
        return "—"
    if st["n"] == 1:
        out = f"{st['mean']:.{nd}f}"
    else:
        out = f"{st['mean']:.{nd}f} ± {st['std']:.{nd}f} [{st['min']:.{nd}f}, {st['max']:.{nd}f}]"
    return out + (f" (n = {st['n']} of {total})" if total and st["n"] < total else "")


def main() -> None:
    cfg_path = EXP / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    rows, missing = collect(cfg)
    summary = summarize(rows)
    cols = ["run_id", "demos_per_task", "chain", "train_episodes", "normalized_mae", "raw_mae", "normalized_mse",
            "raw_mse", "gripper_sign_agreement", "selected_step", "best_val_loss", "val_minus_train_loss",
            "epochs_equivalent", "wall_hours", "gpu", "rollout_success_rate"]
    with (EXP / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with (EXP / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["demos_per_task", "n_runs", "metric", "mean", "std", "min", "max"])
        for s in summary:
            for k, st in s.items():
                if isinstance(st, dict):
                    w.writerow([s["demos_per_task"], s["n_runs"], k, st["mean"], st["std"], st["min"], st["max"]])
    base = load(ROOT / "results" / "baseline" / "metrics.json")
    floor = base["noise_floor"]["per_space"]["normalized"]["mae"]["std"] if base else None
    bl = (base["summary_episode_mean"]["normalized"]["mae"], floor) if base else None
    figs = {"mae": fig_metric(rows, summary, "normalized_mae", "test normalized MAE", "mae_vs_n.png", bl),
            "success": fig_metric(rows, summary, "rollout_success_rate", "LIBERO sim success rate", "success_vs_n.png"),
            "gap": fig_metric(rows, summary, "val_minus_train_loss", "val − train loss at selected step", "gap_vs_n.png"),
            "wall": fig_metric(rows, summary, "wall_hours", "training wall time (h)", "wall_vs_n.png"),
            "dims": fig_per_dim(rows), "val_curves": fig_val_curves(cfg)}
    ch = step_changes(summary)
    trained = [r for r in rows if r["demos_per_task"] > 0]
    cfg_hash = hashlib.sha256(cfg_path.read_bytes()).hexdigest()[:12]
    recipe = cfg["recipe"]["recipe_version"]
    off_recipe = [r["run_id"] for r in trained if r.get("recipe_version") != recipe]
    no_roll = [r["run_id"] for r in trained if r.get("rollout_success_rate") is None]
    L = ["# Demo-count experiment: how many demonstrations does the new robot need?", "",
         f"Pre-registered in `experiments/demo_efficiency/config.yaml` (sha256 `{cfg_hash}…`). "
         "All numbers **measured**. Offline numbers are open-loop action error on the frozen TEST split, "
         "**not task success**; success comes only from LIBERO simulation rollouts.", "",
         f"**Runs reported:** {len(trained)} of {len(cfg['seeds']['chains']) * (len(cfg['conditions']['demos_per_task']) - 1)} trained runs"
         + (f"; missing: {', '.join(missing)}." if missing else ".")
         + (f" Without rollouts yet: {', '.join(no_roll)}." if no_roll else ""), "",
         "## Question and hypothesis", "", cfg["question"].strip(), "", f"Hypothesis: {cfg['hypothesis'].strip()}", "",
         "## Setup", "",
         "- Conditions: " + ", ".join(str(n) for n in cfg["conditions"]["demos_per_task"]) + " demos per task "
         "(× 10 tasks); 34 is the most every task can supply. N = 0 is the pretrained baseline.",
         "- 3 nested chains (seeds 0, 1, 2): within a chain the 5-demo set ⊂ 10 ⊂ 25 ⊂ 34. Train seed = 1000 + chain.",
         f"- Recipe v{recipe} (`docs/training_recipe.md`), identical for every run: same steps (fixed compute), so smaller "
         "subsets see more epochs. Checkpoint = lowest validation loss. Train-split normalization stats."
         + (f" **Runs whose manifest records another recipe version: {', '.join(off_recipe)}.**" if off_recipe
            else " Every reported run's manifest records this recipe version."),
         "- Evaluation: Spec 05 harness, EvalConfig v1, MPS, seed 0; rollouts protocol v1.", "",
         "## Results per condition (mean ± std [min, max] over chains)", "",
         "| N / task | runs | normalized MAE | raw MAE | sim success | val − train loss | epochs | wall h |",
         "|---|---|---|---|---|---|---|---|"]
    for s in summary:
        L.append(f"| {s['demos_per_task']} | {s['n_runs']} | {fmt(s['normalized_mae'])} | {fmt(s['raw_mae'])} | "
                 f"{fmt(s['rollout_success_rate'], 2, s['n_runs'])} | {fmt(s['val_minus_train_loss'], 3)} | "
                 f"{fmt(s['epochs_equivalent'], 1)} | {fmt(s['wall_hours'], 2)} |")
    L += ["", "## Changes between conditions (normalized MAE)", "",
          "| From → to | mean change | range from | range to | claim |", "|---|---|---|---|---|"]
    for c in ch:
        L.append(f"| {c['from']} → {c['to']} | {c['mean_change']:+.4f} | [{c['range_from'][0]:.4f}, {c['range_from'][1]:.4f}] | "
                 f"[{c['range_to'][0]:.4f}, {c['range_to'][1]:.4f}] | {c['claim']} |")
    if floor:
        L += ["", f"Baseline noise floor (seed std of normalized MAE): {floor:.4f}."]
    L += ["", "## Per run", ""] + rollout_table(rows)
    L += ["", "## Figures", ""] + [f"![{k}]({v})" for k, v in figs.items() if v]
    L += ["", "## Threats to validity", "",
          "- One dataset and suite (LIBERO-Object, simulated Franka Panda); results may not carry over to other robots or tasks.",
          "- Offline action error is a proxy; only rollouts measure task success, and only in simulation.",
          "- Three chains per condition: enough for ranges, not for significance tests.",
          "- Fixed-steps design: small subsets get more epochs, so count and epochs are confounded by design.",
          "- Normalization stats use the whole train split, including train episodes outside small subsets.",
          "- LIBERO has no session metadata; correlated demos may make test scores optimistic.",
          "- The 34-demo condition uses 340 of 374 train episodes, not the full Spec 06 training set.",
          "- Checkpoints are saved every 1000 steps (recipe). For N = 5 and 10 the validation loss is already rising by "
          "step 1000, so their true best point (at or before step 500) was never saved: small-N runs are scored past "
          "their optimum (see the validation-loss figure).",
          "- GPU model is not recorded in the run manifests; every kernel requested Kaggle's T4 accelerator."]
    analysis = EXP / "analysis.md"
    L += ["", analysis.read_text().strip() if analysis.exists()
          else "Interpretation and implications are added only after all runs are in, from the numbers above."]
    (ROOT / "reports" / "demo_efficiency.md").write_text("\n".join(L) + "\n")
    print(f"{len(rows)} rows ({len(trained)} trained runs), missing: {missing or 'none'}")
    print("-> experiments/demo_efficiency/results.csv, summary.csv, reports/demo_efficiency.md")


if __name__ == "__main__":
    main()

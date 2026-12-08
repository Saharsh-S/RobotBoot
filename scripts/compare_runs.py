"""Baseline vs fine-tuned report (Spec 06 steps 6-9): offline metrics, losses, regressions, rollouts.

  python scripts/compare_runs.py      # defaults: results/baseline vs results/finetune_full
-> reports/baseline_vs_finetuned.md, reports/figures/finetune_full/{loss_curves,compare_*}.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robotboot.eval.compare import compare  # noqa: E402

BLUE, ORANGE, INK2, GRID = "#2a78d6", "#d9711c", "#52514e", "#e4e3df"
NAMES = ["Δx", "Δy", "Δz", "Δrx", "Δry", "Δrz", "gripper"]
plt.rcParams.update({"axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 8, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb"})


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def fig_losses(losses: Path, sel: dict | None, out: Path) -> str:
    rows = [json.loads(l) for l in losses.read_text().splitlines() if l.strip()]
    tr = sorted((r["step"], r["loss"]) for r in rows if r["kind"] == "train")
    va = sorted((r["step"], r["loss"]) for r in rows if r["kind"] == "val")
    fig, ax = plt.subplots(figsize=(7, 3))
    if tr:
        ax.plot(*zip(*tr), color=BLUE, lw=1, label="train loss (window mean)")
    if va:
        ax.plot(*zip(*va), color=ORANGE, lw=2, marker="o", ms=3, label="validation loss (30 val episodes)")
    if sel:
        ax.axvline(sel["best_step"], color=INK2, ls="--", lw=1, label=f"selected step {sel['best_step']}")
    ax.set_xlabel("training step")
    ax.set_ylabel("flow-matching loss")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return str(out.relative_to(ROOT))


def fig_dims_positions(c: dict, out: Path, label: str) -> str:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3))
    d = c["per_dim_normalized_mae"]
    x = np.arange(len(d["base"]))
    a1.bar(x - 0.2, d["base"], 0.4, color=INK2, label="pretrained")
    a1.bar(x + 0.2, d["run"], 0.4, color=BLUE, label=label)
    a1.set_xticks(x, NAMES[: len(x)])
    a1.set_title("normalized MAE per action dim")
    a1.legend(frameon=False)
    p = c["per_position_normalized_mae"]
    k = np.arange(1, len(p["base"]) + 1)
    a2.plot(k, p["base"], color=INK2, lw=2, label="pretrained")
    a2.plot(k, p["run"], color=BLUE, lw=2, label=label)
    a2.set_xlabel("chunk position k (steps ahead)")
    a2.set_title("normalized MAE by chunk position")
    a2.set_ylim(bottom=0)
    a2.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return str(out.relative_to(ROOT))


def rollout_line(doc: dict | None) -> str:
    if not doc or doc.get("smoke_test"):
        return "not run"
    ov = doc.get("overall") or {}
    lo, hi = ov.get("pc_success_ci95") or (float("nan"), float("nan"))
    return f"{ov.get('n_success')}/{ov.get('n_episodes')} ({ov.get('pc_success'):.1f} %), 95 % CI [{lo:.1f}, {hi:.1f}] %"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="results/baseline")
    ap.add_argument("--run", default="results/finetune_full")
    ap.add_argument("--train-dir", default="outputs/finetune_full", help="selection.json + losses.jsonl")
    ap.add_argument("--out", default="reports/baseline_vs_finetuned.md")
    ap.add_argument("--label", default="fine-tuned (all 374 train episodes)")
    a = ap.parse_args()
    base, run = load(ROOT / a.base / "metrics.json"), load(ROOT / a.run / "metrics.json")
    if base is None or run is None:
        sys.exit(f"missing metrics.json in {a.base} or {a.run}: run scripts/eval.py first")
    c = compare(base, run)
    figdir = ROOT / "reports" / "figures" / Path(a.run).name
    figdir.mkdir(parents=True, exist_ok=True)
    sel = load(ROOT / a.train_dir / "selection.json")
    plan = load(ROOT / a.train_dir / "plan.json")
    losses = ROOT / a.train_dir / "losses.jsonl"
    f_loss = fig_losses(losses, sel, figdir / "loss_curves.png") if losses.exists() else None
    f_cmp = fig_dims_positions(c, figdir / "compare_dims_positions.png", "fine-tuned")
    (ROOT / a.run / "comparison.json").write_text(json.dumps(c, indent=1) + "\n")

    s, pb = c["summary"], c["paired_normalized_mae"]
    L = [f"# Pretrained baseline vs {a.label}", "",
         "All numbers **measured**, offline open-loop on the frozen TEST split (50 episodes), with the identical "
         "Spec 05 harness (EvalConfig v1, MPS, seed 0). **Offline action error is not task success.**", "",
         "## Offline metrics", "", "| Metric | Pretrained | Fine-tuned | Δ | Δ % |", "|---|---|---|---|---|"]
    for k, v in s.items():
        L.append(f"| {k.replace('_', ' ')} | {v['base']:.4f} | {v['run']:.4f} | {v['delta']:+.4f} | {100 * v['rel']:+.1f} |")
    ref = c.get("reference_constant_mean_normalized_mae")
    L += ["", f"- Reference \"always predict the train-mean action\": normalized MAE {ref:.4f}." if ref else "",
          f"- Paired per-episode Δ normalized MAE: {pb['mean_delta']:+.4f}, 95 % bootstrap CI "
          f"[{pb['ci95'][0]:+.4f}, {pb['ci95'][1]:+.4f}]; improved on {pb['n_improved']}/{pb['n_episodes']} episodes.",
          f"- Noise floor (seed std, normalized MAE): {c['noise_floor_std_normalized_mae']:.4f}. "
          f"Rule: {c['rule']}. **Verdict: {pb['verdict']}.**",
          f"- Gripper sign agreement: {c['gripper_sign_agreement']['base']:.3f} → {c['gripper_sign_agreement']['run']:.3f}.",
          "", "## Per action dim and chunk position", "", f"![dims and positions]({Path(f_cmp).relative_to('reports')})", "",
          "| Dim | " + " | ".join(NAMES) + " |", "|---|" + "---|" * len(NAMES)]
    d = c["per_dim_normalized_mae"]
    for key in ("base", "run", "delta"):
        L.append(f"| {key} | " + " | ".join(f"{x:+.3f}" if key == "delta" else f"{x:.3f}" for x in d[key]) + " |")
    r = c["regressions"]
    L += ["", "## Regression check", "",
          f"- Action dims worse by more than 2 × noise floor: {[NAMES[i] for i in r['dims']] or 'none'}.",
          f"- Chunk positions worse by more than 2 × noise floor: {r['positions'] or 'none'}.", "",
          "## Training", ""]
    if plan:
        L.append(f"- Kaggle timing test: {plan['seconds_per_step_batch32']:.3f} s/step at batch 32 → "
                 f"{plan['steps']} steps planned ({plan['projected_hours']:.2f} h projected).")
    if sel:
        L.append(f"- Selected checkpoint: step {sel['best_step']} (lowest validation loss {sel['best_val_loss']:.4f} "
                 f"among saved steps {sel['saved_steps']}); last step {sel['last_step']}. Test data never used for selection.")
    if f_loss:
        L += ["", f"![loss curves]({Path(f_loss).relative_to('reports')})"]
    L += ["", "## Rollouts (LIBERO-Object simulation, protocol v1)", "",
          f"- Pretrained: {rollout_line(load(ROOT / a.base / 'rollouts.json'))}",
          f"- Fine-tuned: {rollout_line(load(ROOT / a.run / 'rollouts.json'))}", "",
          "Simulation success is not real-robot success. Offline numbers above say nothing about success on their own."]
    (ROOT / a.out).write_text("\n".join(x for x in L if x is not None) + "\n")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()

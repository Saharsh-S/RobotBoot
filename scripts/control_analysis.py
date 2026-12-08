"""Spec 08B: timing budget + offline execution-shim analysis on saved TEST predictions.

  source scripts/env.sh && python scripts/control_analysis.py
-> results/control/metrics.json, reports/figures/control/*.png
   (reports/timing_budget.md and reports/control_layer.md are written from these numbers)

Uses the Spec 05/06 prediction files (results/{baseline,finetune_full}/predictions_seed0.npz): chunks of
50 actions predicted every 10 frames from RECORDED observations. Executing them back to back is an
open-loop replay, not closed-loop control: nothing here measures what a robot would do.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robotboot.control.shim import (best_lag, clamp, ema_smooth, limit_violations, rate_limit,  # noqa: E402
                                    smoothness, temporal_ensemble, tracking_mae)
from robotboot.data.ingest import DatasetSpec, load_episodes  # noqa: E402
from robotboot.data.splits import load_splits  # noqa: E402
from robotboot.repro import environment_info  # noqa: E402

CFG = ROOT / "configs" / "control_shim.yaml"
OUT = ROOT / "results" / "control"
FIG = ROOT / "reports" / "figures" / "control"
RUNS = {"pretrained": ROOT / "results" / "baseline", "finetuned": ROOT / "results" / "finetune_full"}
MOTION = [0, 1, 2, 3, 4, 5]
COL = {"pretrained": "#8a8984", "finetuned": "#d9711c"}
plt.rcParams.update({"axes.grid": True, "grid.color": "#e4e3df", "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 8, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb"})


def v(node):
    return node["value"]


def streams(npz: Path, n_exec: int) -> dict[int, dict]:
    """Per test episode: executed stream (chunks at frames 0, n, 2n, ... each run for n steps) + all chunks."""
    z = np.load(npz)
    out = {}
    for ep in np.unique(z["episode"]):
        m = z["episode"] == ep
        frames, pred, gt, valid = z["frame"][m], z["pred_raw"][m].astype(np.float64), z["gt_raw"][m].astype(np.float64), z["valid"][m]
        o = np.argsort(frames)
        frames, pred, gt, valid = frames[o], pred[o], gt[o], valid[o]
        ex, ref, starts = [], [], []
        for f in range(0, int(frames.max()) + 1, n_exec):
            k = np.where(frames == f)[0]
            if len(k) == 0:
                raise RuntimeError(f"episode {ep}: no chunk at frame {f}; need stride dividing n_action_steps")
            k = int(k[0])
            nv = int(valid[k, :n_exec].sum())
            if nv == 0:
                break
            starts.append(len(ex))
            ex += list(pred[k, :nv])
            ref += list(gt[k, :nv])
            if nv < n_exec:
                break
        out[int(ep)] = {"exec": np.array(ex), "gt": np.array(ref), "chunk_starts": np.array(starts),
                        "frames": frames, "pred": pred, "gt_chunks": gt, "valid": valid}
    return out


def boundary_jump(a: np.ndarray, starts: np.ndarray) -> tuple[float, float]:
    """Mean |Δa| at chunk boundaries vs inside chunks (motion dims)."""
    d = np.abs(np.diff(a[:, MOTION], axis=0)).mean(1)  # d[t-1] = |a[t] - a[t-1]|
    b = [s - 1 for s in starts if s >= 1]
    inside = np.setdiff1d(np.arange(len(d)), b)
    return float(d[b].mean()) if b else float("nan"), float(d[inside].mean())


def main() -> None:
    t0 = time.time()
    cfg = yaml.safe_load(CFG.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    hz, H, n_exec = v(cfg["timing"]["control_hz"]), v(cfg["timing"]["chunk_size_H"]), v(cfg["timing"]["n_action_steps"])
    T = 1.0 / hz
    low, high = v(cfg["clamp"]["action_low"]), v(cfg["clamp"]["action_high"])
    alphas = v(cfg["ema"]["alphas"])
    max_lag = v(cfg["phase_lag"]["max_lag_steps"])

    # ---- rate limit from TRAIN actions (measured) ----------------------------------------------------
    spec, sp = DatasetSpec.from_yaml(), load_splits()
    train = load_episodes(spec, episodes=sorted(sp.train))
    dA = np.concatenate([np.abs(np.diff(e.action, axis=0)) for e in train])
    max_delta = np.percentile(dA[:, MOTION], 99.5, axis=0)
    gt_train_smooth = float(np.mean([smoothness(e.action, MOTION) for e in train]))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        clamp(np.zeros((2, 7)), None, None)  # joint limits unknown -> disabled, documented below
        joint_clamp_warning = str(w[0].message) if w else None

    # ---- timing budget ---------------------------------------------------------------------------
    lat = {"pretrained_synthetic_input": json.loads((ROOT / "docs" / "latency_baseline.json").read_text())["end_to_end"]}
    for name, d in RUNS.items():
        lat[name] = json.loads((d / "metrics.json").read_text())["latency_per_chunk"]
    timing = {"control_period_s": T, "H": H, "n_action_steps": n_exec, "chunk_covers_s": n_exec * T,
              "latency_source": {"pretrained_synthetic_input": "docs/latency_baseline.json (Spec 01)",
                                 "pretrained": "results/baseline/metrics.json latency_per_chunk (Spec 05)",
                                 "finetuned": "results/finetune_full/metrics.json latency_per_chunk (Spec 06)"},
                                 "latency": lat, "per_model": {}}
    for name, L in lat.items():
        p50, p95 = L["p50_s"], L["p95_s"]
        rows = []
        for n in (1, 5, 10, 25, 50):
            budget = n * T
            rows.append({"n_action_steps": n, "async_budget_s": budget, "async_feasible_p95": p95 < budget,
                         "sync_dead_time_fraction_p50": p50 / (p50 + budget),
                         "sync_stall_steps_p95": int(np.ceil(p95 / T))})
        timing["per_model"][name] = {"p50_s": p50, "p95_s": p95, "p95_over_T": p95 / T, "by_n": rows,
                                     "min_n_async_feasible_p95": int(np.floor(p95 / T)) + 1}

    # ---- shim variants on executed streams -------------------------------------------------------
    def variants(a: np.ndarray) -> dict[str, np.ndarray]:
        c = clamp(a, low, high)
        r = rate_limit(c, max_delta, MOTION)
        out = {"raw": a, "clamp": c, "clamp+rate": r}
        for al in alphas:
            out[f"clamp+rate+ema{al}"] = ema_smooth(r, al, MOTION)
        return out

    results, examples = {}, {}
    for name, d in RUNS.items():
        S = streams(d / "predictions_seed0.npz", n_exec)
        per_var: dict[str, list[dict]] = {}
        viol_raw = {"steps": 0, "values": 0, "n_steps": 0}
        for ep, s in S.items():
            a, gt = s["exec"], s["gt"]
            lv = limit_violations(a, low, high)
            viol_raw["steps"] += lv["steps"]
            viol_raw["values"] += lv["values"]
            viol_raw["n_steps"] += len(a)
            vs = variants(a)
            # temporal ensemble: all chunks (every 10 frames), then clamp
            te, cov = temporal_ensemble(s["pred"], s["frames"], int(s["frames"].max()) + H,
                                        v(cfg["temporal_ensemble"]["m"]), s["valid"])
            te_gt, _ = temporal_ensemble(s["gt_chunks"], s["frames"], int(s["frames"].max()) + H, 0.0, s["valid"])
            L = min(len(a), int(cov.sum()))
            vs["temporal_ensemble+clamp"] = clamp(te[:L], low, high)
            for k, x in vs.items():
                ref = gt[:len(x)] if k != "temporal_ensemble+clamp" else te_gt[:L]
                lags = [best_lag(a[:len(x), i], x[:, i], max_lag) for i in MOTION]
                lags = [g for g in lags if g is not None]
                bj, inside = boundary_jump(x, s["chunk_starts"]) if k != "temporal_ensemble+clamp" else (float("nan"), float("nan"))
                per_var.setdefault(k, []).append({
                    "episode": ep, "tracking_mae_motion": tracking_mae(x, ref, MOTION),
                    "tracking_mae_gripper": tracking_mae(x, ref, [6]),
                    "smoothness_motion": smoothness(x, MOTION),
                    "violations_after": limit_violations(x, low, high)["values"],
                    "lag_steps_median": float(np.median(lags)) if lags else float("nan"),
                    "boundary_jump": bj, "inside_step": inside})
            if ep == sorted(S)[0]:
                examples[name] = {"ep": ep, "gt": gt, **{k: x for k, x in vs.items() if k in ("raw", "clamp+rate", "clamp+rate+ema0.7", "clamp+rate+ema0.3")}}
        summary = {}
        for k, rows in per_var.items():
            summary[k] = {m: (float(np.nanmean(vals)) if np.isfinite(vals).any() else None)
                          for m in rows[0] if m != "episode" for vals in [np.array([r[m] for r in rows], float)]}
            summary[k]["n_episodes"] = len(rows)
            base = {r["episode"]: r["tracking_mae_motion"] for r in per_var["clamp+rate"]}
            summary[k]["episodes_tracking_worse_than_clamp_rate"] = int(sum(
                r["tracking_mae_motion"] > base[r["episode"]] + 1e-12 for r in rows))
        gt_smooth = float(np.mean([smoothness(s["gt"], MOTION) for s in S.values()]))
        results[name] = {"variants": summary, "raw_limit_violations": {
            **viol_raw, "fraction_steps": viol_raw["steps"] / viol_raw["n_steps"]},
            "ground_truth_smoothness_motion": gt_smooth, "n_episodes": len(S)}
        print(name, {k: (round(x["tracking_mae_motion"], 4), round(x["smoothness_motion"], 4), x["lag_steps_median"])
                     for k, x in summary.items()})

    # ---- figures ---------------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for name in RUNS:
        sm = results[name]["variants"]
        keys = ["clamp+rate"] + [f"clamp+rate+ema{a}" for a in alphas]
        xs = [sm[k]["lag_steps_median"] * T * 1000 for k in keys]
        ys = [sm[k]["smoothness_motion"] for k in keys]
        axes[0].plot(xs, ys, marker="o", color=COL[name], label=name)
        for k, x, y in zip(keys, xs, ys):
            axes[0].annotate("α=1" if k == "clamp+rate" else "α=" + k.split("ema")[1], (x, y), fontsize=6,
                             xytext=(3, 3), textcoords="offset points")
        axes[1].plot([1.0] + alphas, [sm[k]["tracking_mae_motion"] for k in keys], marker="o", color=COL[name], label=name)
    axes[0].set_xlabel("phase lag vs raw stream (ms, median over episode-dims)")
    axes[0].set_ylabel("smoothness: mean |2nd difference| (normalized cmd)")
    axes[0].legend(frameon=False)
    axes[1].set_xlabel("EMA α (1 = no smoothing)")
    axes[1].set_ylabel("tracking MAE vs recorded actions, dims 0-5")
    axes[1].invert_xaxis()
    fig.tight_layout()
    fig.savefig(FIG / "smoothness_lag_tracking.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True)
    for ax, name in zip(axes, RUNS):
        ex = examples[name]
        dim = 2
        ax.plot(ex["gt"][:, dim], color="#1f1e1c", lw=1.2, label="recorded action (teleop)")
        for k, c in (("raw", COL[name]), ("clamp+rate+ema0.7", "#2a78d6"), ("clamp+rate+ema0.3", "#7c3aed")):
            ax.plot(ex[k][:, dim], color=c, lw=1, label=k)
        ax.axhline(1, color="#c3c2bd", ls="--", lw=0.8)
        ax.axhline(-1, color="#c3c2bd", ls="--", lw=0.8)
        ax.set_title(f"{name}, test episode {ex['ep']}, Δz command (chunks of {n_exec} executed back to back)", fontsize=8)
        ax.set_ylabel("normalized command")
    axes[0].legend(frameon=False, fontsize=6, ncol=4)
    axes[1].set_xlabel("control step (20 Hz)")
    fig.tight_layout()
    fig.savefig(FIG / "example_trajectory.png", dpi=130)
    plt.close(fig)

    doc = {"label": "measured", "spec": "08B", "note": "offline open-loop replay of saved TEST predictions; not closed-loop control",
           "config": str(CFG.relative_to(ROOT)),
           "shim_params": {"max_delta_motion_dims": max_delta.tolist(), "max_delta_rule": v(cfg["rate_limit"]["rule"]),
                           "action_low": low, "action_high": high, "joint_clamp": joint_clamp_warning},
           "train_actions_smoothness_motion": gt_train_smooth,
           "timing": timing, "results": results, "environment": environment_info(),
           "wall_seconds": round(time.time() - t0, 1)}
    (OUT / "metrics.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
    print("wrote", OUT / "metrics.json")


if __name__ == "__main__":
    main()

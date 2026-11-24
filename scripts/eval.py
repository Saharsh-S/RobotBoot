"""Offline evaluation, one command (Spec 05; reused unchanged by Specs 06-07).

  python scripts/eval.py --checkpoint pretrained --split test --out results/baseline
  python scripts/eval.py --checkpoint outputs/<run>/checkpoints/last/pretrained_model --split test --out results/<run>

Writes <out>/metrics.json, eval_config.yaml, predictions_seed<seed>.npz, figures in
reports/figures/<out name>/. Seed spread (noise floor) on the first 3 episodes of the split x 5 seeds.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from robotboot.data.ingest import DatasetSpec
from robotboot.data.splits import SPLITS_PATH, load_splits
from robotboot.data.stats import STATS_PATH, file_sha256, load_train_stats
from robotboot.embodiment.adapter import smolvla_features
from robotboot.embodiment.load import load_robot_config
from robotboot.eval.metrics import error_summary, gripper_sign_agreement, seed_spread, to_normalized
from robotboot.eval.offline import EvalConfig, evaluate, measure_latency, open_eval_dataset
from robotboot.model import CheckpointSpec, load_policy_for_robot
from robotboot.repro import environment_info, set_seed

ROOT = Path(__file__).resolve().parents[1]
BLUE, INK, INK2, GRID = "#2a78d6", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 8, "axes.titlesize": 9, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb"})
ACTION_NAMES = ["Δx", "Δy", "Δz", "Δrx", "Δry", "Δrz", "gripper"]


def fig_pred_vs_gt(arr: dict, ep: int, figdir: Path, label: str) -> str:
    sel = arr["episode"] == ep
    pred, gt, valid, fr = arr["pred_raw"][sel], arr["gt_raw"][sel], arr["valid"][sel], arr["frame"][sel]
    n_frames = int(fr.max() + valid[np.argmax(fr)].sum())
    truth = np.full((n_frames, gt.shape[2]), np.nan)
    for p in range(len(fr)):
        v = valid[p]
        truth[fr[p] : fr[p] + v.sum()] = gt[p][v]
    D = gt.shape[2]
    fig, axes = plt.subplots(D, 1, figsize=(8, 1.15 * D), sharex=True)
    for d in range(D):
        ax = axes[d]
        ax.plot(np.arange(n_frames), truth[:, d], color=INK, lw=1.2, label="recorded")
        for p in range(len(fr)):
            v = valid[p]
            ax.plot(fr[p] + np.arange(v.sum()), pred[p][v, d], color=BLUE, lw=0.8, alpha=0.75,
                    label="predicted chunk" if p == 0 else None)
        ax.set_ylabel(ACTION_NAMES[d] if d < len(ACTION_NAMES) else f"a[{d}]", rotation=0, ha="right")
    axes[0].legend(loc="upper right", frameon=False, ncol=2)
    axes[-1].set_xlabel("frame (one LIBERO control step each)")
    fig.suptitle(f"{label}: episode {ep}, predicted 50-step chunks (blue) vs recorded actions (black)", fontsize=9)
    out = figdir / f"pred_vs_gt_ep{ep}.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return str(out.relative_to(ROOT))


def fig_position(metrics: dict, figdir: Path, label: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8))
    for ax, space in zip(axes, ("normalized", "raw")):
        y = metrics[space]["mae"]["per_position_pooled"]
        ax.plot(np.arange(1, len(y) + 1), y, color=BLUE, lw=2)
        ax.set_xlabel("chunk position k (steps ahead)")
        ax.set_ylabel("MAE")
        ax.set_title(f"MAE by chunk position ({space} space)")
        ax.set_ylim(bottom=0)
    fig.suptitle(label, fontsize=9)
    fig.tight_layout()
    out = figdir / "error_vs_chunk_position.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return str(out.relative_to(ROOT))


def fig_per_dim(metrics: dict, figdir: Path, label: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8))
    for ax, space in zip(axes, ("normalized", "raw")):
        m = metrics[space]["mae"]
        x = np.arange(len(m["per_dim_episode_mean"]))
        ax.bar(x, m["per_dim_episode_mean"], yerr=m["per_dim_episode_std"], color=BLUE, width=0.6,
               error_kw={"ecolor": INK2, "lw": 0.8, "capsize": 2})
        ax.set_xticks(x, ACTION_NAMES[: len(x)])
        ax.set_title(f"MAE per action dim ({space} space)")
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"{label}  (bar = mean over episodes, line = ±1 std across episodes)", fontsize=9)
    fig.tight_layout()
    out = figdir / "per_dim_error.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return str(out.relative_to(ROOT))


def brief(m: dict) -> dict:
    return {s: {k: m[s][k]["overall_episode_mean"] for k in ("mae", "mse")} for s in m}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="pretrained", help="'pretrained' (pinned) or a local checkpoint dir")
    p.add_argument("--split", default="test", choices=["test", "val"])
    p.add_argument("--out", required=True)
    p.add_argument("--robot", default="configs/robots/libero_panda.yaml")
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seed-check-episodes", type=int, default=3)
    p.add_argument("--seed-check-seeds", type=int, default=5)
    p.add_argument("--limit-episodes", type=int, default=None, help="debug only; never for reported numbers")
    args = p.parse_args()

    set_seed(args.seed)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    figdir = ROOT / "reports" / "figures" / out.name
    figdir.mkdir(parents=True, exist_ok=True)
    spec, splits = DatasetSpec.from_yaml(), load_splits()
    ids = sorted(splits.test if args.split == "test" else splits.val)
    if args.limit_episodes:
        ids = ids[: args.limit_episodes]
    rename = yaml.safe_load((ROOT / "configs" / "dataset.yaml").read_text())["rename_map"]
    robot = load_robot_config(ROOT / args.robot)
    inp, outp = smolvla_features(robot, rename)
    stats = load_train_stats()
    ck = CheckpointSpec.from_yaml()
    ckpt_dir = None if args.checkpoint == "pretrained" else ROOT / args.checkpoint
    loaded = load_policy_for_robot(input_features=inp, output_features=outp, rename_map=rename, stats=stats,
                                   device=args.device, checkpoint_dir=ckpt_dir)
    cfg = EvalConfig(seed=args.seed, device=args.device)
    label = f"{'pretrained ' + ck.policy_repo_id if ckpt_dir is None else args.checkpoint} on {args.split}"

    ds = open_eval_dataset(spec, ids, cfg.horizon)
    print(f"evaluating {len(ids)} {args.split} episodes, stride {cfg.stride}, H {cfg.horizon}, seed {cfg.seed}")
    res = evaluate(loaded, spec, ids, cfg, split=args.split, splits=splits, stats=stats, ds=ds)
    np.savez_compressed(out / f"predictions_seed{cfg.seed}.npz", **res.arrays)

    # Noise floor: first N episodes of the split x K seeds (seed cfg.seed is reused from the main run
    # and must reproduce it exactly).
    sc_ids = ids[: args.seed_check_episodes]
    sc_ds = open_eval_dataset(spec, sc_ids, cfg.horizon)
    by_seed = {}
    for s in range(args.seed_check_seeds):
        r = evaluate(loaded, spec, sc_ids, EvalConfig(seed=s, device=args.device), split=args.split, splits=splits,
                     stats=stats, ds=sc_ds, progress=False)
        by_seed[s] = r
        print(f"  seed {s}: normalized MAE {r.metrics['normalized']['mae']['overall_episode_mean']:.4f}")
    main_on_sc = {e: res.metrics["normalized"]["mae"]["per_episode"][e] for e in sc_ids}
    reproduced = all(abs(by_seed[cfg.seed].metrics["normalized"]["mae"]["per_episode"][e] - v) < 1e-9 for e, v in main_on_sc.items()) \
        if cfg.seed in by_seed else None
    noise = {
        "episodes": sc_ids,
        "seeds": list(by_seed),
        "per_space": {sp: {m: seed_spread({s: r.metrics[sp][m]["overall_episode_mean"] for s, r in by_seed.items()})
                           for m in ("mae", "mse")} for sp in ("normalized", "raw")},
        "per_episode_normalized_mae": {e: seed_spread({s: r.metrics["normalized"]["mae"]["per_episode"][e] for s, r in by_seed.items()})
                                       for e in sc_ids},
        "gripper_sign_agreement": seed_spread({s: r.gripper_sign_agreement for s, r in by_seed.items()}),
        "main_run_reproduced_exactly_by_same_seed": reproduced,
    }

    # Reference: a constant predictor that always outputs the TRAIN-split mean action, scored on the same
    # points with the same metrics. Context only; it is not a policy.
    a = res.arrays
    mean, std = stats["action"]["mean"].numpy(), stats["action"]["std"].numpy()
    const = np.broadcast_to(mean, a["gt_raw"].shape).copy()
    reference = {"name": "constant train-mean action",
                 "raw": error_summary(const, a["gt_raw"], a["valid"], a["episode"]),
                 "normalized": error_summary(to_normalized(const, mean, std), to_normalized(a["gt_raw"], mean, std),
                                             a["valid"], a["episode"]),
                 "gripper_sign_agreement": gripper_sign_agreement(const, a["gt_raw"], a["valid"], spec.gripper_action_index)}
    reference["summary_episode_mean"] = brief({k: reference[k] for k in ("raw", "normalized")})

    item = ds[0]
    lat = measure_latency(loaded, item, args.device)
    sample_eps = ids[:3]
    figs = [fig_pred_vs_gt(res.arrays, e, figdir, label) for e in sample_eps]
    figs += [fig_position(res.metrics, figdir, label), fig_per_dim(res.metrics, figdir, label)]

    metrics = {
        "label": "measured (offline open-loop action error; NOT task success)",
        "checkpoint": "pretrained" if ckpt_dir is None else args.checkpoint,
        "split": args.split,
        "n_episodes": len(ids),
        "metrics": res.metrics,
        "summary_episode_mean": brief(res.metrics),
        "gripper_sign_agreement": res.gripper_sign_agreement,
        "noise_floor": noise,
        "reference_constant_mean": reference,
        "latency_per_chunk": lat,
        "throughput": {"seconds_per_chunk_batched": res.seconds_per_chunk, "batch_size": cfg.batch_size,
                       "wall_seconds_main_run": res.seconds},
        "figures": figs,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    eval_cfg = {
        **asdict(cfg),
        "split": args.split, "episode_ids": ids,
        "checkpoint": {"source": "pretrained" if ckpt_dir is None else args.checkpoint,
                       "repo_id": ck.policy_repo_id, "revision": ck.policy_revision,
                       "backbone": f"{ck.backbone_repo_id}@{ck.backbone_revision}"},
        "dataset": {"repo_id": spec.repo_id, "revision": spec.revision},
        "splits_sha256": file_sha256(SPLITS_PATH),
        "normalization": {"source": "train split", "file": str(STATS_PATH.relative_to(ROOT)),
                          "sha256": file_sha256(STATS_PATH)},
        "robot_config": args.robot, "rename_map": rename,
        "noise_floor": {"episodes": sc_ids, "seeds": list(range(args.seed_check_seeds))},
        "environment": environment_info(),
    }
    (out / "eval_config.yaml").write_text(yaml.safe_dump(eval_cfg, sort_keys=False))
    print(json.dumps({"summary": metrics["summary_episode_mean"], "gripper_sign_agreement": res.gripper_sign_agreement,
                      "noise_floor_normalized_mae": noise["per_space"]["normalized"]["mae"],
                      "reproduced": reproduced, "latency": lat,
                      "reference_constant_mean": reference["summary_episode_mean"],
                      "reference_gripper_sign_agreement": reference["gripper_sign_agreement"]}, indent=1, default=str))


if __name__ == "__main__":
    main()

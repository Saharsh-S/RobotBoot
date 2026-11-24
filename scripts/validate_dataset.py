"""Spec 03: validate the configured dataset, write the report + figures, and freeze splits.json.

One command (after `source scripts/env.sh`):
  python scripts/validate_dataset.py
Options: --video-frames all|N (default all), --seed, --no-splits.
Outputs: reports/validation_report.json, reports/validation_summary.md,
         reports/figures/validation/*.png, splits.json (test split refuses to change once written).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from robotboot.data.ingest import DatasetSpec, Episode, load_episodes, open_dataset
from robotboot.data.splits import SPLITS_PATH, make_splits, write_splits
from robotboot.data.validate import RULES, ValidationConfig, build_context, validate_episodes
from robotboot.repro import package_versions

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures" / "validation"
BLUE, ORANGE, INK, INK2, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 8, "axes.titlesize": 9, "axes.titlecolor": INK,
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
})


def hist(x: np.ndarray, bins: int = 30) -> dict:
    c, e = np.histogram(x[np.isfinite(x)], bins=bins)
    return {"counts": c.tolist(), "edges": [float(v) for v in e]}


def per_dim_block(arr: np.ndarray, prefix: str) -> list[dict]:
    out = []
    for i in range(arr.shape[1]):
        col = arr[:, i]
        f = col[np.isfinite(col)]
        out.append({
            "dim": f"{prefix}[{i}]", "missing_nan": int(np.isnan(col).sum()), "inf": int(np.isinf(col).sum()),
            "min": float(f.min()), "p01": float(np.percentile(f, 1)), "median": float(np.median(f)),
            "p99": float(np.percentile(f, 99)), "max": float(f.max()), "histogram": hist(col),
        })
    return out


def save(fig, name: str) -> str:
    FIG.mkdir(parents=True, exist_ok=True)
    p = FIG / name
    fig.savefig(p, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return str(p.relative_to(ROOT))


def fig_frames(ep: Episode, cams: list[str], n: int = 6) -> str:
    pos = np.linspace(0, ep.n_frames - 1, n).round().astype(int).tolist()
    fig, axes = plt.subplots(len(cams), n, figsize=(1.6 * n, 1.75 * len(cams)))
    for r, cam in enumerate(cams):
        imgs = ep.frames(cam, pos)
        for c, p in enumerate(pos):
            ax = axes[r, c]
            ax.imshow(imgs[c].transpose(1, 2, 0))
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            ax.set_title(f"t={ep.timestamps[p]:.1f}s", fontsize=7)
            if c == 0:
                ax.set_ylabel(cam.split(".")[-1], fontsize=7)
    fig.suptitle(f"Episode {ep.episode_index}: {ep.task}", fontsize=9, color=INK)
    return save(fig, f"frames_ep{ep.episode_index}.png")


def fig_state_trajectories(eps: list[Episode], task: int) -> str:
    sel = [e for e in eps if e.task_index == task]
    labels = ["eef x", "eef y", "eef z", "finger L"]
    dims = [0, 1, 2, 6]
    fig, axes = plt.subplots(len(dims), 1, figsize=(7, 1.4 * len(dims)), sharex=True)
    for ax, d, lab in zip(axes, dims, labels):
        for e in sel:
            ax.plot(e.timestamps, e.state[:, d], color=BLUE, lw=0.6, alpha=0.35)
        ax.set_ylabel(lab)
    axes[-1].set_xlabel("time since episode start (s)")
    fig.suptitle(f"State over time, all {len(sel)} episodes of task {task}: {sel[0].task}", fontsize=9)
    return save(fig, f"state_trajectories_task{task}.png")


def fig_hist_grid(arr: np.ndarray, prefix: str, name: str, title: str) -> str:
    k = arr.shape[1]
    cols = 4
    rows = int(np.ceil(k / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(9, 1.9 * rows))
    for i, ax in enumerate(axes.flat):
        if i >= k:
            ax.axis("off")
            continue
        ax.hist(arr[:, i], bins=40, color=BLUE, edgecolor="#fcfcfb", linewidth=0.4)
        ax.set_title(f"{prefix}[{i}]")
        ax.set_yticks([])
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return save(fig, name)


def fig_lengths(eps: list[Episode], flagged: set[int]) -> str:
    L = np.array([e.n_frames for e in eps])
    F = np.array([e.n_frames for e in eps if e.episode_index in flagged])
    fig, ax = plt.subplots(figsize=(7, 2.6))
    bins = np.arange(L.min() - 0.5, L.max() + 5, 5)
    ax.hist(L, bins=bins, color=BLUE, edgecolor="#fcfcfb", linewidth=0.4, label="all episodes")
    if F.size:
        ax.hist(F, bins=bins, color=ORANGE, edgecolor="#fcfcfb", linewidth=0.4, label="flagged W03 (long for its task)")
    ax.set_xlabel("episode length (frames; 10 frames = 1 s)")
    ax.set_ylabel("episodes")
    ax.legend(frameon=False)
    ax.set_title(f"Episode length, {len(L)} episodes (median {np.median(L):.0f})")
    return save(fig, "episode_lengths.png")


def fig_rules(counts: dict) -> str:
    rules = list(counts)
    vals = [counts[r]["episodes"] for r in rules]
    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.arange(len(rules))[::-1]
    ax.barh(y, vals, color=[ORANGE if r.startswith("W") else BLUE for r in rules], height=0.7)
    ax.set_yticks(y, rules)
    for yi, v in zip(y, vals):
        ax.text(v + 1, yi, str(v), va="center", color=INK2, fontsize=7)
    ax.set_xlabel("episodes with at least one issue")
    ax.set_title("Issues per rule (E = ERROR, blue; W = WARNING, orange)")
    ax.grid(axis="y", visible=False)
    return save(fig, "issues_per_rule.png")


def fig_sync(ctx, eps: list[Episode], cams: list[str], fps: float, tol: float) -> str:
    fig, axes = plt.subplots(1, len(cams) + 1, figsize=(10, 2.6))
    for ax, cam in zip(axes, cams):
        off = np.concatenate([np.asarray(s.cameras[cam].offsets_s) for s in ctx.sync.values() if s.cameras[cam].offsets_s])
        ax.hist(off * 1e6, bins=50, color=BLUE)
        ax.set_title(f"{cam.split('.')[-1]}: decoded − table time")
        ax.set_xlabel(f"µs (LeRobot tolerance ±{tol * 1e6:.0f} µs)")
        ax.set_yticks([])
    iv = np.concatenate([np.diff(e.timestamps) for e in eps]) - 1 / fps
    axes[-1].hist(iv * 1e6, bins=50, color=BLUE)
    axes[-1].set_title("inter-frame interval − 1/fps")
    axes[-1].set_xlabel("µs")
    axes[-1].set_yticks([])
    fig.tight_layout()
    return save(fig, "sync_offsets.png")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs" / "dataset.yaml"))
    p.add_argument("--video-frames", default="all", help="'all' or N random frames (+ first + last) per episode")
    p.add_argument("--seed", type=int, default=0, help="video sampling seed (unused with 'all')")
    p.add_argument("--no-splits", action="store_true")
    args = p.parse_args()
    n_random = None if args.video_frames == "all" else int(args.video_frames)

    spec = DatasetSpec.from_yaml(args.config)
    t0 = time.time()
    ds = open_dataset(spec)
    eps = load_episodes(spec, ds=ds)
    t_load = time.time() - t0
    cfg = ValidationConfig(spec)
    t1 = time.time()
    extra = build_context(eps, cfg, n_random, args.seed)
    t_ctx = time.time() - t1
    rep = validate_episodes(eps, cfg)
    counts = rep.counts_by_rule()
    th = cfg.thresholds

    S = np.concatenate([e.state for e in eps])
    A = np.concatenate([e.action for e in eps])
    L = np.array([e.n_frames for e in eps])
    issues_by_ep: dict[int, list[str]] = defaultdict(list)
    for i in rep.issues:
        issues_by_ep[i.episode_index].append(i.rule_id)

    sync_summary = {}
    for cam in spec.cameras:
        rows = [s.cameras[cam] for s in cfg.context.sync.values()]
        ok = [r for r in rows if r.error is None]
        sync_summary[cam] = {
            "episodes": len(rows), "undecodable": len(rows) - len(ok),
            "frames_checked": int(sum(r.n_checked for r in ok)),
            "max_abs_offset_s": max(r.max_abs_offset_s for r in ok),
            "median_signed_offset_s_max_over_episodes": max(abs(r.median_offset_s) for r in ok),
            "frames_over_tolerance": int(sum(r.n_over_tolerance for r in ok)),
            "episodes_segment_ne_table": int(sum(r.n_segment_frames != r.n_table_frames for r in ok)),
        }
    iv = [s.intervals for s in cfg.context.sync.values()]
    sampling = next(iter(cfg.context.sync.values())).sampling

    # ---------------- splits
    splits_info = None
    if not args.no_splits:
        excluded = {e: sorted({i.rule_id for i in iss}) for e, iss in rep.errors_by_episode().items()}
        pairs = {k: v[0] for k, v in cfg.context.near_duplicates.items()}
        sp = make_splits(
            {e.episode_index: e.task_index for e in eps}, excluded,
            seed=spec.split_seed, test_per_task=spec.test_per_task, val_per_task=spec.val_per_task,
            near_duplicate_pairs=pairs,
            dataset={"repo_id": spec.repo_id, "revision": spec.revision, "episodes": [spec.episodes[0], spec.episodes[-1]]},
        )
        write_splits(sp, SPLITS_PATH)
        splits_info = {"train": len(sp.train), "val": len(sp.val), "test": len(sp.test), "excluded": len(sp.excluded),
                       "max_train_demos_per_task": sp.max_train_demos_per_task,
                       "train_per_task": {t: len(v["train"]) for t, v in sp.per_task.items()}}

    # ---------------- figures
    w03 = {i.episode_index for i in rep.issues if i.rule_id == "W03"}
    longest = max((e for e in eps if e.episode_index in w03), key=lambda e: e.n_frames, default=eps[0])
    figs = [
        fig_frames(eps[0], list(spec.cameras)),
        fig_frames(longest, list(spec.cameras)),
        fig_state_trajectories(eps, spec.task_indices[0]),
        fig_hist_grid(A, "action", "action_histograms.png", f"Action values per dimension, {len(A):,} frames"),
        fig_hist_grid(S, "state", "state_histograms.png", f"State values per dimension, {len(S):,} frames"),
        fig_lengths(eps, w03),
        fig_rules(counts),
        fig_sync(cfg.context, eps, list(spec.cameras), eps[0].fps, th.timestamp_tolerance_s),
    ]

    report = {
        "label": "measured",
        "dataset": {"repo_id": spec.repo_id, "revision": spec.revision, "episodes": [spec.episodes[0], spec.episodes[-1]], "n_episodes": len(eps), "frames": int(len(A))},
        "thresholds": th.__dict__,
        "valid_episodes": len(eps) - len(rep.invalid_episodes()),
        "invalid_episodes": len(rep.invalid_episodes()),
        "episodes_with_warnings_only": len([e for e, r in issues_by_ep.items() if e not in rep.invalid_episodes()]),
        "counts_by_rule": counts,
        "rule_descriptions": {r: (sev, fn.__doc__.strip().split("\n")[0]) for r, (sev, fn) in RULES.items()},
        "issues_per_episode": {str(k): v for k, v in sorted(issues_by_ep.items())},
        "issues": [i.__dict__ for i in rep.issues],
        "missingness": {"state_nan": int(np.isnan(S).sum()), "action_nan": int(np.isnan(A).sum()),
                        "missing_tasks": counts["E04"]["episodes"], "missing_cameras": counts["E06"]["episodes"]},
        "state_per_dim": per_dim_block(S, "state"),
        "action_per_dim": per_dim_block(A, "action"),
        "episode_duration": {"frames": {"min": int(L.min()), "median": float(np.median(L)), "max": int(L.max()), "mean": float(L.mean())},
                             "seconds_at_labeled_fps": {"min": float(L.min() / eps[0].fps), "median": float(np.median(L) / eps[0].fps), "max": float(L.max() / eps[0].fps)},
                             "histogram": hist(L.astype(float), 20)},
        "timestamps": {"max_abs_interval_error_s": max(i.max_abs_error_s for i in iv), "min_interval_s": min(i.min_s for i in iv), "max_interval_s": max(i.max_s for i in iv)},
        "video_sync": {"sampling": sampling, "tolerance_s": th.timestamp_tolerance_s, "cameras": sync_summary},
        "near_duplicates": {"method": "nearest-neighbour RMS distance of state+action trajectories resampled to "
                            f"{th.fingerprint_points} points, each dim scaled by its global std",
                            "nn_distance_median_mad": cfg.context.nn_distance_ref,
                            "nn_distance_min": min(extra["nn_distance"].values()),
                            "flagged": {str(k): v for k, v in cfg.context.near_duplicates.items()}},
        "eef_path_length_median_mad_by_task": {str(k): v for k, v in cfg.context.motion_ref.items()},
        "length_median_mad_by_task": {str(k): v for k, v in cfg.context.length_ref.items()},
        "splits": splits_info,
        "figures": figs,
        "timing_s": {"load": round(t_load, 1), "context_and_video": round(t_ctx, 1)},
        "versions": package_versions(),
    }
    out = ROOT / "reports" / "validation_report.json"
    out.write_text(json.dumps(report, indent=1, default=float) + "\n")
    (ROOT / "reports" / "validation_summary.md").write_text(summary_md(report))
    print(json.dumps({k: report[k] for k in ("valid_episodes", "invalid_episodes", "episodes_with_warnings_only", "splits", "timing_s")}, indent=1))
    print({r: c["episodes"] for r, c in counts.items() if c["episodes"]})
    print(json.dumps(sync_summary, indent=1))
    print(f"-> {out.relative_to(ROOT)}, reports/validation_summary.md, {len(figs)} figures" + ("" if args.no_splits else ", splits.json"))


def summary_md(r: dict) -> str:
    d = r["dataset"]
    lines = [
        "# Validation summary (Spec 03)",
        "",
        f"Generated by `python scripts/validate_dataset.py`. All numbers **measured**. Dataset `{d['repo_id']}@{d['revision'][:8]}`, "
        f"episodes {d['episodes'][0]}–{d['episodes'][1]} ({d['n_episodes']} episodes, {d['frames']:,} frames). Rules: `docs/validation_rules.md`.",
        "",
        f"- **Valid (zero ERRORs): {r['valid_episodes']} / {d['n_episodes']}**; invalid: {r['invalid_episodes']}",
        f"- Episodes with warnings only: {r['episodes_with_warnings_only']} (usable by default, listed below for review)",
        f"- Missingness: state NaN {r['missingness']['state_nan']}, action NaN {r['missingness']['action_nan']}, "
        f"missing instructions {r['missingness']['missing_tasks']}, missing cameras {r['missingness']['missing_cameras']}",
        "",
        "## Issues per rule",
        "",
        "| Rule | Severity | Check | Episodes | Issues |",
        "|---|---|---|---|---|",
    ]
    for k, c in r["counts_by_rule"].items():
        sev, desc = r["rule_descriptions"][k]
        lines.append(f"| {k} | {sev} | {desc.split(': ', 1)[-1]} | {c['episodes']} | {c['issues']} |")
    ed = r["episode_duration"]
    lines += [
        "",
        "## Episode duration",
        f"{ed['frames']['min']} / {ed['frames']['median']:.0f} / {ed['frames']['max']} frames (min / median / max) = "
        f"{ed['seconds_at_labeled_fps']['min']:.1f} / {ed['seconds_at_labeled_fps']['median']:.1f} / {ed['seconds_at_labeled_fps']['max']:.1f} s at the labeled 10 fps.",
        "",
        "## Timing and sync",
        f"- Table timestamps: largest |interval − 1/fps| = {r['timestamps']['max_abs_interval_error_s']:.2e} s "
        f"(intervals {r['timestamps']['min_interval_s']:.6f}–{r['timestamps']['max_interval_s']:.6f} s).",
        f"- Video vs table ({r['video_sync']['sampling']}, frame picked with LeRobot's `round(t·fps)` rule, tolerance {r['video_sync']['tolerance_s']} s):",
    ]
    for cam, s in r["video_sync"]["cameras"].items():
        lines.append(f"  - `{cam}`: {s['frames_checked']:,} frames, max |offset| {s['max_abs_offset_s']:.2e} s, "
                     f"over tolerance {s['frames_over_tolerance']}, undecodable episodes {s['undecodable']}, "
                     f"segment≠table length {s['episodes_segment_ne_table']}, largest per-episode median (constant) offset {s['median_signed_offset_s_max_over_episodes']:.1e} s")
    nd = r["near_duplicates"]
    lines += [
        "",
        "## Near-duplicates",
        f"Method: {nd['method']}. Nearest-neighbour distance median {nd['nn_distance_median_mad'][0]:.3f} (MAD {nd['nn_distance_median_mad'][1]:.3f}), "
        f"smallest {nd['nn_distance_min']:.3f}. Flagged: {len(nd['flagged'])}.",
    ]
    if r["splits"]:
        s = r["splits"]
        lines += [
            "",
            "## Frozen split (`splits.json`)",
            f"train {s['train']} / val {s['val']} / test {s['test']} / excluded {s['excluded']}. "
            f"Train episodes per task: {s['train_per_task']} → **maximum feasible demo count = {s['max_train_demos_per_task']} per task**.",
        ]
    lines += ["", "## Episodes with issues (for review)", "", "| Episode | Rules |", "|---|---|"]
    for ep, rules in r["issues_per_episode"].items():
        lines.append(f"| {ep} | {', '.join(rules)} |")
    lines += ["", "## Figures", ""] + [f"- `{f}`" for f in r["figures"]]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()

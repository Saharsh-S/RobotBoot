"""Spec 02 steps 6-8: inspect a LeRobot dataset subset, audit timestamps, plot episodes.

Observation only: nothing is dropped, repaired or filled.

Example:
  python scripts/inspect_dataset.py --repo-id lerobot/libero \
      --revision a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4 --episodes 807-1260 \
      --plot-episodes 807 900 1000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from torchcodec.decoders import VideoDecoder

from robotboot.data.inspection import audit_timestamps, audit_to_dict, per_dim_stats, video_offsets

ROOT = Path(__file__).resolve().parents[1]
STATE, ACTION = "observation.state", "action"


def parse_episodes(spec: list[str]) -> list[int]:
    """'807-1260' or '807 900 1000' -> sorted list of ints."""
    out: list[int] = []
    for item in spec:
        if "-" in item:
            a, b = item.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(item))
    return sorted(set(out))


def table(ds: LeRobotDataset) -> pd.DataFrame:
    """Tabular frames (no images) as a DataFrame."""
    cols = [STATE, ACTION, "timestamp", "frame_index", "episode_index", "index", "task_index"]
    return ds.hf_dataset.select_columns(cols).with_format("numpy").to_pandas()


def stack(col: pd.Series) -> np.ndarray:
    return np.stack(col.to_numpy()).astype(np.float64)


def video_audit(ds: LeRobotDataset, df: pd.DataFrame, n_per_episode: int, seed: int) -> dict:
    """Decode sampled frames and compare their presentation time to the requested time.

    Requested time = episode's from_timestamp in its video file + table timestamp.
    """
    rng = np.random.default_rng(seed)
    per_cam: dict[str, list[dict]] = {k: [] for k in ds.meta.video_keys}
    decoders: dict[str, VideoDecoder] = {}
    for ep, g in df.groupby("episode_index"):
        meta = ds.meta.episodes[int(ep)]
        idx = np.sort(rng.choice(len(g), size=min(n_per_episode, len(g)), replace=False))
        idx = np.unique(np.concatenate([[0, len(g) - 1], idx]))  # always first and last frame
        ts = g["timestamp"].to_numpy(dtype=np.float64)[idx]
        for key in ds.meta.video_keys:
            path = str(ds.root / ds.meta.get_video_file_path(int(ep), key))
            dec = decoders.setdefault(path, VideoDecoder(path))
            from_ts = float(meta[f"videos/{key}/from_timestamp"])
            to_ts = float(meta[f"videos/{key}/to_timestamp"])
            requested = from_ts + ts
            # Same frame choice as LeRobot's loader: index = round(t * average_fps)
            # (lerobot/datasets/video_utils.py, decode_video_frames_torchcodec).
            fps_v = dec.metadata.average_fps
            frames = dec.get_frames_at(indices=[round(x * fps_v) for x in requested])
            o = video_offsets(requested, frames.pts_seconds.numpy())
            o["n_over_lerobot_tolerance_1e-4"] = int(
                np.sum(np.abs(frames.pts_seconds.numpy() - requested) > 1e-4)
            )
            o.update(
                episode_index=int(ep),
                video_span_s=round(to_ts - from_ts, 6),
                table_span_s=round(len(g) / ds.fps, 6),
                decoded_shape=list(frames.data.shape[1:]),
            )
            per_cam[key].append(o)
    summary = {}
    for key, rows in per_cam.items():
        mx = max(r["max_abs_s"] for r in rows)
        summary[key] = {
            "episodes": len(rows),
            "frames_sampled": int(sum(r["n_sampled"] for r in rows)),
            "max_abs_offset_s": mx,
            "frames_over_lerobot_tolerance_1e-4": int(sum(r["n_over_lerobot_tolerance_1e-4"] for r in rows)),
            "episodes_span_mismatch": int(sum(abs(r["video_span_s"] - r["table_span_s"]) > 1e-3 for r in rows)),
            "per_episode": rows,
        }
    return summary


def plot_episode(ds: LeRobotDataset, df: pd.DataFrame, ep: int, names: dict, outdir: Path) -> list[str]:
    """Frame strips per camera, state/action trajectories, state-vs-action overlay."""
    outdir.mkdir(parents=True, exist_ok=True)
    g = df[df.episode_index == ep]
    s, a, t = stack(g[STATE]), stack(g[ACTION]), g["timestamp"].to_numpy()
    files = []

    # Frame strip: start / middle / end for each camera (via LeRobot's own loader).
    start = int(g["index"].iloc[0]) - int(df["index"].iloc[0])  # position inside this subset
    picks = [0, len(g) // 2, len(g) - 1]
    cams = ds.meta.video_keys
    fig, axes = plt.subplots(len(cams), 3, figsize=(9, 3 * len(cams)))
    for r, cam in enumerate(cams):
        for c, p in enumerate(picks):
            img = ds[start + p][cam].permute(1, 2, 0).numpy()
            axes[r, c].imshow(img)
            axes[r, c].set_title(f"{cam.split('.')[-1]} t={t[p]:.1f}s", fontsize=8)
            axes[r, c].axis("off")
    fig.suptitle(f"episode {ep}: {ds.meta.tasks.index[int(g.task_index.iloc[0])]}", fontsize=9)
    f = outdir / f"ep{ep}_frames.png"
    fig.savefig(f, dpi=90, bbox_inches="tight")
    plt.close(fig)
    files.append(str(f.relative_to(ROOT)))

    for arr, key in ((s, STATE), (a, ACTION)):
        fig, axes = plt.subplots(arr.shape[1], 1, figsize=(8, 1.3 * arr.shape[1]), sharex=True)
        for i in range(arr.shape[1]):
            axes[i].plot(t, arr[:, i], lw=1)
            axes[i].set_ylabel(names[key][i], fontsize=7, rotation=0, ha="right")
        axes[-1].set_xlabel("time (s)")
        fig.suptitle(f"episode {ep} {key}", fontsize=9)
        f = outdir / f"ep{ep}_{key.split('.')[-1]}.png"
        fig.savefig(f, dpi=90, bbox_inches="tight")
        plt.close(fig)
        files.append(str(f.relative_to(ROOT)))

    # Overlay: action dims 0-2 vs the next-step change in state dims 0-2 (tests "delta" semantics).
    ds_next = np.diff(s[:, :3], axis=0)
    fig, axes = plt.subplots(3, 1, figsize=(8, 5), sharex=True)
    for i in range(3):
        ax = axes[i]
        ax.plot(t[:-1], a[:-1, i], lw=1, label=f"action[{i}]")
        ax2 = ax.twinx()
        ax2.plot(t[:-1], ds_next[:, i], lw=1, color="tab:orange", label=f"state[{i}](t+1)-state[{i}](t)")
        ax.set_ylabel(f"a[{i}]", fontsize=7)
        ax2.set_ylabel(f"Δs[{i}]", fontsize=7, color="tab:orange")
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(f"episode {ep}: action vs next-step state change (blue: action, orange: Δstate)", fontsize=9)
    f = outdir / f"ep{ep}_action_vs_dstate.png"
    fig.savefig(f, dpi=90, bbox_inches="tight")
    plt.close(fig)
    files.append(str(f.relative_to(ROOT)))
    return files


def semantics_evidence(df: pd.DataFrame) -> dict:
    """Numbers that help decide absolute-vs-delta actions and identify the gripper."""
    rows = []
    for _ep, g in df.groupby("episode_index"):
        s, a = stack(g[STATE]), stack(g[ACTION])
        rows.append((s, a))
    s_all = np.concatenate([r[0] for r in rows])
    a_all = np.concatenate([r[1] for r in rows])
    corr_delta, corr_abs, gain = [], [], []
    for i in range(3):
        d = np.concatenate([np.diff(r[0][:, i]) for r in rows])
        av = np.concatenate([r[1][:-1, i] for r in rows])
        corr_delta.append(float(np.corrcoef(av, d)[0, 1]))
        corr_abs.append(float(np.corrcoef(a_all[:, i], s_all[:, i])[0, 1]))
        gain.append(float(np.polyfit(av, d, 1)[0]))
    uniq = {i: np.unique(np.round(a_all[:, i], 4)).size for i in range(a_all.shape[1])}
    # Gripper direction: change in finger opening (state6 - state7) over the next 5 frames,
    # grouped by the sign of action[6].
    dwidth = {+1.0: [], -1.0: []}
    for s, a in rows:
        width = s[:, 6] - s[:, 7]
        for t in range(len(a) - 5):
            dwidth[float(np.sign(a[t, 6]))].append(width[t + 5] - width[t])
    gripper = {
        f"mean Δ(state6-state7) over next 5 frames | action6={k:+.0f}": float(np.mean(v)) if v else None
        for k, v in dwidth.items()
    }
    return {
        **gripper,
        "corr(action[i], state[i](t+1)-state[i](t)) for i=0..2": corr_delta,
        "corr(action[i], state[i]) for i=0..2": corr_abs,
        "slope of Δstate on action, i=0..2 (state units per action unit)": gain,
        "n_unique_values_per_action_dim (rounded 1e-4)": uniq,
        "action_dim6_values": sorted(np.unique(np.round(a_all[:, 6], 4)).tolist())[:10],
        "state_dims_6_7_range": [[float(s_all[:, j].min()), float(s_all[:, j].max())] for j in (6, 7)],
        "state6_plus_state7_abs_max": float(np.abs(s_all[:, 6] + s_all[:, 7]).max()),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-id", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--episodes", nargs="+", required=True)
    p.add_argument("--video-samples-per-episode", type=int, default=10)
    p.add_argument("--plot-episodes", nargs="*", type=int, default=[])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "reports" / "dataset_inspection.json"))
    p.add_argument("--figdir", default=str(ROOT / "reports" / "figures" / "dataset"))
    args = p.parse_args()

    eps = parse_episodes(args.episodes)
    t0 = time.time()
    ds = LeRobotDataset(args.repo_id, revision=args.revision, episodes=eps)
    load_s = time.time() - t0
    df = table(ds)
    feats = ds.meta.info["features"]
    names = {k: (feats[k].get("names") or [f"{k}[{i}]" for i in range(feats[k]["shape"][0])]) for k in (STATE, ACTION)}
    # LIBERO stores a single placeholder name ("state"/"actions"); expand to per-dim labels.
    for k in names:
        if len(names[k]) != feats[k]["shape"][0]:
            names[k] = [f"{k}[{i}]" for i in range(feats[k]["shape"][0])]

    present = set(df["episode_index"].unique().tolist())
    lengths = df.groupby("episode_index").size()
    expected_keys = set(feats)
    sample_keys = set(ds[0].keys())

    audits = [audit_timestamps(int(e), g["timestamp"].to_numpy(), ds.fps) for e, g in df.groupby("episode_index")]
    ts_summary = {
        "episodes_not_strictly_increasing": [a.episode_index for a in audits if not a.strictly_increasing],
        "max_abs_interval_error_s": max(a.max_abs_interval_error for a in audits),
        "episodes_first_timestamp_nonzero": [a.episode_index for a in audits if abs(a.first_timestamp) > 1e-6],
        "timestamp_dtype": str(df["timestamp"].dtype),
    }
    t1 = time.time()
    vid = video_audit(ds, df, args.video_samples_per_episode, args.seed)
    vid_s = time.time() - t1

    tasks = ds.meta.tasks
    task_counts = df.groupby("episode_index").task_index.first().value_counts().sort_index()
    report = {
        "label": "measured",
        "dataset": {"repo_id": args.repo_id, "revision": args.revision, "codebase_version": ds.meta.info["codebase_version"]},
        "episodes_requested": len(eps),
        "episodes_loaded": len(present),
        "episodes_missing": sorted(set(eps) - present),
        "frames": int(len(df)),
        "fps": ds.fps,
        "tasks": {int(i): {"text": tasks.index[int(i)], "episodes": int(c)} for i, c in task_counts.items()},
        "cameras": {k: {"shape_hwc": feats[k]["shape"], "codec": (feats[k].get("info") or {}).get("video.codec")} for k in ds.meta.video_keys},
        "state": {"dim": feats[STATE]["shape"][0], "names_in_metadata": feats[STATE].get("names"), "per_dim": per_dim_stats(stack(df[STATE]), names[STATE])},
        "action": {"dim": feats[ACTION]["shape"][0], "names_in_metadata": feats[ACTION].get("names"), "per_dim": per_dim_stats(stack(df[ACTION]), names[ACTION])},
        "episode_length_frames": {"min": int(lengths.min()), "median": float(lengths.median()), "max": int(lengths.max()), "mean": float(lengths.mean())},
        "missing_keys_in_sample": sorted(expected_keys - sample_keys),
        "timestamps": ts_summary,
        "video_timestamp_audit": {
            "method": f"{args.video_samples_per_episode} random + first + last frame per episode per camera; frame index = round(t * fps) as in LeRobot's loader; offset = |pts - t|",
            "tolerance_reference_s": {"lerobot_default_tolerance_s": 1e-4, "half_frame_s": 0.5 / ds.fps},
            "cameras": vid,
            "seconds": round(vid_s, 1),
        },
        "semantics_evidence": semantics_evidence(df),
        "timing_s": {"load": round(load_s, 1), "video_audit": round(vid_s, 1)},
    }
    figs = []
    for ep in args.plot_episodes:
        figs += plot_episode(ds, df, ep, names, Path(args.figdir))
    report["figures"] = figs
    for k in report["video_timestamp_audit"]["cameras"]:
        report["video_timestamp_audit"]["cameras"][k].pop("per_episode") if len(eps) > 20 else None

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str) + "\n")
    brief = {k: report[k] for k in ("episodes_loaded", "episodes_missing", "frames", "fps", "episode_length_frames", "timestamps", "missing_keys_in_sample")}
    print(json.dumps(brief, indent=1))
    for cam, v in vid.items():
        print(f"video {cam}: frames_sampled={v['frames_sampled']} max_abs_offset_s={v['max_abs_offset_s']:.2e} over_1e-4={v['frames_over_lerobot_tolerance_1e-4']} span_mismatch_eps={v['episodes_span_mismatch']}")
    print(json.dumps(report["semantics_evidence"], indent=1))
    print(f"-> wrote {out} and {len(figs)} figures")


if __name__ == "__main__":
    main()

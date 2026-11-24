"""Spec 03 validation rules. One pure function per rule: check_xxx(episode, config) -> list[Issue].

Rules, thresholds and their justification: docs/validation_rules.md.
ERROR   = the episode must not be trained on.
WARNING = a human should review it; the episode stays usable by default.
Nothing here deletes, repairs, interpolates or fills data.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

from robotboot.data.ingest import DatasetSpec, Episode
from robotboot.data.sync import LEROBOT_TOLERANCE_S, EpisodeSync, episode_sync

ERROR, WARNING = "ERROR", "WARNING"


@dataclass
class Issue:
    rule_id: str
    severity: str
    episode_index: int
    frame_start: int | None
    frame_end: int | None
    measured: float | str | None
    threshold: float | str | None
    message: str


@dataclass
class Thresholds:
    """Every number is justified in docs/validation_rules.md."""

    timestamp_tolerance_s: float = LEROBOT_TOLERANCE_S  # W01 / E08
    video_noise_floor_s: float = 1e-5  # W02: above float32 rounding (measured max 7.6e-7 s)
    robust_z: float = 3.5  # W03, W06, W07 (Iglewicz & Hoaglin modified z-score)
    near_bound_fraction: float = 0.9  # W04: |a| >= 0.9 * bound
    near_bound_min_run: int = 10  # W04: frames (= 1.0 s at 10 fps)
    constant_range: float = 1e-8  # W05: max - min below this = constant
    exact_duplicate_distance: float = 1e-9  # W07
    fingerprint_points: int = 32  # W07 resampling length


@dataclass
class DatasetContext:
    """Dataset-level reference values that some per-episode rules compare against.

    Computed once from all episodes by `build_context` (median/MAD per task, fingerprints, sync).
    """

    length_ref: dict[int, tuple[float, float]] = field(default_factory=dict)  # task -> (median, MAD)
    motion_ref: dict[int, tuple[float, float]] = field(default_factory=dict)
    near_duplicates: dict[int, tuple[int, float]] = field(default_factory=dict)  # ep -> (partner, dist)
    nn_distance_ref: tuple[float, float] | None = None
    sync: dict[int, EpisodeSync] = field(default_factory=dict)


@dataclass
class ValidationConfig:
    spec: DatasetSpec
    thresholds: Thresholds = field(default_factory=Thresholds)
    context: DatasetContext = field(default_factory=DatasetContext)


def _issue(rule: str, sev: str, ep: Episode, msg: str, measured=None, threshold=None, start=None, end=None) -> Issue:
    return Issue(rule, sev, ep.episode_index, start, end, measured, threshold, msg)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end_inclusive) of each run of True."""
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def robust_z(x: float, median: float, mad: float) -> float:
    """Modified z-score 0.6745 (x - median) / MAD (Iglewicz & Hoaglin 1993). MAD=0 -> 0 or inf."""
    if mad == 0:
        return 0.0 if x == median else float("inf") * np.sign(x - median)
    return 0.6745 * (x - median) / mad


def median_mad(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    med = float(np.median(x))
    return med, float(np.median(np.abs(x - med)))


# ---------------------------------------------------------------- ERROR rules


def check_action_dim(ep: Episode, cfg: ValidationConfig) -> list[Issue]:
    """E01: action width must equal the expected action_dim."""
    w = ep.action.shape[1] if ep.action.ndim == 2 else -1
    if w != cfg.spec.action_dim:
        return [_issue("E01", ERROR, ep, f"action has {w} dims, expected {cfg.spec.action_dim}", w, cfg.spec.action_dim)]
    return []


def check_state_dim(ep: Episode, cfg: ValidationConfig) -> list[Issue]:
    """E02: state width must equal the expected state_dim."""
    w = ep.state.shape[1] if ep.state.ndim == 2 else -1
    if w != cfg.spec.state_dim:
        return [_issue("E02", ERROR, ep, f"state has {w} dims, expected {cfg.spec.state_dim}", w, cfg.spec.state_dim)]
    return []


def check_finite(ep: Episode, cfg: ValidationConfig) -> list[Issue]:
    """E03: no NaN or inf anywhere in state or action."""
    out = []
    for name, arr in (("state", ep.state), ("action", ep.action)):
        bad = ~np.isfinite(arr)
        if bad.any():
            rows = np.where(bad.any(axis=1))[0]
            out.append(
                _issue("E03", ERROR, ep, f"{int(bad.sum())} non-finite values in {name} (dims {sorted(set(np.where(bad)[1].tolist()))})",
                       int(bad.sum()), 0, int(rows[0]), int(rows[-1]))
            )
    return out


def check_task(ep: Episode, cfg: ValidationConfig) -> list[Issue]:
    """E04: instruction present and non-empty."""
    if ep.task is None or not str(ep.task).strip():
        return [_issue("E04", ERROR, ep, f"missing or empty task instruction (task_index {ep.task_index})", repr(ep.task), "non-empty")]
    return []


def check_timestamps_monotonic(ep: Episode, cfg: ValidationConfig) -> list[Issue]:
    """E05: table timestamps strictly increasing (no duplicates, no backwards steps)."""
    d = np.diff(ep.timestamps)
    bad = np.where(d <= 0)[0]
    if bad.size:
        return [_issue("E05", ERROR, ep, f"{bad.size} non-increasing timestamp steps ({int((d == 0).sum())} duplicates)",
                       float(d.min()), "> 0", int(bad[0]), int(bad[-1] + 1))]
    return []


def check_cameras_present(ep: Episode, cfg: ValidationConfig) -> list[Issue]:
    """E06: every expected camera exists for the episode and decodes."""
    out = []
    sync = cfg.context.sync.get(ep.episode_index)
    for cam in cfg.spec.cameras:
        if cam not in ep.cameras:
            out.append(_issue("E06", ERROR, ep, f"camera {cam} missing", "missing", "present"))
        elif sync is not None and sync.cameras[cam].error:
            out.append(_issue("E06", ERROR, ep, f"camera {cam} undecodable: {sync.cameras[cam].error}", "undecodable", "decodes"))
    return out


def check_action_bounds(ep: Episode, cfg: ValidationConfig) -> list[Issue]:
    """E07: action inside the documented hard bounds [action_low, action_high]."""
    lo, hi = cfg.spec.action_low, cfg.spec.action_high
    with np.errstate(invalid="ignore"):
        bad = (ep.action < lo) | (ep.action > hi)
    if bad.any():
        rows = np.where(bad.any(axis=1))[0]
        worst = float(np.nanmax(np.abs(ep.action[bad])))
        return [_issue("E07", ERROR, ep, f"{int(bad.sum())} action values outside [{lo}, {hi}] (dims {sorted(set(np.where(bad)[1].tolist()))})",
                       worst, f"[{lo}, {hi}]", int(rows[0]), int(rows[-1]))]
    return []


def check_video_alignment(ep: Episode, cfg: ValidationConfig) -> list[Issue]:
    """E08: decoded frames within LeRobot's tolerance and the video segment not shorter than the table.

    LeRobot's loader raises FrameTimestampError for such frames, so training would crash on them.
    """
    sync = cfg.context.sync.get(ep.episode_index)
    if sync is None:
        return []
    tol = cfg.thresholds.timestamp_tolerance_s
    out = []
    for cam, s in sync.cameras.items():
        if s.error:
            continue  # reported by E06
        if s.n_over_tolerance:
            out.append(_issue("E08", ERROR, ep, f"{cam}: {s.n_over_tolerance}/{s.n_checked} checked frames decode > {tol} s from their timestamp",
                              s.max_abs_offset_s, tol, s.first_bad_position, None))
        if s.n_segment_frames is not None and s.n_segment_frames < s.n_table_frames:
            out.append(_issue("E08", ERROR, ep, f"{cam}: video segment has {s.n_segment_frames} frames, table has {s.n_table_frames} (dropped frames)",
                              s.n_segment_frames, s.n_table_frames))
    return out


def check_task_in_suite(ep: Episode, cfg: ValidationConfig) -> list[Issue]:
    """E09: the episode's task belongs to the configured suite, and only one task per episode."""
    out = []
    if ep.task_index not in cfg.spec.task_indices:
        out.append(_issue("E09", ERROR, ep, f"task_index {ep.task_index} not in configured suite", ep.task_index, str(list(cfg.spec.task_indices))))
    n = ep.metadata.get("n_task_indices_in_episode", 1)
    if n != 1:
        out.append(_issue("E09", ERROR, ep, f"{n} different task_index values inside one episode", n, 1))
    return out


def check_frame_index(ep: Episode, cfg: ValidationConfig) -> list[Issue]:
    """E10: episode boundaries intact: frame_index == 0..n-1, length matches metadata, >= 2 frames."""
    out = []
    n = ep.n_frames
    if n < 2:
        out.append(_issue("E10", ERROR, ep, f"episode has {n} frames", n, ">= 2"))
    if not np.array_equal(ep.frame_index, np.arange(n)):
        bad = np.where(ep.frame_index != np.arange(n))[0]
        out.append(_issue("E10", ERROR, ep, "frame_index is not 0..n-1 (episode boundary broken)", int(bad.size), 0, int(bad[0]), int(bad[-1])))
    lm = ep.metadata.get("length_meta")
    if lm is not None and lm != n:
        out.append(_issue("E10", ERROR, ep, f"episode metadata length {lm} != {n} table rows", n, lm))
    return out


# ---------------------------------------------------------------- WARNING rules


def check_interval_jitter(ep: Episode, cfg: ValidationConfig) -> list[Issue]:
    """W01: every inter-frame interval within 1/fps +- tolerance (positive steps only; E05 covers <= 0)."""
    d = np.diff(ep.timestamps)
    tol = cfg.thresholds.timestamp_tolerance_s
    err = np.abs(d - 1.0 / ep.fps)
    bad = np.where((err > tol) & (d > 0))[0]
    if bad.size:
        return [_issue("W01", WARNING, ep, f"{bad.size} intervals deviate from 1/fps={1 / ep.fps:.4f} s by > {tol} s",
                       float(err[bad].max()), tol, int(bad[0]), int(bad[-1] + 1))]
    return []


def check_video_minor(ep: Episode, cfg: ValidationConfig) -> list[Issue]:
    """W02: loadable but imperfect video: offsets above float noise yet within tolerance, or extra frames."""
    sync = cfg.context.sync.get(ep.episode_index)
    if sync is None:
        return []
    th = cfg.thresholds
    out = []
    for cam, s in sync.cameras.items():
        if s.error or s.max_abs_offset_s is None:
            continue
        if th.video_noise_floor_s < s.max_abs_offset_s <= th.timestamp_tolerance_s:
            out.append(_issue("W02", WARNING, ep, f"{cam}: max video offset {s.max_abs_offset_s:.2e} s (above noise floor, within tolerance)",
                              s.max_abs_offset_s, th.video_noise_floor_s))
        if s.n_segment_frames is not None and s.n_segment_frames > s.n_table_frames:
            out.append(_issue("W02", WARNING, ep, f"{cam}: video segment has {s.n_segment_frames - s.n_table_frames} more frames than the table",
                              s.n_segment_frames, s.n_table_frames))
    return out


def check_length_outlier(ep: Episode, cfg: ValidationConfig) -> list[Issue]:
    """W03: episode length is a robust outlier within its task (|modified z| > 3.5)."""
    ref = cfg.context.length_ref.get(ep.task_index)
    if ref is None:
        return []
    z = robust_z(ep.n_frames, *ref)
    if abs(z) > cfg.thresholds.robust_z:
        return [_issue("W03", WARNING, ep, f"length {ep.n_frames} frames vs task median {ref[0]:.0f} (MAD {ref[1]:.1f}), z={z:.1f}",
                       round(z, 2), cfg.thresholds.robust_z)]
    return []


def check_near_bounds(ep: Episode, cfg: ValidationConfig) -> list[Issue]:
    """W04: a continuous action dim (not the binary gripper) stays near its bound for a sustained run."""
    th, spec = cfg.thresholds, cfg.spec
    bound = th.near_bound_fraction * min(abs(spec.action_low), abs(spec.action_high))
    out = []
    for i in range(ep.action.shape[1]):
        if i == spec.gripper_action_index:
            continue
        runs = [r for r in _runs(np.abs(ep.action[:, i]) >= bound) if r[1] - r[0] + 1 >= th.near_bound_min_run]
        if runs:
            longest = max(runs, key=lambda r: r[1] - r[0])
            out.append(_issue("W04", WARNING, ep, f"action[{i}] |a| >= {bound:.2f} for {longest[1] - longest[0] + 1} consecutive frames",
                              longest[1] - longest[0] + 1, th.near_bound_min_run, longest[0], longest[1]))
    return out


def check_constant_dims(ep: Episode, cfg: ValidationConfig) -> list[Issue]:
    """W05: a state or action dimension never changes during the episode (possible dead sensor)."""
    out = []
    for name, arr in (("state", ep.state), ("action", ep.action)):
        if arr.ndim != 2 or arr.shape[0] < 2:
            continue
        rng = np.nanmax(arr, axis=0) - np.nanmin(arr, axis=0)
        for i in np.where(rng <= cfg.thresholds.constant_range)[0]:
            out.append(_issue("W05", WARNING, ep, f"{name}[{i}] constant ({arr[0, i]:.4g}) over the whole episode", float(rng[i]), cfg.thresholds.constant_range))
    return out


def eef_path_length(ep: Episode, spec: DatasetSpec) -> float:
    """Total end-effector travel: sum of |Δ position| over frames (state units, metres [inferred])."""
    p = ep.state[:, list(spec.eef_position_state_indices)]
    return float(np.nansum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


def check_low_motion(ep: Episode, cfg: ValidationConfig) -> list[Issue]:
    """W06: end-effector path length is a low robust outlier within its task (modified z < -3.5)."""
    ref = cfg.context.motion_ref.get(ep.task_index)
    if ref is None or ep.state.shape[1] < max(cfg.spec.eef_position_state_indices) + 1:
        return []
    m = eef_path_length(ep, cfg.spec)
    z = robust_z(m, *ref)
    if z < -cfg.thresholds.robust_z:
        return [_issue("W06", WARNING, ep, f"eef path {m:.3f} vs task median {ref[0]:.3f}, z={z:.1f}", round(z, 2), -cfg.thresholds.robust_z)]
    return []


def check_near_duplicate(ep: Episode, cfg: ValidationConfig) -> list[Issue]:
    """W07: this episode's state+action trajectory nearly equals another episode's."""
    hit = cfg.context.near_duplicates.get(ep.episode_index)
    if hit is None:
        return []
    partner, dist = hit
    return [_issue("W07", WARNING, ep, f"near-duplicate of episode {partner} (fingerprint distance {dist:.3g})", dist, "see docs/validation_rules.md")]


def check_gripper_binary(ep: Episode, cfg: ValidationConfig) -> list[Issue]:
    """W08: the gripper action takes only the values -1 and +1 (measured contract, Spec 02)."""
    g = cfg.spec.gripper_action_index
    if ep.action.ndim != 2 or ep.action.shape[1] <= g:
        return []
    col = ep.action[:, g]
    bad = np.where(~np.isin(col, (-1.0, 1.0)))[0]
    if bad.size:
        return [_issue("W08", WARNING, ep, f"{bad.size} gripper actions not in {{-1, +1}}", float(col[bad[0]]), "{-1, +1}", int(bad[0]), int(bad[-1]))]
    return []


RULES: dict[str, tuple[str, Callable[[Episode, ValidationConfig], list[Issue]]]] = {
    "E01": (ERROR, check_action_dim),
    "E02": (ERROR, check_state_dim),
    "E03": (ERROR, check_finite),
    "E04": (ERROR, check_task),
    "E05": (ERROR, check_timestamps_monotonic),
    "E06": (ERROR, check_cameras_present),
    "E07": (ERROR, check_action_bounds),
    "E08": (ERROR, check_video_alignment),
    "E09": (ERROR, check_task_in_suite),
    "E10": (ERROR, check_frame_index),
    "W01": (WARNING, check_interval_jitter),
    "W02": (WARNING, check_video_minor),
    "W03": (WARNING, check_length_outlier),
    "W04": (WARNING, check_near_bounds),
    "W05": (WARNING, check_constant_dims),
    "W06": (WARNING, check_low_motion),
    "W07": (WARNING, check_near_duplicate),
    "W08": (WARNING, check_gripper_binary),
}

# ---------------------------------------------------------------- dataset context


def fingerprint(ep: Episode, n_points: int) -> np.ndarray | None:
    """State+action trajectory resampled to n_points (linear interpolation over normalized time)."""
    if ep.n_frames < 2 or ep.state.ndim != 2 or ep.action.ndim != 2:
        return None
    x = np.concatenate([ep.state, ep.action], axis=1)
    if not np.isfinite(x).all():
        return None
    src = np.linspace(0, 1, ep.n_frames)
    dst = np.linspace(0, 1, n_points)
    return np.stack([np.interp(dst, src, x[:, j]) for j in range(x.shape[1])], axis=1)


def near_duplicate_search(episodes: list[Episode], th: Thresholds) -> tuple[dict[int, tuple[int, float]], tuple[float, float] | None, dict[int, float]]:
    """Nearest-neighbour fingerprint distance for every episode; flag the low-tail outliers.

    Distance = RMS over (points x dims) of the difference of fingerprints, each dim divided by its
    std over all episodes (so metres and radians weigh equally). Only episodes with the same
    fingerprint width are compared. Flag if the distance is <= exact_duplicate_distance or its
    modified z-score among all nearest-neighbour distances is < -robust_z.
    """
    fps_ = {e.episode_index: fingerprint(e, th.fingerprint_points) for e in episodes}
    fps_ = {k: v for k, v in fps_.items() if v is not None}
    widths = Counter(v.shape[1] for v in fps_.values())
    if not widths:
        return {}, None, {}
    w = widths.most_common(1)[0][0]
    ids = [k for k, v in fps_.items() if v.shape[1] == w]
    F = np.stack([fps_[k] for k in ids])  # [E, P, D]
    scale = F.reshape(-1, w).std(axis=0)
    scale[scale == 0] = 1.0
    G = (F / scale).reshape(len(ids), -1)
    sq = (G**2).sum(1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * G @ G.T, 0.0) / G.shape[1]
    np.fill_diagonal(d2, np.inf)
    dist = np.sqrt(d2)
    nn = dist.argmin(1)
    nnd = dist[np.arange(len(ids)), nn]
    ref = median_mad(nnd)
    flagged = {}
    for i, k in enumerate(ids):
        if nnd[i] <= th.exact_duplicate_distance or robust_z(nnd[i], *ref) < -th.robust_z:
            flagged[k] = (ids[nn[i]], float(nnd[i]))
    return flagged, ref, {k: float(nnd[i]) for i, k in enumerate(ids)}


def build_context(episodes: list[Episode], cfg: ValidationConfig, n_random_video: int | None, seed: int,
                  with_video: bool = True) -> dict:
    """Fill cfg.context from all episodes. Returns extra raw numbers for the report."""
    ctx = cfg.context
    by_task: dict[int, list[Episode]] = {}
    for e in episodes:
        by_task.setdefault(e.task_index, []).append(e)
    lengths, motions = {}, {}
    for t, eps in by_task.items():
        ctx.length_ref[t] = median_mad(np.array([e.n_frames for e in eps]))
        ok = [e for e in eps if e.state.ndim == 2 and e.state.shape[1] > max(cfg.spec.eef_position_state_indices)]
        if ok:
            motions[t] = [eef_path_length(e, cfg.spec) for e in ok]
            ctx.motion_ref[t] = median_mad(np.array(motions[t]))
        lengths[t] = [e.n_frames for e in eps]
    ctx.near_duplicates, ctx.nn_distance_ref, nn_all = near_duplicate_search(episodes, cfg.thresholds)
    if with_video:
        for e in episodes:
            ctx.sync[e.episode_index] = episode_sync(e, list(cfg.spec.cameras), n_random_video, seed)
    return {"nn_distance": nn_all, "eef_path_by_task": motions, "length_by_task": lengths}


# ---------------------------------------------------------------- runner


@dataclass
class ValidationReport:
    n_episodes: int
    issues: list[Issue]
    rules: list[str]

    def errors_by_episode(self) -> dict[int, list[Issue]]:
        out: dict[int, list[Issue]] = {}
        for i in self.issues:
            if i.severity == ERROR:
                out.setdefault(i.episode_index, []).append(i)
        return out

    def invalid_episodes(self) -> set[int]:
        return set(self.errors_by_episode())

    def counts_by_rule(self) -> dict[str, dict[str, int]]:
        """rule -> {issues, episodes}."""
        out = {r: {"issues": 0, "episodes": 0} for r in self.rules}
        seen: dict[str, set[int]] = {r: set() for r in self.rules}
        for i in self.issues:
            out[i.rule_id]["issues"] += 1
            seen[i.rule_id].add(i.episode_index)
        for r in self.rules:
            out[r]["episodes"] = len(seen[r])
        return out

    def to_dict(self) -> dict:
        return {
            "n_episodes": self.n_episodes,
            "n_invalid": len(self.invalid_episodes()),
            "invalid_episodes": sorted(self.invalid_episodes()),
            "counts_by_rule": self.counts_by_rule(),
            "issues": [asdict(i) for i in self.issues],
        }


def validate_episodes(episodes: list[Episode], cfg: ValidationConfig, rules: list[str] | None = None) -> ValidationReport:
    """Apply every rule to every episode. `cfg.context` must already be built (see build_context)."""
    rules = rules or list(RULES)
    issues: list[Issue] = []
    for e in episodes:
        for r in rules:
            sev, fn = RULES[r]
            for i in fn(e, cfg):
                assert i.rule_id == r and i.severity == sev, f"{fn.__name__} emitted {i.rule_id}/{i.severity}"
                issues.append(i)
    return ValidationReport(n_episodes=len(episodes), issues=issues, rules=rules)

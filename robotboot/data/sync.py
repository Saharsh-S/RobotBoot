"""Spec 03 sync analysis: table timing vs 1/fps and decoded-video time vs table time, per episode.

Video frames are chosen exactly as LeRobot's loader chooses them (index = round(t * fps)), so a
measured offset is the offset training would see. Measurement only; nothing is changed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from robotboot.data.ingest import Episode

# LeRobot's default tolerance_s (lerobot/datasets/lerobot_dataset.py: tolerance_s=1e-4). Its
# video loader raises FrameTimestampError when a decoded frame is further than this from the
# requested time (lerobot/datasets/video_utils.py).
LEROBOT_TOLERANCE_S = 1e-4


@dataclass
class IntervalStats:
    n_intervals: int
    expected_s: float
    mean_s: float
    std_s: float
    min_s: float
    max_s: float
    max_abs_error_s: float


def interval_stats(timestamps: np.ndarray, fps: float) -> IntervalStats:
    """Distribution of inter-frame intervals compared with 1/fps."""
    d = np.diff(np.asarray(timestamps, dtype=np.float64))
    exp = 1.0 / fps
    if d.size == 0:
        return IntervalStats(0, exp, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))
    return IntervalStats(
        n_intervals=int(d.size),
        expected_s=exp,
        mean_s=float(d.mean()),
        std_s=float(d.std()),
        min_s=float(d.min()),
        max_s=float(d.max()),
        max_abs_error_s=float(np.max(np.abs(d - exp))),
    )


def sample_positions(n_frames: int, n_random: int | None, rng: np.random.Generator) -> np.ndarray:
    """Frame positions to decode: all frames if n_random is None, else first + last + n_random."""
    if n_random is None or n_random + 2 >= n_frames:
        return np.arange(n_frames)
    pick = rng.choice(np.arange(1, n_frames - 1), size=n_random, replace=False)
    return np.unique(np.concatenate([[0, n_frames - 1], pick]))


@dataclass
class CameraSync:
    """Video-vs-table timing for one camera of one episode."""

    camera: str
    n_table_frames: int
    n_segment_frames: int | None  # frames the video metadata assigns to this episode
    n_checked: int = 0
    max_abs_offset_s: float | None = None
    median_offset_s: float | None = None  # signed: estimate of a constant clock offset
    n_over_tolerance: int = 0
    first_bad_position: int | None = None
    error: str | None = None  # set if the stream is missing or could not be decoded
    offsets_s: list[float] = field(default_factory=list, repr=False)


def camera_sync(ep: Episode, camera: str, positions: np.ndarray, tol_s: float = LEROBOT_TOLERANCE_S) -> CameraSync:
    """Decode the chosen frames of one camera and measure |decoded pts - table timestamp|."""
    cam = ep.cameras.get(camera)
    if cam is None:
        return CameraSync(camera, ep.n_frames, None, error="camera stream missing for this episode")
    try:
        n_seg = cam.segment_frames()
        _, pts = cam.decode_at(ep.timestamps[positions])
    except Exception as e:  # undecodable: report, do not repair
        return CameraSync(camera, ep.n_frames, None, error=f"{type(e).__name__}: {e}")
    signed = pts - ep.timestamps[positions]
    bad = np.abs(signed) > tol_s
    return CameraSync(
        camera=camera,
        n_table_frames=ep.n_frames,
        n_segment_frames=n_seg,
        n_checked=int(positions.size),
        max_abs_offset_s=float(np.max(np.abs(signed))),
        median_offset_s=float(np.median(signed)),
        n_over_tolerance=int(bad.sum()),
        first_bad_position=int(positions[bad][0]) if bad.any() else None,
        offsets_s=signed.tolist(),
    )


@dataclass
class EpisodeSync:
    episode_index: int
    intervals: IntervalStats
    cameras: dict[str, CameraSync]
    sampling: str

    def to_dict(self, keep_offsets: bool = False) -> dict:
        d = asdict(self)
        if not keep_offsets:
            for c in d["cameras"].values():
                c.pop("offsets_s")
        return d


def episode_sync(ep: Episode, cameras: list[str], n_random: int | None, seed: int) -> EpisodeSync:
    """Interval stats + per-camera video offsets for one episode."""
    rng = np.random.default_rng([seed, ep.episode_index])
    pos = sample_positions(ep.n_frames, n_random, rng)
    sampling = "all frames" if pos.size == ep.n_frames else f"first + last + {n_random} random frames"
    return EpisodeSync(
        episode_index=ep.episode_index,
        intervals=interval_stats(ep.timestamps, ep.fps),
        cameras={c: camera_sync(ep, c, pos) for c in cameras},
        sampling=sampling,
    )

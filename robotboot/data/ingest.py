"""Spec 03 ingestion: load episodes through LeRobot's dataset API as typed `Episode` objects.

Each Episode keeps its own boundaries (episodes are never concatenated) and exposes cameras
lazily: nothing is decoded until a caller asks for frames. Nothing is dropped, repaired or filled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_CONFIG = ROOT / "configs" / "dataset.yaml"
STATE, ACTION = "observation.state", "action"


@dataclass(frozen=True)
class DatasetSpec:
    """Pinned dataset + expected schema, read from `configs/dataset.yaml`."""

    repo_id: str
    revision: str
    episodes: tuple[int, ...]
    task_indices: tuple[int, ...]
    state_dim: int
    action_dim: int
    cameras: tuple[str, ...]
    action_low: float
    action_high: float
    gripper_action_index: int
    eef_position_state_indices: tuple[int, ...]
    split_seed: int
    test_per_task: int
    val_per_task: int

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_DATASET_CONFIG) -> "DatasetSpec":
        c = yaml.safe_load(Path(path).read_text())
        e, s = c["expected"], c["split"]
        first, last = c["episodes"]["first"], c["episodes"]["last"]
        eps = tuple(range(first, last + 1))
        if len(eps) != c["episodes"]["count"]:
            raise ValueError(f"episode range {first}-{last} has {len(eps)} != count {c['episodes']['count']}")
        return cls(
            repo_id=c["repo_id"],
            revision=c["revision"],
            episodes=eps,
            task_indices=tuple(c["task_indices"]),
            state_dim=e["state_dim"],
            action_dim=e["action_dim"],
            cameras=tuple(e["cameras"]),
            action_low=float(e["action_low"]),
            action_high=float(e["action_high"]),
            gripper_action_index=e["gripper_action_index"],
            eef_position_state_indices=tuple(e["eef_position_state_indices"]),
            split_seed=s["seed"],
            test_per_task=s["test_per_task"],
            val_per_task=s["val_per_task"],
        )


class CameraStream(Protocol):
    """One camera's video for one episode. Times are episode-relative seconds."""

    key: str

    def segment_frames(self) -> int:
        """Number of video frames that belong to this episode."""
        ...

    def decode_at(self, times_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Decode the frames LeRobot's loader would pick for `times_s`.

        Returns (frames uint8 [n, C, H, W], presentation times in episode-relative seconds).
        Raises on undecodable video.
        """
        ...


_DECODERS: dict[str, object] = {}


@dataclass
class VideoCamera:
    """Lazy accessor for an episode's segment inside a LeRobot v3 (multi-episode) mp4 file."""

    key: str
    path: Path
    from_timestamp: float
    to_timestamp: float
    fps: float

    def segment_frames(self) -> int:
        return int(round((self.to_timestamp - self.from_timestamp) * self.fps))

    def _decoder(self):
        from torchcodec.decoders import VideoDecoder

        p = str(self.path)
        if p not in _DECODERS:
            if not self.path.is_file():
                raise FileNotFoundError(p)
            _DECODERS[p] = VideoDecoder(p)
        return _DECODERS[p]

    def decode_at(self, times_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dec = self._decoder()
        requested = self.from_timestamp + np.asarray(times_s, dtype=np.float64)
        # Same frame choice as LeRobot's loader: index = round(t * average_fps)
        # (lerobot/datasets/video_utils.py, decode_video_frames_torchcodec).
        fps_v = dec.metadata.average_fps
        batch = dec.get_frames_at(indices=[round(float(t) * fps_v) for t in requested])
        pts = batch.pts_seconds.numpy().astype(np.float64) - self.from_timestamp
        return batch.data.numpy(), pts


@dataclass
class Episode:
    """One demonstration. Arrays are per frame, in recorded order."""

    episode_index: int
    task_index: int
    task: str | None
    fps: float
    timestamps: np.ndarray  # [n] float64 seconds from episode start
    frame_index: np.ndarray  # [n] int64
    state: np.ndarray  # [n, state_dim] float64
    action: np.ndarray  # [n, action_dim] float64
    cameras: dict[str, CameraStream] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return int(self.timestamps.shape[0])

    def frames(self, camera: str, positions: list[int]) -> np.ndarray:
        """Decode images (uint8 [n, C, H, W]) at the given frame positions of this episode."""
        imgs, _ = self.cameras[camera].decode_at(self.timestamps[positions])
        return imgs


def open_dataset(spec: DatasetSpec, episodes: list[int] | None = None):
    """LeRobotDataset restricted to the configured episodes, at the pinned revision."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset(spec.repo_id, revision=spec.revision, episodes=list(episodes or spec.episodes))


def load_episodes(spec: DatasetSpec, episodes: list[int] | None = None, ds=None) -> list[Episode]:
    """Load episodes as `Episode` objects. Images stay on disk until decoded on demand."""
    ds = ds if ds is not None else open_dataset(spec, episodes)
    cols = [STATE, ACTION, "timestamp", "frame_index", "episode_index", "task_index"]
    df = ds.hf_dataset.select_columns(cols).with_format("numpy").to_pandas()
    task_text = {int(i): str(t) for t, i in zip(ds.meta.tasks.index, ds.meta.tasks["task_index"])}
    out: list[Episode] = []
    # groupby keeps rows in stored order inside each episode (sort=True orders the groups only).
    for ep, g in df.groupby("episode_index", sort=True):
        ep = int(ep)
        m = ds.meta.episodes[ep]
        cams: dict[str, CameraStream] = {}
        for key in ds.meta.video_keys:
            if m.get(f"videos/{key}/from_timestamp") is None:
                continue  # missing camera: reported by rule E06, not filled in
            cams[key] = VideoCamera(
                key=key,
                path=Path(ds.root) / ds.meta.get_video_file_path(ep, key),
                from_timestamp=float(m[f"videos/{key}/from_timestamp"]),
                to_timestamp=float(m[f"videos/{key}/to_timestamp"]),
                fps=float(ds.fps),
            )
        tasks_in_ep = g["task_index"].unique()
        ti = int(tasks_in_ep[0])
        out.append(
            Episode(
                episode_index=ep,
                task_index=ti,
                task=task_text.get(ti),
                fps=float(ds.fps),
                timestamps=g["timestamp"].to_numpy(dtype=np.float64),
                frame_index=g["frame_index"].to_numpy(dtype=np.int64),
                state=_stack(g[STATE]),
                action=_stack(g[ACTION]),
                cameras=cams,
                metadata={
                    "length_meta": int(m["length"]),
                    "dataset_from_index": int(m["dataset_from_index"]),
                    "dataset_to_index": int(m["dataset_to_index"]),
                    "n_task_indices_in_episode": int(len(tasks_in_ep)),
                },
            )
        )
    return out


def _stack(col) -> np.ndarray:
    """Stack a column of per-frame vectors. Ragged widths are kept visible as an object error."""
    rows = list(col.to_numpy())
    widths = {np.asarray(r).shape for r in rows}
    if len(widths) != 1:
        raise ValueError(f"ragged per-frame vectors in one episode: shapes {sorted(widths)}")
    return np.stack(rows).astype(np.float64)

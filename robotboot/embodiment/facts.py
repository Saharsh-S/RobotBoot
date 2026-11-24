"""Facts the compatibility checker compares a robot config against: dataset and model.

`DatasetFacts` and `ModelIO` are plain data, so `compat.check` stays a pure function and tests can
build them by hand. The `*_from_*` builders below read the real (pinned) dataset and checkpoint.
"""

from __future__ import annotations

import json
import platform
import tomllib
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DatasetFacts:
    repo_id: str
    revision: str
    robot_type: str | None
    fps: float
    state_dim: int
    action_dim: int
    state_names: list[str] | None  # None when metadata names are placeholders
    action_names: list[str] | None
    cameras: dict[str, tuple[int, int]]  # key -> (H, W)
    camera_fps: dict[str, float]
    rename_map: dict[str, str]
    n_tasks: int
    empty_tasks: int
    max_task_tokens: int | None
    action_min: list[float]
    action_max: list[float]
    state_min: list[float]
    state_max: list[float]
    unique_values_per_action_dim: list[int]
    action_values_small_set: dict[int, list[float]]  # dims with <= 3 distinct values
    # Measured: mean over dims 0..2 of corr(a_i, s_i(t+1) - s_i(t)) and corr(a_i, s_i(t))
    corr_action_vs_dstate: float | None
    corr_action_vs_state: float | None
    noop_frames: int
    n_frames: int
    gripper_action_index: int | None = None  # documented in configs/dataset.yaml expected
    semantics: dict = field(default_factory=dict)  # annotated meaning (configs/dataset.yaml)


@dataclass
class ModelIO:
    """SmolVLA input/output contract (docs/model_io.md) and what it was pretrained on."""

    checkpoint: str
    camera_slots: list[str]
    declared_state_dim: int
    declared_action_dim: int
    max_state_dim: int
    max_action_dim: int
    resize_with_padding: tuple[int, int]
    tokenizer_max_length: int
    chunk_size: int
    empty_cameras: int
    # Pretraining prior: what the pretrained action head learned to output.
    prior_embodiment: str
    prior_action_representation: str
    prior_action_mode: str
    prior_units: list[str] | None  # None = unknown
    prior_sources: list[str]
    padding_probe: dict | None  # docs/padding_probe.json (measured), if present


@dataclass
class SoftwareFacts:
    python: str
    requires_python: str
    installed: dict[str, str | None]
    locked: dict[str, str | None]


PRIOR_SOURCES = [
    "checkpoint normalizer stats only hold so100 / so100-red / so100-blue action entries (docs/model_io.md §4)",
    "checkpoint input/output features: state (6,), action (6,) (docs/smolvla_config.json)",
    "SmolVLA paper arXiv 2506.01844: pretrained on community SO-100 datasets",
    "SO-100/101 record absolute goal joint positions: lerobot/robots/so_follower/so_follower.py line 212 (Goal_Position)",
]


def model_io_from_checkpoint(config_json: Path = ROOT / "docs" / "smolvla_config.json",
                             probe_json: Path = ROOT / "docs" / "padding_probe.json") -> ModelIO:
    c = json.loads(Path(config_json).read_text())
    ck = yaml.safe_load((ROOT / "configs" / "checkpoint.yaml").read_text())
    feats = c["input_features"]
    return ModelIO(
        checkpoint=f"{ck['policy']['repo_id']}@{ck['policy']['revision'][:8]}",
        camera_slots=sorted(k for k, v in feats.items() if v["type"] == "VISUAL"),
        declared_state_dim=feats["observation.state"]["shape"][0],
        declared_action_dim=c["output_features"]["action"]["shape"][0],
        max_state_dim=c["max_state_dim"],
        max_action_dim=c["max_action_dim"],
        resize_with_padding=tuple(c["resize_imgs_with_padding"]),
        tokenizer_max_length=c["tokenizer_max_length"],
        chunk_size=c["chunk_size"],
        empty_cameras=c["empty_cameras"],
        prior_embodiment="SO-100 (6-DoF: 5 joints + gripper)",
        prior_action_representation="joint_position",
        prior_action_mode="absolute",
        prior_units=None,  # community datasets used different LeRobot motor normalizations: unknown
        prior_sources=PRIOR_SOURCES,
        padding_probe=json.loads(Path(probe_json).read_text()) if Path(probe_json).exists() else None,
    )


def software_facts(packages=("lerobot", "torch", "transformers", "torchcodec", "datasets")) -> SoftwareFacts:
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    locked = {p["name"]: p["version"] for p in lock.get("package", [])}
    proj = tomllib.loads((ROOT / "pyproject.toml").read_text())

    def inst(name: str) -> str | None:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    return SoftwareFacts(
        python=platform.python_version(),
        requires_python=proj["project"]["requires-python"],
        installed={p: inst(p) for p in packages},
        locked={p: locked.get(p) for p in packages},
    )


def _names(feat: dict, dim: int) -> list[str] | None:
    n = feat.get("names")
    if isinstance(n, dict):
        n = [x for v in n.values() for x in v]
    return list(n) if n and len(n) == dim else None


def dataset_facts_from_config(dataset_yaml: Path = ROOT / "configs" / "dataset.yaml") -> DatasetFacts:
    """Read metadata and measure ranges/semantics over the configured episodes (local cache)."""
    from transformers import AutoTokenizer

    from robotboot.data.ingest import DatasetSpec, load_episodes, open_dataset
    from robotboot.model import CheckpointSpec, pinned_backbone_path

    c = yaml.safe_load(Path(dataset_yaml).read_text())
    spec = DatasetSpec.from_yaml(dataset_yaml)
    ds = open_dataset(spec)
    eps = load_episodes(spec, ds=ds)
    info = ds.meta.info
    feats = info.features
    S = np.concatenate([e.state for e in eps])
    A = np.concatenate([e.action for e in eps])
    k = min(3, S.shape[1], A.shape[1])
    cd, ca = [], []
    for i in range(k):
        d = np.concatenate([np.diff(e.state[:, i]) for e in eps])
        a = np.concatenate([e.action[:-1, i] for e in eps])
        cd.append(np.corrcoef(a, d)[0, 1])
        ca.append(np.corrcoef(A[:, i], S[:, i])[0, 1])
    prev_g = np.concatenate([np.r_[np.nan, e.action[:-1, -1]] for e in eps])
    noop = int(((np.linalg.norm(A[:, : A.shape[1] - 1], axis=1) < 1e-4) & (A[:, -1] == prev_g)).sum())
    uniq = [int(np.unique(A[:, i]).size) for i in range(A.shape[1])]
    tok = AutoTokenizer.from_pretrained(pinned_backbone_path(CheckpointSpec.from_yaml()))
    tasks = [str(t) for t in ds.meta.tasks.index if int(ds.meta.tasks.loc[t, "task_index"]) in spec.task_indices]
    return DatasetFacts(
        repo_id=spec.repo_id,
        revision=spec.revision,
        robot_type=getattr(info, "robot_type", None),
        fps=float(ds.fps),
        state_dim=S.shape[1],
        action_dim=A.shape[1],
        state_names=_names(feats["observation.state"], S.shape[1]),
        action_names=_names(feats["action"], A.shape[1]),
        cameras={key: tuple(feats[key]["shape"][:2]) for key in ds.meta.video_keys},
        camera_fps={key: float(feats[key].get("fps") or ds.fps) for key in ds.meta.video_keys},
        rename_map=dict(c.get("rename_map") or {}),
        n_tasks=len(tasks),
        empty_tasks=sum(1 for t in tasks if not t.strip()),
        max_task_tokens=max(len(tok(t + "\n")["input_ids"]) for t in tasks) if tasks else None,
        action_min=A.min(0).tolist(),
        action_max=A.max(0).tolist(),
        state_min=S.min(0).tolist(),
        state_max=S.max(0).tolist(),
        unique_values_per_action_dim=uniq,
        action_values_small_set={i: np.unique(A[:, i]).tolist() for i, u in enumerate(uniq) if u <= 3},
        corr_action_vs_dstate=float(np.mean(cd)) if k else None,
        corr_action_vs_state=float(np.mean(ca)) if k else None,
        noop_frames=noop,
        n_frames=int(len(A)),
        gripper_action_index=spec.gripper_action_index,
        semantics=dict(c.get("semantics") or {}),
    )

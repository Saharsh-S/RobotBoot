"""Normalization statistics from the TRAIN split only (project rule: never from val/test).

The pretrained SmolVLA checkpoint ships no `observation.state`/`action` stats (docs/model_io.md §4),
and the dataset's meta/stats.json covers all 1,693 episodes including our test split. So every
evaluation (Spec 05) and every fine-tune (Spec 06-07) uses these train-split stats.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from robotboot.data.ingest import DatasetSpec, load_episodes
from robotboot.data.splits import SPLITS_PATH, assert_no_leakage, load_splits

ROOT = Path(__file__).resolve().parents[2]
STATS_PATH = ROOT / "results" / "stats" / "train_stats.json"
KEYS = ("observation.state", "action")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compute_train_stats(spec: DatasetSpec, train_ids: list[int], test_ids: list[int]) -> dict:
    """mean/std/min/max/count per dim over all frames of the train episodes."""
    assert_no_leakage(train_ids, test_ids)
    eps = load_episodes(spec, episodes=sorted(train_ids))
    got = sorted(e.episode_index for e in eps)
    if got != sorted(train_ids):
        raise RuntimeError("loaded episodes differ from the requested train ids")
    arrays = {"observation.state": np.concatenate([e.state for e in eps]),
              "action": np.concatenate([e.action for e in eps])}
    out = {}
    for k, x in arrays.items():
        out[k] = {"mean": x.mean(0).tolist(), "std": x.std(0).tolist(), "min": x.min(0).tolist(),
                  "max": x.max(0).tolist(), "count": [int(x.shape[0])]}
    return out


def write_train_stats(path: Path = STATS_PATH) -> dict:
    spec, sp = DatasetSpec.from_yaml(), load_splits()
    stats = compute_train_stats(spec, sp.train, sp.test)
    doc = {"label": "measured", "split": "train", "n_episodes": len(sp.train),
           "splits_sha256": file_sha256(SPLITS_PATH), "dataset_revision": spec.revision, "stats": stats}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + "\n")
    return doc


def load_train_stats(path: Path = STATS_PATH, check_splits: bool = True) -> dict:
    """Stats as {key: {stat: torch.Tensor}}, verified against the current splits.json."""
    import torch

    doc = json.loads(Path(path).read_text())
    if check_splits and doc["splits_sha256"] != file_sha256(SPLITS_PATH):
        raise RuntimeError(f"{path} was computed for a different splits.json; recompute it")
    if doc["split"] != "train":
        raise RuntimeError("normalization stats must come from the train split")
    return {k: {s: torch.tensor(v, dtype=torch.float32) for s, v in d.items()} for k, d in doc["stats"].items()}

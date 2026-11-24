"""Spec 03 frozen splits: train / validation / test, stratified by task, fixed seed.

LIBERO has no session or date metadata, so we cannot split by recording session. We split by
episode within each task with a fixed seed; near-duplicate groups (rule W07) are kept in one split
so a copy can never sit in train while its twin is in test. Episodes with any ERROR are excluded
with their reasons. Test episodes are frozen from here on (project rule 10).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPLITS_PATH = ROOT / "splits.json"


class LeakageError(AssertionError):
    """Raised when an episode appears in more than one split."""


@dataclass
class Splits:
    seed: int
    method: str
    dataset: dict
    train: list[int]
    val: list[int]
    test: list[int]
    excluded: dict[int, list[str]]
    per_task: dict[int, dict[str, list[int]]]
    max_train_demos_per_task: int

    def to_json(self) -> str:
        d = asdict(self)
        d["excluded"] = {str(k): v for k, v in self.excluded.items()}
        d["per_task"] = {str(k): v for k, v in self.per_task.items()}
        return json.dumps(d, indent=1) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "Splits":
        d = json.loads(text)
        d["excluded"] = {int(k): v for k, v in d["excluded"].items()}
        d["per_task"] = {int(k): v for k, v in d["per_task"].items()}
        return cls(**d)


def _groups(ids: list[int], pairs: dict[int, int]) -> list[list[int]]:
    """Connected components of near-duplicate pairs (union-find), restricted to `ids`."""
    parent = {i: i for i in ids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs.items():
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    comp: dict[int, list[int]] = {}
    for i in ids:
        comp.setdefault(find(i), []).append(i)
    return [sorted(c) for c in sorted(comp.values(), key=min)]


def make_splits(
    episode_tasks: dict[int, int],
    excluded: dict[int, list[str]],
    *,
    seed: int,
    test_per_task: int,
    val_per_task: int,
    near_duplicate_pairs: dict[int, int] | None = None,
    dataset: dict | None = None,
) -> Splits:
    """Per task: shuffle the usable episodes' groups with `seed`, fill test, then val, rest train."""
    rng = np.random.default_rng(seed)
    per_task: dict[int, dict[str, list[int]]] = {}
    for task in sorted(set(episode_tasks.values())):
        usable = sorted(e for e, t in episode_tasks.items() if t == task and e not in excluded)
        groups = _groups(usable, near_duplicate_pairs or {})
        order = rng.permutation(len(groups))
        s = {"test": [], "val": [], "train": []}
        for gi in order:
            g = groups[gi]
            if len(s["test"]) < test_per_task:
                s["test"] += g
            elif len(s["val"]) < val_per_task:
                s["val"] += g
            else:
                s["train"] += g
        if len(s["test"]) < test_per_task or len(s["val"]) < val_per_task:
            raise ValueError(f"task {task}: only {len(usable)} usable episodes, cannot fill test/val")
        per_task[task] = {k: sorted(v) for k, v in s.items()}
    sp = Splits(
        seed=seed,
        method=(
            f"per task: {test_per_task} test + {val_per_task} val episodes drawn with "
            f"numpy default_rng({seed}).permutation over near-duplicate groups (tasks in ascending order), "
            "rest train; episodes with any ERROR excluded; no session metadata exists, so not split by session"
        ),
        dataset=dataset or {},
        train=sorted(e for v in per_task.values() for e in v["train"]),
        val=sorted(e for v in per_task.values() for e in v["val"]),
        test=sorted(e for v in per_task.values() for e in v["test"]),
        excluded=dict(sorted(excluded.items())),
        per_task=per_task,
        max_train_demos_per_task=min(len(v["train"]) for v in per_task.values()),
    )
    assert_splits_disjoint(sp)
    return sp


def assert_no_leakage(train_ids, test_ids) -> None:
    """Raise LeakageError if any episode id is in both collections."""
    both = set(map(int, train_ids)) & set(map(int, test_ids))
    if both:
        raise LeakageError(f"{len(both)} episode(s) in both splits: {sorted(both)[:10]}")


def assert_splits_disjoint(sp: Splits) -> None:
    """No episode in two splits, and no excluded episode in any split."""
    assert_no_leakage(sp.train, sp.test)
    assert_no_leakage(sp.train, sp.val)
    assert_no_leakage(sp.val, sp.test)
    used = set(sp.train) | set(sp.val) | set(sp.test)
    assert_no_leakage(used, sp.excluded.keys())


def write_splits(sp: Splits, path: Path = SPLITS_PATH, overwrite: bool = False) -> None:
    """Write splits.json. Refuses to change an existing test split (frozen after Spec 03)."""
    if path.exists() and not overwrite:
        old = load_splits(path)
        if old.test != sp.test or old.dataset.get("revision") != sp.dataset.get("revision"):
            raise RuntimeError(f"{path} exists with a different test split; test episodes are frozen")
    path.write_text(sp.to_json())


def load_splits(path: Path = SPLITS_PATH) -> Splits:
    return Splits.from_json(Path(path).read_text())

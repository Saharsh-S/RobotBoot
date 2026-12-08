"""Nested training subsets for the demo-count experiment (Spec 07).

For each chain seed s: per task (ascending task index), shuffle that task's TRAIN episodes with
numpy default_rng(s) and take the first N. So S5 ⊂ S10 ⊂ S25 ⊂ S34 within a chain, and every task
contributes exactly N episodes ("N demos per task"). Different seeds give different chains.
Only TRAIN episodes are ever drawn; checked by `check_chain`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from robotboot.data.splits import SPLITS_PATH, LeakageError, Splits, assert_no_leakage

ROOT = Path(__file__).resolve().parents[2]
SUBSETS_PATH = ROOT / "experiments" / "demo_efficiency" / "subsets.json"
METHOD = ("per task in ascending task_index: numpy default_rng(chain_seed).permutation of the task's sorted "
          "TRAIN episode ids; subset N = first N of each task's permutation (nested by construction)")


def make_chain(splits: Splits, counts: list[int], seed: int) -> dict[int, list[int]]:
    """{N: sorted episode ids} for one chain. N is demos PER TASK."""
    if any(n < 1 for n in counts):
        raise ValueError("counts must be >= 1 (N=0 is the untrained baseline)")
    rng = np.random.default_rng(seed)
    perms = {}
    for task in sorted(splits.per_task, key=int):
        train = sorted(splits.per_task[task]["train"])
        if max(counts) > len(train):
            raise ValueError(f"task {task} has only {len(train)} train episodes < {max(counts)}")
        perms[task] = [int(x) for x in rng.permutation(train)]
    return {n: sorted(e for p in perms.values() for e in p[:n]) for n in sorted(counts)}


def check_chain(chain: dict[int, list[int]], splits: Splits) -> None:
    """Leakage, exact counts per task, and nesting. Raises on any violation."""
    task_of = {e: t for t, d in splits.per_task.items() for e in d["train"]}
    n_tasks = len(splits.per_task)
    prev: set[int] | None = None
    for n in sorted(chain):
        ids = chain[n]
        assert_no_leakage(ids, splits.test)
        assert_no_leakage(ids, splits.val)
        outside = set(ids) - set(splits.train)
        if outside:
            raise LeakageError(f"N={n}: episodes {sorted(outside)[:5]} are not train episodes")
        if len(set(ids)) != len(ids) or len(ids) != n * n_tasks:
            raise ValueError(f"N={n}: expected {n * n_tasks} distinct episodes, got {len(ids)}")
        per_task: dict[str, int] = {}
        for e in ids:
            per_task[task_of[e]] = per_task.get(task_of[e], 0) + 1
        if set(per_task.values()) != {n} or len(per_task) != n_tasks:
            raise ValueError(f"N={n}: not exactly {n} episodes in every task: {per_task}")
        if prev is not None and not prev <= set(ids):
            raise ValueError(f"N={n}: smaller subset is not contained in it (nesting broken)")
        prev = set(ids)


def make_subsets(splits: Splits, counts: list[int], seeds: list[int]) -> dict:
    chains = {}
    for s in seeds:
        chain = make_chain(splits, counts, s)
        check_chain(chain, splits)
        chains[str(s)] = {str(n): ids for n, ids in chain.items()}
    return {"method": METHOD, "counts_per_task": sorted(counts), "seeds": list(seeds),
            "splits_sha256": hashlib.sha256(SPLITS_PATH.read_bytes()).hexdigest(), "chains": chains}


def load_subset(seed: int, n: int, path: Path = SUBSETS_PATH, splits: Splits | None = None) -> list[int]:
    """Episode ids for (chain seed, N per task), re-checked against the current splits.json."""
    from robotboot.data.splits import load_splits

    doc = json.loads(Path(path).read_text())
    if doc["splits_sha256"] != hashlib.sha256(SPLITS_PATH.read_bytes()).hexdigest():
        raise RuntimeError("subsets.json was made for a different splits.json")
    sp = splits or load_splits()
    chain = {int(k): v for k, v in doc["chains"][str(seed)].items()}
    check_chain(chain, sp)
    return chain[n]

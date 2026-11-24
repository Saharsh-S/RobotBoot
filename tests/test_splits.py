"""Spec 03 split tests: determinism, stratification, exclusion, duplicate grouping, no leakage,
and the frozen splits.json on disk."""

from __future__ import annotations

import pytest

from robotboot.data.ingest import DatasetSpec
from robotboot.data.splits import (
    SPLITS_PATH,
    LeakageError,
    assert_no_leakage,
    load_splits,
    make_splits,
    write_splits,
)


def toy(n_tasks: int = 3, per_task: int = 20) -> dict[int, int]:
    return {t * 100 + i: t for t in range(n_tasks) for i in range(per_task)}


def test_assert_no_leakage_raises_on_overlap():
    with pytest.raises(LeakageError):
        assert_no_leakage([1, 2, 3], [3, 4])
    assert_no_leakage([1, 2], [3, 4])  # no raise


def test_splits_are_deterministic_and_stratified():
    a = make_splits(toy(), {}, seed=0, test_per_task=5, val_per_task=3)
    b = make_splits(toy(), {}, seed=0, test_per_task=5, val_per_task=3)
    c = make_splits(toy(), {}, seed=1, test_per_task=5, val_per_task=3)
    assert a.test == b.test and a.train == b.train
    assert a.test != c.test
    for t, s in a.per_task.items():
        assert len(s["test"]) == 5 and len(s["val"]) == 3 and len(s["train"]) == 12
        assert all(e // 100 == t for e in s["test"] + s["val"] + s["train"])
    assert a.max_train_demos_per_task == 12


def test_excluded_episodes_never_appear():
    ex = {0: ["E03"], 101: ["E08"]}
    sp = make_splits(toy(), ex, seed=0, test_per_task=5, val_per_task=3)
    used = set(sp.train) | set(sp.val) | set(sp.test)
    assert not used & set(ex)
    assert sp.excluded == ex
    assert sp.max_train_demos_per_task == 11


def test_near_duplicate_twins_share_a_split():
    pairs = {0: 1, 1: 0, 5: 6, 6: 5}
    for seed in range(20):
        sp = make_splits(toy(1), {}, seed=seed, test_per_task=5, val_per_task=3, near_duplicate_pairs=pairs)
        for a, b in ((0, 1), (5, 6)):
            assert [a in s for s in (sp.train, sp.val, sp.test)] == [b in s for s in (sp.train, sp.val, sp.test)]


def test_too_few_episodes_raises():
    with pytest.raises(ValueError):
        make_splits(toy(1, 6), {}, seed=0, test_per_task=5, val_per_task=3)


def test_write_refuses_to_change_frozen_test(tmp_path):
    p = tmp_path / "splits.json"
    a = make_splits(toy(), {}, seed=0, test_per_task=5, val_per_task=3, dataset={"revision": "x"})
    write_splits(a, p)
    write_splits(a, p)  # identical: fine
    b = make_splits(toy(), {}, seed=1, test_per_task=5, val_per_task=3, dataset={"revision": "x"})
    with pytest.raises(RuntimeError):
        write_splits(b, p)
    assert load_splits(p).test == a.test


@pytest.mark.skipif(not SPLITS_PATH.exists(), reason="splits.json not generated yet")
def test_frozen_splits_json_on_disk():
    spec = DatasetSpec.from_yaml()
    sp = load_splits()
    assert sp.dataset["revision"] == spec.revision
    assert_no_leakage(sp.train, sp.test)
    assert_no_leakage(sp.train, sp.val)
    assert_no_leakage(sp.val, sp.test)
    allowed = set(spec.episodes)
    assert set(sp.train) | set(sp.val) | set(sp.test) | set(sp.excluded) == allowed
    assert set(sp.per_task) == set(spec.task_indices)
    for s in sp.per_task.values():
        assert len(s["test"]) >= spec.test_per_task and len(s["val"]) >= spec.val_per_task
    assert len(sp.test) >= 10 and len(sp.val) >= 5

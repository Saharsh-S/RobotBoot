"""Spec 07: nested training subsets (robotboot/data/subsets.py)."""

from __future__ import annotations

import copy

import pytest

from robotboot.data.splits import LeakageError, load_splits
from robotboot.data.subsets import SUBSETS_PATH, check_chain, load_subset, make_chain

COUNTS = [5, 10, 25, 34]


@pytest.fixture(scope="module")
def splits():
    return load_splits()


def test_chain_is_nested_exact_and_train_only(splits):
    chain = make_chain(splits, COUNTS, seed=0)
    check_chain(chain, splits)
    for small, big in zip(COUNTS, COUNTS[1:]):
        assert set(chain[small]) < set(chain[big])
    assert [len(chain[n]) for n in COUNTS] == [50, 100, 250, 340]


def test_chains_are_reproducible_and_differ_across_seeds(splits):
    assert make_chain(splits, COUNTS, 0) == make_chain(splits, COUNTS, 0)
    assert make_chain(splits, COUNTS, 0)[5] != make_chain(splits, COUNTS, 1)[5]


def test_too_many_demos_per_task_is_refused(splits):
    with pytest.raises(ValueError):
        make_chain(splits, [35], 0)
    with pytest.raises(ValueError):
        make_chain(splits, [0, 5], 0)


@pytest.mark.parametrize("which", ["test", "val"])
def test_leaked_episode_is_caught(splits, which):
    chain = make_chain(splits, [5, 10], 0)
    bad = copy.deepcopy(chain)
    bad[10][0] = getattr(splits, which)[0]
    with pytest.raises(LeakageError):
        check_chain(bad, splits)


def test_broken_nesting_and_unbalanced_tasks_are_caught(splits):
    chain = make_chain(splits, [5, 10], 0)
    unnested = {5: chain[5], 10: make_chain(splits, [10], 1)[10]}
    with pytest.raises(ValueError):
        check_chain(unnested, splits)
    t0, t1 = sorted(splits.per_task, key=int)[:2]
    extra = [e for e in splits.per_task[t0]["train"] if e not in chain[5]][0]
    drop = [e for e in chain[5] if e in splits.per_task[t1]["train"]][0]
    unbalanced = {5: sorted(set(chain[5]) - {drop} | {extra})}
    with pytest.raises(ValueError):
        check_chain(unbalanced, splits)


def test_saved_subsets_match_the_generator(splits):
    if not SUBSETS_PATH.exists():
        pytest.skip("experiments/demo_efficiency/subsets.json not generated")
    for seed in (0, 1, 2):
        for n in COUNTS:
            assert load_subset(seed, n, splits=splits) == make_chain(splits, COUNTS, seed)[n]

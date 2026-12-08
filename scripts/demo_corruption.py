"""Spec 11 demo: corrupt a copy of one real episode on purpose and show the validator catching it.

  source scripts/env.sh
  python scripts/demo_corruption.py            # episode 807 (first LIBERO-Object episode)

Each corruption is applied to a fresh in-memory copy; the dataset on disk is never touched.
The same corruptions (and more) are asserted in tests/test_validation.py. Video is not decoded,
so camera rules that need frames (E06/E08) are not part of this demo; the tests cover them.
"""

from __future__ import annotations

import argparse
import copy
from collections.abc import Callable

import numpy as np

from robotboot.data.ingest import DatasetSpec, Episode, load_episodes
from robotboot.data.validate import ERROR, ValidationConfig, build_context, validate_episodes


def _nan_state(e: Episode) -> str:
    e.state[30, 2] = np.nan
    return "state[30, 2] = NaN (sensor dropout)"


def _out_of_range_action(e: Episode) -> str:
    e.action[10:12, 0] = 1.5
    return "action[10:12, 0] = 1.5 (outside the device range [-1, 1])"


def _timestamp_backwards(e: Episode) -> str:
    e.timestamps[50:] -= 0.15
    return "timestamps[50:] shifted back 0.15 s (clock jump)"


CORRUPTIONS: dict[str, Callable[[Episode], str]] = {
    "clean copy": lambda e: "no change",
    "NaN in state": _nan_state,
    "action out of range": _out_of_range_action,
    "timestamps go backwards": _timestamp_backwards,
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--episode", type=int, default=807)
    args = p.parse_args()

    spec = DatasetSpec.from_yaml()
    real = load_episodes(spec)
    base = next(e for e in real if e.episode_index == args.episode)
    others = [e for e in real if e.episode_index != args.episode]
    print(f"episode {args.episode}: {base.n_frames} frames, task {base.task!r}\n")

    for name, corrupt in CORRUPTIONS.items():
        ep = copy.deepcopy(base)
        what = corrupt(ep)
        cfg = ValidationConfig(spec)
        build_context(others + [ep], cfg, n_random_video=None, seed=0, with_video=False)
        rep = validate_episodes([ep], cfg)
        errs = [i for i in rep.issues if i.severity == ERROR]
        verdict = "EXCLUDED" if errs else "kept"
        print(f"[{name}] {what}\n  -> {verdict}")
        for i in errs:
            where = f"frames {i.frame_start}-{i.frame_end}" if i.frame_start is not None else "episode"
            print(f"     {i.rule_id} {i.severity} at {where}: {i.message}")
        print()


if __name__ == "__main__":
    main()

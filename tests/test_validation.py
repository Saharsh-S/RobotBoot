"""Spec 03 corruption tests: copy a real LIBERO-Object episode, corrupt it on purpose, and assert
the right rule fires with the right severity. Software tests, not research experiments.

Needs the dataset in the local HF cache (`python scripts/validate_dataset.py` downloads it).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pytest

from robotboot.data.ingest import DatasetSpec, Episode, load_episodes
from robotboot.data.sync import episode_sync
from robotboot.data.validate import ERROR, WARNING, ValidationConfig, build_context, validate_episodes

BASE_EP = 807


@pytest.fixture(scope="session")
def spec() -> DatasetSpec:
    return DatasetSpec.from_yaml()


@pytest.fixture(scope="session")
def real(spec) -> list[Episode]:
    try:
        return load_episodes(spec)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"dataset not available locally: {e}")


@pytest.fixture
def clean(real) -> Episode:
    return copy.deepcopy(next(e for e in real if e.episode_index == BASE_EP))


def run(real: list[Episode], spec: DatasetSpec, *corrupted: Episode):
    """Validate the corrupted episodes in the context of all real episodes (minus their originals).

    Video is decoded (all frames) only for the episodes under test.
    """
    ids = {c.episode_index for c in corrupted}
    pool = [e for e in real if e.episode_index not in ids] + list(corrupted)
    cfg = ValidationConfig(spec)
    build_context(pool, cfg, n_random_video=None, seed=0, with_video=False)
    for c in corrupted:
        cfg.context.sync[c.episode_index] = episode_sync(c, list(spec.cameras), None, 0)
    rep = validate_episodes(list(corrupted), cfg)
    return rep


def found(rep, ep: int) -> set[tuple[str, str]]:
    return {(i.rule_id, i.severity) for i in rep.issues if i.episode_index == ep}


def errors(rep, ep: int) -> set[str]:
    return {r for r, s in found(rep, ep) if s == ERROR}


# --------------------------------------------------------------- fake camera wrappers


@dataclass
class DroppedFramesCamera:
    """Real camera with `k` frames removed at position `at` (timestamps of later frames keep their
    original times, as in a variable-frame-rate recording that lost frames)."""

    base: object
    at: int
    k: int
    key: str = ""

    def segment_frames(self) -> int:
        return self.base.segment_frames() - self.k

    def decode_at(self, times_s):
        times_s = np.asarray(times_s, dtype=np.float64)
        fps = self.base.fps
        idx = np.round(times_s * fps).astype(int)
        shifted = np.where(idx >= self.at, idx + self.k, idx)  # frame now at idx is originally idx+k
        shifted = np.minimum(shifted, self.base.segment_frames() - 1)
        return self.base.decode_at(shifted / fps)


@dataclass
class OffsetCamera:
    base: object
    offset_s: float
    key: str = ""

    def segment_frames(self) -> int:
        return self.base.segment_frames()

    def decode_at(self, times_s):
        imgs, pts = self.base.decode_at(times_s)
        return imgs, pts + self.offset_s


class BrokenCamera:
    key = "broken"

    def segment_frames(self) -> int:
        return 10

    def decode_at(self, times_s):
        raise RuntimeError("corrupt AV1 bitstream (injected)")


# --------------------------------------------------------------- tests


def test_clean_episode_has_zero_errors(real, spec, clean):
    rep = run(real, spec, clean)
    assert errors(rep, BASE_EP) == set()


def test_dropped_camera_frames_is_E08(real, spec, clean):
    cam = spec.cameras[0]
    clean.cameras[cam] = DroppedFramesCamera(clean.cameras[cam], at=40, k=3)
    rep = run(real, spec, clean)
    assert errors(rep, BASE_EP) == {"E08"}
    msgs = [i.message for i in rep.issues if i.rule_id == "E08"]
    assert any("dropped frames" in m for m in msgs) and any("decode >" in m for m in msgs)


def test_small_video_offset_is_W02_not_error(real, spec, clean):
    cam = spec.cameras[1]
    clean.cameras[cam] = OffsetCamera(clean.cameras[cam], 5e-5)
    rep = run(real, spec, clean)
    assert ("W02", WARNING) in found(rep, BASE_EP)
    assert errors(rep, BASE_EP) == set()


def test_large_video_offset_is_E08(real, spec, clean):
    cam = spec.cameras[1]
    clean.cameras[cam] = OffsetCamera(clean.cameras[cam], 0.02)
    rep = run(real, spec, clean)
    assert errors(rep, BASE_EP) == {"E08"}


def test_missing_camera_is_E06(real, spec, clean):
    del clean.cameras[spec.cameras[1]]
    rep = run(real, spec, clean)
    assert errors(rep, BASE_EP) == {"E06"}


def test_undecodable_camera_is_E06(real, spec, clean):
    clean.cameras[spec.cameras[0]] = BrokenCamera()
    rep = run(real, spec, clean)
    assert errors(rep, BASE_EP) == {"E06"}


def test_timestamps_shifted_backwards_is_E05(real, spec, clean):
    clean.timestamps[50:] -= 0.15  # step 49->50 goes backwards
    rep = run(real, spec, clean)
    assert "E05" in errors(rep, BASE_EP)


def test_duplicated_timestamp_is_E05(real, spec, clean):
    clean.timestamps[20] = clean.timestamps[19]
    rep = run(real, spec, clean)
    assert "E05" in errors(rep, BASE_EP)


def test_timestamps_shifted_forward_is_W01(real, spec, clean):
    clean.timestamps[50:] += 0.03  # one 0.13 s gap, still increasing
    rep = run(real, spec, clean)
    assert ("W01", WARNING) in found(rep, BASE_EP)
    assert "E05" not in errors(rep, BASE_EP)


def test_wrong_action_width_is_E01(real, spec, clean):
    clean.action = clean.action[:, :6]
    rep = run(real, spec, clean)
    assert errors(rep, BASE_EP) == {"E01"}


def test_wrong_state_width_is_E02(real, spec, clean):
    clean.state = np.concatenate([clean.state, clean.state[:, :1]], axis=1)
    rep = run(real, spec, clean)
    assert errors(rep, BASE_EP) == {"E02"}


def test_out_of_range_action_is_E07(real, spec, clean):
    clean.action[10:12, 0] = 1.5
    rep = run(real, spec, clean)
    assert errors(rep, BASE_EP) == {"E07"}


def test_nan_in_state_is_E03(real, spec, clean):
    clean.state[30, 2] = np.nan
    rep = run(real, spec, clean)
    assert errors(rep, BASE_EP) == {"E03"}


def test_inf_in_action_is_E03(real, spec, clean):
    clean.action[5, 1] = np.inf
    rep = run(real, spec, clean)
    assert "E03" in errors(rep, BASE_EP)


@pytest.mark.parametrize("task", [None, "", "   "])
def test_missing_instruction_is_E04(real, spec, clean, task):
    clean.task = task
    rep = run(real, spec, clean)
    assert errors(rep, BASE_EP) == {"E04"}


def test_task_outside_suite_is_E09(real, spec, clean):
    clean.task_index = 3
    rep = run(real, spec, clean)
    assert "E09" in errors(rep, BASE_EP)


def test_broken_episode_boundary_is_E10(real, spec, clean):
    clean.frame_index[60:] += 1  # a frame is missing from the table
    rep = run(real, spec, clean)
    assert "E10" in errors(rep, BASE_EP)


def test_constant_joint_is_W05(real, spec, clean):
    clean.state[:, 4] = clean.state[0, 4]
    rep = run(real, spec, clean)
    assert ("W05", WARNING) in found(rep, BASE_EP)
    assert errors(rep, BASE_EP) == set()


def test_idle_demo_is_W06(real, spec, clean):
    clean.state[:, 0:3] = clean.state[0, 0:3] + np.linspace(0, 1e-3, clean.n_frames)[:, None]
    rep = run(real, spec, clean)
    assert ("W06", WARNING) in found(rep, BASE_EP)


def test_long_episode_is_W03(real, spec, clean):
    n = clean.n_frames
    reps = 3
    clean.state = np.tile(clean.state, (reps, 1))
    clean.action = np.tile(clean.action, (reps, 1))
    clean.timestamps = np.arange(n * reps) / clean.fps
    clean.frame_index = np.arange(n * reps)
    clean.metadata["length_meta"] = n * reps
    rep = run(real, spec, clean)
    assert ("W03", WARNING) in found(rep, BASE_EP)


def test_sustained_saturation_is_W04(real, spec, clean):
    clean.action[20:35, 1] = 0.95
    rep = run(real, spec, clean)
    assert ("W04", WARNING) in found(rep, BASE_EP)
    assert errors(rep, BASE_EP) == set()


def test_non_binary_gripper_is_W08(real, spec, clean):
    clean.action[40, spec.gripper_action_index] = 0.3
    rep = run(real, spec, clean)
    assert ("W08", WARNING) in found(rep, BASE_EP)


def test_duplicated_episode_is_W07_for_both(real, spec, clean):
    twin = copy.deepcopy(clean)
    twin.episode_index = 99999
    rep = run(real, spec, clean, twin)
    for ep in (BASE_EP, 99999):
        assert ("W07", WARNING) in found(rep, ep)
    assert errors(rep, BASE_EP) == set() and errors(rep, 99999) == set()


def test_nearly_duplicated_episode_is_W07(real, spec, clean):
    twin = copy.deepcopy(clean)
    twin.episode_index = 99999
    twin.state = twin.state + np.random.default_rng(0).normal(0, 1e-4, twin.state.shape)
    rep = run(real, spec, clean, twin)
    assert ("W07", WARNING) in found(rep, 99999)


def test_validation_never_mutates_episode(real, spec, clean):
    before = (clean.state.copy(), clean.action.copy(), clean.timestamps.copy())
    run(real, spec, clean)
    assert all(np.array_equal(a, b) for a, b in zip(before, (clean.state, clean.action, clean.timestamps)))


def test_real_dataset_has_no_errors_on_table_rules(real, spec):
    """Table-only rules on all real episodes (video rules are covered by the full report)."""
    cfg = ValidationConfig(spec)
    build_context(real, cfg, None, 0, with_video=False)
    rep = validate_episodes(real, cfg, rules=["E01", "E02", "E03", "E04", "E05", "E07", "E09", "E10", "W01", "W05", "W08"])
    assert rep.invalid_episodes() == set()

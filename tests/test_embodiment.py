"""Spec 04: robot config schema, loader and compatibility checker.

Dataset facts are built by hand (fast, no download); the model facts come from the pinned
checkpoint config dump in docs/.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import yaml

from robotboot.embodiment.adapter import smolvla_features
from robotboot.embodiment.compat import (
    DEPLOY, FAIL, FINE_TUNE, NEEDS_MAPPING, PASS, UNKNOWN, ZERO_SHOT, check, resized_shape,
)
from robotboot.embodiment.facts import DatasetFacts, model_io_from_checkpoint
from robotboot.embodiment.load import RobotConfigError, load_robot_config
from robotboot.embodiment.schema import Provenance, RobotConfig, Sourced

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "configs" / "robots" / "libero_panda.yaml"
B = ROOT / "configs" / "robots" / "so101_follower.yaml"
RENAME = {"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}


def libero_facts(**over) -> DatasetFacts:
    """Hand-written facts mirroring the measured LIBERO-Object values (reports/validation_report.json)."""
    f = DatasetFacts(
        repo_id="lerobot/libero", revision="a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4", robot_type="panda", fps=10.0,
        state_dim=8, action_dim=7, state_names=None, action_names=None,
        cameras={"observation.images.image": (256, 256), "observation.images.image2": (256, 256)},
        camera_fps={"observation.images.image": 10.0, "observation.images.image2": 10.0},
        rename_map=dict(RENAME), n_tasks=10, empty_tasks=0, max_task_tokens=13,
        action_min=[-0.884, -0.9375, -0.9375, -0.15, -0.29, -0.329, -1.0],
        action_max=[0.9375, 0.892, 0.9375, 0.177, 0.35, 0.181, 1.0],
        state_min=[-0.18, -0.29, 0.008, 2.29, -1.88, -1.06, 0.0006, -0.0418],
        state_max=[0.15, 0.33, 0.39, 3.40, 0.80, 0.66, 0.041, -0.0002],
        unique_values_per_action_dim=[641, 684, 701, 275, 427, 419, 2],
        action_values_small_set={6: [-1.0, 1.0]},
        corr_action_vs_dstate=0.96, corr_action_vs_state=-0.05, noop_frames=0, n_frames=66984,
        gripper_action_index=6,
        semantics={"action_mode": "delta", "action_representation": "eef_delta",
                   "action_units": ["norm"] * 6 + ["binary"], "state_units": ["m", "m", "m", "rad", "rad", "rad", "m", "m"],
                   "source": "docs/dataset_schema.md"},
    )
    for k, v in over.items():
        setattr(f, k, v)
    return f


@pytest.fixture(scope="module")
def model():
    return model_io_from_checkpoint()


@pytest.fixture
def robot_a() -> RobotConfig:
    return load_robot_config(A)


def status(rep, cid: str) -> str:
    return rep.by_id(cid).status


# ------------------------------------------------------------------ schema / loader


def test_valid_configs_load():
    a, b = load_robot_config(A), load_robot_config(B)
    assert (a.state.dim.value, a.action.dim.value) == (8, 7)
    assert (b.state.dim.value, b.action.dim.value) == (6, 6)
    for cfg in (a, b):  # every known value carries a citation
        for s in _all_sourced(cfg):
            assert s.provenance is Provenance.unknown or s.source


def _all_sourced(obj):
    if isinstance(obj, Sourced):
        yield obj
    elif hasattr(obj, "__dict__") or hasattr(obj, "model_fields"):
        for name in getattr(type(obj), "model_fields", {}):
            yield from _all_sourced(getattr(obj, name))
    elif isinstance(obj, list):
        for x in obj:
            yield from _all_sourced(x)


def _write(tmp_path, data) -> Path:
    p = tmp_path / "robot.yaml"
    p.write_text(yaml.safe_dump(data) if not isinstance(data, str) else data)
    return p


def test_missing_file_is_clear(tmp_path):
    with pytest.raises(RobotConfigError, match="not found"):
        load_robot_config(tmp_path / "nope.yaml")


def test_bad_yaml_is_clear(tmp_path):
    with pytest.raises(RobotConfigError, match="not valid YAML"):
        load_robot_config(_write(tmp_path, "robot_id: [unclosed"))


def test_missing_field_names_the_field(tmp_path):
    raw = yaml.safe_load(A.read_text())
    del raw["action"]["dim"]
    with pytest.raises(RobotConfigError, match=r"action\.dim"):
        load_robot_config(_write(tmp_path, raw))


def test_unknown_with_value_is_rejected(tmp_path):
    raw = yaml.safe_load(A.read_text())
    raw["control_hz"] = {"value": 20, "provenance": "unknown"}
    with pytest.raises(RobotConfigError, match="must not carry a value"):
        load_robot_config(_write(tmp_path, raw))


def test_documented_without_source_is_rejected(tmp_path):
    raw = yaml.safe_load(A.read_text())
    raw["control_hz"] = {"value": 20, "provenance": "documented"}
    with pytest.raises(RobotConfigError, match="needs a source"):
        load_robot_config(_write(tmp_path, raw))


def test_per_dim_list_length_must_match_dim(tmp_path):
    raw = yaml.safe_load(A.read_text())
    raw["action"]["units"]["value"] = ["norm"] * 5
    with pytest.raises(RobotConfigError, match="5 entries but dim is 7"):
        load_robot_config(_write(tmp_path, raw))


def test_typo_field_is_rejected(tmp_path):
    raw = yaml.safe_load(A.read_text())
    raw["control_hzz"] = raw.pop("control_hz")
    with pytest.raises(RobotConfigError, match="control_hz"):
        load_robot_config(_write(tmp_path, raw))


# ------------------------------------------------------------------ checker


def test_robot_a_matches_its_dataset(robot_a, model):
    rep = check(robot_a, libero_facts(), model)
    robot_level = [c for c in rep.checks if c.level == "robot"]
    assert not [c.check_id for c in robot_level if c.status == FAIL]
    for cid in ("R0", "R1", "R2", "R4", "R5a", "R5b", "R6", "R7", "R8", "R10"):
        assert status(rep, cid) == PASS, cid
    assert status(rep, "R9") == NEEDS_MAPPING  # 20 Hz control vs 10 fps label, documented mapping
    assert status(rep, "M7") == FAIL  # delta-eef vs the joint-position pretraining prior
    assert rep.verdict()[ZERO_SHOT].startswith("BLOCKED")
    assert not rep.verdict()[FINE_TUNE].startswith("BLOCKED")


def test_wrong_robot_gives_specific_fails(model):
    rep = check(load_robot_config(B), libero_facts(), model)
    for cid in ("R0", "R1", "R2", "R4", "R5a", "R6", "R8", "R9"):
        assert status(rep, cid) == FAIL, cid
    assert "6" in " ".join(rep.by_id("R1").evidence) and "7" in " ".join(rep.by_id("R1").evidence)
    assert rep.verdict()[FINE_TUNE].startswith("BLOCKED")


def test_dimension_mismatch_fails(robot_a, model):
    rep = check(robot_a, libero_facts(action_dim=6), model)
    assert status(rep, "R1") == FAIL
    rep = check(robot_a, libero_facts(state_dim=9), model)
    assert status(rep, "R2") == FAIL


def test_dim_above_max_fails_model_check(robot_a, model):
    rep = check(robot_a, libero_facts(action_dim=40), model)
    assert status(rep, "M5") == FAIL


def test_units_mismatch_fails(robot_a, model):
    r = copy.deepcopy(robot_a)
    r.action.units = Sourced[list[str]](value=["deg"] * 6 + ["binary"], provenance=Provenance.documented, source="test")
    rep = check(r, libero_facts(), model)
    assert status(rep, "R5a") == FAIL


def test_units_impossible_for_recorded_values_fails_even_without_annotation(robot_a, model):
    r = copy.deepcopy(robot_a)
    r.action.units = Sourced[list[str]](value=["pct_0_100"] * 7, provenance=Provenance.documented, source="test")
    sem = dict(libero_facts().semantics)
    sem.pop("action_units")
    rep = check(r, libero_facts(semantics=sem), model)  # negative values are impossible for 0..100
    assert status(rep, "R5a") == FAIL


def test_units_without_dataset_annotation_are_unknown_not_pass(robot_a, model):
    sem = dict(libero_facts().semantics)
    sem.pop("action_units")
    rep = check(robot_a, libero_facts(semantics=sem), model)
    assert status(rep, "R5a") == UNKNOWN


def test_unknown_limits_give_unknown_not_pass(robot_a, model):
    r = copy.deepcopy(robot_a)
    r.action.bound_low = Sourced[list[float]](provenance=Provenance.unknown)
    r.action.bound_high = Sourced[list[float]](provenance=Provenance.unknown)
    rep = check(r, libero_facts(), model)
    assert status(rep, "R10") == UNKNOWN
    assert status(rep, "R11") == UNKNOWN  # finger limits are unknown in config A
    assert rep.verdict()[DEPLOY].startswith("NEEDS HUMAN REVIEW")


def test_recorded_action_outside_limits_fails(robot_a, model):
    rep = check(robot_a, libero_facts(action_max=[1.2, 0.9, 0.9, 0.1, 0.3, 0.1, 1.0]), model)
    assert status(rep, "R10") == FAIL
    assert "dims [0]" in " ".join(rep.by_id("R10").evidence)


def test_delta_robot_on_absolute_data_fails(robot_a, model):
    sem = dict(libero_facts().semantics, action_mode="absolute", action_representation="eef_delta")
    rep = check(robot_a, libero_facts(semantics=sem, corr_action_vs_dstate=0.1, corr_action_vs_state=0.95), model)
    assert status(rep, "R4") == FAIL


def test_annotation_contradicted_by_data_fails(robot_a, model):
    sem = dict(libero_facts().semantics, action_mode="absolute")
    rep = check(robot_a, libero_facts(semantics=sem), model)  # data measures as delta
    assert status(rep, "R4") == FAIL
    assert "contradicts" in rep.by_id("R4").action


def test_binary_vs_continuous_gripper_fails(robot_a, model):
    rep = check(robot_a, libero_facts(action_values_small_set={}, unique_values_per_action_dim=[641] * 7), model)
    assert status(rep, "R6") == FAIL


def test_rate_mismatch_without_documented_mapping_fails(robot_a, model):
    r = copy.deepcopy(robot_a)
    r.dataset_fps_label = Sourced[float](provenance=Provenance.unknown)
    rep = check(r, libero_facts(), model)
    assert status(rep, "R9") == FAIL


def test_unknown_control_rate_is_unknown(robot_a, model):
    r = copy.deepcopy(robot_a)
    r.control_hz = Sourced[float](provenance=Provenance.unknown)
    rep = check(r, libero_facts(), model)
    assert status(rep, "R9") == UNKNOWN


def test_missing_rename_map_is_reported(robot_a, model):
    rep = check(robot_a, libero_facts(rename_map={}), model)
    assert status(rep, "M2") == NEEDS_MAPPING
    assert "does NOT cover" in " ".join(rep.by_id("M2").evidence)


def test_check_is_pure(robot_a, model):
    f = libero_facts()
    before = copy.deepcopy((robot_a.model_dump(), f.__dict__))
    check(robot_a, f, model)
    assert (robot_a.model_dump(), f.__dict__) == before


# ------------------------------------------------------------------ padding / adapter


def test_resized_shape_matches_lerobot_resize_with_pad(model):
    from lerobot.policies.common.vla_utils import resize_with_pad

    for h, w in ((256, 256), (480, 640), (1080, 1120)):
        out = resize_with_pad(torch.zeros(1, 3, h, w), *model.resize_with_padding, pad_value=0)
        assert tuple(out.shape[2:]) == model.resize_with_padding
        nh, nw, ph, pw = resized_shape(h, w, model.resize_with_padding)
        assert (nh + ph, nw + pw) == model.resize_with_padding


def test_pad_vector_zero_pads_and_does_not_truncate():
    from lerobot.policies.common.vla_utils import pad_vector

    x = torch.ones(2, 8)
    y = pad_vector(x, 32)
    assert y.shape == (2, 32) and torch.all(y[:, 8:] == 0) and torch.all(y[:, :8] == 1)
    assert pad_vector(torch.ones(2, 40), 32).shape == (2, 40)  # >32 is NOT truncated -> M4/M5 FAIL rule


def test_adapter_declares_true_shapes(robot_a):
    inputs, outputs = smolvla_features(robot_a, RENAME)
    assert inputs["observation.state"].shape == (8,)
    assert inputs["observation.images.camera1"].shape == (3, 256, 256)
    assert inputs["observation.images.camera2"].shape == (3, 256, 256)
    assert outputs["action"].shape == (7,)


def test_adapter_refuses_unmapped_camera(robot_a):
    with pytest.raises(ValueError, match="no rename_map entry"):
        smolvla_features(robot_a, {})


@pytest.mark.skipif(not (ROOT / "reports" / "compat_libero_panda.json").exists(), reason="run scripts/check_compat.py first")
def test_generated_reports_tell_a_and_b_apart():
    import json

    a = json.loads((ROOT / "reports" / "compat_libero_panda.json").read_text())
    b = json.loads((ROOT / "reports" / "compat_so101_follower.json").read_text())
    assert not a["verdict"][FINE_TUNE].startswith("BLOCKED")
    assert b["verdict"][FINE_TUNE].startswith("BLOCKED")
    assert a["counts"][PASS] > b["counts"][PASS]

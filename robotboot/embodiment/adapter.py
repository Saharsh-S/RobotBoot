"""Small, fully understood adapter between a robot/dataset and SmolVLA (see docs/padding.md).

What it does: give the policy the TRUE feature shapes and the camera rename map.
What it does not do: pad (SmolVLA pads internally), normalize (Spec 05/06), or map action
semantics (impossible by adapter; that is what fine-tuning learns).
"""

from __future__ import annotations

from lerobot.configs.types import FeatureType, PolicyFeature

from robotboot.embodiment.schema import RobotConfig


def smolvla_features(robot: RobotConfig, rename_map: dict[str, str], max_dim: int = 32) -> tuple[dict, dict]:
    """(input_features, output_features) for SmolVLA with the robot's real dims and renamed cameras.

    Why: when fine-tuning from the checkpoint, LeRobot replaces output features from the dataset but
    KEEPS the checkpoint's input features (state (6,), camera1..3) if already set
    (lerobot/policies/factory.py:338-341; measured in docs/padding_probe.json). The model still runs
    because it pads, but the saved config would then misdescribe the robot.
    """
    s, a = robot.state.dim, robot.action.dim
    if not (s.known and a.known):
        raise ValueError("state and action dims must be known to build policy features")
    for what, d in (("state", s.value), ("action", a.value)):
        if d > max_dim:
            raise ValueError(f"{what} dim {d} > {max_dim}: SmolVLA does not truncate (vla_utils.py pad_vector)")
    inputs: dict[str, PolicyFeature] = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(s.value,))}
    for cam in robot.cameras:
        if cam.key not in rename_map:
            raise ValueError(f"camera {cam.key} has no rename_map entry")
        if not cam.resolution_hw.known:
            raise ValueError(f"camera {cam.key}: resolution unknown")
        h, w = cam.resolution_hw.value
        inputs[rename_map[cam.key]] = PolicyFeature(type=FeatureType.VISUAL, shape=(3, h, w))
    outputs = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(a.value,))}
    return inputs, outputs

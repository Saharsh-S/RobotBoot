"""Spec 04 robot (embodiment) config schema.

Every physical fact is a `Sourced` value carrying its provenance:
  documented: cited (file + line, URL, or dataset card);
  measured:   computed from data (cite the report or script);
  unknown:    not documented and not measured. The value must then be empty.
A missing fact is never filled with a guess. Checks on unknown facts return UNKNOWN, never PASS.
"""

from __future__ import annotations

from enum import Enum
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

T = TypeVar("T")


class Provenance(str, Enum):
    documented = "documented"
    measured = "measured"
    unknown = "unknown"


class Sourced(BaseModel, Generic[T]):
    """A value plus where it came from."""

    model_config = ConfigDict(extra="forbid")
    value: T | None = None
    provenance: Provenance
    source: str | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "Sourced[T]":
        if self.provenance is Provenance.unknown:
            if self.value is not None:
                raise ValueError("provenance 'unknown' must not carry a value (leave value empty)")
        else:
            if self.value is None:
                raise ValueError(f"provenance '{self.provenance.value}' needs a value (or mark it 'unknown')")
            if not self.source:
                raise ValueError(f"provenance '{self.provenance.value}' needs a source citation")
        return self

    @property
    def known(self) -> bool:
        return self.provenance is not Provenance.unknown


Representation = Literal["joint_position", "joint_velocity", "eef_pose", "eef_delta", "mixed"]
Mode = Literal["absolute", "delta"]
GripperEncoding = Literal["binary", "continuous", "none"]


class Joint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    index: int | None = Field(None, description="column in state (None if not in state)")
    unit: Sourced[str]
    limit_min: Sourced[float]
    limit_max: Sourced[float]
    is_gripper: bool = False


class StateSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dim: Sourced[int]
    representation: Sourced[Representation]
    units: Sourced[list[str]]
    ordering: Sourced[list[str]]

    @model_validator(mode="after")
    def _lengths(self) -> "StateSpec":
        _check_len("state", self.dim, self.units, self.ordering)
        return self


class ActionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dim: Sourced[int]
    representation: Sourced[Representation]
    mode: Sourced[Mode]
    units: Sourced[list[str]]
    ordering: Sourced[list[str]]
    gripper_index: int | None = None
    gripper_encoding: Sourced[GripperEncoding]
    bound_low: Sourced[list[float]]
    bound_high: Sourced[list[float]]

    @model_validator(mode="after")
    def _lengths(self) -> "ActionSpec":
        _check_len("action", self.dim, self.units, self.ordering, self.bound_low, self.bound_high)
        if self.gripper_index is not None and self.dim.known and not 0 <= self.gripper_index < self.dim.value:
            raise ValueError(f"action.gripper_index {self.gripper_index} outside 0..{self.dim.value - 1}")
        return self


class Camera(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str = Field(description="observation key as recorded, e.g. observation.images.wrist")
    role: Sourced[Literal["wrist", "front", "top", "side", "third_person"]]
    resolution_hw: Sourced[list[int]]
    fps: Sourced[float]


class RobotConfig(BaseModel):
    """One robot embodiment, every fact cited."""

    model_config = ConfigDict(extra="forbid")
    robot_id: str
    embodiment_type: Sourced[str]
    control_hz: Sourced[float]
    # The fps value this robot's datasets carry in their metadata (may differ from control_hz when
    # a converter relabels it).
    dataset_fps_label: Sourced[float] = Field(
        default_factory=lambda: Sourced[float](provenance=Provenance.unknown)
    )
    # How many control steps one recorded dataset frame spans (1 = one frame per control step).
    # Needed when the recorded fps label differs from the control rate.
    dataset_frame_control_steps: Sourced[int] = Field(
        default_factory=lambda: Sourced[int](provenance=Provenance.unknown)
    )
    joints: list[Joint]
    state: StateSpec
    action: ActionSpec
    cameras: list[Camera]
    workspace: Sourced[str] = Field(default_factory=lambda: Sourced[str](provenance=Provenance.unknown))
    sources: dict[str, str] = Field(description="citation id -> full reference")

    @model_validator(mode="after")
    def _cross(self) -> "RobotConfig":
        keys = [c.key for c in self.cameras]
        if len(set(keys)) != len(keys):
            raise ValueError(f"duplicate camera keys: {keys}")
        names = [j.name for j in self.joints]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate joint names: {names}")
        if self.state.dim.known:
            for j in self.joints:
                if j.index is not None and not 0 <= j.index < self.state.dim.value:
                    raise ValueError(f"joint {j.name}: index {j.index} outside state dim {self.state.dim.value}")
        return self


def _check_len(what: str, dim: Sourced[int], *lists: Sourced[list]) -> None:
    if not dim.known:
        return
    for s in lists:
        if s.known and len(s.value) != dim.value:
            raise ValueError(f"{what}: a per-dimension list has {len(s.value)} entries but dim is {dim.value}")

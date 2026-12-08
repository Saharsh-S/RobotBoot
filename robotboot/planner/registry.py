"""Spec 09: the vocabulary System 2 may use, and the conditions it may ask about.

Skills/instructions come ONLY from the dataset's real task strings (meta/tasks of the pinned
LIBERO-Object episodes), stored in `configs/skills.yaml` by `scripts/build_skill_registry.py`.
The fine-tuned policy saw exactly these 10 strings in training; other phrasings are undefined
behaviour, so the planner may emit nothing else.

Conditions are named checks. Each declares the signals it needs and whether our data can verify
it. An unverifiable condition can never PASS (robotboot/planner/conditions.py).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SKILLS_PATH = ROOT / "configs" / "skills.yaml"
PICK_PLACE = re.compile(r"^pick up the (?P<obj>.+) and place it in the basket$")
SKILL_PICK_PLACE = "pick_and_place_in_basket"
MAX_STEPS = 280  # LeRobot TASK_SUITE_MAX_STEPS["libero_object"] (sim/integrations/libero.py:136)


@dataclass(frozen=True)
class Skill:
    skill: str
    instruction: str  # exact dataset task string
    task_index: int
    object: str


@dataclass(frozen=True)
class SkillRegistry:
    skills: tuple[Skill, ...]
    source: str = ""

    @classmethod
    def from_tasks(cls, tasks: dict[int, str], source: str = "") -> "SkillRegistry":
        out = []
        for ti, text in sorted(tasks.items()):
            m = PICK_PLACE.match(text)
            if not m:
                raise ValueError(f"task {ti} does not match the pick-and-place template: {text!r}")
            out.append(Skill(SKILL_PICK_PLACE, text, int(ti), m["obj"]))
        if len({s.object for s in out}) != len(out):
            raise ValueError("duplicate object names in the registry")
        return cls(tuple(out), source)

    @classmethod
    def load(cls, path: Path = SKILLS_PATH) -> "SkillRegistry":
        d = yaml.safe_load(Path(path).read_text())
        return cls.from_tasks({int(s["task_index"]): s["instruction"] for s in d["skills"]}, d.get("source", ""))

    @property
    def instructions(self) -> set[str]:
        return {s.instruction for s in self.skills}

    @property
    def objects(self) -> dict[str, Skill]:
        return {s.object: s for s in self.skills}

    def by_instruction(self, text: str) -> Skill | None:
        return next((s for s in self.skills if s.instruction == text), None)


@dataclass(frozen=True)
class ConditionSpec:
    name: str
    signals: tuple[str, ...]
    verifiable: bool
    description: str
    evidence_rule: str


# Thresholds are measured on the TRAIN split (reports/planner_trace.md "conditions").
GRIPPER_GAP_THRESHOLD_M = 0.068  # finger gap = state[6] - state[7]; open >= 0.0717 (0.5 pct), closed <= 0.0651 (99.5 pct)
ARM_MOVED_MIN_PATH_M = 0.10  # shortest train demo moves the eef 0.904 m
CONSISTENT_MAX_FLAG_FRACTION = 0.05  # Spec 08 MLP 1%-false-alarm threshold; allow 5 % flagged steps

CONDITIONS: dict[str, ConditionSpec] = {c.name: c for c in [
    ConditionSpec("gripper_open", ("observation.state[6:8]",), True, "fingers apart",
                  f"finger gap >= {GRIPPER_GAP_THRESHOLD_M} m at the check frame"),
    ConditionSpec("gripper_closed", ("observation.state[6:8]",), True, "fingers together (on an object or empty)",
                  f"finger gap < {GRIPPER_GAP_THRESHOLD_M} m at the check frame"),
    ConditionSpec("release_commanded", ("action[6]",), True, "the last executed gripper command is 'open' (-1)",
                  "last action[6] == -1 (holds on 99.7 % of train demos; the fingers themselves are still below "
                  "the open threshold at the last frame in 19.3 % of them)"),
    ConditionSpec("arm_moved", ("observation.state[0:3]",), True, "the end effector travelled during the subtask",
                  f"eef path length >= {ARM_MOVED_MIN_PATH_M} m over the subtask"),
    ConditionSpec("execution_consistent", ("observation.state", "action"), True,
                  "the arm moved as its commands predict (Spec 08 outcome predictor)",
                  f"<= {CONSISTENT_MAX_FLAG_FRACTION:.0%} of steps above the MLP 1%-false-alarm threshold"),
    ConditionSpec("object_visible", ("camera images", "object detector"), False,
                  "the named object is in the scene", "no object detector or scene annotation in our data"),
    ConditionSpec("object_grasped", ("object pose", "contact sensing"), False,
                  "the named object is in the gripper", "no object state; a closed gripper may be empty"),
    ConditionSpec("object_in_basket", ("object pose", "basket pose"), False,
                  "the named object ended in the basket", "no object/basket state in the dataset"),
]}

# The contract for the one skill we have.
SKILL_CONTRACT = {
    SKILL_PICK_PLACE: {
        "precondition": ["gripper_open", "object_visible"],
        # Not "gripper_open": 19.3 % of successful train demos end before the fingers finish opening [measured].
        "postcondition": ["arm_moved", "release_commanded", "execution_consistent", "object_in_basket"],
    }
}

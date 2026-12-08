"""Spec 09: the System 2 -> System 1 contract as Pydantic models.

Validation needs the registry, passed as context:
    Plan.model_validate(data, context={"registry": SkillRegistry.load()})
Without a registry in the context, validation refuses (it never accepts unchecked instructions).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from robotboot.planner.registry import CONDITIONS, MAX_STEPS, SKILL_CONTRACT, SkillRegistry


class Subtask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    skill: str
    instruction: str
    precondition: list[str] = Field(min_length=1)
    postcondition: list[str] = Field(min_length=1)
    max_steps: int = Field(gt=0, le=MAX_STEPS)

    @field_validator("precondition", "postcondition")
    @classmethod
    def _known_conditions(cls, v: list[str]) -> list[str]:
        unknown = [c for c in v if c not in CONDITIONS]
        if unknown:
            raise ValueError(f"unknown condition(s) {unknown}; allowed: {sorted(CONDITIONS)}")
        return v

    @model_validator(mode="after")
    def _in_registry(self, info: ValidationInfo) -> "Subtask":
        reg = (info.context or {}).get("registry")
        if not isinstance(reg, SkillRegistry):
            raise ValueError("validation needs context={'registry': SkillRegistry}")
        sk = reg.by_instruction(self.instruction)
        if sk is None:
            raise ValueError(f"instruction not in the skill registry (out of vocabulary): {self.instruction!r}")
        if sk.skill != self.skill:
            raise ValueError(f"instruction belongs to skill {sk.skill!r}, not {self.skill!r}")
        contract = SKILL_CONTRACT[self.skill]
        for kind in ("precondition", "postcondition"):
            missing = set(contract[kind]) - set(getattr(self, kind))
            if missing:
                raise ValueError(f"{kind} must include the skill contract's {sorted(missing)}")
        return self


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: str = Field(min_length=1)
    subtasks: list[Subtask] = Field(min_length=1, max_length=10)


def plan_json_schema() -> dict:
    return Plan.model_json_schema()

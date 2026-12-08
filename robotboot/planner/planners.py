"""Spec 09: System 2 planners behind one interface: request (str) -> PlanResult.

DeterministicPlanner: template rules; only registry instructions; anything else is rejected.
LLMPlanner: any text generator (`generate(prompt) -> str`) constrained to the Plan JSON schema; output
validated, ONE retry with the validation error, then fallback to the deterministic planner. Every raw
output is kept in the result for the trace. Nothing is executed unless a validated Plan exists.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import ValidationError

from robotboot.planner.registry import MAX_STEPS, SKILL_CONTRACT, SKILL_PICK_PLACE, SkillRegistry
from robotboot.planner.schema import Plan, plan_json_schema


class PlanningError(ValueError):
    """The request cannot be expressed with the registry (e.g. out-of-vocabulary object)."""


@dataclass
class PlanResult:
    plan: Plan | None
    planner: str  # which planner produced `plan`
    request: str
    attempts: list[dict] = field(default_factory=list)  # raw LLM outputs + validation errors
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.plan is not None


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ,]", " ", text.lower())).strip()


class DeterministicPlanner:
    """Rules (in order):
    1. the request IS a registry instruction -> one subtask;
    2. "put|place|move|pick up <objects> (in|into) the basket" or "pick up <objects>",
       <objects> = one or more registry object names joined by "," / "and" -> one subtask each, in order.
    Anything else -> PlanningError. Unknown object names are never mapped to "similar" ones.
    """

    name = "deterministic"
    VERBS = r"(?:put|place|move|pick up|bring)"

    def __init__(self, registry: SkillRegistry, max_steps: int = MAX_STEPS):
        self.reg, self.max_steps = registry, max_steps

    def _subtask(self, obj: str) -> dict:
        sk = self.reg.objects[obj]
        c = SKILL_CONTRACT[SKILL_PICK_PLACE]
        return {"skill": sk.skill, "instruction": sk.instruction, "precondition": list(c["precondition"]),
                "postcondition": list(c["postcondition"]), "max_steps": self.max_steps}

    def objects_in(self, request: str) -> list[str]:
        r = _norm(request)
        exact = self.reg.by_instruction(request.strip().lower())
        if exact:
            return [exact.object]
        m = re.fullmatch(rf"(?:please )?{self.VERBS} (?P<objs>.+?)(?: (?:in|into) the basket)?", r)
        if not m:
            raise PlanningError(f"request does not match any planner template: {request!r}")
        parts = [p.strip() for p in re.split(r",| and ", m["objs"]) if p.strip()]
        out = []
        for p in parts:
            p = re.sub(r"^(?:the|a|an) ", "", p)
            if p not in self.reg.objects:
                raise PlanningError(f"object {p!r} is not in the skill registry; known: {sorted(self.reg.objects)}")
            out.append(p)
        if len(set(out)) != len(out):
            raise PlanningError("an object is named twice")
        return out

    def plan(self, request: str) -> PlanResult:
        try:
            objs = self.objects_in(request)
            data = {"task": request, "subtasks": [self._subtask(o) for o in objs]}
            return PlanResult(Plan.model_validate(data, context={"registry": self.reg}), self.name, request)
        except (PlanningError, ValidationError) as e:
            return PlanResult(None, self.name, request, error=str(e))


def build_prompt(request: str, registry: SkillRegistry, error: str | None = None) -> str:
    lines = [
        "You are the task planner for a robot arm. Turn the request into a JSON plan.",
        "Rules: use ONLY these instructions, copied exactly (one subtask per object):",
        *[f'- "{s.instruction}"  (skill "{s.skill}")' for s in registry.skills],
        f"precondition must include {SKILL_CONTRACT[SKILL_PICK_PLACE]['precondition']}; "
        f"postcondition must include {SKILL_CONTRACT[SKILL_PICK_PLACE]['postcondition']}; max_steps <= {MAX_STEPS}.",
        "If the request needs anything not in the list, output {\"task\": \"<request>\", \"subtasks\": []}.",
        "Output only JSON matching this schema:",
        json.dumps(plan_json_schema()),
        f"Request: {request}",
    ]
    if error:
        lines.append(f"Your previous output was invalid: {error}. Return corrected JSON only.")
    return "\n".join(lines)


def _extract_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in the output")
    return json.loads(m.group(0))


class LLMPlanner:
    name = "llm"

    def __init__(self, registry: SkillRegistry, generate: Callable[[str], str], fallback: DeterministicPlanner | None = None):
        self.reg, self.generate = registry, generate
        self.fallback = fallback or DeterministicPlanner(registry)

    def plan(self, request: str) -> PlanResult:
        attempts, error = [], None
        for i in range(2):  # first try + one retry
            prompt = build_prompt(request, self.reg, error)
            try:
                raw = self.generate(prompt)
            except Exception as e:  # generator failure counts as an invalid attempt
                raw, error = None, f"generator error: {e}"
                attempts.append({"attempt": i, "raw": raw, "error": error})
                continue
            try:
                plan = Plan.model_validate(_extract_json(raw), context={"registry": self.reg})
                attempts.append({"attempt": i, "raw": raw, "error": None})
                return PlanResult(plan, self.name, request, attempts)
            except (ValueError, ValidationError) as e:
                error = str(e).splitlines()[0] if isinstance(e, ValidationError) else str(e)
                if isinstance(e, ValidationError):
                    error = "; ".join(f"{'.'.join(map(str, d['loc']))}: {d['msg']}" for d in e.errors())
                attempts.append({"attempt": i, "raw": raw, "error": error})
        fb = self.fallback.plan(request)
        fb.attempts = attempts
        fb.planner = f"{self.fallback.name} (fallback after {len(attempts)} invalid LLM outputs)"
        return fb

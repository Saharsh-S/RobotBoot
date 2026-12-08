"""Spec 09: schema validation, planners, LLM fallback, out-of-vocabulary rejection, condition checks."""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError

from robotboot.planner.conditions import Signals, Status, check, subtask_status
from robotboot.planner.planners import DeterministicPlanner, LLMPlanner, build_prompt
from robotboot.planner.registry import CONDITIONS, SKILL_CONTRACT, SkillRegistry
from robotboot.planner.schema import Plan

TASKS = {21: "pick up the ketchup and place it in the basket", 25: "pick up the milk and place it in the basket",
         23: "pick up the bbq sauce and place it in the basket"}


@pytest.fixture
def reg():
    return SkillRegistry.from_tasks(TASKS)


def sub(instr="pick up the milk and place it in the basket", **kw):
    c = SKILL_CONTRACT["pick_and_place_in_basket"]
    return {"skill": "pick_and_place_in_basket", "instruction": instr, "precondition": list(c["precondition"]),
            "postcondition": list(c["postcondition"]), "max_steps": 280, **kw}


def test_registry_from_real_task_file():
    r = SkillRegistry.load()  # configs/skills.yaml, generated from dataset meta
    assert len(r.skills) == 10 and {s.task_index for s in r.skills} == set(range(20, 30))
    assert "chocolate pudding" in r.objects
    with pytest.raises(ValueError):
        SkillRegistry.from_tasks({1: "open the drawer"})


def test_schema_accepts_valid_and_rejects_invalid(reg):
    ok = Plan.model_validate({"task": "t", "subtasks": [sub()]}, context={"registry": reg})
    assert ok.subtasks[0].max_steps == 280
    bad = [
        {"task": "t", "subtasks": []},  # no subtasks
        {"task": "t", "subtasks": [sub(max_steps=0)]},
        {"task": "t", "subtasks": [sub(max_steps=281)]},  # above LIBERO-Object limit
        {"task": "t", "subtasks": [sub(instr="grab the milk")]},  # out of vocabulary
        {"task": "t", "subtasks": [sub(skill="open_drawer")]},
        {"task": "t", "subtasks": [sub(postcondition=["arm_moved"])]},  # drops the contract's conditions
        {"task": "t", "subtasks": [sub(precondition=["gripper_open", "object_visible", "is_magic"])]},
        {"task": "t", "subtasks": [{**sub(), "extra": 1}]},
    ]
    for b in bad:
        with pytest.raises(ValidationError):
            Plan.model_validate(b, context={"registry": reg})
    with pytest.raises(ValidationError):  # no registry -> refuse
        Plan.model_validate({"task": "t", "subtasks": [sub()]})


def test_deterministic_planner_templates(reg):
    p = DeterministicPlanner(reg)
    assert [s.instruction for s in p.plan("pick up the milk and place it in the basket").plan.subtasks] == [TASKS[25]]
    r = p.plan("Put the ketchup, the milk and the bbq sauce in the basket")
    assert r.ok and [s.instruction for s in r.plan.subtasks] == [TASKS[21], TASKS[25], TASKS[23]]
    assert p.plan("place milk into the basket").ok


@pytest.mark.parametrize("req", ["pick up the banana", "put the milk in the fridge", "dance",
                                 "put the ketchup and the banana in the basket", "put the milky drink in the basket",
                                 "put the milk and the milk in the basket"])
def test_out_of_vocabulary_rejected(reg, req):
    r = DeterministicPlanner(reg).plan(req)
    assert not r.ok and r.plan is None and r.error


def test_llm_valid_output_used(reg):
    raw = "Here is the plan:\n" + json.dumps({"task": "milk", "subtasks": [sub()]})
    r = LLMPlanner(reg, lambda prompt: raw).plan("put the milk in the basket")
    assert r.ok and r.planner == "llm" and r.attempts[0]["raw"] == raw


def test_llm_retry_once_then_valid(reg):
    outs = iter(["not json", json.dumps({"task": "milk", "subtasks": [sub()]})])
    prompts = []

    def gen(p):
        prompts.append(p)
        return next(outs)
    r = LLMPlanner(reg, gen).plan("put the milk in the basket")
    assert r.ok and r.planner == "llm" and len(r.attempts) == 2
    assert "previous output was invalid" in prompts[1]


def test_invalid_llm_output_triggers_fallback(reg):
    hallucinated = json.dumps({"task": "x", "subtasks": [sub(instr="grab the milk carton gently")]})
    calls = []
    r = LLMPlanner(reg, lambda p: calls.append(p) or hallucinated).plan("put the milk in the basket")
    assert len(calls) == 2  # one retry, no more
    assert r.ok and r.planner.startswith("deterministic (fallback")
    assert [s.instruction for s in r.plan.subtasks] == [TASKS[25]]
    assert all(a["error"] for a in r.attempts)


def test_llm_and_fallback_both_fail_gives_no_plan(reg):
    def boom(p):
        raise RuntimeError("offline")
    r = LLMPlanner(reg, boom).plan("pick up the banana")
    assert not r.ok and r.plan is None and len(r.attempts) == 2


def test_prompt_lists_only_registry_instructions(reg):
    p = build_prompt("x", reg)
    for t in TASKS.values():
        assert t in p


def states(gap_end=0.075, T=30, move=0.01):
    s = np.zeros((T, 8))
    s[:, 0] = np.arange(T) * move
    s[:, 6], s[:, 7] = gap_end / 2, -gap_end / 2
    return s


def test_unverifiable_conditions_never_pass():
    unver = [n for n, c in CONDITIONS.items() if not c.verifiable]
    assert {"object_in_basket", "object_grasped", "object_visible"} <= set(unver)
    sig = Signals(states(), np.zeros((30, 7)), np.zeros(29), 1.0)
    for n in unver:
        for at in ("start", "end"):
            assert check(n, sig, at).status == Status.UNVERIFIABLE


def test_verifiable_conditions():
    open_ = Signals(states(0.075))
    closed = Signals(states(0.03))
    assert check("gripper_open", open_).status == Status.PASS
    assert check("gripper_open", closed).status == Status.FAIL
    assert check("gripper_closed", closed).status == Status.PASS
    assert check("arm_moved", open_).status == Status.PASS  # 0.29 m
    assert check("arm_moved", Signals(states(move=0.0))).status == Status.FAIL
    assert check("execution_consistent", open_).status == Status.UNVERIFIABLE  # no predictor
    acts = np.zeros((30, 7))
    acts[:, 6] = 1
    assert check("release_commanded", Signals(states(), acts)).status == Status.FAIL
    acts[-1, 6] = -1
    assert check("release_commanded", Signals(states(), acts)).status == Status.PASS
    assert check("release_commanded", Signals(states())).status == Status.UNVERIFIABLE
    assert check("execution_consistent", Signals(states(), None, np.r_[np.zeros(95), np.ones(5) * 9], 4.4)).status == Status.PASS
    assert check("execution_consistent", Signals(states(), None, np.r_[np.zeros(90), np.ones(10) * 9], 4.4)).status == Status.FAIL


def test_subtask_status_never_done_with_unverifiable():
    acts = -np.ones((30, 7))
    sig = Signals(states(), acts, np.zeros(29), 4.4)
    pre = [check("gripper_open", sig, "start")]
    post = [check(n, sig) for n in SKILL_CONTRACT["pick_and_place_in_basket"]["postcondition"]]
    st = subtask_status(pre, post)
    assert st.startswith("VERIFIED_PARTIALLY") and "DONE" not in st.split(" ")[0]
    assert subtask_status([check("gripper_open", Signals(states(0.01)), "start")], post).startswith("NOT_STARTED")

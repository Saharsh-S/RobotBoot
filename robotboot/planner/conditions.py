"""Spec 09: evaluate named conditions on available signals. UNVERIFIABLE conditions never PASS.

Signals for a subtask window: states [T, 8], actions [T, 7] (what was executed), and optionally a
per-step outcome-predictor score with its threshold (Spec 08).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from robotboot.planner.registry import (ARM_MOVED_MIN_PATH_M, CONDITIONS, CONSISTENT_MAX_FLAG_FRACTION,
                                        GRIPPER_GAP_THRESHOLD_M)


class Status(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNVERIFIABLE = "UNVERIFIABLE"


@dataclass
class ConditionResult:
    name: str
    status: Status
    evidence: str
    value: float | None = None

    def to_dict(self) -> dict:
        return {"name": self.name, "status": self.status.value, "evidence": self.evidence, "value": self.value}


@dataclass
class Signals:
    states: np.ndarray  # [T, 8]
    actions: np.ndarray | None = None  # [T, 7]
    predictor_scores: np.ndarray | None = None  # [T-?] per-step anomaly scores
    predictor_threshold: float | None = None


def gripper_gap(state: np.ndarray) -> float:
    return float(state[6] - state[7])


def check(name: str, sig: Signals, at: str = "end") -> ConditionResult:
    """Evaluate `name` at the first ("start") or last ("end") frame / over the whole window."""
    spec = CONDITIONS.get(name)
    if spec is None:
        raise KeyError(f"unknown condition {name}")
    if not spec.verifiable:
        return ConditionResult(name, Status.UNVERIFIABLE, f"needs {', '.join(spec.signals)}: {spec.evidence_rule}")
    s = sig.states[0] if at == "start" else sig.states[-1]
    if name in ("gripper_open", "gripper_closed"):
        g = gripper_gap(s)
        ok = g >= GRIPPER_GAP_THRESHOLD_M if name == "gripper_open" else g < GRIPPER_GAP_THRESHOLD_M
        return ConditionResult(name, Status.PASS if ok else Status.FAIL,
                               f"finger gap {g:.4f} m at {at} frame (threshold {GRIPPER_GAP_THRESHOLD_M})", g)
    if name == "release_commanded":
        if sig.actions is None or len(sig.actions) == 0:
            return ConditionResult(name, Status.UNVERIFIABLE, "no executed actions for this window")
        g = float(sig.actions[-1, 6])
        return ConditionResult(name, Status.PASS if g == -1.0 else Status.FAIL, f"last gripper command {g:+.0f}", g)
    if name == "arm_moved":
        path = float(np.linalg.norm(np.diff(sig.states[:, :3], axis=0), axis=1).sum()) if len(sig.states) > 1 else 0.0
        return ConditionResult(name, Status.PASS if path >= ARM_MOVED_MIN_PATH_M else Status.FAIL,
                               f"eef path {path:.3f} m (min {ARM_MOVED_MIN_PATH_M})", path)
    if name == "execution_consistent":
        if sig.predictor_scores is None or sig.predictor_threshold is None:
            return ConditionResult(name, Status.UNVERIFIABLE, "outcome predictor not available for this window")
        frac = float((sig.predictor_scores > sig.predictor_threshold).mean())
        return ConditionResult(name, Status.PASS if frac <= CONSISTENT_MAX_FLAG_FRACTION else Status.FAIL,
                               f"{frac:.1%} of {len(sig.predictor_scores)} steps above {sig.predictor_threshold:.2f}", frac)
    raise NotImplementedError(f"verifiable condition {name} has no check")  # registry/check mismatch


def subtask_status(pre: list[ConditionResult], post: list[ConditionResult]) -> str:
    """Never 'DONE' when anything is unverifiable: the strongest status is VERIFIED_PARTIALLY."""
    if any(r.status == Status.FAIL for r in pre):
        return "NOT_STARTED (precondition failed)"
    if any(r.status == Status.FAIL for r in post):
        return "FAILED (postcondition failed)"
    if any(r.status == Status.UNVERIFIABLE for r in pre + post):
        return "VERIFIED_PARTIALLY (no verifiable check failed; some conditions unverifiable)"
    return "DONE (all conditions verified)"

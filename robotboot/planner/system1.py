"""Spec 09: System 1 adapter. Subtask + observation -> action chunk, via the standard processors.

The policy is loaded with `robotboot.model.load_policy_for_robot` (train-split stats, rename map,
true features), exactly as in evaluation; the call is `robotboot.eval.offline.predict`.
The adapter refuses instructions outside the registry (System 1 only accepts what it was trained on).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from robotboot.planner.registry import SkillRegistry
from robotboot.planner.schema import Subtask


@dataclass
class ChunkSummary:
    input_keys: dict[str, list[int]]
    instruction: str
    shape: list[int]
    first_action: list[float]
    mean_abs: list[float]
    gripper_mean: float
    seconds: float

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class System1Adapter:
    def __init__(self, loaded, registry: SkillRegistry, device: str, max_action_dim: int, horizon: int, action_dim: int):
        self.loaded, self.reg, self.device = loaded, registry, device
        self.max_action_dim, self.horizon, self.action_dim = max_action_dim, horizon, action_dim

    def act(self, subtask: Subtask, observation: dict, noise_seed: int) -> tuple[np.ndarray, ChunkSummary]:
        import time

        from robotboot.eval.offline import predict

        if subtask.instruction not in self.reg.instructions:
            raise ValueError("System 1 refuses an instruction outside the registry")
        obs = {k: v for k, v in observation.items() if k.startswith("observation.")}
        obs["task"] = subtask.instruction  # the instruction System 2 chose, not the recording's label
        g = torch.Generator().manual_seed(noise_seed)
        noise = torch.randn(1, self.horizon, self.max_action_dim, generator=g)
        t0 = time.time()
        chunk = predict(self.loaded, [obs], noise, self.device)[0].numpy()[:, : self.action_dim]
        dt = time.time() - t0
        summ = ChunkSummary(
            input_keys={k: list(v.shape) for k, v in obs.items() if hasattr(v, "shape")},
            instruction=subtask.instruction, shape=list(chunk.shape),
            first_action=[round(float(x), 4) for x in chunk[0]],
            mean_abs=[round(float(x), 4) for x in np.abs(chunk).mean(0)],
            gripper_mean=round(float(chunk[:, -1].mean()), 4), seconds=round(dt, 3))
        return chunk, summ

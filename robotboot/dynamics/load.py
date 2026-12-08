"""Load the selected Spec 08 MLP outcome predictor with its normalizer, residual scale and threshold."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from robotboot.dynamics.data import Normalizer, Transitions
from robotboot.dynamics.detect import scores
from robotboot.dynamics.models import MLP, MLPConfig

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "outcome_predictor"


@dataclass
class OutcomePredictor:
    model: MLP
    scale: np.ndarray
    threshold: float  # 1 % false alarms on clean validation steps

    def step_scores(self, tr: Transitions) -> np.ndarray:
        return scores(self.model.predict(tr) - tr.ds, self.scale)


def load_outcome_predictor(results: Path = RESULTS) -> OutcomePredictor:
    m = json.loads((results / "metrics.json").read_text())
    h = int(m["selected"]["mlp"])
    norm = Normalizer(**{k: np.asarray(v) for k, v in m["normalizer"].items()})
    cfg = m["mlp_config"]
    mlp = MLP(norm, h, MLPConfig(**{**cfg, "hidden": tuple(cfg["hidden"])}))
    n_in = 15 if h == 0 else 30  # 8 state + 7 action (+ 7 prev action + 8 prev Δs)
    mlp.net = mlp._build(n_in, 8)
    mlp.net.load_state_dict(torch.load(results / f"mlp_h{h}.pt", weights_only=True))
    mlp.net.eval()
    return OutcomePredictor(mlp, np.asarray(m["residual_scale_train"]["mlp"]),
                            float(m["detection"]["mlp"]["threshold_fa1_from_val"]))

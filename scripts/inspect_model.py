"""Spec 01 steps 7-8: dump the full policy config and count parameters per submodule.

Writes docs/smolvla_config.json and docs/param_counts.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections import defaultdict
from enum import Enum
from pathlib import Path

from torch import nn

from robotboot.model import CheckpointSpec, load_policy

DOCS = Path(__file__).resolve().parents[1] / "docs"


def _jsonable(obj: object) -> object:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, str | int | float | bool) or obj is None:
        return obj
    return str(obj)


def count_params(module: nn.Module) -> dict[str, int]:
    """Total, trainable (requires_grad) and frozen parameter counts."""
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def submodule_breakdown(policy: nn.Module) -> dict[str, dict[str, int]]:
    """Group parameters by a readable component name (by parameter-name prefix)."""
    groups = {
        "vision_encoder": "model.vlm_with_expert.vlm.model.vision_model.",
        "vision_connector": "model.vlm_with_expert.vlm.model.connector.",
        "vlm_text_layers": "model.vlm_with_expert.vlm.model.text_model.",
        "vlm_lm_head": "model.vlm_with_expert.vlm.lm_head.",
        "action_expert": "model.vlm_with_expert.lm_expert.",
    }
    out: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "trainable": 0, "frozen": 0})
    for name, p in policy.named_parameters():
        group = next((g for g, prefix in groups.items() if name.startswith(prefix)), None)
        if group is None:  # projections directly on VLAFlowMatching, e.g. state_proj
            group = "proj:" + name.split(".")[1]
        out[group]["total"] += p.numel()
        out[group]["trainable" if p.requires_grad else "frozen"] += p.numel()
    return dict(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    loaded = load_policy(CheckpointSpec.from_yaml(), device=args.device)
    policy = loaded.policy
    # The policy is loaded in eval mode; requires_grad flags are set at construction
    # (smolvlm_with_expert.py:152-191, modeling_smolvla.py:594-596), so they already
    # reflect the default fine-tuning config.

    cfg_json = _jsonable(loaded.config)
    (DOCS / "smolvla_config.json").write_text(json.dumps(cfg_json, indent=2) + "\n")

    counts = {
        "overall": count_params(policy),
        "by_component": submodule_breakdown(policy),
        "flags": {
            k: getattr(loaded.config, k)
            for k in ("freeze_vision_encoder", "train_expert_only", "train_state_proj")
        },
        "label": "measured (counted from loaded checkpoint)",
    }
    (DOCS / "param_counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts, indent=2))
    print(f"-> wrote {DOCS / 'smolvla_config.json'} and {DOCS / 'param_counts.json'}")


if __name__ == "__main__":
    main()

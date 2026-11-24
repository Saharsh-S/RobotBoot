"""Load the pinned SmolVLA checkpoint together with its official pre/post-processors.

Everything is pinned to the commits in configs/checkpoint.yaml, including the VLM backbone,
which SmolVLA would otherwise resolve at the Hub's latest revision.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import snapshot_download
from lerobot.configs import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla import SmolVLAConfig, SmolVLAPolicy

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT_CFG = REPO_ROOT / "configs" / "checkpoint.yaml"


@dataclass(frozen=True)
class CheckpointSpec:
    """Pinned repo ids and revisions for the policy and its backbone."""

    policy_repo_id: str
    policy_revision: str
    backbone_repo_id: str
    backbone_revision: str
    backbone_allow_patterns: tuple[str, ...]

    @classmethod
    def from_yaml(cls, path: Path = DEFAULT_CHECKPOINT_CFG) -> CheckpointSpec:
        """Read configs/checkpoint.yaml."""
        raw = yaml.safe_load(Path(path).read_text())
        return cls(
            policy_repo_id=raw["policy"]["repo_id"],
            policy_revision=raw["policy"]["revision"],
            backbone_repo_id=raw["backbone"]["repo_id"],
            backbone_revision=raw["backbone"]["revision"],
            backbone_allow_patterns=tuple(raw["backbone"]["allow_patterns"]),
        )


@dataclass
class LoadedPolicy:
    """A policy plus the processors that must wrap every call to it."""

    policy: SmolVLAPolicy
    preprocessor: Any
    postprocessor: Any
    config: SmolVLAConfig
    backbone_path: str


def stats_coverage(loaded: LoadedPolicy) -> dict[str, dict[str, bool]]:
    """For each (un)normalizer step, which STATE/ACTION features actually have stats loaded.

    NormalizerProcessorStep returns a tensor unchanged when its key has no stats
    (lerobot/processor/normalize_processor.py:333), so missing stats are a silent no-op.
    """
    out: dict[str, dict[str, bool]] = {}
    keys = [k for k, f in loaded.config.input_features.items() if f.type.value == "STATE"]
    keys += list(loaded.config.output_features)
    for pipe_name, pipe in (("preprocessor", loaded.preprocessor), ("postprocessor", loaded.postprocessor)):
        for step in pipe.steps:
            stats = getattr(step, "_tensor_stats", None)
            if stats is not None:
                out[f"{pipe_name}.{type(step).__name__}"] = {k: k in stats for k in keys}
    return out


def pinned_backbone_path(spec: CheckpointSpec) -> str:
    """Download (or reuse from cache) the backbone at its pinned commit; return the local path."""
    return snapshot_download(
        spec.backbone_repo_id,
        revision=spec.backbone_revision,
        allow_patterns=list(spec.backbone_allow_patterns),
    )


def load_config(spec: CheckpointSpec, device: str) -> SmolVLAConfig:
    """Load the checkpoint's config at the pinned revision, set device and pinned backbone path."""
    cfg = PreTrainedConfig.from_pretrained(spec.policy_repo_id, revision=spec.policy_revision)
    if not isinstance(cfg, SmolVLAConfig):
        raise TypeError(f"Expected SmolVLAConfig, got {type(cfg).__name__}")
    cfg.device = device
    # vlm_model_name is passed to transformers' from_pretrained (smolvlm_with_expert.py:92-101);
    # a local snapshot path pins the backbone weights, config and image processor.
    cfg.vlm_model_name = pinned_backbone_path(spec)
    return cfg


def load_policy(spec: CheckpointSpec | None = None, device: str = "mps") -> LoadedPolicy:
    """Load SmolVLA weights and its saved pre/post-processors, both at the pinned revision.

    The saved processors carry the checkpoint's own normalization stats and were saved with
    device="cuda"; we override the device steps and pin the tokenizer to the local backbone.
    """
    spec = spec or CheckpointSpec.from_yaml()
    cfg = load_config(spec, device)
    policy = SmolVLAPolicy.from_pretrained(
        spec.policy_repo_id, config=cfg, revision=spec.policy_revision
    )
    preprocessor, postprocessor = make_pre_post_processors(
        cfg,
        pretrained_path=spec.policy_repo_id,
        pretrained_revision=spec.policy_revision,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "tokenizer_processor": {"tokenizer_name": cfg.vlm_model_name},
        },
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    return LoadedPolicy(policy, preprocessor, postprocessor, cfg, cfg.vlm_model_name)


def load_policy_for_robot(
    *,
    input_features: dict,
    output_features: dict,
    rename_map: dict[str, str],
    stats: dict,
    device: str = "mps",
    checkpoint_dir: str | Path | None = None,
    spec: CheckpointSpec | None = None,
) -> LoadedPolicy:
    """Load SmolVLA for a specific robot/dataset with the SAME processing everywhere (Specs 05-07).

    - weights: the pinned pretrained checkpoint (checkpoint_dir=None) or a local fine-tuned one;
    - features: the robot's true shapes (robotboot/embodiment/adapter.py), not the checkpoint's 6-D;
    - cameras: renamed with LeRobot's rename_observations_processor;
    - normalization: TRAIN-split stats (robotboot/data/stats.py) override whatever the processor
      files carry. LeRobot keeps explicitly passed stats over saved state
      (processor/normalize_processor.py NormalizerProcessorStep.load_state_dict).
    """
    spec = spec or CheckpointSpec.from_yaml()
    if checkpoint_dir is None:
        cfg = load_config(spec, device)
        weights, revision = spec.policy_repo_id, spec.policy_revision
    else:
        cfg = PreTrainedConfig.from_pretrained(str(checkpoint_dir))
        if not isinstance(cfg, SmolVLAConfig):
            raise TypeError(f"Expected SmolVLAConfig, got {type(cfg).__name__}")
        cfg.device = device
        cfg.vlm_model_name = pinned_backbone_path(spec)
        weights, revision = str(checkpoint_dir), None
    cfg.input_features = dict(input_features)
    cfg.output_features = dict(output_features)
    policy = SmolVLAPolicy.from_pretrained(weights, config=cfg, revision=revision)
    norm_features = {**cfg.input_features, **cfg.output_features}
    preprocessor, postprocessor = make_pre_post_processors(
        cfg,
        pretrained_path=weights,
        pretrained_revision=revision,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "tokenizer_processor": {"tokenizer_name": cfg.vlm_model_name},
            "rename_observations_processor": {"rename_map": dict(rename_map)},
            "normalizer_processor": {"stats": stats, "features": norm_features,
                                     "norm_map": cfg.normalization_mapping},
        },
        postprocessor_overrides={
            "device_processor": {"device": "cpu"},
            "unnormalizer_processor": {"stats": stats, "features": dict(cfg.output_features),
                                       "norm_map": cfg.normalization_mapping},
        },
    )
    return LoadedPolicy(policy, preprocessor, postprocessor, cfg, cfg.vlm_model_name)

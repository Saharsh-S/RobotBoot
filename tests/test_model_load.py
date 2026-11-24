"""Spec 01: checkpoint pinning and model load/inference shape test.

The model test downloads/loads ~3 GB and takes minutes. Skip it with
ROBOTBOOT_SKIP_MODEL_TESTS=1 (e.g. on CI).
"""

from __future__ import annotations

import os
import re

import pytest
import torch

from robotboot.model import CheckpointSpec

SKIP_MODEL = os.environ.get("ROBOTBOOT_SKIP_MODEL_TESTS") == "1"
SHA = re.compile(r"^[0-9a-f]{40}$")


def test_checkpoint_yaml_pins_full_commit_hashes() -> None:
    spec = CheckpointSpec.from_yaml()
    assert spec.policy_repo_id == "lerobot/smolvla_base"
    assert SHA.match(spec.policy_revision), spec.policy_revision
    assert SHA.match(spec.backbone_revision), spec.backbone_revision


@pytest.mark.skipif(SKIP_MODEL, reason="ROBOTBOOT_SKIP_MODEL_TESTS=1")
def test_model_loads_and_output_shape_matches_config() -> None:
    from scripts.verify_model import synthetic_observation  # reuse the documented input builder

    from robotboot.model import load_policy, stats_coverage

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    spec = CheckpointSpec.from_yaml()
    loaded = load_policy(spec, device=device)

    # Backbone came from the pinned snapshot, not the Hub's latest revision.
    assert spec.backbone_revision in loaded.backbone_path

    torch.manual_seed(0)
    batch = loaded.preprocessor(synthetic_observation(loaded, seed=0))
    actions = loaded.postprocessor(loaded.policy.predict_action_chunk(batch))

    cfg = loaded.config
    assert tuple(actions.shape) == (1, cfg.chunk_size, cfg.output_features["action"].shape[0])
    assert torch.isfinite(actions).all()

    # Documented finding (docs/model_io.md#normalization): the pinned checkpoint's saved
    # processors hold no stats for observation.state or action. If this starts failing, the
    # checkpoint or LeRobot changed and the normalization notes must be revisited.
    coverage = stats_coverage(loaded)
    assert coverage, "no (un)normalizer steps found"
    assert not any(any(c.values()) for c in coverage.values()), coverage

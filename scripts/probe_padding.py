"""Spec 04 step 6: measure how SmolVLA pads/masks state and action on real LIBERO-Object frames.

No training: one loss forward pass (no backward) and one inference call, then report shapes.
Output: docs/padding_probe.json. Run after `source scripts/env.sh`:
  python scripts/probe_padding.py
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from robotboot.data.ingest import DatasetSpec
from robotboot.data.splits import load_splits
from robotboot.model import CheckpointSpec, load_config
from robotboot.repro import set_seed

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    set_seed(0)
    ck, ds_spec = CheckpointSpec.from_yaml(), DatasetSpec.from_yaml()
    import yaml

    rename = yaml.safe_load((ROOT / "configs" / "dataset.yaml").read_text())["rename_map"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cfg = load_config(ck, device)
    ckpt_inputs = {k: list(v.shape) for k, v in cfg.input_features.items()}
    ckpt_outputs = {k: list(v.shape) for k, v in cfg.output_features.items()}

    # What make_policy does with ds_meta (lerobot/policies/factory.py:338-341): output features are
    # replaced from the dataset; input features are kept when the checkpoint already defines them.
    cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(ds_spec.action_dim,))}
    policy = SmolVLAPolicy.from_pretrained(ck.policy_repo_id, config=cfg, revision=ck.policy_revision)
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=ck.policy_repo_id, pretrained_revision=ck.policy_revision,
        preprocessor_overrides={"device_processor": {"device": device},
                                "tokenizer_processor": {"tokenizer_name": cfg.vlm_model_name},
                                "rename_observations_processor": {"rename_map": rename}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )

    train_ep = load_splits().train[0]  # a TRAIN episode: this probe never touches test data
    fps = 10.0
    ds = LeRobotDataset(ds_spec.repo_id, revision=ds_spec.revision, episodes=[train_ep],
                        delta_timestamps={"action": [i / fps for i in range(cfg.chunk_size)]})
    frames = [ds[i] for i in (0, len(ds) - 5)]  # the second one runs past the episode end
    batch = {k: torch.stack([f[k] for f in frames]) for k in frames[0] if isinstance(frames[0][k], torch.Tensor)}
    batch["task"] = [f["task"] for f in frames]
    raw_shapes = {k: list(v.shape) for k, v in batch.items() if isinstance(v, torch.Tensor)}
    b = pre(batch)
    pre_shapes = {k: list(v.shape) for k, v in b.items() if isinstance(v, torch.Tensor)}

    m = policy.model
    state_in = policy.prepare_state(b)
    act_in = policy.prepare_action(b)
    policy.train()
    with torch.no_grad():
        loss, info = policy.forward(b)
    policy.eval()
    with torch.no_grad():
        noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=torch.Generator().manual_seed(0)).to(device)
        one = {k: (v[:1] if isinstance(v, (torch.Tensor, list)) else v) for k, v in b.items()}
        images, img_masks = policy.prepare_images(one)
        full = m.sample_actions(images, img_masks, one["observation.language.tokens"],
                                one["observation.language.attention_mask"], policy.prepare_state(one), noise=noise)
        chunk = policy.predict_action_chunk(one, noise=noise)
    out = {
        "label": "measured",
        "train_episode_used": train_ep,
        "checkpoint_input_features": ckpt_inputs,
        "checkpoint_output_features": ckpt_outputs,
        "output_features_after_dataset_override": {"action": [ds_spec.action_dim]},
        "input_features_kept_from_checkpoint": {k: list(v.shape) for k, v in cfg.input_features.items()},
        "raw_batch_shapes": raw_shapes,
        "preprocessed_shapes": pre_shapes,
        "state_after_prepare_state": list(state_in.shape),
        "state_pad_columns_all_zero": bool((state_in[:, ds_spec.state_dim:] == 0).all()),
        "action_after_prepare_action": list(act_in.shape),
        "action_pad_columns_all_zero": bool((act_in[:, :, ds_spec.action_dim:] == 0).all()),
        "action_is_pad_true_count_per_sample": b["action_is_pad"].sum(1).tolist(),
        "loss_forward": {k: float(v) for k, v in info.items()},
        "loss": float(loss),
        "sample_actions_full_shape": list(full.shape),
        "sample_actions_padded_dims_abs_mean": float(full[:, :, ds_spec.action_dim:].abs().mean()),
        "sample_actions_real_dims_abs_mean": float(full[:, :, : ds_spec.action_dim].abs().mean()),
        "sample_actions_abs_mean_per_dim_0_to_9": [round(float(x), 4) for x in full[0, :, :10].abs().mean(0)],
        "predict_action_chunk_shape": list(chunk.shape),
        "note": "pretrained weights, no fine-tuning, no dataset normalization stats: values are not meaningful, shapes are",
    }
    p = ROOT / "docs" / "padding_probe.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

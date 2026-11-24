# How SmolVLA pads and masks state and action (lerobot 0.7.0)

Paths are relative to `.venv/lib/python3.12/site-packages/lerobot/`.

**Read from source** (the code citations below), **measured** by `python scripts/probe_padding.py`
→ `docs/padding_probe.json`. The probe used two real frames from training episode 807 (LIBERO-Object):
- frame 0;
- a frame 5 steps before the episode end.

It ran with the pinned checkpoint (no fine-tuning, no dataset normalization stats). So the values in
the probe are meaningless, but the shapes are real.

## 1. The fixed-size core
- **Fixed sizes:** SmolVLA's projections are fixed at 32 columns (`max_state_dim = max_action_dim = 32`, checkpoint config).
  - `state_proj = Linear(32, VLM width)`: `policies/smolvla/modeling_smolvla.py:561-563`
  - `action_in_proj = Linear(32, expert width)` and `action_out_proj = Linear(expert width, 32)`: `:564-565`
- **Same for every robot:** any robot's state/action must become 32 numbers before these layers. This is why one
  checkpoint can load for robots with different dimension counts.

## 2. Padding

| Step | Code | Behaviour | Measured on LIBERO (8-D state, 7-D action) |
|---|---|---|---|
| State | `prepare_state` (`modeling_smolvla.py:462-466`) → `pad_vector(state, 32)` (`policies/common/vla_utils.py:116-128`) | Takes the last timestep, appends zeros on the right | `(2, 8)` → `(2, 32)`, columns 8–31 all zero |
| Action (training target) | `prepare_action` (`:468-471`) → `pad_vector(action, 32)` | Appends zeros on the right | `(2, 50, 7)` → `(2, 50, 32)`, columns 7–31 all zero |
| Too wide | `pad_vector(..., truncate=False)` | A vector **wider** than 32 is returned unchanged (not truncated), so the 32-input layers would get the wrong shape | Tested: `pad_vector(ones(2, 40), 32)` stays `(2, 40)`; the checker returns FAIL for dims > 32 |

## 3. Masking in the loss (`forward`, `modeling_smolvla.py:293-345`)
```
losses = mse(u_t, v_t)                  # (B, 50, 32): flow-matching error for every column
losses = losses[:, :, :action_dim]      # (B, 50, 7)  ← padded columns 7..31 dropped (:325)
losses *= ~action_is_pad                # steps past the episode end zeroed (:328-330)
losses = losses[:, :, :max_action_dim]  # no-op after the first slice (:334)
```

**Padded action columns** never contribute to the loss. The measured loss chain on real frames:
- after forward: 0.767 (mean over 7 columns, all steps);
- after the in-episode mask: 0.455;
- final loss 0.826.

The final `loss` uses a different mean than the logged intermediates, and that's fine: only its
gradient matters.

**Past-the-end steps:** `action_is_pad` comes from LeRobot's dataset when a 50-step chunk runs past
the episode end. For the frame 5 steps before the end, **45 of 50** steps were flagged and masked
(measured).

**State padding** has no mask. The zeros simply enter `state_proj`. The pretrained `state_proj`
weights for columns 6–31 were trained only on zeros, so those columns have no meaningful weights
for real values until fine-tuning sets them.

## 4. At inference
- **Denoising:** `sample_actions` starts from noise of shape `(B, 50, 32)` and runs 10 Euler steps
  over all 32 columns. `_get_action_chunk` then slices back to `action_dim` (`modeling_smolvla.py:222-226`).
- **Unused columns** are denoised but never trained. They don't affect the output directly, but they
  are fed back into `action_in_proj` at every denoising step.
- **Measured** with the pretrained weights, one LIBERO frame: mean |output| for columns 0–9 =
  `[0.55, 0.36, 0.57, 0.86, 0.26, 0.96, 0.010, 0.006, 0.008, 0.006]`.
  - The pretrained head was trained on 6-D SO-100 actions, so it outputs about 0 in column 6 and beyond.
  - **LIBERO's gripper is column 6**, a slot the pretrained model treats as padding. Zero-shot, the
    gripper command would be about 0, which is neither open (−1) nor close (+1).
  - The gripper must be learned entirely by fine-tuning.

## 5. Features: what LeRobot keeps from the checkpoint
In `make_policy(cfg, ds_meta=...)` (`policies/factory.py:338-341`):
- **`output_features`** is **replaced** from the dataset: action `(7,)`.
- **`input_features`** is **kept** when the checkpoint already defines it: state `(6,)`, `camera1..3`.

Measured in the probe: after the dataset override, the config still declared state `(6,)` while the
data delivered `(8,)`. Nothing raised, because padding hides it. But a saved fine-tuned config would
then misdescribe the robot (state 6, three cameras).

## 6. Adapter (implemented only where the behaviour is fully understood)

| Piece | Status | Where |
|---|---|---|
| Camera key renaming `image → camera1`, `image2 → camera2` | Use LeRobot's own `rename_observations_processor` with `configs/dataset.yaml: rename_map`; verified on real frames (probe shapes show `camera1`, `camera2`) | `scripts/probe_padding.py` |
| True feature shapes for the policy config | `smolvla_features(robot, rename_map)` returns state `(8,)`, cameras `(3, 256, 256)` for `camera1/2`, action `(7,)`; refuses dims > 32 and unmapped cameras | `robotboot/embodiment/adapter.py`, used in Spec 06 |
| Dimension padding | **Not reimplemented**: SmolVLA does it internally (section 2) | n/a |
| Normalization | **Not here**: train-split stats in Spec 05/06 (PROJECT_STATUS open issue 3) | n/a |
| Action-semantics mapping (delta-eef ↔ joint positions) | **Not possible by adapter**: needs inverse kinematics of a different robot, and the pretrained head's columns mean SO-100 joints. Fine-tuning is the mapping | n/a |

## 7. What padding does *not* do
Padding aligns **shapes**, not **meaning**. After padding:
- column 0 of a LIBERO action ("move the hand along x") goes through the same weights that, in
  pretraining, produced "SO-100 shoulder_pan position";
- nothing in the model knows these differ.

That's why the compatibility checker reports `M7 FAIL` for zero-shot use and why Specs 06–07
measure how many demos fine-tuning needs to learn the new meaning.

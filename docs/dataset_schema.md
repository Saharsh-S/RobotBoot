# Dataset schema and compatibility verdict — `lerobot/libero` (LIBERO-Object subset)

Dataset: `lerobot/libero@a1aaacb7` (`configs/dataset.yaml`), episodes 807–1260 (454 episodes,
66,984 frames, 10 tasks). Evidence: `reports/dataset_inspection.json` (produced by
`scripts/inspect_dataset.py`), figures in `reports/figures/dataset/`, LeRobot source under
`.venv/lib/python3.12/site-packages/lerobot/`. Model contract: `docs/model_io.md`.

Provenance tags: **[meta]** = dataset `meta/info.json`; **[measured]** = computed from the data;
**[sim-src]** = LeRobot's LIBERO simulator code; **[inferred]** = consistent with evidence but not
documented by the dataset; **[unknown]**.

## What one frame contains

| Key | dtype / shape | Meaning | Source |
|---|---|---|---|
| `observation.images.image` | video, 256×256×3, AV1 | third-person "agentview" camera | [meta]; name mapping `agentview_image → image` [sim-src `libero.py:192-196`] |
| `observation.images.image2` | video, 256×256×3, AV1 | wrist ("eye in hand") camera | [meta]; `robot0_eye_in_hand_image → image2` [sim-src] |
| `observation.state` | float32 [8] | `[eef_x, eef_y, eef_z, axis_angle_x, axis_angle_y, axis_angle_z, finger_left, finger_right]` | metadata name is just `"state"` [meta]. Layout from sim `agent_pos` = eef pos + quat→axis-angle + gripper qpos (`libero.py:54-56`) [sim-src]; ranges match: pos ±0.3, dim3 ≈ π (gripper pointing down), dims 6/7 mirror ±0.04 [measured] → **[inferred]** |
| `action` | float32 [7] | `[Δx, Δy, Δz, Δrx, Δry, Δrz, gripper]` | metadata name `"actions"` only [meta]. See semantics below |
| `timestamp` | float32 | seconds from episode start | [meta]; starts at 0, steps 0.1 s ± 1.5 µs [measured] |
| `frame_index`, `episode_index`, `index`, `task_index` | int64 | bookkeeping | [meta] |
| `task` (from `task_index`) | str | e.g. "pick up the ketchup and place it in the basket" | `meta/tasks.parquet`; 11–13 SmolVLA tokens [measured] |

One episode = 114–254 frames (median 146, i.e. ~14.6 s at the labeled 10 fps) of one task [measured].

## Action semantics (step 9)

| Question | Answer | Evidence |
|---|---|---|
| Absolute or delta? | **Delta (relative) end-effector commands** for dims 0–5 | corr(action[i], Δstate[i]) = 0.93 / 0.99 / 0.97 vs corr(action[i], state[i]) = −0.31 / 0.19 / −0.02 for i = 0..2 [measured, 454 eps]; overlay `reports/figures/dataset/ep*_action_vs_dstate.png`; LeRobot env default `control_mode="relative"` (`envs/configs.py`) |
| Units | dims 0–5 are **normalized controller commands** in about [−0.94, 0.94], not metres. One unit moved the eef by ≈ 0.010–0.013 state units (metres, [inferred]) per frame | slope of Δstate on action [measured]; exact controller scaling **[unknown]** (robosuite controller config not in the dataset) |
| Gripper | index **6**, binary **+1 = close, −1 = open** | only values {−1, +1} [measured]; finger opening shrinks 2.1 mm over the next 5 frames after +1, grows 2.0 mm after −1 [measured] |
| Rotation dims 3–5 | small deltas, |a| ≤ 0.35 | [measured] |
| Constant / dead dims | none (state dims have ≥ 63,939 unique values; action 275–701 except gripper) | [measured] |

## Timing

| Check | Result |
|---|---|
| Table timestamps strictly increasing, no duplicates | yes, all 454 episodes [measured] |
| Interval vs 1/fps (0.1 s) | max error 1.5 µs (float32 rounding) [measured] |
| Decoded video frame time vs table time | max 7.6e-7 s over 5,378 sampled frames per camera, **0** beyond LeRobot's 1e-4 s tolerance [measured]. Sampling: 10 random + first + last frame per episode; frame chosen exactly as LeRobot's loader does (`round(t·fps)`) |
| Video span vs table span per episode | identical for all episodes [measured] |
| **Resolved in Spec 04:** labeled fps 10 vs simulator control 20 Hz | LeRobot's sim steps at 20 Hz (`envs/configs.py`, "must match robosuite's control_freq") while `info.json` says 10 fps. The longest demo is 254 frames and LeRobot's code says "longest training demo has 254 steps" (`libero.py:136`), so **one dataset frame = one sim step**. Spec 04 confirmed it: the data is OpenVLA's no-op-removed replay (500 → 454 LIBERO-Object demos, arXiv 2406.09246; 0 no-op frames measured) and openpi's converter writes `fps=10`. Execute one action per 20 Hz sim step (`reports/compat_libero_panda.md` R9) |

## Mapping onto SmolVLA (`docs/model_io.md`)

| Dataset key | Model input | Action needed | Verdict |
|---|---|---|---|
| `observation.images.image` | `observation.images.camera1` | rename (`configs/dataset.yaml: rename_map`) | NEEDS_MAPPING |
| `observation.images.image2` | `observation.images.camera2` | rename | NEEDS_MAPPING |
| — | `observation.images.camera3` | none: missing cameras are skipped (`empty_cameras: 0`, `modeling_smolvla.py:424-432`) | OK |
| image 256×256 | resized with padding to 512×512 | automatic (upsample, no padding for square input) | OK |
| `observation.state` [8] | `observation.state`, padded to 32 | the checkpoint declares state dim **6**; padding to 32 makes shapes fit. *Correction (Spec 04):* `make_policy` replaces only the OUTPUT features from the dataset and keeps the checkpoint's input features (`policies/factory.py:338-341`), so the true state shape must be declared explicitly (`robotboot/embodiment/adapter.py`, `docs/padding.md`) | NEEDS_MAPPING (shape), **semantic mismatch**: pretrained on SO-100 joint angles, here eef pose |
| `action` [7] | model output 32 → keep first 7 | same as state | NEEDS_MAPPING (shape), **semantic mismatch**: pretrained on absolute joint targets, here delta eef + binary gripper |
| `task` | tokenized, max 48 | none (max 13 tokens) | OK |
| normalization | MEAN_STD state/action | checkpoint ships no usable stats (`docs/model_io.md#normalization`); `meta/stats.json` covers all 1,693 episodes incl. future test → **compute from train split only** (Spec 05/06) | NEEDS_MAPPING |

**Verdict: compatible after mapping.** Shapes can be made to fit (camera renames + padding).
The action/state *meaning* differs from pretraining (new embodiment and new action space). That is
the onboarding problem this project studies, not a blocker.

## Still open
1. ~~fps label (10) vs sim control rate (20 Hz)~~ resolved in Spec 04 (above).
2. Image orientation: the sim flips images (`libero.py:58`, `flip_images=True`); the dataset frames look
   upright (`reports/figures/dataset/ep807_frames.png`). Whether sim observations and dataset frames
   have the *same* orientation can only be checked by running the sim (Linux/Kaggle, Spec 05).
3. Exact controller scaling of action units (needs robosuite controller config).

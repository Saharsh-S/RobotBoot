# Training recipe (v2)

Written before the full run (Spec 06 step 1). Spec 07 reuses it unchanged except for the list of
training episodes. Changing any value below means a new recipe version (`RECIPE_VERSION` in
`robotboot/train/run.py`).

**Version history.** v1 (bf16 weights, no AMP) was never run in full: the Kaggle timing test measured
9.2 s/step on a T4, i.e. ≈ 15 h for 6,000 steps. v2 changes **precision only** (row "Precision"),
decided on speed alone before any full run or any test-set number existed. Every other value is unchanged.

Provenance labels: **documented** = read in the installed LeRobot 0.7.0 source (file cited),
**chosen** = our decision (reason given), **measured** = from a run, **unverified** = not yet known.

## Entry point
LeRobot's own training loop, `lerobot.scripts.lerobot_train.train` (the `lerobot-train` CLI),
launched by `robotboot/train/run.py` (`python scripts/train.py ...`). We do not reimplement the loop,
loss, optimizer, scheduler or checkpointing. Four seams are swapped for the duration of a run:

| Seam | LeRobot 0.7.0 default | Ours | Why |
|---|---|---|---|
| `make_train_eval_datasets` (`datasets/factory.py:226`) | all episodes; validation = last `ceil(eval_split × n)` episodes per task | `splits.json` train (or a subset of it) / `splits.json` val | frozen split (Spec 03); LeRobot's own split would mix val/test into training |
| normalization stats | `dataset.meta.stats` = the dataset's `meta/stats.json` (all 1,693 episodes) | `results/stats/train_stats.json` (TRAIN split only) | the default includes test episodes |
| `make_policy` input features (`policies/factory.py:338-341`) | keeps the checkpoint's (state (6,), camera1..3) | adapter: state (8,), camera1/camera2 (3,256,256) | Spec 04; the saved config must describe the real robot |
| tokenizer in the preprocessor | name saved in the processor (`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`, unpinned) | pinned local backbone snapshot | Spec 01 pinning |

`--dataset.eval_split=0.1` is passed only because LeRobot's config check requires `eval_split > 0`
when `eval_steps > 0` (`configs/train.py` validate). The value is unused: our seam supplies the val split.

## Hyperparameters

| Item | Value | Provenance |
|---|---|---|
| Starting weights | `lerobot/smolvla_base` @ `5e8d12a6`, backbone @ `4cde9d20` | `configs/checkpoint.yaml` |
| Trainable modules | action expert + state/action/time projections; vision encoder and VLM text layers frozen (`freeze_vision_encoder=True`, `train_expert_only=True`, `train_state_proj=True`) | documented, `policies/smolvla/configuration_smolvla.py:69-71` |
| Trainable / total params | 99,880,992 / 450,046,176 (22.2 %) | measured (training log, smoke run) |
| Optimizer | AdamW, lr 1e-4, betas (0.9, 0.95), eps 1e-8, weight decay 1e-10 | documented, SmolVLA preset, `configuration_smolvla.py:74-77` |
| Gradient clipping | max norm 10 | documented, `configuration_smolvla.py:78` |
| Scheduler | cosine decay with linear warmup: warmup 1,000, decay 30,000 steps, final lr 2.5e-6; LeRobot auto-scales both by `steps / 30,000` when `steps < 30,000` | documented, `configuration_smolvla.py:81-83`, `optim/schedulers.py:146-161` |
| Effective warmup / decay at 6,000 steps | 200 / 6,000 steps | derived from the line above |
| Batch size | 32, no gradient accumulation | chosen: fits a 16 GB Kaggle GPU per the memory estimate below (unverified until the Kaggle smoke test) |
| Steps | 6,000 (≈ 3.5 epochs of 55,104 train frames: 6,000 × 32 / 55,104) | chosen: several passes over a small dataset without a very long run; reduced automatically if the Kaggle smoke test projects > 4 h (`kaggle/finetune.sh`) |
| Seed | 1000 (LeRobot's default) | chosen |
| Precision | v2: cast the whole policy to float32 after loading (`--policy-dtype float32`) and train with fp16 autocast + loss scaling (`--accelerator.mixed_precision=fp16`, accelerate's GradScaler). Off-CUDA (Mac smoke) no AMP. SmolVLA itself loads in bfloat16 (`smolvlm_with_expert.py:94`); a T4 (compute 7.5) has no bf16 tensor cores | measured: see the precision table below; chosen: fastest variant with matching losses |
| Images | dataset 256×256 RGB → SmolVLA resize-with-pad to 512×512; no augmentation | documented (Spec 01 `docs/model_io.md`); augmentation chosen off |
| Cameras | `observation.images.image` → `camera1`, `observation.images.image2` → `camera2` | `configs/dataset.yaml` rename_map |
| Action chunk | 50 steps (`chunk_size`), loss on the 7 real action dims, steps past episode end masked | documented (Spec 04 `docs/padding.md`) |
| Validation loss | every 500 steps on ALL frames of the 30 val episodes | chosen |
| Checkpoints | every 1,000 steps + last; best = lowest val loss among saved steps (`best_val_step`) | chosen; selection never looks at test |
| Data loading | 4 workers (Kaggle), 0 (Mac smoke) | chosen |
| Logging | train loss every 50 steps; `<run>_robotboot/losses.jsonl` | chosen |

**Memory (measured, Kaggle T4 16 GB, batch 32):** 8.9 GB peak with v2, 7.7 GB with v1 (LeRobot `mem_gb`).
Mac smoke run, batch 2: peak process footprint 3.7 GB (measured).

**Precision variants (measured, Kaggle T4, batch 32, 30 steps each, same seed, 2026-12-03):**

| Weights | AMP | s/step (step 30) | train loss @30 | val loss @30 (64 samples) | peak GB |
|---|---|---|---|---|---|
| bf16 (v1) | none | 9.20 | 0.998 | 1.094 | 7.7 |
| **float32 (v2)** | **fp16** | **2.01** | 0.977 | 1.052 | 8.9 |
| float32 | none | 6.44 | 0.972 | 1.059 | 10.3 |
| bf16 | fp16 | crash: GradScaler cannot unscale bf16 grads (`_amp_foreach_non_finite_check_and_unscale_cuda`) | – | – | – |

**Checkpoints and evaluation dtype.** v2 checkpoints store float32 weights (1.8 GB `model.safetensors`).
The evaluation and rollout loaders build SmolVLA in its native bfloat16 and copy the weights in, so the
model is evaluated in the same dtype as the pretrained baseline. Rounding the trained weights to bf16
changed one expert weight matrix by at most 2.4e-4 (measured on a Mac smoke checkpoint).

## Evaluation
Exactly the Spec 05 harness: `python scripts/eval.py --checkpoint <dir> --split test --out results/<run>`
(EvalConfig frozen, metrics v1, device MPS, seed 0). Checkpoints are chosen on validation loss only.

## Measured cost so far
| Where | Batch | Seconds / step | Source |
|---|---|---|---|
| M1 Mac, MPS | 2 | ≈ 1.7 (steady state) | measured, smoke run 2026-12-02 |
| Kaggle T4, v1 (bf16) | 32 | 9.2 | measured, check kernel 2026-12-03 |
| Kaggle T4, v2 (fp32 + fp16 AMP) | 32 | 2.0 (6,000 steps ≈ 3.4 h) | measured, check kernel 2026-12-03 |

At Mac speed a batch-32 run is not feasible (estimated ≈ 16× the per-step work), which is why
training runs on Kaggle (PROJECT_STATUS decision 5).

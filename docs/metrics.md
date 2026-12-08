# Evaluation metrics — `metrics_version: 1`

Code:
- `robotboot/eval/metrics.py` (pure functions, tested in `tests/test_metrics.py`);
- `robotboot/eval/offline.py` (the harness);
- `scripts/eval.py` (one command).

Rollouts: `scripts/rollout_libero.py`.

**Any change to a definition below bumps `metrics_version`.** Results with different versions are
never compared.

## Offline (open-loop) evaluation

**What it measures:** imitation fidelity. At each evaluation point the policy sees the **recorded**
observation and predicts a chunk, which is compared with the **recorded** future actions. The robot
never acts, so compounding error is invisible. **This is not task success.**

| Setting | Value (frozen) | Why |
|---|---|---|
| Horizon H | 50 | SmolVLA's `chunk_size`: the whole predicted chunk is scored |
| Stride s | 10 | Evaluation points are frames 0, 10, 20, … of every episode. 764 points on the 50 test episodes, about 11 min on the M1 [measured] |
| Truncation | `mask_past_episode_end` | Near the end of an episode, chunk positions past the last frame have no ground truth. LeRobot marks them `action_is_pad = True`, and they are excluded from every metric. `valid_entries_per_position` reports how many remain at each k |
| Batch size | 4 | Batching changes predictions slightly through floating-point differences: max 0.007 raw between batch 1 and 4/8 on 31 chunks [measured, Spec 05]. So batch size is fixed too |
| Sampling noise | `chunk_noise(seed, episode, frame)`: a Gaussian `[H, 32]` from a generator seeded by `SeedSequence([seed, episode, frame])` | Flow matching starts from noise. Seeding per point makes results independent of batching order and reproducible |
| Seed | 0 for reported numbers; noise floor uses seeds 0–4 | See "Noise floor" |
| Processing | `robotboot.model.load_policy_for_robot`: LeRobot pre/post-processors, camera rename `image→camera1`, `image2→camera2`, true features state (8,) / action (7,) | Identical for every checkpoint (Specs 05–07) |
| Normalization | MEAN_STD with **train-split** stats (`results/stats/train_stats.json`, tied to `splits.json` by SHA-256) | The checkpoint ships no state/action stats; `meta/stats.json` includes test episodes |
| Split | `test` (50 episodes, 5 per task) or `val`. The harness **refuses** any episode outside the named split and asserts no overlap with train | project rule 10 |

### Spaces
- **raw**: the dataset's action units. Dims 0–5 are normalized controller commands in [−1, 1];
  dim 6 is the gripper, ±1. Predictions are unnormalized by the postprocessor before scoring.
- **normalized**: `(x − μ_train) / (σ_train + 1e-8)` per dimension, applied to **both** prediction and
  ground truth. This makes dimensions comparable: rotation deltas have σ ≈ 0.02–0.05 while
  translations have σ ≈ 0.27–0.45.

Predictions and ground truth are always compared in the same space.

### Definitions
Notation:
- error e[i, k, d] = â[i, k, d] − a[i, k, d], for evaluation point i, chunk position k = 1..H, action dim d;
- valid entries only.

| Metric | Formula | Averaging order |
|---|---|---|
| MAE | mean \|e\| | **Primary: episode-weighted.** Mean over all valid (i, k, d) of one episode, then the mean over episodes (each episode counts equally). Also reported: `overall_pooled`, the mean over all valid entries |
| MSE | mean e² | same as MAE |
| Per-dim MAE/MSE | per episode: mean over valid (i, k) for dim d; then mean (and std) over episodes | episode-weighted |
| Per-position MAE/MSE | for each k: mean over valid (i, d) across all episodes | pooled |
| Per-episode | the per-episode values above | distribution reported |
| Gripper sign agreement | fraction of valid (i, k) with sign(â_gripper) = sign(a_gripper), raw space; a prediction of exactly 0 counts as wrong | pooled |

### Noise floor
The first 3 episodes of the evaluated split are evaluated with seeds 0–4, and the spread (std and range)
of each metric is reported.

Seed 0 must reproduce the main run on those episodes **exactly**, and the script records whether it
does. Differences between two models that are smaller than this spread are not distinguishable.

### Reference (context only)
A constant predictor that always outputs the train-split mean action, scored on the same points.
It is not a policy. It tells you whether a model beats "do nothing informed".

## Rollouts (closed loop, LIBERO simulation)

`scripts/rollout_libero.py` runs on **Linux/Kaggle only**. It reuses LeRobot's `eval_policy_all`
unchanged.

| Setting | Value (`protocol_version: 1`) |
|---|---|
| Suite / tasks | `libero_object`, all 10 tasks |
| Episodes | 10 per task (100 total), `start_seed` 0, 5 parallel envs |
| Rendering | 256×256 (= training images; LeRobot's default is 360) |
| Control | 20 Hz, one predicted action per sim step; chunks of 50 run open-loop (`n_action_steps` 50) |
| Episode limit | LeRobot's suite limit, 280 steps |
| Success | the LIBERO task predicate, as reported by the env (`is_success`) |
| Reported | `n_success/n_episodes`, LeRobot's 95 % Wilson interval, per-task successes |

**Label:** "LIBERO simulation success rate". It is never "robot success".

### Orientation check (part of every rollout run)
1. Take the first sim observation, exactly as the policy receives it.
2. Compare it with frame 0 of a **train** episode of the same task, as-is and rotated 180°.
3. Compute the Pearson correlation of grayscale pixels for both, and save a figure.

The higher correlation tells which orientation the sim matches.

## Comparing runs (added in Spec 06; does not change metrics v1)

Used by `robotboot/eval/compare.py` and `scripts/compare_runs.py` for every checkpoint comparison
in Specs 06–07. Both runs must be offline evaluations of the same split with the same EvalConfig.

| Item | Definition |
|---|---|
| Pairing | per test episode: Δ = run's episode-weighted normalized MAE − base's, same episodes, points and seed |
| Interval | 95 % percentile bootstrap of mean Δ over episodes (10,000 resamples, seed 0) |
| Noise floor | std of normalized MAE across 5 sampling seeds, from the **base** run (Spec 05: 0.0055) |
| "Better" / "worse" | the interval excludes 0 **and** \|mean Δ\| > 2 × noise floor |
| Otherwise | "no detectable difference" |
| Regression check | any action dim or chunk position whose normalized MAE rises by more than 2 × noise floor |

Why both conditions: the bootstrap covers which test episodes we happened to get; the noise floor
covers the sampling noise of flow matching. A difference must survive both.

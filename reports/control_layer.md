# Execution layer: clamping, rate limiting, smoothing and ensembling (Spec 08B)

**Offline analysis.** All numbers are **[measured]** on saved TEST predictions (50 episodes) with
`scripts/control_analysis.py`, parameters in `configs/control_shim.yaml`, output
`results/control/metrics.json`. Commands are replayed open-loop against recorded observations.
Nothing here measures closed-loop behaviour.

## Setup

- **Stream.** For each test episode the policy's chunks (predicted every 10 frames in Spec 05/06)
  are executed as the rollout protocol does: the chunk at frame 0 runs for 50 steps, then the chunk
  at frame 50, and so on (7,412 steps per model). Reference = the recorded teleop actions at the same
  steps.
- **Shim** (`robotboot/control/shim.py`, pure functions, 11 tests):
  - `clamp` to the **documented** action bounds [−1, 1] (`libero_panda.yaml`). Panda joint
    limits are unknown (Spec 04), so the joint clamp is **disabled with a warning**. The commands
    are delta-eef anyway, not joint positions.
  - `rate_limit` on dims 0–5: max |a_t − a_{t−1}| = the 99.5th percentile of train-split
    actions = [0.171, 0.166, 0.244, 0.028, 0.043, 0.028]. The binary gripper is not rate-limited.
  - `ema_smooth` on dims 0–5, α ∈ {0.9, 0.7, 0.5, 0.3}.
  - `temporal_ensemble` (ACT-style, weights exp(−0.01 i), oldest first) over all chunks at
    10-step spacing, then clamp. This assumes inference every 10 steps (see `timing_budget.md`).
- **Metrics.** Tracking = MAE vs recorded actions (dims 0–5, normalized command units).
  Smoothness = mean |second difference| (dims 0–5). Lag = cross-correlation peak vs the raw stream
  (sub-step, median over episode-dims, × 50 ms). Boundary jump = mean |Δa| at chunk boundaries.

## Results

**Limit violations of the raw policy output** (any dim outside [−1, 1]):

| | steps with a violation | which dims |
|---|---|---|
| pretrained | 549 / 7,412 (7.4 %) | z only (1,030 of 32,060 valid chunk values) |
| fine-tuned | 4,708 / 7,412 (63.5 %) | gripper 20,375 of 32,060 valid chunk values; z 214; x/y 7; rotations 0 |

The fine-tuned model learned the ±1 gripper command and overshoots it slightly (median |pred| 1.02).
Clamping fixes that and lowers gripper error from 0.238 to 0.202, the only metric clamping moves
noticeably. The pretrained model's violations are all in z (down to −1.62); its gripper output is ≈ 0.07
throughout (Spec 05).

**Fine-tuned (step 2,000)**

| Variant | tracking MAE (0–5) | smoothness | lag | boundary jump | episodes worse than clamp+rate |
|---|---|---|---|---|---|
| raw | 0.0863 | 0.0436 | 0 ms | 0.108 | 37 / 50 |
| clamp | 0.0863 | 0.0435 | 0 ms | 0.108 | 37 / 50 |
| clamp + rate | 0.0860 | 0.0402 | 3 ms | 0.067 | n/a |
| + EMA α 0.9 | 0.0854 | 0.0345 | 6 ms | 0.060 | 8 / 50 |
| + EMA α 0.7 | 0.0843 | 0.0247 | 15 ms | 0.046 | 13 / 50 |
| + EMA α 0.5 | **0.0833** | 0.0166 | 35 ms | 0.032 | 14 / 50 |
| + EMA α 0.3 | 0.0842 | **0.0095** | 82 ms | 0.020 | **21 / 50** |
| temporal ensemble + clamp | **0.0673** | 0.0233 | 9 ms | n/a | 0 / 50 |
| recorded teleop actions | n/a | 0.0127 | n/a | n/a | n/a |

**Pretrained**: tracking 0.271–0.275 for every variant (it does not track the task: Spec 05).
Smoothness 0.021 raw → 0.0042 at α 0.3, lag 0 → 100 ms. The rate limiter cuts its chunk-boundary
jump from 0.270 to 0.096: the pretrained chunks disagree with each other at boundaries (figure below).

![tradeoff](figures/control/smoothness_lag_tracking.png)
![example](figures/control/example_trajectory.png)

## Findings

1. **Smoothness costs lag, roughly as theory says.** Each α step trades jerk for delay. α 0.3
   cuts the second difference 4.2× for the fine-tuned model (0.040 → 0.0095) and adds 82 ms of lag
   (1.65 steps). The tests confirm the EMA's lag on a sine matches (1−α)/α steps.
2. **Smoothing worsens tracking in many episodes.** Going from α 0.5 to α 0.3 raises mean
   tracking error (0.0833 → 0.0842), and at α 0.3 tracking is worse than without smoothing in
   **21 of 50** episodes. Lag costs most where the command changes fast (see the Δz ramps in the
   example). Mild smoothing (α 0.5–0.7) helped on average, because the raw fine-tuned output is
   3.4× jerkier than the human demonstrations (0.0436 vs 0.0127).
3. **The rate limit mostly acts at chunk boundaries**: it cut boundary jumps by 38 % (fine-tuned)
   and 65 % (pretrained) while leaving tracking almost unchanged.
4. **Temporal ensembling gave the best tracking (−22 % vs clamp + rate, better in 50/50 episodes)**
   with only 9 ms of lag. But it needs a new chunk every 10 steps (0.5 s), which the M1 cannot
   deliver (p95 0.888 s, `timing_budget.md`). It is a hardware question, not a free win.
5. Smoothing never fixes a wrong policy: the pretrained model stays at 0.27 tracking error whatever
   the shim does.

## What this does not show

- **No closed-loop result.** Commands were replayed against recorded observations. A smoothed or
  lagged command would change the next observation in reality, and that feedback is absent here.
- **No stability or safety claim.** The clamp enforces the command bounds the simulator accepts,
  not any safety envelope. Joint limits, workspace and collision checks are unknown or absent.
- **No hardware.** No bus latency, jitter, or actuator dynamics.
- **No effect on task success.** Whether any variant changes LIBERO success was not measured
  (it would need new rollouts, i.e. a new protocol version).

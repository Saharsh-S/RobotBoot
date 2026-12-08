# Outcome predictor: state-level forward dynamics and residual anomaly flags (Spec 08)

**Status:** component evaluation (an extension), not a research experiment and not a world-action model.
All numbers are **[measured]** on 2026-12-03 with `scripts/outcome_predictor.py` (Mac M1, CPU, 16 s),
source `results/outcome_predictor/metrics.json`. Corruptions are **synthetic**: this does not
measure real-world failure detection.

## 1. Setup

| Item | Value |
|---|---|
| Data | LIBERO-Object @ `a1aaacb7`, frozen split (`splits.json`): train 374 / val 30 / test 50 episodes |
| Transitions | (s_t, a_t) → Δs_t = s_{t+1} − s_t, t = 1 … n−2 per episode (never across episodes): train 54,356 / val 4,408 / test 7,312 |
| State s (8) | eef x, y, z (m), axis-angle (3, rad), two finger positions (m) |
| Action a (7) | delta eef (6, normalized) + binary gripper |
| Normalization | per-dim mean/std of the TRAIN transitions (inputs and target) |
| Why Δs | consecutive states differ by ~1e-3 m; a copy model would look perfect on s_{t+1} |
| History h | h=0: (s_t, a_t). h=1: also a_{t-1} and Δs_{t-1}. Chosen per model on VALIDATION MSE |
| (a − s) feature | not used: actions here are **deltas**, not absolute targets, so a − s has no meaning |
| Selection / thresholds | validation only; test used once |

Measured before modeling (train split): no axis-angle wrap-around (largest |Δ| = 0.055 rad), and
corr(a_t, Δs_{t+j}) for x/y peaks at j = 1 (0.943 / 0.996 vs 0.928 / 0.992 at j = 0). So
one step of history is motivated by the data. Rotation actions on dims 4–5 barely correlate linearly
with the axis-angle change (|corr| ≤ 0.06): the axis-angle frame is not the action frame.

**Models**

| Model | Definition |
|---|---|
| zero-change | Δs_hat = 0 |
| linear | Δs = A s + B a (+ C a_{t-1} + D Δs_{t-1}) + c, ordinary least squares (system identification) |
| MLP | 2 hidden layers × 256, ReLU, Adam lr 1e-3, batch 512, ≤60 epochs, early stop on val MSE (patience 8), seed 0. h=1: 75,784 params, best epoch 34 |

## 2. Prediction accuracy

Normalized MSE (units of train Δs variance; 1.0 ≈ predicting the mean):

| Variant | train | val | test |
|---|---|---|---|
| zero-change | 1.042 | 1.068 | 1.051 |
| linear h=0 | 0.257 | 0.262 | 0.249 |
| **linear h=1** (selected) | 0.063 | 0.061 | **0.059** |
| MLP h=0 | 0.084 | 0.127 | 0.121 |
| **MLP h=1** (selected) | 0.024 | 0.030 | **0.032** |

History matters more than nonlinearity: adding one step of history cuts linear error 4×. The MLP
halves the linear model's test MSE. Per-dim test MAE (raw units):

| Δ dim | zero-change | linear h=1 | MLP h=1 |
|---|---|---|---|
| x (m) | 2.28e-3 | 1.37e-4 | 1.37e-4 |
| y (m) | 4.37e-3 | **1.05e-4** | 1.55e-4 |
| z (m) | 4.15e-3 | 2.07e-4 | 2.19e-4 |
| aa_x (rad) | 2.35e-3 | 3.22e-4 | **2.36e-4** |
| aa_y (rad) | 5.90e-3 | **3.22e-4** | 3.52e-4 |
| aa_z (rad) | 6.48e-3 | **6.22e-4** | 6.75e-4 |
| finger_l (m) | 2.97e-4 | 1.92e-4 | **1.02e-4** |
| finger_r (m) | 2.68e-4 | 1.90e-4 | **1.09e-4** |

The MLP's advantage is almost all in the **gripper fingers**, the most nonlinear part (a binary
command produces a saturating finger motion). For position the two learned models tie, and linear
is slightly better on y and on two rotation dims. Both beat zero-change on every dim by roughly 10–40×,
except the fingers (1.4–2.9×), which mostly sit still.

![predicted vs actual](figures/outcome_predictor/pred_vs_actual.png)
![per-dim accuracy](figures/outcome_predictor/accuracy_per_dim.png)

## 3. Anomaly detection on synthetic corruptions

**Score.** Per step: RMS over dims of (Δs − Δs_hat) / σ, with σ = the model's per-dim TRAIN residual
std. Per episode: the largest 5-step moving average.

**Corruption set.** Every TEST episode is copied once per (kind, magnitude), seed 0. VALIDATION
episodes get the same with seed 1 (used only to set thresholds). Labels are exact
(`robotboot/dynamics/anomalies.py`): transition t is anomalous iff s_t, s_{t+1} or a_t was
altered, or frames were removed between t and t+1.

| Kind | Magnitudes | What it simulates |
|---|---|---|
| action_noise | σ = 0.5 / 1 / 2 × train action std, dims 0–5, 20 frames | logged action ≠ executed action |
| frozen_state | one random state dim held for 5 / 20 frames | stuck sensor / joint |
| offset_step | one random state dim + 0.05 / 0.2 / 1 × state std, from frame k to the end | calibration jump |
| timestamp_shift | actions shifted by 1 / 3 / 5 frames for 20 frames | stream misalignment |
| dropped_frames | 1 / 3 / 5 frames removed | logging drop |

**Step-level AUROC on TEST** (0.5 = chance; episode-level in brackets: 50 corrupted vs 50 clean copies):

| Corruption | mag | zero-change | linear h=1 | MLP h=1 |
|---|---|---|---|---|
| action_noise | 0.5 | 0.53 [0.50] | **0.99** [1.00] | 0.98 [0.93] |
| action_noise | 2.0 | 0.52 [0.50] | 1.00 [1.00] | 1.00 [1.00] |
| frozen_state | 5 | 0.51 [0.53] | 0.68 [0.72] | **0.75** [0.73] |
| frozen_state | 20 | 0.47 [0.60] | 0.70 [0.85] | **0.78** [0.84] |
| offset_step | 0.05 | 0.49 [0.50] | 0.56 [0.62] | 0.59 [0.61] |
| offset_step | 1.0 | 0.44 [0.78] | 0.55 [0.94] | **0.66 [0.99]** |
| timestamp_shift | 1 | 0.51 [0.50] | 0.67 [0.51] | **0.73** [0.53] |
| timestamp_shift | 5 | 0.56 [0.50] | 0.86 [0.78] | **0.94 [0.93]** |
| dropped_frames | 1 | 0.94 [0.51] | 1.00 [0.94] | 1.00 [0.93] |
| dropped_frames | 5 | 1.00 [0.68] | 1.00 [1.00] | 1.00 [1.00] |
| **pooled (all 14 conditions)** | | 0.50 | 0.67 | **0.71** |

(Every magnitude is in `metrics.json` → `detection.<model>.per_condition`.)

![AUROC vs magnitude](figures/outcome_predictor/auroc_vs_magnitude.png)
![ROC per kind](figures/outcome_predictor/roc_per_kind.png)

**Thresholds chosen on validation, applied to test.** Two operating points:

| Model | max-F1 threshold: clean-test false alarms | pooled P / R | 1%-false-alarm threshold: clean-test false alarms | pooled P / R |
|---|---|---|---|---|
| zero-change | 52.2% | 0.18 / 0.51 | 0.78% | 0.33 / 0.02 |
| linear h=1 | 17.7% | 0.35 / 0.43 | 1.09% | 0.72 / 0.18 |
| MLP h=1 | 17.5% | 0.38 / 0.48 | 1.01% | **0.75 / 0.18** |

The max-F1 threshold flags one clean step in six, which is unusable as a monitor. At the 1% point
(the 99th percentile of clean validation scores), recall per kind for the MLP is: action noise
0.72, dropped frames 1.00, frozen state 0.23, timestamp shift 0.16, offset step 0.03. The linear
model is better on action noise (0.86) and worse on shifts (0.05).

## 4. Where it fails

- **Small offsets and persistent offsets.** A constant offset changes s, not Δs. The residual spikes
  once at the step, and the rest of the labeled tail looks normal. Step AUROC stays 0.55–0.66 even at
  1 σ. The episode-level score catches it (0.99 at 1 σ for the MLP) because the single spike is large.
  At 0.05 σ (3 mm in x) nothing catches it.
- **Frozen gripper fingers.** Fingers are still most of the time, so freezing them often changes
  nothing. Step AUROC for frozen finger_l: linear 0.34 / MLP 0.37 (5 frames), i.e. no better than chance.
  Position dims are found (y: 0.85–0.95).
- **1-frame misalignment** is near the noise level: AUROC 0.67–0.73 at the step level, ~0.5 per episode.
- **Zero-change sees only jumps.** It ignores actions, so it cannot detect action corruptions at
  all (0.51–0.56). It catches dropped frames because skipping frames multiplies the motion.
- **Precision depends on the base rate.** Dropped frames have one positive transition per copy, so
  precision is 0.04 at the max-F1 threshold even with AUROC 1.00.

## 5. Honest comparison to a real world-action model

| | Real WAM | This predictor |
|---|---|---|
| Predicts | future video or latent visual state, often several steps | next 8-D proprioceptive Δs, one step |
| Inputs | images, language, actions | state, action, one step of history; no vision |
| Coupling | often trained jointly with the policy | separate, trained after the fact |
| Scale | large, many tasks / robots | 76 k parameters, one dataset |
| Can see | object slips, failed grasps, collisions in the scene | only the robot's own motion vs its command |

So this cannot see a failed grasp of an object. It sees only whether the arm and fingers moved as
commanded. That is the classical observer / system-identification idea (residual = fault signal),
not a world model.

## 6. Link to the planner (Spec 09)

A Spec 09 postcondition can use the residual as an **execution-consistency check**: "the MLP
residual score stayed below the 1%-false-alarm threshold (4.41, `threshold_fa1_from_val`) during
the subtask". This shows that the robot moved as commanded and the logs are consistent. It does
**not** show that the task succeeded. Any condition about objects (picked, placed) stays
UNVERIFIABLE with these signals.

## 7. Reproduce

```bash
source scripts/env.sh
python scripts/outcome_predictor.py      # ≈16 s on the M1; deterministic (seed 0)
python -m pytest -q tests/test_dynamics.py
```

## Interpretation (measured numbers only)

Status: offline results are final (12 of 12 runs). **Simulation-success conclusions are provisional**
until n05_s1, n10_s1 and n34_s1 are rolled out; this section is rewritten when they are.

### 1. Where does offline error stop improving?

- **0 → 5 demos per task:** normalized test MAE 1.0905 → 0.5140 (mean over 3 chains, range
  0.5126–0.5152). That is 53 % lower, and every chain is far outside the baseline's noise band.
- **5 → 10:** −0.0078. The min–max ranges do not overlap, so the pre-registered rule records it as
  "lower". In size, though, it is only about 1.4 × the baseline's seed noise floor (0.0055).
- **10 → 25:** +0.0013, and **25 → 34:** −0.0197. Both are inside chain-to-chain variation, so no claim
  of a difference.
- **Reading:** in this setup almost the whole offline gain comes from the first 5 demos per task
  (50 episodes). Going from 50 to 340 training episodes (6.8× more) moves mean normalized MAE from
  0.514 to 0.488, which is about the same size as the spread between chains at N = 25 (0.485–0.531).
- **Hypothesis check:** the steep drop from 0 to 5 is supported. A further steep drop from 5 to 10 is
  **not** supported: the curve is already flat at 5, earlier than the 25–34 we predicted.

### 2. Does overfitting shrink with N?

Yes. The validation-minus-train loss at the selected checkpoint is 0.566 (N = 5), 0.244 (N = 10),
0.089 (N = 25) and 0.082 (N = 34). The ranges for 5, 10 and 25 do not overlap; 25 and 34 do. That part of
the hypothesis is supported.

The validation curves show the reason. With a fixed budget of 6000 steps, the lowest logged
validation loss falls at about **1.0–2.2 epochs for every N**: step 500 for N = 5 (2.1–2.2 epochs),
step 500–1000 for N = 10 (1.1–2.2), step 1500–2000 for N = 25 (1.3–1.7), step 1500–2500 for N = 34
(1.0–1.6). The Spec 06 run on all 374 train episodes also bottomed out near 1.5 epochs, at step 2500.
After that point, validation loss rises steadily, and it rises faster the smaller the subset.

Checkpoints are saved every 1000 steps (recipe v2). So the N = 5 runs were scored at about 4.4 epochs,
roughly twice their logged optimum, and two of the three N = 10 runs also missed theirs. Small-N
results are therefore, if anything, scored past their best point (inference, not measured: no
earlier checkpoint was saved).

### 3. Validation loss and test MAE disagree on how much data matters

At the selected checkpoints, validation loss is 0.84–0.86 for N = 5 and 0.52–0.54 for N = 34, a large
difference. Test normalized MAE is 0.513–0.515 versus 0.475–0.497, a small one. The two measure
different things. Validation loss is the flow-matching training loss, scored against noise. MAE
compares the actions the model samples with the demonstrator's. A model can predict mean actions well
while still being badly calibrated as a generative model. So validation loss is a sound way to pick
checkpoints, but it would exaggerate the value of extra demos if used as the outcome measure.

### 4. Which action dimensions benefit?

Per-dimension normalized MAE (mean over chains, baseline → N = 5 → N = 34):

| dim | baseline | N = 5 | N = 34 |
|---|---|---|---|
| Δx | 1.200 | 0.496 | 0.482 |
| Δy | 1.079 | 0.261 | 0.247 |
| Δz | 1.256 | 0.416 | 0.389 |
| Δrx | 0.950 | 0.698 | 0.639 |
| Δry | 1.152 | 0.768 | 0.738 |
| Δrz | 1.013 | 0.719 | 0.692 |
| gripper | 0.984 | 0.238 | 0.227 |

- The gripper and Δy improve most. Gripper sign agreement goes from 0.621 to 0.897–0.912 in every
  trained run.
- The three rotation deltas improve least and remain the largest errors at every N.
- Between N = 5 and N = 34, every dimension's min–max range overlaps, so we make no claim for any
  single dimension. Δrx shows the largest mean drop (0.698 → 0.639).

### 5. Simulation success (PROVISIONAL: 9 of 12 runs)

- Pretrained (N = 0): 0 / 100. Every trained run reaches 9–37 / 100.
- Per-condition means are 0.30 (N = 5, 2 runs), 0.28 (N = 10, 2 runs), 0.21 (N = 25, 3 runs) and
  0.34 (N = 34, 2 runs). All the ranges overlap, so there is **no claim that more demos raised sim success**
  beyond N = 5.
- Variation between chains is large. At N = 25 the chains score 9, 20 and 33 / 100. n25_s0's failures
  are spread over all 10 tasks (0–3 successes each), so they are not caused by one broken task. That
  run also has the worst offline MAE (0.531).
- For reference only (not one of the experiment's conditions: a different train-set size and
  selected step): the Spec 06 run on all 374 train episodes reached 41 / 100 (95 % CI 31.9–50.8).
- Each rollout score comes from 100 episodes, and its 95 % CI is about ±9 points wide. Differences
  of under ~15 points between single runs cannot be resolved.

### 6. Implications for onboarding cost

- For this simulated Franka on LIBERO-Object, **5 demonstrations per task (50 total) captured almost
  all of the offline improvement** that 34 per task (340 total) achieved. On this evidence, collecting
  many more demos per task is a poor use of operator time *with this recipe*.
- Absolute sim success remains low (≤ 37 / 100 in this experiment). The data say that extra demos are
  not the main lever here. The training schedule is a better candidate: stopping near 1–2 epochs, or
  saving checkpoints more often. That is a hypothesis for the next experiment, not a finding.
- None of this has been measured on hardware. Offline error and simulation success are proxies for
  real onboarding cost.

### 7. Next experiments (not run)

1. Schedule matched to epochs (e.g. stop at about 2 epochs), or checkpoints every 100–250 steps, to
   remove the cadence confound for small N.
2. More chains (≥ 5) and more rollout episodes per task, to tighten success-rate intervals.
3. The pre-registered but skipped secondary comparison: random versus diversity-aware demo selection
   at N = 5.
4. The same curve on other LIBERO suites (Spatial, Goal, Long) and on a physical robot.

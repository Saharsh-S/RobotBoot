# Demo-count experiment: how many demonstrations does the new robot need?

Pre-registered in `experiments/demo_efficiency/config.yaml` (sha256 `819a621d3df3…`). All numbers **measured**. Offline numbers are open-loop action error on the frozen TEST split, **not task success**; success comes only from LIBERO simulation rollouts.

**Runs reported:** 12 of 12 trained runs. Without rollouts yet: n05_s1, n10_s1, n34_s1.

## Question and hypothesis

How does the number of target-robot demonstrations per task used for fine-tuning affect pretrained SmolVLA's held-out performance on LIBERO-Object, and where do improvements diminish?

Hypothesis: Offline test error drops steeply from 0 -> 5 -> 10 demos per task and flattens by 25-34. Smaller subsets overfit more (larger validation-minus-train loss gap). (To be tested, not assumed.)

## Setup

- Conditions: 0, 5, 10, 25, 34 demos per task (× 10 tasks); 34 is the most every task can supply. N = 0 is the pretrained baseline.
- 3 nested chains (seeds 0, 1, 2): within a chain the 5-demo set ⊂ 10 ⊂ 25 ⊂ 34. Train seed = 1000 + chain.
- Recipe v2 (`docs/training_recipe.md`), identical for every run: same steps (fixed compute), so smaller subsets see more epochs. Checkpoint = lowest validation loss. Train-split normalization stats. Every reported run's manifest records this recipe version.
- Evaluation: Spec 05 harness, EvalConfig v1, MPS, seed 0; rollouts protocol v1.

## Results per condition (mean ± std [min, max] over chains)

| N / task | runs | normalized MAE | raw MAE | sim success | val − train loss | epochs | wall h |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 1.0905 | 0.3519 | 0.00 | — | — | — |
| 5 | 3 | 0.5140 ± 0.0013 [0.5126, 0.5152] | 0.1082 ± 0.0009 [0.1074, 0.1092] | 0.30 ± 0.05 [0.26, 0.33] (n = 2 of 3) | 0.566 ± 0.012 [0.556, 0.579] | 26.2 ± 0.4 [25.8, 26.5] | 4.14 ± 0.34 [3.88, 4.53] |
| 10 | 3 | 0.5062 ± 0.0047 [0.5008, 0.5096] | 0.1064 ± 0.0025 [0.1046, 0.1092] | 0.28 ± 0.00 [0.28, 0.28] (n = 2 of 3) | 0.244 ± 0.008 [0.234, 0.249] | 13.1 ± 0.1 [13.0, 13.1] | 4.16 ± 0.22 [3.99, 4.41] |
| 25 | 3 | 0.5075 ± 0.0231 [0.4846, 0.5307] | 0.1063 ± 0.0067 [0.0991, 0.1125] | 0.21 ± 0.12 [0.09, 0.33] | 0.089 ± 0.043 [0.057, 0.138] | 5.2 ± 0.0 [5.2, 5.2] | 4.07 ± 0.08 [4.00, 4.16] |
| 34 | 3 | 0.4878 ± 0.0116 [0.4748, 0.4969] | 0.1028 ± 0.0045 [0.0981, 0.1070] | 0.33 ± 0.05 [0.30, 0.37] (n = 2 of 3) | 0.082 ± 0.002 [0.079, 0.083] | 3.8 ± 0.0 [3.8, 3.9] | 4.18 ± 0.09 [4.08, 4.26] |

## Changes between conditions (normalized MAE)

| From → to | mean change | range from | range to | claim |
|---|---|---|---|---|
| 0 → 5 | -0.5765 | [1.0905, 1.0905] | [0.5126, 0.5152] | lower |
| 5 → 10 | -0.0078 | [0.5126, 0.5152] | [0.5008, 0.5096] | lower |
| 10 → 25 | +0.0013 | [0.5008, 0.5096] | [0.4846, 0.5307] | no claim of a difference |
| 25 → 34 | -0.0197 | [0.4846, 0.5307] | [0.4748, 0.4969] | no claim of a difference |

Baseline noise floor (seed std of normalized MAE): 0.0055.

## Per run

| run | selected step | normalized MAE | successes / 100 | 95 % CI (%) |
|---|---|---|---|---|
| n05_s0 | 1000 | 0.5142 | 26 / 100 | 18.4–35.4 |
| n05_s1 | 1000 | 0.5126 | not yet run | — |
| n05_s2 | 1000 | 0.5152 | 33 / 100 | 24.6–42.7 |
| n10_s0 | 1000 | 0.5008 | 28 / 100 | 20.1–37.5 |
| n10_s1 | 1000 | 0.5082 | not yet run | — |
| n10_s2 | 1000 | 0.5096 | 28 / 100 | 20.1–37.5 |
| n25_s0 | 1000 | 0.5307 | 9 / 100 | 4.8–16.2 |
| n25_s1 | 1000 | 0.5071 | 20 / 100 | 13.3–28.9 |
| n25_s2 | 2000 | 0.4846 | 33 / 100 | 24.6–42.7 |
| n34_s0 | 2000 | 0.4918 | 37 / 100 | 28.2–46.8 |
| n34_s1 | 2000 | 0.4748 | not yet run | — |
| n34_s2 | 2000 | 0.4969 | 30 / 100 | 21.9–39.6 |

## Figures

![mae](figures/demo_efficiency/mae_vs_n.png)
![success](figures/demo_efficiency/success_vs_n.png)
![gap](figures/demo_efficiency/gap_vs_n.png)
![wall](figures/demo_efficiency/wall_vs_n.png)
![dims](figures/demo_efficiency/per_dim_vs_n.png)
![val_curves](figures/demo_efficiency/val_loss_curves.png)

## Threats to validity

- One dataset and suite (LIBERO-Object, simulated Franka Panda); results may not carry over to other robots or tasks.
- Offline action error is a proxy; only rollouts measure task success, and only in simulation.
- Three chains per condition: enough for ranges, not for significance tests.
- Fixed-steps design: small subsets get more epochs, so count and epochs are confounded by design.
- Normalization stats use the whole train split, including train episodes outside small subsets.
- LIBERO has no session metadata; correlated demos may make test scores optimistic.
- The 34-demo condition uses 340 of 374 train episodes, not the full Spec 06 training set.
- Checkpoints are saved every 1000 steps (recipe). For N = 5 and 10 the validation loss is already rising by step 1000, so their true best point (at or before step 500) was never saved: small-N runs are scored past their optimum (see the validation-loss figure).
- GPU model is not recorded in the run manifests; every kernel requested Kaggle's T4 accelerator.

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

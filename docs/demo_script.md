# RobotBoot demo script (2–3 minutes)

Every number on screen comes from a saved result file (path given at each step). Run
`source scripts/env.sh` first. Pre-open the dashboard (`streamlit run app/main.py`) and a terminal.

| Time | Show | Say | Source of the numbers |
|---|---|---|---|
| 0:00 | README top | A new robot normally means collecting data and retraining. Foundation models promise a shortcut, but each new embodiment still needs demonstrations. RobotBoot measures how many, with a pipeline that refuses bad data and incompatible setups before spending GPU time. | — |
| 0:20 | Terminal: `python scripts/check_compat.py --robot configs/robots/libero_panda.yaml` | Robot A (simulated Franka Panda, LIBERO) is checked against the dataset and SmolVLA: 8-D end-effector state and 7-D delta actions, unlike SmolVLA's 6-D SO-100 joint space. That's why we adapt with target-robot demos and don't claim zero-shot transfer. | `reports/compat_libero_panda.md` |
| 0:35 | Terminal: `python scripts/check_compat.py --robot configs/robots/so101_follower.yaml` | Robot B (SO-101 arm) on the same dataset: fine-tuning is BLOCKED. Joint degrees vs metres/radians, 6 vs 7 action dims. The checker catches this before training starts. | `reports/compat_so101_follower.md` |
| 0:45 | Terminal: `python scripts/demo_corruption.py` (≈ 6 s) | We copy one real demo and corrupt it on purpose: a NaN in the state, an action outside the device range, a clock jump. Each copy is caught by a specific rule (E03, E07, E05) and excluded. The clean copy passes. All 454 real episodes pass the 18 rules. | script output; `reports/validation_summary.md` |
| 1:10 | Dashboard: baseline vs fine-tuned | Pretrained SmolVLA on the test split: normalized action error 1.091, worse than always predicting the mean action (0.744), as expected for a different embodiment. After fine-tuning on 374 demos: 0.491, better on 50 of 50 test episodes. In LIBERO simulation, 0/100 successes became 41/100 (95 % CI 32–51 %). | `results/baseline/metrics.json`, `results/finetune_full/metrics.json`, `results/*/rollouts.json` |
| 1:40 | Dashboard: demo-efficiency plot | Same recipe and step budget, 0 / 5 / 10 / 25 / 34 demos per task, 3 nested chains each. Offline error drops from 1.091 to 0.514 with just 5 demos per task. Beyond that, the curve is flat: 0.506 at 10, 0.508 at 25, 0.488 at 34, all within the spread between chains (pre-registered rule: overlapping ranges = no claim). Simulation success: every trained run gets 9–37/100, with no rise from more demos. The validation curves show why: whatever the count, the best point is about 1–2 epochs in, so the schedule matters more than the demo count here. *(Re-check the success numbers after the last 3 rollouts.)* | `experiments/demo_efficiency/summary.csv`, `reports/demo_efficiency.md` |
| 2:20 | README "What is and is not demonstrated" | What it means for onboarding cost (from the 1:40 finding). Limits: simulation, not hardware; offline action error isn't task success; one robot, one suite. Extensions (outcome predictor, timing budget, planner contract) are offline analyses. Next: real-robot data and closed-loop safety checks. | README |

## Do not say

- "The robot succeeds" without "in simulation". Offline action error is never task success.
- That SmolVLA "transfers" to the Panda. Zero-shot is structurally invalid here (`docs/padding.md`).
- Any number from `outputs/pipeline_quick/`: smoke runs, not results.

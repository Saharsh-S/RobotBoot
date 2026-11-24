# Baseline limitations (Spec 05)

**What was evaluated:** the pretrained `lerobot/smolvla_base@5e8d12a6`, untouched. It was evaluated
on the frozen TEST split of LIBERO-Object: 50 episodes, 5 per task.

1. **Offline action error is not task success.**
   - The model always sees recorded observations, so compounding errors and recovery are not
     measured.
   - Only rollouts measure success.
2. **Rollouts have not been run.**
   - LIBERO needs Linux (`hf-libero` installs only on Linux).
   - `scripts/rollout_libero.py` and `kaggle/README.md` are ready, but the Kaggle run is pending.
   - Until `results/baseline/rollouts.json` exists, there is **no** success-rate number.
3. **The zero-shot setup is structurally mismatched,** as expected from Spec 04:
   - SmolVLA's action head was pretrained on SO-100 absolute joint positions. LIBERO actions are
     delta end-effector commands.
   - LIBERO's gripper is action column 6, which the pretrained head treats as padding: about 0 in
     normalized space, so about the train mean (+0.07) in raw units.
   - The baseline therefore measures "no adaptation", not a tuned competitor.
4. **The normalization choice is ours.**
   - The checkpoint ships no state/action statistics.
   - We use train-split mean/std (the same as Specs 06–07), so the baseline sees state in the same
     scale the fine-tuned models will.
   - Other choices (raw state, SO-100 stats) would give different baseline numbers. Neither is
     "the" pretrained behaviour, because none exists for this robot.
5. **Gripper sign agreement is inflated by a constant prediction.** Measured: 0.621, identical to
   the constant-mean reference.
   - A model that always outputs a small positive gripper value scores the fraction of steps where
     the gripper is closed.
   - Compare with the constant-mean reference in `metrics.json`.
6. **Stride and sampling.** Every 10th frame is an evaluation point (764 points). Results depend on
   stride, horizon, batch size and seeds, all of which are frozen in `eval_config.yaml`.
7. **Noise floor.** Seed spread is measured on only 3 test episodes × 5 seeds, so it estimates
   sampling noise, not episode-to-episode variation.
8. **Latency** was measured on an M1 MacBook Air with MPS at batch 1: p50 0.873 s. Kaggle GPU
   latency will differ. The batched evaluation ran at 2.0 s/chunk because the Mac was swapping
   (7.0 of 8.2 GB swap in use). This affects time only, not results: per-point noise makes outputs
   independent of timing.
9. **The pretrained model is worse than a constant.** Normalized MAE is 1.091 vs 0.744 for always
   predicting the train-mean action. This is consistent with Spec 04 (wrong action space, and the
   gripper in a padding column). It is the bar fine-tuning must clear; it is not a harness bug. The
   pred-vs-gt plots show chunks that do not follow the recorded actions.

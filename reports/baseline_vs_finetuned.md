# Pretrained baseline vs fine-tuned (all 374 train episodes)

All numbers **measured**, offline open-loop on the frozen TEST split (50 episodes), with the identical Spec 05 harness (EvalConfig v1, MPS, seed 0). **Offline action error is not task success.**

## Offline metrics

| Metric | Pretrained | Fine-tuned | Δ | Δ % |
|---|---|---|---|---|
| normalized mae | 1.0905 | 0.4907 | -0.5999 | -55.0 |
| normalized mse | 1.9384 | 0.5962 | -1.3423 | -69.2 |
| raw mae | 0.3519 | 0.1047 | -0.2472 | -70.3 |
| raw mse | 0.2848 | 0.0735 | -0.2113 | -74.2 |

- Reference "always predict the train-mean action": normalized MAE 0.7440.
- Paired per-episode Δ normalized MAE: -0.5999, 95 % bootstrap CI [-0.6402, -0.5646]; improved on 50/50 episodes.
- Noise floor (seed std, normalized MAE): 0.0055. Rule: 95% paired bootstrap CI excludes 0 AND |delta| > 2.0 x noise floor. **Verdict: better.**
- Gripper sign agreement: 0.621 → 0.899.

## Per action dim and chunk position

![dims and positions](figures/finetune_full/compare_dims_positions.png)

| Dim | Δx | Δy | Δz | Δrx | Δry | Δrz | gripper |
|---|---|---|---|---|---|---|---|
| base | 1.200 | 1.079 | 1.256 | 0.950 | 1.152 | 1.013 | 0.984 |
| run | 0.488 | 0.249 | 0.384 | 0.642 | 0.742 | 0.689 | 0.239 |
| delta | -0.712 | -0.830 | -0.871 | -0.307 | -0.409 | -0.324 | -0.745 |

## Regression check

- Action dims worse by more than 2 × noise floor: none.
- Chunk positions worse by more than 2 × noise floor: none.

## Training

- Kaggle timing test: 2.022 s/step at batch 32 → 6000 steps planned (3.37 h projected).
- Selected checkpoint: step 2000 (lowest validation loss 0.5327 among saved steps [1000, 2000, 3000, 4000, 5000, 6000]); last step 6000. Test data never used for selection.

![loss curves](figures/finetune_full/loss_curves.png)

## Rollouts (LIBERO-Object simulation, protocol v1)

- Pretrained: 0/100 (0.0 %), 95 % CI [0.0, 3.7] %
- Fine-tuned: 41/100 (41.0 %), 95 % CI [31.9, 50.8] %

Simulation success is not real-robot success. Offline numbers above say nothing about success on their own.

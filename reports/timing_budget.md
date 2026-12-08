# Timing budget: can SmolVLA keep up with a 20 Hz control loop? (Spec 08B)

**Analysis, not a deployment claim.** Latencies are **[measured]** earlier (sources below). The
arithmetic is in `results/control/metrics.json` → `timing` (`scripts/control_analysis.py`).

## Inputs

| Quantity | Value | Source |
|---|---|---|
| Control period T | 1/20 Hz = **50 ms** | Spec 04 decision 22 (1 dataset frame = 1 LIBERO control step) |
| Chunk length H | 50 actions | `docs/smolvla_config.json` `chunk_size` |
| Executed per chunk (`n_action_steps`) | 50 → one chunk covers **2.5 s** | `docs/smolvla_config.json`; rollout protocol v1 |
| Inference, pretrained, real frames, MPS (M1), batch 1 | p50 **0.873 s**, p95 **0.880 s** (n = 30) | `results/baseline/metrics.json` `latency_per_chunk` |
| Inference, fine-tuned (step 2,000), same setup | p50 **0.884 s**, p95 **0.888 s** (n = 30) | `results/finetune_full/metrics.json` `latency_per_chunk` |
| Inference, pretrained, synthetic input, 3 cameras (Spec 01) | p50 1.155 s, p95 1.189 s | `docs/latency_baseline.json` |

Only the M1 was timed. No per-call inference latency was recorded on the Kaggle T4 (rollouts
ran 5 environments in a batch), so GPU latency is **not** claimed here.

## What the numbers mean

One inference (p95 0.888 s, fine-tuned) lasts **17.8 control periods**.

**Synchronous execution** (the robot stops, waits for the next chunk, then executes it):

| n_action_steps | time covered | robot idle (dead-time) fraction at p50 | stall per chunk (p95) |
|---|---|---|---|
| 50 | 2.50 s | **26 %** | 18 steps (0.89 s) |
| 25 | 1.25 s | 41 % | 18 steps |
| 10 | 0.50 s | 64 % | 18 steps |
| 5 | 0.25 s | 78 % | 18 steps |
| 1 | 0.05 s | 95 % | 18 steps |

Dead-time fraction = latency / (latency + n·T). Every chunk boundary stalls: there is no
`n_action_steps` for which synchronous M1 inference fits inside one control period. 100 % of
boundaries overrun.

**Asynchronous execution** (compute the next chunk while the current one runs): feasible only
if p95 latency < n·T. On the M1 that needs **n_action_steps ≥ 18** (fine-tuned and pretrained
alike). So:

- the protocol's 50 steps: feasible, with 1.6 s of slack;
- 25 steps: feasible (1.25 s budget);
- 10 steps (what temporal ensembling at our 10-step spacing needs): **not feasible** (0.5 s budget < 0.888 s).

The longer the open-loop window, the easier the timing, and the longer the robot ignores new
observations (2.5 s at n = 50). That is the core tradeoff.

## Recommendation (analysis only)

- On M1-class hardware: **asynchronous** inference with n_action_steps between 18 and 50.
  Synchronous execution would leave the arm idle 26 % of the time even at n = 50.
- Temporal ensembling or replanning every ≤ 0.5 s needs a faster accelerator. Its latency would
  have to be measured first; it was not measured here.
- LeRobot 0.7.0 already ships both execution styles: `lerobot/inference/sync.py`
  (`SyncInferenceEngine`), `lerobot/inference/rtc.py` ("local asynchronous RTC prediction") and
  `lerobot/remote_inference/` (asynchronous policy serving over Zenoh). Verified in the installed
  package; not used or tested here.

## What this does not show

No measured control-loop timing on any robot or in the simulator's wall clock (the sim waits for
the policy). No jitter from the OS or bus. No GPU latency. No closed-loop stability.

# RobotBoot

A pipeline for onboarding a new robot onto a pretrained robot foundation model, and one research
question: **how many demonstrations does the new robot need before the model adapts?**

RobotBoot takes a pretrained [SmolVLA](https://huggingface.co/lerobot/smolvla_base) checkpoint
(pretrained on SO-100 arms, joint space) and onboards a different embodiment: a simulated Franka Panda
from LIBERO with 8-D end-effector state and 7-D delta-end-effector + gripper actions. It does this in
these steps:

1. **Ingest and validate** multimodal demonstrations (two camera views, robot state, actions,
   timestamps, language instructions).
2. **Check compatibility** between the dataset, a robot config and the model.
3. **Post-train** the pretrained checkpoint on the target-robot demos.
4. **Evaluate** against the pretrained baseline, offline (action error) and in simulation (rollouts).
5. **Run one experiment:** fine-tune with **0 / 5 / 10 / 25 / 34 demos per task** and compare.

> Status: work in progress. See [Progress](#progress) for what has actually been run.

## Setup

- **Model:** `lerobot/smolvla_base` @ `5e8d12a6`, SmolVLM2-500M backbone @ `4cde9d20`
  (`configs/checkpoint.yaml`).
- **Data:** `lerobot/libero` @ `a1aaacb7`, LIBERO-Object suite only: 10 tasks, 454 episodes
  (`configs/dataset.yaml`).
- **Split:** frozen in `splits.json` (seed 0). Per task 5 test / 3 val / rest train, giving
  374 / 30 / 50 episodes. Test episodes are never used for training or tuning.
- **Normalization:** stats computed from the train split only. The dataset's own stats include test
  episodes.
- **Timing:** 1 dataset frame = 1 LIBERO control step at 20 Hz. A 50-action chunk = 2.5 s.

## Progress

| Step | Status |
|---|---|
| Environment and model check | Done |
| Dataset selection | Done (LIBERO-Object) |
| Ingestion, validation, frozen splits | Done |
| Robot config and compatibility | Done |
| Baseline evaluation | Done (offline + simulation rollouts) |
| Fine-tuning | Done: full fine-tune on a Kaggle T4, evaluated offline and in simulation |
| Demo-count experiment | 12 / 12 runs trained and evaluated offline; simulation rollouts for 9 / 12 (last 3 queued) |
| Outcome predictor (extension) | Done (offline, synthetic corruptions) |
| Control / execution layer analysis (extension) | Done (offline) |
| Planner interface, System 2 → System 1 (extension) | Done (replay on recorded episodes) |
| Dashboard | Done (`streamlit run app/main.py`) |

### Results so far (all measured)

| What | Result |
|---|---|
| Validation (18 rules) | 454 / 454 episodes valid, 0 errors |
| Pretrained SmolVLA, offline, test split (50 episodes) | normalized MAE **1.091** (raw 0.352) |
| Reference: always predict the train-mean action | normalized MAE **0.744** (raw 0.277) |
| Fine-tuned SmolVLA (374 train episodes, 6,000 steps), same test split | normalized MAE **0.491** (raw 0.105); better on 50 / 50 episodes |
| LIBERO-Object simulation, pretrained (100 episodes) | **0 / 100** successes |
| LIBERO-Object simulation, fine-tuned (100 episodes) | **41 / 100** successes (95 % CI 32–51 %) |

The pretrained model scores worse than a constant-action reference on this robot. That's expected:
zero-shot SmolVLA on LIBERO is structurally invalid because its state and action spaces differ (see
`docs/padding.md`). Fine-tuning on the target robot's demonstrations cuts the offline error by 55 % and
takes simulated task success from 0 % to 41 %. Full comparison: `reports/baseline_vs_finetuned.md`.
Simulation success is not real-robot success.

### Demo-count experiment (measured)

Fine-tune with 0 / 5 / 10 / 25 / 34 demos per task (× 10 tasks), 3 nested chains per count, same
recipe and step budget for every run, checkpoint picked by validation loss. Full report:
`reports/demo_efficiency.md`.

| Demos per task | Test normalized MAE, mean [min, max] over 3 chains | LIBERO sim successes / 100 per chain |
|---|---|---|
| 0 (pretrained) | 1.091 | 0 |
| 5 | 0.514 [0.513, 0.515] | 26, 33 (1 run pending) |
| 10 | 0.506 [0.501, 0.510] | 28, 28 (1 run pending) |
| 25 | 0.508 [0.485, 0.531] | 9, 20, 33 |
| 34 | 0.488 [0.475, 0.497] | 37, 30 (1 run pending) |

Offline, almost all of the gain comes from the first 5 demos per task. Beyond 10, the differences fall
inside the spread between chains. Simulation success does not rise with more demos on current data:
all ranges overlap. Smaller subsets overfit sooner. Across all counts, validation loss bottoms out at
about 1–2 epochs, and with checkpoints saved every 1,000 steps the 5- and 10-demo runs are scored
past their best point. Offline error is not task success, and simulation is not hardware.

### Extensions (all measured, offline)

| What | Result |
|---|---|
| Outcome predictor: next-state change (Δs) from state + action, test split | normalized MSE: predict-no-change 1.051, linear 0.059, small MLP **0.032** |
| Outcome predictor as an anomaly flag (synthetic corruptions, step-level AUROC) | MLP 0.71 pooled; injected action noise ≥ 0.98, dropped frames ≥ 0.99, small state offsets ≈ 0.59 (hard) |
| Timing on an M1 laptop (MPS) | 0.888 s per 50-action chunk (p95) = 17.8 control periods → asynchronous execution needs ≥ 18 actions per chunk |
| Execution shim on fine-tuned test predictions | smoothing (EMA α 0.3) cuts jerk 4.2× but adds 82 ms lag and worsens tracking in 21 / 50 episodes; temporal ensembling improves tracking 22 % but needs a new chunk every 0.5 s |
| Planner replay | plans use only the 10 trained instructions; out-of-vocabulary requests rejected; object-level outcomes reported as unverifiable |

Reports: `reports/outcome_predictor.md`, `reports/timing_budget.md`, `reports/control_layer.md`,
`reports/planner_trace.md`. None of these are closed-loop or real-robot results.

## Quick start

Requires macOS or Linux, Python 3.12, [uv](https://docs.astral.sh/uv/) and ffmpeg. Full details are
in [SETUP.md](SETUP.md).

```bash
uv sync --python 3.12          # install the pinned stack from uv.lock
source scripts/env.sh          # activate .venv and set HF_HOME (run in every new shell)

python -m pytest               # tests (ROBOTBOOT_SKIP_MODEL_TESTS=1 skips the model-load test)

# the whole pipeline in one command: a SMOKE run (~5 min on an M1, 10 training steps), not a result
python scripts/run_pipeline.py --robot configs/robots/libero_panda.yaml --quick
python scripts/run_pipeline.py --robot configs/robots/libero_panda.yaml --full --dry-run   # real-result steps

python scripts/validate_dataset.py                       # validation report
python scripts/demo_corruption.py                        # corrupt a copy of one demo, watch it get caught
python scripts/check_compat.py --robot configs/robots/libero_panda.yaml --dataset configs/dataset.yaml
python scripts/eval.py --checkpoint pretrained --split test --out results/baseline
python scripts/train.py --out outputs/train/smoke --smoke --device mps   # 20-step training smoke test

python scripts/outcome_predictor.py      # forward-dynamics models + anomaly detection (~20 s, CPU)
python scripts/control_analysis.py       # timing budget + execution-shim analysis
python scripts/build_skill_registry.py   # instruction registry from the dataset's task strings
python scripts/run_planner_replay.py     # planner -> policy replay (needs the fine-tuned checkpoint)

streamlit run app/main.py                # dashboard: every number read from results/, reports/, experiments/
```

Full fine-tuning needs a GPU: `kaggle/finetune.sh` runs training, checkpoint selection and rollouts in
one Kaggle session (≈ 7.5 h on a T4). The recipe is in `docs/training_recipe.md`. After downloading
the results: `python scripts/eval.py --checkpoint outputs/finetune_full/best/pretrained_model --split test
--out results/finetune_full`, then `python scripts/compare_runs.py`.

The demo-count experiment's 12 runs train on Kaggle (`kaggle/demo_efficiency.sh`). Each downloaded run is
evaluated with `scripts/process_spec07_zip.sh`, and `python scripts/aggregate_demo_efficiency.py` writes
`experiments/demo_efficiency/{results,summary}.csv`, the figures and `reports/demo_efficiency.md`.

Simulation rollouts (`scripts/rollout_libero.py`) need Linux and run on Kaggle; see
[kaggle/README.md](kaggle/README.md).

## Repository layout

| Path | Contents |
|---|---|
| `robotboot/data/` | ingestion, validation, splits, normalization stats |
| `robotboot/embodiment/` | robot configs, compatibility checker, feature adapter |
| `robotboot/eval/` | metrics, evaluation, run comparison |
| `robotboot/train/` | fine-tuning on the frozen train split with LeRobot's training loop |
| `robotboot/dynamics/` | outcome predictor (forward dynamics) and residual anomaly scoring |
| `robotboot/control/` | execution shim: clamp, rate limit, smoothing, temporal ensembling |
| `robotboot/planner/` | System 2 → System 1 contract: schema, registry, planners, condition checks |
| `app/` | Streamlit dashboard (read-only) |
| `experiments/demo_efficiency/` | pre-registered experiment config and subsets |
| `robotboot/model.py` | pinned SmolVLA + processor loader |
| `configs/` | pinned model and dataset revisions, robot configs (`configs/robots/`) |
| `scripts/` | one-command entry points |
| `docs/` | dataset schema, validation rules, metrics definition, model I/O, padding analysis |
| `reports/` | validation and compatibility reports, figures |
| `results/` | evaluation outputs |
| `kaggle/` | how to run rollouts and training on Kaggle |
| `tests/` | pytest suite |
| `PROJECT_STATUS.md` | detailed log of decisions, versions and open issues |

## Stack

Python 3.12, PyTorch 2.15, Hugging Face LeRobot 0.7.0, SmolVLA, Streamlit 1.68, pytest.

## What is and is not demonstrated

**Demonstrated (measured):**
- Multimodal validation (18 rules) whose detection is tested with injected corruptions
  (`tests/test_validation.py`, `scripts/demo_corruption.py`).
- Compatibility checking across two documented embodiments: the LIBERO Panda passes, and the SO-101
  is blocked before any training (`reports/compat_*.md`).
- Post-training a pretrained VLA on a new embodiment, evaluated offline on a frozen test split and in
  LIBERO simulation (100 rollouts per model).
- A pre-registered demo-count experiment (0 / 5 / 10 / 25 / 34 demos per task, 3 chains, 12 runs):
  offline test error for every run, simulation success for 9 of 12 so far (`reports/demo_efficiency.md`).
- Offline extensions: an outcome predictor used as an anomaly flag on synthetic corruptions, a timing
  budget and execution-shim analysis, and a planner → policy contract replayed on recorded episodes.

**Not demonstrated:**
- Physical robot deployment or closed-loop success on hardware. All success numbers are from simulation.
- That offline action error predicts task success. The two are reported separately.
- A true world-action model (the outcome predictor is a small forward-dynamics model), or a learned
  System 2 planner (the planner run is deterministic; the LLM planner is tested only with stubs).
- Cross-embodiment transfer: zero-shot SmolVLA on this robot is structurally invalid (`docs/padding.md`).
- Safety certification of any kind.

More: [docs/architecture.md](docs/architecture.md) (components, data flow, design decisions) and
[docs/demo_script.md](docs/demo_script.md) (a 2–3 minute walkthrough).

## Scope

Out of scope: new foundation models, physical robots, ROS, and claims that the pretrained model
transfers across embodiments. Adaptation is measured with target-robot demonstrations.

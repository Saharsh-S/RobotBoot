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
| Baseline evaluation | Offline done; simulation rollouts pending |
| Fine-tuning | Not started |
| Demo-count experiment | Not started |
| Dashboard | Not started |

### Results so far (all measured)

| What | Result |
|---|---|
| Validation (18 rules) | 454 / 454 episodes valid, 0 errors |
| Pretrained SmolVLA, offline, test split (50 episodes) | normalized MAE **1.091** (raw 0.352) |
| Reference: always predict the train-mean action | normalized MAE **0.744** (raw 0.277) |
| Simulation rollouts (task success) | not run yet |

So far the pretrained model scores worse than a constant-action reference on this robot. That's
expected: zero-shot SmolVLA on LIBERO is structurally invalid because its state and action spaces
differ (see `docs/padding.md`). Offline action error does not measure task success; only rollouts do.

## Quick start

Requires macOS or Linux, Python 3.12, [uv](https://docs.astral.sh/uv/) and ffmpeg. Full details are
in [SETUP.md](SETUP.md).

```bash
uv sync --python 3.12          # install the pinned stack from uv.lock
source scripts/env.sh          # activate .venv and set HF_HOME (run in every new shell)

python -m pytest               # tests (ROBOTBOOT_SKIP_MODEL_TESTS=1 skips the model-load test)
python scripts/validate_dataset.py                       # validation report
python scripts/check_compat.py --robot configs/robots/libero_panda.yaml --dataset configs/dataset.yaml
python scripts/eval.py --checkpoint pretrained --split test --out results/baseline
```

Simulation rollouts (`scripts/rollout_libero.py`) need Linux and run on Kaggle; see
[kaggle/README.md](kaggle/README.md).

## Repository layout

| Path | Contents |
|---|---|
| `robotboot/data/` | ingestion, validation, splits, normalization stats |
| `robotboot/embodiment/` | robot configs, compatibility checker, feature adapter |
| `robotboot/eval/` | metrics and evaluation |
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

Python 3.12, PyTorch 2.15, Hugging Face LeRobot 0.7.0, SmolVLA, pytest. Planned: Streamlit dashboard.

## Scope

Out of scope: new foundation models, physical robots, ROS, and claims that the pretrained model
transfers across embodiments. Adaptation is measured with target-robot demonstrations.

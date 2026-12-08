# RobotBoot architecture

RobotBoot onboards a new robot (here: LIBERO's simulated Franka Panda) onto a pretrained robot
foundation model (SmolVLA, pretrained on SO-100 arms) and measures how many demonstrations the
adaptation needs. This document describes the components, how data flows between them, the
interfaces they share, and the design decisions behind them. Decision numbers refer to
`PROJECT_STATUS.md` §5.

## 1. Data flow

```
configs/dataset.yaml (pinned repo + revision) ──► robotboot/data/ingest.py ──► Episode objects
                                                         │
                     robotboot/data/validate.py (18 rules) ──► reports/validation_*.{json,md}
                                                         │ episodes with an ERROR excluded
                     robotboot/data/splits.py ──► splits.json (frozen: 374 / 30 / 50)
                                                         │
                     robotboot/data/stats.py ──► results/stats/train_stats.json (TRAIN only)
                                                         │
configs/robots/*.yaml ──► robotboot/embodiment/{compat,adapter}.py ──► reports/compat_*.{json,md}
                                                         │ true policy features (state 8, action 7)
configs/checkpoint.yaml ──► robotboot/model.py: load_policy_for_robot(features, rename map, train stats)
                                                         │
           ┌──────────────────────────────┬──────────────┴─────────────────┬─────────────────────────┐
  robotboot/eval/offline.py      robotboot/train/run.py           scripts/rollout_libero.py   robotboot/data/subsets.py
  (frozen EvalConfig v1)         (LeRobot's training loop,        (LeRobot eval_policy_all,   (nested demo subsets,
  results/<run>/metrics.json     our split/stats/features/        protocol v1, Kaggle)        Spec 07)
                                 tokenizer)                        results/<run>/rollouts.json
           └──────────────► robotboot/eval/{compare,aggregate}.py ──► reports/*.md, experiments/demo_efficiency/*.csv
                                                         │
          extensions: robotboot/dynamics (outcome predictor), robotboot/control (execution shim),
                      robotboot/planner (System 2 → System 1 contract)
                                                         │
                          app/ (Streamlit, read-only) ◄── results/, reports/, experiments/
```

## 2. Components and responsibilities

| Module | Responsibility | Key interface |
|---|---|---|
| `robotboot/data/ingest.py` | Load pinned episodes through LeRobot's dataset API; cameras decoded lazily with LeRobot's own frame rule | `DatasetSpec.from_yaml()`, `load_episodes(spec, episodes) -> list[Episode]` |
| `robotboot/data/validate.py` | 18 validation rules (10 ERROR, 8 WARNING), every issue with measured value and threshold | `validate_episodes(eps, ValidationConfig) -> ValidationReport` |
| `robotboot/data/splits.py` | Frozen stratified split; leakage assertions; refuses to change the test split | `load_splits()`, `assert_no_leakage()`, `write_splits()` |
| `robotboot/data/stats.py` | Normalization stats from TRAIN only, tied to `splits.json` by SHA-256 | `load_train_stats()` |
| `robotboot/data/subsets.py` | Nested per-task demo subsets for the experiment (train split only) | `load_subset(seed, n)` |
| `robotboot/embodiment/` | Robot configs with per-value provenance; 3-level compatibility checker (software / model input / robot vs data); feature adapter | `check(robot, dataset, model, software)`, `smolvla_features(robot, rename)` |
| `robotboot/model.py` | The only place SmolVLA is loaded; pins checkpoint + backbone; injects train stats, rename map, true features | `load_policy_for_robot(...) -> LoadedPolicy` |
| `robotboot/eval/` | Offline metrics (masked, episode-weighted, normalized + raw), comparison rule, experiment aggregation | `evaluate()`, `compare()`, `summarize()` |
| `robotboot/train/run.py` | Fine-tuning through LeRobot's own loop with four seams replaced (dataset split, stats, features, tokenizer) | `TrainRequest`, `run_training()` |
| `robotboot/dynamics/` | Forward dynamics Δs = f(s, a, history); residual anomaly scores | `build_transitions()`, `LinearLS`, `MLP`, `load_outcome_predictor()` |
| `robotboot/control/shim.py` | Pure functions between policy output and command: clamp, rate limit, EMA, temporal ensembling, metrics | `clamp()`, `rate_limit()`, `ema_smooth()`, `temporal_ensemble()` |
| `robotboot/planner/` | Plan schema, skill registry from dataset task strings, deterministic + LLM planners, condition checks, System 1 adapter | `Plan`, `DeterministicPlanner.plan()`, `check()`, `System1Adapter.act()` |
| `app/` | Read-only dashboard over registered artifacts | `app.artifacts.load(key) -> Present \| Missing` |
| `scripts/` | One-command entry points; `run_pipeline.py --quick / --full` chains them | CLI |
| `kaggle/` | GPU / Linux jobs (training, rollouts) as private Kaggle script kernels | `push_kernel.sh <mode>` |

## 3. Key interfaces and contracts

- **One loader for every checkpoint** (`load_policy_for_robot`): pretrained baseline, fine-tuned,
  and every Spec 07 run see identical preprocessing (decision 28). A different loader would make
  comparisons meaningless.
- **Frozen evaluation** (`EvalConfig`, `metrics_version 1`; rollout protocol v1): changing any field
  requires a version bump (decisions 29, 31).
- **Split access only through `splits.py`**: training refuses non-train episodes
  (`check_train_ids`), evaluation refuses episodes outside the named split (`check_split`),
  subsets assert nesting and no leakage.
- **Artifacts carry labels**: every results JSON has a `label` (measured / estimated / smoke),
  and run manifests record versions, seeds, split hash and stats hash.
- **Planner contract**: System 2 emits only registry instructions; conditions are PASS / FAIL /
  UNVERIFIABLE, and UNVERIFIABLE never becomes PASS.

## 4. Design decisions and why

| Decision | Why |
|---|---|
| Wrap LeRobot, never fork it (`lerobot==0.7.0` pinned) | Training loss, optimizer, schedulers, rollouts stay the library's, so results are comparable with other LeRobot work; we only replace the seams that would leak test data or misdescribe the robot (decision 32) |
| Train-split-only normalization | The checkpoint ships no state/action stats and the dataset's own stats include test episodes (decisions 3, 13, 28) |
| Declare true features (state 8, action 7) | LeRobot keeps the checkpoint's 6-D state otherwise; saved configs would misdescribe the robot (decision 26) |
| 1 frame = 1 control step at 20 Hz | The `fps: 10` label is a converter artifact; measured and traced to the data's origin (decision 22) |
| Report zero-shot as structurally invalid | Pretrained action space (absolute joints) ≠ target (delta eef + binary gripper); a 0 % baseline is expected, not a finding (issue 17) |
| Offline action error ≠ task success | Rollouts in LIBERO simulation are the only success measure; neither is real-robot success |
| Kaggle for GPU work, Mac for everything else | No CUDA locally; Kaggle's free T4s run training (recipe v2: fp32 weights + fp16 AMP, 2.0 s/step) and Linux-only rollouts (decisions 5, 39) |
| Pre-registered single experiment | Fixed N values, seeds, recipe and selection rule before any run; claims only when min–max ranges don't overlap (decisions 36–38) |
| Provenance everywhere | Robot facts are documented / measured / unknown; unknown limits disable checks instead of inventing values (decisions 23, 46) |
| Dashboard computes nothing | Every displayed number is a file path away from its source (decision 52) |

## 5. What runs where

| Step | Machine | Command |
|---|---|---|
| Validation, compatibility, offline eval, extensions, dashboard | Mac (MPS) | `scripts/*.py`, `streamlit run app/main.py` |
| Fine-tuning, demo-count runs, LIBERO rollouts | Kaggle T4 (Linux) | `kaggle/push_kernel.sh spec06 \| spec07` |
| Smoke test of the whole chain | Mac | `python scripts/run_pipeline.py --quick` |

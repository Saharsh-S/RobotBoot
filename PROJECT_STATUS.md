# PROJECT_STATUS — RobotBoot

_Last updated: 2026-11-24 (Spec 05 offline done; rollouts pending on Kaggle; awaiting approval)_

Every number in this file is labeled **[measured]**, **[estimated]** or **[illustrative]**.

---

## 1. Spec progress

| Spec | Title | Status | Date | Report |
|---|---|---|---|---|
| 00 | Rules, context, plan | Approved | 2026-11-24 | in chat |
| 01 | Environment and model check | Approved | 2026-11-24 | in chat; `learning/spec01_environment_and_model/` |
| 02 | Dataset selection (A/B decision) | Approved (Option B: LIBERO-Object) | 2026-11-24 | in chat; `learning/spec02_dataset_selection/` |
| 03 | Ingestion, validation, frozen splits | Approved | 2026-11-24 | `reports/validation_summary.md`; `learning/spec03_validation_and_splits/` |
| 04 | Robot config and compatibility | Approved | 2026-11-24 | `reports/compat_libero_panda.md`, `reports/compat_so101_follower.md`; `learning/spec04_embodiment_and_compatibility/` |
| 05 | Baseline evaluation | Offline done; **rollouts pending (Kaggle)**; awaiting approval | 2026-11-24 | `results/baseline/`; `learning/spec05_baseline_evaluation/` |
| 06 | Fine-tune | Not started | | |
| 07 | Demo-count experiment | Not started | | |
| 08 | Outcome predictor (extension) | Not started | | |
| 08B | Control layer (optional) | Not started | | |
| 09 | Planner interface (extension) | Not started | | |
| 10 | Dashboard | Not started | | |
| 11 | Integration, docs, demo | Not started | | |

## 2. Environment snapshot (Spec 00) [measured]

| Item | Value |
|---|---|
| Machine | MacBook Air, Apple M1 (8 cores: 4 performance + 4 efficiency) |
| OS | macOS 15.6 (24G84), arm64 |
| RAM | 8.0 GiB unified memory; swap 7.5 GB of 8.2 GB already in use at inspection time |
| GPU | Apple M1, 7-core GPU, Metal 3. No CUDA. `torch.backends.mps.is_available()` = True (Spec 01) |
| Free disk | 13 GiB of 228 GiB (94% used) |
| Python | 3.9.6 (system), 3.10.2, 3.11.15, 3.12.15 (uv), 3.13.5 to 3.13.9; `uv` and `conda` available |
| ffmpeg | 9.1 via Homebrew (installed Spec 01) |
| Git | Default branch `main`; first commit holds `PROJECT_STATUS.md` |
| External drive `/Volumes/ANOUSHKA` | 59 GiB USB, **exFAT**. **No longer used** (Spec 02, decision 13). Still holds the old copies: `robotboot/hf_home` (2.8 GB) and `robotboot/RobotBootData.sparsebundle` (2.9 GB, contains one corrupted blob) |
| Working storage | `~/.cache/robotboot/hf_home` on the internal disk: model 2.7 GB + LIBERO-Object 0.57 GB; 6.5 GiB free afterwards (Spec 02) |

## 3. Package versions
Source of truth: `uv.lock`; snapshot in `docs/env_versions.txt` [measured].

| Package | Version |
|---|---|
| python | 3.12.15 |
| lerobot | 0.7.0 (extra `smolvla`) |
| torch / torchvision | 2.15.0 / 0.29.2 |
| transformers | 5.22.2 |
| accelerate | 1.16.0 |
| huggingface-hub | 2.4.0 |
| torchcodec / av | 0.17.0 / 15.1.0 (added Spec 02) |
| datasets / pyarrow | 5.2.0 / 26.0.1 (added Spec 02) |
| ffmpeg | 9.1 (system) |
| pytest | 9.2.0 |
| pydantic | 2.14.4 (already a LeRobot dependency; declared explicitly in Spec 04, no lock version change) |

## 4. Model and dataset revisions

| Artifact | Repo id | Hub revision (commit) | Recorded in |
|---|---|---|---|
| Pretrained checkpoint | `lerobot/smolvla_base` | `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6` | `configs/checkpoint.yaml` |
| VLM backbone | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` | `4cde9d208e19519c36917aa170fffc7e381aa0ad` | `configs/checkpoint.yaml` |
| Dataset | `lerobot/libero` (LIBERO-Object: episodes 807–1260) | `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4` | `configs/dataset.yaml` |
| Splits (frozen 2026-11-24) | seed 0, per-task 5 test / 3 val | SHA-256 `dce7b895bc5b042b…` | `splits.json` |

## 5. Decisions and why

| # | Spec | Decision | Reason |
|---|---|---|---|
| 1 | 00 | Repo layout = SPEC_00 §7 plus `results/`, gitignored `outputs/`, `robotboot/repro.py`, `pyproject.toml`/`uv.lock`/`SETUP.md`; `splits.json` at repo root | Specs 05–07 write to `results/`; checkpoints too large for git; one shared seeding/version helper |
| 2 | 00 | Keep `robotboot/dynamics/` (in SPEC_00, missing from the project rules) | SPEC_00 §7 is the more specific source |
| 3 | 00 | Default branch `main` | User choice |
| 4 | 00 | ~~Storage: HF cache on `/Volumes/ANOUSHKA`~~ **superseded by decision 13** | User chose option 1 at the time |
| 5 | 00 | Cloud GPU for training (Specs 06–07): Kaggle Notebooks (free tier) | User choice. Free weekly GPU quota and background sessions suit 12+ runs. Exact quota, GPU type and session limits to be verified before relying on them |
| 6 | 01 | `lerobot==0.7.0` from PyPI (not a git clone), Python 3.12, uv project with `uv.lock` | Latest release (2026-11-05); requires Python ≥3.12; PyPI pin is enough since we wrap rather than modify LeRobot |
| 7 | 01 | System ffmpeg via brew | v0.7.0 `installation.mdx`: system ffmpeg supported with torch ≥2.10 (we have 2.15) |
| 8 | 01 | Pin the backbone by loading it from a local snapshot at a fixed commit (`robotboot/model.py`) | SmolVLA names the backbone without a revision (`configuration_smolvla.py:85`), so it would otherwise follow the Hub's latest |
| 9 | 01 | Load processors from the checkpoint, overriding only device (mps/cpu) and tokenizer path | They were saved with `device: cuda`; overrides are validated by LeRobot, so typos raise errors |
| 10 | 01 | Spec 01 inference uses synthetic, clearly labeled input | No dataset chosen yet (Spec 02) |
| 11 | 01 | `learning/specNN_*/README.md` written after every spec | User request: notes on what was done, background and concepts |
| 12 | 02 | Added `lerobot[dataset]` extra (torchcodec 0.17.0, av 15.1.0, datasets 5.2.0, pyarrow 26.0.1) and `matplotlib` 3.11.2 | Read dataset metadata/parquet, decode video, plots |
| 13 | 02 | **Working storage moved to the internal disk** (`~/.cache/robotboot/hf_home`, set in `scripts/env.sh`); model re-downloaded at pinned commits and SHA-256-verified | On ANOUSHKA: (a) exFAT `._` twins break LeRobot's parquet glob; (b) an APFS sparse bundle on the drive fixed that, but a copy into it silently corrupted the 906 MB checkpoint (bytes differ from offset 713,150,467; a second copy was fine), and writes ran at ~0.8–2.3 MB/s [measured]. User delegated the choice and asked to keep GB low |
| 14 | 02 | **Option B: `lerobot/libero`, LIBERO-Object suite (task_index 20–29, episodes 807–1260)** | User preferred LIBERO, small downloads, and alignment with Neuromorphic (YC S26, embodiment-agnostic robot brain). It's a new embodiment (Panda, delta-EEF actions) vs SO-100 pretraining; sim success rates are possible; 565 MB; most demos/task (42–50) of the 4 suites. Suites identified by task text + contiguous episode ranges |
| 15 | 02 | Demo-count conditions become **per task: 0/5/10/25/max-common (≈34)**; 50 per task is infeasible | 42–50 demos per task minus ~5 test + 3 val. Final numbers set in Spec 03 (splits) and pre-registered in Spec 07 |
| 16 | 02 | Video timestamp audit picks frames exactly as LeRobot's loader does (`round(t·fps)`) | A first version using "frame displayed at t" reported 0.1 s offsets that were float32-rounding artifacts of the method, not data problems |
| 17 | 03 | 18 rules: Spec 03's 14 plus E08 (video misaligned/dropped → ERROR), E09 (task outside suite), E10 (broken episode boundary), W08 (non-binary gripper) | E08: LeRobot's loader raises on any frame beyond 1e-4 s, so a dropped/misaligned frame is fatal for training, not a "small allowed count". E09/E10/W08 guard facts measured in Spec 02 |
| 18 | 03 | Timing tolerance = LeRobot's own `tolerance_s` (1e-4 s); outlier rules use median/MAD modified z > 3.5 **within each task** | Flag exactly what LeRobot would reject; task lengths differ (medians 128–158 frames) |
| 19 | 03 | Video sync checks **every** frame of both cameras (133,968), not a sample | Takes ~70 s on the M1 [measured] |
| 20 | 03 | **Frozen split:** per task 5 test + 3 val, rest train; seed 0; split by episode (no session metadata in LIBERO); near-duplicate groups kept in one split; ERROR episodes excluded. Result 374 / 30 / 50 | Per-task stratification matches the per-task demo-count experiment. **Max feasible demo count = 34 per task** (task 28 has 34 train episodes) |
| 21 | 03 | Warned episodes (W03 retries, W04 z-saturation) stay in train/val/test | Warnings are review items, not defects; frame strips show W03 = re-grasp retries, W04 = teleop device saturating at 0.9375 |
| 28 | 05 | Baseline uses **train-split MEAN_STD stats** passed as processor overrides (`load_policy_for_robot`), identical for every later checkpoint | Checkpoint has no state/action stats; `make_pre_post_processors(dataset_stats=...)` is ignored for pretrained SmolVLA processors, so stats go through `normalizer_processor`/`unnormalizer_processor` overrides (LeRobot keeps explicit stats over saved state). Verified: mean+std state -> 1.0, zero output -> train mean |
| 29 | 05 | Offline protocol frozen (`metrics_version 1`): H 50, stride 10, batch 4, per-point seeded noise, mask past episode end, episode-weighted MAE/MSE in normalized + raw space | Batch size changes predictions by up to 0.007 raw (floating point) [measured], so it is fixed too |
| 30 | 05 | Context reference: constant train-mean action predictor scored on the same points | Shows whether a model beats "do nothing informed" |
| 31 | 05 | Rollout protocol v1: libero_object 10 tasks x 10 episodes, start_seed 0, 256x256 render (LeRobot default 360), 20 Hz, chunks of 50 open-loop; reuse LeRobot `eval_policy_all`; Linux-only `sim` extra (`lerobot[libero]`) added to pyproject (lock: +585 lines, no existing version changed) | Matches training images and Spec 04 timing; LeRobot's evaluator unchanged |
| 22 | 04 | **1 dataset frame = 1 LIBERO control step at 20 Hz**; the `fps: 10` label is a converter artifact. Execute one predicted action per sim step; a 50-action chunk = 2.5 s of sim time | Data = OpenVLA's step-by-step replay with no-ops removed (500 → 454 LIBERO-Object demos = our count, arXiv 2406.09246); 0 no-op frames measured; openpi converter writes `fps=10`; LeRobot sim `fps=20` "must match robosuite's control_freq" (`envs/configs.py:470`); longest demo 254 frames = LeRobot's "254 steps" (`libero.py:136`) |
| 23 | 04 | Robot configs carry provenance per value (documented / measured / unknown); unknown values must be empty; checks on unknowns return UNKNOWN | Spec 04 pitfall: never report PASS on missing information |
| 24 | 04 | Verdict per use case: fine-tune on this dataset / zero-shot pretrained / deploy on robot | One robot can be fine-tunable but not zero-shot usable (Robot A), or match the model prior but not the data (Robot B) |
| 25 | 04 | Robot B = SO-101 follower (`IlyaGusev/so101_pick_gum` metadata + LeRobot `so_follower` source) | Documented LeRobot arm and SmolVLA's pretraining family: shows a robot that fits the model but not our data |
| 26 | 04 | Spec 06 must declare true policy features via `robotboot/embodiment/adapter.py` (state (8,), action (7,), camera1/2) | `make_policy` keeps the checkpoint's input features (state (6,)), so saved configs would misdescribe the robot (`factory.py:338-341`, measured) |
| 27 | 04 | Panda joint limits and finger limits marked unknown | The sim arm's limits live in robosuite's model (not installed); hardware datasheet values would not prove the sim's |

## 6. Open issues

| # | Opened | Issue | Status |
|---|---|---|---|
| 1 | Spec 00 | Storage: internal disk has 13 GiB free; ANOUSHKA drive has 2.3 GiB free and is exFAT. Env + checkpoint + backbone ≈ 5–7 GB [estimated] | Resolved 2026-11-24: ANOUSHKA now 39 GiB free [measured, `df -h`] |
| 2 | Spec 00 | No CUDA; 8 GiB RAM already swapping. Training in Specs 06–07 will run on Kaggle; step budget set from the Spec 06 smoke-test timing | Decided (Kaggle); limits to verify |
| 3 | Spec 01 | **Checkpoint ships no normalization stats for `observation.state`/`action`** | Resolved (Spec 05, decision 28): train-split stats `results/stats/train_stats.json` via processor overrides |
| 4 | Spec 01 | Camera slot semantics (`camera1..3` = which views?) not documented in the checkpoint | Decided (Spec 04): third-person → camera1, wrist → camera2, following the LeRobot v0.7.0 SmolVLA docs example; the checkpoint still does not document it |
| 5 | Spec 01 | Instructions over 48 tokens are truncated silently | Resolved for LIBERO-Object: 11–13 tokens (Spec 02) |
| 6 | Spec 01 | Inference ≈1.15 s per 50-step chunk on MPS; at 30 fps a chunk covers 1.67 s | Note for Spec 05 compute and 08B |
| 7 | Spec 02 | **exFAT drive breaks LeRobot datasets**: macOS writes a `._<name>` twin (stores `com.apple.provenance`) next to every file; LeRobot globs `*/*.parquet` (`datasets/io_utils.py:76`) and Python's pathlib glob matches these hidden files [measured on ANOUSHKA] | Resolved: storage moved to the internal disk (decision 13). User may delete the old copies on ANOUSHKA |
| 8 | Spec 02 | PyAV bundles its own ffmpeg libs (libavdevice 61) while TorchCodec uses Homebrew ffmpeg 9.1 (libavdevice 63); macOS warns of duplicate classes when both load | Monitored: TorchCodec decoded 10,756 sampled frames + all plotted frames without error [measured]; warning persists |
| 9 | Spec 02 | No candidate with ≥70 episodes from the SmolVLA authors | Resolved by decision 14 |
| 10 | Spec 02 | Dataset labeled 10 fps; LeRobot's LIBERO sim steps at 20 Hz | Resolved (Spec 04, decision 22): 1 frame = 1 control step |
| 11 | Spec 02 | Sim flips images (`libero.py:58`); dataset frames look upright. Same orientation as sim? | Open: check when the sim runs (Kaggle, Spec 05) |
| 12 | Spec 02 | LIBERO rollouts need Linux; headless rendering on Kaggle unverified | **Open: rollout script + Kaggle steps ready (`kaggle/README.md`), not yet run.** Needs the user to run it on Kaggle |
| 13 | Spec 02 | `meta/stats.json` covers all 1,693 episodes (incl. future test episodes) | Resolved: train-only stats (374 episodes, 55,104 frames), tied to `splits.json` by SHA-256 |
| 14 | Spec 03 | 109 episodes hold an action dim (mostly z) at the device max 0.9375 for ≥ 1 s (W04); 4.6 % of all frames sit exactly at 0.9375 | Kept. Note for Spec 06: the policy will learn saturated z commands |
| 15 | Spec 03 | No session metadata: consecutive demos may be correlated, so test leakage via "similar" (not duplicate) demos cannot be ruled out. Nearest-neighbour check found no near-duplicates (min distance 0.34 vs median 0.535) | Documented residual risk |
| 16 | Spec 03 | Validation checks timing/decodability, not image content (black/frozen/occluded frames) | Known limit; frame strips spot-checked |
| 17 | Spec 04 | **Zero-shot SmolVLA on LIBERO is structurally invalid**: delta-eef actions vs the joint-position prior (M7), and LIBERO's gripper is action column 6, which the pretrained head outputs as ~0.01 (padding slot) [measured] | Spec 05 baseline must report this as expected, not as a surprise |
| 18 | Spec 04 | State/action ordering cannot be confirmed from the dataset (placeholder names); config uses LeRobot's `conventions()` names | Human review (R3a/R3b UNKNOWN) |
| 19 | Spec 04 | Pretrained action units unknown (M8) | Normalize with train-split stats (Spec 05/06) |
| 20 | Spec 05 | The Mac swaps heavily (7.0 of 8.2 GB swap used): batched eval ran at 2.0 s/chunk vs 0.87 s isolated latency; a full test eval takes ~26 min | Eval for Specs 06-07 can also run on Kaggle (same script, `--device cuda`) |

## 7. Not yet demonstrated

- Action values in physical units (normalization still open). Inference on real frames ran in Spec 04 (shapes only).
- LIBERO simulation running anywhere (Mac can't; Kaggle untested).
- Any training or task success (no rollout has run yet). Offline baseline metrics exist (Spec 05).

## 8. Measured results
_Only measured numbers, each with the file it came from._

| What | Value | File |
|---|---|---|
| SmolVLA params total / trainable by default | 450,046,176 / 99,880,992 (22.2%) | `docs/param_counts.json` |
| Inference latency, MPS, batch 1, 50-step chunk (warm) | p50 1.155 s, p95 1.189 s (cold first call 1.85 to 3.88 s) | `docs/latency_baseline.json` |
| MPS memory after load | 0.92 GB allocated; process peak footprint 2.6 GB | Spec 01 trial load (`/usr/bin/time -l`) |
| LIBERO-Object subset | 454 episodes, 66,984 frames, 10 tasks (42–50 eps each), lengths 114/146/254 frames | `reports/dataset_inspection.json` |
| Timestamp / video sync | 0 non-monotonic episodes; max interval error 1.5 µs; max video offset 7.6e-7 s (5,378 sampled frames per camera) | `reports/dataset_inspection.json` |
| Action semantics | corr(action, Δstate) 0.93/0.99/0.97 (dims 0–2); gripper ±1, +1 = close | `reports/dataset_inspection.json` |
| Validation (18 rules) | 454/454 valid (0 ERRORs); warnings only: W03 22 episodes, W04 109 episodes (128 distinct) | `reports/validation_summary.md` |
| Video sync, all frames | 66,984 frames per camera; max offset 7.63e-7 s; 0 over 1e-4 s; 0 segment/table length mismatches | `reports/validation_report.json` |
| Frozen split | train 374 / val 30 / test 50 / excluded 0; train per task 34–42 → max 34 demos per task | `splits.json` |
| Corruption tests | 35 passed (each injected corruption caught by the expected rule and severity) | `tests/test_validation.py`, `tests/test_splits.py` |
| Compatibility, Robot A (LIBERO Panda) vs dataset | 16 PASS / 4 NEEDS_MAPPING / 4 UNKNOWN / 2 FAIL (M7, M10: zero-shot only). Fine-tune: needs review of ordering (R3a/b); zero-shot: blocked | `reports/compat_libero_panda.md` |
| Compatibility, Robot B (SO-101) vs dataset | 8 PASS / 4 NEEDS_MAPPING / 4 UNKNOWN / 10 FAIL. Fine-tune blocked by R0, R1, R2, R4, R5a, R5b, R6, R8, R9 | `reports/compat_so101_follower.md` |
| Padding probe (real frames, pretrained weights) | state (2,8)→(2,32), action (2,50,7)→(2,50,32), pad columns zero; loss on 7 dims; 45/50 steps masked near episode end; output |mean| dims 6–9 ≈ 0.006–0.010 | `docs/padding_probe.json` |
| Baseline offline, pretrained SmolVLA, TEST (50 eps, 764 chunks, seed 0) | MAE normalized **1.091** (pooled 1.096), raw **0.352**; MSE normalized 1.938, raw 0.285; per-episode normalized MAE 0.925-1.782 (median 1.064) | `results/baseline/metrics.json` |
| Reference: constant train-mean action, same points | MAE normalized **0.744**, raw 0.277; the pretrained model is WORSE than this reference | `results/baseline/metrics.json` |
| Baseline gripper | predicted ~constant +0.07 (raw); sign agreement 0.621 = identical to the constant reference | `results/baseline/metrics.json`, `reports/figures/baseline/pred_vs_gt_ep*.png` |
| Noise floor (3 test eps x 5 seeds) | normalized MAE std 0.0055, range 0.0134; seed 0 reproduced the main run exactly | `results/baseline/metrics.json` |
| Latency, real frames, MPS batch 1 (warm) | p50 0.873 s, p95 0.880 s per 50-step chunk | `results/baseline/metrics.json` |
| Rollouts | **not run** (Linux/Kaggle pending) | — |

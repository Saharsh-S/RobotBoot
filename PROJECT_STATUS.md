# PROJECT_STATUS — RobotBoot

_Last updated: 2026-12-08 (Spec 07: 12/12 runs trained + offline-evaluated, rollouts 9/12, last 3 queued for the 2026-12-11 Kaggle quota reset; Specs 06, 08–10 complete; Spec 11 waiting only on those rollouts)_

Every number in this file is labeled **[measured]**, **[estimated]** or **[illustrative]**.

---

## 1. Spec progress

| Spec | Title | Status | Date | Report |
|---|---|---|---|---|
| 00 | Rules, context, plan | Approved | 2026-11-24 | in chat |
| 01 | Environment and model check | Approved | 2026-11-24 | in chat |
| 02 | Dataset selection (A/B decision) | Approved (Option B: LIBERO-Object) | 2026-11-24 | in chat |
| 03 | Ingestion, validation, frozen splits | Approved | 2026-11-24 | `reports/validation_summary.md` |
| 04 | Robot config and compatibility | Approved | 2026-11-24 | `reports/compat_libero_panda.md`, `reports/compat_so101_follower.md` |
| 05 | Baseline evaluation | Done: offline (2026-11-24) + rollouts 0/100 (Kaggle, 2026-12-03) | 2026-12-03 | `results/baseline/` |
| 06 | Fine-tune | **Done.** Recipe v2, 6,000 steps on a Kaggle T4, best-val step 2,000; offline test + rollouts 41/100 | 2026-12-03 | `reports/baseline_vs_finetuned.md`; `docs/training_recipe.md` |
| 07 | Demo-count experiment | **12/12 runs trained and evaluated offline; rollouts 9/12** (n05_s1, n10_s1, n34_s1 pushed automatically after the 2026-12-11 00:05 UTC quota reset). Aggregated; report written with offline interpretation final, sim-success interpretation provisional | 2026-12-08 | `reports/demo_efficiency.md`, `experiments/demo_efficiency/{results,summary}.csv`, `analysis.md` |
| 08 | Outcome predictor (extension) | **Done** (run while Spec 07 waits for GPU time; uses no Spec 07 output) | 2026-12-03 | `reports/outcome_predictor.md` |
| 08B | Control layer (optional) | **Done** (offline, saved predictions; independent of Spec 07) | 2026-12-03 | `reports/timing_budget.md`, `reports/control_layer.md` |
| 09 | Planner interface (extension) | **Done** (offline replay on recorded test episodes; deterministic planner run; LLM planner tested with stubs only) | 2026-12-03 | `reports/planner_trace.md`, `docs/skills.md` |
| 10 | Dashboard | **Done** (demo-efficiency section shows 'not yet run' until Spec 07 results land) | 2026-12-03 | `app/main.py` |
| 11 | Integration, docs, demo | **In progress.** Done: `scripts/run_pipeline.py --quick/--full`, fresh-copy check, `docs/architecture.md`, `docs/demo_script.md`, `scripts/demo_corruption.py`, README "What is and is not demonstrated", consistency audit of all measured numbers so far (2 fixes), full suite 164 passed. Waiting on Spec 07 for `reports/demo_efficiency.md` and the final audit | 2026-12-03 | `docs/demo_script.md` |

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
| streamlit | 1.68.0 (added Spec 10) |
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
| 11 | 01 | Per-spec study notes written after every spec (kept locally, not in the repo) | User request: notes on what was done, background and concepts |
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
| 32 | 06 | Train with LeRobot's own loop (`lerobot_train.train`), swapping four seams for the run: datasets (our train/val split), state/action stats (train only), input features (adapter), tokenizer (pinned backbone) | LeRobot's default split takes the last episodes per task and its stats include test episodes (`datasets/factory.py:226`, `lerobot_train.py:666`); everything else (loss, optimizer, scheduler, checkpointing) stays LeRobot's |
| 33 | 06 | Recipe v1: SmolVLA preset (AdamW lr 1e-4, cosine with warmup, auto-scaled to the run length), batch 32, 6,000 steps (≈3.5 epochs), val loss every 500 steps on all 30 val episodes, checkpoint every 1,000, best = lowest val loss among saved checkpoints | `docs/training_recipe.md`; step count lowered automatically if the Kaggle timing test projects > 4 h |
| 34 | 06 | Offline test eval of fine-tuned checkpoints runs on the Mac (MPS) | Keeps EvalConfig identical to the baseline (device, batch 4, seed 0) |
| 35 | 06 | Comparison rule: "better/worse" only if the paired per-episode 95 % bootstrap CI excludes 0 AND \|Δ\| > 2 × noise floor | `docs/metrics.md` "Comparing runs"; guards against both episode sampling and flow-matching noise |
| 36 | 07 | Pre-registered design: N ∈ {0,5,10,25,34} demos per task, 3 nested chains (seeds 0–2; train seed 1000 + chain), Spec 06 recipe and step count for all, best-val checkpoint, train-split stats, rollouts for every run, secondary random-vs-diversity comparison not run | `experiments/demo_efficiency/config.yaml`; 12 runs is the most a free GPU quota can plausibly hold |
| 37 | 07 | Normalization stats = whole train split for every condition (not per subset) | The frozen eval harness normalizes with these stats; training must match. Listed as a threat to validity |
| 38 | 07 | Report claims a difference between conditions only when min–max ranges over chains don't overlap | n = 3 per condition: ranges, not significance tests |
| 39 | 06 | **Recipe v2** = v1 with precision changed only: cast the policy to float32, train with fp16 autocast + loss scaling | v1 (bf16, no AMP) measured 9.2 s/step on a T4 (≈15 h); v2 2.0 s/step with matching 30-step losses. Decided on speed alone before any full run or test number. Spec 07 config updated to v2 before its first run |
| 40 | 06 | Fine-tuned checkpoints are evaluated (offline and rollouts) in SmolVLA's native bf16 | The loader builds the model in bf16 and copies the fp32 weights in, like the baseline; max rounding 2.4e-4 [measured] |
| 41 | 06 | `force_cache_sync=True` when training builds its datasets | LeRobot 0.7.0 crashes (ValueError, not caught) when the local cache holds some parquet files but none for the requested episodes (happened after a rollout) |
| 43 | 08 | Spec 08 done while Spec 07's Kaggle runs train | Spec 08 reads only the dataset and splits, never Spec 07 results; the specs' order is kept for anything that depends on Spec 07 |
| 44 | 08 | Forward models predict Δs from (s_t, a_t) plus optional history h=1 (a_{t-1}, Δs_{t-1}); h chosen on validation; no (a − s) feature | Measured: action/Δstate correlation peaks one frame later for x/y; actions are deltas, so a − s is meaningless |
| 45 | 08 | Two detection thresholds from validation: max-F1 on corrupted val copies, and 1 % false alarms on clean val steps | The max-F1 threshold flags ~17 % of clean test steps [measured]: unusable as a monitor; the 1 % point is what Spec 09 may use |
| 46 | 08B | Shim clamps to the documented action bounds [−1, 1]; joint clamp disabled (limits unknown); rate limit = 99.5th pct of train |Δa| on dims 0–5; gripper excluded from rate limit and EMA | Commands are delta-eef + binary gripper; limiting the gripper would only delay grasp/release |
| 47 | 08B | Executed stream = chunks at frames 0, 50, 100… run back to back (protocol v1); temporal ensembling uses the saved 10-step chunk spacing | Matches the rollout protocol; only chunks every 10 frames were saved by the Spec 05 eval |
| 48 | 09 | Closed vocabulary: System 2 may emit only the 10 dataset task strings (`configs/skills.yaml`, generated from dataset meta); System 1 refuses anything else | The policy was fine-tuned on exactly these strings; other phrasing is unmeasured |
| 49 | 09 | Subtask postcondition uses `release_commanded` (last gripper command = open), not `gripper_open` | Measured: 19.3 % of successful train demos end before the fingers pass the open threshold; 99.7 % end with the open command. Found by the first replay, where `gripper_open` failed on recorded successes |
| 50 | 09 | Object conditions (`object_visible`, `object_grasped`, `object_in_basket`) are UNVERIFIABLE; best subtask status is VERIFIED_PARTIALLY | No object or scene state in the data; a closed gripper may be empty |
| 51 | 09 | LLM planner implemented behind the same interface but run only with scripted stand-ins (tests + one labeled trace entry) | No local model or API key is set up; sending prompts to an outside service was not requested. Validation, one retry and fallback are tested |
| 52 | 10 | Dashboard reads only registered artifacts (`app/artifacts.py`); Spec 06 training records (losses, selection, plan, manifest) copied from `outputs/finetune_full/` into `results/finetune_full/training/` | Spec 10: every displayed number must come from results/, reports/ or experiments/; `outputs/` is gitignored |
| 53 | 10 | Added `streamlit==1.68.0` (`uv add`; lock +184 lines, no existing version changed) | Dashboard stack named in the project rules |
| 54 | 10 | `test_checkpoint_reload_gives_identical_predictions` falls back to the Spec 06 checkpoint when the Mac smoke checkpoints are absent | Smoke checkpoints (2.5 GB) deleted to free disk for Spec 07 downloads; the reload test needs any saved fine-tuned checkpoint |
| 55 | 07 | Report = generated tables/figures (`scripts/aggregate_demo_efficiency.py`) + hand-written `experiments/demo_efficiency/analysis.md` appended to it; extra figure `val_loss_curves.png`; per-run rollout table with Wilson CIs | Re-running the script after the last rollouts regenerates every number; only the analysis text is edited by hand. The extra figure is a view of logged data, not a new experiment |
| 42 | 07 | Two Spec 07 runs per Kaggle session, one per T4 (`RUN_IDS "a|b"`) | Measured: 2.0 and 2.2 s/step side by side (no slowdown), identical losses; halves GPU-hours. Recipe and seeds unchanged |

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
| 12 | Spec 02 | LIBERO rollouts need Linux; headless rendering on Kaggle unverified | Resolved (2026-12-03): rollouts run on Kaggle T4 with EGL (protocol v1): pretrained 0/100, fine-tuned 41/100 |
| 13 | Spec 02 | `meta/stats.json` covers all 1,693 episodes (incl. future test episodes) | Resolved: train-only stats (374 episodes, 55,104 frames), tied to `splits.json` by SHA-256 |
| 14 | Spec 03 | 109 episodes hold an action dim (mostly z) at the device max 0.9375 for ≥ 1 s (W04); 4.6 % of all frames sit exactly at 0.9375 | Kept. Note for Spec 06: the policy will learn saturated z commands |
| 15 | Spec 03 | No session metadata: consecutive demos may be correlated, so test leakage via "similar" (not duplicate) demos cannot be ruled out. Nearest-neighbour check found no near-duplicates (min distance 0.34 vs median 0.535) | Documented residual risk |
| 16 | Spec 03 | Validation checks timing/decodability, not image content (black/frozen/occluded frames) | Known limit; frame strips spot-checked |
| 17 | Spec 04 | **Zero-shot SmolVLA on LIBERO is structurally invalid**: delta-eef actions vs the joint-position prior (M7), and LIBERO's gripper is action column 6, which the pretrained head outputs as ~0.01 (padding slot) [measured] | Spec 05 baseline must report this as expected, not as a surprise |
| 18 | Spec 04 | State/action ordering cannot be confirmed from the dataset (placeholder names); config uses LeRobot's `conventions()` names | Human review (R3a/R3b UNKNOWN) |
| 19 | Spec 04 | Pretrained action units unknown (M8) | Normalize with train-split stats (Spec 05/06) |
| 20 | Spec 05 | The Mac swaps heavily (7.0 of 8.2 GB swap used): batched eval ran at 2.0 s/chunk vs 0.87 s isolated latency; a full test eval takes ~26 min | Eval for Specs 06-07 can also run on Kaggle (same script, `--device cuda`) |
| 21 | Spec 06 | Full fine-tune needs a GPU | **Closed:** Kaggle T4, 2.0 s/step, 8.9 GB peak at batch 32 [measured] |
| 22 | Spec 06 | SmolVLA loads in bfloat16; the T4 has no bf16 tensor cores | **Closed:** runs but 9.2 s/step → recipe v2 (decision 39) |
| 23 | Spec 06 | A v2 checkpoint is 1.8 GB (fp32 `model.safetensors`) [measured]; the Mac has ≈6 GB free | Only the best checkpoint is downloaded; Spec 07 checkpoints are unzipped, evaluated and deleted one at a time |
| 24 | Spec 07 | Compute: one run ≈ 4.4 h training (incl. val) + ≈ 1.4 h rollouts [measured on Spec 06]; 30 GPU-h/week | Two runs per session (decision 42): 6 sessions ≈ 6.5 h each, spread over two quota weeks |
| 25 | Spec 06 | Validation loss bottomed at step 2,500 (0.527) and rose to 0.630 by step 6,000 while train loss fell to 0.286: overfitting after ≈1.5 epochs | Best saved checkpoint (step 2,000) used. Checkpoints every 1,000 steps miss the 2,500 minimum (recipe fixed; noted, not changed) |
| 26 | Spec 06 | Fine-tuned rollout success is uneven across tasks (2/10 to 9/10) | Only 10 episodes per task; per-task numbers are noisy |
| 27 | Spec 07 | Kernel `robotboot-spec07` (n05_s0 on GPU 0, n10_s0 on GPU 1) ended in ERROR after 6.0 h: both trainings and checkpoint selections finished, but n10_s0's rollouts crashed (`MUJOCO_EGL_DEVICE_ID must be between 0 and 0, got 1`: robosuite 1.4.0 renders on EGL device int(CUDA_VISIBLE_DEVICES), NVIDIA EGL lists only visible GPUs). The failure skipped the zip step, so n05_s0's `rollouts.json` (written in the /tmp repo) was lost; only its log line survives: **26/100, 95 % CI 18.4–35.4 [measured, record lost]**. `robotboot-spec07-b` (n25_s0/n34_s0) has the same bug | Fixed in code: rollout step on GPU i>0 runs with `CUDA_VISIBLE_DEVICES="i,others"` (training unchanged); rollout results/figures written straight to /kaggle/working; zip runs even when a job fails. New `rollouts` kernel mode re-runs rollouts of the 4 s0 checkpoints from the s0 kernel outputs (protocol v1 unchanged). EGL fix verified only by a stub test on the Mac until that kernel runs. The n05_s0 re-run is also a reproducibility check against the logged 26/100. **Update 2026-12-04:** `robotboot-spec07-b` ended the same way (5.9 h): n25_s0 logged **9/100, CI 4.8–16.2 [measured, record lost]**, n34_s0 rollouts crashed on GPU 1. Kaggle refuses ERROR kernels as `kernel_sources`, so the 4 s0 checkpoints are uploaded as private datasets (`kaggle/upload_checkpoint.sh`, `EXTRA_DS`) for one rollouts-only kernel |
| 28 | Spec 07 | The issue-27 fix (`CUDA_VISIBLE_DEVICES="1,0"` for GPU 1 rollouts) did not work: in `robotboot-rollouts` v2, `-s1a` and `-s1b` (Dec 4–5) every GPU 1 rollout crashed again with `got 1`. Kaggle's NVIDIA EGL lists ONE device whatever `CUDA_VISIBLE_DEVICES` says, and robosuite takes the first index of a comma list. In `-s1a`, GPU 0's n05_s1 rollout also crashed (`Instruction "train" corresponds to no data`) while loading one episode at the same moment as the other process (shared HF datasets cache). All 4 s1 trainings + selections finished. Rollouts that did run: n05_s0 **26/100** (CI 18.4–35.4; same as the lost issue-27 log line → reproducible), n10_s0 **28/100** (CI 20.1–37.5), n25_s1 **20/100** (CI 13.3–28.9) [measured, protocol v1]. A rollout takes ≈97 min per checkpoint on a T4 | Fixed 2026-12-06 in `kaggle/kernel/run.py`: trainings run with `SKIP_ROLLOUTS=1`; then `rollouts()` rolls out on both GPUs, GPU 1 with `CUDA_VISIBLE_DEVICES=1,0` + `MUJOCO_EGL_DEVICE_ID=0` (policy on CUDA GPU 1, rendering on EGL device 0; robosuite 1.4.0 and mujoco 3.8.1 source checked: both accept it), each process with its own `HF_DATASETS_CACHE`; any run still without `rollouts.json` is retried on GPU 0 alone (the configuration that always worked). One failed rollout no longer stops the next. Stub-tested on the Mac (both paths); GPU 1 rendering on EGL 0 is unverified on hardware until s2 runs. Missing rollouts (n25_s0, n34_s0, n05_s1, n10_s1, n34_s1) go in one `rollouts` kernel from private checkpoint datasets. Spec 06 weights backed up as private dataset `robotboot-ckpt-finetune-full` and deleted locally for disk (1.7 GB free); restored 2026-12-08 from that backup, SHA-256 identical (`outputs/finetune_full_best.sha256`) |
| 29 | Spec 07 | Checkpoints every 1,000 steps (recipe v2) miss the validation minimum for small N: logged val loss is lowest at step 500 for all N = 5 runs (≈2.2 epochs) and 2 of 3 N = 10 runs, so they were scored at step 1,000 (4.4 / 2.2 epochs). Across all N the logged minimum is at ≈1.0–2.2 epochs [measured, `losses.jsonl`] | Reported as a threat to validity; pre-registered recipe not changed, nothing re-run. Next experiment (not run): epoch-matched schedule or finer cadence |
| 30 | Spec 07 | Run manifests do not record the GPU model (only `torch.cuda.is_available`); `results.csv` gpu column is empty | Kernel metadata requested `NvidiaTeslaT4` for every run (`kaggle/push_kernel.sh`); stated in the report |
| 31 | Spec 07 | Quota week of 2026-12-04: ≈28.5 of 30 GPU-h used; the 3 remaining rollouts (≈4 h) wait for the reset | Detached `outputs/kaggle_results/push_s1_rollouts_at_reset.sh` pushes `robotboot-rollouts-s1` after 2026-12-11 00:05 UTC (restarted 2026-12-08 after the previous process had ended) |

## 7. Not yet demonstrated

- Action values in physical units (normalization still open). Inference on real frames ran in Spec 04 (shapes only).
- Real-robot success of any kind: only LIBERO simulation success exists (41/100 fine-tuned).
- Spec 07 simulation success for n05_s1, n10_s1, n34_s1 (queued); the offline curve is complete.
- Fine-tuning that generalizes beyond the 10 LIBERO-Object tasks it was trained on (not tested).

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
| Rollouts, pretrained (LIBERO-Object, protocol v1, 10 eps × 10 tasks) | **0/100** success, 95 % CI [0.0, 3.7] % | `results/baseline/rollouts.json` |
| Training smoke test, Mac MPS (20 steps, batch 2, seed 1000) | ≈1.7 s/step steady state; peak footprint 3.7 GB; two runs gave identical losses; trainable 99,880,992 / 450,046,176 params; saved config has state (8,), action (7,), camera1/2 (3,256,256) | `outputs/train/smoke*` (not tracked), `docs/training_recipe.md` |
| Checkpoint reload | identical predictions for a fixed seed (test) | `tests/test_train.py` |
| Kaggle T4 training speed, batch 32 | v1 bf16 9.2 s/step; **v2 fp32 + fp16 AMP 2.0 s/step** (8.9 GB peak); fp32 no AMP 6.4; two runs side by side 2.0 / 2.2 | `docs/training_recipe.md`, `outputs/kaggle_results/` (not tracked) |
| Spec 06 full fine-tune (374 train eps, 6,000 steps, 3.48 epochs) | val loss 0.587 @500 → min 0.527 @2,500 → 0.630 @6,000; train 0.286 @6,000; selected step 2,000 (val 0.533) | `outputs/finetune_full/selection.json`, `losses.jsonl` (not tracked), `reports/figures/finetune_full/loss_curves.png` |
| Fine-tuned offline, TEST (50 eps, seed 0, same EvalConfig) | normalized MAE **0.491** (pretrained 1.091, constant reference 0.744); raw MAE 0.105; paired Δ −0.600, 95 % CI [−0.640, −0.565], 50/50 episodes better → **better**; gripper sign agreement 0.899 | `results/finetune_full/metrics.json`, `reports/baseline_vs_finetuned.md` |
| Outcome predictor, TEST Δs normalized MSE (Spec 08) | zero-change 1.051; linear h=1 0.059; MLP h=1 (2×256) **0.032**; MLP's gain is mostly the gripper fingers | `results/outcome_predictor/metrics.json` |
| Outcome predictor, anomaly AUROC on synthetic TEST corruptions (step level, pooled) | zero-change 0.50, linear 0.67, MLP **0.71**; action noise ≥ 0.98 (learned models), dropped frames ≥ 0.94 (all), offsets 0.44–0.66, frozen fingers ≈ chance | `results/outcome_predictor/metrics.json`, `reports/outcome_predictor.md` |
| Timing budget (Spec 08B), M1 MPS | p95 0.888 s per chunk = 17.8 control periods; sync dead time 26 % at n_action_steps 50; async feasible only for n ≥ 18 | `reports/timing_budget.md`, `results/control/metrics.json` |
| Execution shim on fine-tuned TEST stream (Spec 08B) | raw output outside [−1, 1] in 63.5 % of steps (gripper overshoot); EMA α 0.3: smoothness 4.2× better, +82 ms lag, tracking worse in 21/50 episodes; temporal ensembling tracking −22 % (needs inference every 0.5 s) | `reports/control_layer.md`, `results/control/metrics.json` |
| Planner replay (Spec 09), fine-tuned policy on recorded TEST observations | 5 executed subtasks (4 requests incl. 1 LLM-fallback), 2 requests rejected (out of vocabulary); 17 policy calls, per-call MAE vs recorded actions 0.043–0.137 (raw); all subtasks VERIFIED_PARTIALLY; instruction probe: right instruction lower error in 9/10 | `reports/planner_trace.md`, `results/planner/replay_summary.json` |
| Rollouts, fine-tuned step 2,000 (protocol v1) | **41/100** success, 95 % CI [31.9, 50.8] %; per task 3, 2, 5, 5, 3, 2, 2, 2, 9, 8 of 10 | `results/finetune_full/rollouts.json` |
| Spec 07 offline, TEST normalized MAE per condition (mean [min, max], 3 chains) | N=5 0.514 [0.513, 0.515]; N=10 0.506 [0.501, 0.510]; N=25 0.508 [0.485, 0.531]; N=34 0.488 [0.475, 0.497]; changes 0→5 −0.577 (lower), 5→10 −0.008 (lower, ≈1.4× noise floor), 10→25 and 25→34 no claim | `experiments/demo_efficiency/summary.csv`, `reports/demo_efficiency.md` |
| Spec 07 val − train loss at selected step | N=5 0.566, N=10 0.244, N=25 0.089, N=34 0.082 (means); logged val minimum at ≈1.0–2.2 epochs for every N | `experiments/demo_efficiency/results.csv`, `reports/figures/demo_efficiency/val_loss_curves.png` |
| Spec 07 rollouts (protocol v1, /100) | n05: 26, 33; n10: 28, 28; n25: 9, 20, 33; n34: 37, 30 (s1 runs of n05/n10/n34 pending); all condition ranges overlap | `results/demo_efficiency/*/rollouts.json` |

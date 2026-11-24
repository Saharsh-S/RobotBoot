# PROJECT_STATUS — RobotBoot

_Last updated: 2026-11-24 (Spec 01 approved; Spec 02 in progress)_

Every number in this file is labeled **[measured]**, **[estimated]** or **[illustrative]**.

---

## 1. Spec progress

| Spec | Title | Status | Date | Report |
|---|---|---|---|---|
| 00 | Rules, context, plan | Approved | 2026-11-24 | in chat |
| 01 | Environment and model check | Approved | 2026-11-24 | in chat; `learning/spec01_environment_and_model/` |
| 02 | Dataset selection (A/B decision) | In progress | 2026-11-24 | |
| 03 | Ingestion, validation, frozen splits | Not started | | |
| 04 | Robot config and compatibility | Not started | | |
| 05 | Baseline evaluation | Not started | | |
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
| External drive `/Volumes/ANOUSHKA` | 59 GiB USB, **exFAT**, 39 GiB free after cleanup; HF cache uses 2.8 GB (Spec 01) |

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
| torchcodec / av | not installed yet (needed from Spec 02: `dataset` extra) |
| ffmpeg | 9.1 (system) |
| pytest | 9.2.0 |

## 4. Model and dataset revisions

| Artifact | Repo id | Hub revision (commit) | Recorded in |
|---|---|---|---|
| Pretrained checkpoint | `lerobot/smolvla_base` | `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6` | `configs/checkpoint.yaml` |
| VLM backbone | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` | `4cde9d208e19519c36917aa170fffc7e381aa0ad` | `configs/checkpoint.yaml` |
| Dataset | | | `configs/dataset.yaml` |
| Splits | n/a | splits hash: | `splits.json` |

## 5. Decisions and why

| # | Spec | Decision | Reason |
|---|---|---|---|
| 1 | 00 | Repo layout = SPEC_00 §7 plus `results/`, gitignored `outputs/`, `robotboot/repro.py`, `pyproject.toml`/`uv.lock`/`SETUP.md`; `splits.json` at repo root | Specs 05–07 write to `results/`; checkpoints too large for git; one shared seeding/version helper |
| 2 | 00 | Keep `robotboot/dynamics/` (in SPEC_00, missing from the project rules) | SPEC_00 §7 is the more specific source |
| 3 | 00 | Default branch `main` | User choice |
| 4 | 00 | Storage: Hugging Face cache (`HF_HOME`) on `/Volumes/ANOUSHKA` once ≥10 GiB is free; Python env (`.venv`, uv cache) stays on the internal disk | User chose option 1. exFAT lacks symlinks, which venvs need; the HF cache falls back to plain copies (works, with a warning) |
| 5 | 00 | Cloud GPU for training (Specs 06–07): Kaggle Notebooks (free tier) | User choice. Free weekly GPU quota and background sessions suit 12+ runs. Exact quota, GPU type and session limits to be verified before relying on them |
| 6 | 01 | `lerobot==0.7.0` from PyPI (not a git clone), Python 3.12, uv project with `uv.lock` | Latest release (2026-11-05); requires Python ≥3.12; PyPI pin is enough since we wrap rather than modify LeRobot |
| 7 | 01 | System ffmpeg via brew | v0.7.0 `installation.mdx`: system ffmpeg supported with torch ≥2.10 (we have 2.15) |
| 8 | 01 | Pin the backbone by loading it from a local snapshot at a fixed commit (`robotboot/model.py`) | SmolVLA names the backbone without a revision (`configuration_smolvla.py:85`), so it would otherwise follow the Hub's latest |
| 9 | 01 | Load processors from the checkpoint, overriding only device (mps/cpu) and tokenizer path | They were saved with `device: cuda`; overrides are validated by LeRobot, so typos raise errors |
| 10 | 01 | Spec 01 inference uses synthetic, clearly labeled input | No dataset chosen yet (Spec 02) |
| 11 | 01 | `learning/specNN_*/README.md` written after every spec | User request: notes on what was done, background and concepts |

## 6. Open issues

| # | Opened | Issue | Status |
|---|---|---|---|
| 1 | Spec 00 | Storage: internal disk has 13 GiB free; ANOUSHKA drive has 2.3 GiB free and is exFAT. Env + checkpoint + backbone ≈ 5–7 GB [estimated] | Resolved 2026-11-24: ANOUSHKA now 39 GiB free [measured, `df -h`] |
| 2 | Spec 00 | No CUDA; 8 GiB RAM already swapping. Training in Specs 06–07 will run on Kaggle; step budget set from the Spec 06 smoke-test timing | Decided (Kaggle); limits to verify |
| 3 | Spec 01 | **Checkpoint ships no normalization stats for `observation.state`/`action`** (only `so100*.buffer.action.*`), so normalize/unnormalize are silent no-ops; outputs are not in joint units | Open: decide stats source in Spec 05/06 (train-split stats); see `docs/model_io.md#normalization` |
| 4 | Spec 01 | Camera slot semantics (`camera1..3` = which views?) not documented in the checkpoint | Open: resolve in Spec 02/04 |
| 5 | Spec 01 | Instructions over 48 tokens are truncated silently | Open: check dataset task lengths in Spec 02/03 |
| 6 | Spec 01 | Inference ≈1.15 s per 50-step chunk on MPS; at 30 fps a chunk covers 1.67 s | Note for Spec 05 compute and 08B |

## 7. Not yet demonstrated

- Inference on real robot data (only synthetic input so far); action values in physical units.
- Video decoding (TorchCodec not installed yet).
- Any training, dataset, evaluation metric or task success.

## 8. Measured results
_Only measured numbers, each with the file it came from._

| What | Value | File |
|---|---|---|
| SmolVLA params total / trainable by default | 450,046,176 / 99,880,992 (22.2%) | `docs/param_counts.json` |
| Inference latency, MPS, batch 1, 50-step chunk (warm) | p50 1.155 s, p95 1.189 s (cold first call 1.85 to 3.88 s) | `docs/latency_baseline.json` |
| MPS memory after load | 0.92 GB allocated; process peak footprint 2.6 GB | Spec 01 trial load (`/usr/bin/time -l`) |

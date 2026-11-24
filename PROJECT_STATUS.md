# PROJECT_STATUS — RobotBoot

_Last updated: 2026-11-24 (Spec 00 approved)_

Every number in this file is labeled **[measured]**, **[estimated]** or **[illustrative]**.

---

## 1. Spec progress

| Spec | Title | Status | Date | Report |
|---|---|---|---|---|
| 00 | Rules, context, plan | Approved | 2026-11-24 | in chat |
| 01 | Environment and model check | Not started | | |
| 02 | Dataset selection (A/B decision) | Not started | | |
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
| GPU | Apple M1, 7-core GPU, Metal 3. No CUDA. MPS availability not yet checked in torch (Spec 01) |
| Free disk | 13 GiB of 228 GiB (94% used) |
| Python | 3.9.6 (system), 3.10.2, 3.11.15, 3.12.15 (uv), 3.13.5 to 3.13.9; `uv` and `conda` available |
| ffmpeg | Not installed |
| Git | Default branch `main`; first commit holds `PROJECT_STATUS.md` |
| External drive `/Volumes/ANOUSHKA` | 59 GiB USB, **exFAT**, **2.3 GiB free (97% used)** (`df -h`, `diskutil info`) |

## 3. Package versions
_Filled in at Spec 01 from the lockfile._

| Package | Version |
|---|---|
| python | |
| torch | |
| lerobot | |
| transformers | |
| torchcodec / av | |
| ffmpeg | |

## 4. Model and dataset revisions

| Artifact | Repo id | Hub revision (commit) | Recorded in |
|---|---|---|---|
| Pretrained checkpoint | `lerobot/smolvla_base` | | `configs/checkpoint.yaml` |
| Dataset | | | `configs/dataset.yaml` |
| Splits | n/a | splits hash: | `splits.json` |

## 5. Decisions and why

| # | Spec | Decision | Reason |
|---|---|---|---|
| 1 | 00 | Repo layout = SPEC_00 §7 plus `results/`, gitignored `outputs/`, `robotboot/repro.py`, `pyproject.toml`/`uv.lock`/`SETUP.md`; `splits.json` at repo root | Specs 05–07 write to `results/`; checkpoints too large for git; one shared seeding/version helper |
| 2 | 00 | Keep `robotboot/dynamics/` (in SPEC_00, missing from the project rules) | SPEC_00 §7 is the more specific source |
| 3 | 00 | Default branch `main` | User choice |
| 4 | 00 | ANOUSHKA drive NOT used for env/cache/data (pending user action) | Only 2.3 GiB free, less than internal disk; exFAT lacks symlinks (uv venvs, HF cache rely on them) and macOS writes `._*` AppleDouble files on it |

## 6. Open issues

| # | Opened | Issue | Status |
|---|---|---|---|
| 1 | Spec 00 | Storage: internal disk has 13 GiB free; ANOUSHKA drive has 2.3 GiB free and is exFAT. Env + checkpoint + backbone ≈ 5–7 GB [estimated] | Open: user to free space or provide an APFS-formatted drive |
| 2 | Spec 00 | No CUDA; 8 GiB RAM already swapping. Training in Specs 06–07 likely needs a free cloud GPU (Kaggle / Colab), limits to verify | Open: decide after Spec 06 smoke test |

## 7. Not yet demonstrated

- Nothing has been demonstrated yet: no environment, model load, data, or results.

## 8. Measured results
_None yet. Only measured numbers go here, each with a path to the file it came from._

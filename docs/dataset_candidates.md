# Spec 02 — Dataset candidates (metadata-only inspection)

> ## Decision (2026-11-24): **Option B, `lerobot/libero`, LIBERO-Object suite only**
> The user preferred LIBERO, a small download, and alignment with Neuromorphic (YC S26), which builds an
> "embodiment-agnostic brain that makes robots fast to deploy". Why this fits:
> - **New embodiment:** SmolVLA was pretrained on SO-100 arms with absolute joint-position actions.
>   LIBERO is a Franka Panda with **delta end-effector** actions (8-D state, 7-D action), which is a real
>   "onboard a new robot body" test.
> - **Measurable success:** LIBERO simulation gives rollout success rates in addition to offline error.
> - **Small:** one suite = 454 episodes, **565 MB** on disk [measured] (whole repo 1.94 GB).
> - **Suite choice:** LIBERO-Object has the most demos per task (42–50) and is plain pick-and-place,
>   which is closest to lab-automation work.
>
> Consequences: rollouts need Linux → Kaggle (rendering there is unverified until Spec 05). Demo
> counts must be **per task**: with ~5 test + 3 val episodes held out per task, 34–42 remain per
> task, so the planned conditions become **0 / 5 / 10 / 25 / max-common (≈34) demos per task**
> (the 50 condition is infeasible; finalized in Specs 03 and 07).
> Also rejected: `HuggingFaceVLA/smol-libero` (50 episodes, 1 task, older format v2.1).

All values come from each repo's `meta/info.json`, `meta/tasks.parquet` and `meta/episodes/*.parquet`
at the pinned commit, plus Hub repo info, fetched 2026-11-24 by
`python scripts/probe_dataset_candidates.py ...` → `reports/dataset_candidates_meta.json`. **No video
or frame data was downloaded.** Requirement (Spec 02): ≥ 70 episodes (50 train + ≥ 5 val + ≥ 10 test).

Model target (`docs/model_io.md`): state 6, action 6, 1–3 cameras named `camera1..3`, any image size
(resized with padding to 512×512), task text ≤ 48 tokens.

## Shortlist comparison

| Repo id (commit) | Robot | Task | Episodes | fps | Cameras (H×W, codec) | State / action | Action semantics | Size | License | Sim? | Fit with model_io | 50+5+10? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `IlyaGusev/so101_pick_gum` (`82136b2`) | SO-101 (`so_follower`) | "Pick up the gum brick and move it to the box" | **155** (27,147 frames; length 85 / 147 / 380 frames min/median/max) | 20 | wrist 480×640 AV1; overhead **1080×1120** AV1 | 6 / 6, names `shoulder_pan.pos … gripper.pos` | names suggest absolute joint position targets; units **unknown** | 1.11 GB | apache-2.0 | no | Needs mapping: 2 cameras → `camera1/2`; 6/6 matches the checkpoint exactly | **Yes** (+90 spare) |
| `RoboColosseum/so101-upright-bottle` (`de1f89d`) | SO-101 | "Pick up the fallen juice bottle and stand it upright on the table." | **100** (35,934; 291 / 357 / 452) | 30 | front, wrist 480×640 **H.264** | 6 / 6, same names | same as above | 0.34 GB | apache-2.0 (**public copy of gated `Jiamo0912/so101-upright-bottle`**) | no | Needs mapping (cameras) | **Yes** (+35) |
| `RoboColosseum/so101-stack-cubes` (`14dfe10`) | SO-101 | 2-step stacking (blue on red, white on blue) | **100** (41,359; 313 / 396 / 655) | 30 | front, wrist 480×640 H.264 | 6 / 6 | same | 0.21 GB | apache-2.0 (**public copy of gated `Jiamo0912/so101-stack-cubes`**) | no | Needs mapping (cameras) | **Yes** (+35) |
| `lerobot/libero` (`a1aaacb`) | Franka Panda (sim) | 40 tasks, e.g. "turn on the stove and put the moka pot on it" | 1,693 total, **≈42 per task** (avg) | 10 | 2 × 256×256 AV1 | **8 / 7** | not documented in metadata (`names: state/actions`) | 1.94 GB | apache-2.0 | **Yes**, LIBERO sim (Linux-only per LeRobot docs) | Needs mapping: dims 8/7 ≠ checkpoint 6/6 (padding to 32 makes it fit; new projections must adapt) | Per task **No**; only if N counts demos per task across several tasks |

## Considered and rejected

| Repo id | Why rejected (evidence) |
|---|---|
| `lerobot/svla_so100_pickplace`, `svla_so100_sorting`, `svla_so100_stacking`, `svla_so101_pickplace` | 50 / 52 / 56 / 50 episodes, under 70. Also created May 2025, so they may overlap SmolVLA's pretraining or eval data. `svla_so100_stacking` contains a **1-frame episode** |
| `kmg0620/so101_bomb_pick_place_v1` | Inconsistent metadata: `info.json` says 103 episodes, the episode table has 172 rows with 150 unique indices (22 duplicated, indices 81–102). Unreliable without repair, and we don't repair |
| `DecisionFacts/Physical_AI_SO101_Pipe_And_Joint_Sorting_Task` | 141 episodes but ~57 s each (median 1,719 frames), 4.87 GB, multi-object sorting: long-horizon and heavy for an 8 GB laptop. cc-by-nc-4.0 |
| `SO-101-robot-learning/so101_pick_place` | `info.json` reports 0 episodes (broken metadata) |
| `lerobot/metaworld_mt50` | 45.9 GB, 80 fps, 50 tasks, too large for our disk budget |
| `Jiamo0912/so101-*` (originals) | Gated: metadata needs approved access |

## Contamination check (was it in SmolVLA's pretraining?)
`smolvla_base` was published with the SmolVLA paper, arXiv 2506.01844 (June 2025; linked in
LeRobot v0.7.0 `smolvla.mdx`). The checkpoint's `lastModified` is 2026-10-06,
which is a later repo update, not necessarily a retrain). All shortlisted SO-101 datasets were created
in **2026** (2026-10-05 / 2026-10-16), so they cannot be in the original pretraining set. *Unverified:* whether the
2026-10-06 checkpoint revision was retrained on newer data. The model card doesn't say.

## Option A vs Option B

| | **A: real-robot dataset, offline metrics** | **B: simulation (LIBERO), offline + rollout success** |
|---|---|---|
| Dataset | `IlyaGusev/so101_pick_gum` (recommended) | `lerobot/libero` |
| What we can honestly claim | "Fine-tuning with N demos reduces open-loop action error on held-out demos of this task by X." Nothing about task success | Same, **plus** "success rate in LIBERO simulation = k/n". Still not real-robot success |
| Match to project story ("onboard a new real robot") | Strong: a real SO-101 the base model never saw | Weaker: a simulated Panda, different action space |
| Demo-count experiment 0/5/10/25/50 | Directly possible (155 episodes) | Only ≈42 demos per task → must redefine N as "demos per task across K tasks" |
| Extra dependencies | none beyond what's installed | LIBERO + MuJoCo + headless rendering, **Linux only** → rollouts must run on Kaggle (unverified that rendering works there) |
| Compute | 12 training runs on Kaggle + local offline eval | 12 training runs **plus** rollouts (e.g. 50 episodes × 5 conditions × 3 seeds) on Kaggle's limited weekly GPU quota |
| Main risk | Offline error may not reflect success (covariate shift) | Setup cost, Kaggle quota, and redefining the experiment |

**Recommendation: Option A with `IlyaGusev/so101_pick_gum`.** It is the only clean candidate that is
the original upload (not a copy), openly licensed, single-task, and has 155 episodes. That gives a
larger test set (e.g. 20) and validation set (e.g. 10) while still providing 50 training episodes. Things to
watch in steps 5–9: the 1080×1120 overhead camera (more decode work; resized to 512×512 anyway),
20 fps (a 50-action chunk = 2.5 s), and AV1 decoding speed on the M1.
Runner-up: `RoboColosseum/so101-upright-bottle` (H.264 decodes faster, 30 fps), but it's a public
copy of a gated dataset, and you should decide whether using it is appropriate.

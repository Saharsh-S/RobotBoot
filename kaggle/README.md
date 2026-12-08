# Running RobotBoot rollouts (and later training) on Kaggle

LIBERO simulation needs Linux: LeRobot's `hf-libero` dependency installs only on Linux. These steps run
`scripts/rollout_libero.py` in a free Kaggle Notebook.

**Status:** written in Spec 05 but **not yet run**. Kaggle's GPU type, Python version and headless
rendering (EGL/OSMesa) are unverified until the smoke test (step 4) passes.

## 1. On the Mac: build the bundle
```bash
source scripts/env.sh
bash scripts/make_kaggle_bundle.sh      # -> outputs/kaggle/robotboot_bundle.zip
```
The bundle contains:
- code, configs and `uv.lock`;
- `splits.json` and the train-split normalization stats.

It has no weights and no data; Kaggle downloads those at the pinned revisions.

## 2. On kaggle.com
1. **Create a dataset:** go to **Create → New Dataset**, upload `robotboot_bundle.zip`, and name it `robotboot-bundle`
   (private). Kaggle unzips it.
2. **Create a notebook:** go to **Create → New Notebook**.
3. **Notebook settings:**
   - **Accelerator:** GPU (T4 ×1 or P100).
   - **Internet:** On. This needs a phone-verified account.
4. **Add the dataset:** **Add Input** → your `robotboot-bundle` dataset.

## 3. Setup cell
```bash
%%bash
set -e
cp -r /kaggle/input/robotboot-bundle /kaggle/working/robotboot
cd /kaggle/working/robotboot
pip install -q uv
uv sync --frozen --extra sim          # Python 3.12 + pinned stack + LIBERO (Linux-only deps)
nvidia-smi --query-gpu=name,memory.total --format=csv
uv run python -c "import sys, torch, lerobot; print(sys.version, torch.__version__, torch.cuda.is_available())"
```

## 4. Smoke test (1 task × 1 episode, ~2–5 min)
```bash
%%bash
cd /kaggle/working/robotboot
export HF_HOME=/kaggle/working/hf_home MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
uv run python scripts/rollout_libero.py --checkpoint pretrained --out results/baseline --smoke
```
- **If EGL fails** (errors mentioning `EGL`/`gladLoadGL`): run
  `apt-get install -y libosmesa6-dev` and retry with `MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa`.
- **If LIBERO asks an interactive question** about its dataset folder: note the exact message and report it.

## 5. Full baseline rollouts (10 tasks × 10 episodes)
```bash
%%bash
cd /kaggle/working/robotboot
export HF_HOME=/kaggle/working/hf_home MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
uv run python scripts/rollout_libero.py --checkpoint pretrained --out results/baseline
zip -qr /kaggle/working/robotboot_results.zip results/baseline/rollouts*.json results/baseline/videos reports/figures/baseline
```
Download `robotboot_results.zip` from the notebook's **Output** panel. Then unzip it into the repo root
on the Mac, at the same paths.

## What gets reported
- `results/baseline/rollouts.json`:
  - success count `n_success/n_episodes` and 95 % Wilson interval (from LeRobot);
  - per-task results;
  - the protocol (seeds, 256×256 rendering, 20 Hz, chunks of 50);
  - the **orientation check**: correlation of the sim camera image with a dataset frame as-is vs
    rotated 180°, plus `reports/figures/baseline/orientation_check.png`. This resolves PROJECT_STATUS
    open issue 11.

---

## Spec 06: fine-tune + rollouts in one session

**Status:** written in Spec 06, **not yet run**. Training itself was smoke-tested on the Mac (MPS);
the Kaggle GPU's speed and memory at batch 32 are unverified until step 1 below prints them.

Do sections 1–3 above first. Rebuild the bundle so it contains the Spec 06 code, then upload it as a
**new version** of the `robotboot-bundle` dataset. Use a GPU notebook with Internet on, and turn on
**Persistence → Files** or **Save Version → Save & Run All (commit)** so a long run survives the
browser closing.

```bash
%%bash
cd /kaggle/working/robotboot
export HF_HOME=/kaggle/working/hf_home
bash kaggle/finetune.sh 2>&1 | tee /kaggle/working/spec06.log
```

What it does:
1. **Timing test.** 40 training steps at batch 32 on the real recipe. It writes
   `outputs/finetune_full/plan.json` with the measured seconds per step. If 6,000 steps would take
   more than 4 h, it lowers the step count to fit (rounded down to a multiple of 1,000).
2. **Full fine-tune.** On all 374 train episodes, with validation loss on the 30 val episodes every
   500 steps and a checkpoint every 1,000 steps (`docs/training_recipe.md`).
3. **Best checkpoint.** The lowest **validation** loss among the saved checkpoints (`selection.json`).
4. **Rollouts (protocol v1).** The pretrained baseline (if not already done), then the fine-tuned best
   checkpoint, 10 tasks × 10 episodes each.
5. **Package.** Writes `/kaggle/working/robotboot_spec06.zip`.

If something fails:
- **Out of memory in step 1:** rerun with a smaller batch by editing `--batch-size 32` in both
  places in `kaggle/finetune.sh` (for example 16), and record the change in `docs/training_recipe.md`.
- **Rendering errors in step 4:** see section 4 above (EGL → OSMesa). To get the training results
  without rollouts, run `SKIP_ROLLOUTS=1 bash kaggle/finetune.sh`.

### Back on the Mac
```bash
cd ~/Downloads/RobotBoot
unzip -o ~/Downloads/robotboot_spec06.zip      # -> outputs/finetune_full/, results/, reports/figures/
source scripts/env.sh
python scripts/eval.py --checkpoint outputs/finetune_full/best/pretrained_model --split test --out results/finetune_full
python scripts/compare_runs.py                  # -> reports/baseline_vs_finetuned.md + loss plot
```
The offline test evaluation runs on the Mac so its configuration (device MPS, batch 4, seed 0) is
identical to the baseline's.

---

## Spec 07: the demo-count experiment (12 runs)

**Status:** written in Spec 07, **not yet run**. It needs Spec 06's `outputs/finetune_full/plan.json`,
because the step count is reused (pre-registered in `experiments/demo_efficiency/config.yaml`).

1. On the Mac, after unzipping the Spec 06 results, rebuild the bundle. It now also carries
   `plan.json`, the experiment config, `subsets.json` and the baseline rollouts:
   `bash scripts/make_kaggle_bundle.sh`. Upload it as a new version of `robotboot-bundle`.
2. In a GPU notebook (setup cell as in section 3), run one chain per session. Each chain is 4
   training runs plus rollouts; check `plan.json`'s `projected_hours` × 4 against Kaggle's 12-hour
   session limit:
   ```bash
   %%bash
   cd /kaggle/working/robotboot
   export HF_HOME=/kaggle/working/hf_home
   RUN_IDS="n05_s0 n10_s0 n25_s0 n34_s0" bash kaggle/demo_efficiency.sh 2>&1 | tee -a /kaggle/working/spec07.log
   ```
   Then repeat with `_s1` and `_s2`. Finished runs are skipped if their output is still in
   `/kaggle/working/outputs/demo_efficiency/`.
3. Download each `robotboot_spec07_*.zip` and unzip it at the repo root on the Mac. Then:
   ```bash
   source scripts/env.sh
   bash scripts/eval_demo_efficiency.sh   # test eval of each new run (~26 min each), then the report
   ```
   This writes `experiments/demo_efficiency/results.csv`, `summary.csv`, `reports/demo_efficiency.md`
   and `reports/figures/demo_efficiency/`.

---

## Running the jobs from the Mac with the Kaggle API (no notebook UI)

With the Kaggle CLI (`uv tool install kaggle --with six`) and an API token in `~/.kaggle/access_token`:
```bash
bash kaggle/push_kernel.sh check                                   # cheap setup/timing check
bash kaggle/push_kernel.sh spec06                                  # Spec 06 in one GPU session
bash kaggle/push_kernel.sh spec07 "n05_s0 n10_s0 n25_s0 n34_s0"   # one Spec 07 chain per session
KSUFFIX=s1a bash kaggle/push_kernel.sh spec07 "n05_s1|n10_s1"    # two runs at once, one per T4
# rollouts only, for runs trained in earlier kernels (their outputs attached read-only):
KSOURCES="robotboot-spec07 robotboot-spec07-b" bash kaggle/push_kernel.sh rollouts "n05_s0 n10_s0|n25_s0 n34_s0"
kaggle kernels status <user>/robotboot-<mode>
kaggle kernels output <user>/robotboot-<mode> -p outputs/kaggle_results/<mode>
```
Each push uploads the current code as a new version of the private dataset `robotboot-bundle` and runs
`kaggle/kernel/run.py` as a private T4 script kernel. The repo, venv and model cache stay in `/tmp`,
so only results reach the job output (`status.json`, logs, result zips).
**Rollouts run only on GPU 0, one after another.** With two runs per session (`"a|b"`) the two trainings run at once,
one per T4, and then every trained run is rolled out on GPU 0 (≈20 min per run); `rollouts` mode does the same. On
Kaggle, NVIDIA EGL lists one device whatever `CUDA_VISIBLE_DEVICES` says, and robosuite 1.4.0 renders on EGL device =
first visible GPU index, so a rollout on GPU 1 crashed in every kernel (Dec 3–5, also with `CUDA_VISIBLE_DEVICES=1,0`).
Two rollouts at once also raced on the shared HF datasets cache (`Instruction "train" corresponds to no data`).
One failed rollout does not stop the next. Rollout results are written straight to `/kaggle/working`, and a failed session still zips what it has.

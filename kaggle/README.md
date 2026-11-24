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

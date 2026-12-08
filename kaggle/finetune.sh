#!/usr/bin/env bash
# Spec 06 on a Kaggle GPU: timing smoke test -> full fine-tune -> best-val checkpoint -> rollouts.
# Run from the repo root inside the Kaggle notebook (see kaggle/README.md, section "Spec 06").
#
#   bash kaggle/finetune.sh                # everything
#   SKIP_ROLLOUTS=1 bash kaggle/finetune.sh
#
# Outputs (download from the notebook's Output panel): /kaggle/working/robotboot_spec06.zip
set -euo pipefail
cd "$(dirname "$0")/.."

RUNS=${RUNS:-/tmp/robotboot_runs}          # big checkpoints stay off /kaggle/working (20 GB cap)
OUT=${OUT:-/kaggle/working/outputs/finetune_full}   # zip path = repo path (outputs/ is gitignored)
TARGET_STEPS=${TARGET_STEPS:-6000}         # docs/training_recipe.md
MAX_HOURS=${MAX_HOURS:-4}                  # cap so one Kaggle session (12 h) fits training + rollouts
mkdir -p "$RUNS" "$OUT"
PY="uv run --frozen python"        # never re-resolve the lockfile on Kaggle

echo "== 1. timing smoke test (40 steps, batch 32, real recipe) =="
rm -rf "$RUNS/timing" "$RUNS/timing_robotboot"
$PY scripts/train.py --out "$RUNS/timing" --steps 40 --batch-size 32 --log-freq 10 \
    --eval-steps 40 --save-freq 40 --max-eval-samples 64 --label timing
STEPS=$($PY - "$RUNS/timing_robotboot/losses.jsonl" "$TARGET_STEPS" "$MAX_HOURS" "$OUT/plan.json" <<'EOF'
import json, math, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
t = {r["step"]: r["t"] for r in rows if r["kind"] == "train"}
sps = (t[40] - t[20]) / 20                      # steady state, skips start-up steps
target, max_h = int(sys.argv[2]), float(sys.argv[3])
steps = target if sps * target <= max_h * 3600 else max(1000, int(max_h * 3600 / sps) // 1000 * 1000)
plan = {"label": "measured (seconds_per_step) / chosen (steps)", "seconds_per_step_batch32": sps,
        "target_steps": target, "max_hours": max_h, "steps": steps,
        "projected_hours": sps * steps / 3600}
open(sys.argv[4], "w").write(json.dumps(plan, indent=1) + "\n")
print(steps)
EOF
)
cat "$OUT/plan.json"

echo "== 2. full fine-tune: $STEPS steps =="
$PY scripts/train.py --out "$RUNS/finetune_full" --steps "$STEPS" --batch-size 32 --label finetune_full \
    2>&1 | tee "$OUT/train.log"

echo "== 3. best-validation checkpoint =="
$PY scripts/select_checkpoint.py --run "$RUNS/finetune_full" --dest "$OUT"

if [[ "${SKIP_ROLLOUTS:-0}" != "1" ]]; then
  echo "== 4. rollouts (protocol v1): pretrained baseline, then fine-tuned best =="
  export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
  [[ -f results/baseline/rollouts.json ]] || \
    $PY scripts/rollout_libero.py --checkpoint pretrained --out results/baseline
  $PY scripts/rollout_libero.py --checkpoint "$OUT/best/pretrained_model" --out results/finetune_full
fi

echo "== 5. package (unzip at the repo root on the Mac) =="
ZIP=/kaggle/working/robotboot_spec06.zip
rm -f "$ZIP"
(cd /kaggle/working && zip -qr "$ZIP" outputs/finetune_full -x 'outputs/finetune_full/last/*')
zip -qr "$ZIP" results/baseline/rollouts*.json results/finetune_full reports/figures/baseline \
    reports/figures/finetune_full 2>/dev/null || true
ls -lh "$ZIP"

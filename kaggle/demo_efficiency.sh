#!/usr/bin/env bash
# Spec 07 on Kaggle: train + select + roll out each (demos per task, chain) run of the pre-registered
# experiment (experiments/demo_efficiency/config.yaml). Resume-safe: a run whose selection.json
# already exists in $OUT is skipped, never overwritten.
#
#   bash kaggle/demo_efficiency.sh                         # all 12 runs (needs several sessions)
#   RUN_IDS="n05_s0 n10_s0 n25_s0 n34_s0" bash kaggle/demo_efficiency.sh   # one chain per session
#   SKIP_ROLLOUTS=1 ...                                    # training only
#   SKIP_ZIP=1 / ZIP_ONLY=1                                # used when two runs share a session, one per GPU
#                                                          # (kaggle/kernel/run.py, RUN_IDS "a b|c d")
#   ROLLOUT_ONLY=1 CKPT_ROOT=<dir>                         # rollouts of already-trained runs:
#                                                          # <dir>/<id>/best/pretrained_model (no training)
#   Rollouts must run on GPU 0 with CUDA_VISIBLE_DEVICES=0: Kaggle's NVIDIA EGL lists one device only, and
#   robosuite 1.4.0 renders on EGL device = first visible GPU index (GPU 1 always crashed). kaggle/kernel/run.py
#   trains two runs in parallel with SKIP_ROLLOUTS=1, then calls ROLLOUT_ONLY=1 on GPU 0 for all of them.
#
# Rollout results and figures are written straight to /kaggle/working (RES, FIGS) so that a failure later
# in the session cannot lose them (it did once: they used to live in the /tmp repo until the zip step).
#
# Needs outputs/finetune_full/plan.json from Spec 06 (the step count is reused, pre-registered rule).
set -euo pipefail
cd "$(dirname "$0")/.."

RUNS=${RUNS:-/tmp/robotboot_runs}
OUT=${OUT:-/kaggle/working/outputs/demo_efficiency}
PLAN=${PLAN:-outputs/finetune_full/plan.json}
RES=${RES:-/kaggle/working/results/demo_efficiency}
FIGS=${FIGS:-/kaggle/working/reports/figures}
ALL="n05_s0 n10_s0 n25_s0 n34_s0 n05_s1 n10_s1 n25_s1 n34_s1 n05_s2 n10_s2 n25_s2 n34_s2"
RUN_IDS=${RUN_IDS:-$ALL}
PY=${PY:-uv run --frozen python}
mkdir -p "$RUNS" "$OUT" "$RES" "$FIGS"

rollout() {  # rollout <id> <checkpoint dir>
  [[ -f "$RES/$1/rollouts.json" ]] && { echo "== $1: rollouts done already, skipping"; return 0; }
  export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
  $PY scripts/rollout_libero.py --checkpoint "$2" --out "$RES/$1" || return 1
  if [[ -d "reports/figures/$1" ]]; then cp -r "reports/figures/$1" "$FIGS/"; fi
}

[[ -f "$PLAN" ]] || { echo "missing $PLAN: run Spec 06 (kaggle/finetune.sh) first and rebuild the bundle"; exit 1; }
STEPS=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['steps'])" "$PLAN")
echo "pre-registered steps (from Spec 06): $STEPS"

[[ "${ZIP_ONLY:-0}" == "1" ]] && RUN_IDS=""
ROLLOUT_FAILED=""
for id in $RUN_IDS; do
  [[ "$id" =~ ^n([0-9]{2})_s([0-9])$ ]] || { echo "bad run id $id"; exit 1; }
  if [[ "${ROLLOUT_ONLY:-0}" == "1" ]]; then
    rollout "$id" "${CKPT_ROOT:?CKPT_ROOT needed with ROLLOUT_ONLY=1}/$id/best/pretrained_model" \
      || { echo "== $id: ROLLOUT FAILED, going on with the next run"; ROLLOUT_FAILED="$ROLLOUT_FAILED $id"; }
    continue
  fi
  n=$((10#${BASH_REMATCH[1]})); s=${BASH_REMATCH[2]}
  if [[ -f "$OUT/$id/selection.json" ]]; then echo "== $id: done already, skipping"; continue; fi
  echo "== $id: $n demos per task, chain $s, train seed $((1000 + s)) =="
  rm -rf "$RUNS/$id" "$RUNS/${id}_robotboot"
  start=$(date +%s)
  $PY scripts/train.py --out "$RUNS/$id" --subset "$s:$n" --seed $((1000 + s)) --steps "$STEPS" \
      --batch-size 32 --label "$id" 2>&1 | tee "$RUNS/$id.log"
  echo "{\"wall_seconds\": $(( $(date +%s) - start ))}" > "$RUNS/${id}_robotboot/wall.json"
  $PY scripts/select_checkpoint.py --run "$RUNS/$id" --dest "$OUT/$id"
  cp "$RUNS/${id}_robotboot/wall.json" "$RUNS/$id.log" "$OUT/$id/"
  rm -rf "$OUT/$id/last"                      # keep only the selected checkpoint (868 MB)
  if [[ "${SKIP_ROLLOUTS:-0}" != "1" ]]; then
    rollout "$id" "$OUT/$id/best/pretrained_model"
  fi
  rm -rf "$RUNS/$id" "$RUNS/${id}_robotboot"  # free /tmp before the next run
done

[[ -n "$ROLLOUT_FAILED" ]] && { echo "rollouts failed:$ROLLOUT_FAILED"; [[ "${SKIP_ZIP:-0}" == "1" ]] && exit 1; }
[[ "${SKIP_ZIP:-0}" == "1" ]] && exit 0
ZIP=/kaggle/working/robotboot_spec07_$(date +%Y%m%d_%H%M).zip
(cd /kaggle/working && zip -qr "$ZIP" outputs/demo_efficiency results/demo_efficiency reports/figures 2>/dev/null) || true
ls -lh "$ZIP"
echo "Download $ZIP, unzip at the repo root on the Mac, then see kaggle/README.md (Spec 07)."

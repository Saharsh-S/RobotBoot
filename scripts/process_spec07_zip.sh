#!/usr/bin/env bash
# Spec 07, on the Mac: process one Kaggle Spec 07 output with little free disk.
#   source scripts/env.sh && bash scripts/process_spec07_zip.sh outputs/kaggle_results/spec07/robotboot_spec07_X.zip
#   source scripts/env.sh && bash scripts/process_spec07_zip.sh outputs/kaggle_results/spec07_s0a [run ids]
# The second form takes a downloaded kernel-output folder (holding outputs/demo_efficiency/<id>/...), for
# sessions that ended before their zip step. Optional run ids limit it to those runs.
# For each run: copy its small files, then ONE checkpoint at a time -> record SHA-256 -> offline TEST eval
# (frozen Spec 05 harness, scripts/eval.py) -> copy run records to results/ -> delete the 1.8 GB weights
# file (KEEP_WEIGHTS=1 keeps it, e.g. to upload it next). The zip / folder / Kaggle kernel output keeps the weights.
# Resume-safe.
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=${1:?path to robotboot_spec07_*.zip or a kernel-output folder}
shift
if [[ -d "$SRC" ]]; then
  ids=${*:-$(ls "$SRC/outputs/demo_efficiency")}
  for id in $ids; do                                   # everything but the weights
    mkdir -p "outputs/demo_efficiency/$id"
    rsync -a --exclude model.safetensors "$SRC/outputs/demo_efficiency/$id/" "outputs/demo_efficiency/$id/"
  done
  for d in results/demo_efficiency reports/figures; do
    [[ -d "$SRC/$d" ]] && rsync -a --exclude model.safetensors "$SRC/$d/" "$d/"
  done
else
  ids=${*:-$(unzip -Z1 "$SRC" | sed -n 's#^outputs/demo_efficiency/\(n[0-9][0-9]_s[0-9]\)/.*#\1#p' | sort -u)}
  unzip -o -q "$SRC" -x '*/model.safetensors'          # everything but the weights (rollouts, logs, configs)
fi
echo "runs in $SRC: $ids"
for id in $ids; do
  res=results/demo_efficiency/$id
  ck=outputs/demo_efficiency/$id/best/pretrained_model
  mkdir -p "$res/training"
  for f in selection.json manifest.json wall.json losses.jsonl plan.json; do
    [[ -f outputs/demo_efficiency/$id/$f ]] && cp outputs/demo_efficiency/$id/$f "$res/training/"
  done
  if [[ -f $res/metrics.json ]]; then echo "== $id: evaluated already"; continue; fi
  echo "== $id: unpacking weights"
  if [[ -f "$ck/model.safetensors" ]]; then
    echo "   (already in place from an interrupted earlier attempt)"
  elif [[ -d "$SRC" ]]; then
    w="$SRC/$ck/model.safetensors"
    [[ -f "$w" ]] || { echo "missing $w: download it first (kaggle kernels output ... --file-pattern)"; exit 1; }
    mv "$w" "$ck/model.safetensors"                    # same disk: a move, not a copy
  else
    unzip -o -q "$SRC" "$ck/model.safetensors"
  fi
  shasum -a 256 "$ck/model.safetensors" | tee "$res/checkpoint_sha256.txt"
  echo "== $id: offline TEST eval $(date -u +%H:%M)"
  python scripts/eval.py --checkpoint "$ck" --split test --out "$res" 2>&1 | grep -v "objc\|Redirects" | tail -5
  if [[ "${KEEP_WEIGHTS:-0}" == "1" ]]; then echo "== $id: done $(date -u +%H:%M); weights kept (KEEP_WEIGHTS=1)"; continue; fi
  rm -f "$ck/model.safetensors"
  echo "== $id: done $(date -u +%H:%M); weights removed locally (kept in the Kaggle kernel output)"
done

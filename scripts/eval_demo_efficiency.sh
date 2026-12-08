#!/usr/bin/env bash
# Spec 07, on the Mac: offline TEST evaluation (frozen Spec 05 harness) of every downloaded run that
# has no metrics yet. Resume-safe. Then aggregate.
#   source scripts/env.sh && bash scripts/eval_demo_efficiency.sh
set -euo pipefail
cd "$(dirname "$0")/.."
for d in outputs/demo_efficiency/n??_s?; do
  [[ -d "$d/best/pretrained_model" ]] || continue
  id=$(basename "$d")
  if [[ -f "results/demo_efficiency/$id/metrics.json" ]]; then echo "== $id: evaluated already"; continue; fi
  echo "== $id: evaluating on TEST =="
  python scripts/eval.py --checkpoint "$d/best/pretrained_model" --split test --out "results/demo_efficiency/$id"
done
python scripts/aggregate_demo_efficiency.py

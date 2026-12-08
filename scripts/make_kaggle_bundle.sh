#!/usr/bin/env bash
# Package the code + frozen inputs needed on Kaggle into outputs/kaggle/robotboot_bundle.zip.
# No model weights or dataset files: Kaggle downloads those itself at the pinned revisions.
set -euo pipefail
cd "$(dirname "$0")/.."
out=outputs/kaggle
mkdir -p "$out"
rm -f "$out/robotboot_bundle.zip"
zip -qr "$out/robotboot_bundle.zip" \
  pyproject.toml uv.lock SETUP.md splits.json \
  robotboot scripts configs kaggle tests \
  docs/smolvla_config.json docs/padding_probe.json results/stats/train_stats.json \
  experiments/demo_efficiency/config.yaml experiments/demo_efficiency/subsets.json \
  -x '*/__pycache__/*' -x '*.pyc'
# Results of earlier Kaggle sessions, when present: the Spec 06 step plan (reused by Spec 07) and the
# baseline rollouts (so they are not re-run).
for f in outputs/finetune_full/plan.json results/baseline/rollouts.json; do
  [[ -f "$f" ]] && zip -q "$out/robotboot_bundle.zip" "$f"
done
ls -lh "$out/robotboot_bundle.zip"
unzip -l "$out/robotboot_bundle.zip" | tail -1

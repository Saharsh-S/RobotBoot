#!/usr/bin/env bash
# Upload the bundle (new dataset version) and push a private GPU script kernel that runs one job.
#   bash kaggle/push_kernel.sh check
#   bash kaggle/push_kernel.sh spec06
#   bash kaggle/push_kernel.sh spec07 "n05_s0|n10_s0"          # one run per GPU
#   KSUFFIX=b bash kaggle/push_kernel.sh spec07 "n25_s0|n34_s0"  # second session at the same time
#   KSOURCES="robotboot-spec07 robotboot-spec07-b" bash kaggle/push_kernel.sh rollouts "n05_s0 n10_s0|n25_s0 n34_s0"
#       (rollouts of runs trained in those kernels, whose outputs are attached read-only)
#   EXTRA_DS="robotboot-ckpt-n05-s0 ..." bash kaggle/push_kernel.sh rollouts "n05_s0|..."   # checkpoints uploaded
#       with kaggle/upload_checkpoint.sh (kernels that ended in ERROR are refused as kernel_sources)
# Needs the Kaggle CLI (`uv tool install kaggle --with six`) and ~/.kaggle/access_token.
# Then: kaggle kernels status <user>/robotboot-<mode>; kaggle kernels output <user>/robotboot-<mode> -p <dir>
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=${1:?mode: check | spec06 | spec07}
RUN_IDS=${2:-}
export PATH="$HOME/.local/bin:$PATH"
USER_NAME=$(kaggle config view | awk '/username:/ {print $3}')
DS="$USER_NAME/robotboot-bundle"
SLUG="robotboot-$MODE${KSUFFIX:+-$KSUFFIX}"
KSRC=$(for k in ${KSOURCES:-}; do printf '"%s/%s",' "$USER_NAME" "$k"; done); KSRC="[${KSRC%,}]"
DSRC=$(for d in ${EXTRA_DS:-}; do printf ',"%s/%s"' "$USER_NAME" "$d"; done)   # extra private datasets   # KSUFFIX: run several sessions of one mode at once
STAGE=outputs/kaggle_push

bash scripts/make_kaggle_bundle.sh >/dev/null
rm -rf "$STAGE" && mkdir -p "$STAGE/dataset" "$STAGE/kernel"
cp outputs/kaggle/robotboot_bundle.zip "$STAGE/dataset/"
cat > "$STAGE/dataset/dataset-metadata.json" <<EOF
{"title": "robotboot-bundle", "id": "$DS", "licenses": [{"name": "other"}]}
EOF
if kaggle datasets status "$DS" >/dev/null 2>&1; then
  kaggle datasets version -p "$STAGE/dataset" -m "bundle for $MODE $(date +%F_%H%M)" -q
else
  kaggle datasets create -p "$STAGE/dataset" -q            # private by default
fi
echo "waiting for the dataset to be ready..."
for _ in $(seq 1 60); do
  s=$(kaggle datasets status "$DS" 2>/dev/null || true)
  [[ "$s" == *ready* ]] && break
  sleep 10
done
echo "dataset status: $s"

sed -e "s/__MODE__/$MODE/" -e "s/__RUN_IDS__/$RUN_IDS/" kaggle/kernel/run.py > "$STAGE/kernel/run.py"
cat > "$STAGE/kernel/kernel-metadata.json" <<EOF
{"id": "$USER_NAME/$SLUG", "title": "$SLUG", "code_file": "run.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["$DS"$DSRC], "competition_sources": [], "kernel_sources": $KSRC}
EOF
out=$(kaggle kernels push -p "$STAGE/kernel" 2>&1); echo "$out"
[[ "$out" == *"successfully pushed"* ]] || { echo "push FAILED"; exit 1; }
echo "pushed $USER_NAME/$SLUG"

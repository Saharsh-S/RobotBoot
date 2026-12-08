#!/usr/bin/env bash
# Upload one selected Spec 07 checkpoint as its own PRIVATE Kaggle dataset, for rollouts in a later kernel
# (EXTRA_DS in kaggle/push_kernel.sh). Used when the kernel that trained it ended in ERROR: Kaggle refuses
# such kernels as kernel_sources.
#   bash kaggle/upload_checkpoint.sh n05_s0 outputs/demo_efficiency/n05_s0/best/pretrained_model
# Dataset: <user>/robotboot-ckpt-n05-s0, holding n05_s0/best/pretrained_model/ (uploaded as an uncompressed
# tar; staged as APFS clones (cp -c), so no extra disk). The SHA-256 of model.safetensors is uploaded alongside.
set -euo pipefail
cd "$(dirname "$0")/.."
ID=${1:?run id, e.g. n05_s0}
CK=${2:?checkpoint dir (best/pretrained_model)}
export PATH="$HOME/.local/bin:$PATH"
[[ -f "$CK/model.safetensors" && -f "$CK/policy_preprocessor_step_5_normalizer_processor.safetensors" ]] \
  || { echo "incomplete checkpoint in $CK"; exit 1; }
USER_NAME=$(kaggle config view | awk '/username:/ {print $3}')
SLUG="robotboot-ckpt-${ID//_/-}"
STAGE=outputs/kaggle_upload/$ID
rm -rf "$STAGE" && mkdir -p "$STAGE/$ID/best"
cp -Rc "$CK" "$STAGE/$ID/best/pretrained_model"   # APFS clone: no extra disk
shasum -a 256 "$CK/model.safetensors" | awk '{print $1}' > "$STAGE/model_sha256.txt"
cat > "$STAGE/dataset-metadata.json" <<EOF
{"title": "$SLUG", "id": "$USER_NAME/$SLUG", "licenses": [{"name": "other"}]}
EOF
if kaggle datasets status "$USER_NAME/$SLUG" >/dev/null 2>&1; then
  kaggle datasets version -p "$STAGE" -m "checkpoint $ID" -r tar -q
else
  kaggle datasets create -p "$STAGE" -r tar -q            # private by default
fi
for _ in $(seq 1 90); do
  s=$(kaggle datasets status "$USER_NAME/$SLUG" 2>/dev/null || true)
  [[ "$s" == *ready* ]] && break
  sleep 20
done
echo "$USER_NAME/$SLUG: $s"
rm -rf "$STAGE"
[[ "$s" == *ready* ]]

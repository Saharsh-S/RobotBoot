# Source this before running anything: `source scripts/env.sh`
# Hugging Face cache (checkpoints, datasets) lives on the external drive ANOUSHKA.
# exFAT has no symlinks, so huggingface_hub stores plain file copies; the warning is silenced.
if [ ! -d /Volumes/ANOUSHKA ]; then
  echo "ERROR: /Volumes/ANOUSHKA is not mounted. Plug in the drive first." >&2
  return 1 2>/dev/null || exit 1
fi
export HF_HOME=/Volumes/ANOUSHKA/robotboot/hf_home
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
source "$(dirname "${BASH_SOURCE[0]:-$0}")/../.venv/bin/activate"

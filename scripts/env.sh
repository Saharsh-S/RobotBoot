# Source this before running anything: `source scripts/env.sh`
#
# Storage decision (Spec 02, see PROJECT_STATUS decisions 4 and 13):
# the Hugging Face cache (checkpoints, datasets) lives on the INTERNAL disk.
# The external exFAT drive ANOUSHKA was tried first and rejected:
#   - exFAT gets a hidden `._<name>` twin per file, which LeRobot's parquet glob picks up;
#   - an APFS disk image stored on it wrote at ~0.8-2.3 MB/s and silently corrupted a
#     906 MB checkpoint blob during a copy (SHA-256 mismatch) [measured 2026-11-24].
# Override the location with ROBOTBOOT_HF_HOME if needed (e.g. on Kaggle).
export HF_HOME="${ROBOTBOOT_HF_HOME:-$HOME/.cache/robotboot/hf_home}"
mkdir -p "$HF_HOME"
source "$(dirname "${BASH_SOURCE[0]:-$0}")/../.venv/bin/activate"

# Setup

Tested on: macOS 15.6, Apple M1, 8 GB RAM (MPS). Python 3.12 is required by `lerobot==0.7.0`.

```bash
# 1. System ffmpeg (used by TorchCodec for video decoding; supported with torch >= 2.10)
brew install ffmpeg                      # installed: ffmpeg 9.1

# 2. Python env from the lockfile (creates .venv on the internal disk)
cd RobotBoot
uv sync --python 3.12                    # installs exactly what uv.lock pins

# 3. Every new shell: activate env + point the Hugging Face cache at the internal disk
source scripts/env.sh                    # HF_HOME=~/.cache/robotboot/hf_home (override: ROBOTBOOT_HF_HOME)

# 4. Verify
python scripts/smoke_imports.py          # -> docs/env_versions.txt
python scripts/inspect_model.py          # -> docs/smolvla_config.json, docs/param_counts.json
python scripts/verify_model.py           # -> docs/latency_baseline.json (downloads ~3 GB on first run)
python -m pytest -v                      # ROBOTBOOT_SKIP_MODEL_TESTS=1 skips the model-load test
```

Notes
- Keep the Hugging Face cache on an APFS/ext4 disk. An exFAT drive was tried and rejected: macOS adds a hidden
  `._<name>` twin per file that LeRobot's parquet glob picks up, and a copy onto it silently corrupted a
  checkpoint. Verify large files by SHA-256 after any copy.
- On another machine (e.g. Kaggle), set `HF_HOME` to any writable path instead of sourcing `scripts/env.sh`.
- Checkpoint and backbone revisions are pinned in `configs/checkpoint.yaml`.

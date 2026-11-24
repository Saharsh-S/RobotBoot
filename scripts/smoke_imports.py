"""Spec 01 step 5: import the core stack and record versions to docs/env_versions.txt."""

from __future__ import annotations

from pathlib import Path

import lerobot  # noqa: F401
import torch  # noqa: F401
import transformers  # noqa: F401
from lerobot.policies.smolvla import SmolVLAConfig, SmolVLAPolicy  # noqa: F401

from robotboot.repro import environment_info

OUT = Path(__file__).resolve().parents[1] / "docs" / "env_versions.txt"


def main() -> None:
    lines = [f"{k}: {v}" for k, v in environment_info().items()]
    lines.append(f"SmolVLAPolicy module: {SmolVLAPolicy.__module__}")
    text = "\n".join(lines) + "\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(text, end="")
    print(f"-> wrote {OUT}")


if __name__ == "__main__":
    main()

"""Reproducibility helpers: seeding and recording package versions."""

from __future__ import annotations

import importlib.metadata
import platform
import random
import shutil
import subprocess

import numpy as np
import torch

TRACKED_PACKAGES = (
    "lerobot",
    "torch",
    "torchvision",
    "transformers",
    "accelerate",
    "huggingface-hub",
    "safetensors",
    "numpy",
    "num2words",
    "torchcodec",
    "av",
    "pytest",
)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU, CUDA and MPS) RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS generators


def package_versions() -> dict[str, str]:
    """Return installed versions of tracked packages ("not installed" if absent)."""
    out: dict[str, str] = {}
    for name in TRACKED_PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def ffmpeg_version() -> str:
    """Return the first line of `ffmpeg -version`, or "not found"."""
    exe = shutil.which("ffmpeg")
    if exe is None:
        return "not found"
    return subprocess.run([exe, "-version"], capture_output=True, text=True).stdout.splitlines()[0]


def environment_info() -> dict[str, str]:
    """Python, OS, accelerator availability, package and ffmpeg versions."""
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch.cuda.is_available": str(torch.cuda.is_available()),
        "torch.backends.mps.is_available": str(torch.backends.mps.is_available()),
        "ffmpeg": ffmpeg_version(),
    }
    info.update(package_versions())
    return info

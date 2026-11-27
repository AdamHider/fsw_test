"""Runtime configuration, all overridable through environment variables."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: "auto" enables CUDA when a CUDA-capable onnxruntime build is installed,
#: otherwise everything silently runs on CPU.
DEFAULT_DEVICE = "auto"


def models_dir() -> Path:
    return Path(os.environ.get("FACESWAP_MODELS_DIR", PROJECT_ROOT / "models")).expanduser()


def outputs_dir() -> Path:
    return Path(os.environ.get("FACESWAP_OUTPUTS_DIR", PROJECT_ROOT / "outputs")).expanduser()


def characters_dir() -> Path:
    return Path(os.environ.get("FACESWAP_CHARACTERS_DIR", PROJECT_ROOT / "characters")).expanduser()


def requested_device() -> str:
    device = os.environ.get("FACESWAP_DEVICE", DEFAULT_DEVICE).strip().lower()
    if device not in {"auto", "cuda", "cpu"}:
        raise ValueError(f"FACESWAP_DEVICE must be one of 'auto', 'cuda', 'cpu' (got {device!r})")
    return device

"""ONNX Runtime session helpers with automatic CUDA -> CPU fallback."""

from __future__ import annotations

import logging
from pathlib import Path

import onnxruntime as ort

CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"

logger = logging.getLogger(__name__)


def resolve_providers(device: str = "auto") -> list[str]:
    """Providers for the requested device: CUDA when available, else CPU.

    ``auto`` and ``cuda`` both use the GPU if the installed onnxruntime build
    exposes it, so the app never fails just because CUDA is missing.
    """
    available = ort.get_available_providers()
    if device in {"auto", "cuda"} and CUDA in available:
        return [CUDA, CPU]
    if device == "cuda":
        logger.warning(
            "%s is not available in this onnxruntime build (available: %s); "
            "falling back to CPU. Install onnxruntime-gpu for GPU inference.",
            CUDA,
            ", ".join(available),
        )
    return [CPU]


def device_label(providers: list[str]) -> str:
    return "CUDA (NVIDIA GPU)" if CUDA in providers else "CPU"


def create_session(
    model_path: str | Path, providers: list[str] | None = None
) -> ort.InferenceSession:
    """Open an ONNX model for inference, with graph optimisation enabled."""
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3
    return ort.InferenceSession(
        str(model_path), sess_options=options, providers=providers or resolve_providers()
    )

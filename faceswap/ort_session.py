"""ONNX Runtime session factory with automatic CUDA -> CPU fallback."""

from __future__ import annotations

import logging
from pathlib import Path

import onnxruntime as ort

logger = logging.getLogger(__name__)

CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"


def resolve_providers(device: str = "auto") -> list[tuple[str, dict]]:
    """Build the provider list for the requested device.

    ``auto`` and ``cuda`` use CUDA when the installed onnxruntime build exposes
    it; everything else falls back to CPU so the app always runs.
    """
    available = ort.get_available_providers()
    if device in {"auto", "cuda"} and CUDA in available:
        return [(CUDA, {"cudnn_conv_algo_search": "HEURISTIC"}), (CPU, {})]
    if device == "cuda":
        logger.warning(
            "%s is not available in this onnxruntime build (available: %s); "
            "falling back to CPU. Install onnxruntime-gpu for GPU inference.",
            CUDA,
            ", ".join(available),
        )
    return [(CPU, {})]


def active_provider(providers: list[tuple[str, dict]]) -> str:
    return providers[0][0] if providers else CPU


def device_label(providers: list[tuple[str, dict]]) -> str:
    provider = active_provider(providers)
    if provider == CUDA:
        return "CUDA (NVIDIA GPU)"
    return "CPU"


def create_session(
    model_path: str | Path, providers: list[tuple[str, dict]] | None = None
) -> ort.InferenceSession:
    """Create an inference session, optionally with graph optimisation."""
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3
    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=providers or resolve_providers(),
    )


def input_size(session: ort.InferenceSession) -> tuple[int, int]:
    """Return ``(width, height)`` of the session's first input."""
    shape = session.get_inputs()[0].shape
    height, width = shape[2], shape[3]
    if not isinstance(height, int) or not isinstance(width, int):
        raise ValueError(f"Model has a dynamic spatial input shape: {shape}")
    return width, height

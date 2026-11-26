"""Optional face restoration (GFPGAN / CodeFormer) on the swapped crop.

Restoration runs on the aligned swap crop: the crop is upsampled to the
restorer's 512x512 input, enhanced, and resized back before paste-back.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .models import ensure_model
from .ort_session import create_session

NONE = "none"
GFPGAN = "gfpgan"
CODEFORMER = "codeformer"

AVAILABLE = (NONE, GFPGAN, CODEFORMER)

_MODEL_FILES = {GFPGAN: "gfpgan_1.4.onnx", CODEFORMER: "codeformer.onnx"}


class FaceRestorer:
    """Enhances a low-resolution swapped face crop."""

    def __init__(
        self,
        kind: str,
        providers: list[tuple[str, dict]] | None = None,
        models_dir: Path | None = None,
        codeformer_weight: float = 0.7,
    ) -> None:
        if kind not in _MODEL_FILES:
            raise ValueError(f"Unknown restorer {kind!r}; choose from {AVAILABLE}")
        self.kind = kind
        self.codeformer_weight = float(codeformer_weight)

        model_path = ensure_model(_MODEL_FILES[kind], models_dir)
        self._session = create_session(model_path, providers)
        inputs = self._session.get_inputs()
        self._input = inputs[0].name
        self.size = int(inputs[0].shape[2])
        # CodeFormer exposes a scalar fidelity weight; the ONNX graph declares
        # it as tensor(double) in some exports, so follow the graph's dtype.
        self._weight_name: str | None = None
        self._weight_type = np.float32
        for model_input in inputs[1:]:
            if model_input.name == "weight":
                self._weight_name = model_input.name
                self._weight_type = np.float64 if "double" in model_input.type else np.float32

    def restore(self, crop: np.ndarray) -> np.ndarray:
        """Enhance a BGR crop, returning it at the original resolution."""
        height, width = crop.shape[:2]
        resized = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_CUBIC)

        # Model space: RGB, [-1, 1], NCHW.
        tensor = resized.astype(np.float32)[:, :, ::-1] / 255.0
        tensor = ((tensor - 0.5) / 0.5).transpose(2, 0, 1)[None]

        feeds = {self._input: tensor}
        if self._weight_name:
            feeds[self._weight_name] = np.array(self.codeformer_weight, dtype=self._weight_type)
        restored = self._session.run(None, feeds)[0][0]

        restored = np.clip(restored, -1.0, 1.0)
        restored = (restored + 1.0) / 2.0
        rgb = (restored.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
        bgr = rgb[:, :, ::-1]

        if (height, width) != (self.size, self.size):
            bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LANCZOS4)
        return np.ascontiguousarray(bgr)

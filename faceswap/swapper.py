"""INSwapper-128 face swapping.

The model consumes an aligned 128x128 target crop plus a 512-d latent vector
derived from the source identity embedding, and returns a 128x128 swapped face
that is blended back into the target image with a soft mask.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import numpy_helper

from .face_analysis import Face
from .geometry import norm_crop
from .models import ensure_model
from .ort_session import create_session

CropPostprocess = Callable[[np.ndarray], np.ndarray]


def _load_identity_map(model_path: Path) -> np.ndarray:
    """Extract the 512x512 identity projection matrix stored in the model.

    Cached next to the weights: parsing a 550 MB protobuf on every start is slow.
    """
    cache = model_path.with_suffix(".emap.npy")
    if cache.is_file():
        return np.load(cache)

    graph = onnx.load(str(model_path), load_external_data=False).graph
    candidates = [init for init in graph.initializer if list(init.dims) == [512, 512]]
    if not candidates:
        raise RuntimeError(f"{model_path.name} does not contain a 512x512 identity map")
    chosen = next((c for c in candidates if c.name in {"emap", "buff2fs"}), candidates[-1])
    emap = numpy_helper.to_array(chosen).astype(np.float32)
    with contextlib.suppress(OSError):
        np.save(cache, emap)
    return emap


class FaceSwapper:
    """Swaps a source identity onto target faces."""

    def __init__(
        self,
        providers: list[tuple[str, dict]] | None = None,
        models_dir: Path | None = None,
    ) -> None:
        model_path = ensure_model("inswapper_128.onnx", models_dir)
        self._session = create_session(model_path, providers)
        inputs = self._session.get_inputs()
        self._target_input = inputs[0].name
        self._source_input = inputs[1].name
        self._output = self._session.get_outputs()[0].name
        self.input_size = int(inputs[0].shape[2])
        self._emap = _load_identity_map(model_path)

    def latent(self, source_face: Face) -> np.ndarray:
        """Project an ArcFace embedding into the swap model's latent space."""
        latent = source_face.normed_embedding.reshape(1, -1).astype(np.float32) @ self._emap
        return latent / np.linalg.norm(latent)

    def swap_crop(
        self, target_image: np.ndarray, target_face: Face, source_face: Face
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the swapped aligned crop, the original crop and its transform."""
        aligned, matrix = norm_crop(target_image, target_face.kps, self.input_size)
        blob = cv2.dnn.blobFromImage(
            aligned,
            1.0 / 255.0,
            (self.input_size, self.input_size),
            (0.0, 0.0, 0.0),
            swapRB=True,
        )
        prediction = self._session.run(
            [self._output],
            {self._target_input: blob, self._source_input: self.latent(source_face)},
        )[0]
        fake = prediction.transpose(0, 2, 3, 1)[0]
        swapped = np.clip(fake * 255.0, 0, 255).astype(np.uint8)[:, :, ::-1]
        return swapped, aligned, matrix

    def swap(
        self,
        target_image: np.ndarray,
        target_face: Face,
        source_face: Face,
        crop_postprocess: CropPostprocess | None = None,
        paste_back: bool = True,
    ) -> np.ndarray:
        """Swap one face; returns the full image, or just the crop if ``paste_back`` is False."""
        swapped, aligned, matrix = self.swap_crop(target_image, target_face, source_face)
        if crop_postprocess is not None:
            swapped = crop_postprocess(swapped)
        if not paste_back:
            return swapped
        return self._paste_back(target_image, aligned, swapped, matrix)

    @staticmethod
    def _paste_back(
        target_image: np.ndarray,
        aligned: np.ndarray,
        swapped: np.ndarray,
        matrix: np.ndarray,
    ) -> np.ndarray:
        height, width = target_image.shape[:2]
        inverse = cv2.invertAffineTransform(matrix)

        warped = cv2.warpAffine(swapped, inverse, (width, height), borderValue=0.0)

        # Mask = the aligned crop footprint, eroded so the crop border (which is
        # padded with black) never bleeds into the result, then feathered.
        footprint = np.full(aligned.shape[:2], 255.0, dtype=np.float32)
        mask = cv2.warpAffine(footprint, inverse, (width, height), borderValue=0.0)
        mask[mask > 20] = 255

        rows, cols = np.where(mask == 255)
        mask_size = int(np.sqrt((rows.max() - rows.min()) * (cols.max() - cols.min())))
        erode_kernel = np.ones((max(mask_size // 10, 10),) * 2, np.uint8)
        mask = cv2.erode(mask, erode_kernel, iterations=1)
        blur = max(mask_size // 20, 5)
        mask = cv2.GaussianBlur(mask, (2 * blur + 1,) * 2, 0) / 255.0

        mask = mask[:, :, None]
        merged = mask * warped.astype(np.float32) + (1.0 - mask) * target_image.astype(np.float32)
        return merged.astype(np.uint8)

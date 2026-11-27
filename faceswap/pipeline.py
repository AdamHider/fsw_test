"""High level face swap pipeline: source + target images -> swapped image."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .characters import Character
from .config import models_dir as default_models_dir
from .config import requested_device
from .face_analysis import Face, FaceAnalysis
from .ort_session import CUDA, device_label, resolve_providers
from .restorer import AVAILABLE as RESTORERS
from .restorer import NONE, FaceRestorer
from .swapper import FaceSwapper

TARGET_ALL = "all"
TARGET_LARGEST = "largest"
TARGET_CHOICES = (TARGET_ALL, TARGET_LARGEST)


class NoFaceError(RuntimeError):
    """Raised when a face is missing in one of the input images."""

    def __init__(self, stage: str) -> None:
        super().__init__(f"No face detected in the {stage} image")
        self.stage = stage


@dataclass
class SwapOptions:
    restore: str = NONE
    codeformer_weight: float = 0.7
    det_thresh: float = 0.5
    target_faces: str = TARGET_ALL

    def validate(self) -> None:
        if self.restore not in RESTORERS:
            raise ValueError(f"restore must be one of {RESTORERS}, got {self.restore!r}")
        if self.target_faces not in TARGET_CHOICES:
            raise ValueError(f"target_faces must be one of {TARGET_CHOICES}")
        if not 0.0 <= self.codeformer_weight <= 1.0:
            raise ValueError("codeformer_weight must be within [0, 1]")
        if not 0.05 <= self.det_thresh <= 0.95:
            raise ValueError("det_thresh must be within [0.05, 0.95]")


@dataclass
class SwapResult:
    image: np.ndarray
    source_faces: list[Face]
    target_faces: list[Face]
    swapped: int
    elapsed_ms: float
    device: str = ""
    #: Which library photo was used for each swapped face (character mode).
    selection: list[str] = field(default_factory=list)
    character: str = ""


class FaceSwapPipeline:
    """Loads the models once and swaps faces on demand."""

    def __init__(self, models_dir: Path | None = None, device: str | None = None) -> None:
        self._models_dir = Path(models_dir or default_models_dir())
        self._providers = resolve_providers(device or requested_device())
        self.device = device_label(self._providers)

        self.analysis = FaceAnalysis(providers=self._providers, models_dir=self._models_dir)
        self.swapper = FaceSwapper(providers=self._providers, models_dir=self._models_dir)
        self._restorers: dict[str, FaceRestorer] = {}

    @property
    def on_gpu(self) -> bool:
        return CUDA in self._providers

    def restorer(self, kind: str, weight: float = 0.7) -> FaceRestorer:
        if kind == NONE:
            raise ValueError("No restorer selected")
        restorer = self._restorers.get(kind)
        if restorer is None:
            restorer = FaceRestorer(
                kind,
                providers=self._providers,
                models_dir=self._models_dir,
                codeformer_weight=weight,
            )
            self._restorers[kind] = restorer
        restorer.codeformer_weight = float(weight)
        return restorer

    def swap(
        self, source: np.ndarray, target: np.ndarray, options: SwapOptions | None = None
    ) -> SwapResult:
        """Swap every selected target face with the identity of ``source``."""
        options = options or SwapOptions()
        options.validate()
        _check_image(source, "source")

        started = time.perf_counter()
        source_faces = self.analysis.analyse(source, det_thresh=options.det_thresh)
        if not source_faces:
            raise NoFaceError("source")

        target_faces, selected, enhance = self._prepare_target(target, options)
        result = target
        for face in selected:
            result = self.swapper.swap(result, face, source_faces[0], crop_postprocess=enhance)

        return SwapResult(
            image=result,
            source_faces=source_faces,
            target_faces=target_faces,
            swapped=len(selected),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            device=self.device,
        )

    def swap_with_character(
        self, target: np.ndarray, character: Character, options: SwapOptions | None = None
    ) -> SwapResult:
        """Swap using a character library, choosing the best photo per target face."""
        options = options or SwapOptions()
        options.validate()

        started = time.perf_counter()
        target_faces, selected, enhance = self._prepare_target(target, options)
        result = target
        used, labels = [], []
        for face in selected:
            index = character.best_index(face)
            source_face = character.face_at(index)
            used.append(source_face)
            labels.append(character.describe(index))
            result = self.swapper.swap(result, face, source_face, crop_postprocess=enhance)

        return SwapResult(
            image=result,
            source_faces=used,
            target_faces=target_faces,
            swapped=len(selected),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            device=self.device,
            selection=labels,
            character=character.name,
        )

    def _prepare_target(
        self, target: np.ndarray, options: SwapOptions
    ) -> tuple[list[Face], list[Face], Callable[[np.ndarray], np.ndarray] | None]:
        _check_image(target, "target")
        target_faces = self.analysis.detect(target, det_thresh=options.det_thresh)
        if not target_faces:
            raise NoFaceError("target")
        # target_faces is sorted largest first, so "largest" is simply the head.
        selected = target_faces if options.target_faces == TARGET_ALL else target_faces[:1]
        enhance = None
        if options.restore != NONE:
            enhance = self.restorer(options.restore, options.codeformer_weight).restore
        return target_faces, selected, enhance


def _check_image(image: np.ndarray, name: str) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError(f"{name} image must be a numpy array, got {type(image)!r}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"{name} image must be HxWx3, got shape {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"{name} image must be uint8, got {image.dtype}")

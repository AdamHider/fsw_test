from pathlib import Path

import cv2
import numpy as np
import pytest

from faceswap.models import missing_models

ASSETS = Path(__file__).parent / "assets"

requires_models = pytest.mark.skipif(
    bool(missing_models()),
    reason="ONNX weights not downloaded (run scripts/download_models.py)",
)


@pytest.fixture(scope="session")
def pipeline():
    from faceswap import FaceSwapPipeline

    return FaceSwapPipeline()


@pytest.fixture(scope="session")
def source_image() -> np.ndarray:
    return cv2.imread(str(ASSETS / "source_face.jpg"))


@pytest.fixture(scope="session")
def target_image() -> np.ndarray:
    return cv2.imread(str(ASSETS / "target_group.jpg"))

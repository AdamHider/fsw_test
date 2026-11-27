import numpy as np
import pytest
from conftest import requires_models

from faceswap import NoFaceError, SwapOptions
from faceswap.face_analysis import Face
from faceswap.pipeline import TARGET_ALL, TARGET_LARGEST

pytestmark = requires_models


def _center(face: Face) -> np.ndarray:
    return (face.bbox[:2] + face.bbox[2:]) / 2.0


def _mask_out(image: np.ndarray, region: tuple[slice, slice]) -> np.ndarray:
    masked = image.copy()
    masked[region] = 0
    return masked


def _closest(faces: list[Face], reference: Face) -> Face:
    return min(faces, key=lambda face: np.linalg.norm(_center(face) - _center(reference)))


def test_swap_returns_image_of_the_same_shape(pipeline, source_image, target_image):
    result = pipeline.swap(source_image, target_image, SwapOptions(target_faces=TARGET_LARGEST))
    assert result.image.shape == target_image.shape
    assert result.image.dtype == np.uint8
    assert result.swapped == 1
    assert len(result.target_faces) > 1


def test_detector_finds_faces_and_landmarks(pipeline, target_image):
    faces = pipeline.analysis.analyse(target_image)
    assert len(faces) == 6
    assert faces[0].area >= faces[-1].area, "faces must be sorted largest first"
    for face in faces:
        assert face.kps.shape == (5, 2)
        assert 0.5 <= face.det_score <= 1.0
        assert face.normed_embedding.shape == (512,)
        assert np.isclose(np.linalg.norm(face.normed_embedding), 1.0, atol=1e-5)


def test_swapped_face_takes_the_source_identity(pipeline, source_image, target_image):
    result = pipeline.swap(source_image, target_image, SwapOptions(target_faces=TARGET_LARGEST))
    chosen = result.target_faces[0]

    after = _closest(pipeline.analysis.analyse(result.image), chosen)
    before = _closest(pipeline.analysis.analyse(target_image), chosen)
    source_embedding = result.source_faces[0].normed_embedding

    similarity_after = float(after.normed_embedding @ source_embedding)
    similarity_before = float(before.normed_embedding @ source_embedding)

    assert similarity_after > 0.5, (
        f"swapped face should resemble the source ({similarity_after:.2f})"
    )
    assert similarity_after > similarity_before, "swap must move the identity towards the source"


def test_pixels_outside_the_face_are_untouched(pipeline, source_image, target_image):
    result = pipeline.swap(source_image, target_image, SwapOptions(target_faces=TARGET_LARGEST))
    x1, y1, x2, y2 = result.target_faces[0].bbox.astype(int)
    # The blended footprint is an aligned square, which can be up to one face
    # size larger than the detection box on every side.
    pad = max(x2 - x1, y2 - y1)

    region = (slice(max(y1 - pad, 0), y2 + pad), slice(max(x1 - pad, 0), x2 + pad))
    actual = result.image.copy()
    actual[region] = 0

    assert np.array_equal(actual, _mask_out(target_image, region)), (
        "background outside the face must stay identical"
    )
    assert not np.array_equal(target_image[region], result.image[region]), (
        "the face region must change"
    )


def test_swap_is_deterministic(pipeline, source_image, target_image):
    first = pipeline.swap(source_image, target_image, SwapOptions(target_faces=TARGET_LARGEST))
    second = pipeline.swap(source_image, target_image, SwapOptions(target_faces=TARGET_LARGEST))
    assert np.array_equal(first.image, second.image)


def test_swapping_all_faces_covers_every_detection(pipeline, source_image, target_image):
    result = pipeline.swap(source_image, target_image, SwapOptions(target_faces=TARGET_ALL))
    assert result.swapped == len(result.target_faces)


@pytest.mark.parametrize("restorer", ["gfpgan", "codeformer"])
def test_restoration_keeps_geometry_and_changes_appearance(
    pipeline, source_image, target_image, restorer
):
    plain = pipeline.swap(source_image, target_image, SwapOptions(target_faces=TARGET_LARGEST))
    restored = pipeline.swap(
        source_image,
        target_image,
        SwapOptions(restore=restorer, codeformer_weight=0.7, target_faces=TARGET_LARGEST),
    )
    assert restored.image.shape == plain.image.shape
    assert restored.image.dtype == np.uint8
    difference = np.abs(restored.image.astype(int) - plain.image.astype(int)).mean()
    assert difference > 0.05, "restoration should visibly alter the swapped face"

    faces = pipeline.analysis.analyse(restored.image)
    assert faces, "a restored face must still be detectable"


def test_missing_source_face_raises(pipeline, source_image):
    blank = np.full((256, 256, 3), 127, dtype=np.uint8)
    with pytest.raises(NoFaceError) as error:
        pipeline.swap(blank, source_image, SwapOptions())
    assert error.value.stage == "source"
    assert "source" in str(error.value)


def test_missing_target_face_raises(pipeline, source_image):
    blank = np.full((256, 256, 3), 127, dtype=np.uint8)
    with pytest.raises(NoFaceError) as error:
        pipeline.swap(source_image, blank, SwapOptions())
    assert error.value.stage == "target"
    assert "target" in str(error.value)


def test_invalid_image_is_rejected(pipeline, source_image):
    with pytest.raises(ValueError, match="HxWx3"):
        pipeline.swap(np.zeros((64, 64), dtype=np.uint8), source_image, SwapOptions())
    with pytest.raises(ValueError, match="uint8"):
        pipeline.swap(np.zeros((64, 64, 3), dtype=np.float32), source_image, SwapOptions())
    with pytest.raises(TypeError):
        pipeline.swap("not an image", source_image, SwapOptions())


def test_option_validation():
    with pytest.raises(ValueError):
        SwapOptions(restore="magic").validate()
    with pytest.raises(ValueError):
        SwapOptions(target_faces="none").validate()
    with pytest.raises(ValueError):
        SwapOptions(codeformer_weight=2.0).validate()
    with pytest.raises(ValueError):
        SwapOptions(det_thresh=0.0).validate()


def test_on_gpu_matches_reported_device(pipeline):
    """The UI status line must agree with the provider actually in use."""
    assert pipeline.on_gpu == pipeline.device.startswith("CUDA")

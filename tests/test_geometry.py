import cv2
import numpy as np
import pytest

from faceswap.geometry import (
    ARCFACE_TEMPLATE_112,
    estimate_norm,
    norm_crop,
    template_for,
    umeyama,
)


def _apply(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    homogeneous = np.hstack([points, np.ones((len(points), 1))])
    return (matrix @ homogeneous.T).T[:, :2]


def test_umeyama_recovers_a_known_similarity():
    rng = np.random.default_rng(42)
    src = rng.uniform(-50, 50, (5, 2))
    angle, scale, shift = np.deg2rad(23.0), 1.7, np.array([12.0, -9.0])
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    dst = scale * src @ rotation.T + shift

    recovered = umeyama(src, dst)
    np.testing.assert_allclose(_apply(recovered, src), dst, atol=1e-8)
    np.testing.assert_allclose(recovered[:2, :2], scale * rotation, atol=1e-8)


def test_umeyama_rejects_degenerate_points():
    with pytest.raises(ValueError):
        umeyama(np.zeros((5, 2)), np.random.default_rng(0).uniform(0, 10, (5, 2)))


def test_template_is_the_arcface_baseline_at_112():
    np.testing.assert_allclose(template_for(112), ARCFACE_TEMPLATE_112)


def test_template_scales_uniformly_for_larger_crops():
    np.testing.assert_allclose(template_for(512), template_for(128) * 4.0, rtol=1e-6)


def test_template_rejects_unsupported_size():
    with pytest.raises(ValueError):
        template_for(100)


def test_norm_crop_maps_landmarks_onto_the_template():
    template = template_for(112)
    # Landmarks are the template seen through a known similarity transform;
    # a similarity transform can only fit point sets that are similar to each other.
    forward = umeyama(template, template * 1.6 + np.array([25.0, 40.0]))
    landmarks = _apply(forward, template).astype(np.float32)
    image = np.zeros((256, 256, 3), dtype=np.uint8)

    crop, matrix = norm_crop(image, landmarks, 112)

    assert crop.shape == (112, 112, 3)
    recovered = _apply(np.vstack([matrix, [0, 0, 1]]), landmarks)
    np.testing.assert_allclose(recovered, template, atol=1e-3)


def test_norm_crop_preserves_pixel_content():
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    image[:, 64:] = 255
    landmarks = np.array([[30, 40], [80, 40], [55, 64], [38, 88], [74, 88]], dtype=np.float32)

    crop, _ = norm_crop(image, landmarks, 112)

    assert crop.mean() > 0, "aligned crop should contain the bright half of the image"


def test_estimate_norm_returns_affine_matrix():
    landmarks = np.array([[30, 40], [80, 40], [55, 64], [38, 88], [74, 88]], dtype=np.float32)
    matrix = estimate_norm(landmarks, 128)
    assert matrix.shape == (2, 3)
    assert matrix.dtype == np.float32


def test_norm_crop_handles_upscaled_source():
    image = cv2.resize(np.full((64, 64, 3), 200, np.uint8), (256, 256))
    landmarks = np.array([[60, 80], [160, 80], [110, 128], [76, 176], [148, 176]], dtype=np.float32)
    crop, _ = norm_crop(image, landmarks, 512)
    assert crop.shape == (512, 512, 3)

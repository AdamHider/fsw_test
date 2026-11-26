"""Face alignment primitives.

InsightFace aligns faces with the 5-point ArcFace template using a similarity
transform estimated on the detected landmarks. We implement the estimator
directly (Umeyama, 1991) so no scikit-image dependency is required.
"""

from __future__ import annotations

import cv2
import numpy as np

# 5-point template in a 112x112 ArcFace crop: left eye, right eye, nose,
# left mouth corner, right mouth corner.
ARCFACE_TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def template_for(image_size: int) -> np.ndarray:
    """Scale the ArcFace template to ``image_size`` (multiple of 112 or 128)."""
    if image_size % 112 == 0:
        ratio, dx = image_size / 112.0, 0.0
    elif image_size % 128 == 0:
        ratio, dx = image_size / 128.0, 8.0 * image_size / 128.0
    else:
        raise ValueError(f"image_size must be a multiple of 112 or 128, got {image_size}")
    dst = ARCFACE_TEMPLATE_112 * np.float32(ratio)
    dst[:, 0] += np.float32(dx)
    return dst.astype(np.float32)


def umeyama(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform (rotation, uniform scale, translation).

    Returns a 3x3 homogeneous matrix mapping ``src`` points onto ``dst``.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    num, dim = src.shape

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean

    cov = dst_demean.T @ src_demean / num
    signs = np.ones(dim)
    if np.linalg.det(cov) < 0:
        signs[dim - 1] = -1

    u, s, vt = np.linalg.svd(cov)
    if np.linalg.matrix_rank(cov) == dim - 1 and np.linalg.det(u) * np.linalg.det(vt) < 0:
        signs[dim - 1] = -1

    rotation = u @ np.diag(signs) @ vt
    variance = src_demean.var(axis=0).sum()
    if variance <= 0:
        raise ValueError("Degenerate landmarks: cannot estimate alignment transform")
    scale = float(s @ signs) / variance

    matrix = np.eye(dim + 1)
    matrix[:dim, :dim] = scale * rotation
    matrix[:dim, dim] = dst_mean - matrix[:dim, :dim] @ src_mean
    return matrix


def estimate_norm(landmarks: np.ndarray, image_size: int = 112) -> np.ndarray:
    """Estimate the 2x3 affine matrix bringing ``landmarks`` onto the template."""
    landmarks = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    return umeyama(landmarks, template_for(image_size))[:2].astype(np.float32)


def norm_crop(
    image: np.ndarray, landmarks: np.ndarray, image_size: int = 112
) -> tuple[np.ndarray, np.ndarray]:
    """Align ``image`` to a square, template-normalised crop.

    Returns the crop and the affine matrix used to produce it.
    """
    matrix = estimate_norm(landmarks, image_size)
    crop = cv2.warpAffine(image, matrix, (image_size, image_size), borderValue=0.0)
    return crop, matrix

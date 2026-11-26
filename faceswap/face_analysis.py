"""Face detection (SCRFD) and identity encoding (ArcFace), via ONNX Runtime.

Both models come from the InsightFace ``buffalo_l`` bundle. Pre/post-processing
mirrors the reference implementation so results match InsightFace exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .geometry import norm_crop
from .models import ensure_model
from .ort_session import create_session

_FEAT_STRIDES = (8, 16, 32)
_ANCHORS_PER_LOCATION = 2
_DET_MEAN = 127.5
_DET_STD = 128.0
_REC_MEAN = 127.5
_REC_STD = 127.5
_REC_SIZE = 112


@dataclass
class Face:
    """A detected face: bounding box, 5 landmarks and optionally an embedding."""

    bbox: np.ndarray  # x1, y1, x2, y2 in pixels
    kps: np.ndarray  # 5x2 landmarks in pixels
    det_score: float
    embedding: np.ndarray | None = field(default=None, repr=False)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return float(max(0.0, x2 - x1) * max(0.0, y2 - y1))

    @property
    def normed_embedding(self) -> np.ndarray:
        if self.embedding is None:
            raise ValueError("Face has no embedding; run FaceAnalysis.analyse() first")
        return self.embedding / np.linalg.norm(self.embedding)


def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    preds = []
    for i in range(0, distance.shape[1], 2):
        preds.append(points[:, i % 2] + distance[:, i])
        preds.append(points[:, i % 2 + 1] + distance[:, i + 1])
    return np.stack(preds, axis=-1)


def _nms(dets: np.ndarray, threshold: float = 0.4) -> list[int]:
    """Greedy non-maximum suppression over ``[x1, y1, x2, y2, score]`` rows."""
    x1, y1, x2, y2, scores = (dets[:, i] for i in range(5))
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        current = order[0]
        keep.append(int(current))
        xx1 = np.maximum(x1[current], x1[order[1:]])
        yy1 = np.maximum(y1[current], y1[order[1:]])
        xx2 = np.minimum(x2[current], x2[order[1:]])
        yy2 = np.minimum(y2[current], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        iou = inter / (areas[current] + areas[order[1:]] - inter)
        order = order[np.where(iou <= threshold)[0] + 1]
    return keep


def _letterbox(image: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Resize preserving aspect ratio into ``size`` (w, h), padded with zeros."""
    width, height = size
    ratio = min(width / image.shape[1], height / image.shape[0])
    new_size = (
        max(1, int(round(image.shape[1] * ratio))),
        max(1, int(round(image.shape[0] * ratio))),
    )
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[: new_size[1], : new_size[0]] = cv2.resize(
        image, new_size, interpolation=cv2.INTER_LINEAR
    )
    return canvas, ratio


class FaceAnalysis:
    """Detects faces and encodes their identity."""

    def __init__(
        self,
        providers: list[str] | None = None,
        models_dir: Path | None = None,
        det_size: tuple[int, int] = (640, 640),
        det_thresh: float = 0.5,
        nms_thresh: float = 0.4,
    ) -> None:
        det_path = ensure_model("det_10g.onnx", models_dir)
        rec_path = ensure_model("w600k_r50.onnx", models_dir)

        self._det = create_session(det_path, providers)
        self._rec = create_session(rec_path, providers)
        self._det_input = self._det.get_inputs()[0].name
        self._rec_input = self._rec.get_inputs()[0].name

        self.det_size = det_size
        self.det_thresh = det_thresh
        self.nms_thresh = nms_thresh

        # SCRFD exposes 3 strides x (score, bbox, 5 keypoints).
        outputs = len(self._det.get_outputs())
        if outputs != 9:
            raise RuntimeError(
                f"det_10g.onnx returned {outputs} outputs, expected 9 "
                "(3 strides x score/bbox/keypoints). Wrong or corrupt model file?"
            )

    def detect(
        self, image: np.ndarray, max_num: int = 0, det_thresh: float | None = None
    ) -> list[Face]:
        """Detect faces in a BGR image, largest first."""
        threshold = self.det_thresh if det_thresh is None else float(det_thresh)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected a BGR image of shape (H, W, 3), got {image.shape}")

        canvas, ratio = _letterbox(image, self.det_size)
        blob = cv2.dnn.blobFromImage(
            canvas,
            1.0 / _DET_STD,
            self.det_size,
            (_DET_MEAN, _DET_MEAN, _DET_MEAN),
            swapRB=True,
        )
        outputs = self._det.run(None, {self._det_input: blob})

        scores_list, bboxes_list, kpss_list = [], [], []
        feature_map_count = len(_FEAT_STRIDES)
        for index, stride in enumerate(_FEAT_STRIDES):
            scores = outputs[index].reshape(-1)
            bbox_preds = outputs[index + feature_map_count].reshape(-1, 4) * stride
            kps_preds = outputs[index + 2 * feature_map_count].reshape(-1, 10) * stride

            height, width = self.det_size[1] // stride, self.det_size[0] // stride
            centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
            centers = (centers * stride).reshape(-1, 2)
            centers = np.repeat(centers, _ANCHORS_PER_LOCATION, axis=0)

            keep = np.where(scores >= threshold)[0]
            if keep.size == 0:
                continue
            scores_list.append(scores[keep])
            bboxes_list.append(_distance2bbox(centers, bbox_preds)[keep])
            kpss_list.append(_distance2kps(centers, kps_preds)[keep].reshape(-1, 5, 2))

        if not scores_list:
            return []

        scores = np.concatenate(scores_list)
        bboxes = np.concatenate(bboxes_list) / ratio
        kpss = np.concatenate(kpss_list) / ratio

        proposals = np.hstack([bboxes, scores[:, None]]).astype(np.float32)
        keep = _nms(proposals, self.nms_thresh)
        bboxes, kpss, scores = bboxes[keep], kpss[keep], scores[keep]

        height, width = image.shape[:2]
        faces = []
        for bbox, kps, score in zip(bboxes, kpss, scores, strict=True):
            bbox = np.clip(bbox, [0, 0, 0, 0], [width, height, width, height])
            faces.append(
                Face(
                    bbox=bbox.astype(np.float32),
                    kps=kps.astype(np.float32),
                    det_score=float(score),
                )
            )

        faces.sort(key=lambda face: face.area, reverse=True)
        if max_num > 0:
            faces = faces[:max_num]
        return faces

    def embed(self, image: np.ndarray, faces: list[Face]) -> list[Face]:
        """Fill ``embedding`` for every face using the ArcFace encoder."""
        for face in faces:
            crop, _ = norm_crop(image, face.kps, _REC_SIZE)
            blob = cv2.dnn.blobFromImage(
                crop,
                1.0 / _REC_STD,
                (_REC_SIZE, _REC_SIZE),
                (_REC_MEAN,) * 3,
                swapRB=True,
            )
            face.embedding = (
                self._rec.run(None, {self._rec_input: blob})[0].reshape(-1).astype(np.float32)
            )
        return faces

    def analyse(
        self, image: np.ndarray, max_num: int = 0, det_thresh: float | None = None
    ) -> list[Face]:
        """Detect faces and encode them in one call."""
        return self.embed(image, self.detect(image, max_num=max_num, det_thresh=det_thresh))

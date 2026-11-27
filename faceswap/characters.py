"""Character library: named sets of face photos with precomputed embeddings.

A character is created once from one or more photos. Every photo is analysed a
single time; the face embedding, its detection box/landmarks and quality
metrics are stored on disk. When swapping, the library picks the entry that
suits the target best: sharp, large, confidently detected crops win, and among
them the one whose head pose is closest to the target face.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .config import characters_dir as default_characters_dir
from .face_analysis import Face, FaceAnalysis

#: Quality is a weighted sum of min-max normalised metrics. Sharpness and face
#: size dominate because measurements show they drive identity transfer (a
#: blurry source drops identity similarity from 0.87 to 0.36, while a 20 degree
#: pose mismatch costs only ~0.03), so pose is a light tie-breaker at best.
QUALITY_WEIGHTS = (0.2, 0.45, 0.35)  # det_score, sharpness, face size
POSE_WEIGHT = 0.1


def _slug(name: str) -> str:
    slug = re.sub(r"[^\w\-]+", "_", name.strip(), flags=re.UNICODE).strip("_-").lower()
    if not slug:
        raise ValueError(f"Имя персонажа {name!r} не содержит допустимых символов")
    return slug


def pose_signature(kps: np.ndarray) -> tuple[float, float]:
    """Rough (yaw, pitch) proxy computed from the five ArcFace landmarks.

    Yaw compares nose-to-eye distances, pitch compares nose-to-eyes against
    nose-to-mouth. Both are scale-free ratios, so they are only meaningful as a
    relative measure between faces - which is exactly how they are used.
    """
    left_eye, right_eye, nose, left_mouth, right_mouth = np.asarray(kps, dtype=np.float32)
    yaw = float(
        np.log(
            max(float(np.linalg.norm(nose - left_eye)), 1e-3)
            / max(float(np.linalg.norm(nose - right_eye)), 1e-3)
        )
    )
    eyes_mid = (left_eye + right_eye) / 2.0
    mouth_mid = (left_mouth + right_mouth) / 2.0
    pitch = float(
        np.log(
            max(float(np.linalg.norm(nose - eyes_mid)), 1e-3)
            / max(float(np.linalg.norm(mouth_mid - nose)), 1e-3)
        )
    )
    return yaw, pitch


def _sharpness(image: np.ndarray, bbox: np.ndarray) -> float:
    x1, y1, x2, y2 = (int(v) for v in bbox)
    crop = image[max(y1, 0) : max(y2, 0), max(x1, 0) : max(x2, 0)]
    if crop.size == 0:
        return 0.0
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def _normalise(values: np.ndarray) -> np.ndarray:
    low, high = float(values.min()), float(values.max())
    if high - low < 1e-9:
        return np.ones_like(values)
    return (values - low) / (high - low)


@dataclass
class LibraryFace:
    """One photo of a character, with everything needed to reuse its identity."""

    image: str  # path relative to the character directory
    bbox: np.ndarray
    kps: np.ndarray
    det_score: float
    sharpness: float
    yaw: float
    pitch: float

    @property
    def size(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return float(max(0.0, x2 - x1) * max(0.0, y2 - y1))

    def to_dict(self) -> dict:
        return {
            "image": self.image,
            "bbox": [float(v) for v in self.bbox],
            "kps": [[float(x), float(y)] for x, y in self.kps],
            "det_score": self.det_score,
            "sharpness": self.sharpness,
            "yaw": self.yaw,
            "pitch": self.pitch,
        }

    @classmethod
    def from_dict(cls, data: dict) -> LibraryFace:
        return cls(
            image=data["image"],
            bbox=np.array(data["bbox"], dtype=np.float32),
            kps=np.array(data["kps"], dtype=np.float32),
            det_score=float(data["det_score"]),
            sharpness=float(data["sharpness"]),
            yaw=float(data["yaw"]),
            pitch=float(data["pitch"]),
        )


@dataclass
class Character:
    """A named set of faces; ``embeddings[i]`` belongs to ``faces[i]``."""

    name: str
    slug: str
    path: Path
    faces: list[LibraryFace] = field(default_factory=list)
    embeddings: np.ndarray = field(default_factory=lambda: np.zeros((0, 512), np.float32))

    def __len__(self) -> int:
        return len(self.faces)

    def face_at(self, index: int) -> Face:
        entry = self.faces[index]
        return Face(
            bbox=entry.bbox,
            kps=entry.kps,
            det_score=entry.det_score,
            embedding=self.embeddings[index],
        )

    def quality(self) -> np.ndarray:
        """Per-face quality in [0, 1]: weighted confidence, sharpness and size."""
        w_det, w_sharp, w_size = QUALITY_WEIGHTS
        return (
            w_det * _normalise(np.array([f.det_score for f in self.faces]))
            + w_sharp * _normalise(np.array([f.sharpness for f in self.faces]))
            + w_size * _normalise(np.array([f.size for f in self.faces]))
        )

    def best_index(self, target: Face | None = None, pose_weight: float = POSE_WEIGHT) -> int:
        """Pick the library face that should look best on ``target``.

        Quality dominates; pose similarity only breaks near-ties, because a
        blurry or tiny face damages the identity transfer far more than a pose
        mismatch does (see ``QUALITY_WEIGHTS``).
        """
        if not self.faces:
            raise ValueError(f"У персонажа {self.name!r} нет лиц")
        quality = self.quality()
        if target is None or len(self.faces) == 1:
            return int(np.argmax(quality))

        target_yaw, target_pitch = pose_signature(target.kps)
        pose = np.array(
            [abs(f.yaw - target_yaw) + 0.5 * abs(f.pitch - target_pitch) for f in self.faces]
        )
        span = float(pose.max() - pose.min())
        pose_score = (pose - pose.min()) / span if span > 1e-9 else np.zeros_like(pose)
        return int(np.argmax(quality - pose_weight * pose_score))

    def best_face(self, target: Face | None = None, pose_weight: float = POSE_WEIGHT) -> Face:
        return self.face_at(self.best_index(target, pose_weight))

    def describe(self, index: int) -> str:
        entry = self.faces[index]
        return (
            f"кадр {index + 1}/{len(self.faces)} · yaw {entry.yaw:+.2f} · "
            f"резкость {entry.sharpness:.0f} · лицо {entry.size**0.5:.0f}px"
        )


class CharacterLibrary:
    """On-disk collection of characters under ``FACESWAP_CHARACTERS_DIR``."""

    def __init__(self, root: Path | None = None, analysis: FaceAnalysis | None = None) -> None:
        self.root = Path(root or default_characters_dir())
        self._analysis = analysis

    @property
    def analysis(self) -> FaceAnalysis:
        if self._analysis is None:
            self._analysis = FaceAnalysis()
        return self._analysis

    def names(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(path.name for path in self.root.iterdir() if (path / "meta.json").is_file())

    def summary(self) -> list[tuple[str, int]]:
        """Display names with their number of stored faces."""
        result = []
        for slug in self.names():
            try:
                character = self.get(slug)
            except (OSError, ValueError, KeyError):
                continue
            result.append((character.name, len(character)))
        return result

    def get(self, name: str) -> Character:
        path = self.root / _slug(name)
        meta_path = path / "meta.json"
        if not meta_path.is_file():
            raise KeyError(f"Персонаж {name!r} не найден")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        embeddings = np.load(path / "embeddings.npz")["embeddings"].astype(np.float32)
        faces = [LibraryFace.from_dict(item) for item in meta["faces"]]
        if len(faces) != len(embeddings):
            raise ValueError(
                f"Библиотека персонажа {name!r} повреждена: метаданные и векторы расходятся"
            )
        return Character(
            name=meta["name"], slug=path.name, path=path, faces=faces, embeddings=embeddings
        )

    def add(self, name: str, images: list[np.ndarray]) -> Character:
        """Analyse ``images`` and store their largest faces under ``name``."""
        slug = _slug(name)
        path = self.root / slug
        try:
            character = self.get(name)
        except KeyError:
            character = Character(name=name.strip(), slug=slug, path=path)

        photos = path / "photos"
        photos.mkdir(parents=True, exist_ok=True)

        added = 0
        for image in images:
            faces = self.analysis.analyse(image, max_num=1)
            if not faces:
                continue
            face = faces[0]
            yaw, pitch = pose_signature(face.kps)
            index = len(character.faces) + 1
            photo_path = photos / f"{index:04d}.jpg"
            cv2.imwrite(str(photo_path), image)
            character.faces.append(
                LibraryFace(
                    image=str(photo_path.relative_to(path)),
                    bbox=face.bbox,
                    kps=face.kps,
                    det_score=float(face.det_score),
                    sharpness=_sharpness(image, face.bbox),
                    yaw=yaw,
                    pitch=pitch,
                )
            )
            character.embeddings = np.vstack(
                [character.embeddings, face.normed_embedding[None].astype(np.float32)]
            )
            added += 1

        if added == 0:
            raise ValueError("Лицо не найдено ни на одном из загруженных фото")

        self._save(character)
        return character

    def delete(self, name: str) -> None:
        path = self.root / _slug(name)
        if not (path / "meta.json").is_file():
            raise KeyError(f"Персонаж {name!r} не найден")
        shutil.rmtree(path)

    def _save(self, character: Character) -> None:
        character.path.mkdir(parents=True, exist_ok=True)
        meta = {
            "name": character.name,
            "slug": character.slug,
            "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "faces": [face.to_dict() for face in character.faces],
        }
        (character.path / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        np.savez_compressed(character.path / "embeddings.npz", embeddings=character.embeddings)

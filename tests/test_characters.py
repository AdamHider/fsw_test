"""Character library: storage, face scoring and pipeline integration."""

import json

import cv2
import numpy as np
import pytest
from conftest import requires_models

from faceswap.characters import CharacterLibrary, pose_signature
from faceswap.geometry import template_for
from faceswap.pipeline import TARGET_LARGEST, SwapOptions

pytestmark = requires_models


def _rotated(image: np.ndarray, degrees: float) -> np.ndarray:
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1.0)
    return cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)


@pytest.fixture()
def library(tmp_path, pipeline):
    return CharacterLibrary(tmp_path / "characters", pipeline.analysis)


def test_add_persists_photo_metadata_and_embedding(library, source_image):
    character = library.add("Аня", [source_image])

    assert character.name == "Аня"
    assert character.slug == "аня"
    assert len(character) == 1
    assert character.embeddings.shape == (1, 512)
    assert np.isclose(np.linalg.norm(character.embeddings[0]), 1.0, atol=1e-5)
    assert (character.path / "photos" / "0001.jpg").is_file()
    assert (character.path / "meta.json").is_file()

    reloaded = library.get("Аня")
    np.testing.assert_allclose(reloaded.embeddings, character.embeddings, atol=1e-6)
    assert reloaded.faces[0].image == "photos/0001.jpg"


def test_adding_more_photos_appends(library, source_image, target_image):
    library.add("Аня", [source_image])
    character = library.add("Аня", [target_image])

    assert len(character) == 2
    assert [face.image for face in character.faces] == ["photos/0001.jpg", "photos/0002.jpg"]


def test_photo_without_a_face_is_rejected(library):
    with pytest.raises(ValueError, match="Лицо не найдено"):
        library.add("Пусто", [np.full((64, 64, 3), 127, dtype=np.uint8)])


def test_names_summary_and_delete(library, source_image):
    library.add("Аня", [source_image])
    assert library.names() == ["аня"]
    assert library.summary() == [("Аня", 1)]

    library.delete("Аня")
    assert library.names() == []
    assert not (library.root / "аня").exists()


def test_corrupted_library_is_detected(library, source_image):
    character = library.add("Аня", [source_image])
    np.savez_compressed(
        character.path / "embeddings.npz", embeddings=np.zeros((2, 512), np.float32)
    )

    with pytest.raises(ValueError, match="повреждена"):
        library.get("Аня")


def test_pose_signature_reacts_to_yaw_and_ignores_roll(pipeline, source_image):
    template = template_for(112)
    frontal = pose_signature(template)
    turned = template.copy()
    turned[2, 0] += 12.0  # nose shifts sideways: the head is turned, not rolled
    assert pose_signature(turned)[0] > frontal[0] + 0.1

    # In-plane rotation (roll) must not be mistaken for a head turn.
    face = pipeline.analysis.analyse(source_image)[0]
    rolled = pipeline.analysis.analyse(_rotated(source_image, 25))
    assert rolled, "rotated face should still be detectable"
    assert abs(pose_signature(rolled[0].kps)[0] - pose_signature(face.kps)[0]) < 0.15


def test_quality_credits_each_strength(library, source_image, target_image):
    """Faces that win different metrics must all keep a non-zero score.

    A product of min-max normalised metrics collapses to zero here, because no
    single photo is best in every dimension.
    """
    character = library.add("Аня", [source_image, target_image])
    quality = character.quality()

    assert (quality > 0).all()
    assert not np.allclose(quality[0], quality[1])


def test_best_face_prefers_a_sharp_photo(library, pipeline, source_image, target_image):
    blurred = cv2.GaussianBlur(source_image, (0, 0), 6)
    character = library.add("Аня", [blurred, source_image])
    target_face = pipeline.analysis.detect(target_image, max_num=1)[0]

    assert character.best_index(target_face) == 1
    assert character.best_index() == 1


def test_pose_can_override_quality_when_asked(library, pipeline, source_image, target_image):
    frontal = source_image
    turned = _rotated(source_image, 25)
    character = library.add("Аня", [frontal, turned])
    turned_target = pipeline.analysis.detect(_rotated(target_image, 25), max_num=1)[0]

    # With a strong pose weight the turned candidate must win even if the
    # frontal one scores better on sharpness.
    assert character.best_index(turned_target, pose_weight=100.0) == 1
    assert character.best_index(turned_target, pose_weight=0.0) != 1


def test_swap_with_character_matches_direct_swap(library, pipeline, source_image, target_image):
    character = library.add("Аня", [source_image])
    options = SwapOptions(target_faces=TARGET_LARGEST)

    from_character = pipeline.swap_with_character(target_image, character, options)
    direct = pipeline.swap(source_image, target_image, options)

    assert from_character.character == "Аня"
    assert len(from_character.selection) == 1
    assert "резкость" in from_character.selection[0]
    diff = np.abs(from_character.image.astype(int) - direct.image.astype(int))
    assert diff.mean() < 0.01, "library face must reproduce the direct swap"


def test_character_metadata_is_readable_json(library, source_image):
    character = library.add("Аня", [source_image])
    meta = json.loads((character.path / "meta.json").read_text(encoding="utf-8"))

    assert meta["name"] == "Аня"
    assert len(meta["faces"][0]["kps"]) == 5
    assert meta["faces"][0]["det_score"] > 0.5

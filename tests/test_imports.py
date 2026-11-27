"""Every module must import cleanly and expose the documented public API."""

import importlib

import pytest

MODULES = [
    "faceswap",
    "faceswap.config",
    "faceswap.ort_session",
    "faceswap.models",
    "faceswap.geometry",
    "faceswap.face_analysis",
    "faceswap.swapper",
    "faceswap.restorer",
    "faceswap.characters",
    "faceswap.pipeline",
    "app",
    "scripts.characters",
]


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    assert importlib.import_module(module) is not None


def test_public_api_is_available():
    import faceswap

    names = (
        "Character",
        "CharacterLibrary",
        "FaceSwapPipeline",
        "NoFaceError",
        "SwapOptions",
        "SwapResult",
    )
    for name in names:
        assert hasattr(faceswap, name), f"faceswap.{name} is missing"


def test_cli_entry_points_parse_arguments():
    import app
    import scripts.download_models as download

    assert app.parse_args([]).port == 7860
    assert app.parse_args(["--device", "cpu"]).device == "cpu"
    assert download.main(["--list"]) == 0

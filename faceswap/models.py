"""Model registry: download, verify and locate the ONNX weights.

Models are fetched once into ``FACESWAP_MODELS_DIR`` (``./models`` by default)
and reused afterwards. Downloads are streamed to a temporary file and moved
into place, so an interrupted transfer never leaves a truncated model behind.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import config

BUFFALO_L = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
INSWAPPER = "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
FACEFUSION = "https://huggingface.co/facefusion/models-3.0.0/resolve/main/{name}"

_CHUNK = 1 << 20


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    url: str
    sha256: str
    archive_member: str | None = None
    description: str = ""


REGISTRY: dict[str, ModelSpec] = {
    "det_10g.onnx": ModelSpec(
        filename="det_10g.onnx",
        url=BUFFALO_L,
        archive_member="det_10g.onnx",
        sha256="5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
        description="SCRFD 10G face detector (InsightFace buffalo_l)",
    ),
    "w600k_r50.onnx": ModelSpec(
        filename="w600k_r50.onnx",
        url=BUFFALO_L,
        archive_member="w600k_r50.onnx",
        sha256="4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
        description="ArcFace ResNet-50 identity encoder (InsightFace buffalo_l)",
    ),
    "inswapper_128.onnx": ModelSpec(
        filename="inswapper_128.onnx",
        url=INSWAPPER,
        sha256="e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af",
        description="INSwapper 128x128 face swap model",
    ),
    "gfpgan_1.4.onnx": ModelSpec(
        filename="gfpgan_1.4.onnx",
        url=FACEFUSION.format(name="gfpgan_1.4.onnx"),
        sha256="accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385",
        description="GFPGAN 1.4 face restoration",
    ),
    "codeformer.onnx": ModelSpec(
        filename="codeformer.onnx",
        url=FACEFUSION.format(name="codeformer.onnx"),
        sha256="21710e7ab61c82683576c428e9c1b6fe1ed419586b7b39e394c3449c294b550f",
        description="CodeFormer face restoration",
    ),
}

ProgressFn = Callable[[str, int, int], None]


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path, progress: ProgressFn | None = None) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "faceswap-studio/1.0"})
    with urllib.request.urlopen(request) as response:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        with open(destination, "wb") as handle:
            while chunk := response.read(_CHUNK):
                handle.write(chunk)
                done += len(chunk)
                if progress:
                    progress(url, done, total)


def _extract_member(archive: Path, member: str, destination: Path) -> None:
    with (
        zipfile.ZipFile(archive) as bundle,
        bundle.open(member) as source,
        open(destination, "wb") as target,
    ):
        shutil.copyfileobj(source, target, _CHUNK)


def ensure_model(
    name: str,
    directory: Path | None = None,
    progress: ProgressFn | None = None,
    verify: bool = True,
) -> Path:
    """Return the path to ``name``, downloading it when it is not on disk."""
    if name not in REGISTRY:
        raise KeyError(f"Unknown model {name!r}; known models: {', '.join(REGISTRY)}")

    spec = REGISTRY[name]
    directory = Path(directory or config.models_dir())
    target = directory / spec.filename
    if target.is_file():
        return target

    directory.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {spec.filename} ({spec.description})...", file=sys.stderr)

    with tempfile.TemporaryDirectory(dir=directory, prefix=".download-") as tmp:
        tmp_path = Path(tmp)
        payload = tmp_path / Path(spec.archive_member or spec.filename).name
        _download(spec.url, payload, progress)
        produced = tmp_path / spec.filename
        if spec.archive_member:
            _extract_member(payload, spec.archive_member, produced)
        else:
            payload.replace(produced)

        if verify:
            digest = sha256_of(produced)
            if digest != spec.sha256:
                raise RuntimeError(
                    f"Checksum mismatch for {spec.filename}: expected {spec.sha256}, got "
                    f"{digest}. The download may be corrupted or the upstream file changed."
                )
        shutil.move(str(produced), target)

    return target


def ensure_models(names: list[str] | None = None, directory: Path | None = None) -> dict[str, Path]:
    """Download every requested model that is missing and return their paths."""
    return {name: ensure_model(name, directory) for name in (names or list(REGISTRY))}


def missing_models(directory: Path | None = None) -> list[str]:
    directory = Path(directory or config.models_dir())
    return [name for name in REGISTRY if not (directory / REGISTRY[name].filename).is_file()]

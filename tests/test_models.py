import hashlib
import zipfile

import pytest

from faceswap import models


def test_registry_entries_are_well_formed():
    assert set(models.REGISTRY) == {
        "det_10g.onnx",
        "w600k_r50.onnx",
        "inswapper_128.onnx",
        "gfpgan_1.4.onnx",
        "codeformer.onnx",
    }
    for name, spec in models.REGISTRY.items():
        assert spec.filename == name
        assert spec.url.startswith("https://")
        assert len(spec.sha256) == 64 and int(spec.sha256, 16) >= 0


def test_sha256_of_matches_hashlib(tmp_path):
    payload = b"face swap" * 1000
    file = tmp_path / "blob.bin"
    file.write_bytes(payload)
    assert models.sha256_of(file) == hashlib.sha256(payload).hexdigest()


def test_missing_models_reports_absent_files(tmp_path):
    assert set(models.missing_models(tmp_path)) == set(models.REGISTRY)


def test_ensure_model_uses_existing_file(tmp_path):
    spec = models.REGISTRY["det_10g.onnx"]
    (tmp_path / spec.filename).write_bytes(b"stub")
    path = models.ensure_model("det_10g.onnx", tmp_path)
    assert path == tmp_path / spec.filename


def test_ensure_model_rejects_unknown_name(tmp_path):
    with pytest.raises(KeyError):
        models.ensure_model("nope.onnx", tmp_path)


def test_ensure_model_extracts_from_archive(tmp_path, monkeypatch):
    payload = b"fake onnx payload" * 200
    archive = tmp_path / "bundle.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("bundle/model.onnx", payload)

    spec = models.ModelSpec(
        filename="model.onnx",
        url=archive.as_uri(),
        archive_member="bundle/model.onnx",
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    monkeypatch.setitem(models.REGISTRY, "model.onnx", spec)

    destination = tmp_path / "out"
    path = models.ensure_model("model.onnx", destination)

    assert path == destination / "model.onnx"
    assert path.read_bytes() == payload
    assert not list(destination.glob(".download-*")), "temporary download dirs must be cleaned up"


def test_ensure_model_downloads_plain_file(tmp_path, monkeypatch):
    payload = b"plain file payload"
    source = tmp_path / "weights.bin"
    source.write_bytes(payload)

    spec = models.ModelSpec(
        filename="weights.bin",
        url=source.as_uri(),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    monkeypatch.setitem(models.REGISTRY, "weights.bin", spec)

    path = models.ensure_model("weights.bin", tmp_path / "out")
    assert path.read_bytes() == payload


def test_ensure_model_rejects_corrupted_download(tmp_path, monkeypatch):
    source = tmp_path / "weights.bin"
    source.write_bytes(b"tampered")

    spec = models.ModelSpec(filename="weights.bin", url=source.as_uri(), sha256="0" * 64)
    monkeypatch.setitem(models.REGISTRY, "weights.bin", spec)

    destination = tmp_path / "out"
    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        models.ensure_model("weights.bin", destination)
    assert not (destination / "weights.bin").exists(), "corrupt download must not be kept"

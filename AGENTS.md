# AGENTS.md

Local face-swap app: InsightFace ONNX models (buffalo_l + inswapper_128) run through ONNX Runtime,
with an optional GFPGAN / CodeFormer restoration stage and a Gradio UI. Images never leave the machine.

## Commands

```bash
pip install -r requirements.txt          # CPU; use requirements-cuda.txt for onnxruntime-gpu
python scripts/download_models.py        # fetch weights (--list, --verify)
python scripts/characters.py list|add|show|delete   # face libraries (character profiles)
python app.py --port 7860 --device auto  # run UI (--host, --models-dir, --no-download)
python -m pytest                         # integration tests skip when weights are absent
python -m ruff check . && python -m ruff format .   # lint / format (ruff.toml, line-length 100)
```

Models live in `./models` (`FACESWAP_MODELS_DIR`), results in `./outputs` (`FACESWAP_OUTPUTS_DIR`),
character libraries in `./characters` (`FACESWAP_CHARACTERS_DIR`; gitignored — it holds user photos).

## Design decisions worth knowing

- **No `insightface` pip package.** Its Cython extensions are fragile across Python versions. The
  detector/recogniser preprocessing is reimplemented on plain onnxruntime; `tests/test_geometry.py`
  and the alignment code keep it numerically equal to `insightface.utils.face_align` (~1e-5).
- **inswapper latent**: `normalize(normed_embedding @ emap)`. `emap` is the 512x512 graph
  initialiser named `buff2fs`, cached next to the weights as `inswapper_128.emap.npy` because
  parsing the 530 MB protobuf on every start is slow.
- **CodeFormer weight input is `tensor(double)`** in the ONNX export; `restorer.py` reads the
  declared dtype instead of hardcoding float32.
- **Image conventions**: everything inside `faceswap/` is BGR uint8; Gradio hands over RGB, so
  `app.py` converts at the boundary. Restorers work in RGB [-1, 1] NCHW.
- **Paste-back** uses the reference InsightFace mask (footprint erosion + Gaussian feathering);
  pixels outside the face stay bit-identical, which the pipeline tests assert.
- **New models** go into `faceswap/models.py::REGISTRY` with a URL and SHA-256; downloads are
  streamed to a temp dir, verified, then moved into place. Archive members are extracted by name.
- **Devices** are chosen once per process in `ort_session.resolve_providers`; CUDA falls back to
  CPU with a warning instead of failing.
- **Character libraries** (`faceswap/characters.py`) store one embedding per photo plus quality
  metrics; the swap picks a photo per target face. Quality is a weighted sum of min-max normalised
  metrics (0.2 detection, 0.45 sharpness, 0.35 face size) minus 0.1 x pose distance. Do not go back
  to a product of normalised metrics: it collapses to zero when different photos win different
  metrics. Weights follow measurements (blur costs ~0.5 identity similarity, a 20 degree pose
  mismatch ~0.03).
- **`pipeline.on_gpu` must agree with `pipeline.device`**; a test asserts it. It was inverted once
  and the UI claimed a GPU on CPU-only machines.
- **Listing characters must not require models**: `app._character_choices()` reads only the library
  directory, so the dropdowns are filled at UI build time and API clients see the names too.

"""Pre-fetch the ONNX weights required by the app.

Usage: python scripts/download_models.py [--models-dir DIR] [--list] [--verify]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from faceswap.config import models_dir as default_models_dir  # noqa: E402
from faceswap.models import REGISTRY, ensure_models, missing_models, sha256_of  # noqa: E402


def _progress(url: str, done: int, total: int) -> None:
    if total:
        print(
            f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB",
            end="",
            file=sys.stderr,
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download face swap model weights")
    parser.add_argument("--models-dir", type=Path, default=None, help="target directory")
    parser.add_argument("--list", action="store_true", help="only list the required models")
    parser.add_argument("--verify", action="store_true", help="re-check checksums of local files")
    args = parser.parse_args(argv)

    directory = Path(args.models_dir or default_models_dir())

    if args.list:
        for name, spec in REGISTRY.items():
            state = "ok" if (directory / name).is_file() else "missing"
            print(f"{name:24s} {state:8s} {spec.description}")
            print(f"  url     {spec.url}")
            if spec.archive_member:
                print(f"  inside  {spec.archive_member}")
            print(f"  sha256  {spec.sha256}")
        return 0

    if args.verify:
        failures = []
        for name in REGISTRY:
            path = directory / name
            if not path.is_file():
                failures.append(f"{name}: missing")
            elif sha256_of(path) != REGISTRY[name].sha256:
                failures.append(f"{name}: checksum mismatch")
        print("\n".join(failures) if failures else "All models present and valid.")
        return 1 if failures else 0

    missing = missing_models(directory)
    if not missing:
        print(f"All models already present in {directory}")
        return 0

    print(f"Downloading {len(missing)} model(s) into {directory}")
    ensure_models(missing)
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

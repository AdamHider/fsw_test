"""Manage character face libraries without the web UI.

Usage:
  python scripts/characters.py list
  python scripts/characters.py add NAME PHOTO [PHOTO ...]
  python scripts/characters.py show NAME
  python scripts/characters.py delete NAME
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from faceswap.characters import CharacterLibrary  # noqa: E402
from faceswap.config import characters_dir as default_characters_dir  # noqa: E402


def _library(args: argparse.Namespace) -> CharacterLibrary:
    return CharacterLibrary(Path(args.characters_dir or default_characters_dir()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage character face libraries")
    parser.add_argument("--characters-dir", type=Path, default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list characters")
    add = sub.add_parser("add", help="add photos to a character")
    add.add_argument("name")
    add.add_argument("photos", nargs="+", type=Path)
    show = sub.add_parser("show", help="describe a character")
    show.add_argument("name")
    delete = sub.add_parser("delete", help="delete a character")
    delete.add_argument("name")

    args = parser.parse_args(argv)
    library = _library(args)

    if args.command == "list":
        items = library.summary()
        if not items:
            print("Персонажей пока нет.")
        for name, count in items:
            print(f"{name:24s} {count:3d} фото")
        return 0

    if args.command == "add":
        images, skipped = [], []
        for photo in args.photos:
            image = cv2.imread(str(photo))
            if image is None:
                skipped.append(photo)
            else:
                images.append(image)
        if not images:
            print("Не удалось прочитать ни одного файла.", file=sys.stderr)
            return 1
        try:
            character = library.add(args.name, images)
        except ValueError as error:
            print(f"Ошибка: {error}", file=sys.stderr)
            return 1
        for photo in skipped:
            print(f"пропущено (не читается как изображение): {photo}", file=sys.stderr)
        print(f"Персонаж «{character.name}»: в библиотеке {len(character)} фото.")
        return 0

    if args.command == "show":
        try:
            character = library.get(args.name)
        except KeyError:
            print(f"Персонаж {args.name!r} не найден.", file=sys.stderr)
            return 1
        print(f"{character.name} — {len(character)} фото, каталог {character.path}")
        for index in range(len(character)):
            entry = character.faces[index]
            print(f"  [{index}] {entry.image}  {character.describe(index)}")
        best = character.best_index()
        print(f"лучший кадр по качеству: {best + 1} ({character.describe(best)})")
        return 0

    try:
        library.delete(args.name)
    except KeyError:
        print(f"Персонаж {args.name!r} не найден.", file=sys.stderr)
        return 1
    print(f"Персонаж «{args.name}» удалён.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Face swap studio: a minimal Gradio UI on top of :mod:`faceswap`.

Run with ``python app.py`` and open http://127.0.0.1:7860.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
from datetime import datetime
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from faceswap import FaceSwapPipeline, NoFaceError, SwapOptions
from faceswap.characters import CharacterLibrary
from faceswap.config import characters_dir, outputs_dir, requested_device
from faceswap.config import models_dir as default_models_dir
from faceswap.models import ensure_models, missing_models
from faceswap.pipeline import TARGET_ALL, TARGET_LARGEST
from faceswap.restorer import CODEFORMER, GFPGAN, NONE

# Gradio reads this lazily; keeping it local means no analytics calls leave the machine.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

logger = logging.getLogger("faceswap.app")

RESTORE_CHOICES = {
    "Без восстановления": NONE,
    "GFPGAN 1.4 (быстро)": GFPGAN,
    "CodeFormer (детальнее)": CODEFORMER,
}
TARGET_CHOICES = {
    "Все лица на фото": TARGET_ALL,
    "Только самое крупное": TARGET_LARGEST,
}

PHOTO_SOURCE = "Загрузить фото"
CHARACTER_SOURCE = "Персонаж"


def _to_bgr(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2BGR)


def _to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class FaceSwapApp:
    """Owns the pipeline and exposes the UI callbacks."""

    def __init__(self, models_path: Path, device: str, characters_path: Path) -> None:
        self.models_path = models_path
        self.device = device
        self.characters_path = characters_path
        self._pipeline: FaceSwapPipeline | None = None
        self._library: CharacterLibrary | None = None
        self._lock = threading.RLock()

    def pipeline(self) -> FaceSwapPipeline:
        with self._lock:
            if self._pipeline is None:
                self._pipeline = FaceSwapPipeline(models_dir=self.models_path, device=self.device)
            return self._pipeline

    def library(self) -> CharacterLibrary:
        with self._lock:
            if self._library is None:
                self._library = CharacterLibrary(self.characters_path, self.pipeline().analysis)
            return self._library

    def _character_choices(self) -> list[str]:
        """Listing only reads the library directory, so it needs no models."""
        return [name for name, _count in CharacterLibrary(self.characters_path).summary()]

    def _character_list_md(self) -> str:
        items = CharacterLibrary(self.characters_path).summary()
        if not items:
            return "_Пока нет персонажей — добавьте фото справа._"
        return "\n".join(f"- **{name}** — {count} фото" for name, count in items)

    def status(self) -> str:
        """Warm up the models and describe the active device."""
        try:
            pipeline = self.pipeline()
        except Exception as error:  # surfaced in the UI
            logger.exception("Model initialisation failed")
            return f"**Модели не загружены:** {error}"
        accelerator = "GPU (CUDA)" if pipeline.on_gpu else "CPU"
        return (
            f"**Устройство:** {accelerator} · **Модели:** `{self.models_path}`  \n"
            "SCRFD-10G → inswapper_128 → GFPGAN / CodeFormer (опционально)"
        )

    def swap(
        self,
        source: np.ndarray | None,
        target: np.ndarray | None,
        character_name: str | None,
        restore_label: str,
        codeformer_weight: float,
        target_label: str,
        det_thresh: float,
    ) -> tuple[np.ndarray, str, str]:
        if target is None:
            raise gr.Error("Загрузите целевое изображение (target).")
        if not character_name and source is None:
            raise gr.Error("Загрузите фото source или выберите персонажа.")

        options = SwapOptions(
            restore=RESTORE_CHOICES[restore_label],
            codeformer_weight=float(codeformer_weight),
            det_thresh=float(det_thresh),
            target_faces=TARGET_CHOICES[target_label],
        )
        try:
            pipeline = self.pipeline()
        except Exception as error:  # surfaced in the UI
            logger.exception("Model initialisation failed")
            raise gr.Error(f"Не удалось загрузить модели: {error}") from error

        try:
            if character_name:
                character = self.library().get(character_name)
                result = pipeline.swap_with_character(_to_bgr(target), character, options)
            else:
                result = pipeline.swap(_to_bgr(source), _to_bgr(target), options)
        except KeyError as error:
            raise gr.Error(str(error).strip("'\"")) from error
        except NoFaceError as error:
            where = "исходном (source)" if error.stage == "source" else "целевом (target)"
            raise gr.Error(
                f"Лицо не найдено в {where} изображении. Загрузите фото, где лицо видно "
                f"анфас и достаточно крупно."
            ) from error
        except Exception as error:  # surfaced in the UI
            logger.exception("Swap failed")
            raise gr.Error(f"Ошибка при обработке: {error}") from error

        png_path = self._save(result.image)
        details = (
            f"Готово за {result.elapsed_ms / 1000:.1f} с · заменено лиц: {result.swapped} "
            f"(найдено в target: {len(result.target_faces)}) · {result.device}"
        )
        if result.character:
            details += f"\n\nПерсонаж «{result.character}»: " + "; ".join(result.selection)
        elif len(result.source_faces) > 1:
            details += (
                f"\n\nВ source найдено {len(result.source_faces)} лиц — использовано самое крупное."
            )
        return _to_rgb(result.image), str(png_path), details

    def create_character(self, name: str, files: list | None) -> tuple:
        if not name or not name.strip():
            raise gr.Error("Укажите имя персонажа.")
        images = []
        for item in files or []:
            path = item if isinstance(item, str) else getattr(item, "name", None)
            image = cv2.imread(path) if path else None
            if image is not None:
                images.append(image)
        if not images:
            raise gr.Error("Загрузите хотя бы одно фото (JPG/PNG).")

        try:
            character = self.library().add(name, images)
        except ValueError as error:
            raise gr.Error(str(error)) from error

        choices = self._character_choices()
        return (
            f"**{character.name}**: в библиотеке {len(character)} фото.",
            self._character_list_md(),
            gr.update(choices=choices, value=character.name),
            gr.update(choices=choices, value=None),
        )

    def delete_character(self, name: str | None) -> tuple:
        if not name:
            raise gr.Error("Выберите персонажа для удаления.")
        try:
            self.library().delete(name)
        except KeyError as error:
            raise gr.Error(str(error).strip("'\"")) from error
        choices = self._character_choices()
        return (
            f"Персонаж «{name}» удалён.",
            self._character_list_md(),
            gr.update(choices=choices, value=None),
            gr.update(choices=choices, value=None),
        )

    def on_load(self) -> tuple:
        report, choices = self._character_list_md(), self._character_choices()
        return (
            self.status(),
            report,
            gr.update(choices=choices, value=None),
            gr.update(choices=choices, value=None),
        )

    def _save(self, image: np.ndarray) -> Path:
        directory = outputs_dir()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"swap-{datetime.now():%Y%m%d-%H%M%S-%f}.png"
        if not cv2.imwrite(str(path), image):
            raise gr.Error(f"Не удалось сохранить результат в {path}")
        return path


def build_ui(app: FaceSwapApp) -> gr.Blocks:
    with gr.Blocks(title="Face Swap Studio") as demo:
        gr.Markdown(
            "# Face Swap Studio\n"
            "Локальная замена лица: InsightFace + inswapper_128 + ONNX Runtime. "
            "Файлы никуда не отправляются."
        )

        with gr.Tabs():
            with gr.Tab("Замена"):
                source_mode = gr.Radio(
                    choices=[PHOTO_SOURCE, CHARACTER_SOURCE],
                    value=PHOTO_SOURCE,
                    label="Источник лица",
                )
                with gr.Row():
                    with gr.Column():
                        source_image = gr.Image(
                            label="1. Source — чьё лицо переносим",
                            type="numpy",
                            sources=["upload", "clipboard"],
                            height=340,
                        )
                        character_select = gr.Dropdown(
                            label="1. Персонаж — чьё лицо переносим",
                            choices=app._character_choices(),
                            value=None,
                            visible=False,
                        )
                    target_image = gr.Image(
                        label="2. Target — на кого переносим",
                        type="numpy",
                        sources=["upload", "clipboard"],
                        height=340,
                    )

                with gr.Accordion("Настройки", open=False):
                    restore = gr.Radio(
                        choices=list(RESTORE_CHOICES),
                        value="Без восстановления",
                        label="Face restoration",
                    )
                    codeformer_weight = gr.Slider(
                        0.0,
                        1.0,
                        value=0.7,
                        step=0.05,
                        label="CodeFormer: fidelity weight (меньше = сильнее восстановление)",
                        visible=False,
                    )
                    target_mode = gr.Radio(
                        choices=list(TARGET_CHOICES),
                        value="Все лица на фото",
                        label="Кого заменять",
                    )
                    det_thresh = gr.Slider(
                        0.1, 0.9, value=0.5, step=0.05, label="Порог детекции лиц"
                    )

                with gr.Row():
                    swap_button = gr.Button("Swap", variant="primary", scale=3)
                    clear_button = gr.Button("Сбросить", scale=1)

                with gr.Row():
                    result_image = gr.Image(
                        label="Результат",
                        type="numpy",
                        format="png",
                        height=440,
                        interactive=False,
                    )
                    with gr.Column():
                        download_file = gr.File(label="Скачать PNG", interactive=False)
                        details = gr.Markdown()
                        gr.Markdown(
                            "Используйте только на изображениях, на которые у вас есть права, "
                            "и не публикуйте результат без согласия человека на фото."
                        )

            with gr.Tab("Персонажи"):
                gr.Markdown(
                    "Библиотека лиц персонажа. Каждое фото анализируется один раз, эмбеддинг "
                    "сохраняется на диск; при свапе библиотека сама выбирает кадр с лучшим "
                    "качеством и подходящей позой."
                )
                with gr.Row():
                    with gr.Column():
                        character_name = gr.Textbox(
                            label="Имя персонажа", placeholder="Например: Анна"
                        )
                        character_files = gr.Files(
                            label="Фото (одно или несколько)",
                            file_types=["image"],
                            file_count="multiple",
                        )
                        add_character_button = gr.Button("Добавить в персонажа", variant="primary")
                        character_status = gr.Markdown()
                    with gr.Column():
                        characters_md = gr.Markdown()
                        delete_select = gr.Dropdown(
                            label="Удалить персонажа",
                            choices=app._character_choices(),
                            value=None,
                        )
                        delete_button = gr.Button("Удалить")

        status = gr.Markdown("Загрузка моделей…")

        restore.change(
            lambda choice: gr.update(visible=RESTORE_CHOICES[choice] == CODEFORMER),
            inputs=restore,
            outputs=codeformer_weight,
        )
        source_mode.change(
            lambda mode: (
                gr.update(visible=mode == PHOTO_SOURCE),
                gr.update(visible=mode == CHARACTER_SOURCE),
            ),
            inputs=source_mode,
            outputs=[source_image, character_select],
        )
        swap_button.click(
            app.swap,
            inputs=[
                source_image,
                target_image,
                character_select,
                restore,
                codeformer_weight,
                target_mode,
                det_thresh,
            ],
            outputs=[result_image, download_file, details],
            api_name="swap",
        )
        clear_button.click(
            lambda: (None, None, None, None, "", gr.update(value=None)),
            outputs=[
                source_image,
                target_image,
                result_image,
                download_file,
                details,
                character_select,
            ],
        )
        add_character_button.click(
            app.create_character,
            inputs=[character_name, character_files],
            outputs=[character_status, characters_md, character_select, delete_select],
        )
        delete_button.click(
            app.delete_character,
            inputs=[delete_select],
            outputs=[character_status, characters_md, character_select, delete_select],
        )
        demo.load(
            app.on_load,
            outputs=[status, characters_md, character_select, delete_select],
        )

    return demo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local face swap web UI")
    parser.add_argument(
        "--host", default="127.0.0.1", help="interface to bind (default: 127.0.0.1)"
    )
    parser.add_argument("--port", type=int, default=7860, help="port to listen on (default: 7860)")
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default=None)
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--characters-dir", type=Path, default=None)
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="never download models, fail if missing",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)

    models_path = Path(args.models_dir or default_models_dir())
    missing = missing_models(models_path)
    if missing:
        if args.no_download:
            print(
                f"Отсутствуют модели в {models_path}: {', '.join(missing)}.\n"
                f"Запустите: python scripts/download_models.py",
                file=sys.stderr,
            )
            return 1
        print(f"Скачиваю отсутствующие модели: {', '.join(missing)}", file=sys.stderr)
        ensure_models(missing, models_path)

    app = FaceSwapApp(
        models_path,
        args.device or requested_device(),
        Path(args.characters_dir or characters_dir()),
    )
    demo = build_ui(app)
    demo.queue(default_concurrency_limit=1)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
        mcp_server=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

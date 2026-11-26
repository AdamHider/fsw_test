# Face Swap Studio

Локальная замена лица на фото: **InsightFace** (SCRFD + ArcFace) → **inswapper_128.onnx** → **GFPGAN / CodeFormer**,
всё через **ONNX Runtime** с интерфейсом на **Gradio**. Без облака, без телеметрии — изображения не покидают машину.

```
source (лицо) ──┐
                ├─ detect → align → latent ─┐
target (фото) ──┘                            ├─ inswapper_128 ─→ [restoration] ─→ paste-back ─→ PNG
                            detect → 5 kps ──┘
```

## Возможности

- Загрузка source-изображения (чьё лицо переносим) и target-изображения (на кого).
- Замена **всех лиц** на фото или **только самого крупного**.
- Опциональное восстановление лица: **GFPGAN 1.4** или **CodeFormer** (с регулятором fidelity).
- NVIDIA GPU (CUDA) с автоматическим откатом на CPU, если GPU/провайдер недоступен.
- Результат: превью в интерфейсе + PNG для скачивания (файлы складываются в `outputs/`).
- Только фото (видео в этой версии нет).

## Структура проекта

```
app.py                      Gradio-интерфейс и точка входа
faceswap/
  config.py                 пути и переменные окружения
  ort_session.py            создание ORT-сессий, выбор CUDA/CPU
  models.py                 реестр моделей: скачивание + проверка SHA-256
  geometry.py               similarity-преобразование (Umeyama) и выравнивание по 5 точкам
  face_analysis.py          детектор SCRFD det_10g + энкодер ArcFace w600k_r50
  swapper.py                inswapper_128: кроп → latent → мягкий paste-back
  restorer.py               GFPGAN / CodeFormer (ONNX) на кропе 512×512
  pipeline.py               FaceSwapPipeline, SwapOptions, SwapResult
scripts/download_models.py  предзагрузка и проверка весов
tests/                      юнит- и e2e-тесты (геометрия, реестр моделей, свап)
requirements.txt            CPU-окружение
requirements-cuda.txt       GPU-окружение (onnxruntime-gpu)
models/                     веса ONNX (скачиваются, в git не попадают)
outputs/                    сохранённые результаты
```

## Требования

- Python **3.10–3.13**
- ~1.5 ГБ свободного места под модели
- GPU не обязателен. Для CUDA: NVIDIA + CUDA 12.x + cuDNN 9.x (для `onnxruntime-gpu>=1.18`)

## Установка

```bash
git clone <repo-url> face-swap-studio
cd face-swap-studio

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# вариант 1 — CPU
pip install -r requirements.txt

# вариант 2 — NVIDIA GPU (вместо варианта 1, не вместе с ним)
pip install -r requirements-cuda.txt
```

### Модели

Веса скачиваются автоматически при первом запуске (около 1.5 ГБ). Можно сделать это заранее:

```bash
python scripts/download_models.py            # скачать отсутствующие
python scripts/download_models.py --list     # что нужно и что уже лежит
python scripts/download_models.py --verify   # проверить контрольные суммы
```

| Файл | Назначение | Размер |
|---|---|---|
| `det_10g.onnx` | детектор лиц SCRFD-10G (buffalo_l) | ~17 МБ |
| `w600k_r50.onnx` | энкодер идентичности ArcFace R50 (buffalo_l) | ~166 МБ |
| `inswapper_128.onnx` | собственно модель замены лица | ~530 МБ |
| `gfpgan_1.4.onnx` | восстановление лица | ~340 МБ |
| `codeformer.onnx` | восстановление лица | ~377 МБ |

Каждый файл проверяется по SHA-256; при расхождении скачивание отклоняется.

## Запуск

```bash
python app.py                        # http://127.0.0.1:7860
python app.py --port 7861            # другой порт
python app.py --host 0.0.0.0         # доступ из локальной сети
python app.py --device cuda          # auto (по умолчанию) | cuda | cpu
python app.py --models-dir /data/onnx
python app.py --no-download          # запретить автоскачивание
```

Порядок работы в интерфейсе:

1. **Source** — фото с лицом, которое переносим (лучше анфас, крупно, без очков и сильных теней).
2. **Target** — фото, на которое переносим.
3. При необходимости раскройте **Настройки**: восстановление лица, режим «все лица / только крупнейшее», порог детекции.
4. Нажмите **Swap**. Справа появится результат и файл `PNG` для скачивания.

## Использование как библиотеки

```python
import cv2
from faceswap import FaceSwapPipeline, SwapOptions

pipeline = FaceSwapPipeline()  # модели загрузятся один раз
result = pipeline.swap(
    cv2.imread("source.jpg"),
    cv2.imread("target.jpg"),
    SwapOptions(restore="codeformer", codeformer_weight=0.7),
)
cv2.imwrite("out.png", result.image)
```

`SwapOptions`:

| Поле | Значения | Смысл |
|---|---|---|
| `restore` | `"none"`, `"gfpgan"`, `"codeformer"` | восстановление лица |
| `codeformer_weight` | 0.0–1.0 | меньше — сильнее восстановление, больше — ближе к свапу |
| `target_faces` | `"all"`, `"largest"` | кого заменять |
| `det_thresh` | 0.05–0.95 | порог детектора |

## Переменные окружения

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `FACESWAP_DEVICE` | `auto` | `auto` / `cuda` / `cpu` |
| `FACESWAP_MODELS_DIR` | `./models` | каталог с весами |
| `FACESWAP_OUTPUTS_DIR` | `./outputs` | куда сохранять результаты |
| `GRADIO_ANALYTICS_ENABLED` | `False` | аналитика Gradio (приложение выставляет `False`) |

## Как это работает

1. **Детекция** — SCRFD `det_10g` на входе 640×640 (letterbox) отдаёт bbox и 5 ключевых точек; NMS 0.4.
2. **Идентичность** — ArcFace `w600k_r50` по выровненному кропу 112×112 даёт эмбеддинг 512-d, нормируется.
3. **Выравнивание** — similarity-преобразование (Umeyama) на шаблоне ArcFace: глаза, нос, углы рта.
4. **Свап** — `inswapper_128` получает выровненный кроп `1×3×128×128` и латентный вектор
   `normalize(embedding @ emap)`, где `emap` — матрица 512×512 из весов модели; выход возвращается в BGR.
5. **Восстановление** (опция) — кроп 128×128 масштабируется до 512×512, прогоняется через GFPGAN/CodeFormer
   и возвращается к исходному размеру.
6. **Paste-back** — обратное аффинное преобразование + маска из «следа» кропа (эрозия + гауссово размытие),
   поэтому швы незаметны, а фон вне лица остаётся бит-в-бит исходным.

Пре- и постобработка повторяют референсную реализацию InsightFace (проверено тестами:
средняя ошибка матрицы выравнивания ≈ 1e-5 по сравнению с `insightface.utils.face_align`).

## Производительность

Замеры на CPU (без GPU, 6-мегапиксельное фото, 1 лицо):

| Режим | Время |
|---|---|
| загрузка моделей | ~3 с |
| свап без восстановления | ~2 с |
| свап + GFPGAN | ~5 с |
| свап + CodeFormer | ~7 с |

С `onnxruntime-gpu` инференс выполняется на порядок быстрее; приложение не требует правок — достаточно
установить CUDA-сборку, провайдер выбирается автоматически. Если CUDA-провайдер не найден,
приложение пишет предупреждение и продолжает работу на CPU.

## Тесты

```bash
pip install pytest
python -m pytest            # тесты геометрии/реестра выполняются всегда,
                            # интеграционные — только если веса уже скачаны
```

## Ограничения

- Внутреннее разрешение `inswapper_128` — 128×128: на очень крупных портретах лицо после свапа мягче
  оригинала (частично лечится restoration).
- Профиль, лицо меньше ~80 px, сильные перекрытия — свап либо не сработает, либо будет заметен.
- Видео и батч-обработка не реализованы.

## Лицензии моделей и этика

Код проекта не ограничивает вас, но **модели — да**:

- **InsightFace** (код) — MIT. Модели **buffalo_l** и **inswapper_128** распространяются InsightFace
  для некоммерческих исследований. `inswapper_128.onnx` официально не поставляется в репозитории
  InsightFace и скачивается из стороннего зеркала — перед коммерческим использованием проверьте условия
  у правообладателя.
- **GFPGAN** — Apache-2.0 (TencentARC), **CodeFormer** — NTU S-Lab License 1.0 (некоммерческая).
  ONNX-экспорты взяты из репозитория FaceFusion.

Используйте только на изображениях, на которые у вас есть права. Публикация подменённых лиц без согласия
человека на фото во многих юрисдикциях незаконна.

## Если что-то не работает

| Симптом | Решение |
|---|---|
| `CUDAExecutionProvider is not available`, работает CPU | установлен CPU-пакет: `pip uninstall -y onnxruntime onnxruntime-gpu && pip install -r requirements-cuda.txt` |
| Ошибка про `libcudnn` / `cudnn_ops` | версия cuDNN не совпадает с CUDA. CUDA 12 + cuDNN 9 для `onnxruntime>=1.18`; для CUDA 11.8 — `onnxruntime-gpu==1.17.1` |
| «Лицо не найдено» | лицо должно быть анфас, крупнее ~80 px, не перекрыто; попробуйте снизить порог детекции в настройках |
| `Checksum mismatch` | удалите соответствующий файл из `models/` и запустите `python scripts/download_models.py` |
| Порт занят | `python app.py --port 7861` |
| Медленно на CPU | это ожидаемо; уменьшите число заменяемых лиц (режим «только самое крупное») или используйте GPU |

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
- **Персонажи**: библиотека лиц, из которой при свапе автоматически выбирается лучший кадр.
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
  characters.py             библиотека лиц персонажа: хранение, скоринг, автоподбор
  pipeline.py               FaceSwapPipeline, SwapOptions, SwapResult
scripts/download_models.py  предзагрузка и проверка весов
scripts/characters.py       управление персонажами из консоли
tests/                      юнит- и e2e-тесты (геометрия, реестр моделей, свап)
requirements.txt            CPU-окружение
requirements-cuda.txt       GPU-окружение (onnxruntime-gpu)
models/                     веса ONNX (скачиваются, в git не попадают)
outputs/                    сохранённые результаты
characters/                 библиотеки лиц персонажей (ваши фото, в git не попадают)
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

### Какие модели нужно скачать вручную

Обычно ничего делать не нужно — все пять файлов приложение забирает само. Ручное вмешательство
требуется только если зеркала недоступны (корпоративный прокси, закрытый контур, GitHub/Hugging Face
заблокированы). Тогда скачайте файлы браузером и положите в `models/`:

| Файл | Откуда скачать | Размер, байт | SHA-256 (первые 16 символов) |
|---|---|---|---|
| `det_10g.onnx` | `buffalo_l.zip` с [GitHub Releases](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip), взять из архива | 16 923 827 | `5838f7fe053675b1` |
| `w600k_r50.onnx` | тот же `buffalo_l.zip` | 174 383 860 | `4c06341c33c2ca1f` |
| `inswapper_128.onnx` | [huggingface.co/ezioruan/inswapper_128.onnx](https://huggingface.co/ezioruan/inswapper_128.onnx) | 554 253 681 | `e4a3f08c753cb72d` |
| `gfpgan_1.4.onnx` | [facefusion/models-3.0.0](https://huggingface.co/facefusion/models-3.0.0) | 340 299 087 | `accc4757b26bdb89` |
| `codeformer.onnx` | [facefusion/models-3.0.0](https://huggingface.co/facefusion/models-3.0.0) | 376 951 650 | `21710e7ab61c8268` |

- **Обязательные** — первые три: без них свап не запустится.
- **Необязательные** — `gfpgan_1.4.onnx` и `codeformer.onnx`: это только восстановление лица.
  Если их нет, приложение работает, а в интерфейсе остаётся вариант «Без восстановления»
  (попытка выбрать restoration честно сообщит, что файл не скачался).
- Полный список URL и контрольных сумм печатает `python scripts/download_models.py --list`.
- После ручного копирования проверьте: `python scripts/download_models.py --verify`
  (при несовпадении суммы файл считается битым — перекачайте его).

### Почему не DeepFaceLab / FaceSwap

DeepFaceLab и FaceSwap (deepfakes/faceswap) — это фреймворки обучения: свой датасет, часы тренировки,
десятки гигабайт зависимостей (torch, CUDA-тулкит, ffmpeg-пайплайны) и отдельное окружение под каждую
задачу. Для «поставить лицо с фото A на фото B» это избыточно. Здесь вместо обучения используется
готовая модель `inswapper_128` (ONNX, инференс в один проход) и `onnxruntime`: около 700 строк кода,
1.5 ГБ весов, работает и на CPU, и на GPU.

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

## Персонажи (библиотека лиц)

Вместо загрузки source-фото каждый раз можно один раз собрать персонажа из нескольких фото —
и дальше выбирать его из списка, подставляя только target.

**В интерфейсе** — вкладка «Персонажи»: имя, фото (одно или несколько), «Добавить в персонажа».
На вкладке «Замена» переключите «Источник лица» на «Персонаж» и выберите имя.

**Из консоли:**

```bash
python scripts/characters.py add "Анна" photos/anna_1.jpg photos/anna_2.jpg photos/anna_3.jpg
python scripts/characters.py list
python scripts/characters.py show "Анна"
python scripts/characters.py delete "Анна"
```

**Из кода:**

```python
import cv2
from faceswap import FaceSwapPipeline
from faceswap.characters import CharacterLibrary

pipeline = FaceSwapPipeline()
library = CharacterLibrary(analysis=pipeline.analysis)

library.add("Анна", [cv2.imread("anna_1.jpg"), cv2.imread("anna_2.jpg")])
result = pipeline.swap_with_character(cv2.imread("target.jpg"), library.get("Анна"))
print(result.selection)  # какой кадр библиотеки выбран и почему
```

**Как выбирается кадр.** Каждое фото анализируется один раз при добавлении: сохраняются
bbox, 5 ключевых точек, эмбеддинг 512-d, резкость (дисперсия лапласиана), размер лица и
позы (yaw/pitch из 5 точек). При свапе считается

```
score = 0.2·детекция + 0.45·резкость + 0.35·размер − 0.1·расхождение_позы
```

(все метрики min-max нормализуются внутри библиотеки). Веса калиброваны по замерам:
размытие source роняет сходство личности с 0.87 до 0.36, а расхождение позы на 20° — всего
до 0.84, поэтому качество доминирует, а поза работает тай-брейкером. Если в target несколько
лиц, кадр подбирается **для каждого лица отдельно**.

**Хранение:** `characters/<slug>/meta.json` (метрики и пути), `characters/<slug>/embeddings.npz`
(векторы), `characters/<slug>/photos/*.jpg` (копии исходных фото). Каталог задаётся
`FACESWAP_CHARACTERS_DIR` или `--characters-dir`.

Что персонаж **не** делает: он не добавляет модели информации о ракурсах и эмоциях — inswapper
использует ровно один вектор идентичности, а выражение и поза результата берутся из target.

## Переменные окружения

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `FACESWAP_DEVICE` | `auto` | `auto` / `cuda` / `cpu` |
| `FACESWAP_MODELS_DIR` | `./models` | каталог с весами |
| `FACESWAP_OUTPUTS_DIR` | `./outputs` | куда сохранять результаты |
| `FACESWAP_CHARACTERS_DIR` | `./characters` | библиотеки лиц персонажей |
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

## Обработка ошибок

Приложение не показывает трейсбек, а объясняет, что произошло и что делать:

| Ситуация | Что видит пользователь |
|---|---|
| Нет лица в source | «Лицо не найдено в исходном (source) изображении. Загрузите фото, где лицо видно анфас и достаточно крупно.» |
| Нет лица в target | то же с пометкой «целевом (target)» |
| Загружено только одно изображение | «Загрузите оба изображения: source и target.» |
| В source несколько лиц | свап идёт с самым крупным, в статусе: «В source найдено N лиц — использовано самое крупное» |
| Модель не скачалась или битая сумма | «Не удалось загрузить модели: …» с причиной (нет сети, checksum mismatch) |
| Запрошена CUDA, но её нет | предупреждение в консоли, работа продолжается на CPU |
| Не удалось сохранить PNG | явная ошибка с путём к файлу |
| Неверный формат массива (для API) | `ValueError` / `TypeError` с описанием ожидаемого формата |

Из кода ошибки ловятся так: `NoFaceError` (атрибут `stage` — `"source"` или `"target"`),
`ValueError` — неподходящий массив или параметры `SwapOptions`.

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

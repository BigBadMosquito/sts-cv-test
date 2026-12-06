# CV-эксперимент для STS

Проект проверяет YOLO-разметку мини-выборки `test_data/traffic_v5_mini/`, делит корректные пары «изображение — разметка» на `train`, `val` и `test` и запускает эксперимент детекции объектов на YOLOv8n. Метрики обучения записываются в TensorBoard.

## 1. Установка в чистом окружении

Нужен Python 3.11. Выполняйте команды из корня репозитория в PowerShell. Команды обращаются к Python внутри `.venv` напрямую, поэтому активировать окружение вручную не требуется.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Подготовка данных

```powershell
.\.venv\Scripts\python.exe -m src.prepare_dataset --input test_data/traffic_v5_mini --output data/processed --seed 42
```

Скрипт проверяет, что изображения читаются и для них есть YOLO-разметка с допустимыми координатами и ID классов. Он копирует корректные пары в `data/processed/`, создаёт `data/processed/dataset.yaml` и записывает статистику и замечания в [отчёт](reports/dataset_report.md).

В [манифесте](reports/manifest.sha256) сохранены SHA-256 файлов подготовленной выборки. Пути указаны относительно `data/processed/`. Перед обучением скрипт пересчитывает манифест и записывает его SHA-256 в TensorBoard.

При замечаниях к входной мини-выборке скрипт сохраняет отфильтрованные данные и возвращает код `1`. Если `dataset.yaml` сформирован, перейдите к `dry-run`, чтобы проверить все три части выборки. Код `2` означает ошибку подготовки.

## 3. Проверка и запуск эксперимента

Сначала проверьте конфигурацию и наличие изображений в каждой части выборки:

```powershell
.\.venv\Scripts\python.exe -m src.run_experiment --config configs/yolo.yaml --data data/processed/dataset.yaml --dry-run
```

Для запуска обучения выполните ту же команду без `--dry-run`:

```powershell
.\.venv\Scripts\python.exe -m src.run_experiment --config configs/yolo.yaml --data data/processed/dataset.yaml
```

В `configs/yolo.yaml` заданы модель `yolov8n.pt`, 2 эпохи, размер изображения 640 и `seed: 42`. Если локального файла `yolov8n.pt` нет, при первом обучении Ultralytics загружает его из интернета.

## 4. Просмотр TensorBoard

После обучения запустите TensorBoard из корня репозитория:

```powershell
.\.venv\Scripts\tensorboard.exe --logdir runs
```

Откройте [TensorBoard](http://localhost:6006/). Скрипт переносит метрики из `results.csv` в TensorBoard после завершения обучения.

| Где смотреть | Что там находится |
| --- | --- |
| TensorBoard → Scalars | `box_loss`, `cls_loss` и `dfl_loss` для обучения и валидации, а также precision, recall, mAP@0.5 и mAP@0.5:0.95 по эпохам |
| TensorBoard → Text | Параметры запуска (`run/parameters`), Git-коммит (`run/git_commit`) и SHA-256 манифеста датасета (`run/dataset_sha256`) |
| Папка запуска под `runs/detect/` | Матрица ошибок `confusion_matrix.png`, примеры предсказаний `val_batch*_pred.jpg` и веса в `weights/` |

## Тесты

```powershell
.\.venv\Scripts\python.exe -m pytest
```

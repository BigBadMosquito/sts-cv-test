import argparse
import sys
import yaml
from pathlib import Path
from ultralytics import YOLO

from .tensorboard_logger import log_training_metrics

def main() -> int:
    parser = argparse.ArgumentParser(description="__Запуск эксперимента YOLO + TensorBoard__")
    parser.add_argument("--config", type=Path, required=True, help="Путь к конфигурации")
    parser.add_argument("--data", type=Path, required=True, help="Путь к данным эпохи")
    parser.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()

    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        dataset = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SystemExit(f"Файл не найден: {error.filename}") from None
    except OSError as error:
        raise SystemExit(f"Не удалось прочитать файл: {error}") from None

    print(f"Модель: {config['model']}")
    print(f"Эпохи: {config['epochs']}")

    image_extensions = {".jpg", ".jpeg", ".png"}

    for split in ("train", "val", "test"):
        images_dir = args.data.parent / dataset[split]

        if not images_dir.is_dir():
            raise SystemExit(f"Папка для {split} не найдена: {images_dir}")

        image_count = sum(
            1
            for file in images_dir.iterdir()
            if file.is_file() and file.suffix.lower() in image_extensions
        )
        if image_count == 0:
            raise SystemExit(f"В папке для {split} нет подходящих изображений: {images_dir}")
        
        print(f"{split}={image_count}")

    if args.dry_run:
        print("Dry-run завершён. Выборка проверена.")
        return 0

    model = YOLO(config["model"])
    model.train(data=str(args.data.resolve()), 
        epochs=config['epochs'], 
        imgsz=config['imgsz'],
        seed=config['seed'],
        workers=0,
    )
    log_training_metrics(Path(model.trainer.save_dir))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
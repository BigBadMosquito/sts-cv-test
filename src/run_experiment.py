import argparse
import subprocess
import yaml
from pathlib import Path
from ultralytics import YOLO

from .tensorboard_logger import log_training_metrics
from .utils import IMAGE_EXTENSIONS, write_dataset_manifest

def get_git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
    )
    status = subprocess.run(
        ["git", "--no-optional-locks", "status", "--porcelain=v2", "--branch"],
        capture_output=True,
        text=True,
    )
    status_lines = status.stdout.splitlines()
    if result.returncode == 0:
        commit = result.stdout.strip()
        if status.returncode == 0 and any(not line.startswith("#") for line in status_lines):
            return f"{commit} (рабочая копия содержит незакоммиченные изменения)"
        return commit

    if status.returncode == 0 and "# branch.oid (initial)" in status_lines:
        return "Первый коммит ещё не создан"

    return f"Не удалось определить версию кода: {result.stderr.strip()}"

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

    for split in ("train", "val", "test"):
        images_dir = args.data.parent / dataset[split]

        if not images_dir.is_dir():
            raise SystemExit(f"Папка для {split} не найдена: {images_dir}")

        image_count = sum(
            1
            for file in images_dir.iterdir()
            if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
        )
        if image_count == 0:
            raise SystemExit(f"В папке для {split} нет подходящих изображений: {images_dir}")
        
        print(f"{split}={image_count}")

    if args.dry_run:
        print("Dry-run завершён. Выборка проверена.")
        return 0

    git_commit = get_git_commit()
    try:
        dataset_sha256 = write_dataset_manifest(args.data, Path("reports") / "manifest.sha256")
    except OSError as error:
        raise SystemExit(f"Не удалось сформировать манифест выборки: {error}") from None

    model = YOLO(config["model"])
    model.train(data=str(args.data.resolve()), 
        epochs=config['epochs'], 
        imgsz=config['imgsz'],
        seed=config['seed'],
        workers=0,
    )

    log_training_metrics(Path(model.trainer.save_dir), git_commit, dataset_sha256)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

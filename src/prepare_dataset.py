import argparse
import random
import shutil
import sys
import yaml
from pathlib import Path
from PIL import Image

from .validate_labels import validate_label_file
from .utils import IMAGE_EXTENSIONS, write_dataset_manifest


def read_class_names(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8-sig")
    class_names = [line.strip() for line in text.splitlines()]

    if not class_names:
        raise ValueError(f"{path}: список классов пуст")

    for line_number, name in enumerate(class_names, start=1):
        if not name:
            raise ValueError(f"{path}:{line_number}: пустое название класса")

    return class_names


def scan_dataset_labels(dataset_path: Path) -> tuple[list[tuple[Path, Path]], list[str]]:
    class_names = read_class_names(dataset_path / "classes.txt")
    allowed_class_ids = frozenset(range(len(class_names)))
    images_dir = dataset_path / "images"
    labels_dir = dataset_path / "labels"

    images = sorted(
        path for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    labels = {
        path.stem: path for path in sorted(labels_dir.iterdir())
        if path.is_file() and path.suffix.lower() == ".txt"
    }
    valid_pairs = [] 
    issues = []
    if not images:
        issues.append("В папке images нет изображений поддерживаемых форматов")

    image_stems = set()
    for image_path in images:
        if image_path.stem in image_stems:
            issues.append(f"{image_path.name}: несколько изображений с одним базовым именем")
            continue

        image_stems.add(image_path.stem)

        try:
            with Image.open(image_path) as image:
                image.load()
        except OSError as error:
            issues.append(f"{image_path.name}: не удалось прочитать изображение ({error})")
            continue

        label_path = labels.get(image_path.stem)
        if label_path is None:
            issues.append(f"{image_path.name}: отсутствует файл разметки")
            continue
        
        try:
            # issues.extend(validate_label_file(label_path, allowed_class_ids))
            label_errors = validate_label_file(label_path, allowed_class_ids)
            if label_errors: 
                issues.extend(label_errors)
                continue
        except (OSError, UnicodeError) as error:
            issues.append(f"{label_path.name}: не удалось прочитать разметку ({error})")
            continue

        valid_pairs.append((image_path, label_path))

    for stem, label_path in labels.items():
        if stem not in image_stems:
            issues.append(f"{label_path.name}: отсутствует соответствующее изображение")

    return valid_pairs,issues

def split_dataset(pairs, seed):
    new_pairs = pairs.copy()
    random.Random(seed).shuffle(new_pairs)

    count_pairs = len(new_pairs)

    train_size = int(count_pairs * 0.8)
    val_size = int(count_pairs * 0.1)
    val_end = train_size + val_size

    train = new_pairs[:train_size]
    val = new_pairs[train_size:val_end]
    test = new_pairs[val_end:]

    return train, val, test
    
def save_split(pairs, output_dir, split_name):
    for image_path, label_path in pairs:
        image_dir = Path(output_dir) / "images" / split_name
        image_dir.mkdir(parents=True, exist_ok=True)

        label_dir = Path(output_dir)/ "labels" / split_name
        label_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(image_path, image_dir / image_path.name)
        shutil.copy2(label_path, label_dir / label_path.name)

def write_dataset_yaml(output_dir, class_names):
    yaml_data = {'train': "images/train", 
                 'val'  : "images/val", 
                 'test' : "images/test", 
                 'names': dict(enumerate(class_names))}

    # Или сразу записать в файл
    with open( output_dir / 'dataset.yaml', 'w', encoding="utf-8") as f:
        yaml.safe_dump(yaml_data, f, sort_keys=False)  # sort_keys=False сохраняет порядок ключей

def write_dataset_report(report_path, seed, train_count,
                        val_count, test_count, issues):
    lines = [
        "# Отчёт о подготовке выборки",
        "",
        f"## Разделение выборки (`seed={seed}`)",
        "",
        "| Часть | Назначение | Количество пар |",
        "|---|---|---:|",
        f"| `train` | Обучение модели | {train_count} |",
        f"| `val` | Проверка качества во время обучения | {val_count} |",
        f"| `test` | Итоговая проверка качества | {test_count} |",
        f"| **Всего** | | **{train_count + val_count + test_count}** |",
        "",
    ]

    if issues:
        lines.extend([
            "## Замечания к входной выборке",
            "",
            f"Всего замечаний: {len(issues)}",
            "",
        ])
        for issue in issues:
             lines.append(f"- {issue}")
    else:
        lines.append(f"Замечаний нет")

    #Создаем и записываем в файл
    report_path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    report_path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="__Проверка разметки мини-выборки YOLO__")
    parser.add_argument("--input", type=Path, required=True, help="Путь к мини-выборке")
    parser.add_argument("--output", type=Path, required=True, help="Корневай папка результата")
    parser.add_argument("--seed", type=int, default=42, required=True, help="Номер списка кадров")
    args = parser.parse_args()
    
    try:
        valid_pairs, issues = scan_dataset_labels(args.input)
        # print(f"Количество корректных пар: {len(valid_pairs)}")
        train, val, test = split_dataset(valid_pairs, args.seed)
        save_split(train, args.output, "train")
        save_split(val, args.output, "val")
        save_split(test, args.output, "test")
        write_dataset_yaml(args.output, read_class_names(args.input / "classes.txt"))
        report_path = Path("reports") / "dataset_report.md"
        write_dataset_report(report_path, args.seed, len(train), len(val), len(test), issues)
        write_dataset_manifest(args.output / "dataset.yaml", report_path.with_name("manifest.sha256"))
    except (OSError, ValueError) as error:
        print(f"Не удалось проверить выборку: {error}", file=sys.stderr)
        return 2

    for issue in issues:
        print(issue)

    if issues:
        print(f"Замечаний к разметке: {len(issues)}")
        return 1

    print("Проверка файлов разметки завершена без замечаний")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import math
from pathlib import Path

def validate_label_line(line, allowed_class_ids):
    fields = line.split()

    if len(fields) != 5:
        return f"Ожидалось 5 полей, получено {len(fields)}"

    try:
        class_id = int(fields[0])
    except ValueError:
        return f"ID класса должен быть целым числом: {fields[0]}"

    if class_id not in allowed_class_ids:
        return f"Неизвестный ID класса: {class_id}"

    coordinates = []
    field_names = ("x_center", "y_center", "width", "height")

    for name, raw_value in zip(field_names, fields[1:]):
        try:
            value = float(raw_value)
        except ValueError:
            return f"Класс {class_id}: поле {name} должно быть числом, получено {raw_value!r}"

        if not math.isfinite(value):
            return f"Класс {class_id}: поле {name} должно быть конечным числом"
        
        coordinates.append(value)

    x_center, y_center, width, height = coordinates

    left = x_center - width / 2
    right = x_center + width / 2
    top = y_center - height / 2
    bottom = y_center + height / 2

    if left < 0 or left >= right or right > 1:
        return f"Класс {class_id}: некорректные границы рамки по X"

    if top < 0 or top >= bottom or bottom > 1:
        return f"Класс {class_id}: некорректные границы рамки по Y"

    return None

def validate_label_file(path: Path, allowed_class_ids) -> list[str]:
    errors = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            error = validate_label_line(line, allowed_class_ids)

            if error is not None:
                errors.append(f"{path.name}:{line_number}: {error}")

    return errors

ALLOWED_CLASS_IDS = frozenset({0, 1, 2})

if __name__ == "__main__":
    print(validate_label_line("0 0.50 0.40 0.20 0.10", ALLOWED_CLASS_IDS ))
    print(validate_label_line("7 0.50 0.40 0.20 0.10", ALLOWED_CLASS_IDS ))
    print(validate_label_line("0 0.50 abs 0.20 0.10", ALLOWED_CLASS_IDS ))
    print(validate_label_line("0 0.95 0.40 0.20 0.10", ALLOWED_CLASS_IDS ))
    print(validate_label_line("0 0.5 0.20 0.10 0.80", ALLOWED_CLASS_IDS ))
    print(validate_label_line("0 NaN 0.20 0.10 0.80", ALLOWED_CLASS_IDS ))

from src.validate_labels import validate_label_line
from src.validate_labels import validate_label_file
from src.prepare_dataset import read_class_names

def test_reads_classes_in_file_order(tmp_path):
    classes_path = tmp_path / "classes.txt"
    classes_path.write_text("car\ntruck\n", encoding="utf-8")

    class_names = read_class_names(classes_path)

    assert class_names == ["car", "truck"]

ALLOWED_CLASS_IDS = frozenset({0, 1})

def test_accepts_valid_label():
    line = "0 0.50 0.40 0.20 0.10"

    error = validate_label_line(line, ALLOWED_CLASS_IDS)

    assert error is None


def test_rejects_unknown_class_id():
    line = "2 0.50 0.40 0.20 0.10"
    allowed_class_ids = {0, 1}

    error = validate_label_line(line, ALLOWED_CLASS_IDS)

    assert error is not None

def test_rejects_string_frame_values():
    line = "0 0.50 abs 0.20 0.10"

    error = validate_label_line(line, ALLOWED_CLASS_IDS)

    assert error is not None

def test_rejects_entry_frame_by_x():
    line = "0 0.95 0.40 0.20 0.10"

    error = validate_label_line(line, ALLOWED_CLASS_IDS)

    assert error is not None
    
def test_rejects_entry_frame_by_y():
    line = "0 0.5 0.20 0.10 0.80"
    
    error = validate_label_line(line, ALLOWED_CLASS_IDS)

    assert error is not None

def test_rejects_infinitive_values():
    line = "0 NaN 0.20 0.10 0.80"
    
    error = validate_label_line(line, ALLOWED_CLASS_IDS)

    assert error is not None

def test_reports_label_errors_with_line_numbers(tmp_path):
    label_path = tmp_path / "frame_001.txt"
    label_path.write_text(
        "0 0.50 0.40 0.20 0.10\n"
        "7 0.50 0.40 0.20 0.10\n"
        "0 0.50 abs 0.20 0.10\n",
        encoding="utf-8",
    )

    errors = validate_label_file(label_path, ALLOWED_CLASS_IDS)

    assert len(errors) == 2
    assert errors[0].startswith("frame_001.txt:2:")
    assert errors[1].startswith("frame_001.txt:3:")

# if __name__ == "__main__":

#     print(validate_label_, ALLOWED_CLASS_IDS ))
#     print(validate_label_line("0 0.5 0.20 0.10 0.80", ALLOWED_CLASS_IDS ))
#     print(validate_label_line("0 NaN 0.20 0.10 0.80", ALLOWED_CLASS_IDS ))
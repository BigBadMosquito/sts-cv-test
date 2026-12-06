import csv
from pathlib import Path
import torch
from torch.utils.tensorboard import SummaryWriter

def log_training_metrics(run_dir: Path, git_commit: str, dataset_sha256: str) -> None:
    csv_path = run_dir / "results.csv"

    try:
        csv_file = csv_path.open("r", encoding="utf-8", newline="")
    except OSError as error:
        raise OSError(f"Не удалось открыть {csv_path}: {error.strerror}") from error

    metric_columns = [
        "train/box_loss",
        "train/cls_loss",
        "train/dfl_loss",
        "val/box_loss",
        "val/cls_loss",
        "val/dfl_loss",
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
    ]

    with csv_file, SummaryWriter(log_dir=str(run_dir)) as writer:
        text = (run_dir / "args.yaml").read_text(encoding="utf-8")
        writer.add_text("run/git_commit", git_commit, global_step=0)
        writer.add_text("run/parameters", text, global_step=0)
        writer.add_text("run/dataset_sha256", dataset_sha256, global_step=0)

        reader = csv.DictReader(csv_file)
        # Дополнительная проверка наличия всех колонок
        required_columns = {"epoch", *metric_columns}
        actual_columns = set(reader.fieldnames or [])
        missing_columns = required_columns - actual_columns

        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"{csv_path}: отсутствуют колонки {missing}")
        
        for line_number, row in enumerate(reader, start=2):
            raw_epoch = row["epoch"]
            try:
                epoch = int(raw_epoch)
            except (ValueError, TypeError) as error:
                raise ValueError(
                    f"{csv_path}, строка {line_number}: "
                    f"ожидался целый номер эпохи, получено {raw_epoch!r}"
                ) from error

            for column in metric_columns:
                raw_loss = row[column]
                try:
                    metric_value = float(raw_loss)
                except (ValueError, TypeError) as error:
                    raise ValueError(
                        f"{csv_path}, строка {line_number}: "
                        f"некорректное число (epoch={raw_epoch!r}, "
                        f"{column}={raw_loss!r})"
                    ) from error

                writer.add_scalar(column, metric_value, epoch)

        return None

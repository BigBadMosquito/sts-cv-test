import hashlib
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def write_dataset_manifest(dataset_yaml: Path, manifest_path: Path) -> str:
    dataset_root = dataset_yaml.parent
    files = [dataset_yaml]
    for folder, extensions in (("images", IMAGE_EXTENSIONS), ("labels", {".txt"})):
        files.extend(
            path for path in (dataset_root / folder).rglob("*")
            if path.is_file() and path.suffix.lower() in extensions
        )

    entries = []
    for path in sorted(files, key=lambda path: path.relative_to(dataset_root).as_posix()):
        relative_path = path.relative_to(dataset_root).as_posix()
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        entries.append(f"{digest}  {relative_path}\n")

    manifest = "".join(entries).encode("utf-8")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_bytes(manifest)
    return hashlib.sha256(manifest).hexdigest()

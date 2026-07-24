"""Dataset scanning and YOLO layout helpers for AAT (single source of truth)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import yaml

from aat.io.shapes import IMAGE_EXTENSIONS

SUPPORTED_SPLITS = {"train", "valid", "val", "test"}
SUPPORTED_SPLIT_ORDER = ("train", "valid", "val", "test")

__all__ = [
    "DatasetImageRoot",
    "DatasetKind",
    "DatasetSetupResult",
    "ImageItem",
    "ScannedDataset",
    "annotation_root_for_image_root",
    "ensure_annotation_folders",
    "guess_label_for_image",
    "guess_label_root",
    "image_roots_for_dataset",
    "prepare_dataset_for_annotation",
    "resolve_label_path",
    "scan_dataset",
    "scan_viewer_images",
    "write_dataset_yaml",
]


class DatasetKind(str, Enum):
    PLAIN_FOLDER = "plain_folder"
    YOLO_DATASET = "yolo_dataset"


@dataclass(frozen=True)
class ImageItem:
    path: Path
    split: str | None


@dataclass(frozen=True)
class ScannedDataset:
    root: Path
    kind: DatasetKind
    images: list[ImageItem]
    data_yaml: Path | None


@dataclass(frozen=True)
class DatasetImageRoot:
    split: str | None
    path: Path


@dataclass(frozen=True)
class DatasetSetupResult:
    root: Path
    data_yaml: Path
    data_yaml_created: bool
    image_roots: list[DatasetImageRoot]
    label_roots: list[Path]


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def _split_from_yolo_path(root: Path, path: Path) -> str | None:
    try:
        rel = path.relative_to(root)
    except ValueError:
        return None
    parts = rel.parts
    if len(parts) >= 3 and parts[0].lower() == "images" and parts[1].lower() in SUPPORTED_SPLITS:
        return parts[1]
    if len(parts) >= 3 and parts[0].lower() in SUPPORTED_SPLITS and parts[1].lower() == "images":
        return parts[0]
    return None


def _root_split_image_roots(root_path: Path) -> list[DatasetImageRoot]:
    return [
        DatasetImageRoot(split=split, path=(root_path / split / "images").resolve())
        for split in SUPPORTED_SPLIT_ORDER
        if (root_path / split / "images").is_dir()
    ]


def _image_roots_from_data_yaml(root_path: Path) -> list[DatasetImageRoot]:
    data_yaml = root_path / "data.yaml"
    if not data_yaml.is_file():
        return []
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    roots: list[DatasetImageRoot] = []
    for key in ("train", "val", "valid", "test"):
        value = data.get(key)
        for path in _yaml_path_values(value):
            resolved = _resolve_yaml_path(root_path, path)
            if not resolved.is_dir():
                continue
            split = _split_from_key_and_path(key, root_path, resolved)
            roots.append(DatasetImageRoot(split=split, path=resolved))
    return _dedupe_image_roots(roots)


def _yaml_path_values(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in value if isinstance(item, (str, Path))]
    return []


def _resolve_yaml_path(root_path: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = root_path / path
    return path.expanduser().resolve()


def _split_from_key_and_path(key: str, root_path: Path, image_root: Path) -> str | None:
    from_path = _split_from_yolo_path(root_path, image_root / "__aat_placeholder__.jpg")
    if from_path:
        return from_path
    normalized = "valid" if key in {"val", "valid"} else key
    return normalized if normalized in SUPPORTED_SPLITS else None


def _dedupe_image_roots(roots: list[DatasetImageRoot]) -> list[DatasetImageRoot]:
    seen: set[Path] = set()
    deduped: list[DatasetImageRoot] = []
    for item in roots:
        resolved = item.path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        deduped.append(DatasetImageRoot(split=item.split, path=resolved))
    return deduped


def _dir_contains_images(path: Path) -> bool:
    return path.is_dir() and any(child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS for child in path.rglob("*"))


def _auto_discover_image_roots(root_path: Path) -> list[DatasetImageRoot]:
    yolo_images_root = root_path / "images"
    if _dir_contains_images(yolo_images_root):
        return [DatasetImageRoot(split=None, path=yolo_images_root.resolve())]
    split_roots = _root_split_image_roots(root_path)
    if split_roots:
        return [item for item in split_roots if _dir_contains_images(item.path)]

    named_image_roots = [
        DatasetImageRoot(
            split=_split_from_yolo_path(root_path, candidate / "__aat_placeholder__.jpg"),
            path=candidate.resolve(),
        )
        for candidate in sorted(root_path.rglob("images"))
        if _dir_contains_images(candidate)
    ]
    if named_image_roots:
        return _dedupe_image_roots(named_image_roots)
    return [DatasetImageRoot(split=None, path=root_path)] if _dir_contains_images(root_path) else []


def image_roots_for_dataset(root: str | Path) -> list[DatasetImageRoot]:
    root_path = Path(root).expanduser().resolve()
    yaml_roots = _image_roots_from_data_yaml(root_path)
    if yaml_roots:
        return yaml_roots
    return _auto_discover_image_roots(root_path)


def scan_dataset(root: str | Path) -> ScannedDataset:
    root_path = Path(root).expanduser().resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {root_path}")

    data_yaml = root_path / "data.yaml"
    image_roots = image_roots_for_dataset(root_path)
    is_yolo = any(item.path != root_path for item in image_roots) or data_yaml.exists()

    images = [
        ImageItem(path=p, split=item.split or (_split_from_yolo_path(root_path, p) if is_yolo else None))
        for item in image_roots
        for p in sorted(item.path.rglob("*"))
        if _is_image(p)
    ]
    if not images:
        raise ValueError(f"No supported images found under {root_path}")

    return ScannedDataset(
        root=root_path,
        kind=DatasetKind.YOLO_DATASET if is_yolo else DatasetKind.PLAIN_FOLDER,
        images=images,
        data_yaml=data_yaml if data_yaml.exists() else None,
    )


def annotation_root_for_image_root(image_root: str | Path) -> Path:
    root = Path(image_root).expanduser().resolve()
    if root.name.lower() == "images":
        return root.parent / "labels"
    parts = list(root.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index].lower() == "images":
            parts[index] = "labels"
            return Path(*parts)
    return root / "labels"


def ensure_annotation_folders(dataset_root: str | Path) -> list[Path]:
    root_path = Path(dataset_root).expanduser().resolve()
    if not root_path.is_dir():
        raise NotADirectoryError(f"Dataset folder not found: {root_path}")
    created_or_existing: list[Path] = []
    for item in image_roots_for_dataset(root_path):
        if item.path == root_path:
            continue
        label_root = annotation_root_for_image_root(item.path)
        label_root.mkdir(parents=True, exist_ok=True)
        created_or_existing.append(label_root)
    return created_or_existing


def prepare_dataset_for_annotation(
    dataset_root: str | Path,
    *,
    names: list[str],
    overwrite_data_yaml: bool = False,
) -> DatasetSetupResult:
    root_path = Path(dataset_root).expanduser().resolve()
    if not root_path.is_dir():
        raise NotADirectoryError(f"Dataset folder not found: {root_path}")
    image_roots = image_roots_for_dataset(root_path)
    if not image_roots:
        raise ValueError(f"No supported images found under {root_path}")

    data_yaml = root_path / "data.yaml"
    data_yaml_created = False
    if overwrite_data_yaml or not data_yaml.exists():
        write_dataset_yaml(data_yaml, root_path=root_path, image_roots=image_roots, names=names)
        data_yaml_created = True

    # Re-read through the data.yaml we just wrote when possible. This keeps setup,
    # loading, and later generation aligned on the exact same declared paths.
    image_roots = image_roots_for_dataset(root_path)
    label_roots: list[Path] = []
    for item in image_roots:
        if item.path == root_path:
            continue
        label_root = annotation_root_for_image_root(item.path)
        label_root.mkdir(parents=True, exist_ok=True)
        label_roots.append(label_root)

    return DatasetSetupResult(
        root=root_path,
        data_yaml=data_yaml,
        data_yaml_created=data_yaml_created,
        image_roots=image_roots,
        label_roots=label_roots,
    )


def write_dataset_yaml(
    path: str | Path,
    *,
    root_path: Path,
    image_roots: list[DatasetImageRoot],
    names: list[str],
) -> None:
    yaml_path = Path(path)
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, object] = {}

    for item in image_roots:
        key = _yaml_key_for_split(item.split)
        if key is None:
            key = "train" if "train" not in data else None
        if key is None or key in data:
            continue
        data[key] = _portable_relative_path(root_path, item.path)

    if "train" not in data and image_roots:
        data["train"] = _portable_relative_path(root_path, image_roots[0].path)
    data["nc"] = len(names)
    data["names"] = names
    yaml_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _yaml_key_for_split(split: str | None) -> str | None:
    if not split:
        return None
    normalized = split.lower()
    if normalized == "valid":
        return "val"
    if normalized in {"train", "val", "test"}:
        return normalized
    return normalized


def _portable_relative_path(root_path: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root_path.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def resolve_label_path(image_path: Path, *, images_root: Path | None = None, labels_root: Path | None = None) -> Path:
    img = Path(image_path).expanduser().resolve()
    if labels_root is not None:
        labels_root = Path(labels_root).expanduser().resolve()
        if images_root is not None:
            try:
                rel = img.relative_to(Path(images_root).expanduser().resolve())
                return labels_root / rel.with_suffix(".txt")
            except ValueError:
                pass
        return labels_root / img.with_suffix(".txt").name
    direct = img.with_suffix(".txt")
    if direct.exists():
        return direct
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return direct


# Viewer / annotation helpers (modular, extracted)
def scan_viewer_images(image_root: str | Path) -> list[Path]:
    root = Path(image_root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Image folder not found: {root}")
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def guess_label_root(image_root: Path) -> Path | None:
    root = image_root.expanduser().resolve()
    candidate = annotation_root_for_image_root(root)
    if candidate.is_dir():
        return candidate
    return None


def guess_label_for_image(image_path: Path) -> Path | None:
    image = image_path.expanduser().resolve()
    direct = image.with_suffix(".txt")
    if direct.exists():
        return direct
    parts = list(image.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index].lower() == "images":
            parts[index] = "labels"
            candidate = Path(*parts).with_suffix(".txt")
            return candidate if candidate.exists() else None
    return None

from PIL import Image

import yaml

from aat.dataset import ensure_annotation_folders, prepare_dataset_for_annotation, resolve_label_path, scan_dataset


def _make_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8)).save(path)


def test_scan_dataset_supports_train_valid_test_split_root(tmp_path):
    root = tmp_path / "Dataset Master"
    _make_image(root / "train" / "images" / "a.jpg")
    _make_image(root / "valid" / "images" / "b.jpg")
    _make_image(root / "test" / "images" / "c.jpg")
    (root / "data.yaml").write_text("train: train/images\nval: valid/images\ntest: test/images\nnames: ['Player']\n", encoding="utf-8")

    scanned = scan_dataset(root)

    assert [item.split for item in scanned.images] == ["train", "valid", "test"]
    assert scanned.data_yaml == root / "data.yaml"


def test_ensure_annotation_folders_creates_in_place_split_labels(tmp_path):
    root = tmp_path / "Dataset Master"
    image_path = root / "valid" / "images" / "b.jpg"
    _make_image(root / "train" / "images" / "a.jpg")
    _make_image(image_path)
    _make_image(root / "test" / "images" / "c.jpg")

    roots = ensure_annotation_folders(root)

    assert roots == [root / "train" / "labels", root / "valid" / "labels", root / "test" / "labels"]
    assert all(path.is_dir() for path in roots)
    assert resolve_label_path(image_path, images_root=root) == root / "valid" / "labels" / "b.txt"


def test_prepare_dataset_creates_data_yaml_when_missing(tmp_path):
    root = tmp_path / "Dataset Master"
    _make_image(root / "train" / "images" / "a.jpg")
    _make_image(root / "valid" / "images" / "b.jpg")
    _make_image(root / "test" / "images" / "c.jpg")

    result = prepare_dataset_for_annotation(root, names=["Player"])

    assert result.data_yaml_created is True
    data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    assert data["train"] == "train/images"
    assert data["val"] == "valid/images"
    assert data["test"] == "test/images"
    assert data["nc"] == 1
    assert data["names"] == ["Player"]
    assert all(path.is_dir() for path in [root / "train" / "labels", root / "valid" / "labels", root / "test" / "labels"])


def test_existing_data_yaml_is_authoritative_for_setup(tmp_path):
    root = tmp_path / "Dataset Master"
    _make_image(root / "source" / "train_imgs" / "a.jpg")
    _make_image(root / "source" / "val_imgs" / "b.jpg")
    (root / "data.yaml").write_text(
        "train: source/train_imgs\nval: source/val_imgs\nnames: ['Existing']\n",
        encoding="utf-8",
    )

    result = prepare_dataset_for_annotation(root, names=["Ignored"])

    assert result.data_yaml_created is False
    assert [item.path for item in result.image_roots] == [
        root / "source" / "train_imgs",
        root / "source" / "val_imgs",
    ]
    assert [path.relative_to(root).as_posix() for path in result.label_roots] == [
        "source/train_imgs/labels",
        "source/val_imgs/labels",
    ]
    assert "Existing" in (root / "data.yaml").read_text(encoding="utf-8")

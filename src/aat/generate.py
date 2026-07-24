"""High-level API: turn a pretrained model into a ready-to-use YOLO detect dataset.

This is the core "use an engine to make a detect dataset" capability of AAT.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from shutil import copy2
from typing import Any, Callable

from aat.dataset import scan_dataset
from aat.inference import get_engine
from aat.inference.protocol import DetectionEngine, Prediction
from aat.io.labels import write_yolo_label


@dataclass
class GenerateConfig:
    images_root: Path
    model_path: Path
    output_root: Path
    backend: str = "auto"
    worker_command: list[str] | None = None
    class_names: list[str] | None = None
    confidence: float = 0.25
    iou: float = 0.45
    copy_images: bool = True
    batch_size: int = 8
    force: bool = False


@dataclass
class GenerateResult:
    processed: int = 0
    failed: int = 0
    total_detections: int = 0
    output_root: Path | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def generate_detect_dataset(
    config: GenerateConfig,
    *,
    progress: Callable[[dict[str, Any]], None] | None = None,
    engine: DetectionEngine | None = None,
) -> GenerateResult:
    """Run inference over images and write a standard YOLO detection dataset."""
    out = GenerateResult()
    out.output_root = Path(config.output_root).expanduser().resolve()

    images_root = Path(config.images_root).expanduser().resolve()
    model_p = Path(config.model_path).expanduser().resolve()

    if out.output_root.exists() and any(out.output_root.iterdir()) and not config.force:
        raise RuntimeError(f"Output directory is not empty: {out.output_root}. Use force=True.")

    scanned = scan_dataset(images_root)
    batch_size = max(1, int(config.batch_size))

    engine_kwargs: dict[str, Any] = {"confidence": config.confidence, "iou": config.iou, "batch_size": batch_size}
    if config.worker_command is not None:
        engine_kwargs["worker_command"] = config.worker_command
    if config.class_names is not None:
        engine_kwargs["names"] = config.class_names
    eng: DetectionEngine = engine or get_engine(model_p, backend=config.backend, **engine_kwargs)

    names = config.class_names or eng.names or [f"class_{i}" for i in range(80)]
    yaml_lines = _data_yaml_lines(scanned.images, names)
    (out.output_root / "data.yaml").parent.mkdir(parents=True, exist_ok=True)
    (out.output_root / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    images_out = out.output_root / "images"
    labels_out = out.output_root / "labels"
    meta_out = out.output_root / "metadata"

    try:
        for start in range(0, len(scanned.images), batch_size):
            batch = scanned.images[start : start + batch_size]
            try:
                preds = eng.predict(
                    [item.path for item in batch],
                    conf=config.confidence,
                    iou=config.iou,
                    batch_size=batch_size,
                )
                if len(preds) != len(batch):
                    raise RuntimeError(f"prediction count mismatch: expected {len(batch)}, got {len(preds)}")
            except Exception as exc:
                for item in batch:
                    out.failed += 1
                    out.errors.append(f"{item.path}: {exc}")
                    if progress:
                        progress({"error": str(exc), "image": str(item.path)})
                continue

            for item, pred in zip(batch, preds, strict=True):
                try:
                    _write_prediction_outputs(
                        pred,
                        item_path=item.path,
                        split=item.split,
                        model_path=model_p,
                        confidence=config.confidence,
                        copy_images=config.copy_images,
                        images_out=images_out,
                        labels_out=labels_out,
                        meta_out=meta_out,
                    )
                    out.processed += 1
                    out.total_detections += len(pred.boxes)
                    if progress:
                        progress({"processed": out.processed, "image": str(item.path), "dets": len(pred.boxes)})
                except Exception as exc:
                    out.failed += 1
                    out.errors.append(f"{item.path}: {exc}")
                    if progress:
                        progress({"error": str(exc), "image": str(item.path)})
    finally:
        if engine is None:
            close = getattr(eng, "close", None)
            if close:
                close()

    return out


def _write_prediction_outputs(
    pred: Prediction,
    *,
    item_path: Path,
    split: str | None,
    model_path: Path,
    confidence: float,
    copy_images: bool,
    images_out: Path,
    labels_out: Path,
    meta_out: Path,
) -> None:
    split_name = split or ""
    img_target = images_out / split_name / item_path.name if split_name else images_out / item_path.name
    lbl_target = labels_out / split_name / f"{item_path.stem}.txt" if split_name else labels_out / f"{item_path.stem}.txt"

    if copy_images:
        img_target.parent.mkdir(parents=True, exist_ok=True)
        copy2(item_path, img_target)

    lbl_target.parent.mkdir(parents=True, exist_ok=True)
    write_yolo_label(
        lbl_target,
        pred.boxes,
        image_width=pred.width or 640,
        image_height=pred.height or 480,
        include_confidence=False,
    )

    meta_target = meta_out / split_name / f"{item_path.stem}.json" if split_name else meta_out / f"{item_path.stem}.json"
    meta_target.parent.mkdir(parents=True, exist_ok=True)
    import json

    meta_target.write_text(
        json.dumps(
            {
                "model": str(model_path),
                "confidence_threshold": confidence,
                "detections": [{"class_id": box.class_id, "confidence": box.confidence} for box in pred.boxes],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _data_yaml_lines(images, names: list[str]) -> list[str]:
    splits = []
    for item in images:
        if item.split and item.split not in splits:
            splits.append(item.split)
    yaml_lines = ["path: ."]
    if splits:
        if "train" in splits:
            yaml_lines.append("train: images/train")
        validation_split = "valid" if "valid" in splits else "val" if "val" in splits else None
        if validation_split:
            yaml_lines.append(f"val: images/{validation_split}")
        if "test" in splits:
            yaml_lines.append("test: images/test")
        if "train" not in splits and not validation_split and "test" not in splits:
            yaml_lines.append(f"train: images/{splits[0]}")
    else:
        yaml_lines.append("train: images")
    yaml_lines.append("names:")
    for i, n in enumerate(names):
        yaml_lines.append(f"  {i}: {n}")
    return yaml_lines


def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description="AAT: Generate YOLO detect dataset from a pretrained model/engine")
    p.add_argument("--model", required=True, help="Path to .pt / .engine / .onnx")
    p.add_argument("--images", required=True, help="Folder of images or YOLO dataset root")
    p.add_argument("--out", required=True, help="Output dataset root")
    p.add_argument("--backend", default="auto", choices=["auto", "ultralytics", "worker", "cpp", "tensorrt", "trt"])
    p.add_argument("--worker", help="Path to C++ worker executable for worker/tensorrt backend")
    p.add_argument("--class-name", action="append", default=None, help="Class name. Repeat in class-id order.")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    cfg = GenerateConfig(
        images_root=Path(args.images),
        model_path=Path(args.model),
        output_root=Path(args.out),
        backend=args.backend,
        worker_command=[args.worker] if args.worker else None,
        class_names=args.class_name,
        confidence=args.conf,
        iou=args.iou,
        batch_size=max(1, args.batch_size),
        force=args.force,
    )
    res = generate_detect_dataset(cfg)
    print(f"AAT generate complete: {res.processed} images, {res.total_detections} boxes, {res.failed} failed")
    if res.errors:
        print("Errors:", res.errors[:3])

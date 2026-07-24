"""Pluggable inference engines for AAT.

The heart of "use an engine to make a detect dataset".
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

from aat.inference.protocol import DetectionEngine, EngineConfig, Prediction
from aat.inference.ultralytics_engine import UltralyticsDetectionEngine
from aat.inference.worker_engine import WorkerDetectionEngine


def get_engine(model_path: str | Path, backend: str = "auto", **kw: object) -> DetectionEngine:
    """Factory for available AAT inference backends."""
    model = Path(model_path)
    selected = _select_backend(model, backend)
    if selected == "ultralytics":
        return UltralyticsDetectionEngine(model_path, **kw)  # type: ignore[arg-type]
    if selected == "worker":
        worker_command = kw.pop("worker_command", None) or _default_worker_command()
        return WorkerDetectionEngine(model_path, worker_command=worker_command, **kw)  # type: ignore[arg-type]
    raise ValueError(f"Unknown inference backend: {backend}")


def _select_backend(model_path: Path, backend: str) -> str:
    selected = backend.strip().lower()
    if selected == "auto":
        return "worker" if model_path.suffix.lower() == ".engine" else "ultralytics"
    if selected in {"trt", "tensorrt", "worker"}:
        return "worker"
    if selected == "ultralytics":
        return "ultralytics"
    raise ValueError(f"Unknown inference backend: {backend}")


def _default_worker_command() -> Sequence[str]:
    worker = _find_worker_executable()
    if worker is None:
        expected = "engine\\yolo_annotation_worker.exe" if sys.platform.startswith("win") else "engine/yolo_annotation_worker"
        raise RuntimeError(
            "TensorRT worker backend requires yolo_annotation_worker.exe.\n"
            f"Expected to find it at {expected} next to the app or project root.\n"
            "Rebuild with build.ps1, or pass worker_command=[...] explicitly."
        )
    return [str(worker)]


def _find_worker_executable() -> Path | None:
    exe_name = "yolo_annotation_worker.exe" if sys.platform.startswith("win") else "yolo_annotation_worker"
    candidates: list[Path] = []

    if getattr(sys, "frozen", False):
        app_dir = Path(sys.executable).resolve().parent
        candidates.extend([app_dir / "engine" / exe_name, app_dir / "_internal" / "engine" / exe_name])
        bundle_dir = Path(getattr(sys, "_MEIPASS", app_dir)).resolve()
        candidates.extend([bundle_dir / "engine" / exe_name, bundle_dir.parent / "engine" / exe_name])

    package_root = Path(__file__).resolve().parents[3]
    candidates.extend(
        [
            package_root / "engine" / exe_name,
            package_root / "build" / "Arrington Annotation Tool" / "engine" / exe_name,
            Path.cwd() / "engine" / exe_name,
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


__all__ = [
    "DetectionEngine",
    "EngineConfig",
    "Prediction",
    "UltralyticsDetectionEngine",
    "WorkerDetectionEngine",
    "get_engine",
]

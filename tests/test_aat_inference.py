from aat.inference import get_engine
from aat.inference.ultralytics_engine import UltralyticsDetectionEngine
from aat.inference.worker_engine import WorkerDetectionEngine


def test_get_engine_selects_worker_for_tensorrt_engine(tmp_path):
    model = tmp_path / "model.engine"
    model.write_bytes(b"stub")

    engine = get_engine(model, worker_command=[str(tmp_path / "yolo_annotation_worker.exe")])

    assert isinstance(engine, WorkerDetectionEngine)


def test_get_engine_selects_ultralytics_for_pt_model(tmp_path):
    model = tmp_path / "model.pt"
    model.write_bytes(b"stub")

    engine = get_engine(model)

    assert isinstance(engine, UltralyticsDetectionEngine)

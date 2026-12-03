"""Model loading, class mapping safety rules and the per-frame detection stage."""

import numpy as np
import pytest

from conftest import HAS_ULTRALYTICS
from roadscan.config import DetectorConfig, PreprocessConfig
from roadscan.errors import ModelClassMismatchError, ModelNotFoundError
from roadscan.models.detector import Detection, inspect_model, resolve_class_mapping
from roadscan.pipeline.detection_pipeline import FrameDetector
from roadscan.pipeline.preprocessing import Preprocessor


def test_class_mapping_exact_codes_only_by_default():
    mapping, unmapped = resolve_class_mapping({0: "D00", 1: "d40", 2: "person"})
    assert mapping == {0: "D00", 1: "D40"} and unmapped == ["person"]


def test_coco_names_never_map_silently():
    coco = {0: "person", 1: "bicycle", 2: "car"}
    assert resolve_class_mapping(coco) == ({}, ["person", "bicycle", "car"])


def test_explicit_class_map_and_invalid_target():
    mapping, _ = resolve_class_mapping({0: "Potholes", 1: "Alligator Crack"}, {"potholes": "D40", "alligator crack": "D20"})
    assert mapping == {0: "D40", 1: "D20"}
    with pytest.raises(ValueError):
        resolve_class_mapping({0: "x"}, {"x": "D99"})


def test_missing_weights_status_and_error(tmp_path):
    info = inspect_model(tmp_path / "nope.pt")
    assert not info.exists and not info.usable and "Train" in info.message
    if HAS_ULTRALYTICS:
        from roadscan.models.detector import YoloDetector

        with pytest.raises(ModelNotFoundError, match="not trained / not found"):
            YoloDetector(DetectorConfig(weights=str(tmp_path / "nope.pt")))


def test_detection_object_fields():
    d = Detection(frame_index=12, timestamp_s=0.4, class_id=3, confidence=0.9, xyxy=(1, 2, 3, 4), track_id=7)
    data = d.to_dict()
    for key in ("frame_index", "timestamp_s", "class_id", "class_code", "class_name", "confidence", "xyxy"):
        assert key in data
    assert d.class_code == "D40" and d.class_name == "Pothole"


@pytest.mark.skipif(not HAS_ULTRALYTICS, reason="ultralytics not installed")
def test_loads_roadscan_model_and_runs_bytetrack(untrained_roadscan_weights):
    from roadscan.models.detector import YoloDetector

    info = inspect_model(untrained_roadscan_weights)
    assert info.usable and info.status == "ready"
    det = YoloDetector(DetectorConfig(weights=str(untrained_roadscan_weights), device="cpu", imgsz=320))
    frame = np.full((240, 320, 3), 100, np.uint8)
    for i in range(3):  # real Ultralytics track() + ByteTrack path; random weights may find nothing
        out = det.detect(frame, frame_index=i, timestamp_s=i / 10)
        assert all(isinstance(d, Detection) and 0 <= d.class_id < 4 for d in out)
    det.reset_tracker()


@pytest.mark.skipif(not HAS_ULTRALYTICS, reason="ultralytics not installed")
def test_coco_style_model_is_refused(tmp_path):
    import torch
    from ultralytics.nn.tasks import DetectionModel

    from roadscan.models.detector import YoloDetector

    model = DetectionModel("yolo11n.yaml", nc=3, verbose=False)
    model.names = {0: "person", 1: "car", 2: "truck"}
    path = tmp_path / "coco_like.pt"
    torch.save({"model": model.half(), "train_args": {}}, path)
    assert inspect_model(path).status == "wrong classes"
    with pytest.raises(ModelClassMismatchError, match="cannot be used"):
        YoloDetector(DetectorConfig(weights=str(path), device="cpu"))


class _RecordingDetector:
    def __init__(self, boxes):
        self.boxes, self.seen_shape, self.offset = boxes, None, None

    def reset_tracker(self):
        pass

    def detect(self, image, frame_index=0, timestamp_s=0.0, track=True, y_offset=0):
        self.seen_shape, self.offset = image.shape, y_offset
        return [Detection(frame_index, timestamp_s, 3, 0.9, (b[0], b[1] + y_offset, b[2], b[3] + y_offset), 1) for b in self.boxes]


def test_frame_detector_crops_roi_and_filters_above_horizon():
    rec = _RecordingDetector([(10, 5, 50, 40), (10, -40, 50, -5)])  # second box ends above the ROI after offset
    fd = FrameDetector(rec, Preprocessor(PreprocessConfig(clahe=False, bilateral=False)), roi_top=100)
    out = fd(np.zeros((300, 400, 3), np.uint8), 0, 0.0)
    assert rec.seen_shape == (200, 400, 3) and rec.offset == 100
    assert len(out) == 1 and out[0].xyxy[1] == 105
    assert fd.filtered_above_horizon == 1

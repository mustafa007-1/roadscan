"""RoadScan with the real Ultralytics ByteTrack, fed scripted boxes instead of model output.

Only the network's output is replaced; the tracker, the detector wrapper and the counting
stage are the real ones. These cases depend on how Ultralytics hands untracked boxes back,
which unit tests with made-up track IDs cannot show.
"""

import numpy as np
import pytest

from conftest import HAS_ULTRALYTICS
from roadscan.config import load_config
from roadscan.models.detector import YoloDetector, tracker_settings
from roadscan.models.severity import SeverityEstimator
from roadscan.pipeline.tracking_pipeline import TrackingStage

pytestmark = pytest.mark.skipif(not HAS_ULTRALYTICS, reason="ultralytics not installed")
FRAME = np.full((600, 1000, 3), 100, np.uint8)


@pytest.fixture
def scripted(untrained_roadscan_weights, monkeypatch):
    """``scripted(conf, boxes)`` -> TrackingStage after feeding boxes {frame: [(x, y, w, h, conf, class)]}."""
    import torch
    from ultralytics.engine.results import Results
    from ultralytics.models.yolo.detect import DetectionPredictor

    current: list = []

    def postprocess(self, preds, img, orig_imgs, **kwargs):
        rows = [[x, y, x + w, y + h, c, k] for x, y, w, h, c, k in current if c >= self.args.conf]
        boxes = torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)
        return [Results(FRAME, path="frame", names=self.model.names, boxes=boxes)]

    monkeypatch.setattr(DetectionPredictor, "postprocess", postprocess)
    cfg = load_config(overrides={"detector": {"weights": str(untrained_roadscan_weights), "device": "cpu", "imgsz": 64}})
    detector = YoloDetector(cfg.detector)

    def run(conf: float, boxes: dict, frames: int = 80) -> TrackingStage:
        detector.cfg.conf = conf
        detector.reset_tracker()
        stage = TrackingStage(cfg, SeverityEstimator(cfg.severity, None))
        for i in range(frames):
            current[:] = boxes.get(i, [])
            stage.update(detector.detect(FRAME, i, i / 10), FRAME)
        return stage

    return run


def steady(start: int, n: int, conf: float, x: int = 100, cls: int = 3, dy: int = 6) -> dict:
    """One defect approaching the camera for ``n`` frames."""
    return {start + i: [(x, 100 + dy * i, 60, 40, conf, cls)] for i in range(n)}


@pytest.mark.parametrize("conf, score", [(0.25, 0.27), (0.15, 0.17), (0.25, 0.6)])
def test_steady_defect_just_above_the_threshold_is_counted_once(scripted, conf, score):
    assert scripted(conf, steady(3, 30, score)).tracker.stats().confirmed_defects == 1


def test_unrelated_one_frame_blips_never_join_or_make_a_defect(scripted):
    boxes = steady(3, 8, 0.6, cls=0)
    for k in range(6):  # same image position, 0.9 s apart: different places on the road
        boxes[20 + 9 * k] = [(500, 100, 60, 40, 0.2, 1)]
    stage = scripted(0.15, boxes)
    assert stage.tracker.stats().confirmed_defects == 1
    defect = stage.tracker.confirmed[0]
    assert defect.class_code == "D00" and defect.last_frame == 10 and defect.class_consistency == 1.0


def test_weak_boxes_continue_a_track_but_never_start_one(scripted):
    assert not scripted(0.4, steady(3, 30, 0.2)).tracker.tracks
    fading = steady(3, 30, 0.6)
    for i in range(10, 20):  # a shadow passes: confidence drops below the threshold
        fading[i] = [(*fading[i][0][:4], 0.2, 3)]
    stage = scripted(0.4, fading)
    assert stage.tracker.stats().total_tracks == 1 and stage.tracker.confirmed[0].frames_seen >= 28


def test_reused_detector_takes_the_new_confidence(scripted):
    assert scripted(0.5, steady(3, 30, 0.3)).tracker.stats().confirmed_defects == 0
    assert scripted(0.25, steady(3, 30, 0.3)).tracker.stats().confirmed_defects == 1


@pytest.mark.parametrize("tracker", ["bytetrack.yaml", "config/bytetrack_roadscan.yaml", "config/bytetrack_sparse.yaml"])
def test_tracker_thresholds_follow_the_detector_confidence(tracker):
    cfg = load_config(overrides={"detector": {"tracker": tracker, "conf": 0.15}}).detector
    s = tracker_settings(cfg)
    assert s["new_track_thresh"] == s["track_high_thresh"] == 0.15 and s["track_low_thresh"] == 0.1
    cfg.conf = 0.05
    assert tracker_settings(cfg)["track_low_thresh"] == 0.05

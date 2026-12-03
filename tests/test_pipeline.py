"""Video reading, preprocessing, the full runner, reports, map and evaluation metrics."""

import json

import numpy as np
import pandas as pd
import pytest

from conftest import HAS_FOLIUM, HAS_ULTRALYTICS
from roadscan.classes import Severity
from roadscan.errors import CorruptedVideoError, InvalidFormatError, MissingFileError
from roadscan.evaluation.detection_metrics import ImageGT, ImagePred, evaluate_detections
from roadscan.evaluation.video_evaluation import counting_metrics, match_defects, quadratic_kappa, severity_metrics
from roadscan.models.gps import load_gps_log
from roadscan.pipeline.preprocessing import Preprocessor, side_by_side
from roadscan.pipeline.report_generator import DEFECT_COLUMNS
from roadscan.pipeline.runner import VideoAnalyzer
from roadscan.pipeline.video_reader import VideoReader, read_metadata
from synthetic import BlobDetector, make_drive_video, make_road_video, write_gps_csv


@pytest.fixture(scope="module")
def drive(tmp_path_factory):
    d = tmp_path_factory.mktemp("drive")
    return make_drive_video(d / "drive.mp4"), write_gps_csv(d / "gps.csv", seconds=12)


def test_video_metadata_and_sampling(tmp_path):
    v = make_road_video(tmp_path / "v.mp4", frames=30, fps=10)
    meta = read_metadata(v)
    assert (meta.width, meta.height, meta.frame_count) == (640, 360, 30) and meta.duration_s == pytest.approx(3.0)
    frames = list(VideoReader(v, stride=3, max_width=320))
    assert [f.index for f in frames] == list(range(0, 30, 3))
    assert frames[1].timestamp_s == pytest.approx(0.3) and frames[0].image.shape == (180, 320, 3)


def test_video_errors(tmp_path):
    with pytest.raises(MissingFileError):
        read_metadata(tmp_path / "missing.mp4")
    (tmp_path / "a.txt").write_text("x")
    with pytest.raises(InvalidFormatError):
        read_metadata(tmp_path / "a.txt")
    (tmp_path / "broken.mp4").write_bytes(b"\x00" * 2048)
    with pytest.raises(CorruptedVideoError):
        read_metadata(tmp_path / "broken.mp4")


def test_preprocessing_keeps_shape_and_comparison(cfg):
    img = np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    out = Preprocessor(cfg.preprocess).enhance(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert side_by_side(img, out, 60).shape == (120, 320, 3)


def test_runner_counts_each_defect_once_with_gps_and_severity(drive, cfg, calibration):
    video, gps_csv = drive
    gps = load_gps_log(gps_csv)
    res = VideoAnalyzer(cfg, BlobDetector(), calibration, gps).run(video, run_id="t1")
    assert res.status == "completed"
    df = res.defects
    assert len(df) == 3 and df["defect_id"].is_unique and df["track_id"].is_unique  # 3 potholes, 3 rows
    assert list(df.columns) == DEFECT_COLUMNS
    assert (df["damage_class"] == "D40").all()
    assert set(df["severity"]) <= {"MEDIUM", "HIGH"}  # potholes are never LOW
    assert (df["gps_status"] == "interpolated").all() and df["representative_latitude"].notna().all()
    assert (df["gps_sync_method"] == "relative log").all()
    # representative position = frame of the largest box, not the first frame
    assert (df["representative_timestamp"] > df["first_seen_timestamp"]).all()
    s = res.summary
    assert s["total_unique_defects"] == 3 and s["tracking"]["unconfirmed_tracks"] >= 1  # the 2-frame blip
    assert s["gps_coverage"]["percent"] == 100.0 and s["performance"]["average_fps"] > 0
    saved = json.loads(res.paths.summary_json.read_text())
    assert saved["class_distribution"]["D40"] == 3
    assert pd.read_csv(res.paths.defects_csv).shape[0] == 3
    assert res.paths.video.exists() and res.paths.video.stat().st_size > 0
    if HAS_FOLIUM:
        assert res.paths.map_html.exists() and "Defect #1" in res.paths.map_html.read_text()


def test_runner_without_calibration_or_gps(drive, cfg):
    res = VideoAnalyzer(cfg, BlobDetector(), None, None).run(drive[0], run_id="t2")
    df = res.defects
    assert len(df) == 3
    assert (df["severity"] == Severity.UNMEASURED.value).all()
    assert df["severity_reason"].str.contains("not calibrated").all()
    assert (df["gps_status"] == "no_gps_log").all() and df["representative_latitude"].isna().all()
    assert not res.paths.map_html.exists()
    assert any("calibration" in w for w in res.warnings) and any("GPS" in w for w in res.warnings)


def test_interrupted_run_saves_partial_results(drive, cfg, calibration):
    calls = {"n": 0}

    def stop_after_60():
        calls["n"] += 1
        return calls["n"] > 60

    res = VideoAnalyzer(cfg, BlobDetector(), calibration, None).run(drive[0], run_id="t3", should_stop=stop_after_60)
    assert res.status == "interrupted" and res.summary["video"]["frames_processed"] == 60
    assert res.paths.defects_csv.exists() and len(res.defects) == 1  # only the first pothole was passed


def test_empty_video_results(tmp_path, cfg):
    v = make_road_video(tmp_path / "empty.mp4", frames=10, blip=False)

    class Nothing(BlobDetector):
        def detect(self, *a, **k):
            return []

    res = VideoAnalyzer(cfg, Nothing(), None, None).run(v, run_id="t4")
    assert res.status == "completed" and res.defects.empty and list(res.defects.columns) == DEFECT_COLUMNS


@pytest.mark.skipif(not HAS_ULTRALYTICS, reason="ultralytics not installed")
def test_runner_with_real_ultralytics_model(drive, cfg, untrained_roadscan_weights):
    """Full pipeline through the real YOLO11 + ByteTrack code (random weights: counts are not meaningful)."""
    from roadscan.models.detector import YoloDetector

    cfg.detector.weights, cfg.detector.device, cfg.detector.imgsz = str(untrained_roadscan_weights), "cpu", 320
    cfg.tracking.frame_stride = 6
    res = VideoAnalyzer(cfg, YoloDetector(cfg.detector), None, None).run(drive[0], run_id="t5")
    assert res.status == "completed" and res.summary["video"]["frames_processed"] == 30


def test_detection_metrics_perfect_and_empty():
    gt = {"a": ImageGT(np.array([[0, 0, 10, 10], [20, 20, 40, 40]]), np.array([3, 0]))}
    perfect = {"a": ImagePred(np.array([[0, 0, 10, 10], [20, 20, 40, 40]]), np.array([0.9, 0.8]), np.array([3, 0]))}
    m = evaluate_detections(gt, perfect)
    assert m["map50"] == pytest.approx(1.0) and m["at_conf"]["f1"] == pytest.approx(1.0)
    assert m["ap50_per_class"]["D10"] is None and "D10" in m["classes_without_ground_truth"]
    none = evaluate_detections(gt, {"a": ImagePred(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))})
    assert none["map50"] == 0.0 and none["at_conf"]["recall"] == 0.0


def test_detection_metrics_wrong_class_and_low_iou():
    gt = {"a": ImageGT(np.array([[0, 0, 10, 10]]), np.array([3]))}
    wrong_cls = {"a": ImagePred(np.array([[0, 0, 10, 10]]), np.array([0.9]), np.array([0]))}
    shifted = {"a": ImagePred(np.array([[6, 6, 16, 16]]), np.array([0.9]), np.array([3]))}
    assert evaluate_detections(gt, wrong_cls)["ap50_per_class"]["D40"] == 0.0
    assert evaluate_detections(gt, shifted)["at_conf"]["tp"] == 0


def test_video_evaluation_duplicates_missed_and_severity():
    pred = pd.DataFrame({
        "defect_id": [1, 2, 3, 4], "damage_class": ["D40", "D40", "D00", "D40"],
        "first_seen_timestamp": [1.0, 2.0, 5.0, 20.0], "last_seen_timestamp": [3.0, 3.2, 6.0, 21.0],
        "representative_timestamp": [2.8, 3.1, 5.8, 20.9], "severity": ["HIGH", "HIGH", "LOW", "MEDIUM"],
    })
    ref = pd.DataFrame({"ref_id": [1, 2, 3], "damage_class": ["D40", "D00", "D10"],
                        "timestamp_s": [3.0, 6.0, 9.0], "severity": ["HIGH", "MEDIUM", "LOW"]})
    m = match_defects(pred, ref)
    c = counting_metrics(pred, ref, m)
    assert (c["matched"], c["duplicates"], c["false_positives"], c["missed"]) == (2, 1, 1, 1)
    assert c["count_error_pct"] == pytest.approx(33.3) and c["within_15pct_target"] is False
    s = severity_metrics(m)
    assert s["pairs_compared"] == 2 and s["agreement"] == 0.5
    assert quadratic_kappa(np.eye(3) * 5) == pytest.approx(1.0)

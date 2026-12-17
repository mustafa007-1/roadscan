"""Track IDs, the five-frame confirmation rule and once-only counting."""

import numpy as np

from roadscan.classes import Severity
from roadscan.models.detector import Detection
from roadscan.models.tracker import DefectTracker, IoUTracker


def det(frame, track_id, cls=3, conf=0.8, box=(10, 10, 50, 50)):
    return Detection(frame, frame / 10, cls, conf, box, track_id)


def test_five_frame_confirmation_and_single_count():
    tr = DefectTracker(min_track_frames=5)
    for f in range(4):
        tr.update([det(f, 1)])
    assert not tr.tracks[1].confirmed and tr.stats().confirmed_defects == 0 and tr.stats().unconfirmed_tracks == 1
    tr.update([det(4, 1)])
    assert tr.tracks[1].confirmed and tr.tracks[1].defect_id == 1
    for f in range(5, 60):  # seen in many more frames: still one defect
        tr.update([det(f, 1)])
    s = tr.stats()
    assert s.confirmed_defects == 1 and s.unique_by_class["D40"] == 1 and s.total_detections == 60


def test_short_tracks_never_counted():
    tr = DefectTracker(min_track_frames=5)
    for f in range(3):
        tr.update([det(f, 1), det(f, 2, box=(100, 100, 120, 120))])
    for f in range(3, 8):
        tr.update([det(f, 2, box=(100, 100, 120, 120))])
    s = tr.stats()
    assert s.confirmed_defects == 1 and s.unconfirmed_tracks == 1
    assert [t.track_id for t in tr.confirmed] == [2]


def test_duplicate_box_of_same_track_in_one_frame_is_ignored():
    tr = DefectTracker(min_track_frames=2)
    tr.update([det(0, 1), det(0, 1, box=(12, 12, 52, 52))])
    assert tr.tracks[1].frames_seen == 1 and not tr.tracks[1].confirmed


def test_defect_ids_follow_confirmation_order():
    tr = DefectTracker(min_track_frames=2)
    tr.update([det(0, 9)])
    tr.update([det(1, 3), det(1, 9)])   # track 9 confirms first
    tr.update([det(2, 3)])
    assert tr.tracks[9].defect_id == 1 and tr.tracks[3].defect_id == 2


def test_majority_class_and_consistency():
    tr = DefectTracker(min_track_frames=1)
    for f, cls in enumerate([0, 0, 1, 0]):
        tr.update([det(f, 1, cls=cls, conf=0.5)])
    t = tr.tracks[1]
    assert t.class_code == "D00" and abs(t.class_consistency - 0.75) < 1e-9


def test_best_box_crop_and_history():
    frame = np.arange(200 * 200 * 3, dtype=np.uint8).reshape(200, 200, 3)
    tr = DefectTracker(min_track_frames=1, crop_padding=0)
    tr.update([det(0, 1, box=(10, 10, 20, 20))], frame)
    tr.update([det(1, 1, box=(10, 10, 60, 40))], frame)
    tr.update([det(2, 1, box=(10, 10, 30, 30))], frame)
    t = tr.tracks[1]
    assert t.best_frame == 1 and t.best_xyxy == (10, 10, 60, 40)
    assert t.best_crop.shape == (30, 50, 3) and t.best_crop_origin == (10, 10)
    assert len(t.history) == 3 and t.first_seen_s == 0.0 and t.last_seen_s == 0.2
    assert t.severity_grade == Severity.UNMEASURED  # nothing assessed yet


def test_detections_without_track_id_are_not_counted():
    tr = DefectTracker(min_track_frames=1)
    tr.update([det(0, None)])
    assert tr.stats().detections_without_track == 1 and tr.stats().confirmed_defects == 0


def test_iou_tracker_assigns_stable_ids():
    iou = IoUTracker(iou_threshold=0.3)
    a = iou.assign([det(0, None, box=(10, 10, 50, 50)), det(0, None, box=(200, 200, 240, 240))])
    b = iou.assign([det(1, None, box=(14, 14, 54, 54)), det(1, None, box=(300, 10, 320, 30))])
    assert b[0].track_id == a[0].track_id
    assert b[1].track_id not in (a[0].track_id, a[1].track_id)


def test_fallback_ids_expire_on_empty_frames_and_never_mix_with_detector_ids(cfg):
    from roadscan.models.severity import SeverityEstimator
    from roadscan.pipeline.tracking_pipeline import TrackingStage

    cfg.tracking.max_missed_frames = 3
    image = np.zeros((100, 100, 3), np.uint8)
    stage = TrackingStage(cfg, SeverityEstimator(cfg.severity, None))
    stage.update([det(0, None)], image)
    for _ in range(10):
        stage.update([], image)
    stage.update([det(11, None)], image)  # same place in the image, long after: another defect
    assert len(stage.tracker.tracks) == 2 and stage.used_fallback

    stage = TrackingStage(cfg, SeverityEstimator(cfg.severity, None))
    stage.update([det(0, 1)], image)
    stage.update([det(1, None, box=(60, 60, 90, 90))], image)  # box the detector's tracker rejected
    assert stage.tracker.tracks[1].frames_seen == 1 and not stage.used_fallback

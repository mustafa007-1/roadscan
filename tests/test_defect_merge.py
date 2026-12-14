import numpy as np
import pandas as pd
import pytest

from roadscan.config import load_config
from roadscan.evaluation.video_evaluation import evaluate_sections
from roadscan.pipeline.defect_merge import merge_defects
from roadscan.pipeline.detection_pipeline import FrameDetector


def _df(rows):
    cols = ["defect_id", "damage_class", "severity", "first_seen_timestamp", "last_seen_timestamp",
            "total_track_frames", "max_confidence"]
    return pd.DataFrame(rows, columns=cols)


def test_merge_joins_split_crack_section():
    df = _df([[1, "D00", "MEDIUM", 479, 481, 3, 0.6],
              [2, "D00", "HIGH", 606, 609, 4, 0.58],
              [3, "D20", "HIGH", 612, 616, 5, 0.59]])
    out = merge_defects(df, gap_s=3)
    assert len(out) == 2
    m = out[out["merged_defect_ids"] == "2+3"].iloc[0]
    assert m["damage_class"] == "D20"          # same severity: the member seen in more frames
    assert (m["first_seen_timestamp"], m["last_seen_timestamp"]) == (606, 616)
    assert m["total_track_frames"] == 9
    assert out[out["defect_id"] == 1].iloc[0]["merged_defect_ids"] == "1"


def test_merge_respects_gap_and_classes():
    df = _df([[1, "D00", "LOW", 0, 2, 3, 0.5],
              [2, "D40", "HIGH", 3, 4, 2, 0.9],     # pothole never merges with a crack
              [3, "D10", "LOW", 10, 12, 3, 0.5]])   # 8 s after defect 1: too far
    out = merge_defects(df, gap_s=3)
    assert len(out) == 3
    same_class = merge_defects(_df([[1, "D00", "LOW", 0, 2, 3, .5], [2, "D10", "LOW", 3, 4, 3, .5]]),
                               gap_s=3, crack_group=False)
    assert len(same_class) == 2


def test_merge_off_keeps_table():
    df = _df([[1, "D00", "LOW", 0, 2, 3, 0.5], [2, "D00", "LOW", 3, 4, 3, 0.5]])
    out = merge_defects(df, gap_s=0)
    assert len(out) == 2 and list(out["merged_defect_ids"]) == ["1", "2"]


def test_sections_evaluation():
    df = _df([[1, "D00", "LOW", 479, 481, 3, .5], [2, "D20", "HIGH", 606, 616, 9, .6], [3, "D00", "LOW", 900, 901, 2, .5]])
    r = evaluate_sections(df, [(364, 489), (605, 619), (751, 756)])
    assert r["sections_found"] == 2 and r["section_recall"] == pytest.approx(0.667, abs=1e-3)
    assert r["defects_outside_sections"] == [3] and r["extra_defects_in_found_sections"] == 0


class _Recorder:
    def __init__(self):
        self.shape = None

    def detect(self, image, frame_index=0, timestamp_s=0.0, track=True, y_offset=0):
        self.shape = image.shape
        return []

    def reset_tracker(self):
        pass


def test_roi_bottom_crops_dashboard():
    cfg = load_config(overrides={"preprocess": {"enhance_for_detection": False}})
    from roadscan.pipeline.preprocessing import Preprocessor
    rec = _Recorder()
    FrameDetector(rec, Preprocessor(cfg.preprocess), roi_top=400, roi_bottom=640)(np.zeros((960, 1280, 3), np.uint8), 0, 0.0)
    assert rec.shape[:2] == (240, 1280)
    rec2 = _Recorder()
    FrameDetector(rec2, Preprocessor(cfg.preprocess), roi_top=400)(np.zeros((960, 1280, 3), np.uint8), 0, 0.0)
    assert rec2.shape[:2] == (560, 1280)


def test_config_rejects_bad_roi_bottom():
    with pytest.raises(ValueError):
        load_config(overrides={"preprocess": {"roi_bottom_frac": 0.3}})

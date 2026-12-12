"""Calibration, crack measurement and rule-based severity grading."""

import cv2
import numpy as np
import pytest
import yaml

from roadscan.classes import Severity
from roadscan.config import SeverityConfig, load_config
from roadscan.errors import CalibrationError
from roadscan.models.severity import SeverityEstimator, analyze_crack, grade
from roadscan.pipeline.calibration import Calibration, from_lane_measurements, load_calibration


def test_calibration_maps_quad_to_lane_units(calibration):
    xy, valid = calibration.to_lane_units(calibration.src_points)
    assert valid.all()
    assert np.allclose(xy, [[0, 0], [1, 0], [1, 3], [0, 3]], atol=1e-4)
    _, above = calibration.to_lane_units(np.array([[320, 100]]))
    assert not above[0]


def test_calibration_save_load_and_scale(tmp_path, calibration):
    p = calibration.save(tmp_path / "cal.yaml")
    again = load_calibration(p)
    assert np.allclose(again.src_points, calibration.src_points) and again.quad_length_lw == 3.0
    half = calibration.scaled_to(320, 180)
    xy, _ = half.to_lane_units(calibration.src_points / 2)
    assert np.allclose(xy[:2], [[0, 0], [1, 0]], atol=1e-3)
    with pytest.raises(CalibrationError):
        calibration.scaled_to(400, 400)  # different aspect ratio


def test_calibration_validation():
    with pytest.raises(CalibrationError):
        Calibration((640, 360), [[594, 340], [46, 340], [228, 200], [412, 200]], 3.0)  # left/right swapped
    with pytest.raises(CalibrationError):
        from_lane_measurements((640, 360), [[46, 340], [594, 340], [412, 200], [228, 200]], quad_length_m=12)
    assert from_lane_measurements((640, 360), [[46, 340], [594, 340], [412, 200], [228, 200]],
                                  quad_length_m=10.5, lane_width_m=3.5).quad_length_lw == pytest.approx(3.0)


def test_uncalibrated_template_means_not_calibrated(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"calibrated": False, "src_points": None}))
    assert load_calibration(p) is None and load_calibration(tmp_path / "missing.yaml") is None


def test_grade_boundaries():
    assert grade(0.1, (0.2, 0.5)) == Severity.LOW
    assert grade(0.2, (0.2, 0.5)) == Severity.MEDIUM
    assert grade(0.5, (0.2, 0.5)) == Severity.HIGH


@pytest.mark.parametrize("box, reason", [
    ((300, 300, 305, 305), "too small"),
    ((300, 100, 340, 160), "above the horizon"),  # entirely above the horizon
])
def test_not_measured_reasons(calibration, box, reason):
    r = SeverityEstimator(SeverityConfig(), calibration).assess("D40", box)
    assert r.severity == Severity.UNMEASURED and reason in r.reason


def test_no_calibration_is_never_graded():
    r = SeverityEstimator(SeverityConfig(), None).assess("D40", (100, 250, 300, 340))
    assert r.severity == Severity.UNMEASURED and r.status == "not_measured" and "not calibrated" in r.reason


def test_too_far_is_not_measured():
    cal = Calibration((640, 360), [[46, 340], [594, 340], [412, 200], [228, 200]], quad_length_lw=3.0, horizon_y=150)
    r = SeverityEstimator(SeverityConfig(max_measure_distance_lw=4.0), cal).assess("D40", (300, 168, 340, 185))
    assert r.severity == Severity.UNMEASURED and "too far" in r.reason


def test_pothole_minimum_medium_and_large_high(calibration):
    est = SeverityEstimator(SeverityConfig(), calibration)
    small = est.assess("D40", (310, 320, 330, 335))
    assert small.severity == Severity.MEDIUM and "minimum" in small.reason and small.width_lw < 0.10
    big = est.assess("D40", (150, 300, 450, 340))
    assert big.severity == Severity.HIGH and big.width_lw >= 0.25
    assert big.width_m == pytest.approx(big.width_lw * 3.5, abs=1e-3)


def test_alligator_area_grading(calibration):
    est = SeverityEstimator(SeverityConfig(), calibration)
    assert est.assess("D20", (300, 320, 340, 338)).severity == Severity.LOW
    big = est.assess("D20", (100, 230, 540, 340))
    assert big.severity == Severity.HIGH and big.metric.startswith("area")


def test_crack_analysis_measures_a_line_and_rejects_texture():
    img = np.full((80, 120, 3), 120, np.uint8)
    cv2.line(img, (10, 40), (110, 42), (30, 30, 30), 3)
    m = analyze_crack(img, SeverityConfig())
    assert m.ok and 80 < m.skeleton_length_px < 130 and 1.5 < m.mean_width_px < 6
    rng = np.random.default_rng(0)
    for _ in range(5):
        noise = rng.integers(0, 255, (80, 120, 3), dtype=np.uint8)
        assert not analyze_crack(noise, SeverityConfig()).ok
    asphalt = np.clip(120 + rng.normal(0, 18, (100, 140, 1)), 0, 255).astype(np.uint8).repeat(3, 2)
    assert not analyze_crack(asphalt, SeverityConfig()).ok


def test_crack_analysis_accepts_a_crack_network():
    rng = np.random.default_rng(1)
    img = np.full((120, 160, 3), 120, np.uint8)
    for x in range(10, 160, 25):
        cv2.line(img, (x, 5), (x + int(rng.integers(-8, 8)), 115), (30, 30, 30), 2)
    for y in range(10, 120, 25):
        cv2.line(img, (5, y), (155, y + int(rng.integers(-6, 6))), (30, 30, 30), 2)
    m = analyze_crack(img, SeverityConfig())
    assert m.ok and m.crack_fraction < 0.45


def test_transverse_crack_uses_measured_length(calibration):
    frame = np.full((360, 640, 3), 120, np.uint8)
    cv2.line(frame, (150, 320), (490, 322), (30, 30, 30), 3)
    box = (145, 312, 495, 330)
    crop = frame[box[1]:box[3], box[0]:box[2]]
    r = SeverityEstimator(SeverityConfig(), calibration).assess("D10", box, crop, (box[0], box[1]))
    assert r.status == "measured" and r.length_lw == pytest.approx(0.62, abs=0.08)
    assert r.severity in (Severity.MEDIUM, Severity.HIGH)


def test_config_threshold_validation():
    with pytest.raises(ValueError):
        load_config(overrides={"severity": {"pothole_width_ratio": [0.5, 0.1]}})
    with pytest.raises(KeyError):
        load_config(overrides={"severity": {"not_a_key": 1}})


def test_box_reaching_the_horizon_is_measured_on_its_near_part():
    cal = Calibration((640, 360), [[46, 340], [594, 340], [412, 200], [228, 200]], quad_length_lw=3.0, horizon_y=150)
    est = SeverityEstimator(SeverityConfig(max_measure_distance_lw=8.0), cal)
    r = est.assess("D00", (300, 120, 330, 350))  # runs from below the near edge up past the horizon
    assert r.status == "measured" and "clipped" in r.reason
    assert r.length_lw is not None and r.length_lw <= 8.0 + 1.5
    far = est.assess("D40", (300, 120, 340, 160))  # entirely near/above the horizon
    assert far.severity == Severity.UNMEASURED

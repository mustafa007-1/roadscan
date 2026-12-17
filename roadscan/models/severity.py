"""Rule-based severity assessment in the calibrated bird's-eye view.

All measurements are normalised by the calibrated lane width (lw):

* D00 / D10 linear cracks - crack length (skeleton extent, or box extent if the
  crack pixels cannot be isolated) and mean crack width from skeletonisation;
* D20 alligator cracks    - damaged area (box footprint on the road plane), lw^2;
* D40 potholes            - pothole width on the road plane; never below MEDIUM.

Thresholds come from ``config/severity.yaml``. They are **experimental heuristics**
to be tuned against human grading - not validated engineering thresholds and not
a pavement condition index.

If a measurement is not possible (no calibration, box too small, too far away,
or above the horizon) the result is ``NOT MEASURED`` with the reason. A grade is
never invented.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from skimage.morphology import skeletonize

from roadscan.classes import LINEAR_CRACK_CODES, POTHOLE_CODE, CRACK_CODES, Severity
from roadscan.config import SeverityConfig
from roadscan.pipeline.calibration import Calibration
from roadscan.utils.helpers import box_area


@dataclass
class CrackMeasurement:
    ok: bool
    reason: str | None
    crack_pixels: int = 0
    crack_fraction: float = 0.0
    skeleton_length_px: float = 0.0
    mean_width_px: float = 0.0
    skeleton_points: np.ndarray | None = None  # (N,2) x,y in crop coordinates
    mask: np.ndarray | None = None


@dataclass
class SeverityResult:
    severity: Severity
    status: str                         # "measured" | "not_measured"
    reason: str | None = None           # why it could not be measured / notes
    metric: str | None = None           # which normalised measure decided the grade
    normalized_size: float | None = None
    length_lw: float | None = None
    width_lw: float | None = None
    area_lw2: float | None = None
    crack_width_lw: float | None = None
    distance_lw: float | None = None    # distance ahead of the calibration quad's near edge
    length_m: float | None = None
    width_m: float | None = None
    crack_width_m: float | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["severity"] = self.severity.value
        return d


def not_measured(reason: str) -> SeverityResult:
    return SeverityResult(Severity.UNMEASURED, "not_measured", reason)


def grade(value: float, thresholds: tuple[float, float]) -> Severity:
    low_med, med_high = thresholds
    if value >= med_high:
        return Severity.HIGH
    if value >= low_med:
        return Severity.MEDIUM
    return Severity.LOW


def relative_size(xyxy, width: int, height: int, thresholds_pct: tuple[float, float]) -> tuple[float, str]:
    """Share of the image a box covers (%), and SMALL / MEDIUM-SIZED / LARGE.

    Needs no calibration, so it is available when severity is NOT MEASURED. It is not a
    severity: it depends on how close the camera is, and a box is larger than the damage in it.
    """
    pct = 100.0 * box_area(xyxy) / (width * height)
    low, high = thresholds_pct
    return round(pct, 2), "LARGE" if pct >= high else "MEDIUM-SIZED" if pct >= low else "SMALL"


def analyze_crack(crop_bgr: np.ndarray, cfg: SeverityConfig) -> CrackMeasurement:
    """Isolate dark crack pixels inside a box and measure them by skeletonisation.

    Adaptive thresholding finds pixels darker than their neighbourhood; morphological
    opening removes speckle, closing bridges small gaps; small components are dropped.
    The skeleton length approximates the crack length, and
    ``crack pixel area / skeleton length`` approximates its mean width.
    """
    if crop_bgr is None or crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 8:
        return CrackMeasurement(False, "crop too small for crack analysis")
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    block = cfg.adaptive_block_size
    limit = min(gray.shape[:2]) - (1 - min(gray.shape[:2]) % 2)  # largest odd size that fits
    block = max(3, min(block, limit))
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, cfg.adaptive_c)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    major = max(mask.shape[:2])
    largest_extent = 0.0
    for i in range(1, n):
        extent = max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) / major
        # Texture specks and blotches are compact and local; a crack is a thin structure that
        # runs across the box the detector drew around it.
        if stats[i, cv2.CC_STAT_AREA] >= cfg.min_component_px and extent >= cfg.component_min_extent:
            keep[labels == i] = 255
            largest_extent = max(largest_extent, extent)
    pixels = int(np.count_nonzero(keep))
    fraction = pixels / keep.size
    if pixels == 0:
        return CrackMeasurement(False, "no crack-like structure isolated inside the box", mask=keep)
    if largest_extent < cfg.crack_min_extent:
        return CrackMeasurement(False, f"dark structure spans only {largest_extent:.0%} of the box (texture, not a crack)",
                                pixels, fraction, mask=keep)
    if fraction > cfg.max_crack_fraction:
        return CrackMeasurement(False, f"crack mask covers {fraction:.0%} of the box (texture/shadow, not a crack)",
                                pixels, fraction, mask=keep)
    skel = skeletonize(keep > 0)
    ys, xs = np.nonzero(skel)
    length = float(len(xs))
    if length < 3:
        return CrackMeasurement(False, "crack skeleton too short", pixels, fraction, mask=keep)
    return CrackMeasurement(True, None, pixels, fraction, length, pixels / length,
                            np.stack([xs, ys], axis=1).astype(float), keep)


def _principal_extent(points: np.ndarray) -> tuple[float, np.ndarray]:
    """Extent of points along their principal axis, and that axis (unit vector)."""
    centred = points - points.mean(axis=0)
    if len(points) < 2:
        return 0.0, np.array([1.0, 0.0])
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    axis = vt[0]
    proj = centred @ axis
    return float(proj.max() - proj.min()), axis


class SeverityEstimator:
    def __init__(self, cfg: SeverityConfig, calibration: Calibration | None):
        self.cfg = cfg
        self.calibration = calibration
        self.pothole_floor = Severity.parse(cfg.pothole_min_grade)

    def _row_at_distance(self, x: float, y_top: float, y_bottom: float, max_lw: float) -> float | None:
        """Highest image row in [y_top, y_bottom] whose road point is valid and at most ``max_lw`` ahead."""
        cal = self.calibration
        xy, ok = cal.to_lane_units(np.array([[x, y_bottom]]))
        if not ok[0] or xy[0, 1] > max_lw:
            return None
        lo, hi = float(y_top), float(y_bottom)  # invariant: hi is acceptable
        for _ in range(40):
            mid = (lo + hi) / 2
            xy, ok = cal.to_lane_units(np.array([[x, mid]]))
            if ok[0] and xy[0, 1] <= max_lw:
                hi = mid
            else:
                lo = mid
            if hi - lo < 0.5:
                break
        return hi

    def assess(self, class_code: str, xyxy, crop: np.ndarray | None = None,
               crop_origin: tuple[int, int] = (0, 0)) -> SeverityResult:
        cfg, cal = self.cfg, self.calibration
        if not cfg.enabled:
            return not_measured("severity assessment disabled in config")
        if cal is None:
            return not_measured("camera not calibrated (config/calibration.yaml) - lane width unknown")
        x1, y1, x2, y2 = (float(v) for v in xyxy)
        if (y2 - y1) < cfg.min_box_height_px or (x2 - x1) < cfg.min_box_width_px:
            return not_measured(f"box too small to measure ({x2 - x1:.0f}x{y2 - y1:.0f} px)")
        corners = np.array([[x1, y2], [x2, y2], [x2, y1], [x1, y1]])
        xy, valid = cal.to_lane_units(corners)
        clip_note = None
        if not valid.all() or float(xy[:, 1].max()) > cfg.max_measure_distance_lw:
            # Long cracks often run up to the horizon (or the ROI top). Measure the near part
            # of the box, up to max_measure_distance_lw ahead, instead of giving up on all of it.
            y_clip = self._row_at_distance((x1 + x2) / 2, y1, y2, cfg.max_measure_distance_lw)
            if y_clip is None or (y2 - y_clip) < cfg.min_box_height_px:
                if not valid.all():
                    return not_measured("box reaches above the horizon / outside the road plane")
                return not_measured(f"too far away ({float(xy[:, 1].max()):.1f} lane widths ahead > "
                                    f"{cfg.max_measure_distance_lw})")
            y1 = y_clip
            corners = np.array([[x1, y2], [x2, y2], [x2, y1], [x1, y1]])
            xy, valid = cal.to_lane_units(corners)
            if not valid.all():
                return not_measured("box reaches above the horizon / outside the road plane")
            clip_note = (f"box clipped at {cfg.max_measure_distance_lw:g} lane widths ahead; "
                         "the part further away is not measured")
        distance = float(xy[:, 1].max())
        if distance > cfg.max_measure_distance_lw:
            return not_measured(f"too far away ({distance:.1f} lane widths ahead > {cfg.max_measure_distance_lw})")
        if xy[:, 1].min() < -cfg.max_measure_distance_lw:
            return not_measured("box maps behind the camera (check calibration)")
        width_lw = float(xy[:, 0].max() - xy[:, 0].min())
        length_lw = float(xy[:, 1].max() - xy[:, 1].min())
        area_lw2 = float(abs(cv2.contourArea(xy.astype(np.float32))))
        result = SeverityResult(Severity.UNMEASURED, "measured", width_lw=width_lw, length_lw=length_lw,
                                area_lw2=area_lw2, distance_lw=float(xy[:, 1].min()))
        notes: list[str] = [clip_note] if clip_note else []

        crack_grade = None
        if class_code in CRACK_CODES and crop is not None:
            cm = analyze_crack(crop, cfg)
            if cm.ok:
                pts = cm.skeleton_points + np.asarray(crop_origin, dtype=float)
                pts_lw, ok = cal.to_lane_units(pts)
                pts_lw = pts_lw[ok]
                if class_code in LINEAR_CRACK_CODES and len(pts_lw) >= 3:
                    result.length_lw, _ = _principal_extent(pts_lw)
                    result.length_lw = float(result.length_lw)
                # Width is measured across the crack: perpendicular to its image direction.
                _, axis_img = _principal_extent(cm.skeleton_points)
                normal = np.array([-axis_img[1], axis_img[0]])
                centre = pts.mean(axis=0)
                scale = cal.local_scale(tuple(centre), tuple(normal))
                if scale is not None:
                    result.crack_width_lw = float(cm.mean_width_px * scale)
                    # Only trust the width if one pixel is well below the LOW/MEDIUM boundary.
                    if cfg.use_crack_width and scale < 0.5 * cfg.crack_width_ratio[0]:
                        crack_grade = grade(result.crack_width_lw, cfg.crack_width_ratio)
                    elif cfg.use_crack_width:
                        notes.append("crack width below image resolution at this distance; length/area used")
            else:
                notes.append(f"crack pixels not isolated ({cm.reason}); box extent used")

        if class_code in LINEAR_CRACK_CODES:
            if class_code == "D00":  # longitudinal: along the road
                length = result.length_lw if result.length_lw is not None else length_lw
            else:  # transverse: across the road
                length = result.length_lw if result.length_lw is not None else width_lw
            result.length_lw = float(length)
            result.metric, result.normalized_size = "crack length / lane width", float(length)
            sev = grade(length, cfg.linear_length_ratio)
        elif class_code == "D20":
            result.metric, result.normalized_size = "area / lane width^2", area_lw2
            sev = grade(area_lw2, cfg.alligator_area_ratio)
        elif class_code == POTHOLE_CODE:
            result.metric, result.normalized_size = "pothole width / lane width", width_lw
            sev = grade(width_lw, cfg.pothole_width_ratio)
            if sev.rank < self.pothole_floor.rank:
                sev = self.pothole_floor
                notes.append(f"pothole raised to minimum grade {self.pothole_floor.value}")
        else:
            return not_measured(f"unknown class {class_code}")

        if crack_grade is not None and crack_grade.rank > sev.rank:
            notes.append(f"grade raised by crack width ({result.crack_width_lw:.4f} lw)")
            sev = crack_grade
        result.severity = sev
        result.reason = "; ".join(notes) or None
        if cal.lane_width_m:
            k = cal.lane_width_m
            result.length_m = round(result.length_lw * k, 3) if result.length_lw is not None else None
            result.width_m = round(width_lw * k, 3)
            result.crack_width_m = round(result.crack_width_lw * k, 4) if result.crack_width_lw is not None else None
        return result

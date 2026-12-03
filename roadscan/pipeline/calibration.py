"""Camera calibration: bird's-eye view (BEV) homography and lane-width reference.

Calibration is done once per camera mounting. On a frame of a straight, flat road
the user clicks four points on the two edges of their own lane::

    top-left  (far)  ●───────● top-right (far)
                    /         \\
    bottom-left    ●───────────● bottom-right   (near, close to the bonnet)

and enters how long that stretch of road is *in lane widths* (or in metres
together with the lane width in metres). The homography maps the quad onto a
rectangle whose width is exactly one lane width, so every measurement in the
BEV is expressed in **lane widths (lw)**. No pixel is ever assumed to be a fixed
number of centimetres; metres are only reported when the user supplies the real
lane width.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from roadscan.errors import CalibrationError

BEV_LANE_PX = 100  # BEV pixels per lane width (only affects the preview image)


@dataclass
class Calibration:
    image_size: tuple[int, int]                 # (width, height) of the calibration frame
    src_points: np.ndarray                      # 4x2: bottom-left, bottom-right, top-right, top-left
    quad_length_lw: float                       # depth of the quad along the road, in lane widths
    lane_width_m: float | None = None           # optional real lane width (metres)
    horizon_y: int | None = None                # first road row; defaults to just above the quad
    notes: str = ""
    _h: np.ndarray = field(init=False, repr=False)
    _h_inv: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.src_points = np.asarray(self.src_points, dtype=np.float32).reshape(4, 2)
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))
        if self.quad_length_lw <= 0:
            raise CalibrationError("quad_length_lw must be positive")
        bl, br, tr, tl = self.src_points
        if not (bl[1] > tl[1] and br[1] > tr[1]):
            raise CalibrationError("Calibration points must be ordered bottom-left, bottom-right, top-right, top-left (bottom = nearer).")
        if not (br[0] > bl[0] and tr[0] > tl[0]):
            raise CalibrationError("Right-hand points must lie to the right of the left-hand points.")
        if cv2.contourArea(self.src_points) < 100:
            raise CalibrationError("Calibration quad is degenerate (area too small).")
        dst = self._dst_points()
        self._h = cv2.getPerspectiveTransform(self.src_points, dst)
        self._h_inv = np.linalg.inv(self._h)
        # The homogeneous scale w keeps one sign for points on the road plane in front of
        # the camera; record that sign at the quad centre to test other points against.
        centre = np.append(self.src_points.mean(axis=0), 1.0)
        self._w_sign = float(np.sign((self._h @ centre)[2])) or 1.0
        if self.horizon_y is None:
            self.horizon_y = int(max(0, min(tl[1], tr[1]) - 0.05 * self.image_size[1]))

    # -- geometry ----------------------------------------------------------
    def _dst_points(self) -> np.ndarray:
        """Quad corners in lane-width units: x in [0, 1], y in [0, L] with y=0 at the near edge."""
        L = self.quad_length_lw
        return np.float32([[0, 0], [1, 0], [1, L], [0, L]])

    def to_lane_units(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map image points (N,2) to road-plane coordinates in lane widths.

        Returns ``(xy, valid)``; ``xy[:,0]`` is lateral (lw) and ``xy[:,1]`` the distance
        ahead of the near edge of the calibration quad (lw). ``valid`` is False for
        points on/above the horizon, where the road-plane mapping breaks down.
        """
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        homog = np.hstack([pts, np.ones((len(pts), 1))]) @ self._h.T
        w = homog[:, 2]
        valid = (w * self._w_sign > 1e-9) & (pts[:, 1] > (self.horizon_y or 0))
        xy = homog[:, :2] / np.where(np.abs(w) < 1e-12, 1e-12, w)[:, None]
        return xy, valid

    def local_scale(self, point: tuple[float, float], direction: tuple[float, float]) -> float | None:
        """Lane widths per image pixel at ``point`` along unit ``direction``."""
        p = np.asarray(point, dtype=float)
        d = np.asarray(direction, dtype=float)
        d = d / (np.linalg.norm(d) or 1.0)
        xy, valid = self.to_lane_units(np.stack([p, p + d]))
        if not valid.all():
            return None
        return float(np.linalg.norm(xy[1] - xy[0]))

    def scaled_to(self, width: int, height: int) -> "Calibration":
        """Same calibration for frames resized to ``width`` x ``height``."""
        sx, sy = width / self.image_size[0], height / self.image_size[1]
        if abs(sx - sy) > 0.02:
            raise CalibrationError(
                f"Video aspect ratio ({width}x{height}) differs from the calibration frame "
                f"({self.image_size[0]}x{self.image_size[1]}); recalibrate for this camera."
            )
        return Calibration(
            image_size=(width, height),
            src_points=self.src_points * np.float32([sx, sy]),
            quad_length_lw=self.quad_length_lw,
            lane_width_m=self.lane_width_m,
            horizon_y=int(round(self.horizon_y * sy)) if self.horizon_y is not None else None,
            notes=self.notes,
        )

    # -- visualisation -----------------------------------------------------
    def warp_bev(self, frame: np.ndarray, ahead_lw: float | None = None, side_lw: float = 1.0) -> np.ndarray:
        """Bird's-eye image: own lane plus ``side_lw`` lane widths on each side."""
        ahead = ahead_lw if ahead_lw is not None else self.quad_length_lw * 1.5
        s = BEV_LANE_PX
        # lane units -> BEV image pixels (x right, y up the road -> image rows decrease)
        width_px, height_px = int((1 + 2 * side_lw) * s), int(ahead * s)
        m = np.array([[s, 0, side_lw * s], [0, -s, height_px], [0, 0, 1]], dtype=np.float64)
        return cv2.warpPerspective(frame, m @ self._h, (width_px, height_px))

    def draw_overlay(self, frame: np.ndarray) -> np.ndarray:
        out = frame.copy()
        pts = self.src_points.astype(np.int32)
        cv2.polylines(out, [pts], True, (0, 220, 255), 2, cv2.LINE_AA)
        for p, name in zip(pts, ("BL", "BR", "TR", "TL")):
            cv2.circle(out, tuple(int(v) for v in p), 5, (0, 220, 255), -1)
            cv2.putText(out, name, (int(p[0]) + 6, int(p[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)
        if self.horizon_y is not None:
            cv2.line(out, (0, self.horizon_y), (out.shape[1], self.horizon_y), (255, 160, 0), 1)
        return out

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "calibrated": True,
            "image_size": list(self.image_size),
            "src_points": self.src_points.round(2).tolist(),
            "quad_length_lw": float(self.quad_length_lw),
            "lane_width_m": self.lane_width_m,
            "horizon_y": self.horizon_y,
            "notes": self.notes,
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        header = "# RoadScan camera calibration (created by training/calibrate.py). Reuse for the same camera mounting.\n"
        path.write_text(header + yaml.safe_dump(self.to_dict(), sort_keys=False))
        return path

    @classmethod
    def from_dict(cls, data: dict) -> "Calibration":
        missing = [k for k in ("image_size", "src_points", "quad_length_lw") if data.get(k) in (None, [], "")]
        if missing:
            raise CalibrationError(f"Calibration is missing: {', '.join(missing)}")
        return cls(
            image_size=tuple(data["image_size"]),
            src_points=np.asarray(data["src_points"], dtype=np.float32),
            quad_length_lw=float(data["quad_length_lw"]),
            lane_width_m=float(data["lane_width_m"]) if data.get("lane_width_m") else None,
            horizon_y=int(data["horizon_y"]) if data.get("horizon_y") is not None else None,
            notes=str(data.get("notes") or ""),
        )


def load_calibration(path: str | Path | None) -> Calibration | None:
    """Load a calibration file. Returns None when the file says ``calibrated: false``.

    A missing calibration is not an error: defects are still detected and counted,
    but their severity is reported as NOT MEASURED.
    """
    if path is None or not Path(path).exists():
        return None
    data = yaml.safe_load(Path(path).read_text()) or {}
    if not data.get("calibrated", False):
        return None
    return Calibration.from_dict(data)


def from_lane_measurements(
    image_size: tuple[int, int],
    src_points: np.ndarray,
    quad_length_m: float | None = None,
    lane_width_m: float | None = None,
    quad_length_lw: float | None = None,
    horizon_y: int | None = None,
    notes: str = "",
) -> Calibration:
    """Build a calibration from either a length in lane widths, or both lengths in metres."""
    if quad_length_lw is None:
        if not (quad_length_m and lane_width_m):
            raise CalibrationError("Give quad_length_lw, or both quad_length_m and lane_width_m.")
        quad_length_lw = quad_length_m / lane_width_m
    return Calibration(image_size, np.asarray(src_points, np.float32), quad_length_lw, lane_width_m, horizon_y, notes)

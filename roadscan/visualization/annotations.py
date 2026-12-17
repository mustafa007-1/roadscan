"""Drawing boxes, labels and the HUD on video frames.

Colour scheme (consistent everywhere):
green = confirmed LOW, orange = confirmed MEDIUM, red = confirmed HIGH,
grey dashed = unconfirmed track *or* confirmed defect whose severity is NOT MEASURED.
"""

from __future__ import annotations

import cv2
import numpy as np

from roadscan.classes import CLASS_CODES, SEVERITY_BGR, SHORT_NAMES, UNCONFIRMED_BGR, Severity
from roadscan.utils.helpers import format_timestamp

FONT = cv2.FONT_HERSHEY_SIMPLEX

# Per-class colours for dataset sample previews (not used for severity).
CLASS_BGR = {"D00": (255, 170, 60), "D10": (200, 90, 255), "D20": (60, 200, 255), "D40": (60, 60, 255)}


def dashed_rectangle(img: np.ndarray, p1, p2, color, thickness: int = 2, dash: int = 10) -> None:
    x1, y1 = (int(v) for v in p1)
    x2, y2 = (int(v) for v in p2)
    for xa, ya, xb, yb in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        length = int(np.hypot(xb - xa, yb - ya))
        for s in range(0, length, dash * 2):
            e = min(s + dash, length)
            pa = (int(xa + (xb - xa) * s / max(length, 1)), int(ya + (yb - ya) * s / max(length, 1)))
            pb = (int(xa + (xb - xa) * e / max(length, 1)), int(ya + (yb - ya) * e / max(length, 1)))
            cv2.line(img, pa, pb, color, thickness, cv2.LINE_AA)


def _label(img: np.ndarray, text: str, x: int, y: int, color, scale: float) -> None:
    thick = max(1, int(round(scale)))
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    y_top = y - th - base - 4
    if y_top < 0:
        y_top, y = y, y + th + base + 4
    x = int(np.clip(x, 0, max(0, img.shape[1] - tw - 6)))
    cv2.rectangle(img, (x, y_top), (x + tw + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, y - base - 2), FONT, scale, (255, 255, 255), thick, cv2.LINE_AA)


def draw_track(img: np.ndarray, track, min_track_frames: int, scale: float = 0.5) -> None:
    """Draw one track's current box with track ID, class, confidence and status."""
    x1, y1, x2, y2 = (int(round(v)) for v in track.last_xyxy)
    short = SHORT_NAMES[track.class_code]
    conf = track.last_confidence
    if not track.confirmed:
        dashed_rectangle(img, (x1, y1), (x2, y2), UNCONFIRMED_BGR, 2)
        _label(img, f"T{track.track_id} {track.class_code} {short} {conf:.2f} ({track.frames_seen}/{min_track_frames})",
               x1, y1, UNCONFIRMED_BGR, scale)
        return
    sev = track.severity_grade
    color = SEVERITY_BGR[sev]
    text = f"#{track.defect_id} T{track.track_id} {track.class_code} {short} {conf:.2f} | {sev.value}"
    if sev == Severity.UNMEASURED:
        dashed_rectangle(img, (x1, y1), (x2, y2), color, 2)
    else:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
    _label(img, text, x1, y1, color, scale)


def draw_detection(img: np.ndarray, det, severity: Severity, size_pct: float) -> None:
    """Draw one still-photo detection: severity colour if it was measured, else the class colour."""
    x1, y1, x2, y2 = (int(round(v)) for v in det.xyxy)
    measured = severity != Severity.UNMEASURED
    color = SEVERITY_BGR[severity] if measured else CLASS_BGR[det.class_code]
    note = severity.value if measured else f"{size_pct:.1f}% of image"
    k = max(1.0, img.shape[1] / 1280)  # keep lines and text readable on 12 MP phone photos
    cv2.rectangle(img, (x1, y1), (x2, y2), color, int(round(2 * k)), cv2.LINE_AA)
    _label(img, f"{det.class_code} {SHORT_NAMES[det.class_code]} {det.confidence:.2f} | {note}", x1, y1, color, 0.5 * k)


def draw_hud(img: np.ndarray, stats, frame_index: int, timestamp_s: float, scale: float | None = None) -> None:
    """Running statistics panel in the top-left corner."""
    h, w = img.shape[:2]
    scale = scale or max(0.42, min(0.7, w / 2200))
    line_h = int(26 * scale / 0.55)
    sev = stats.by_severity
    cls = stats.unique_by_class
    lines = [
        ("RoadScan", (255, 255, 255)),
        (f"Confirmed defects: {stats.confirmed_defects}", (255, 255, 255)),
        (f"Unconfirmed tracks: {stats.unconfirmed_tracks}", (200, 200, 200)),
        (f"LOW {sev.get('LOW', 0)}  MEDIUM {sev.get('MEDIUM', 0)}  HIGH {sev.get('HIGH', 0)}", (255, 255, 255)),
        (f"Severity not measured: {sev.get('NOT MEASURED', 0)}", (200, 200, 200)),
        ("  ".join(f"{c}:{cls.get(c, 0)}" for c in CLASS_CODES), (255, 255, 255)),
        (f"Frame {frame_index}  {format_timestamp(timestamp_s)}", (180, 220, 255)),
    ]
    width = max(cv2.getTextSize(t, FONT, scale, 1)[0][0] for t, _ in lines) + 24
    height = line_h * len(lines) + 14
    overlay = img.copy()
    cv2.rectangle(overlay, (8, 8), (8 + width, 8 + height), (20, 23, 32), -1)
    cv2.addWeighted(overlay, 0.78, img, 0.22, 0, img)
    for i, (text, color) in enumerate(lines):
        y = 8 + 10 + line_h * (i + 1) - line_h // 4
        cv2.putText(img, text, (20, y), FONT, scale * (1.15 if i == 0 else 1.0), color, 2 if i == 0 else 1, cv2.LINE_AA)
    _draw_legend(img, scale)


def _draw_legend(img: np.ndarray, scale: float) -> None:
    items = [(SEVERITY_BGR[Severity.LOW], "LOW", False), (SEVERITY_BGR[Severity.MEDIUM], "MEDIUM", False),
             (SEVERITY_BGR[Severity.HIGH], "HIGH", False), (UNCONFIRMED_BGR, "unconfirmed / not measured", True)]
    s = scale * 0.9
    line_h = int(22 * s / 0.5)
    width = max(cv2.getTextSize(t, FONT, s, 1)[0][0] for _, t, _ in items) + 52
    x0 = img.shape[1] - width - 10
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, 8), (x0 + width, 8 + line_h * len(items) + 10), (255, 255, 255), -1)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
    for i, (color, text, dashed) in enumerate(items):
        y = 8 + 8 + line_h * i
        if dashed:
            dashed_rectangle(img, (x0 + 8, y + 2), (x0 + 32, y + line_h - 6), color, 2, 4)
        else:
            cv2.rectangle(img, (x0 + 8, y + 2), (x0 + 32, y + line_h - 6), color, 2)
        cv2.putText(img, text, (x0 + 40, y + line_h - 8), FONT, s, (30, 30, 30), 1, cv2.LINE_AA)


def draw_roi_line(img: np.ndarray, y: int) -> None:
    cv2.line(img, (0, y), (img.shape[1], y), (0, 200, 255), 1, cv2.LINE_AA)

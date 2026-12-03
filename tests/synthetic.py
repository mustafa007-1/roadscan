"""Synthetic test data generators.

These produce tiny, fully known inputs for unit and integration tests (and for
smoke-testing the training scripts offline). They are NOT road damage data and
nothing trained on them says anything about real performance.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from roadscan.models.detector import Detection

VOC_TEMPLATE = """<annotation>
  <filename>{filename}</filename>
  <size><width>{w}</width><height>{h}</height><depth>3</depth></size>
{objects}</annotation>
"""
OBJ_TEMPLATE = """  <object><name>{name}</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>
"""


def road_image(w: int = 320, h: int = 240, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 110, np.uint8)
    img = np.clip(img.astype(int) + rng.integers(-12, 12, (h, w, 1)), 0, 255).astype(np.uint8)
    return img


def draw_pothole(img: np.ndarray, cx: int, cy: int, rx: int, ry: int) -> tuple[int, int, int, int]:
    cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, (25, 25, 25), -1)
    return cx - rx, cy - ry, cx + rx, cy + ry


def draw_crack(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, thickness: int = 2) -> tuple[int, int, int, int]:
    cv2.line(img, (x1, y1), (x2, y2), (30, 30, 30), thickness)
    return min(x1, x2) - 2, min(y1, y2) - 2, max(x1, x2) + 2, max(y1, y2) + 2


def make_synthetic_rdd(root: str | Path, countries=("Japan", "India"), per_country: int = 12, seed: int = 0,
                       with_faults: bool = True) -> Path:
    """RDD2022-like tree: <Country>/train/images, <Country>/train/annotations/xmls, <Country>/test/images."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    for ci, country in enumerate(countries):
        img_dir = root / country / "train" / "images"
        xml_dir = root / country / "train" / "annotations" / "xmls"
        test_dir = root / country / "test" / "images"
        for d in (img_dir, xml_dir, test_dir):
            d.mkdir(parents=True, exist_ok=True)
        for i in range(per_country):
            name = f"{country}_{i:06d}"
            img = road_image(seed=seed + ci * 100 + i)
            objs = []
            if i % 3 != 2:
                cx, cy = int(rng.integers(60, 260)), int(rng.integers(120, 200))
                objs.append(("D40", *draw_pothole(img, cx, cy, int(rng.integers(12, 25)), int(rng.integers(8, 14)))))
            if i % 2 == 0:
                x = int(rng.integers(30, 290))
                objs.append(("D00", *draw_crack(img, x, 100, x + int(rng.integers(-10, 10)), 230)))
            if i % 4 == 1:
                y = int(rng.integers(100, 220))
                objs.append(("D10", *draw_crack(img, 40, y, 280, y + int(rng.integers(-6, 6)))))
            cv2.imwrite(str(img_dir / f"{name}.jpg"), img)
            xml_objs = "".join(OBJ_TEMPLATE.format(name=n, x1=a, y1=b, x2=c, y2=d) for n, a, b, c, d in objs)
            if with_faults and i == 0:
                xml_objs += OBJ_TEMPLATE.format(name="D43", x1=10, y1=10, x2=40, y2=40)      # class not used by RoadScan
                xml_objs += OBJ_TEMPLATE.format(name="D20", x1=50, y1=50, x2=50, y2=80)      # zero-width box
                xml_objs += OBJ_TEMPLATE.format(name="D20", x1=300, y1=200, x2=360, y2=260)  # partly outside -> clipped
            (xml_dir / f"{name}.xml").write_text(VOC_TEMPLATE.format(filename=f"{name}.jpg", w=320, h=240, objects=xml_objs))
        cv2.imwrite(str(test_dir / f"{country}_test_000000.jpg"), road_image(seed=999))
        if with_faults:
            (xml_dir / f"{country}_missing_image.xml").write_text(VOC_TEMPLATE.format(filename="x.jpg", w=320, h=240, objects=""))
            (img_dir / f"{country}_corrupt.jpg").write_bytes(b"not a jpeg")
            (xml_dir / f"{country}_corrupt.xml").write_text(VOC_TEMPLATE.format(filename="c.jpg", w=320, h=240, objects=""))
            (xml_dir / f"{country}_broken.xml").write_text("<annotation><object>")
            cv2.imwrite(str(img_dir / f"{country}_broken.jpg"), road_image())
    return root


def make_road_video(path: str | Path, frames: int = 40, fps: float = 10.0, w: int = 640, h: int = 360,
                    blip: bool = True) -> Path:
    """A grey road with one dark pothole approaching the camera (moving down and growing),
    plus a 2-frame dark blip that must NOT be counted as a defect."""
    path = Path(path)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(frames):
        img = np.full((h, w, 3), (200, 170, 120), np.uint8)
        cv2.fillPoly(img, [np.array([[280, 160], [360, 160], [620, 360], [20, 360]])], (95, 95, 95))
        y, r = 180 + i * 4, 6 + i * 0.8
        cv2.ellipse(img, (330, int(y)), (int(r * 1.6), int(r)), 0, 0, 360, (25, 25, 25), -1)
        if blip and 10 < i < 13:
            cv2.circle(img, (150, 300), 8, (20, 20, 20), -1)
        vw.write(img)
    vw.release()
    return path


def make_drive_video(path: str | Path, fps: float = 15.0, seconds: float = 12.0, w: int = 640, h: int = 360,
                     potholes: tuple = ((1.0, 330, 1.0), (4.5, 250, 1.6), (8.0, 380, 0.7)), blip_at: float = 6.0) -> Path:
    """Synthetic drive: several potholes, each approaching the camera over ~2.5 s, plus a 2-frame blip.

    ``potholes`` = (start time s, x position, size factor). Ground truth: len(potholes) unique defects.
    """
    path = Path(path)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = int(seconds * fps)
    for i in range(n):
        t = i / fps
        img = np.full((h, w, 3), (200, 170, 120), np.uint8)
        cv2.fillPoly(img, [np.array([[280, 160], [360, 160], [620, 360], [20, 360]])], (95, 95, 95))
        for start, x, size in potholes:
            k = (t - start) * fps
            if 0 <= k < 2.5 * fps:
                y, r = 180 + k * 4.5, (5 + k * 0.7) * size
                cv2.ellipse(img, (int(x + (x - 320) * k / 60), int(y)), (int(r * 1.6), max(2, int(r))), 0, 0, 360, (25, 25, 25), -1)
        if abs(t - blip_at) < 1.5 / fps:
            cv2.circle(img, (150, 300), 8, (20, 20, 20), -1)
        vw.write(img)
    vw.release()
    return path


def write_gps_csv(path: str | Path, seconds: float = 12.0, start_iso: str | None = None, hz: float = 1.0,
                  lat0: float = 33.0, lon0: float = 73.0, speed_mps: float = 10.0) -> Path:
    """SYNTHETIC GPS log for tests (a straight north-bound track). Relative ``elapsed_s`` unless
    ``start_iso`` is given, in which case absolute ISO timestamps are written."""
    from datetime import datetime, timedelta

    rows = ["timestamp,latitude,longitude,accuracy" if start_iso else "elapsed_s,latitude,longitude,accuracy"]
    t0 = datetime.fromisoformat(start_iso) if start_iso else None
    for k in range(int(seconds * hz) + 1):
        t = k / hz
        lat = lat0 + speed_mps * t / 111_320.0
        stamp = (t0 + timedelta(seconds=t)).isoformat() if t0 else f"{t:.1f}"
        rows.append(f"{stamp},{lat:.7f},{lon0:.7f},5")
    Path(path).write_text("\n".join(rows) + "\n")
    return Path(path)


SYNTHETIC_ROAD_CALIBRATION = {
    "calibrated": True, "image_size": [640, 360],
    "src_points": [[46, 340], [594, 340], [412, 200], [228, 200]],
    "quad_length_lw": 3.0, "lane_width_m": 3.5, "horizon_y": 165, "notes": "synthetic test road",
}


class BlobDetector:
    """TEST-ONLY detector: reports dark blobs as potholes. Used to exercise the pipeline
    deterministically in tests; the application itself only ever uses trained weights."""

    def __init__(self, class_id: int = 3, with_ids: bool = False):
        self.class_id = class_id
        self.with_ids = with_ids
        self.resets = 0

    def reset_tracker(self) -> None:
        self.resets += 1

    def detect(self, image, frame_index=0, timestamp_s=0.0, track=True, y_offset=0):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        n, _, stats, _ = cv2.connectedComponentsWithStats((gray < 50).astype(np.uint8))
        out = []
        for k in range(1, n):
            x, y, w, h, a = stats[k]
            if a < 20:
                continue
            out.append(Detection(frame_index, timestamp_s, self.class_id, 0.8,
                                 (float(x), float(y + y_offset), float(x + w), float(y + h + y_offset)), None))
        return out

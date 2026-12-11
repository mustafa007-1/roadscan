"""Street-level image sequences from Mapillary (images CC BY-SA 4.0).

Used to get real Islamabad road footage with real GPS. A Mapillary *sequence* is
one capture session: photos taken a few metres apart while driving or walking,
each with a GPS position and capture time. This module turns a sequence into:

* ``frames/<route>__NNNNN.jpg`` - frames named for ``prepare_local.py`` so a whole
  sequence acts as one route when splitting train/test (no leakage),
* ``gps.csv`` - real capture time, latitude, longitude per frame,
* ``video.mp4`` + ``gps_video.csv`` - the frames stitched at a fixed frame rate,
  with the GPS keyed to video time (``elapsed_s``) so the RoadScan pipeline can
  geotag detections,
* ``ATTRIBUTION.csv`` - photographer per frame, required by CC BY-SA.

The stitched video plays at one frame per median capture interval
(:func:`auto_fps`), so video time roughly matches real time. Photos are usually
several metres apart, so a defect is visible in fewer frames than in real dashcam
video: lower ``tracking.min_track_frames`` for these videos and say so in the report.
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

# Islamabad (urban area), lon/lat
ISLAMABAD_BBOX = (72.95, 33.60, 73.20, 33.76)
LICENSE = "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)"


@dataclass
class MlyImage:
    id: str
    sequence: str
    captured_at_ms: int
    lon: float
    lat: float
    url: str | None = None
    creator: str | None = None
    is_pano: bool = False


def tiles(bbox: Sequence[float], step: float = 0.01) -> list[tuple[float, float, float, float]]:
    """Split ``(min_lon, min_lat, max_lon, max_lat)`` into step x step degree tiles."""
    min_lon, min_lat, max_lon, max_lat = bbox
    if not (min_lon < max_lon and min_lat < max_lat):
        raise ValueError(f"Invalid bbox {bbox}: expected min_lon < max_lon and min_lat < max_lat")
    out = []
    nx = math.ceil(round((max_lon - min_lon) / step, 9))
    ny = math.ceil(round((max_lat - min_lat) / step, 9))
    for i in range(nx):
        for j in range(ny):
            a, b = min_lon + i * step, min_lat + j * step
            out.append((round(a, 6), round(b, 6), round(min(a + step, max_lon), 6), round(min(b + step, max_lat), 6)))
    return out


def parse_image(rec: dict) -> MlyImage | None:
    """Mapillary Graph API image record -> MlyImage (None if it lacks a position or time)."""
    geom = rec.get("computed_geometry") or rec.get("geometry") or {}
    coords = geom.get("coordinates")
    if not coords or rec.get("captured_at") is None or not rec.get("sequence"):
        return None
    creator = rec.get("creator") or {}
    return MlyImage(
        id=str(rec["id"]),
        sequence=str(rec["sequence"]),
        captured_at_ms=int(rec["captured_at"]),
        lon=float(coords[0]),
        lat=float(coords[1]),
        url=rec.get("thumb_2048_url") or rec.get("thumb_1024_url"),
        creator=creator.get("username") if isinstance(creator, dict) else None,
        is_pano=bool(rec.get("is_pano", False)),
    )


def pick_sequences(images: Iterable[MlyImage], min_images: int = 60, max_sequences: int = 5) -> list[tuple[str, int]]:
    """Longest non-panoramic sequences in the area, as ``(sequence_id, image_count)``."""
    counts = Counter(im.sequence for im in images if not im.is_pano)
    return [(s, n) for s, n in counts.most_common() if n >= min_images][:max_sequences]


def route_name(sequence_id: str) -> str:
    return "mly" + "".join(ch for ch in sequence_id if ch.isalnum())[:10]


def order_images(images: Iterable[MlyImage]) -> list[MlyImage]:
    seen, out = set(), []
    for im in sorted(images, key=lambda m: (m.captured_at_ms, m.id)):
        if im.id not in seen:
            seen.add(im.id)
            out.append(im)
    return out


def auto_fps(images: Sequence[MlyImage], lo: float = 0.5, hi: float = 10.0) -> float:
    """Frame rate that makes video time match real capture time (median interval).

    Keeps apparent vehicle speed realistic, so the GPS drift filter (max_speed_kmh)
    and any speed-based reasoning still hold for the stitched video.
    """
    gaps = np.diff([im.captured_at_ms for im in images]) / 1000.0
    gaps = gaps[gaps > 0]
    if not len(gaps):
        return 2.0
    return round(float(np.clip(1.0 / np.median(gaps), lo, hi)), 2)


def iso_time(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()


def write_sequence_csvs(images: Sequence[MlyImage], frame_names: Sequence[str], out_dir: str | Path, fps: float) -> None:
    out_dir = Path(out_dir)
    with open(out_dir / "gps.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "timestamp", "lat", "lon", "mapillary_id"])
        for name, im in zip(frame_names, images):
            w.writerow([name, iso_time(im.captured_at_ms), f"{im.lat:.7f}", f"{im.lon:.7f}", im.id])
    with open(out_dir / "gps_video.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["elapsed_s", "lat", "lon"])
        for k, im in enumerate(images):
            w.writerow([f"{k / fps:.3f}", f"{im.lat:.7f}", f"{im.lon:.7f}"])
    with open(out_dir / "ATTRIBUTION.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "mapillary_id", "photographer", "license", "url"])
        for name, im in zip(frame_names, images):
            w.writerow([name, im.id, im.creator or "unknown", LICENSE, f"https://www.mapillary.com/app/?pKey={im.id}"])


def stitch_video(frame_paths: Sequence[str | Path], out_path: str | Path, fps: float = 5.0, width: int = 1280) -> dict:
    """Write frames to an MP4 at a fixed size (letterboxed if a frame's aspect differs)."""
    first = None
    for p in frame_paths:
        first = cv2.imread(str(p))
        if first is not None:
            break
    if first is None:
        raise ValueError("No readable frames to stitch")
    h0, w0 = first.shape[:2]
    W = min(width, w0) // 2 * 2
    H = round(h0 * W / w0) // 2 * 2
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    written = skipped = 0
    for p in frame_paths:
        img = cv2.imread(str(p))
        if img is None:
            skipped += 1
            continue
        h, w = img.shape[:2]
        s = min(W / w, H / h)
        resized = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((H, W, 3), np.uint8)
        y, x = (H - resized.shape[0]) // 2, (W - resized.shape[1]) // 2
        canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        writer.write(canvas)
        written += 1
    writer.release()
    return {"video": str(out_path), "frames": written, "unreadable": skipped, "fps": fps, "size": [W, H]}

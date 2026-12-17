"""Brazilian highway photos (Passos et al., MIT License) -> pothole test set (D40).

2,235 photos taken by a survey vehicle on Brazilian federal highways, each with separate
binary masks for potholes and cracks. Every connected pothole region becomes one D40 box.
The crack masks are not converted: they do not say which of D00 / D10 / D20 a crack is, and
RoadScan does not guess classes. Only use this set to test, never to train, so that it keeps
measuring transfer to an unseen country and camera.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from roadscan.classes import CODE_TO_ID
from roadscan.datasets.yolo import write_data_yaml
from roadscan.errors import MissingFileError


def mask_boxes(mask: np.ndarray, min_area_px: int = 100) -> np.ndarray:
    """Pixel boxes ``[x1, y1, x2, y2]`` of the connected regions with at least ``min_area_px`` pixels."""
    _, _, stats, _ = cv2.connectedComponentsWithStats((mask > 127).astype(np.uint8))
    keep = stats[1:][stats[1:, cv2.CC_STAT_AREA] >= min_area_px]
    return np.stack([keep[:, 0], keep[:, 1], keep[:, 0] + keep[:, 2], keep[:, 1] + keep[:, 3]], axis=1)


def convert(src: str | Path, out_dir: str | Path, limit: int | None = None, min_area_px: int = 100) -> dict:
    """``src`` is the dataset repository (or its ``Dataset`` folder). Writes images, labels,
    ``br_highways.yaml`` (split ``val``) and ``conversion_report.json``."""
    src, out = Path(src), Path(out_dir)
    root = src / "Dataset" if (src / "Dataset").is_dir() else src
    folders = sorted(d for d in root.iterdir() if d.is_dir()) if root.is_dir() else []
    photos = [d / f"{d.name}_RAW.jpg" for d in folders]
    photos = [p for p in photos if p.exists()][:limit]
    if not photos:
        raise MissingFileError(f"No *_RAW.jpg photos under {root}")
    for sub in ("images", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)
        (out / sub / "val").mkdir(parents=True)
    potholes, with_pothole, skipped = 0, 0, []
    for photo in photos:
        name = photo.parent.name
        mask = cv2.imread(str(photo.parent / f"{name}_POTHOLE.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            skipped.append(name)
            continue
        h, w = mask.shape
        boxes = mask_boxes(mask, min_area_px)
        lines = [f"{CODE_TO_ID['D40']} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                 for x1, y1, x2, y2 in boxes]
        shutil.copy(photo, out / "images" / "val" / f"{name}.jpg")
        (out / "labels" / "val" / f"{name}.txt").write_text("".join(f"{ln}\n" for ln in lines))
        potholes += len(lines)
        with_pothole += bool(lines)
    write_data_yaml(out / "br_highways.yaml", out, "images/val", "images/val")
    report = {"images": len(photos) - len(skipped), "images_with_potholes": with_pothole, "potholes": potholes,
              "min_area_px": min_area_px, "skipped_without_mask": skipped}
    (out / "conversion_report.json").write_text(json.dumps(report, indent=2))
    return report

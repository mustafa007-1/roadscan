"""Count potholes on simulated drives made from real labelled photos.

Each photo is turned into a short clip by zooming towards a vanishing point, as if the
car drove forward. Texture and damage are real, and every labelled pothole is one known
physical object, so the whole detect -> track -> confirm -> count chain can be scored
without a hand-counted video:

    python training/evaluate_simulated_drive.py --data data/processed/br_highways/br_highways.yaml \
        --out runs/eval/simulated_drive.json

It is a controlled comparison of settings, not a measure of accuracy on real video: there
is no motion blur, no change of viewpoint and no occlusion.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from roadscan.config import load_config
from roadscan.datasets.yolo import label_path_for, load_data_yaml, read_yolo_labels, split_images, yolo_to_xyxy
from roadscan.models.detector import YoloDetector
from roadscan.models.severity import SeverityEstimator
from roadscan.pipeline.detection_pipeline import FrameDetector
from roadscan.pipeline.preprocessing import Preprocessor
from roadscan.pipeline.tracking_pipeline import TrackingStage
from roadscan.utils.helpers import box_area, iou_matrix

POTHOLE = 3


def zoom_steps(width: int, height: int, frames: int, start: float = 0.8, end: float = 1.2) -> list[np.ndarray]:
    """Affine matrices that enlarge the photo from ``start`` to ``end`` around a point above it."""
    vx, vy = 0.55 * width, -0.15 * height
    return [np.float32([[s, 0, vx * (1 - s)], [0, s, vy * (1 - s)]]) for s in np.linspace(start, end, frames)]


def to_photo(box, m: np.ndarray) -> np.ndarray:
    """A box in a zoomed frame, back in the photo's own pixels."""
    return ((np.asarray(box, float).reshape(2, 2) - m[:, 2]) / m[0, 0]).ravel()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--weights")
    p.add_argument("--conf", type=float)
    p.add_argument("--device")
    p.add_argument("--tracker")
    p.add_argument("--enhance", action="store_true")
    p.add_argument("--every", type=int, default=1, help="use every Nth photo that has a large enough pothole")
    p.add_argument("--clips", type=int, help="stop after this many photos (default: all; small samples are noisy)")
    p.add_argument("--frames", type=int, default=14)
    p.add_argument("--min-box-px", type=int, default=600, help="ignore potholes with a smaller box area")
    p.add_argument("--iou", type=float, default=0.3, help="overlap for a counted defect to match a labelled pothole")
    p.add_argument("--out", type=Path, default=Path("runs/eval/simulated_drive.json"))
    a = p.parse_args()

    opts = {k: v for k, v in (("weights", a.weights), ("conf", a.conf), ("device", a.device), ("tracker", a.tracker)) if v is not None}
    cfg = load_config(overrides={"detector": opts, "preprocess": {"enhance_for_detection": a.enhance}})
    detector, pre = YoloDetector(cfg.detector), Preprocessor(cfg.preprocess)

    usable = []
    for path in split_images(load_data_yaml(a.data), a.split):
        labels = read_yolo_labels(label_path_for(path))
        labels = labels[labels[:, 0] == POTHOLE]
        if not len(labels):
            continue
        image = cv2.imread(str(path))
        boxes = yolo_to_xyxy(labels, image.shape[1], image.shape[0])
        boxes = boxes[[box_area(b) >= a.min_box_px for b in boxes]]
        if len(boxes):
            usable.append((path, boxes))
    usable = usable[:: a.every][: a.clips]
    if not usable:
        raise SystemExit("No photos with large enough labelled potholes.")

    potholes = found = counted = on_real = 0
    for n, (path, truth) in enumerate(usable, 1):
        photo = cv2.imread(str(path))
        h, w = photo.shape[:2]
        steps = zoom_steps(w, h, a.frames)
        detector.reset_tracker()
        stage, frames = TrackingStage(cfg, SeverityEstimator(cfg.severity, None)), FrameDetector(detector, pre, 0, False)
        for i, m in enumerate(steps):
            frame = cv2.warpAffine(photo, m, (w, h), borderMode=cv2.BORDER_REFLECT)
            stage.update(frames(frame, i, i / 10), frame)
        defects = [t for t in stage.tracker.confirmed if t.class_code == "D40"]
        hits = set()
        for t in defects:
            ious = iou_matrix(to_photo(t.best_xyxy, steps[t.best_frame])[None], truth)[0]
            if ious.max() >= a.iou:
                on_real += 1
                hits.add(int(ious.argmax()))
        potholes, found, counted = potholes + len(truth), found + len(hits), counted + len(defects)
        print(f"\r  clip {n}/{len(usable)}", end="", flush=True)
    result = {
        "weights": cfg.detector.weights, "conf": cfg.detector.conf, "tracker": cfg.detector.tracker, "enhance": a.enhance,
        "clips": len(usable), "frames_per_clip": a.frames, "labelled_potholes": potholes, "found": found,
        "counted": counted, "counted_on_a_labelled_pothole": on_real, "counted_twice": on_real - found,
        "recall": round(found / potholes, 3), "precision": round(on_real / counted, 3) if counted else None,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2))
    print("\n" + json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

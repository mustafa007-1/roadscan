"""Islamabad local dataset workflow.

1. Record 20-30 min of forward-facing dashcam video per route, with a GPS log.
2. :func:`extract_frames` samples ~300-500 frames in total (named ``<route>__<time>.jpg``).
3. Annotate the frames in CVAT or Roboflow with the classes D00, D10, D20, D40 and
   export in YOLO format.
4. :func:`split_by_route` keeps whole routes together (about 70% train / 30% test), so
   adjacent, near-identical frames never leak between fine-tuning and testing.
"""

from __future__ import annotations

import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2

from roadscan.datasets.yolo import write_data_yaml
from roadscan.utils.helpers import format_timestamp
from roadscan.utils.validation import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, require_file

ROUTE_SEP = "__"


def extract_frames(
    video_path: str | Path,
    out_dir: str | Path,
    route: str,
    every_s: float = 3.0,
    max_frames: int | None = None,
    min_sharpness: float = 40.0,
) -> list[dict]:
    """Save one frame every ``every_s`` seconds; skip blurred frames (variance of Laplacian).

    Returns a manifest (also written as CSV) with the frame time of each saved image,
    which is needed later to look up its GPS position.
    """
    video_path = require_file(video_path, "video", VIDEO_EXTENSIONS)
    if ROUTE_SEP in route:
        raise ValueError(f"route name must not contain '{ROUTE_SEP}'")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(every_s * fps)))
    manifest, index = [], 0
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            if index % step == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    sharp = cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
                    if sharp >= min_sharpness:
                        t = index / fps
                        name = f"{route}{ROUTE_SEP}{int(t * 1000):09d}.jpg"
                        cv2.imwrite(str(out / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        manifest.append({"image": name, "route": route, "frame": index, "time_s": round(t, 3),
                                         "time": format_timestamp(t), "sharpness": round(float(sharp), 1),
                                         "video": video_path.name})
                        if max_frames and len(manifest) >= max_frames:
                            break
            index += 1
    finally:
        cap.release()
    with open(out / f"{route}_manifest.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest[0].keys()) if manifest else ["image"])
        writer.writeheader()
        writer.writerows(manifest)
    return manifest


def route_of(image_name: str) -> str:
    stem = Path(image_name).stem
    if ROUTE_SEP not in stem:
        raise ValueError(f"Cannot read the route from '{image_name}'; expected '<route>{ROUTE_SEP}<time>.jpg'")
    return stem.split(ROUTE_SEP)[0]


def split_by_route(
    images_dir: str | Path,
    labels_dir: str | Path,
    out_dir: str | Path,
    test_routes: list[str] | None = None,
    test_frac: float = 0.3,
    seed: int = 42,
) -> dict:
    """Copy a CVAT/Roboflow YOLO export into ``train``/``test`` splits grouped by route."""
    images_dir, labels_dir, out = Path(images_dir), Path(labels_dir), Path(out_dir)
    by_route: dict[str, list[Path]] = defaultdict(list)
    for img in sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS):
        by_route[route_of(img.name)].append(img)
    routes = sorted(by_route)
    if len(routes) < 2:
        raise ValueError(f"Need at least 2 routes for a route-wise split, found {routes}")
    if test_routes:
        unknown = set(test_routes) - set(routes)
        if unknown:
            raise ValueError(f"Unknown test routes {sorted(unknown)}; available: {routes}")
        chosen = set(test_routes)
    else:
        # Greedily add shuffled routes until ~test_frac of the frames are in the test set.
        order = routes[:]
        random.Random(seed).shuffle(order)
        total, chosen, count = sum(len(v) for v in by_route.values()), set(), 0
        for r in order:
            if count >= test_frac * total or len(chosen) == len(routes) - 1:
                break
            chosen.add(r)
            count += len(by_route[r])
    # Fine-tuning needs its own validation data for checkpoint selection / early stopping.
    # Using the test routes for that would leak test data into model selection, so one
    # training route becomes the validation route when there are enough routes.
    train_routes = [r for r in routes if r not in chosen]
    val_route = None
    if len(train_routes) >= 2:
        val_route = sorted(train_routes, key=lambda r: len(by_route[r]))[0]
    summary: dict = {"train": {}, "val": {}, "test": {}}
    for route, imgs in by_route.items():
        split = "test" if route in chosen else ("val" if route == val_route else "train")
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in imgs:
            shutil.copy2(img, out / "images" / split / img.name)
            lbl = labels_dir / img.relative_to(images_dir).with_suffix(".txt")
            dst = out / "labels" / split / f"{img.stem}.txt"
            if lbl.exists():
                shutil.copy2(lbl, dst)
            else:
                dst.write_text("")  # frame annotated as "no damage"
        summary[split][route] = len(imgs)
    val_dir = "images/val" if val_route else "images/train"
    write_data_yaml(out / "local_finetune.yaml", out, "images/train", val_dir)
    write_data_yaml(out / "local_test.yaml", out, "images/test", "images/test", test="images/test")
    leaked = (set(summary["train"]) | set(summary["val"])) & set(summary["test"])
    if leaked:  # defensive: should be impossible by construction
        raise RuntimeError(f"Route leakage between fine-tuning and test data: {sorted(leaked)}")
    summary["note"] = (
        "Test routes are never used for training or checkpoint selection."
        + ("" if val_route else " Only one training route: fine-tuning validates on the training data.")
    )
    return summary

"""Detection on still photos: annotated images plus one CSV row per detection.

Photos have no time axis, so there is no tracking, no five-frame confirmation and no
once-only counting here: the same pothole in two photos gives two rows. Use
:class:`roadscan.pipeline.runner.VideoAnalyzer` for counting defects along a drive.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
import pandas as pd

from roadscan.classes import CLASS_CODES, Severity
from roadscan.config import RoadScanConfig
from roadscan.errors import CalibrationError, InvalidFormatError, MissingFileError
from roadscan.models.detector import Detection
from roadscan.models.severity import SeverityEstimator, relative_size
from roadscan.pipeline.calibration import Calibration
from roadscan.pipeline.detection_pipeline import Detector
from roadscan.pipeline.preprocessing import Preprocessor
from roadscan.utils.file_manager import safe_stem
from roadscan.utils.logging import get_logger
from roadscan.utils.validation import IMAGE_EXTENSIONS, require_file
from roadscan.visualization.annotations import draw_detection

log = get_logger(__name__)

DETECTION_COLUMNS = [
    "image", "detection", "damage_class", "damage_class_name", "confidence", "severity", "severity_reason",
    "relative_size_pct", "size_in_image", "box_x1", "box_y1", "box_x2", "box_y2",
]


@dataclass
class ImageResult:
    name: str
    annotated: np.ndarray
    rows: list[dict]


@dataclass
class ImageBatchResult:
    detections: pd.DataFrame
    summary: dict
    out_dir: Path
    warnings: list[str] = field(default_factory=list)


def find_images(source: str | Path) -> list[Path]:
    """One image file, or every image directly inside a folder."""
    p = Path(source)
    if not p.exists():
        raise MissingFileError(f"Image or folder not found: {p}")
    if p.is_file():
        return [require_file(p, "image", IMAGE_EXTENSIONS)]
    images = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise MissingFileError(f"No images in {p} (supported: {', '.join(sorted(IMAGE_EXTENSIONS))})")
    return images


def read_image(path: str | Path) -> np.ndarray | None:
    """``cv2.imread`` that also works for non-ASCII paths on Windows. None if unreadable."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


class ImageAnalyzer:
    """Runs a detector on single photos. The whole photo is searched (no horizon crop), because
    photos are often taken looking down at the road. Severity needs a calibration made for the
    same camera; without one it stays NOT MEASURED and only the size in the image is given."""

    def __init__(self, cfg: RoadScanConfig, detector: Detector, calibration: Calibration | None = None):
        self.cfg, self.detector, self.calibration = cfg, detector, calibration
        self.pre = Preprocessor(cfg.preprocess)

    def analyze(self, image: np.ndarray, name: str = "image") -> ImageResult:
        h, w = image.shape[:2]
        calibration, problem = None, None
        if self.calibration is not None:
            try:
                calibration = self.calibration.scaled_to(w, h)
            except CalibrationError as exc:
                problem = f"calibration not usable: {exc}"
        estimator = SeverityEstimator(self.cfg.severity, calibration)
        detections: list[Detection] = self.detector.detect(self.pre.detector_input(image), track=False)
        canvas, rows = image.copy(), []
        for i, det in enumerate(sorted(detections, key=lambda d: -d.confidence), 1):
            x1, y1 = max(0, int(det.xyxy[0])), max(0, int(det.xyxy[1]))
            crop = image[y1:int(np.ceil(det.xyxy[3])), x1:int(np.ceil(det.xyxy[2]))]
            sev = estimator.assess(det.class_code, det.xyxy, crop, (x1, y1))
            pct, size = relative_size(det.xyxy, w, h, self.cfg.severity.relative_size_pct)
            draw_detection(canvas, det, sev.severity, pct)
            rows.append({
                "image": name, "detection": i, "damage_class": det.class_code, "damage_class_name": det.class_name,
                "confidence": round(det.confidence, 3), "severity": sev.severity.value,
                "severity_reason": problem or sev.reason, "relative_size_pct": pct, "size_in_image": size,
                **{f"box_{k}": round(float(v), 1) for k, v in zip(("x1", "y1", "x2", "y2"), det.xyxy)},
            })
        return ImageResult(name, canvas, rows)

    def run(self, images: Iterable[str | Path], outputs_dir: str | Path | None = None, run_id: str | None = None,
            progress: Callable[[int, int], None] | None = None) -> ImageBatchResult:
        """Analyse image files and write ``outputs/images/<run>/`` (annotated photos, CSV, summary)."""
        paths = [Path(p) for p in images]
        run_id = run_id or f"images_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        out = Path(outputs_dir or self.cfg.output.outputs_dir) / "images" / run_id
        (out / "annotated").mkdir(parents=True, exist_ok=True)
        rows, unreadable, with_damage, used = [], [], 0, set()
        for i, path in enumerate(paths, 1):
            image = read_image(path)
            if image is None:
                unreadable.append(path.name)
                log.warning("Skipping unreadable image %s", path.name)
            else:
                result = self.analyze(image, path.name)
                rows += result.rows
                with_damage += bool(result.rows)
                stem = base = safe_stem(path.name)
                n = 2
                while stem in used:  # a.jpg and a.png, or names that only differ in stripped characters
                    stem, n = f"{base}_{n}", n + 1
                used.add(stem)
                cv2.imwrite(str(out / "annotated" / f"{stem}.jpg"), result.annotated)
            if progress is not None:
                progress(i, len(paths))
        if paths and len(unreadable) == len(paths):
            raise InvalidFormatError(f"None of the {len(paths)} image(s) could be read.")
        df = pd.DataFrame(rows, columns=DETECTION_COLUMNS)
        warnings = [f"{len(unreadable)} unreadable image(s) skipped: {', '.join(unreadable)}"] if unreadable else []
        summary = {
            "run_id": run_id, "created": datetime.now().isoformat(timespec="seconds"),
            "images": len(paths) - len(unreadable), "images_with_damage": with_damage, "detections": len(df),
            "class_distribution": {c: int((df["damage_class"] == c).sum()) for c in CLASS_CODES},
            "severity_distribution": {s.value: int((df["severity"] == s.value).sum())
                                      for s in (*Severity.graded(), Severity.UNMEASURED)},
            "note": "Detections per photo, not unique defects: photos are not tracked or de-duplicated.",
            "config": self.cfg.to_dict(), "warnings": warnings,
        }
        df.to_csv(out / "detections.csv", index=False, encoding="utf-8")
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        return ImageBatchResult(df, summary, out, warnings)

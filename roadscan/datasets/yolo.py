"""Reading, writing and validating YOLO-format datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from roadscan.classes import CLASS_CODES
from roadscan.utils.validation import IMAGE_EXTENSIONS, validate_yolo_row


def read_yolo_labels(path: str | Path) -> np.ndarray:
    """Return an (N, 5) float array ``[cls, cx, cy, w, h]``; empty if the file is missing/empty."""
    p = Path(path)
    if not p.exists():
        return np.zeros((0, 5))
    rows = [line.split() for line in p.read_text().splitlines() if line.strip()]
    if not rows:
        return np.zeros((0, 5))
    return np.array([[float(v) for v in r[:5]] for r in rows], dtype=float)


def yolo_to_xyxy(labels: np.ndarray, width: int, height: int) -> np.ndarray:
    """Normalised ``[cx, cy, w, h]`` -> pixel ``[x1, y1, x2, y2]``."""
    if len(labels) == 0:
        return np.zeros((0, 4))
    cx, cy, w, h = labels[:, 1] * width, labels[:, 2] * height, labels[:, 3] * width, labels[:, 4] * height
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


def write_data_yaml(path: str | Path, root: str | Path, train: str, val: str, test: str | None = None) -> Path:
    """Write an Ultralytics dataset YAML with the fixed RoadScan class order."""
    data = {
        "path": str(Path(root).resolve()),
        "train": train,
        "val": val,
        "names": {i: code for i, code in enumerate(CLASS_CODES)},
    }
    if test:
        data["test"] = test
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def load_data_yaml(path: str | Path) -> dict:
    data = yaml.safe_load(Path(path).read_text())
    names = data.get("names")
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}
    if names is None or [names[i] for i in sorted(names)] != list(CLASS_CODES):
        raise ValueError(
            f"{path}: class names must be exactly {list(CLASS_CODES)} in this order "
            f"(found {names}). RoadScan never remaps classes silently."
        )
    data["names"] = names
    root = Path(data.get("path", Path(path).parent))
    if not root.is_absolute():
        root = (Path(path).parent / root).resolve()
    data["root"] = root
    return data


def split_images(data: dict, split: str) -> list[Path]:
    """Image paths of a split (``train``/``val``/``test``) from a loaded data YAML."""
    entry = data.get(split)
    if entry is None:
        raise KeyError(f"split '{split}' is not defined in the data YAML")
    entries = entry if isinstance(entry, list) else [entry]
    images: list[Path] = []
    for e in entries:
        p = Path(e)
        p = p if p.is_absolute() else data["root"] / p
        if p.is_dir():
            images += sorted(q for q in p.rglob("*") if q.suffix.lower() in IMAGE_EXTENSIONS)
        elif p.suffix == ".txt" and p.exists():
            images += [Path(line.strip()) for line in p.read_text().splitlines() if line.strip()]
    return images


def label_path_for(image_path: Path) -> Path:
    """Ultralytics convention: ``.../images/x.jpg`` -> ``.../labels/x.txt``."""
    parts = list(image_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


@dataclass
class YoloValidationReport:
    images: int = 0
    labels: int = 0
    boxes: int = 0
    missing_labels: list[str] = field(default_factory=list)
    invalid_rows: list[str] = field(default_factory=list)
    orphan_labels: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.invalid_rows


def validate_yolo_dir(images_dir: str | Path, labels_dir: str | Path, num_classes: int = len(CLASS_CODES)) -> YoloValidationReport:
    """Check a YOLO images/labels pair of folders (used for the local Islamabad exports)."""
    images_dir, labels_dir = Path(images_dir), Path(labels_dir)
    report = YoloValidationReport()
    stems = set()
    for img in sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS):
        report.images += 1
        stems.add(img.stem)
        lbl = labels_dir / img.relative_to(images_dir).with_suffix(".txt")
        if not lbl.exists():
            report.missing_labels.append(str(img))
            continue
        report.labels += 1
        for n, line in enumerate(lbl.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                values = [float(v) for v in line.split()]
            except ValueError:
                report.invalid_rows.append(f"{lbl}:{n}: non-numeric values")
                continue
            problems = validate_yolo_row(values, num_classes)
            if problems:
                report.invalid_rows.append(f"{lbl}:{n}: {'; '.join(problems)}")
            else:
                report.boxes += 1
    for lbl in labels_dir.rglob("*.txt"):
        if lbl.stem not in stems and lbl.name != "classes.txt":
            report.orphan_labels.append(str(lbl))
    return report

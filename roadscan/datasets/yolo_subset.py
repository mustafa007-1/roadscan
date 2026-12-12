"""Take one class out of a third-party YOLO dataset and map it to a RoadScan class.

Used for the Pakistan road-anomaly dataset (Zenodo 13832363, CC BY 4.0), whose
classes include potholes plus non-road events (accidents, fire, fighting,
snatching). Only images whose label file contains the chosen class are kept;
other classes' boxes in those images are dropped. The result is a test set
(``images/val``), never training data, so it measures how the RDD2022 model
transfers to Pakistani roads.

Class names come from the dataset's own ``data.yaml``, ``classes.txt`` or
``obj.names``. If none is found, the conversion stops and lists the class ids
it saw, so the right id can be passed explicitly - it never guesses.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from roadscan.classes import CLASS_CODES
from roadscan.datasets.yolo import IMAGE_EXTENSIONS, write_data_yaml

SKIP_TXT = {"classes.txt", "readme.txt", "train.txt", "valid.txt", "val.txt", "test.txt", "notes.txt"}


def read_class_names(root: str | Path) -> dict[int, str]:
    """Class id -> name from data.yaml / classes.txt / obj.names anywhere under ``root``."""
    root = Path(root)
    for y in sorted(root.rglob("*.yaml")):
        try:
            data = yaml.safe_load(y.read_text(errors="replace")) or {}
        except yaml.YAMLError:
            continue
        names = data.get("names") if isinstance(data, dict) else None
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        if isinstance(names, list):
            return dict(enumerate(map(str, names)))
    for pattern in ("classes.txt", "obj.names", "*.names"):
        for f in sorted(root.rglob(pattern)):
            lines = [ln.strip() for ln in f.read_text(errors="replace").splitlines() if ln.strip()]
            if lines:
                return dict(enumerate(lines))
    return {}


def _labels_by_stem(root: Path) -> dict[str, Path]:
    return {p.stem: p for p in root.rglob("*.txt") if p.name.lower() not in SKIP_TXT}


def extract_class(
    src_root: str | Path,
    out_dir: str | Path,
    class_name: str = "pothole",
    class_id: int | None = None,
    target: str = "D40",
) -> dict:
    """Write ``out_dir/images/val`` + ``labels/val`` with only ``class_name`` boxes, relabelled as ``target``."""
    src_root, out_dir = Path(src_root), Path(out_dir)
    if target not in CLASS_CODES:
        raise ValueError(f"target must be one of {CLASS_CODES}")
    names = read_class_names(src_root)
    labels = _labels_by_stem(src_root)
    if not labels:
        raise FileNotFoundError(f"No YOLO label files under {src_root}")

    if class_id is None:
        matches = [i for i, n in names.items() if class_name.lower() in n.lower()]
        if len(matches) != 1:
            seen = Counter()
            for lab in labels.values():
                for line in lab.read_text(errors="replace").splitlines():
                    if line.split():
                        seen[line.split()[0]] += 1
            raise ValueError(
                f"Could not identify a single '{class_name}' class from names {names or '(none found)'}; "
                f"class ids in the labels: {dict(seen)}. Pass --class-id explicitly."
            )
        class_id = matches[0]

    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "images" / "val").mkdir(parents=True)
    (out_dir / "labels" / "val").mkdir(parents=True)
    tgt = CLASS_CODES.index(target)
    kept = boxes = invalid = 0
    used: set[str] = set()
    images = sorted(p for p in src_root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    for img in images:
        lab = labels.get(img.stem)
        if lab is None:
            continue
        rows = []
        for line in lab.read_text(errors="replace").splitlines():
            parts = line.split()
            if len(parts) < 5 or parts[0] != str(class_id):
                continue
            try:
                x, y, w, h = (float(v) for v in parts[1:5])
            except ValueError:
                invalid += 1
                continue
            x1, y1, x2, y2 = (np.clip(v, 0, 1) for v in (x - w / 2, y - h / 2, x + w / 2, y + h / 2))
            if x2 - x1 < 1e-3 or y2 - y1 < 1e-3 or not all(0 <= v <= 1.5 for v in (x, y, w, h)):
                invalid += 1
                continue
            rows.append(f"{tgt} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
        if not rows:
            continue
        name = img.stem
        while name in used:
            name += "_dup"
        used.add(name)
        shutil.copy2(img, out_dir / "images" / "val" / f"{name}{img.suffix.lower()}")
        (out_dir / "labels" / "val" / f"{name}.txt").write_text("\n".join(rows) + "\n")
        kept += 1
        boxes += len(rows)

    if not kept:
        raise ValueError(f"No image contains class id {class_id} ({names.get(class_id, '?')})")
    write_data_yaml(out_dir / "subset.yaml", out_dir, "images/val", "images/val")
    report = {
        "source_class": {"id": class_id, "name": names.get(class_id)},
        "mapped_to": target,
        "all_classes": names,
        "images": kept,
        "boxes": boxes,
        "invalid_boxes_skipped": invalid,
        "note": "Test set only (images/val). Images contain only the chosen class's boxes.",
    }
    (out_dir / "conversion_report.json").write_text(json.dumps(report, indent=2))
    return report

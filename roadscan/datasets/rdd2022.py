"""RDD2022 inspection, conversion to YOLO, validation report, statistics and samples.

Expected layout after unzipping the official release (one folder per country)::

    RDD2022/
      Japan/train/images/*.jpg
      Japan/train/annotations/xmls/*.xml
      Japan/test/images/*.jpg          # no public labels -> never used for training/eval
      India/... Czech/... Norway/... United_States/... China_MotorBike/... China_Drone/...

:func:`inspect_rdd2022` checks the real layout before anything is converted.
Only the four RoadScan classes (D00, D10, D20, D40) are kept; every other label
(D43, D44, D50, Repair, ...) is counted in the report and skipped. About 15% of
each country's *training* images are held out for validation, because the
official test split has no public ground truth.
"""

from __future__ import annotations

import json
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from roadscan.classes import CLASS_CODES, CLASS_NAMES
from roadscan.datasets.voc import parse_voc, voc_to_yolo
from roadscan.datasets.yolo import write_data_yaml
from roadscan.utils.logging import get_logger
from roadscan.utils.validation import IMAGE_EXTENSIONS

log = get_logger(__name__)


@dataclass(frozen=True)
class RddItem:
    image: Path | None
    xml: Path
    country: str


def _country_of(path: Path, root: Path) -> str:
    rel = path.relative_to(root).parts
    if "train" in rel:
        idx = rel.index("train")
        if idx > 0:
            return rel[idx - 1].replace("RDD2022_", "")
    return rel[0].replace("RDD2022_", "") if rel else "unknown"


def _find_image(xml_path: Path) -> Path | None:
    stem = xml_path.stem
    candidates = []
    # .../train/annotations/xmls/x.xml -> .../train/images/x.jpg
    if xml_path.parent.name == "xmls" and xml_path.parent.parent.name == "annotations":
        candidates.append(xml_path.parent.parent.parent / "images")
    candidates += [xml_path.parent.parent / "images", xml_path.parent]
    for folder in candidates:
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
            p = folder / f"{stem}{ext}"
            if p.exists():
                return p
    return None


def inspect_rdd2022(root: str | Path) -> dict:
    """Describe the dataset on disk before converting: countries, counts, zips, test split."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(
            f"RDD2022 folder not found: {root}. Download it first (see README 'Dataset acquisition')."
        )
    report: dict = {"root": str(root.resolve()), "countries": {}, "zip_files": [], "warnings": []}
    report["zip_files"] = [str(p.relative_to(root)) for p in root.rglob("*.zip")]
    xmls = sorted(root.rglob("*.xml"))
    by_country: dict[str, dict] = defaultdict(lambda: {"train_xml": 0, "train_images": 0, "test_images": 0})
    for x in xmls:
        if "train" in x.relative_to(root).parts:
            by_country[_country_of(x, root)]["train_xml"] += 1
    for img in root.rglob("*"):
        if img.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        parts = img.relative_to(root).parts
        if "train" in parts:
            by_country[_country_of(img, root)]["train_images"] += 1
        elif "test" in parts:
            idx = parts.index("test")
            country = parts[idx - 1].replace("RDD2022_", "") if idx > 0 else "unknown"
            by_country[country]["test_images"] += 1
    report["countries"] = dict(sorted(by_country.items()))
    invalid = [z for z in report["zip_files"] if not _is_valid_zip(root / z)]
    if invalid:
        report["warnings"].append(
            f"Invalid zip file(s) {invalid[:5]}: the download saved an error page, not the archive. "
            "Delete them and use training/download_rdd2022.py (FigShare).")
    if report["zip_files"] and not xmls and len(invalid) < len(report["zip_files"]):
        report["warnings"].append("Only .zip files found - unzip each country archive first.")
    if not xmls:
        report["warnings"].append("No Pascal VOC .xml annotations found under */train/.")
    for c, v in report["countries"].items():
        if v["train_xml"] and v["train_images"] and v["train_xml"] != v["train_images"]:
            report["warnings"].append(
                f"{c}: {v['train_images']} train images but {v['train_xml']} XML files"
            )
    report["note"] = "Test images have no public labels; they are not used for training or evaluation."
    return report


def discover_items(root: str | Path, countries: Iterable[str] | None = None) -> list[RddItem]:
    root = Path(root)
    wanted = {c.lower() for c in countries} if countries else None
    items = []
    for xml in sorted(root.rglob("*.xml")):
        if "train" not in xml.relative_to(root).parts:
            continue
        country = _country_of(xml, root)
        if wanted and country.lower() not in wanted:
            continue
        items.append(RddItem(image=_find_image(xml), xml=xml, country=country))
    return items


def _is_valid_zip(path: Path) -> bool:
    import zipfile

    try:
        return zipfile.is_zipfile(path)
    except OSError:
        return False


def stratified_split(items: list[RddItem], val_frac: float, seed: int) -> dict[str, list[RddItem]]:
    """Hold out ``val_frac`` of every country's images (deterministic for a given seed)."""
    rng = random.Random(seed)
    by_country: dict[str, list[RddItem]] = defaultdict(list)
    for it in items:
        by_country[it.country].append(it)
    split: dict[str, list[RddItem]] = {"train": [], "val": []}
    for country in sorted(by_country):
        group = sorted(by_country[country], key=lambda i: i.xml.name)
        rng.shuffle(group)
        n_val = int(round(len(group) * val_frac))
        split["val"] += group[:n_val]
        split["train"] += group[n_val:]
    return split


@dataclass
class _ItemResult:
    split: str
    country: str
    name: str
    written: bool = False
    boxes: list[tuple[int, float, float]] = field(default_factory=list)  # (cls, w_norm, h_norm)
    skipped_classes: dict[str, int] = field(default_factory=dict)
    clipped: int = 0
    errors: list[str] = field(default_factory=list)
    background: bool = False


def _process_item(item: RddItem, split: str, out: Path, resize_max: int | None, keep_background: bool) -> _ItemResult:
    name = f"{item.country}_{item.xml.stem}"
    res = _ItemResult(split=split, country=item.country, name=name)
    if item.image is None:
        res.errors.append(f"missing image for {item.xml}")
        return res
    img = cv2.imread(str(item.image))
    if img is None:
        res.errors.append(f"corrupted or unreadable image {item.image}")
        return res
    h, w = img.shape[:2]
    ann = parse_voc(item.xml)
    res.errors += [f"{item.xml.name}: {e}" for e in ann.errors]
    if ann.width and ann.height and (ann.width, ann.height) != (w, h):
        res.errors.append(f"{item.xml.name}: XML size {ann.width}x{ann.height} != image {w}x{h} (image size used)")
    conv = voc_to_yolo(ann, image_size=(w, h))
    res.skipped_classes = conv.skipped_classes
    res.clipped = conv.clipped
    res.errors += [f"{item.xml.name}: {e}" for e in conv.invalid]
    if not conv.boxes:
        res.background = True
        if not keep_background:
            return res
    img_dir, lbl_dir = out / "images" / split, out / "labels" / split
    dst_img = img_dir / f"{name}.jpg"
    scale = 1.0
    if resize_max and max(h, w) > resize_max:
        scale = resize_max / max(h, w)
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst_img), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    elif item.image.suffix.lower() in (".jpg", ".jpeg"):
        shutil.copy2(item.image, dst_img)
    else:
        cv2.imwrite(str(dst_img), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    # YOLO coordinates are normalised, so resizing does not change the label values.
    (lbl_dir / f"{name}.txt").write_text("\n".join(b.to_line() for b in conv.boxes) + ("\n" if conv.boxes else ""))
    res.boxes = [(b.class_id, b.w, b.h) for b in conv.boxes]
    res.written = True
    return res


def convert_rdd2022(
    root: str | Path,
    out_dir: str | Path,
    val_frac: float = 0.15,
    seed: int = 42,
    resize_max: int | None = 640,
    countries: Iterable[str] | None = None,
    subset_frac: float | None = None,
    keep_background: bool = True,
    workers: int = 4,
) -> dict:
    """Convert RDD2022 to a YOLO dataset and return the full report (also saved as JSON)."""
    root, out = Path(root), Path(out_dir)
    items = discover_items(root, countries)
    if not items:
        zips = sorted(root.rglob("*.zip")) if root.is_dir() else []
        bad = [z for z in zips if not _is_valid_zip(z)]
        hint = (f" Found {len(bad)} invalid .zip file(s) (e.g. {bad[0].name}): the download returned an error "
                "page instead of the archive. Delete them and download with training/download_rdd2022.py."
                if bad else f" Found {len(zips)} .zip file(s) that are not extracted yet - unzip them first."
                if zips else " The folder is empty or missing - download the dataset with training/download_rdd2022.py.")
        raise FileNotFoundError(f"No RDD2022 training annotations (*/train/annotations/xmls/*.xml) found under {root}.{hint}")
    if subset_frac:
        rng = random.Random(seed)
        items = sorted(items, key=lambda i: str(i.xml))
        rng.shuffle(items)
        items = items[: max(1, int(len(items) * subset_frac))]
    splits = stratified_split(items, val_frac, seed)
    for split in splits:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    jobs = [(it, split) for split, group in splits.items() for it in group]
    log.info("Converting %d annotated images (%s) -> %s", len(jobs), ", ".join(f"{k}={len(v)}" for k, v in splits.items()), out)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(lambda job: _process_item(job[0], job[1], out, resize_max, keep_background), jobs))

    report = build_report(results, val_frac, seed, resize_max, root)
    write_data_yaml(out / "rdd2022.yaml", out, "images/train", "images/val")
    (out / "dataset_report.json").write_text(json.dumps(report, indent=2))
    (out / "dataset_report.md").write_text(report_markdown(report))
    return report


def build_report(results: list[_ItemResult], val_frac: float, seed: int, resize_max: int | None, root: Path) -> dict:
    instances: dict[str, Counter] = {"train": Counter(), "val": Counter()}
    images: dict[str, Counter] = defaultdict(Counter)
    skipped: Counter = Counter()
    rel_areas: dict[str, list[float]] = defaultdict(list)
    errors: list[str] = []
    clipped = 0
    for r in results:
        errors += r.errors
        clipped += r.clipped
        skipped.update(r.skipped_classes)
        if not r.written:
            images[r.split]["not_written"] += 1
            continue
        images[r.split]["images"] += 1
        images[r.split]["background_images" if r.background else "labelled_images"] += 1
        images[f"{r.split}:{r.country}"]["images"] += 1
        for cls, w, h in r.boxes:
            instances[r.split][CLASS_CODES[cls]] += 1
            rel_areas[CLASS_CODES[cls]].append(w * h)
    area_stats = {
        code: {
            "count": len(v),
            "median_rel_area": float(np.median(v)),
            "p10_rel_area": float(np.percentile(v, 10)),
            "p90_rel_area": float(np.percentile(v, 90)),
        }
        for code, v in rel_areas.items() if v
    }
    return {
        "source": str(root.resolve()),
        "val_frac": val_frac,
        "seed": seed,
        "resize_max": resize_max,
        "classes": {code: CLASS_NAMES[code] for code in CLASS_CODES},
        "images": {k: dict(v) for k, v in sorted(images.items())},
        "instances": {split: {c: instances[split].get(c, 0) for c in CLASS_CODES} for split in instances},
        "skipped_labels": dict(skipped.most_common()),
        "clipped_boxes": clipped,
        "box_relative_area": area_stats,
        "num_errors": len(errors),
        "errors": errors[:500],
        "errors_truncated": len(errors) > 500,
    }


def report_markdown(report: dict) -> str:
    lines = ["# RDD2022 -> YOLO conversion report", ""]
    lines += [f"- Source: `{report['source']}`", f"- Validation fraction: {report['val_frac']} (seed {report['seed']})",
              f"- Resized to max side: {report['resize_max']}", ""]
    lines += ["## Instances per class", "", "| Class | Name | Train | Val |", "|---|---|---:|---:|"]
    for code in CLASS_CODES:
        lines.append(f"| {code} | {CLASS_NAMES[code]} | {report['instances'].get('train', {}).get(code, 0)} | "
                     f"{report['instances'].get('val', {}).get(code, 0)} |")
    lines += ["", "## Images", "", "| Split / country | Images | Labelled | Background |", "|---|---:|---:|---:|"]
    for key, v in report["images"].items():
        lines.append(f"| {key} | {v.get('images', 0)} | {v.get('labelled_images', '')} | {v.get('background_images', '')} |")
    lines += ["", "## Skipped labels (not one of the four RoadScan classes)", ""]
    lines += [f"- {k}: {v}" for k, v in report["skipped_labels"].items()] or ["- none"]
    lines += ["", f"## Problems found: {report['num_errors']} (clipped boxes: {report['clipped_boxes']})", ""]
    lines += [f"- {e}" for e in report["errors"][:50]]
    if report["num_errors"] > 50:
        lines.append(f"- ... {report['num_errors'] - 50} more in dataset_report.json")
    return "\n".join(lines) + "\n"


def draw_samples(dataset_dir: str | Path, out_path: str | Path, n: int = 12, split: str = "train", seed: int = 0) -> Path | None:
    """Save a grid of labelled sample images so the conversion can be checked by eye."""
    from roadscan.datasets.yolo import read_yolo_labels, yolo_to_xyxy
    from roadscan.visualization.annotations import CLASS_BGR

    dataset_dir = Path(dataset_dir)
    labels = sorted((dataset_dir / "labels" / split).glob("*.txt"))
    labels = [p for p in labels if p.stat().st_size > 0]
    if not labels:
        return None
    random.Random(seed).shuffle(labels)
    tiles = []
    for lbl in labels[:n]:
        img = cv2.imread(str(dataset_dir / "images" / split / f"{lbl.stem}.jpg"))
        if img is None:
            continue
        h, w = img.shape[:2]
        rows = read_yolo_labels(lbl)
        for (cls, *_), box in zip(rows, yolo_to_xyxy(rows, w, h)):
            x1, y1, x2, y2 = (int(v) for v in box)
            color = CLASS_BGR[CLASS_CODES[int(cls)]]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, CLASS_CODES[int(cls)], (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.putText(img, lbl.stem[:40], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        tiles.append(cv2.resize(img, (400, 300)))
    if not tiles:
        return None
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    return out_path

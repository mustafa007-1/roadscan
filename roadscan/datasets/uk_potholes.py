"""UK water-filled / dry potholes dataset (Mendeley Data tp95cdvgm8, CC BY 4.0).

713 phone photos from Kent, UK, with one class ("Pothole") in YOLO TXT format.
They are mapped to RoadScan's D40 (pothole). Every label must use a single class
id; anything else stops the conversion instead of being guessed.

Because these images only label potholes, cracks visible in them are unlabelled.
Fine-tuning on them alone would teach the model that cracks are background, so
:func:`write_mixed_yaml` mixes them with a replay sample of RDD2022 training images.

Attribution: "An annotated water-filled, and dry potholes dataset for deep
learning applications", Data in Brief (2023); dataset doi:10.17632/tp95cdvgm8.1,
CC BY 4.0. Cite the authors as listed on the dataset page.
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import numpy as np
import yaml

from roadscan.classes import CLASS_CODES
from roadscan.datasets.yolo import IMAGE_EXTENSIONS, write_data_yaml

D40_ID = CLASS_CODES.index("D40")
SOURCE = "UK potholes (Mendeley Data tp95cdvgm8, CC BY 4.0)"


def _find_label(image: Path, labels_by_stem: dict[str, Path]) -> Path | None:
    return labels_by_stem.get(image.stem)


def _read_raw_labels(path: Path) -> np.ndarray:
    rows = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path.name}:{line_no}: expected 5 values, found {len(parts)}")
        rows.append([float(v) for v in parts])
    return np.asarray(rows, dtype=float).reshape(-1, 5)


def _clip_boxes(arr: np.ndarray, min_size: float = 1e-3) -> tuple[np.ndarray, int, int]:
    """Clip YOLO boxes that extend slightly past the image edge; drop boxes left with no area."""
    cls, x, y, w, h = arr.T
    x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
    outside = (x1 < 0) | (y1 < 0) | (x2 > 1) | (y2 > 1)
    x1, y1, x2, y2 = (np.clip(v, 0.0, 1.0) for v in (x1, y1, x2, y2))
    keep = ((x2 - x1) >= min_size) & ((y2 - y1) >= min_size)
    out = np.stack([cls, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)[keep]
    return out, int((outside & keep).sum()), int((~keep).sum())


def convert_uk_potholes(
    src_root: str | Path, out_dir: str | Path, val_frac: float = 0.2, seed: int = 42, max_bad_frac: float = 0.05
) -> dict:
    """Convert the extracted Potholes.zip into ``out_dir/{images,labels}/{train,val}`` with class D40.

    Label files that are not valid normalised YOLO (e.g. pixel coordinates) are excluded
    together with their image and listed in the report - never repaired by guessing.
    If more than ``max_bad_frac`` of the files are invalid, the conversion stops.
    """
    src_root, out_dir = Path(src_root), Path(out_dir)
    images = sorted(p for p in src_root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith("."))
    labels_by_stem = {
        p.stem: p for p in src_root.rglob("*.txt") if p.name.lower() not in {"classes.txt", "readme.txt", "train.txt", "valid.txt", "val.txt"}
    }
    if not images:
        raise FileNotFoundError(f"No images found under {src_root}")

    pairs, missing, class_ids = [], [], set()
    clipped = dropped = 0
    bad: list[dict] = []
    for img in images:
        lab = _find_label(img, labels_by_stem)
        if lab is None:
            missing.append(img.name)
            continue
        try:
            arr = _read_raw_labels(lab)
        except ValueError as exc:
            bad.append({"file": lab.name, "problem": str(exc), "first_line": lab.read_text().splitlines()[:1]})
            continue
        if len(arr):
            if (arr[:, 1:] < -0.5).any() or (arr[:, 1:] > 1.5).any():
                bad.append({"file": lab.name, "problem": "coordinates far outside 0-1 (not normalised YOLO)",
                            "first_line": lab.read_text().splitlines()[:1]})
                continue
            class_ids.update(int(c) for c in arr[:, 0])
            arr, n_clip, n_drop = _clip_boxes(arr)
            clipped += n_clip
            dropped += n_drop
        pairs.append((img, arr))
    if len(bad) > max_bad_frac * len(images):
        raise ValueError(f"{len(bad)} of {len(images)} label files are invalid - the format is not what was expected: {bad[:5]}")
    if len(class_ids) > 1:
        raise ValueError(f"Expected a single pothole class, found class ids {sorted(class_ids)} - check the dataset ReadMe")

    rng = random.Random(seed)
    order = list(range(len(pairs)))
    rng.shuffle(order)
    n_val = max(1, round(len(pairs) * val_frac))
    val_idx = set(order[:n_val])

    if out_dir.exists():
        shutil.rmtree(out_dir)
    counts = {"train": {"images": 0, "potholes": 0}, "val": {"images": 0, "potholes": 0}}
    used_names: set[str] = set()
    for i, (img, arr) in enumerate(pairs):
        split = "val" if i in val_idx else "train"
        name = img.stem
        while name in used_names:  # same file name in two sub-folders
            name += "_dup"
        used_names.add(name)
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, out_dir / "images" / split / f"{name}{img.suffix.lower()}")
        lines = [f"{D40_ID} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for _, x, y, w, h in arr]
        (out_dir / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        counts[split]["images"] += 1
        counts[split]["potholes"] += len(arr)

    write_data_yaml(out_dir / "uk_potholes.yaml", out_dir, "images/train", "images/val")
    report = {
        "source": SOURCE,
        "mapped_to": "D40",
        "original_class_ids": sorted(class_ids),
        "images_without_label_file": len(missing),
        "invalid_label_files_excluded": bad,
        "boxes_clipped_to_image": clipped,
        "boxes_dropped_degenerate": dropped,
        "split_seed": seed,
        "val_frac": val_frac,
        "splits": counts,
        "note": "Random image-level split; several photos may show the same pothole, so UK val scores can be optimistic.",
    }
    (out_dir / "conversion_report.json").write_text(json.dumps(report, indent=2))
    return report


def write_mixed_yaml(
    rdd_yaml: str | Path, uk_dir: str | Path, out_yaml: str | Path, replay: int = 4000, seed: int = 0, uk_repeat: int = 1
) -> dict:
    """Training YAML = UK train (optionally repeated) + a random sample of RDD2022 train.

    Validation = RDD val + UK val. ``uk_repeat`` > 1 adds copies of the UK training
    images (``images/train_rep2`` ...) so the small UK set is not swamped by the replay.
    """
    rdd = yaml.safe_load(Path(rdd_yaml).read_text())
    rdd_root = Path(rdd["path"])
    uk_dir = Path(uk_dir).resolve()
    rdd_train = sorted(p for p in (rdd_root / rdd["train"]).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not rdd_train:
        raise FileNotFoundError(f"No RDD2022 training images under {rdd_root / rdd['train']}")
    sample = random.Random(seed).sample(rdd_train, min(replay, len(rdd_train)))
    out_yaml = Path(out_yaml)
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    replay_txt = out_yaml.with_name(out_yaml.stem + "_rdd_replay.txt")
    replay_txt.write_text("\n".join(str(p.resolve()) for p in sorted(sample)) + "\n")
    uk_train_dirs = [str(uk_dir / "images" / "train")]
    for k in range(2, max(1, uk_repeat) + 1):
        for kind in ("images", "labels"):
            dst = uk_dir / kind / f"train_rep{k}"
            if dst.exists():
                shutil.rmtree(dst)
            dst.mkdir(parents=True)
            for f in (uk_dir / kind / "train").iterdir():
                shutil.copy2(f, dst / f"{f.stem}_rep{k}{f.suffix}")
        uk_train_dirs.append(str(uk_dir / "images" / f"train_rep{k}"))
    data = {
        "path": str(uk_dir),
        "train": [str(replay_txt.resolve()), *uk_train_dirs],
        "val": [str((rdd_root / rdd["val"]).resolve()), str(uk_dir / "images" / "val")],
        "names": {i: c for i, c in enumerate(CLASS_CODES)},
    }
    out_yaml.write_text(yaml.safe_dump(data, sort_keys=False))
    n_uk = len([p for p in (uk_dir / "images" / "train").iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS])
    return {"yaml": str(out_yaml), "rdd_replay_images": len(sample), "uk_train_images": n_uk,
            "uk_repeat": max(1, uk_repeat), "uk_train_images_after_repeat": n_uk * max(1, uk_repeat)}

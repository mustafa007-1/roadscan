"""Convert a single folder of Pascal VOC XML files to YOLO label files.

Useful for annotations exported from CVAT/LabelImg in VOC format (the RDD2022
pipeline in prepare_dataset.py uses the same converter).

    python training/convert_annotations.py --xml-dir path/to/xmls --images path/to/images --out path/to/labels
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2

from roadscan.datasets.voc import parse_voc, voc_to_yolo


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--xml-dir", required=True)
    p.add_argument("--images", help="image folder (used for the true image size); optional")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    skipped, problems, written, boxes = Counter(), [], 0, 0
    for xml in sorted(Path(args.xml_dir).glob("*.xml")):
        ann = parse_voc(xml)
        size = None
        if args.images:
            for ext in (".jpg", ".jpeg", ".png"):
                img_path = Path(args.images) / f"{xml.stem}{ext}"
                if img_path.exists():
                    img = cv2.imread(str(img_path))
                    if img is None:
                        problems.append(f"{img_path}: unreadable image")
                    else:
                        size = (img.shape[1], img.shape[0])
                    break
        conv = voc_to_yolo(ann, image_size=size)
        problems += [f"{xml.name}: {e}" for e in ann.errors + conv.invalid]
        skipped.update(conv.skipped_classes)
        (out / f"{xml.stem}.txt").write_text("\n".join(b.to_line() for b in conv.boxes) + ("\n" if conv.boxes else ""))
        written += 1
        boxes += len(conv.boxes)
    print(json.dumps({"label_files": written, "boxes": boxes, "skipped_classes": dict(skipped),
                      "problems": problems[:100], "num_problems": len(problems)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

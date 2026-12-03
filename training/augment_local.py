"""Offline Albumentations augmentation of the *training* split of the local set.

Imitates local conditions the small Islamabad set may lack: harsh sun/shade,
cast shadows, rain, motion blur, sensor noise. Only the fine-tuning ``train``
split is augmented - never ``val`` or ``test``. (Ultralytics also applies its own
online augmentation - mosaic, HSV, flips - during training.)

    python training/augment_local.py --data-dir data/local_islamabad/yolo --copies 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2

from roadscan.datasets.yolo import read_yolo_labels


def build_pipeline():
    import albumentations as A

    return A.Compose(
        [
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
            A.RandomShadow(shadow_roi=(0, 0.4, 1, 1), p=0.4),
            A.OneOf([A.RandomRain(p=1.0), A.RandomFog(p=1.0)], p=0.2),
            A.OneOf([A.MotionBlur(blur_limit=7, p=1.0), A.GaussianBlur(blur_limit=(3, 5), p=1.0)], p=0.3),
            A.GaussNoise(std_range=(0.02, 0.06), p=0.3),
            A.HorizontalFlip(p=0.5),
        ],
        bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], min_visibility=0.4),
        seed=42,
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="folder with images/train and labels/train")
    p.add_argument("--copies", type=int, default=2, help="augmented copies per training image")
    args = p.parse_args()
    root = Path(args.data_dir)
    img_dir, lbl_dir = root / "images" / "train", root / "labels" / "train"
    if not img_dir.is_dir():
        raise SystemExit(f"{img_dir} not found - run prepare_local.py split first")
    pipeline = build_pipeline()
    sources = sorted(p for p in img_dir.glob("*.jpg") if "_aug" not in p.stem)
    written = 0
    for img_path in sources:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"skip unreadable {img_path}")
            continue
        labels = read_yolo_labels(lbl_dir / f"{img_path.stem}.txt")
        bboxes = [tuple(min(max(v, 0.0), 1.0) for v in row[1:]) for row in labels]
        classes = [int(row[0]) for row in labels]
        for k in range(1, args.copies + 1):
            out = pipeline(image=image, bboxes=bboxes, class_labels=classes)
            stem = f"{img_path.stem}_aug{k}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), out["image"], [cv2.IMWRITE_JPEG_QUALITY, 95])
            lines = [f"{c} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}" for c, b in zip(out["class_labels"], out["bboxes"])]
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            written += 1
    print(f"Wrote {written} augmented images from {len(sources)} training images into {img_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

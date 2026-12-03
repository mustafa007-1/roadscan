"""Prepare RDD2022 for YOLO11 training.

Steps: inspect the real folder layout -> convert Pascal VOC to YOLO (four classes only)
-> validate boxes and files -> 85/15 train/val split per country -> statistics report,
charts and a grid of labelled samples.

    # 1) look at what is on disk first
    python training/prepare_dataset.py inspect --rdd-root data/raw/RDD2022

    # 2) convert (all countries, images resized to max side 640)
    python training/prepare_dataset.py convert --rdd-root data/raw/RDD2022 --out data/processed/rdd2022_yolo

    # quick experiment on 20% of Japan + India only
    python training/prepare_dataset.py convert --rdd-root data/raw/RDD2022 --out data/processed/rdd_ji_20 \
        --countries Japan India --subset 0.2
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401

from roadscan.datasets.rdd2022 import convert_rdd2022, draw_samples, inspect_rdd2022
from roadscan.visualization import charts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inspect", help="report the dataset structure without changing anything")
    i.add_argument("--rdd-root", required=True)
    c = sub.add_parser("convert", help="convert to YOLO format with validation and statistics")
    c.add_argument("--rdd-root", required=True)
    c.add_argument("--out", default="data/processed/rdd2022_yolo")
    c.add_argument("--val-frac", type=float, default=0.15)
    c.add_argument("--seed", type=int, default=42)
    c.add_argument("--resize", type=int, default=640, help="max image side after conversion (0 = keep original)")
    c.add_argument("--countries", nargs="*", help="e.g. Japan India Czech Norway United_States China_MotorBike China_Drone")
    c.add_argument("--subset", type=float, help="use only this fraction of images (quick experiments)")
    c.add_argument("--no-background", action="store_true", help="drop images without any of the four classes")
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--samples", type=int, default=12, help="labelled sample images to draw for checking")
    args = parser.parse_args()

    if args.cmd == "inspect":
        print(json.dumps(inspect_rdd2022(args.rdd_root), indent=2))
        return 0

    report = convert_rdd2022(args.rdd_root, args.out, args.val_frac, args.seed, args.resize or None,
                             args.countries, args.subset, not args.no_background, args.workers)
    from pathlib import Path

    out = Path(args.out)
    charts.save(charts.instances_per_split(report["instances"], "RDD2022 instances per class"), out / "class_distribution.png")
    sample = draw_samples(out, out / "samples_train.jpg", n=args.samples)
    print(json.dumps({k: report[k] for k in ("images", "instances", "skipped_labels", "clipped_boxes", "num_errors")}, indent=2))
    print(f"\nData YAML : {out / 'rdd2022.yaml'}")
    print(f"Report    : {out / 'dataset_report.md'} (+ .json)")
    print(f"Charts    : {out / 'class_distribution.png'}")
    print(f"Samples   : {sample}")
    if report["num_errors"]:
        print(f"\n{report['num_errors']} annotation/file problems were found - read dataset_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

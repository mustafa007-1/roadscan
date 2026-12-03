"""Islamabad local dataset workflow.

    # 1) sample frames from each route's dashcam video (one route = one drive)
    python training/prepare_local.py extract --video drives/f7_markaz.mp4 --route f7 --every 3 \
        --out data/local_islamabad/frames

    # 2) annotate data/local_islamabad/frames in CVAT or Roboflow with D00, D10, D20, D40
    #    and export "YOLO 1.1" / "YOLOv8" into data/local_islamabad/export/{images,labels}

    # 3) validate the export
    python training/prepare_local.py validate --images data/local_islamabad/export/images \
        --labels data/local_islamabad/export/labels

    # 4) split by route (~70% fine-tune / ~30% test, whole routes only)
    python training/prepare_local.py split --images data/local_islamabad/export/images \
        --labels data/local_islamabad/export/labels --out data/local_islamabad/yolo --test-routes g9 blue_area
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401

from roadscan.datasets.local import extract_frames, split_by_route
from roadscan.datasets.yolo import validate_yolo_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--video", required=True)
    e.add_argument("--route", required=True, help="short route name, e.g. f7, blue_area (no '__')")
    e.add_argument("--out", default="data/local_islamabad/frames")
    e.add_argument("--every", type=float, default=3.0, help="seconds between saved frames")
    e.add_argument("--max-frames", type=int)
    e.add_argument("--min-sharpness", type=float, default=40.0, help="skip blurred frames (variance of Laplacian)")
    v = sub.add_parser("validate")
    v.add_argument("--images", required=True)
    v.add_argument("--labels", required=True)
    s = sub.add_parser("split")
    s.add_argument("--images", required=True)
    s.add_argument("--labels", required=True)
    s.add_argument("--out", default="data/local_islamabad/yolo")
    s.add_argument("--test-routes", nargs="*", help="routes reserved for testing (else chosen to reach --test-frac)")
    s.add_argument("--test-frac", type=float, default=0.3)
    s.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.cmd == "extract":
        manifest = extract_frames(args.video, args.out, args.route, args.every, args.max_frames, args.min_sharpness)
        print(f"Saved {len(manifest)} frames for route '{args.route}' to {args.out} (manifest: {args.route}_manifest.csv)")
    elif args.cmd == "validate":
        rep = validate_yolo_dir(args.images, args.labels)
        print(json.dumps(rep.__dict__ | {"ok": rep.ok}, indent=2))
        return 0 if rep.ok else 1
    else:
        summary = split_by_route(args.images, args.labels, args.out, args.test_routes, args.test_frac, args.seed)
        print(json.dumps(summary, indent=2))
        print(f"\nFine-tune data: {args.out}/local_finetune.yaml\nTest data     : {args.out}/local_test.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

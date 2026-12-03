"""Optional stretch goal: export trained YOLO11 weights to ONNX for CPU speed benchmarking.

    python training/export_onnx.py --weights weights/roadscan_yolo11s.pt --imgsz 640

The exported model is used for timing comparisons only; the pipeline uses the .pt weights.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--half", action="store_true")
    args = p.parse_args()
    if not Path(args.weights).exists():
        raise SystemExit(f"Weights not found: {args.weights}")
    from ultralytics import YOLO

    out = YOLO(args.weights).export(format="onnx", imgsz=args.imgsz, half=args.half, simplify=True)
    print(f"Exported {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Command-line video analysis.

    python -m roadscan analyze path/to/dashcam.mp4 --gps path/to/gps.csv
    python -m roadscan check-model weights/roadscan_yolo11s.pt
"""

from __future__ import annotations

import argparse
import json
import sys

from roadscan.config import DEFAULT_CALIBRATION, DEFAULT_SETTINGS, DEFAULT_SEVERITY, load_config
from roadscan.errors import RoadScanError


def _analyze(args: argparse.Namespace) -> int:
    from roadscan.models.detector import YoloDetector, inspect_model
    from roadscan.models.gps import load_gps_log
    from roadscan.pipeline.calibration import load_calibration
    from roadscan.pipeline.runner import VideoAnalyzer

    overrides: dict = {"preprocess": {}, "detector": {}, "tracking": {}, "geotag": {}, "output": {}}
    if args.weights:
        overrides["detector"]["weights"] = args.weights
    if args.conf is not None:
        overrides["detector"]["conf"] = args.conf
    if args.device:
        overrides["detector"]["device"] = args.device
    if args.stride:
        overrides["tracking"]["frame_stride"] = args.stride
    if args.no_enhance:
        overrides["preprocess"]["enhance_for_detection"] = False
    if args.no_video:
        overrides["output"]["write_video"] = False
    if args.max_missed_frames:
        overrides["tracking"]["max_missed_frames"] = args.max_missed_frames
    if args.tracker:
        overrides["detector"]["tracker"] = args.tracker
    if args.min_track_frames:
        overrides["tracking"]["min_track_frames"] = args.min_track_frames
    if args.time_offset is not None:
        overrides["geotag"]["time_offset_s"] = args.time_offset
    if args.outputs:
        overrides["output"]["outputs_dir"] = args.outputs
    if args.imgsz:
        overrides["detector"]["imgsz"] = args.imgsz
    if args.roi_bottom is not None:
        overrides["preprocess"]["roi_bottom_frac"] = args.roi_bottom
    if args.merge_gap_s is not None:
        overrides["tracking"]["merge_gap_s"] = args.merge_gap_s
    cfg = load_config(args.settings, args.severity, {k: v for k, v in overrides.items() if v})
    info = inspect_model(cfg.detector.weights, cfg.detector.class_map)
    detector = YoloDetector(cfg.detector)  # raises a clear error if weights are missing / wrong
    calibration = load_calibration(args.calibration)
    gps = load_gps_log(args.gps, cfg.geotag.max_speed_kmh, cfg.geotag.max_accuracy_m) if args.gps else None

    def progress(done: int, total: int, stats) -> None:
        if done % 25 == 0 or done == total:
            pct = f"{100 * done / total:5.1f}%" if total else ""
            print(f"\r  frame {done}/{total or '?'} {pct}  confirmed defects: {stats.confirmed_defects}  "
                  f"unconfirmed tracks: {stats.unconfirmed_tracks}", end="", flush=True)

    analyzer = VideoAnalyzer(cfg, detector, calibration, gps, model_info=info.__dict__)
    result = analyzer.run(args.video, video_start=args.video_start, progress=progress)
    print()
    s = result.summary
    print(json.dumps({"status": s["status"], "unique_defects": s["total_unique_defects"],
                      "classes": s["class_distribution"], "severity": s["severity_distribution"],
                      "gps_coverage": s["gps_coverage"], "performance": s["performance"],
                      "outputs": s["outputs"], "warnings": s["warnings"]}, indent=2))
    return 0 if result.status == "completed" else 2


def _check_model(args: argparse.Namespace) -> int:
    from roadscan.models.detector import inspect_model

    cfg = load_config(args.settings, None)
    info = inspect_model(args.weights or cfg.detector.weights, cfg.detector.class_map)
    print(json.dumps(info.__dict__, indent=2, default=str))
    return 0 if info.usable else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="roadscan", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("analyze", help="process a dashcam video")
    a.add_argument("video")
    a.add_argument("--gps", help="GPS log (.csv or .gpx)")
    a.add_argument("--video-start", help="wall-clock time of the first frame, ISO-8601 (e.g. 2026-12-03T10:15:00+05:00)")
    a.add_argument("--time-offset", type=float, help="seconds added to video time before GPS lookup")
    a.add_argument("--weights", help="override detector.weights")
    a.add_argument("--conf", type=float, help="override detector.conf")
    a.add_argument("--device", help="cpu, 0, cuda:0 ...")
    a.add_argument("--stride", type=int, help="process every Nth frame")
    a.add_argument("--no-enhance", action="store_true",
                   help="feed the detector raw frames (no CLAHE/bilateral) - matches how the model was trained, and is faster")
    a.add_argument("--no-video", action="store_true", help="skip writing the annotated video (faster; reports only)")
    a.add_argument("--max-missed-frames", type=int,
                   help="frames a track may go unseen before it ends (default 30; use 2-3 for ~1 fps photo sequences)")
    a.add_argument("--tracker", help="Ultralytics tracker YAML (e.g. config/bytetrack_sparse.yaml for photo sequences)")
    a.add_argument("--min-track-frames", type=int,
                   help="frames a track needs before it is counted (default 5; lower for sparse photo sequences)")
    a.add_argument("--outputs", help="outputs folder (default: outputs/)")
    a.add_argument("--imgsz", type=int, help="detector input size, e.g. 960 or 1280 (default 640)")
    a.add_argument("--roi-bottom", type=float,
                   help="cut the frame at this fraction of its height (e.g. 0.66 to hide a dashboard)")
    a.add_argument("--merge-gap-s", type=float,
                   help="merge defects that follow each other within this many seconds (sparse photo sequences)")
    a.add_argument("--settings", default=str(DEFAULT_SETTINGS))
    a.add_argument("--severity", default=str(DEFAULT_SEVERITY))
    a.add_argument("--calibration", default=str(DEFAULT_CALIBRATION))
    a.set_defaults(func=_analyze)
    c = sub.add_parser("check-model", help="check whether weights are a usable RoadScan model")
    c.add_argument("weights", nargs="?")
    c.add_argument("--settings", default=str(DEFAULT_SETTINGS))
    c.set_defaults(func=_check_model)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except RoadScanError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

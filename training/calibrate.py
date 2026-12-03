"""Calibrate the dashcam once per mounting: bird's-eye view + lane-width reference.

On a frame showing a straight, flat stretch of road, mark the two edges of your own
lane: bottom-left, bottom-right (near the car), top-right, top-left (further ahead).
Then say how long that stretch is - in lane widths, or in metres together with the
lane width in metres (e.g. count lane-marking dashes of known length).

    # interactive (a window opens; click the 4 points, press Enter)
    python training/calibrate.py --video drive.mp4 --time 12 --quad-length-m 12 --lane-width-m 3.5

    # non-interactive (e.g. on Colab / a server): give the points directly
    python training/calibrate.py --image frame.jpg --points 410,700 870,700 690,455 590,455 --quad-length-lw 3.4

Writes config/calibration.yaml (reused for every video from the same mounting) and a
preview image showing the marked lane and the resulting bird's-eye view.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from roadscan.config import DEFAULT_CALIBRATION
from roadscan.pipeline.calibration import from_lane_measurements

ORDER = ["bottom-left (near)", "bottom-right (near)", "top-right (far)", "top-left (far)"]


def grab_frame(video: str, t: float) -> np.ndarray:
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Could not read a frame at {t}s from {video}")
    return frame


def click_points(frame: np.ndarray) -> np.ndarray:
    pts: list[tuple[int, int]] = []
    win = "RoadScan calibration - click 4 lane-edge points, Enter = accept, Backspace = undo, Esc = cancel"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        view = frame.copy()
        for i, p in enumerate(pts):
            cv2.circle(view, p, 6, (0, 220, 255), -1)
            cv2.putText(view, str(i + 1), (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
        if len(pts) > 1:
            cv2.polylines(view, [np.array(pts)], len(pts) == 4, (0, 220, 255), 2)
        hint = f"Click point {len(pts) + 1}: {ORDER[len(pts)]}" if len(pts) < 4 else "Enter to accept"
        cv2.putText(view, hint, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imshow(win, view)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10) and len(pts) == 4:
            break
        if key == 8 and pts:
            pts.pop()
        if key == 27:
            raise SystemExit("Calibration cancelled")
    cv2.destroyAllWindows()
    return np.array(pts, dtype=np.float32)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video")
    src.add_argument("--image")
    p.add_argument("--time", type=float, default=5.0, help="seconds into the video for the calibration frame")
    p.add_argument("--points", nargs=4, help="x,y x,y x,y x,y in order BL BR TR TL (skip the click window)")
    p.add_argument("--quad-length-lw", type=float, help="length of the marked road stretch in lane widths")
    p.add_argument("--quad-length-m", type=float, help="length of the marked road stretch in metres")
    p.add_argument("--lane-width-m", type=float, help="real lane width in metres (optional unless --quad-length-m)")
    p.add_argument("--horizon-y", type=int)
    p.add_argument("--notes", default="")
    p.add_argument("--out", default=str(DEFAULT_CALIBRATION))
    args = p.parse_args()

    frame = grab_frame(args.video, args.time) if args.video else cv2.imread(args.image)
    if frame is None:
        raise SystemExit("Could not read the calibration image")
    if args.points:
        pts = np.array([[float(v) for v in s.split(",")] for s in args.points], dtype=np.float32)
    else:
        pts = click_points(frame)
    h, w = frame.shape[:2]
    cal = from_lane_measurements((w, h), pts, args.quad_length_m, args.lane_width_m, args.quad_length_lw,
                                 args.horizon_y, args.notes)
    out = cal.save(args.out)
    overlay = cal.draw_overlay(frame)
    bev = cal.warp_bev(frame)
    bev = cv2.resize(bev, (int(bev.shape[1] * h / bev.shape[0]), h))
    for k in range(int(cal.quad_length_lw * 1.5) + 1):  # 1-lane-width grid lines
        y = int(h - k * h / (cal.quad_length_lw * 1.5))
        cv2.line(bev, (0, y), (bev.shape[1], y), (0, 220, 255), 1)
    preview = np.hstack([overlay, bev])
    preview_path = Path(out).with_name(Path(out).stem + "_preview.jpg")
    cv2.imwrite(str(preview_path), preview)
    print(f"Saved calibration to {out}\nPreview (check the lane looks straight and parallel): {preview_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

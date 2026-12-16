"""Cut a short demo clip (and the matching GPS rows) out of a longer drive.

Example - the damaged stretch of the Islamabad drive (seconds 465-630):

    python training/cut_clip.py --video video.mp4 --gps gps_video.csv \
        --start 465 --end 630 --out islamabad_damaged

Writes islamabad_damaged.mp4 and islamabad_damaged_gps.csv. The GPS times are
shifted so the clip starts at 0 s, so the map stays in sync in the app.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

TIME_COLS = ("elapsed_s", "seconds", "time_s", "t", "video_time_s", "elapsed")


def cut_video(src: Path, dst: Path, start_s: float, end_s: float) -> int:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    first = max(0, int(round(start_s * fps)))
    last = min(total - 1, int(round(end_s * fps)))
    if first > last:
        raise SystemExit(f"Nothing to cut: video is {total / fps:.0f} s long")
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    written = 0
    for _ in range(first, last + 1):
        ok, frame = cap.read()
        if not ok:
            break
        out.write(frame)
        written += 1
    cap.release()
    out.release()
    print(f"Video: frames {first}-{first + written - 1} at {fps:g} fps -> {dst} ({written} frames, {written / fps:.0f} s)")
    return written


def cut_gps(src: Path, dst: Path, start_s: float, end_s: float) -> None:
    with src.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"GPS file is empty: {src}")
    col = next((c for c in rows[0] if c.strip().lower() in TIME_COLS), None)
    if col is None:
        raise SystemExit(f"GPS file needs an elapsed-time column such as elapsed_s (found {list(rows[0])})")
    # keep one point either side so interpolation covers the clip edges
    times = [float(r[col]) for r in rows]
    keep = [i for i, t in enumerate(times) if start_s <= t <= end_s]
    if not keep:
        raise SystemExit("No GPS rows inside that time range")
    lo, hi = max(0, keep[0] - 1), min(len(rows) - 1, keep[-1] + 1)
    with dst.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows[lo:hi + 1]:
            r = dict(r)
            r[col] = f"{float(r[col]) - start_s:.3f}"
            w.writerow(r)
    print(f"GPS: {hi - lo + 1} rows -> {dst} (times shifted by -{start_s:g} s)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True, type=Path)
    p.add_argument("--gps", type=Path, help="optional GPS CSV with an elapsed_s column")
    p.add_argument("--start", type=float, required=True, help="start, in seconds of the original video")
    p.add_argument("--end", type=float, required=True, help="end, in seconds of the original video")
    p.add_argument("--out", default="clip", help="output name without extension")
    a = p.parse_args()
    cut_video(a.video, Path(f"{a.out}.mp4"), a.start, a.end)
    if a.gps:
        cut_gps(a.gps, Path(f"{a.out}_gps.csv"), a.start, a.end)


if __name__ == "__main__":
    main()

"""Synchronise video time with a GPS log and attach positions to confirmed defects.

Video time (seconds from the start of the clip) is converted to the GPS log's
time base in one of three ways, recorded as the ``method``:

* ``relative log``           - the log's times are already seconds from the video start;
* ``manual start time``      - the user gave the wall-clock time of the first frame;
* ``video creation_time``    - taken from the video container metadata.

``geotag.time_offset_s`` is then added (phones often stamp the container with the
time recording *stopped*, or the clocks differ). Each defect is located at its
**representative observation**: the frame where its box was largest, i.e. where
the car was closest to it - not blindly its first frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from roadscan.models.gps import GPSFix, GPSLog


@dataclass
class VideoClock:
    method: str
    start_unix: float | None  # wall-clock time of video t=0 (None for relative logs)
    offset_s: float = 0.0

    def to_log_time(self, video_t: float) -> float | None:
        if self.method == "relative log":
            return video_t + self.offset_s
        if self.start_unix is None:
            return None
        return self.start_unix + video_t + self.offset_s


def _to_unix(value: str | datetime | None) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        dt = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def make_clock(gps: GPSLog | None, offset_s: float = 0.0, manual_start: str | datetime | None = None,
               creation_time: str | None = None) -> VideoClock:
    if gps is not None and gps.relative:
        return VideoClock("relative log", None, offset_s)
    if manual_start:
        return VideoClock("manual start time", _to_unix(manual_start), offset_s)
    if creation_time:
        return VideoClock("video creation_time", _to_unix(creation_time), offset_s)
    return VideoClock("none", None, offset_s)


def locate(gps: GPSLog | None, clock: VideoClock, video_t: float | None, max_gap_s: float) -> GPSFix:
    if gps is None:
        return GPSFix(None, None, "no_gps_log", clock.method)
    if video_t is None:
        return GPSFix(None, None, "no_time_reference", clock.method)
    log_t = clock.to_log_time(video_t)
    if log_t is None:
        return GPSFix(None, None, "no_time_reference",
                      "absolute GPS log but no video start time (give --video-start or check video metadata)")
    return gps.lookup(log_t, max_gap_s, clock.method)

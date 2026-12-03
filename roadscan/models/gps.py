"""GPS log parsing, drift filtering and time interpolation.

Supported logs (what phone GPS-logger apps export):

* **GPX** - ``<trkpt lat=.. lon=..><time>ISO-8601</time></trkpt>``
* **CSV** - a time column (``time``/``timestamp``/``datetime``/``utc`` with ISO-8601
  text or Unix epoch seconds, *or* ``elapsed_s``/``seconds`` relative to the video
  start), latitude (``lat``/``latitude``), longitude (``lon``/``lng``/``longitude``)
  and optionally ``accuracy``/``accuracy_m``/``hdop``.

Coordinates are never invented: a time outside the log, or between two fixes
further apart than ``max_gap_s``, gets no position and a status saying why.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from roadscan.errors import GPSLogError
from roadscan.utils.validation import GPS_EXTENSIONS, require_file

TIME_COLS = ("time", "timestamp", "datetime", "date_time", "utc", "gps_time", "time_utc")
ELAPSED_COLS = ("elapsed_s", "seconds", "time_s", "t", "video_time_s", "elapsed")
LAT_COLS = ("lat", "latitude")
LON_COLS = ("lon", "lng", "long", "longitude")
ACC_COLS = ("accuracy", "accuracy_m", "acc", "horizontal_accuracy", "hdop")


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


@dataclass
class GPSFix:
    latitude: float | None
    longitude: float | None
    status: str          # interpolated | nearest_fix | no_gps_log | outside_log_range | gap_too_large | no_time_reference
    method: str = ""     # how the video time was aligned with the log
    gap_s: float | None = None  # distance in time to the nearest fix used

    @property
    def available(self) -> bool:
        return self.latitude is not None and self.longitude is not None


@dataclass
class GPSLog:
    """GPS fixes sorted by time. ``t`` is either absolute (Unix seconds) or relative to the video."""

    t: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    relative: bool
    source: str = ""
    dropped_drift: int = 0
    dropped_accuracy: int = 0
    dropped_invalid: int = 0
    notes: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.t)

    @property
    def start(self) -> float:
        return float(self.t[0])

    @property
    def end(self) -> float:
        return float(self.t[-1])

    def summary(self) -> dict:
        return {
            "source": self.source, "fixes": len(self), "relative_time": self.relative,
            "start": self.start if len(self) else None, "end": self.end if len(self) else None,
            "dropped_drift": self.dropped_drift, "dropped_accuracy": self.dropped_accuracy,
            "dropped_invalid": self.dropped_invalid, "notes": self.notes,
        }

    def lookup(self, t: float, max_gap_s: float, method: str = "") -> GPSFix:
        """Position at time ``t`` (same time base as the log), linearly interpolated."""
        if len(self) == 0:
            return GPSFix(None, None, "no_gps_log", method)
        if t < self.t[0] - max_gap_s / 2 or t > self.t[-1] + max_gap_s / 2:
            return GPSFix(None, None, "outside_log_range", method)
        i = int(np.searchsorted(self.t, t))
        if i == 0 or i >= len(self.t):
            j = 0 if i == 0 else len(self.t) - 1
            gap = abs(float(self.t[j]) - t)
            return GPSFix(float(self.lat[j]), float(self.lon[j]), "nearest_fix", method, round(gap, 3))
        t0, t1 = float(self.t[i - 1]), float(self.t[i])
        if t1 - t0 > max_gap_s:
            return GPSFix(None, None, "gap_too_large", method, round(min(t - t0, t1 - t), 3))
        a = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        lat = float(self.lat[i - 1] + a * (self.lat[i] - self.lat[i - 1]))
        lon = float(self.lon[i - 1] + a * (self.lon[i] - self.lon[i - 1]))
        return GPSFix(lat, lon, "interpolated", method, round(min(t - t0, t1 - t), 3))


def _parse_time(value) -> float | None:
    """ISO-8601 text or epoch seconds/milliseconds -> Unix seconds (UTC)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        v = float(value)
        return v / 1000.0 if v > 1e11 else v
    text = str(value).strip()
    if not text:
        return None
    try:
        v = float(text)
        return v / 1000.0 if v > 1e11 else v
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        try:
            dt = pd.to_datetime(text, utc=True).to_pydatetime()
        except (ValueError, TypeError):
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _pick(columns: list[str], options: tuple[str, ...]) -> str | None:
    lower = {c.lower().strip(): c for c in columns}
    for o in options:
        if o in lower:
            return lower[o]
    return None


def _read_csv(path: Path) -> tuple[list, list, list, list | None, bool]:
    try:
        df = pd.read_csv(path)
    except (pd.errors.ParserError, UnicodeDecodeError, pd.errors.EmptyDataError) as exc:
        raise GPSLogError(f"Cannot read GPS CSV '{path.name}': {exc}") from exc
    cols = list(df.columns)
    lat_c, lon_c = _pick(cols, LAT_COLS), _pick(cols, LON_COLS)
    if not lat_c or not lon_c:
        raise GPSLogError(f"GPS CSV '{path.name}' needs latitude and longitude columns (found {cols})")
    time_c, rel_c = _pick(cols, TIME_COLS), _pick(cols, ELAPSED_COLS)
    if rel_c and not time_c:
        times, relative = [float(v) if pd.notna(v) else None for v in df[rel_c]], True
    elif time_c:
        times, relative = [_parse_time(v) for v in df[time_c]], False
    else:
        raise GPSLogError(f"GPS CSV '{path.name}' needs a time column, e.g. 'timestamp' or 'elapsed_s' (found {cols})")
    acc_c = _pick(cols, ACC_COLS)
    acc = [float(v) if pd.notna(v) else None for v in df[acc_c]] if acc_c else None
    if acc_c and acc_c.lower() == "hdop":
        acc = [a * 5.0 if a is not None else None for a in acc]  # rough HDOP -> metres
    return times, list(df[lat_c]), list(df[lon_c]), acc, relative


def _read_gpx(path: Path) -> tuple[list, list, list, None, bool]:
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise GPSLogError(f"Cannot parse GPX '{path.name}': {exc}") from exc
    times, lats, lons = [], [], []
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag not in ("trkpt", "rtept", "wpt"):
            continue
        t_el = next((c for c in el if c.tag.rsplit("}", 1)[-1] == "time"), None)
        times.append(_parse_time(t_el.text) if t_el is not None and t_el.text else None)
        lats.append(el.get("lat"))
        lons.append(el.get("lon"))
    if not lats:
        raise GPSLogError(f"GPX '{path.name}' contains no track points")
    return times, lats, lons, None, False


def load_gps_log(path: str | Path, max_speed_kmh: float = 160.0, max_accuracy_m: float = 50.0) -> GPSLog:
    path = require_file(path, "GPS log", GPS_EXTENSIONS)
    reader = _read_gpx if path.suffix.lower() == ".gpx" else _read_csv
    times, lats, lons, acc, relative = reader(path)
    rows, invalid, low_acc = [], 0, 0
    for i, (t, la, lo) in enumerate(zip(times, lats, lons)):
        try:
            la, lo = float(la), float(lo)
        except (TypeError, ValueError):
            invalid += 1
            continue
        if t is None or not (-90 <= la <= 90 and -180 <= lo <= 180) or (la == 0 and lo == 0) or math.isnan(la) or math.isnan(lo):
            invalid += 1
            continue
        if acc is not None and acc[i] is not None and acc[i] > max_accuracy_m:
            low_acc += 1
            continue
        rows.append((float(t), la, lo))
    if not rows:
        raise GPSLogError(f"GPS log '{path.name}' has no valid fixes (all {len(times)} rows invalid)")
    rows.sort()
    # Drift filter: drop fixes that would require an impossible speed from the last kept fix.
    kept, drift = [rows[0]], 0
    for t, la, lo in rows[1:]:
        t0, la0, lo0 = kept[-1]
        dt = t - t0
        if dt <= 0:
            continue  # duplicate timestamp
        speed_kmh = haversine_m(la0, lo0, la, lo) / dt * 3.6
        if speed_kmh > max_speed_kmh:
            drift += 1
            continue
        kept.append((t, la, lo))
    arr = np.array(kept, dtype=float)
    log = GPSLog(arr[:, 0], arr[:, 1], arr[:, 2], relative, str(path), drift, low_acc, invalid)
    if drift:
        log.notes.append(f"{drift} fixes dropped as GPS drift (> {max_speed_kmh:g} km/h jump)")
    if low_acc:
        log.notes.append(f"{low_acc} fixes dropped for accuracy worse than {max_accuracy_m:g} m")
    return log

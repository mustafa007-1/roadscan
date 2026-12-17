"""CSV, JSON and Markdown reports for one processed video.

``defects.csv`` has exactly one row per confirmed defect (never one per frame).
Size columns are in lane widths (lw); the ``*_m`` columns are only filled when the
calibration includes the real lane width. Unavailable values are left empty.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from roadscan.classes import CLASS_CODES, CLASS_NAMES, Severity
from roadscan.models.gps import GPSFix
from roadscan.models.severity import relative_size
from roadscan.models.tracker import Track

DEFECT_COLUMNS = [
    "defect_id", "track_id", "damage_class", "damage_class_name", "confidence", "max_confidence",
    "class_consistency", "severity", "severity_measurement_status", "severity_reason",
    "normalized_size", "normalized_size_metric", "estimated_length", "estimated_width", "estimated_area",
    "crack_width", "estimated_length_m", "estimated_width_m", "crack_width_m", "distance_ahead_lw",
    "first_seen_timestamp", "last_seen_timestamp", "representative_timestamp", "representative_frame",
    "representative_latitude", "representative_longitude", "gps_status", "gps_sync_method", "gps_time_gap_s",
    "total_track_frames", "first_frame", "last_frame", "confirmed_at_frame",
    "box_x1", "box_y1", "box_x2", "box_y2", "relative_size_pct", "size_in_image",
]


def _r(v, nd=4):
    return round(float(v), nd) if v is not None else None


def defects_dataframe(tracks: list[Track], fixes: dict[int, GPSFix], frame_size: tuple[int, int] | None = None,
                      size_thresholds_pct: tuple[float, float] = (2.0, 8.0)) -> pd.DataFrame:
    """One row per confirmed defect. ``frame_size`` (width, height) fills the size-in-image columns."""
    rows = []
    for t in tracks:
        sev = t.severity
        fix = fixes.get(t.track_id) or GPSFix(None, None, "no_gps_log")
        box = t.best_xyxy or (None,) * 4
        pct, size = relative_size(t.best_xyxy, *frame_size, size_thresholds_pct) if frame_size and t.best_xyxy else (None, None)
        rows.append({
            "defect_id": t.defect_id,
            "track_id": t.track_id,
            "damage_class": t.class_code,
            "damage_class_name": t.class_name,
            "confidence": _r(t.mean_confidence, 3),
            "max_confidence": _r(t.max_confidence, 3),
            "class_consistency": _r(t.class_consistency, 3),
            "severity": t.severity_grade.value,
            "severity_measurement_status": getattr(sev, "status", "not_measured"),
            "severity_reason": getattr(sev, "reason", "severity not assessed"),
            "normalized_size": _r(getattr(sev, "normalized_size", None)),
            "normalized_size_metric": getattr(sev, "metric", None),
            "estimated_length": _r(getattr(sev, "length_lw", None)),
            "estimated_width": _r(getattr(sev, "width_lw", None)),
            "estimated_area": _r(getattr(sev, "area_lw2", None)),
            "crack_width": _r(getattr(sev, "crack_width_lw", None), 5),
            "estimated_length_m": getattr(sev, "length_m", None),
            "estimated_width_m": getattr(sev, "width_m", None),
            "crack_width_m": getattr(sev, "crack_width_m", None),
            "distance_ahead_lw": _r(getattr(sev, "distance_lw", None), 2),
            "first_seen_timestamp": _r(t.first_seen_s, 3),
            "last_seen_timestamp": _r(t.last_seen_s, 3),
            "representative_timestamp": _r(t.best_time_s, 3),
            "representative_frame": t.best_frame,
            "representative_latitude": _r(fix.latitude, 7),
            "representative_longitude": _r(fix.longitude, 7),
            "gps_status": fix.status,
            "gps_sync_method": fix.method,
            "gps_time_gap_s": fix.gap_s,
            "total_track_frames": t.frames_seen,
            "first_frame": t.first_frame,
            "last_frame": t.last_frame,
            "confirmed_at_frame": t.confirmed_at_frame,
            "box_x1": _r(box[0], 1), "box_y1": _r(box[1], 1), "box_x2": _r(box[2], 1), "box_y2": _r(box[3], 1),
            "relative_size_pct": pct, "size_in_image": size,
        })
    return pd.DataFrame(rows, columns=DEFECT_COLUMNS)


def tracks_dataframe(tracks: list[Track]) -> pd.DataFrame:
    """Every track including unconfirmed ones - an audit trail for the counting rule."""
    rows = [{
        "track_id": t.track_id, "confirmed": t.confirmed, "defect_id": t.defect_id, "damage_class": t.class_code,
        "frames_seen": t.frames_seen, "first_frame": t.first_frame, "last_frame": t.last_frame,
        "first_seen_timestamp": _r(t.first_seen_s, 3), "last_seen_timestamp": _r(t.last_seen_s, 3),
        "mean_confidence": _r(t.mean_confidence, 3), "class_consistency": _r(t.class_consistency, 3),
        "class_votes": ";".join(f"{CLASS_CODES[k]}:{v:.2f}" for k, v in t.class_scores.most_common()),
    } for t in sorted(tracks, key=lambda t: t.track_id)]
    return pd.DataFrame(rows)


def build_summary(df: pd.DataFrame, stats, meta: dict) -> dict:
    total = len(df)
    with_gps = int(df["representative_latitude"].notna().sum()) if total else 0
    by_sev = {s.value: int((df["severity"] == s.value).sum()) if total else 0 for s in (*Severity.graded(), Severity.UNMEASURED)}
    return {
        **meta,
        "total_unique_defects": total,
        "class_distribution": {c: int((df["damage_class"] == c).sum()) if total else 0 for c in CLASS_CODES},
        "class_names": CLASS_NAMES,
        "severity_distribution": by_sev,
        "unmeasured_severity_count": by_sev[Severity.UNMEASURED.value],
        "gps_coverage": {"with_gps": with_gps, "total": total,
                         "percent": round(100.0 * with_gps / total, 1) if total else None},
        "tracking": {
            "total_frame_detections": stats.total_detections,
            "total_tracks": stats.total_tracks,
            "confirmed_defects": stats.confirmed_defects,
            "unconfirmed_tracks": stats.unconfirmed_tracks,
        },
    }


def summary_markdown(s: dict) -> str:
    lines = [f"# RoadScan report - {s.get('video', {}).get('name', '')}", "",
             f"- Status: **{s.get('status')}**" + (f" ({s['error']})" if s.get("error") else ""),
             f"- Model: `{s.get('model', {}).get('path', 'n/a')}`",
             f"- Unique confirmed defects: **{s['total_unique_defects']}**",
             f"- Unconfirmed tracks (not counted): {s['tracking']['unconfirmed_tracks']}",
             f"- Severity not measured: {s['unmeasured_severity_count']}",
             f"- GPS coverage: {s['gps_coverage']['with_gps']}/{s['gps_coverage']['total']}",
             f"- Processing time: {s.get('performance', {}).get('processing_time_s')} s, "
             f"average {s.get('performance', {}).get('average_fps')} FPS", "",
             "| Class | Name | Count |", "|---|---|---:|"]
    lines += [f"| {c} | {CLASS_NAMES[c]} | {n} |" for c, n in s["class_distribution"].items()]
    lines += ["", "| Severity | Count |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in s["severity_distribution"].items()]
    lines += ["", "Severity grades use experimental heuristic thresholds (config/severity.yaml), "
              "not a certified pavement condition assessment."]
    if s.get("warnings"):
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in s["warnings"]]
    return "\n".join(lines) + "\n"


def write_reports(df: pd.DataFrame, tracks_df: pd.DataFrame | None, summary: dict, paths) -> None:
    df.to_csv(paths.defects_csv, index=False)
    if tracks_df is not None:
        tracks_df.to_csv(paths.tracks_csv, index=False)
    Path(paths.summary_json).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    Path(paths.summary_md).write_text(summary_markdown(summary), encoding="utf-8")

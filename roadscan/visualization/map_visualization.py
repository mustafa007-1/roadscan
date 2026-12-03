"""Severity-coloured Folium map of geotagged defects.

Only defects that actually received a GPS position from the processed footage's
log are plotted; nothing is placed at a made-up location.
"""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from roadscan.classes import CLASS_CODES, CLASS_NAMES, SEVERITY_HEX, Severity

SEVERITY_ORDER = [Severity.HIGH, Severity.MEDIUM, Severity.LOW, Severity.UNMEASURED]


def geotagged(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=getattr(df, "columns", []))
    lat, lon = df["representative_latitude"], df["representative_longitude"]
    return df[lat.notna() & lon.notna()]


def filter_defects(df: pd.DataFrame, severities: Iterable[str] | None = None, classes: Iterable[str] | None = None) -> pd.DataFrame:
    out = df
    if severities is not None:
        out = out[out["severity"].isin(list(severities))]
    if classes is not None:
        out = out[out["damage_class"].isin(list(classes))]
    return out


def _popup(row: pd.Series) -> str:
    def fmt(v, nd=3):
        return "n/a" if v is None or (isinstance(v, float) and pd.isna(v)) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))

    parts = [
        f"<b>Defect #{int(row['defect_id'])}</b> (track {int(row['track_id'])})",
        f"Class: {row['damage_class']} - {row['damage_class_name']}",
        f"Severity: <b>{row['severity']}</b>",
        f"Confidence (mean): {fmt(row['confidence'], 2)}",
        f"GPS: {row['representative_latitude']:.6f}, {row['representative_longitude']:.6f} ({row['gps_status']})",
        f"Seen: {fmt(row['first_seen_timestamp'], 1)}s - {fmt(row['last_seen_timestamp'], 1)}s",
    ]
    if row.get("severity_measurement_status") == "measured":
        parts.append(f"Size: {row.get('normalized_size_metric', '')} = {fmt(row.get('normalized_size'))}")
        parts.append(f"Length {fmt(row.get('estimated_length'))} lw, width {fmt(row.get('estimated_width'))} lw")
    else:
        parts.append(f"Not measured: {row.get('severity_reason') or 'n/a'}")
    return "<br>".join(parts)


def build_map(df: pd.DataFrame, severities: Iterable[str] | None = None, classes: Iterable[str] | None = None):
    """Return a ``folium.Map`` or ``None`` if no defect has a GPS position."""
    import folium

    data = filter_defects(geotagged(df), severities, classes)
    if data.empty:
        return None
    centre = [float(data["representative_latitude"].mean()), float(data["representative_longitude"].mean())]
    fmap = folium.Map(location=centre, zoom_start=16, tiles="OpenStreetMap", control_scale=True)
    for sev in SEVERITY_ORDER:
        rows = data[data["severity"] == sev.value]
        if rows.empty:
            continue
        group = folium.FeatureGroup(name=f"{sev.value} ({len(rows)})", show=True)
        for _, row in rows.iterrows():
            folium.CircleMarker(
                location=[row["representative_latitude"], row["representative_longitude"]],
                radius=9 if sev == Severity.HIGH else 7,
                color="#333333" if sev != Severity.UNMEASURED else "#666666",
                weight=1,
                dash_array="4" if sev == Severity.UNMEASURED else None,
                fill=True, fill_color=SEVERITY_HEX[sev], fill_opacity=0.9,
                tooltip=f"#{int(row['defect_id'])} {row['damage_class']} {row['severity']}",
                popup=folium.Popup(_popup(row), max_width=320),
            ).add_to(group)
        group.add_to(fmap)
    folium.LayerControl(collapsed=False).add_to(fmap)
    fmap.get_root().html.add_child(folium.Element(_legend_html(data)))
    bounds = data[["representative_latitude", "representative_longitude"]].values.tolist()
    if len(bounds) > 1:
        fmap.fit_bounds(bounds, padding=(30, 30))
    return fmap


def _legend_html(data: pd.DataFrame) -> str:
    rows = "".join(
        f"<div><span style='display:inline-block;width:12px;height:12px;border-radius:6px;"
        f"background:{SEVERITY_HEX[s]};margin-right:6px'></span>{s.value}: {(data['severity'] == s.value).sum()}</div>"
        for s in SEVERITY_ORDER
    )
    classes = "".join(f"<div>{c} {CLASS_NAMES[c]}: {(data['damage_class'] == c).sum()}</div>" for c in CLASS_CODES)
    return (
        "<div style='position:fixed;bottom:24px;left:12px;z-index:9999;background:white;padding:8px 10px;"
        "border:1px solid #bbb;border-radius:6px;font:12px sans-serif;box-shadow:0 1px 4px rgba(0,0,0,.25)'>"
        f"<b>RoadScan defects</b>{rows}<hr style='margin:4px 0'>{classes}</div>"
    )


def save_map(df: pd.DataFrame, path, **filters) -> bool:
    fmap = build_map(df, **filters)
    if fmap is None:
        return False
    fmap.save(str(path))
    return True

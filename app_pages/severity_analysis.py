import json

import pandas as pd
import streamlit as st

from app_pages.ui import header, select_run, status_badge
from roadscan.classes import CLASS_CODES, Severity

header("Severity Analysis", "How each confirmed defect was measured on the calibrated road plane.")
run = select_run()
if run is None:
    st.stop()
s = run.summary
status_badge(run)

cal = s.get("calibration", {})
if cal.get("status") == "calibrated":
    lw = f", lane width {cal['lane_width_m']} m" if cal.get("lane_width_m") else " (no metric lane width: sizes in lane widths only)"
    st.success(f"Calibration used: quad length {cal['quad_length_lw']:.2f} lane widths{lw}.")
else:
    st.warning(f"Calibration: {cal.get('status', 'unknown')}. Defects were still detected and counted, "
               "but their severity is NOT MEASURED.")

sev_cfg = s.get("config", {}).get("severity", {})
with st.expander("Severity thresholds used (experimental heuristics, normalised by lane width)"):
    st.dataframe(pd.DataFrame([
        {"class": "D00 / D10", "measure": "crack length / lane width", "LOW < ": sev_cfg.get("linear_length_ratio", [None])[0],
         "HIGH >= ": sev_cfg.get("linear_length_ratio", [None, None])[1]},
        {"class": "D00 / D10 / D20", "measure": "mean crack width / lane width", "LOW < ": sev_cfg.get("crack_width_ratio", [None])[0],
         "HIGH >= ": sev_cfg.get("crack_width_ratio", [None, None])[1]},
        {"class": "D20", "measure": "area / lane width²", "LOW < ": sev_cfg.get("alligator_area_ratio", [None])[0],
         "HIGH >= ": sev_cfg.get("alligator_area_ratio", [None, None])[1]},
        {"class": "D40", "measure": "width / lane width (min. MEDIUM)", "LOW < ": sev_cfg.get("pothole_width_ratio", [None])[0],
         "HIGH >= ": sev_cfg.get("pothole_width_ratio", [None, None])[1]},
    ]), hide_index=True, width="stretch")
    st.caption("Not validated engineering thresholds. Tune them in config/severity.yaml by comparing with human grades "
               "(training/evaluate_video.py).")

df = run.defects
if df.empty:
    st.info("No confirmed defects in this run.")
    st.stop()

c1, c2 = st.columns(2)
sev_filter = c1.multiselect("Severity", [x.value for x in (*Severity.graded(), Severity.UNMEASURED)],
                            default=[x.value for x in (*Severity.graded(), Severity.UNMEASURED)])
cls_filter = c2.multiselect("Class", list(CLASS_CODES), default=list(CLASS_CODES))
view = df[df["severity"].isin(sev_filter) & df["damage_class"].isin(cls_filter)]
cols = ["defect_id", "damage_class", "severity", "relative_size_pct", "size_in_image", "severity_measurement_status", "normalized_size_metric",
        "normalized_size", "estimated_length", "estimated_width", "estimated_area", "crack_width",
        "estimated_length_m", "estimated_width_m", "distance_ahead_lw", "severity_reason"]
st.dataframe(view[[c for c in cols if c in view]], hide_index=True, width="stretch")

st.caption("relative_size_pct is the share of the frame the defect's largest box covers. It needs no calibration, but it "
           "depends on the camera distance, so it only helps to rank defects and is not a severity.")

unmeasured = df[df["severity"] == Severity.UNMEASURED.value]
if not unmeasured.empty:
    st.subheader(f"Why {len(unmeasured)} defect(s) were not measured")
    st.dataframe(unmeasured["severity_reason"].value_counts().rename_axis("reason").reset_index(name="defects"),
                 hide_index=True, width="stretch")

st.subheader("Defect detail")
pick = st.selectbox("Defect", view["defect_id"].tolist(), format_func=lambda i: f"#{i}")
if pick is not None:
    row = df[df["defect_id"] == pick].iloc[0]
    c1, c2 = st.columns([1, 2])
    crop = run.path("crops") / f"defect_{int(pick):04d}.jpg"
    if crop.exists():
        c1.image(str(crop), caption="Largest observation (used for measurement)")
    c2.json(json.loads(row.to_json()))  # plain JSON types (no numpy scalars), NaN -> null

import streamlit as st
from streamlit_folium import st_folium

from app_pages.ui import header, select_run, status_badge
from roadscan.classes import CLASS_CODES, Severity
from roadscan.visualization.map_visualization import build_map, filter_defects, geotagged

header("Interactive Map", "Confirmed defects at their GPS positions, coloured by severity.")
run = select_run()
if run is None:
    st.stop()
status_badge(run)

df = run.defects
located = geotagged(df)
gps = run.summary.get("gps", {})
st.caption(f"GPS sync: {gps.get('sync_method', 'n/a')} · offset {gps.get('time_offset_s', 0)} s · "
           f"coverage {run.summary['gps_coverage']['with_gps']}/{run.summary['gps_coverage']['total']} defects")
if located.empty:
    st.info("No defect in this run has a GPS position (no GPS log was supplied, or its times did not overlap the "
            "video). RoadScan does not place defects at invented locations. Re-run with a GPS log on **Video Analysis**.")
    if not df.empty:
        st.dataframe(df["gps_status"].value_counts().rename_axis("gps_status").reset_index(name="defects"), hide_index=True)
    st.stop()

c1, c2 = st.columns(2)
sevs = c1.multiselect("Severity", [s.value for s in (*Severity.graded(), Severity.UNMEASURED)],
                      default=[s.value for s in (*Severity.graded(), Severity.UNMEASURED)])
classes = c2.multiselect("Damage class", list(CLASS_CODES), default=list(CLASS_CODES))
fmap = build_map(df, severities=sevs, classes=classes)
if fmap is None:
    st.warning("No geotagged defects match the filters.")
else:
    st_folium(fmap, height=560, use_container_width=True, returned_objects=[])
shown = filter_defects(located, sevs, classes)
st.dataframe(shown[["defect_id", "damage_class", "severity", "confidence", "representative_latitude",
                    "representative_longitude", "gps_status", "representative_timestamp"]], hide_index=True, width="stretch")

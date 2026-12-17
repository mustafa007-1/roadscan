"""RoadScan Streamlit application.

    streamlit run app.py
"""

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="RoadScan", page_icon=":material/road:", layout="wide")

pages = [
    st.Page("app_pages/dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
    st.Page("app_pages/video_analysis.py", title="Video Analysis", icon=":material/upload_file:"),
    st.Page("app_pages/image_detection.py", title="Image Detection", icon=":material/image_search:"),
    st.Page("app_pages/detection_results.py", title="Detection Results", icon=":material/insights:"),
    st.Page("app_pages/severity_analysis.py", title="Severity Analysis", icon=":material/straighten:"),
    st.Page("app_pages/interactive_map.py", title="Interactive Map", icon=":material/map:"),
    st.Page("app_pages/reports.py", title="Reports", icon=":material/download:"),
]
st.navigation(pages).run()

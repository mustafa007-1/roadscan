import io
import zipfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from app_pages.ui import get_detector, header, imgsz_choice, weight_choice
from roadscan.config import load_config
from roadscan.errors import RoadScanError
from roadscan.pipeline.image_analysis import DETECTION_COLUMNS, ImageAnalyzer
from roadscan.utils.validation import IMAGE_EXTENSIONS

header("Image Detection", "Find road damage in single photos. Each photo is checked on its own: the same pothole in two "
       "photos gives two detections. Use Video Analysis to count defects along a drive.")

cfg = load_config()
with st.form("images"):
    uploads = st.file_uploader("Road photos", type=[e.lstrip(".") for e in sorted(IMAGE_EXTENSIONS)],
                               accept_multiple_files=True)
    c1, c2, c3 = st.columns(3)
    weights = weight_choice(c1, cfg)
    imgsz = imgsz_choice(c2, cfg)
    conf = c3.slider("Confidence threshold", 0.05, 0.90, float(cfg.detector.conf), 0.05)
    submitted = st.form_submit_button("Detect damage", type="primary")

if submitted:
    st.session_state.pop("image_results", None)
    if not uploads:
        st.error("Please upload at least one photo.")
        st.stop()
    try:
        run_cfg = load_config(overrides={"detector": {"weights": str(weights), "conf": conf, "imgsz": imgsz}})
        detector = get_detector(str(weights), weights.stat().st_mtime, None, tuple(sorted(run_cfg.detector.class_map.items())))
        detector.cfg = run_cfg.detector
        analyzer, results = ImageAnalyzer(run_cfg, detector), []
        bar = st.progress(0.0, text="Starting ...")
        for i, up in enumerate(uploads, 1):
            image = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                st.warning(f"{up.name} could not be read and was skipped.")
            else:
                r = analyzer.analyze(image, up.name)
                ok, jpg = cv2.imencode(".jpg", r.annotated)
                results.append({"name": up.name, "jpg": jpg.tobytes(), "rows": r.rows})
            bar.progress(i / len(uploads), text=f"Photo {i}/{len(uploads)}")
        bar.empty()
        st.session_state["image_results"] = results
    except RoadScanError as exc:
        st.error(str(exc))

results = st.session_state.get("image_results")
if results:
    table = pd.DataFrame([row for r in results for row in r["rows"]], columns=DETECTION_COLUMNS)
    c1, c2, c3 = st.columns(3)
    c1.metric("Photos", len(results))
    c2.metric("Photos with damage", sum(bool(r["rows"]) for r in results))
    c3.metric("Detections", len(table))
    cols = st.columns(2)
    for i, r in enumerate(results):
        n = len(r["rows"])
        cols[i % 2].image(r["jpg"], caption=f"{r['name']}: {n} detection{'' if n == 1 else 's'}", width="stretch")
    if table.empty:
        st.info("No damage found above the confidence threshold. That does not prove the road is undamaged: "
                "the model misses some defects, so a lower threshold is worth a try.")
    else:
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("Severity is NOT MEASURED for photos because it needs a camera calibration. relative_size_pct is the "
                   "share of the photo the box covers. It depends on how close the camera was, so it is not a severity.")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("detections.csv", table.to_csv(index=False))
        for i, r in enumerate(results, 1):
            zf.writestr(f"annotated/{i:03d}_{r['name'].rsplit('.', 1)[0]}.jpg", r["jpg"])
    st.download_button("Download annotated photos and CSV (.zip)", buf.getvalue(), "roadscan_images.zip", "application/zip")

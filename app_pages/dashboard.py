from pathlib import Path
import pandas as pd
import streamlit as st

from app_pages.ui import header
from roadscan import __version__
from roadscan.app_support import (available_runs, calibration_status, dataset_reports, evaluation_results,
                                  find_weights, load_run, outputs_dir, system_status)
from roadscan.classes import CLASS_CODES, CLASS_NAMES
from roadscan.config import PROJECT_ROOT, load_config
from roadscan.models.detector import inspect_model


@st.cache_data(show_spinner=False)
def _inspect(path: str, mtime: float, class_map: tuple):
    info = inspect_model(path, dict(class_map))
    return info.__dict__


header("RoadScan", "Real-time road damage detection and severity assessment from dashcam video - "
       "Computer Vision project, BS Artificial Intelligence, Bahria University Islamabad")

st.markdown(
    "RoadScan reads forward-facing dashcam video, detects four kinds of road damage with a fine-tuned **YOLO11** "
    "model, follows each defect across frames with **ByteTrack** so it is **counted once**, grades its severity "
    "from its size relative to the calibrated **lane width**, and places it on a map using the phone's **GPS log**."
)
st.caption("A screening aid for road maintenance teams. It does not replace certified pavement surveys or "
           "engineering judgement. Severity thresholds are experimental heuristics.")

cfg = load_config()
st.subheader("System status")
sysinfo = system_status()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Inference device", sysinfo["gpu"] or "CPU", help="CUDA GPU if available, otherwise CPU")
c2.metric("Ultralytics", sysinfo["ultralytics"] or "not installed")
c3.metric("PyTorch", sysinfo["torch"] or "not installed")
c4.metric("ffmpeg (browser video)", "available" if sysinfo["ffmpeg"] else "missing")

st.subheader("Models")
weights = find_weights()
configured = PROJECT_ROOT / cfg.detector.weights
rows = []
for w in sorted(set(weights) | ({configured} if configured.exists() else set())):
    info = _inspect(str(w), w.stat().st_mtime, tuple(sorted(cfg.detector.class_map.items())))
    rows.append({"weights": str(w.relative_to(PROJECT_ROOT)) if w.is_relative_to(PROJECT_ROOT) else str(w),
                 "status": info["status"], "size MB": info["size_mb"], "details": info["message"]})
if rows:
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
else:
    st.error("**Model not trained / not found.** No trained RoadScan weights were found in `weights/` or "
             "`runs/train/*/weights/best.pt`. Train YOLO11 on RDD2022 with `training/train_yolo.py` "
             "(see the README / Colab notebook), then copy `best.pt` to `" + cfg.detector.weights + "`.")

ok, msg = calibration_status()
(st.success if ok else st.warning)(f"**Camera calibration:** {msg}")

st.subheader("Damage classes")
st.dataframe(pd.DataFrame({"Class": CLASS_CODES, "Name": [CLASS_NAMES[c] for c in CLASS_CODES],
                           "Severity measure": ["crack length / lane width (+ crack width)",
                                                "crack length / lane width (+ crack width)",
                                                "damaged area / lane width²", "pothole width / lane width (min. MEDIUM)"]}),
             hide_index=True, width="stretch")

st.subheader("Datasets")
reports = dataset_reports()
if reports:
    for r in reports:
        st.markdown(f"**{r['name']}**")
        if r.get("note"):
            st.caption(r["note"])
        st.dataframe(pd.DataFrame(r["instances"]).T, width="stretch")
else:
    st.info("No prepared dataset found in `data/processed/`. Prepare RDD2022 with `training/prepare_dataset.py`.")

st.subheader("Model evaluation")
ev = evaluation_results()
if ev.empty:
    st.info("No evaluation results yet (`runs/eval/*.json`). Run `training/evaluate.py` after training. "
            "No metrics are shown until they have actually been measured.")
else:
    st.caption(f"Measured results from `{Path(ev['file'].iloc[0]).parent.relative_to(PROJECT_ROOT).as_posix()}` "
               "(held-out data, `training/evaluate.py`).")
    st.dataframe(ev.drop(columns=["file"]), hide_index=True, width="stretch")

st.subheader("Processing overview")
fig = PROJECT_ROOT / "docs" / "figures" / "fig1_architecture.png"
if fig.exists():
    st.image(str(fig), caption="RoadScan pipeline")
runs = available_runs(cfg)
if runs:
    last = load_run(runs[0], outputs_dir(cfg))
    s = last.summary
    st.markdown(f"Latest run **{runs[0]}** ({s['status']}): **{s['total_unique_defects']}** unique defects, "
                f"{s['tracking']['unconfirmed_tracks']} unconfirmed tracks, "
                f"{s['performance']['average_fps']} FPS.")
st.caption(f"RoadScan v{__version__}")

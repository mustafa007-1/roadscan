"""Shared UI pieces for the RoadScan pages."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from roadscan.app_support import available_runs, find_weights, load_run, outputs_dir
from roadscan.config import PROJECT_ROOT, RoadScanConfig, load_config
from roadscan.models.detector import YoloDetector


@st.cache_resource(show_spinner="Loading the detection model ...")
def get_detector(weights: str, mtime: float, device: str | None, class_map: tuple) -> YoloDetector:
    """One loaded model, shared by the Image Detection and Video Analysis pages."""
    cfg = load_config()
    cfg.detector.weights, cfg.detector.device, cfg.detector.class_map = weights, device, dict(class_map)
    return YoloDetector(cfg.detector)


IMGSZ_HELP = ("Larger input finds more small or distant potholes but is slower, "
              "and can miss some cracks (docs/RESULTS_LOG.md, section 17)")


def imgsz_choice(container, cfg: RoadScanConfig) -> int:
    sizes = sorted({640, 960, 1280, int(cfg.detector.imgsz)})
    return container.selectbox("Detector input size (px)", sizes, index=sizes.index(int(cfg.detector.imgsz)), help=IMGSZ_HELP)


def weight_choice(container, cfg: RoadScanConfig) -> Path:
    """Model picker. Stops the page with an explanation if no trained weights exist."""
    weights = find_weights()
    if not weights:
        st.error("**Model not trained / not found.** Processing is unavailable until trained RoadScan weights exist "
                 "in `weights/` (see Dashboard and README). RoadScan never substitutes generic detections.")
        st.stop()
    labels = {(str(w.relative_to(PROJECT_ROOT)) if w.is_relative_to(PROJECT_ROOT) else str(w)): w for w in weights}
    default = Path(cfg.detector.weights)
    index = next((i for i, w in enumerate(labels.values()) if w == PROJECT_ROOT / default), 0)
    return labels[container.selectbox("Trained model", list(labels), index=index)]


@st.cache_data(show_spinner=False)
def _load_run_cached(run_id: str, outputs: str, mtime: float):
    return load_run(run_id, outputs)


def header(title: str, subtitle: str = "") -> None:
    st.markdown(f"## {title}")
    if subtitle:
        st.caption(subtitle)


def select_run(key: str = "run_select"):
    """Sidebar run picker. Defaults to the run just processed in this session."""
    cfg = load_config()
    runs = available_runs(cfg)
    if not runs:
        st.info("No processed videos yet. Go to **Video Analysis** to process a dashcam video.")
        return None
    current = st.session_state.get("run_id")
    index = runs.index(current) if current in runs else 0
    run_id = st.sidebar.selectbox("Processed video", runs, index=index, key=key)
    st.session_state["run_id"] = run_id
    out = outputs_dir(cfg)
    summary = out / "reports" / f"{run_id}_summary.json"
    try:
        return _load_run_cached(run_id, str(out), summary.stat().st_mtime)
    except (OSError, ValueError) as exc:
        st.error(f"Could not load run '{run_id}': {exc}")
        return None


def status_badge(run) -> None:
    s = run.summary
    if s.get("status") != "completed":
        st.warning(f"Run status: **{s.get('status')}** - {s.get('error') or ''}")
    for w in s.get("warnings", []):
        st.caption(f"⚠ {w}")

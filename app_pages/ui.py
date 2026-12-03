"""Shared UI pieces for the RoadScan pages."""

from __future__ import annotations

import streamlit as st

from roadscan.app_support import available_runs, load_run, outputs_dir
from roadscan.config import load_config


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

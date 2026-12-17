import streamlit as st

from app_pages.ui import header, select_run, status_badge
from roadscan.app_support import evaluation_dir, evaluation_results
from roadscan.config import PROJECT_ROOT

header("Reports", "Download the outputs of a processed video and view model evaluation results.")
run = select_run()
if run is not None:
    status_badge(run)
    downloads = [
        ("Defect report (CSV, one row per defect)", "defects_csv", "text/csv"),
        ("All tracks incl. unconfirmed (CSV)", "tracks_csv", "text/csv"),
        ("Summary (JSON)", "summary_json", "application/json"),
        ("Summary (Markdown)", "summary_md", "text/markdown"),
        ("Annotated video (MP4)", "video", "video/mp4"),
        ("Interactive map (HTML)", "map", "text/html"),
        ("Processing log", "log", "text/plain"),
    ]
    cols = st.columns(2)
    for i, (label, kind, mime) in enumerate(downloads):
        path = run.path(kind)
        col = cols[i % 2]
        if path.exists():
            with open(path, "rb") as fh:
                col.download_button(label, fh.read(), file_name=path.name, mime=mime, key=f"dl_{kind}")
        else:
            col.caption(f"{label}: not available for this run")
    md = run.path("summary_md")
    if md.exists():
        st.markdown(md.read_text(encoding="utf-8"))

st.divider()
st.subheader("Model evaluation results")
ev = evaluation_results()
if ev.empty:
    st.info("No evaluation results found in `runs/eval/`. Results appear here after running `training/evaluate.py` "
            "on held-out data. Nothing is shown until it has actually been measured.")
else:
    st.dataframe(ev.drop(columns=["file"]), hide_index=True, width="stretch")
    for name in ("model_comparison", "domain_gap", "uk_domain_gap", "pk_potholes_comparison"):
        p = evaluation_dir() / f"{name}.md"
        if p.exists():
            st.markdown(f"**{name.replace('_', ' ').title()}**")
            st.markdown(p.read_text(encoding="utf-8"))
            png = p.with_suffix(".png")
            if png.exists():
                st.image(str(png))

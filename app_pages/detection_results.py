import matplotlib.pyplot as plt
import streamlit as st

from app_pages.ui import header, select_run, status_badge
from roadscan.visualization import charts

header("Detection Results", "Annotated video, unique defect counts and processing statistics.")
run = select_run()
if run is None:
    st.stop()
s = run.summary
status_badge(run)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Unique defects", s["total_unique_defects"], help="Confirmed tracks (>= five frames), each counted once")
c2.metric("Unconfirmed tracks", s["tracking"]["unconfirmed_tracks"], help="Shown grey/dashed, never counted")
c3.metric("Frame detections", s["tracking"]["total_frame_detections"], help="Per-frame boxes before tracking")
c4.metric("Average FPS", s["performance"]["average_fps"], help="Whole pipeline incl. video writing")
c5.metric("Processing time (s)", s["performance"]["processing_time_s"])

video = run.path("video")
if video.exists():
    if s.get("outputs", {}).get("browser_playable_video"):
        st.video(str(video))
    else:
        st.info("The annotated video was saved with OpenCV's mp4v codec, which browsers cannot play "
                "(ffmpeg was unavailable). Download it from **Reports** and open it in VLC.")
else:
    st.warning("No annotated video for this run.")

col_a, col_b = st.columns(2)
fig = charts.class_distribution(s["class_distribution"])
col_a.pyplot(fig)
plt.close(fig)
fig = charts.severity_distribution(s["severity_distribution"])
col_b.pyplot(fig)
plt.close(fig)

v = s["video"]
st.markdown(
    f"**Video:** {v['name']} - {v['width']}x{v['height']} @ {v['fps']:.2f} fps, {v['frame_count']} frames "
    f"({v['duration_s']:.1f} s); processed {v['frames_processed']} frames at {v['processed_size'][0]}x{v['processed_size'][1]} "
    f"(every {v['frame_stride']} frame(s)); corrupted frames skipped: {v['corrupted_frames']}.  \n"
    f"**Detector FPS:** {s['performance']['detector_fps']} · **Peak GPU memory:** "
    f"{s['performance']['peak_gpu_memory_mb'] or 'n/a (CPU)'} MB · **Model:** `{s.get('model', {}).get('path', 'n/a')}`"
)

st.subheader("Confirmed defects")
cols = ["defect_id", "track_id", "damage_class", "damage_class_name", "confidence", "severity",
        "first_seen_timestamp", "last_seen_timestamp", "total_track_frames", "gps_status"]
st.dataframe(run.defects[cols], hide_index=True, width="stretch")
if run.tracks is not None:
    with st.expander("All tracks, including unconfirmed (audit of the five-frame rule)"):
        st.dataframe(run.tracks, hide_index=True, width="stretch")

import tempfile
from pathlib import Path

import cv2
import streamlit as st

from app_pages.ui import header
from roadscan.app_support import calibration_status, find_weights, outputs_dir
from roadscan.config import DEFAULT_CALIBRATION, PROJECT_ROOT, load_config
from roadscan.errors import RoadScanError
from roadscan.models.detector import YoloDetector, inspect_model
from roadscan.models.gps import load_gps_log
from roadscan.pipeline.calibration import load_calibration
from roadscan.pipeline.preprocessing import Preprocessor, roi_top, side_by_side
from roadscan.pipeline.runner import VideoAnalyzer
from roadscan.pipeline.video_reader import read_metadata
from roadscan.utils.file_manager import safe_stem
from roadscan.utils.validation import VIDEO_EXTENSIONS

UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"


@st.cache_resource(show_spinner="Loading the detection model ...")
def get_detector(weights: str, mtime: float, device: str | None, class_map: tuple):
    cfg = load_config()
    cfg.detector.weights, cfg.detector.device, cfg.detector.class_map = weights, device, dict(class_map)
    return YoloDetector(cfg.detector)


def save_upload(upload, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{safe_stem(upload.name)}{Path(upload.name).suffix.lower()}"
    with open(dest, "wb") as fh:
        fh.write(upload.getbuffer())
    return dest


header("Video Analysis", "Upload a dashcam video (and its GPS log), choose a trained model, and process it.")

cfg = load_config()
weights = find_weights()
if not weights:
    st.error("**Model not trained / not found.** Processing is unavailable until trained RoadScan weights exist "
             "in `weights/` (see Dashboard and README). RoadScan never substitutes generic detections.")
    st.stop()

with st.form("analysis"):
    c1, c2 = st.columns(2)
    video = c1.file_uploader("Dashcam video", type=[e.lstrip(".") for e in sorted(VIDEO_EXTENSIONS)])
    gps = c2.file_uploader("GPS log (optional, .csv or .gpx)", type=["csv", "gpx"])
    labels = [str(w.relative_to(PROJECT_ROOT)) if w.is_relative_to(PROJECT_ROOT) else str(w) for w in weights]
    default = labels.index(cfg.detector.weights) if cfg.detector.weights in labels else 0
    model_choice = st.selectbox("Trained model", labels, index=default)
    c3, c4, c5 = st.columns(3)
    conf = c3.slider("Confidence threshold", 0.05, 0.90, float(cfg.detector.conf), 0.05)
    stride = c4.number_input("Process every Nth frame", 1, 10, int(cfg.tracking.frame_stride))
    min_frames = c5.number_input("Frames to confirm a defect", 1, 30, int(cfg.tracking.min_track_frames))
    c6, c7, c8 = st.columns(3)
    device = c6.selectbox("Device", ["auto", "cpu", "0"], help="auto = GPU if available")
    max_width = c7.selectbox("Max processing width", [1280, 960, 1920, 640], index=0)
    clahe = c8.checkbox("CLAHE + bilateral preprocessing", value=cfg.preprocess.clahe)
    c9, c10 = st.columns(2)
    live_preview = c9.checkbox("Show live detections while processing", value=True,
                               help="Shows each annotated frame as it is processed (real-time view)")
    preview_every = int(c10.number_input("Live view: show every Nth frame", 1, 10, 1,
                                         help="Raise this if the live view slows processing down"))
    with st.expander("GPS synchronisation"):
        video_start = st.text_input("Video start time (ISO-8601, optional)", placeholder="2026-12-03T10:15:00+05:00",
                                    help="Needed when the GPS log has clock times and the video has no creation time")
        offset = st.number_input("Time offset (s) added to video time", value=float(cfg.geotag.time_offset_s), step=0.5)
    cal_upload = st.file_uploader("Calibration file (optional, else config/calibration.yaml)", type=["yaml", "yml"])
    submitted = st.form_submit_button("Start processing", type="primary")

ok, msg = calibration_status()
(st.success if ok else st.warning)(f"Calibration: {msg}")

if submitted:
    if video is None:
        st.error("Please upload a dashcam video.")
        st.stop()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    session_dir = Path(tempfile.mkdtemp(prefix="upload_", dir=UPLOAD_DIR))
    try:
        video_path = save_upload(video, session_dir)
        meta = read_metadata(video_path)
        st.write(f"**{video.name}**: {meta.width}x{meta.height}, {meta.fps:.2f} fps, {meta.frame_count} frames, "
                 f"{meta.duration_s:.1f} s, codec {meta.codec}" + (f", recorded {meta.creation_time}" if meta.creation_time else ""))
        gps_log = None
        if gps is not None:
            gps_log = load_gps_log(save_upload(gps, session_dir), cfg.geotag.max_speed_kmh, cfg.geotag.max_accuracy_m)
            st.write(f"GPS log: {len(gps_log)} valid fixes" + (f" - {'; '.join(gps_log.notes)}" if gps_log.notes else ""))
        calibration = load_calibration(save_upload(cal_upload, session_dir) if cal_upload else DEFAULT_CALIBRATION)

        overrides = {"detector": {"weights": model_choice, "conf": conf, "device": None if device == "auto" else device},
                     "tracking": {"frame_stride": int(stride), "min_track_frames": int(min_frames)},
                     "preprocess": {"max_width": int(max_width), "clahe": clahe, "bilateral": clahe},
                     "geotag": {"time_offset_s": float(offset)}}
        run_cfg = load_config(overrides=overrides)
        wpath = PROJECT_ROOT / model_choice if not Path(model_choice).is_absolute() else Path(model_choice)
        info = inspect_model(wpath, run_cfg.detector.class_map)
        if not info.usable:
            st.error(f"Model unavailable: {info.message}")
            st.stop()
        detector = get_detector(str(wpath), wpath.stat().st_mtime, run_cfg.detector.device,
                                tuple(sorted(run_cfg.detector.class_map.items())))
        detector.cfg = run_cfg.detector  # current confidence / IoU / device for this run

        bar = st.progress(0.0, text="Starting ...")
        live = st.empty()
        live_view = st.empty() if live_preview else None

        def progress(done: int, total: int, stats) -> None:
            if done % 5 and done != total:
                return
            bar.progress(min(1.0, done / total) if total else 0.0, text=f"Frame {done}/{total or '?'}")
            live.markdown(f"Confirmed defects: **{stats.confirmed_defects}** · unconfirmed tracks: "
                          f"{stats.unconfirmed_tracks} · active tracks: {stats.active_tracks}")

        analyzer = VideoAnalyzer(run_cfg, detector, calibration, gps_log, model_info={k: v for k, v in info.__dict__.items()})
        def show_frame(image, stats, frame_index: int, timestamp_s: float) -> None:
            if live_view is not None and (frame_index % preview_every == 0):
                live_view.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                                caption=f"Live: frame {frame_index}, {timestamp_s:.1f} s", width="stretch")

        result = analyzer.run(video_path, outputs_dir=outputs_dir(run_cfg), video_start=video_start or None,
                              progress=progress, on_frame=show_frame if live_preview else None)
        st.session_state["run_id"] = result.paths.run_id
        st.cache_data.clear()
        if result.status == "completed":
            bar.progress(1.0, text="Done")
            st.success(f"Processed: **{result.summary['total_unique_defects']}** unique defects. "
                       "Open **Detection Results**, **Severity Analysis**, **Interactive Map** or **Reports**.")
        else:
            st.error(f"Processing {result.status}: {result.error}. Partial results were saved.")
        for w in result.warnings:
            st.caption(f"⚠ {w}")
    except RoadScanError as exc:
        st.error(str(exc))
    except Exception as exc:  # noqa: BLE001 - never hide errors from the user
        st.exception(exc)

st.divider()
st.subheader("Preprocessing preview")
st.caption("Compare an original frame with the preprocessed frame the detector sees (and the road ROI line).")
prev = st.file_uploader("Video for preview", type=[e.lstrip(".") for e in sorted(VIDEO_EXTENSIONS)], key="preview")
if prev is not None:
    p = save_upload(prev, UPLOAD_DIR / "preview")
    t = st.slider("Time (s)", 0.0, max(0.0, read_metadata(p).duration_s - 0.1), 0.0)
    cap = cv2.VideoCapture(str(p))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok_read, frame = cap.read()
    cap.release()
    if ok_read:
        if frame.shape[1] > cfg.preprocess.max_width:
            s = cfg.preprocess.max_width / frame.shape[1]
            frame = cv2.resize(frame, (int(frame.shape[1] * s), int(frame.shape[0] * s)))
        cal = load_calibration(DEFAULT_CALIBRATION)
        top = roi_top(frame.shape[0], cfg.preprocess.horizon_frac, cal.horizon_y if cal else None)
        st.image(cv2.cvtColor(side_by_side(frame, Preprocessor(cfg.preprocess).enhance(frame), top), cv2.COLOR_BGR2RGB))
    else:
        st.error("Could not read a frame at that time.")

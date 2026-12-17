"""End-to-end video analysis: the single entry point used by the CLI and the Streamlit app.

    video -> frames (sampling, resize) -> preprocessing -> YOLO11 + ByteTrack
          -> five-frame confirmation / once-only counting -> BEV severity
          -> GPS geotagging -> annotated video + HUD, CSV, summary, map

Outputs are always written, even if processing is interrupted (partial results
are marked ``status: interrupted``) or fails part-way (``status: failed``).
"""

from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import pandas as pd

from roadscan import __version__
from roadscan.config import RoadScanConfig
from roadscan.errors import CalibrationError, ProcessingInterrupted
from roadscan.models.gps import GPSLog
from roadscan.models.severity import SeverityEstimator
from roadscan.pipeline.calibration import Calibration
from roadscan.pipeline.detection_pipeline import Detector, FrameDetector
from roadscan.pipeline.defect_merge import merge_defects
from roadscan.pipeline.geotagging import locate, make_clock
from roadscan.pipeline.preprocessing import Preprocessor, roi_top
from roadscan.pipeline.report_generator import build_summary, defects_dataframe, tracks_dataframe, write_reports
from roadscan.pipeline.tracking_pipeline import TrackingStage
from roadscan.pipeline.video_reader import VideoReader
from roadscan.utils.file_manager import RunPaths, make_run_paths
from roadscan.utils.logging import add_file_handler, get_logger, remove_handler
from roadscan.visualization.annotations import draw_hud, draw_roi_line, draw_track
from roadscan.visualization.map_visualization import save_map

log = get_logger(__name__)

ProgressFn = Callable[[int, int, object], None]


@dataclass
class AnalysisResult:
    status: str                      # completed | interrupted | failed
    summary: dict
    defects: pd.DataFrame
    tracks: pd.DataFrame
    paths: RunPaths
    error: str | None = None
    warnings: list[str] = field(default_factory=list)


def find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return None


def to_browser_mp4(src: Path, dst: Path) -> bool:
    """Re-encode to H.264 (yuv420p, faststart) so browsers / Streamlit can play it."""
    exe = find_ffmpeg()
    if not exe:
        return False
    cmd = [exe, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=3600)
        return dst.exists() and dst.stat().st_size > 0
    except (subprocess.SubprocessError, OSError) as exc:
        log.warning("ffmpeg re-encode failed (%s); keeping the OpenCV mp4v file", exc)
        return False


def _gpu_memory_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 1e6, 1)
    except Exception:  # noqa: BLE001
        pass
    return None


class VideoAnalyzer:
    def __init__(self, cfg: RoadScanConfig, detector: Detector, calibration: Calibration | None = None,
                 gps_log: GPSLog | None = None, model_info: dict | None = None):
        self.cfg = cfg
        self.detector = detector
        self.calibration = calibration
        self.gps_log = gps_log
        self.model_info = model_info or {}

    def run(self, video_path: str | Path, outputs_dir: str | Path | None = None, run_id: str | None = None,
            video_start: str | None = None, progress: ProgressFn | None = None,
            should_stop: Callable[[], bool] | None = None,
            on_frame: Callable[..., None] | None = None) -> AnalysisResult:
        """Process a video. ``on_frame(image, stats, frame_index, timestamp_s)``, if given, receives each
        annotated frame as it is produced (live preview in the app or an OpenCV window)."""
        cfg = self.cfg
        video_path = Path(video_path)
        reader = VideoReader(video_path, stride=cfg.tracking.frame_stride, max_width=cfg.preprocess.max_width)
        meta = reader.metadata
        paths = make_run_paths(outputs_dir or cfg.output.outputs_dir, video_path.name, run_id)
        handler = add_file_handler(paths.log)
        warnings: list[str] = []
        width, height = reader.output_size
        log.info("Analysing %s (%dx%d @ %.2f fps, %d frames, stride %d -> %dx%d)", video_path.name, meta.width,
                 meta.height, meta.fps, meta.frame_count, reader.stride, width, height)

        # Calibration for the processed frame size. Without it, severity = NOT MEASURED.
        calibration, calibration_status = None, "not calibrated (severity reported as NOT MEASURED)"
        if self.calibration is not None:
            try:
                calibration = self.calibration.scaled_to(width, height)
                calibration_status = "calibrated"
            except CalibrationError as exc:
                calibration_status = f"calibration not usable: {exc}"
                warnings.append(calibration_status)
        if calibration is None:
            warnings.append("No usable camera calibration - all severities are NOT MEASURED.")

        top = roi_top(height, cfg.preprocess.horizon_frac, calibration.horizon_y if calibration else None)
        pre = Preprocessor(cfg.preprocess)
        bottom = int(round(height * cfg.preprocess.roi_bottom_frac)) if cfg.preprocess.roi_bottom_frac < 1.0 else None
        frame_detector = FrameDetector(self.detector, pre, top, cfg.preprocess.crop_to_roi, bottom)
        stage = TrackingStage(cfg, SeverityEstimator(cfg.severity, calibration))
        self.detector.reset_tracker()

        writer = None
        if cfg.output.write_video:
            writer = cv2.VideoWriter(str(paths.video_raw), cv2.VideoWriter_fourcc(*cfg.output.video_fourcc),
                                     reader.output_fps, (width, height))
            if not writer.isOpened():
                warnings.append("Could not open the video writer - annotated video not saved.")
                writer = None

        status, error = "completed", None
        reraise: BaseException | None = None
        processed, det_time = 0, 0.0
        last_index, last_t = 0, 0.0
        start = time.perf_counter()
        try:
            for frame in reader:
                if should_stop is not None and should_stop():
                    raise ProcessingInterrupted("stopped by user")
                t0 = time.perf_counter()
                detections = frame_detector(frame.image, frame.index, frame.timestamp_s)
                det_time += time.perf_counter() - t0
                seen = stage.update(detections, frame.image)
                processed += 1
                last_index, last_t = frame.index, frame.timestamp_s
                if writer is not None or on_frame is not None:
                    canvas = frame.image.copy()
                    draw_roi_line(canvas, top)
                    for track in seen:
                        if track.confirmed or cfg.output.draw_unconfirmed:
                            draw_track(canvas, track, cfg.tracking.min_track_frames)
                    if cfg.output.draw_hud:
                        draw_hud(canvas, stage.tracker.stats(), frame.index, frame.timestamp_s)
                    if writer is not None:
                        writer.write(canvas)
                    if on_frame is not None:
                        on_frame(canvas, stage.tracker.stats(), frame.index, frame.timestamp_s)
                if progress is not None:
                    progress(processed, reader.expected_frames, stage.tracker.stats())
        except (ProcessingInterrupted, KeyboardInterrupt) as exc:
            status, error = "interrupted", f"processing interrupted ({exc or 'Ctrl+C'}); partial results saved"
            log.warning(error)
        except Exception as exc:  # noqa: BLE001 - always save what was processed, then report
            status, error = "failed", f"{type(exc).__name__}: {exc}"
            log.exception("Processing failed at frame %d", last_index)
        except BaseException as exc:  # e.g. the Streamlit app stopping or rerunning the script
            status, error = "interrupted", f"processing interrupted ({type(exc).__name__}); partial results saved"
            reraise = exc
        finally:
            if writer is not None:
                writer.release()
        elapsed = time.perf_counter() - start

        stage.finalize()
        confirmed = stage.tracker.confirmed
        crops_dir = paths.defects_csv.parent / f"{paths.run_id}_crops"
        for t in confirmed:  # the image region each severity was measured on (shown in the app)
            if t.best_crop is not None and t.best_crop.size:
                crops_dir.mkdir(exist_ok=True)
                cv2.imwrite(str(crops_dir / f"defect_{t.defect_id:04d}.jpg"), t.best_crop)
            t.best_crop = None
        clock = make_clock(self.gps_log, cfg.geotag.time_offset_s, video_start, meta.creation_time)
        fixes = {t.track_id: locate(self.gps_log, clock, t.best_time_s, cfg.geotag.max_gap_s) for t in confirmed}
        if self.gps_log is None:
            warnings.append("No GPS log supplied - defects have no coordinates (gps_status = no_gps_log).")
        elif clock.method == "none":
            warnings.append("GPS log has absolute times but the video start time is unknown; "
                            "give --video-start (or set the start time in the app).")
        defects = defects_dataframe(confirmed, fixes, (width, height), cfg.severity.relative_size_pct)
        if cfg.tracking.merge_gap_s > 0 and not defects.empty:
            before = len(defects)
            defects = merge_defects(defects, cfg.tracking.merge_gap_s, cfg.tracking.merge_crack_classes)
            if len(defects) < before:
                warnings.append(f"{before - len(defects)} defect(s) merged into neighbouring ones "
                                f"(tracking.merge_gap_s = {cfg.tracking.merge_gap_s:g} s); "
                                "the video HUD shows the counts before merging.")
        tracks = tracks_dataframe(list(stage.tracker.tracks.values()))
        if stage.used_fallback:
            warnings.append("Detector returned no track IDs for some detections; IoU fallback association was used.")
        low_consistency = [t.defect_id for t in confirmed if t.class_consistency < cfg.tracking.class_consistency_warn]
        if low_consistency:
            warnings.append(f"Class changed often within defects {low_consistency} (majority class reported).")
        if reader.corrupted_frames:
            warnings.append(f"{reader.corrupted_frames} unreadable frame(s) skipped.")
        if getattr(self.detector, "on_cpu_fallback", False):
            warnings.append("GPU ran out of memory; inference continued on the CPU.")

        browser_ok = False
        if paths.video_raw.exists():
            if cfg.output.browser_friendly_video and processed:
                browser_ok = to_browser_mp4(paths.video_raw, paths.video)
            if browser_ok:
                paths.video_raw.unlink(missing_ok=True)
            else:
                paths.video_raw.replace(paths.video)
        map_saved = save_map(defects, paths.map_html) if not defects.empty else False

        meta_block = {
            "roadscan_version": __version__,
            "run_id": paths.run_id,
            "created": datetime.now().isoformat(timespec="seconds"),
            "status": status,
            "error": error,
            "video": {"name": video_path.name, **meta.to_dict(), "processed_size": [width, height],
                      "frame_stride": reader.stride, "frames_processed": processed,
                      "last_frame_index": last_index, "last_timestamp_s": round(last_t, 3),
                      "corrupted_frames": reader.corrupted_frames},
            "model": self.model_info,
            "calibration": {"status": calibration_status, **(calibration.to_dict() if calibration else {})},
            "gps": {**(self.gps_log.summary() if self.gps_log else {"source": None}),
                    "sync_method": clock.method, "time_offset_s": cfg.geotag.time_offset_s,
                    "video_start": video_start or meta.creation_time},
            "performance": {
                "processing_time_s": round(elapsed, 2),
                "average_fps": round(processed / elapsed, 2) if elapsed > 0 else None,
                "detector_fps": round(processed / det_time, 2) if det_time > 0 else None,
                "peak_gpu_memory_mb": _gpu_memory_mb(),
            },
            "roi_top_px": top,
            "filtered_above_horizon": frame_detector.filtered_above_horizon,
            "outputs": {"annotated_video": str(paths.video) if paths.video.exists() else None,
                        "browser_playable_video": browser_ok, "map": str(paths.map_html) if map_saved else None,
                        "defects_csv": str(paths.defects_csv), "tracks_csv": str(paths.tracks_csv)},
            "config": cfg.to_dict(),
            "warnings": warnings,
        }
        summary = build_summary(defects, stage.tracker.stats(), meta_block)
        write_reports(defects, tracks if cfg.output.save_tracks_csv else None, summary, paths)
        log.info("Run %s %s: %d unique defects (%d unconfirmed tracks) in %.1fs", paths.run_id, status,
                 summary["total_unique_defects"], summary["tracking"]["unconfirmed_tracks"], elapsed)
        remove_handler(handler)
        if reraise is not None:
            raise reraise
        return AnalysisResult(status, summary, defects, tracks, paths, error, warnings)

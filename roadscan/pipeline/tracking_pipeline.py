"""Tracking stage: track IDs -> defects, plus severity on the best observation."""

from __future__ import annotations

import numpy as np

from roadscan.config import RoadScanConfig
from roadscan.models.detector import Detection
from roadscan.models.severity import SeverityEstimator
from roadscan.models.tracker import DefectTracker, IoUTracker, Track


class TrackingStage:
    """Feeds detections to :class:`DefectTracker` and keeps severity up to date.

    ByteTrack IDs from the detector are used directly. If a detector returns
    detections without IDs (e.g. Faster R-CNN), :class:`IoUTracker` assigns them.
    Severity is (re)measured on a confirmed track whenever its largest box - the
    observation closest to the camera - changes.
    """

    def __init__(self, cfg: RoadScanConfig, severity: SeverityEstimator):
        self.cfg = cfg
        self.severity = severity
        self.tracker = DefectTracker(
            min_track_frames=cfg.tracking.min_track_frames,
            max_missed_frames=cfg.tracking.max_missed_frames,
            crop_padding=cfg.severity.crop_padding_px,
        )
        self.fallback = IoUTracker(cfg.tracking.iou_match_threshold, cfg.tracking.max_missed_frames)
        self.used_fallback = False
        self._detector_tracks = False

    def update(self, detections: list[Detection], frame: np.ndarray) -> list[Track]:
        if any(d.track_id is not None for d in detections):
            self._detector_tracks = True
        if self._detector_tracks:
            # The detector numbers its own tracks; a second set of IDs would collide with them.
            detections = [d for d in detections if d.track_id is not None]
        elif detections or self.used_fallback:
            # Called on empty frames too, so that old tracks expire after max_missed_frames.
            self.used_fallback = True
            self.fallback.assign(detections)
        seen = self.tracker.update(detections, frame)
        for track in seen:
            if track.confirmed and track._severity_frame != track.best_frame:
                self.assess(track)
        return seen

    def assess(self, track: Track) -> None:
        track.severity = self.severity.assess(track.class_code, track.best_xyxy, track.best_crop, track.best_crop_origin)
        track._severity_frame = track.best_frame

    def finalize(self) -> None:
        for track in self.tracker.confirmed:
            if track.severity is None or track._severity_frame != track.best_frame:
                self.assess(track)
        for track in self.tracker.unconfirmed:
            track.best_crop = None  # free memory; confirmed crops are saved by the runner

"""Defect tracking state, the five-frame confirmation rule and once-only counting.

ByteTrack (inside Ultralytics) associates detections between frames and gives
each one a track ID. :class:`DefectTracker` turns those IDs into *defects*:

* every observation is stored in the track's history;
* the class is the confidence-weighted majority vote over the history, and the
  share of the winning class is kept as ``class_consistency``;
* a track is **confirmed** once it has been seen in at least ``min_track_frames``
  processed frames; at that moment, and only then, it receives a ``defect_id``,
  so each physical defect is counted exactly once;
* tracks that never reach the threshold stay **unconfirmed** (grey dashed boxes)
  and never enter the defect count;
* the largest box of the track (the defect closest to the camera) is kept,
  together with an image crop, for severity measurement and geotagging.

:class:`IoUTracker` is a simple fallback that assigns track IDs by IoU when a
detector provides none (for example the Faster R-CNN baseline).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from roadscan.classes import CLASS_CODES, CLASS_NAMES, Severity
from roadscan.models.detector import Detection
from roadscan.utils.helpers import box_area, iou_matrix


@dataclass
class Observation:
    frame_index: int
    timestamp_s: float
    class_id: int
    confidence: float
    xyxy: tuple[float, float, float, float]


@dataclass
class Track:
    track_id: int
    first_frame: int
    first_seen_s: float
    last_frame: int = -1
    last_seen_s: float = 0.0
    history: list[Observation] = field(default_factory=list)
    class_scores: Counter = field(default_factory=Counter)
    defect_id: int | None = None
    confirmed_at_frame: int | None = None
    best_xyxy: tuple[float, float, float, float] | None = None
    best_area: float = 0.0
    best_frame: int | None = None
    best_time_s: float | None = None
    best_crop: np.ndarray | None = field(default=None, repr=False)
    best_crop_origin: tuple[int, int] = (0, 0)
    severity: object | None = None  # SeverityResult, set by the pipeline
    _severity_frame: int | None = field(default=None, repr=False)

    @property
    def frames_seen(self) -> int:
        return len(self.history)

    @property
    def confirmed(self) -> bool:
        return self.defect_id is not None

    @property
    def class_id(self) -> int:
        return self.class_scores.most_common(1)[0][0]

    @property
    def class_code(self) -> str:
        return CLASS_CODES[self.class_id]

    @property
    def class_name(self) -> str:
        return CLASS_NAMES[self.class_code]

    @property
    def class_consistency(self) -> float:
        total = sum(self.class_scores.values())
        return self.class_scores[self.class_id] / total if total else 0.0

    @property
    def mean_confidence(self) -> float:
        return float(np.mean([o.confidence for o in self.history])) if self.history else 0.0

    @property
    def max_confidence(self) -> float:
        return float(max((o.confidence for o in self.history), default=0.0))

    @property
    def last_xyxy(self) -> tuple[float, float, float, float]:
        return self.history[-1].xyxy

    @property
    def last_confidence(self) -> float:
        return self.history[-1].confidence

    @property
    def severity_grade(self) -> Severity:
        return getattr(self.severity, "severity", Severity.UNMEASURED) if self.severity is not None else Severity.UNMEASURED


@dataclass
class TrackerStats:
    total_detections: int = 0
    detections_without_track: int = 0
    active_tracks: int = 0
    confirmed_defects: int = 0
    unconfirmed_tracks: int = 0
    total_tracks: int = 0
    unique_by_class: dict[str, int] = field(default_factory=dict)
    by_severity: dict[str, int] = field(default_factory=dict)


class DefectTracker:
    def __init__(self, min_track_frames: int = 5, max_missed_frames: int = 30, crop_padding: int = 4,
                 on_confirm: Callable[[Track], None] | None = None):
        if min_track_frames < 1:
            raise ValueError("min_track_frames must be >= 1")
        self.min_track_frames = min_track_frames
        self.max_missed_frames = max_missed_frames
        self.crop_padding = crop_padding
        self.on_confirm = on_confirm
        self.tracks: dict[int, Track] = {}
        self._next_defect_id = 1
        self._frame_counter = 0  # processed frames
        self._last_processed: dict[int, int] = {}
        self.total_detections = 0
        self.detections_without_track = 0

    def update(self, detections: list[Detection], frame_image: np.ndarray | None = None) -> list[Track]:
        """Add one processed frame's detections. Returns the tracks seen in this frame."""
        self._frame_counter += 1
        self.total_detections += len(detections)
        seen: list[Track] = []
        for det in detections:
            if det.track_id is None:
                self.detections_without_track += 1
                continue
            track = self.tracks.get(det.track_id)
            if track is None:
                track = Track(track_id=det.track_id, first_frame=det.frame_index, first_seen_s=det.timestamp_s)
                self.tracks[det.track_id] = track
            elif self._last_processed.get(det.track_id) == self._frame_counter:
                continue  # never count two boxes of one track in the same frame
            self._last_processed[det.track_id] = self._frame_counter
            track.history.append(Observation(det.frame_index, det.timestamp_s, det.class_id, det.confidence, det.xyxy))
            track.class_scores[det.class_id] += det.confidence
            track.last_frame, track.last_seen_s = det.frame_index, det.timestamp_s
            area = box_area(det.xyxy)
            if area > track.best_area:
                track.best_area, track.best_xyxy = area, det.xyxy
                track.best_frame, track.best_time_s = det.frame_index, det.timestamp_s
                if frame_image is not None:
                    track.best_crop, track.best_crop_origin = self._crop(frame_image, det.xyxy)
            if track.defect_id is None and track.frames_seen >= self.min_track_frames:
                track.defect_id = self._next_defect_id
                track.confirmed_at_frame = det.frame_index
                self._next_defect_id += 1
                if self.on_confirm:
                    self.on_confirm(track)
            seen.append(track)
        return seen

    def _crop(self, image: np.ndarray, xyxy) -> tuple[np.ndarray, tuple[int, int]]:
        h, w = image.shape[:2]
        p = self.crop_padding
        x1, y1 = max(0, int(xyxy[0]) - p), max(0, int(xyxy[1]) - p)
        x2, y2 = min(w, int(np.ceil(xyxy[2])) + p), min(h, int(np.ceil(xyxy[3])) + p)
        return image[y1:y2, x1:x2].copy(), (x1, y1)

    def is_active(self, track: Track) -> bool:
        last = self._last_processed.get(track.track_id, -10**9)
        return self._frame_counter - last <= self.max_missed_frames

    @property
    def confirmed(self) -> list[Track]:
        return sorted((t for t in self.tracks.values() if t.confirmed), key=lambda t: t.defect_id)

    @property
    def unconfirmed(self) -> list[Track]:
        return [t for t in self.tracks.values() if not t.confirmed]

    def stats(self) -> TrackerStats:
        confirmed = self.confirmed
        by_class = Counter(t.class_code for t in confirmed)
        by_sev = Counter(t.severity_grade.value for t in confirmed)
        return TrackerStats(
            total_detections=self.total_detections,
            detections_without_track=self.detections_without_track,
            active_tracks=sum(1 for t in self.tracks.values() if self.is_active(t)),
            confirmed_defects=len(confirmed),
            unconfirmed_tracks=len(self.tracks) - len(confirmed),
            total_tracks=len(self.tracks),
            unique_by_class={c: by_class.get(c, 0) for c in CLASS_CODES},
            by_severity={s.value: by_sev.get(s.value, 0) for s in (*Severity.graded(), Severity.UNMEASURED)},
        )


class IoUTracker:
    """Greedy IoU association that assigns track IDs to detections lacking them."""

    def __init__(self, iou_threshold: float = 0.3, max_missed_frames: int = 30):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed_frames
        self._tracks: dict[int, tuple[tuple[float, ...], int]] = {}  # id -> (box, last processed frame)
        self._next_id = 1
        self._frame = 0

    def assign(self, detections: list[Detection]) -> list[Detection]:
        self._frame += 1
        self._tracks = {k: v for k, v in self._tracks.items() if self._frame - v[1] <= self.max_missed}
        ids = list(self._tracks)
        if ids and detections:
            ious = iou_matrix(np.array([d.xyxy for d in detections]), np.array([self._tracks[i][0] for i in ids]))
        else:
            ious = np.zeros((len(detections), len(ids)))
        used_tracks: set[int] = set()
        order = np.argsort(-ious.max(axis=1)) if ious.size else range(len(detections))
        for di in order:
            det = detections[di]
            best, best_iou = None, self.iou_threshold
            for ti, tid in enumerate(ids):
                if tid not in used_tracks and ious[di, ti] >= best_iou:
                    best, best_iou = tid, ious[di, ti]
            if best is None:
                best = self._next_id
                self._next_id += 1
            used_tracks.add(best)
            det.track_id = best
            self._tracks[best] = (det.xyxy, self._frame)
        return detections

"""Per-frame detection: preprocessing, road ROI crop, detector call, horizon filtering."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from roadscan.models.detector import Detection
from roadscan.pipeline.preprocessing import Preprocessor


class Detector(Protocol):
    def detect(self, image: np.ndarray, frame_index: int = 0, timestamp_s: float = 0.0,
               track: bool = True, y_offset: int = 0) -> list[Detection]: ...

    def reset_tracker(self) -> None: ...


class FrameDetector:
    """Runs the detector on the road region below the horizon of each frame.

    Boxes are returned in full-frame pixel coordinates. Boxes whose bottom edge is
    above the road ROI (sky, buildings, other vehicles' roofs) are discarded.
    """

    def __init__(self, detector: Detector, preprocessor: Preprocessor, roi_top: int, crop_to_roi: bool = True,
                 roi_bottom: int | None = None):
        self.detector = detector
        self.pre = preprocessor
        self.roi_top = int(roi_top)
        self.crop_to_roi = crop_to_roi
        # Rows from roi_bottom down (bonnet, dashboard) are never shown to the detector.
        self.roi_bottom = None if roi_bottom is None else int(roi_bottom)
        self.filtered_above_horizon = 0

    def __call__(self, image: np.ndarray, frame_index: int, timestamp_s: float) -> list[Detection]:
        model_input = self.pre.detector_input(image)
        if self.roi_bottom is not None and self.roi_top + 32 < self.roi_bottom < model_input.shape[0]:
            model_input = model_input[:self.roi_bottom]
        offset = 0
        if self.crop_to_roi and 0 < self.roi_top < model_input.shape[0] - 32:
            model_input = model_input[self.roi_top:]
            offset = self.roi_top
        detections = self.detector.detect(model_input, frame_index=frame_index, timestamp_s=timestamp_s,
                                          track=True, y_offset=offset)
        kept = [d for d in detections if d.xyxy[3] > self.roi_top]
        self.filtered_above_horizon += len(detections) - len(kept)
        return kept

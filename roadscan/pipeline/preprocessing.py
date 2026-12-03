"""Frame preprocessing: CLAHE, bilateral filtering and the road region of interest.

CLAHE (on the L channel of LAB) lifts local contrast under glare and shade.
Bilateral filtering removes sensor noise while keeping edges; its kernel is kept
small by default because a strong blur would erase thin cracks. Both are
configurable, and :func:`side_by_side` produces an original-vs-processed
comparison so the effect can be checked on real footage.
"""

from __future__ import annotations

import cv2
import numpy as np

from roadscan.config import PreprocessConfig


class Preprocessor:
    def __init__(self, cfg: PreprocessConfig):
        self.cfg = cfg
        self._clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip_limit, tileGridSize=(cfg.clahe_tile_grid, cfg.clahe_tile_grid))

    def enhance(self, frame: np.ndarray) -> np.ndarray:
        out = frame
        if self.cfg.clahe:
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            out = cv2.cvtColor(cv2.merge((self._clahe.apply(l_chan), a_chan, b_chan)), cv2.COLOR_LAB2BGR)
        if self.cfg.bilateral and self.cfg.bilateral_diameter > 0:
            out = cv2.bilateralFilter(out, self.cfg.bilateral_diameter, self.cfg.bilateral_sigma_color, self.cfg.bilateral_sigma_space)
        return out

    def detector_input(self, frame: np.ndarray) -> np.ndarray:
        return self.enhance(frame) if self.cfg.enhance_for_detection else frame


def roi_top(height: int, horizon_frac: float, horizon_y: int | None = None) -> int:
    """First pixel row of the road region of interest."""
    y = horizon_y if horizon_y is not None else int(round(height * horizon_frac))
    return int(np.clip(y, 0, height - 1))


def side_by_side(original: np.ndarray, processed: np.ndarray, horizon_y: int | None = None) -> np.ndarray:
    """Original and preprocessed frames next to each other, labelled, with the ROI line."""
    a, b = original.copy(), processed.copy()
    for img, label in ((a, "Original"), (b, "Preprocessed (CLAHE + bilateral)")):
        cv2.rectangle(img, (0, 0), (min(img.shape[1], 12 + 11 * len(label)), 30), (20, 20, 20), -1)
        cv2.putText(img, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if horizon_y is not None:
            cv2.line(img, (0, horizon_y), (img.shape[1], horizon_y), (0, 220, 255), 2)
            cv2.putText(img, "road ROI below", (8, max(45, horizon_y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)
    return np.hstack([a, b])

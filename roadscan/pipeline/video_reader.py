"""OpenCV video reading with metadata, frame sampling and corrupted-frame handling."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from roadscan.errors import CorruptedVideoError
from roadscan.utils.logging import get_logger
from roadscan.utils.validation import VIDEO_EXTENSIONS, require_file

log = get_logger(__name__)

MAX_CONSECUTIVE_FAILURES = 30


@dataclass
class VideoMetadata:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration_s: float
    codec: str
    creation_time: str | None  # ISO-8601 from the container, if present

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Frame:
    index: int          # index in the original video
    timestamp_s: float  # seconds from the start of the video
    image: np.ndarray   # BGR, possibly resized


def _ffprobe_creation_time(path: Path) -> str | None:
    exe = shutil.which("ffprobe")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            capture_output=True, text=True, timeout=20, check=False,
        )
        info = json.loads(out.stdout or "{}")
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None
    tags = (info.get("format") or {}).get("tags") or {}
    value = tags.get("creation_time")
    if not value:
        for stream in info.get("streams", []):
            value = (stream.get("tags") or {}).get("creation_time")
            if value:
                break
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).isoformat()
    except ValueError:
        return None


def read_metadata(path: str | Path) -> VideoMetadata:
    """Open a video and read fps, resolution, duration, codec and creation time."""
    path = require_file(path, "video", VIDEO_EXTENSIONS)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise CorruptedVideoError(f"OpenCV cannot open '{path.name}'. The file may be corrupted or use an unsupported codec.")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise CorruptedVideoError(f"'{path.name}' opened but no frame could be decoded (corrupted or unsupported codec).")
        if width == 0 or height == 0:
            height, width = frame.shape[:2]
    finally:
        cap.release()
    if fps <= 0 or fps > 1000:
        log.warning("Video reports an invalid frame rate (%s); assuming 30 fps", fps)
        fps = 30.0
    codec = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00") or "unknown"
    return VideoMetadata(
        path=str(path), fps=fps, frame_count=count, width=width, height=height,
        duration_s=count / fps if count > 0 else 0.0, codec=codec,
        creation_time=_ffprobe_creation_time(path),
    )


class VideoReader:
    """Iterate over (optionally sampled and resized) frames of a video.

    * ``stride`` keeps every Nth frame (configurable frame sampling).
    * ``max_width`` downsizes large frames (memory and speed); aspect ratio is kept.
    * Frames that fail to decode are skipped and counted in ``corrupted_frames``;
      reading stops after many consecutive failures (truncated file).
    * Each frame carries its timestamp in seconds for GPS synchronisation.
    """

    def __init__(self, path: str | Path, stride: int = 1, max_width: int | None = None):
        self.metadata = read_metadata(path)
        self.path = Path(path)
        self.stride = max(1, int(stride))
        self.max_width = max_width
        self.corrupted_frames = 0
        self.frames_read = 0
        scale = 1.0
        if max_width and self.metadata.width > max_width:
            scale = max_width / self.metadata.width
        self.scale = scale
        self.output_size = (int(round(self.metadata.width * scale)), int(round(self.metadata.height * scale)))

    @property
    def output_fps(self) -> float:
        return self.metadata.fps / self.stride

    @property
    def expected_frames(self) -> int:
        n = self.metadata.frame_count
        return (n + self.stride - 1) // self.stride if n > 0 else 0

    def __iter__(self) -> Iterator[Frame]:
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise CorruptedVideoError(f"Cannot open '{self.path.name}'")
        index, failures = 0, 0
        try:
            while True:
                sampled = index % self.stride == 0
                if sampled:
                    ok, image = cap.read()
                    ok = ok and image is not None
                else:
                    ok, image = cap.grab(), None  # skip without decoding
                if not ok:
                    if self._past_end(index):
                        break
                    failures += 1
                    self.corrupted_frames += 1
                    if failures > MAX_CONSECUTIVE_FAILURES:
                        log.warning("Stopping after %d consecutive unreadable frames at frame %d", failures, index)
                        break
                    index += 1
                    continue
                failures = 0
                if not sampled:
                    index += 1
                    continue
                pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                # POS_MSEC is the time of the *next* frame on some backends; index/fps is
                # exact for constant-frame-rate video, so use it unless it is clearly off.
                t = index / self.metadata.fps
                if pos_ms and pos_ms > 0 and abs(pos_ms / 1000.0 - t) > 2.0:
                    t = pos_ms / 1000.0  # variable-frame-rate phone video
                if self.scale != 1.0:
                    image = cv2.resize(image, self.output_size, interpolation=cv2.INTER_AREA)
                self.frames_read += 1
                yield Frame(index=index, timestamp_s=t, image=image)
                index += 1
        finally:
            cap.release()

    def _past_end(self, index: int) -> bool:
        n = self.metadata.frame_count
        return n <= 0 or index >= n - 1

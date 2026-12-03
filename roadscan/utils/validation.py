"""Input validation with clear, user-facing error messages."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from roadscan.errors import InvalidFormatError, MissingFileError

VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm", ".mpg", ".mpeg", ".wmv", ".3gp"})
GPS_EXTENSIONS = frozenset({".csv", ".gpx"})
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
WEIGHT_EXTENSIONS = frozenset({".pt", ".pth"})


def require_file(path: str | Path, kind: str = "file", extensions: Iterable[str] | None = None) -> Path:
    """Return ``path`` as a Path, or raise a readable error if it is missing or the wrong type."""
    p = Path(path)
    if not p.exists():
        raise MissingFileError(f"{kind.capitalize()} not found: {p}")
    if not p.is_file():
        raise MissingFileError(f"{kind.capitalize()} path is not a file: {p}")
    if extensions is not None:
        allowed = {e.lower() for e in extensions}
        if p.suffix.lower() not in allowed:
            raise InvalidFormatError(
                f"Unsupported {kind} format '{p.suffix or '(none)'}' for {p.name}. "
                f"Supported: {', '.join(sorted(allowed))}"
            )
    return p


def require_dir(path: str | Path, kind: str = "directory") -> Path:
    p = Path(path)
    if not p.is_dir():
        raise MissingFileError(f"{kind.capitalize()} not found: {p}")
    return p


def validate_xyxy(box: Sequence[float], width: int | None = None, height: int | None = None) -> list[str]:
    """Return a list of problems with a pixel box (empty list = valid)."""
    problems: list[str] = []
    if len(box) != 4:
        return [f"expected 4 coordinates, got {len(box)}"]
    x1, y1, x2, y2 = (float(v) for v in box)
    if x2 <= x1:
        problems.append(f"xmax ({x2:g}) <= xmin ({x1:g})")
    if y2 <= y1:
        problems.append(f"ymax ({y2:g}) <= ymin ({y1:g})")
    if width is not None and (x1 < 0 or x2 > width):
        problems.append(f"x outside image width {width}")
    if height is not None and (y1 < 0 or y2 > height):
        problems.append(f"y outside image height {height}")
    return problems


def validate_yolo_row(values: Sequence[float], num_classes: int) -> list[str]:
    """Validate one ``class cx cy w h`` YOLO label row."""
    if len(values) != 5:
        return [f"expected 5 values, got {len(values)}"]
    cls, cx, cy, w, h = values
    problems = []
    if int(cls) != cls or not 0 <= int(cls) < num_classes:
        problems.append(f"class id {cls} outside 0..{num_classes - 1}")
    for name, v in (("cx", cx), ("cy", cy), ("w", w), ("h", h)):
        if not 0.0 <= v <= 1.0:
            problems.append(f"{name}={v} outside [0, 1]")
    if w <= 0 or h <= 0:
        problems.append("zero-size box")
    return problems

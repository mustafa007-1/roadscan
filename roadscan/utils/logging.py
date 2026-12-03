"""Consistent logging for scripts, the pipeline and the Streamlit app."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str = "roadscan", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    root = logging.getLogger("roadscan")
    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(_FORMAT, "%H:%M:%S"))
        root.addHandler(handler)
        root.setLevel(level)
        root.propagate = False
    return logger


def add_file_handler(path: str | Path, level: int = logging.INFO) -> logging.Handler:
    """Also write RoadScan logs to ``path`` (used to keep a log next to each run's outputs)."""
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter(_FORMAT))
    handler.setLevel(level)
    logging.getLogger("roadscan").addHandler(handler)
    return handler


def remove_handler(handler: logging.Handler) -> None:
    logging.getLogger("roadscan").removeHandler(handler)
    handler.close()

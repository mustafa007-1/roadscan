"""Exceptions with messages meant to be shown to the user as-is."""

from __future__ import annotations


class RoadScanError(Exception):
    """Base class for all RoadScan errors."""


class MissingFileError(RoadScanError, FileNotFoundError):
    """A required input file does not exist."""


class InvalidFormatError(RoadScanError, ValueError):
    """A file exists but is not in a supported format."""


class CorruptedVideoError(RoadScanError):
    """A video file cannot be decoded."""


class ModelNotFoundError(RoadScanError, FileNotFoundError):
    """Trained weights are missing (the model has not been trained or downloaded yet)."""


class ModelClassMismatchError(RoadScanError):
    """The weights do not predict the RoadScan damage classes (e.g. a COCO model)."""


class GPUMemoryError(RoadScanError):
    """The GPU ran out of memory."""


class CalibrationError(RoadScanError, ValueError):
    """The camera calibration file is missing values or is geometrically invalid."""


class GPSLogError(RoadScanError, ValueError):
    """A GPS log cannot be parsed."""


class AnnotationError(RoadScanError, ValueError):
    """An annotation file is malformed."""


class ProcessingInterrupted(RoadScanError):
    """Video processing was cancelled by the user."""

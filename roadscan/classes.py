"""Damage classes and severity grades used throughout RoadScan.

The four classes follow the RDD2022 naming scheme (Arya et al., 2024):
D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole.
"""

from __future__ import annotations

from enum import Enum

CLASS_CODES: tuple[str, ...] = ("D00", "D10", "D20", "D40")

CLASS_NAMES: dict[str, str] = {
    "D00": "Longitudinal crack",
    "D10": "Transverse crack",
    "D20": "Alligator crack",
    "D40": "Pothole",
}

SHORT_NAMES: dict[str, str] = {
    "D00": "Long. crack",
    "D10": "Transverse",
    "D20": "Alligator",
    "D40": "Pothole",
}

CODE_TO_ID: dict[str, int] = {code: i for i, code in enumerate(CLASS_CODES)}
ID_TO_CODE: dict[int, str] = {i: code for code, i in CODE_TO_ID.items()}

LINEAR_CRACK_CODES = frozenset({"D00", "D10"})
CRACK_CODES = frozenset({"D00", "D10", "D20"})
POTHOLE_CODE = "D40"


class Severity(str, Enum):
    """Severity grade of a confirmed defect.

    ``UNMEASURED`` ("NOT MEASURED") is used whenever calibration is missing or the
    defect is too small / too far / outside the road plane to measure. A grade is
    never invented in that case.
    """

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    UNMEASURED = "NOT MEASURED"

    @property
    def rank(self) -> int:
        return {Severity.UNMEASURED: -1, Severity.LOW: 0, Severity.MEDIUM: 1, Severity.HIGH: 2}[self]

    @classmethod
    def from_rank(cls, rank: int) -> "Severity":
        return {0: cls.LOW, 1: cls.MEDIUM, 2: cls.HIGH}.get(rank, cls.UNMEASURED)

    @classmethod
    def parse(cls, value: "str | Severity") -> "Severity":
        """Parse a grade from config / CSV text ('low', 'Medium', 'NOT MEASURED', ...)."""
        if isinstance(value, Severity):
            return value
        text = str(value).strip().upper().replace("_", " ")
        aliases = {"UNMEASURED": cls.UNMEASURED, "NOT MEASURED": cls.UNMEASURED, "NA": cls.UNMEASURED,
                   "L": cls.LOW, "M": cls.MEDIUM, "H": cls.HIGH}
        if text in aliases:
            return aliases[text]
        return cls(text)

    @classmethod
    def graded(cls) -> tuple["Severity", ...]:
        return (cls.LOW, cls.MEDIUM, cls.HIGH)


# Colours in OpenCV BGR order. Matches the colour scheme in the proposal:
# green = Low, orange = Medium, red = High, grey (dashed) = unconfirmed / unmeasured.
SEVERITY_BGR: dict[Severity, tuple[int, int, int]] = {
    Severity.LOW: (79, 158, 46),
    Severity.MEDIUM: (40, 140, 242),
    Severity.HIGH: (61, 38, 215),
    Severity.UNMEASURED: (152, 143, 138),
}
UNCONFIRMED_BGR: tuple[int, int, int] = (152, 143, 138)

SEVERITY_HEX: dict[Severity, str] = {
    Severity.LOW: "#2E9E4F",
    Severity.MEDIUM: "#F28C28",
    Severity.HIGH: "#D7263D",
    Severity.UNMEASURED: "#8A8F98",
}


def code_of(class_id: int) -> str:
    return ID_TO_CODE[int(class_id)]


def name_of(class_id: int) -> str:
    return CLASS_NAMES[code_of(class_id)]

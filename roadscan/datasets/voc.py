"""Pascal VOC XML parsing and conversion to YOLO boxes, with validation.

RDD2022 ships one ``.xml`` file per training image (LabelImg / CVAT Pascal VOC
export). Real-world annotation files contain mistakes, so parsing never
crashes on a bad file; every problem is recorded and reported.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from roadscan.classes import CODE_TO_ID


@dataclass
class VocObject:
    name: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float


@dataclass
class VocAnnotation:
    path: Path
    filename: str | None
    width: int | None
    height: int | None
    objects: list[VocObject] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _text(node: ET.Element | None, tag: str) -> str | None:
    if node is None:
        return None
    child = node.find(tag)
    return child.text.strip() if child is not None and child.text else None


def _num(node: ET.Element | None, tag: str) -> float | None:
    value = _text(node, tag)
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def parse_voc(path: str | Path) -> VocAnnotation:
    """Parse one VOC XML file. Problems go to ``.errors`` instead of raising."""
    path = Path(path)
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        return VocAnnotation(path, None, None, None, errors=[f"XML parse error: {exc}"])
    except OSError as exc:
        return VocAnnotation(path, None, None, None, errors=[f"cannot read file: {exc}"])

    size = root.find("size")
    width, height = _num(size, "width"), _num(size, "height")
    ann = VocAnnotation(
        path=path,
        filename=_text(root, "filename"),
        width=int(width) if width else None,
        height=int(height) if height else None,
    )
    for obj in root.findall("object"):
        name = _text(obj, "name")
        bnd = obj.find("bndbox")
        coords = [_num(bnd, t) for t in ("xmin", "ymin", "xmax", "ymax")]
        if name is None:
            ann.errors.append("object without <name>")
            continue
        if bnd is None or any(c is None for c in coords):
            ann.errors.append(f"object '{name}' has a missing or non-numeric <bndbox>")
            continue
        ann.objects.append(VocObject(name.strip(), *coords))  # type: ignore[arg-type]
    return ann


@dataclass
class ConvertedBox:
    class_id: int
    cx: float
    cy: float
    w: float
    h: float

    def to_line(self) -> str:
        return f"{self.class_id} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f}"


@dataclass
class ConversionResult:
    boxes: list[ConvertedBox] = field(default_factory=list)
    skipped_classes: dict[str, int] = field(default_factory=dict)
    clipped: int = 0
    invalid: list[str] = field(default_factory=list)


def voc_to_yolo(
    ann: VocAnnotation,
    image_size: tuple[int, int] | None = None,
    class_to_id: dict[str, int] = CODE_TO_ID,
    min_size_px: float = 1.0,
) -> ConversionResult:
    """Convert a parsed annotation to normalised YOLO boxes.

    ``image_size`` (width, height) from the actual image file wins over the XML
    ``<size>`` block, which is sometimes wrong or zero. Boxes slightly outside the
    image are clipped (and counted); boxes with no area are rejected.
    """
    result = ConversionResult()
    width, height = image_size if image_size else (ann.width, ann.height)
    if not width or not height:
        result.invalid.append("unknown image size (no <size> in XML and image not read)")
        return result
    for obj in ann.objects:
        if obj.name not in class_to_id:
            result.skipped_classes[obj.name] = result.skipped_classes.get(obj.name, 0) + 1
            continue
        x1, y1, x2, y2 = obj.xmin, obj.ymin, obj.xmax, obj.ymax
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        cx1, cy1 = min(max(x1, 0.0), width), min(max(y1, 0.0), height)
        cx2, cy2 = min(max(x2, 0.0), width), min(max(y2, 0.0), height)
        if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
            result.clipped += 1
        if cx2 - cx1 < min_size_px or cy2 - cy1 < min_size_px:
            result.invalid.append(f"{obj.name} box ({obj.xmin:g},{obj.ymin:g},{obj.xmax:g},{obj.ymax:g}) has no area")
            continue
        result.boxes.append(
            ConvertedBox(
                class_id=class_to_id[obj.name],
                cx=(cx1 + cx2) / 2 / width,
                cy=(cy1 + cy2) / 2 / height,
                w=(cx2 - cx1) / width,
                h=(cy2 - cy1) / height,
            )
        )
    return result

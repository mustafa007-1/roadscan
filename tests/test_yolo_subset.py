"""Extracting one class from a third-party YOLO dataset (offline, synthetic data)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import yaml

from roadscan.datasets.yolo import load_data_yaml, split_images
from roadscan.datasets.yolo_subset import extract_class, read_class_names


def _make(root, names_file=True):
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir(parents=True)
    if names_file:
        (root / "data.yaml").write_text(yaml.safe_dump({"names": ["Accident", "Fire", "Fighting", "Snatching", "Potholes"]}))
    rows = {"a": "4 0.5 0.6 0.2 0.1\n0 0.3 0.3 0.1 0.1\n", "b": "0 0.5 0.5 0.4 0.4\n", "c": "4 0.95 0.5 0.2 0.2\n", "d": ""}
    for stem, txt in rows.items():
        cv2.imwrite(str(root / "images" / f"{stem}.jpg"), np.zeros((40, 60, 3), np.uint8))
        (root / "labels" / f"{stem}.txt").write_text(txt)


def test_extracts_only_the_named_class(tmp_path):
    _make(tmp_path / "src")
    rep = extract_class(tmp_path / "src", tmp_path / "out", "pothole")
    assert rep["source_class"] == {"id": 4, "name": "Potholes"}
    assert rep["images"] == 2 and rep["boxes"] == 2
    for lab in (tmp_path / "out" / "labels" / "val").glob("*.txt"):
        assert all(line.startswith("3 ") for line in lab.read_text().splitlines())  # D40
    c = (tmp_path / "out" / "labels" / "val" / "c.txt").read_text().split()
    assert abs(float(c[1]) + float(c[3]) / 2 - 1.0) < 1e-6  # clipped to the right edge
    assert len(split_images(load_data_yaml(tmp_path / "out" / "subset.yaml"), "val")) == 2


def test_refuses_to_guess_without_class_names(tmp_path):
    _make(tmp_path / "src", names_file=False)
    with pytest.raises(ValueError, match="Pass --class-id"):
        extract_class(tmp_path / "src", tmp_path / "out", "pothole")
    rep = extract_class(tmp_path / "src", tmp_path / "out", "pothole", class_id=4)
    assert rep["images"] == 2


def test_reads_classes_txt(tmp_path):
    (tmp_path / "classes.txt").write_text("crack\npothole\n")
    assert read_class_names(tmp_path) == {0: "crack", 1: "pothole"}

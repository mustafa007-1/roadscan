"""Still-photo detection: outputs, unreadable files and the size-in-image measure."""

import json

import cv2
import pandas as pd
import pytest

from roadscan.__main__ import main
from roadscan.errors import InvalidFormatError, MissingFileError
from roadscan.models.severity import relative_size
from roadscan.pipeline.image_analysis import DETECTION_COLUMNS, ImageAnalyzer, find_images
from synthetic import BlobDetector, draw_pothole, road_image


@pytest.fixture
def photos(tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    two = road_image()
    draw_pothole(two, 100, 150, 40, 20)
    draw_pothole(two, 250, 60, 8, 6)      # in the upper half: photos have no horizon crop
    cv2.imwrite(str(folder / "a.jpg"), two)
    cv2.imwrite(str(folder / "a.png"), two)   # same stem: must not overwrite a.jpg's output
    cv2.imwrite(str(folder / "clean.jpg"), road_image())
    (folder / "broken.jpg").write_bytes(b"not a jpeg")
    (folder / "notes.txt").write_text("ignored")
    return folder


def test_folder_run_writes_one_row_per_detection(photos, cfg):
    res = ImageAnalyzer(cfg, BlobDetector()).run(find_images(photos), run_id="t")
    assert res.summary["images"] == 3 and res.summary["images_with_damage"] == 2 and len(res.detections) == 4
    assert res.summary["class_distribution"]["D40"] == 4
    assert "broken.jpg" in res.warnings[0]
    assert sorted(p.name for p in (res.out_dir / "annotated").iterdir()) == ["a.jpg", "a_2.jpg", "clean.jpg"]
    assert list(pd.read_csv(res.out_dir / "detections.csv").columns) == DETECTION_COLUMNS
    assert json.loads((res.out_dir / "summary.json").read_text())["detections"] == 4


def test_severity_stays_unmeasured_without_calibration(photos, cfg):
    res = ImageAnalyzer(cfg, BlobDetector()).run([photos / "a.jpg"])
    assert set(res.detections["severity"]) == {"NOT MEASURED"}
    big, small = res.detections.sort_values("relative_size_pct", ascending=False).itertuples()
    assert big.size_in_image == "MEDIUM-SIZED" and small.size_in_image == "SMALL"


def test_severity_is_measured_with_a_matching_calibration(calibration, cfg):
    img = road_image(640, 360)
    draw_pothole(img, 320, 300, 60, 20)
    rows = ImageAnalyzer(cfg, BlobDetector(), calibration).analyze(img).rows
    assert rows[0]["severity"] in {"MEDIUM", "HIGH"}
    rows = ImageAnalyzer(cfg, BlobDetector(), calibration).analyze(img[:, :400]).rows  # other camera shape
    assert rows[0]["severity"] == "NOT MEASURED" and "aspect ratio" in rows[0]["severity_reason"]


def test_no_detections_and_bad_sources(tmp_path, photos, cfg):
    res = ImageAnalyzer(cfg, BlobDetector()).run([photos / "clean.jpg"])
    assert res.detections.empty and res.summary["detections"] == 0
    with pytest.raises(InvalidFormatError):
        ImageAnalyzer(cfg, BlobDetector()).run([photos / "broken.jpg"])
    with pytest.raises(MissingFileError):
        find_images(tmp_path / "nope")
    (tmp_path / "empty").mkdir()
    with pytest.raises(MissingFileError):
        find_images(tmp_path / "empty")


def test_relative_size_boundaries():
    assert relative_size((0, 0, 19, 10), 100, 100, (2, 8)) == (1.9, "SMALL")
    assert relative_size((0, 0, 20, 10), 100, 100, (2, 8)) == (2.0, "MEDIUM-SIZED")
    assert relative_size((0, 0, 80, 10), 100, 100, (2, 8)) == (8.0, "LARGE")


def test_detect_images_command(photos, tmp_path, untrained_roadscan_weights, capsys):
    code = main(["detect-images", str(photos), "--weights", str(untrained_roadscan_weights), "--device", "cpu",
                 "--imgsz", "320", "--outputs", str(tmp_path / "out")])
    assert code == 0 and '"images": 3' in capsys.readouterr().out
    assert main(["detect-images", str(tmp_path / "nope"), "--weights", str(untrained_roadscan_weights)]) == 1

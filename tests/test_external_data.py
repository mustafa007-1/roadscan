"""UK potholes conversion/mixing and Mapillary sequence handling (offline, synthetic data)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import yaml

from roadscan.datasets.local import route_of
from roadscan.datasets.mapillary import (
    MlyImage,
    auto_fps,
    order_images,
    parse_image,
    pick_sequences,
    route_name,
    stitch_video,
    tiles,
    write_sequence_csvs,
)
from roadscan.datasets.uk_potholes import D40_ID, convert_uk_potholes, write_mixed_yaml
from roadscan.datasets.yolo import load_data_yaml, split_images
from roadscan.models.gps import load_gps_log


def _img(path, h=60, w=80):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((h, w, 3), 120, np.uint8))


def _fake_uk(root, n=10, class_id=0):
    for i in range(n):
        _img(root / "IMG" / f"p{i}.jpg")
        (root / "TXT").mkdir(parents=True, exist_ok=True)
        (root / "TXT" / f"p{i}.txt").write_text(f"{class_id} 0.5 0.5 0.2 0.1\n" if i % 3 else "")
    (root / "TXT" / "classes.txt").write_text("Pothole\n")


def test_uk_convert_maps_to_d40_and_splits(tmp_path):
    _fake_uk(tmp_path / "src")
    rep = convert_uk_potholes(tmp_path / "src", tmp_path / "out", val_frac=0.2, seed=1)
    assert rep["splits"]["train"]["images"] == 8 and rep["splits"]["val"]["images"] == 2
    labels = list((tmp_path / "out" / "labels").rglob("*.txt"))
    assert len(labels) == 10
    for lab in labels:
        for line in lab.read_text().splitlines():
            assert int(line.split()[0]) == D40_ID
    data = load_data_yaml(tmp_path / "out" / "uk_potholes.yaml")
    assert len(split_images(data, "val")) == 2


def test_uk_convert_rejects_multiple_classes(tmp_path):
    _fake_uk(tmp_path / "src")
    (tmp_path / "src" / "TXT" / "p1.txt").write_text("1 0.5 0.5 0.2 0.1\n")
    with pytest.raises(ValueError, match="single pothole class"):
        convert_uk_potholes(tmp_path / "src", tmp_path / "out")


def test_uk_convert_excludes_a_few_invalid_files(tmp_path):
    _fake_uk(tmp_path / "src", n=30)
    (tmp_path / "src" / "TXT" / "p1.txt").write_text("0 40 30 10 5\n")
    rep = convert_uk_potholes(tmp_path / "src", tmp_path / "out")
    assert [b["file"] for b in rep["invalid_label_files_excluded"]] == ["p1.txt"]
    assert rep["splits"]["train"]["images"] + rep["splits"]["val"]["images"] == 29
    assert not list((tmp_path / "out").rglob("p1.*"))


def test_uk_convert_stops_when_many_files_are_invalid(tmp_path):
    _fake_uk(tmp_path / "src")
    for i in range(3):
        (tmp_path / "src" / "TXT" / f"p{i}.txt").write_text("0 40 30 10 5\n")
    with pytest.raises(ValueError, match="label files are invalid"):
        convert_uk_potholes(tmp_path / "src", tmp_path / "out")


def test_uk_convert_clips_boxes_past_the_edge(tmp_path):
    _fake_uk(tmp_path / "src")
    # box overhanging the right edge (x2 = 1.05) and one fully outside (dropped)
    (tmp_path / "src" / "TXT" / "p1.txt").write_text("0 0.95 0.5 0.2 0.2\n0 1.2 0.5 0.1 0.1\n")
    rep = convert_uk_potholes(tmp_path / "src", tmp_path / "out")
    assert rep["boxes_clipped_to_image"] == 1 and rep["boxes_dropped_degenerate"] == 1
    lab = next((tmp_path / "out" / "labels").rglob("p1.txt")).read_text().split()
    assert len(lab) == 5
    x, w = float(lab[1]), float(lab[3])
    assert abs((x + w / 2) - 1.0) < 1e-6 and abs((x - w / 2) - 0.85) < 1e-6


def test_mixed_yaml_replays_rdd(tmp_path):
    _fake_uk(tmp_path / "src")
    convert_uk_potholes(tmp_path / "src", tmp_path / "uk")
    rdd = tmp_path / "rdd"
    for split, n in (("train", 30), ("val", 5)):
        for i in range(n):
            _img(rdd / "images" / split / f"r{i}.jpg")
    (rdd / "rdd2022.yaml").write_text(yaml.safe_dump({"path": str(rdd), "train": "images/train", "val": "images/val",
                                                      "names": {0: "D00", 1: "D10", 2: "D20", 3: "D40"}}))
    info = write_mixed_yaml(rdd / "rdd2022.yaml", tmp_path / "uk", tmp_path / "mix" / "mix.yaml", replay=12)
    assert info["rdd_replay_images"] == 12 and info["uk_train_images"] == 8
    data = load_data_yaml(tmp_path / "mix" / "mix.yaml")
    assert len(split_images(data, "train")) == 20
    assert len(split_images(data, "val")) == 5 + 2
    info = write_mixed_yaml(rdd / "rdd2022.yaml", tmp_path / "uk", tmp_path / "mix" / "mix.yaml", replay=12, uk_repeat=3)
    assert info["uk_train_images_after_repeat"] == 24
    assert len(split_images(load_data_yaml(tmp_path / "mix" / "mix.yaml"), "train")) == 12 + 24
    assert len(list((tmp_path / "uk" / "labels" / "train_rep3").glob("*.txt"))) == 8


def test_tiles_cover_bbox():
    t = tiles((73.0, 33.6, 73.025, 33.62), 0.01)
    assert len(t) == 3 * 2
    assert t[-1][2] == 73.025 and max(x[3] for x in t) == 33.62
    with pytest.raises(ValueError):
        tiles((73.1, 33.6, 73.0, 33.7))


def test_parse_pick_and_order():
    recs = [
        {"id": 3, "sequence": "A", "captured_at": 3000, "geometry": {"coordinates": [73.05, 33.7]}},
        {"id": 1, "sequence": "A", "captured_at": 1000, "computed_geometry": {"coordinates": [73.04, 33.7]}},
        {"id": 2, "sequence": "B", "captured_at": 2000, "geometry": {"coordinates": [73.0, 33.6]}, "is_pano": True},
        {"id": 9, "sequence": "C", "captured_at": None, "geometry": {"coordinates": [73.0, 33.6]}},
    ]
    ims = [im for im in map(parse_image, recs) if im]
    assert len(ims) == 3
    assert pick_sequences(ims, min_images=1) == [("A", 2)]  # panoramic B excluded
    assert [im.id for im in order_images(ims + ims[:1])] == ["1", "2", "3"]
    assert route_of(f"{route_name('Ab_c-123456789XYZ')}__00001.jpg") == "mlyAbc1234567"


def test_sequence_csvs_and_video_feed_the_pipeline(tmp_path):
    ims = [MlyImage(str(i), "S", 1_700_000_000_000 + 2000 * i, 73.05 + 1e-4 * i, 33.70, creator="u") for i in range(6)]
    names = [f"mlyS__{i:05d}.jpg" for i in range(6)]
    for n in names:
        _img(tmp_path / "frames" / n, 90, 160)
    fps = auto_fps(ims)
    assert fps == 0.5  # photos 2 s apart
    write_sequence_csvs(ims, names, tmp_path, fps=fps)
    vid = stitch_video([tmp_path / "frames" / n for n in names], tmp_path / "video.mp4", fps=fps)
    assert vid["frames"] == 6
    cap = cv2.VideoCapture(str(tmp_path / "video.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 6
    cap.release()
    log = load_gps_log(tmp_path / "gps_video.csv")
    assert len(log) == 6  # realistic speed (~17 km/h): no fix dropped as drift
    fix = log.lookup(2.0, max_gap_s=10)  # frame 1 at 0.5 fps
    assert fix.latitude is not None and abs(fix.longitude - 73.0501) < 1e-6
    assert "photographer" in (tmp_path / "ATTRIBUTION.csv").read_text()


def test_br_highways_masks_become_d40_boxes(tmp_path):
    import cv2
    import numpy as np

    from roadscan.datasets.br_highways import convert
    from roadscan.datasets.yolo import load_data_yaml, read_yolo_labels, split_images

    src = tmp_path / "repo" / "Dataset"
    for name, draw in (("1_A", True), ("2_B", False), ("3_C", True)):
        d = src / name
        d.mkdir(parents=True)
        cv2.imwrite(str(d / f"{name}_RAW.jpg"), np.full((100, 200, 3), 90, np.uint8))
        mask = np.zeros((100, 200), np.uint8)
        if draw:
            mask[40:60, 100:140] = 255   # a pothole
            mask[5:8, 5:8] = 255         # a speck below min_area_px
        cv2.imwrite(str(d / f"{name}_POTHOLE.png"), mask)
    report = convert(tmp_path / "repo", tmp_path / "out")
    assert (report["images"], report["images_with_potholes"], report["potholes"]) == (3, 2, 2)
    assert read_yolo_labels(tmp_path / "out" / "labels" / "val" / "1_A.txt").tolist() == [[3, 0.6, 0.5, 0.2, 0.2]]
    assert len(split_images(load_data_yaml(tmp_path / "out" / "br_highways.yaml"), "val")) == 3
    assert convert(tmp_path / "repo", tmp_path / "out", limit=1)["images"] == 1

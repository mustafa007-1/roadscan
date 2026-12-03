"""Dataset conversion, annotation validation, statistics and splits."""

import json

import pytest
import yaml

from roadscan.classes import CLASS_CODES
from roadscan.datasets.local import route_of, split_by_route
from roadscan.datasets.rdd2022 import convert_rdd2022, discover_items, inspect_rdd2022, stratified_split
from roadscan.datasets.voc import VocAnnotation, VocObject, parse_voc, voc_to_yolo
from roadscan.datasets.yolo import load_data_yaml, read_yolo_labels, validate_yolo_dir, write_data_yaml
from synthetic import VOC_TEMPLATE, OBJ_TEMPLATE, make_synthetic_rdd, road_image


def test_voc_to_yolo_normalises_and_keeps_only_roadscan_classes(tmp_path):
    xml = tmp_path / "a.xml"
    objs = OBJ_TEMPLATE.format(name="D40", x1=100, y1=50, x2=200, y2=150) + OBJ_TEMPLATE.format(name="D43", x1=0, y1=0, x2=5, y2=5)
    xml.write_text(VOC_TEMPLATE.format(filename="a.jpg", w=400, h=200, objects=objs))
    ann = parse_voc(xml)
    res = voc_to_yolo(ann)
    assert len(res.boxes) == 1
    b = res.boxes[0]
    assert b.class_id == CLASS_CODES.index("D40")
    assert (b.cx, b.cy, b.w, b.h) == pytest.approx((0.375, 0.5, 0.25, 0.5))
    assert res.skipped_classes == {"D43": 1}


def test_voc_invalid_and_out_of_bounds_boxes():
    ann = VocAnnotation(None, "x.jpg", 100, 100, objects=[
        VocObject("D00", 10, 10, 10, 50),     # zero width -> rejected
        VocObject("D10", -20, 90, 50, 130),    # partly outside -> clipped
        VocObject("D20", 60, 60, 40, 80),      # swapped x -> fixed
    ])
    res = voc_to_yolo(ann)
    assert len(res.invalid) == 1 and "no area" in res.invalid[0]
    assert res.clipped == 1
    assert len(res.boxes) == 2
    for b in res.boxes:
        assert 0 <= b.cx - b.w / 2 and b.cx + b.w / 2 <= 1 + 1e-9


def test_parse_voc_reports_broken_xml_instead_of_crashing(tmp_path):
    bad = tmp_path / "bad.xml"
    bad.write_text("<annotation><object>")
    ann = parse_voc(bad)
    assert ann.errors and "parse error" in ann.errors[0]


def test_unknown_image_size_is_reported():
    res = voc_to_yolo(VocAnnotation(None, None, None, None, [VocObject("D40", 1, 1, 5, 5)]))
    assert res.invalid and not res.boxes


def test_inspect_and_convert_rdd2022(tmp_path):
    root = make_synthetic_rdd(tmp_path / "RDD2022", per_country=20)
    info = inspect_rdd2022(root)
    assert set(info["countries"]) == {"Japan", "India"}
    assert info["countries"]["Japan"]["test_images"] == 1
    out = tmp_path / "yolo"
    report = convert_rdd2022(root, out, val_frac=0.15, seed=1, resize_max=None, workers=2)
    data = yaml.safe_load((out / "rdd2022.yaml").read_text())
    assert list(data["names"].values()) == list(CLASS_CODES)
    assert report["skipped_labels"] == {"D43": 2}
    assert report["clipped_boxes"] == 2
    errors = "\n".join(report["errors"])
    for expected in ("missing image", "corrupted or unreadable", "XML parse error", "has no area"):
        assert expected in errors
    # every written label file is valid YOLO
    for split in ("train", "val"):
        rep = validate_yolo_dir(out / "images" / split, out / "labels" / split)
        assert rep.ok and not rep.missing_labels
    assert (out / "dataset_report.md").exists() and json.loads((out / "dataset_report.json").read_text())


def test_split_is_stratified_by_country_and_deterministic(tmp_path):
    root = make_synthetic_rdd(tmp_path / "R", per_country=20, with_faults=False)
    items = discover_items(root)
    a, b = stratified_split(items, 0.15, 7), stratified_split(items, 0.15, 7)
    assert [i.xml for i in a["val"]] == [i.xml for i in b["val"]]
    for country in ("Japan", "India"):
        assert sum(i.country == country for i in a["val"]) == 3  # round(20 * 0.15)
    assert not {i.xml for i in a["train"]} & {i.xml for i in a["val"]}


def test_load_data_yaml_rejects_other_class_orders(tmp_path):
    p = tmp_path / "d.yaml"
    p.write_text(yaml.safe_dump({"path": str(tmp_path), "train": "a", "val": "b", "names": ["D40", "D00", "D10", "D20"]}))
    with pytest.raises(ValueError, match="exactly"):
        load_data_yaml(p)
    write_data_yaml(p, tmp_path, "a", "b")
    assert load_data_yaml(p)["names"] == dict(enumerate(CLASS_CODES))


def test_yolo_validation_finds_bad_rows(tmp_path):
    import cv2

    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    for name, rows in {"ok": "3 0.5 0.5 0.2 0.2", "bad": "7 0.5 0.5 0.2 0.2\n1 1.5 0.5 0.1 0.1"}.items():
        cv2.imwrite(str(tmp_path / "images" / f"{name}.jpg"), road_image(32, 32))
        (tmp_path / "labels" / f"{name}.txt").write_text(rows)
    cv2.imwrite(str(tmp_path / "images" / "nolabel.jpg"), road_image(32, 32))
    rep = validate_yolo_dir(tmp_path / "images", tmp_path / "labels")
    assert not rep.ok and len(rep.invalid_rows) == 2 and len(rep.missing_labels) == 1
    assert len(read_yolo_labels(tmp_path / "labels" / "ok.txt")) == 1


def test_local_split_keeps_routes_together(tmp_path):
    import cv2

    imgs, lbls = tmp_path / "images", tmp_path / "labels"
    imgs.mkdir()
    lbls.mkdir()
    for route, n in {"f7": 6, "g9": 4, "blue": 5, "i8": 3}.items():
        for k in range(n):
            cv2.imwrite(str(imgs / f"{route}__{k:09d}.jpg"), road_image(32, 32))
            (lbls / f"{route}__{k:09d}.txt").write_text("3 0.5 0.5 0.1 0.1\n")
    summary = split_by_route(imgs, lbls, tmp_path / "out", test_routes=["g9"])
    assert set(summary["test"]) == {"g9"}
    assert not (set(summary["train"]) | set(summary["val"])) & set(summary["test"])
    assert summary["val"]  # a training route is used for validation, never the test route
    assert route_of("blue_area__000001234.jpg") == "blue_area"
    with pytest.raises(ValueError):
        route_of("no_route_marker.jpg")

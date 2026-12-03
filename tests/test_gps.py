"""GPS parsing, drift filtering, interpolation and video-time synchronisation."""

import pytest

from roadscan.errors import GPSLogError, InvalidFormatError, MissingFileError
from roadscan.models.gps import load_gps_log
from roadscan.pipeline.geotagging import locate, make_clock
from synthetic import write_gps_csv


def test_relative_csv_and_interpolation(tmp_path):
    log = load_gps_log(write_gps_csv(tmp_path / "g.csv", seconds=10))
    assert log.relative and len(log) == 11
    fix = log.lookup(2.5, max_gap_s=10)
    assert fix.status == "interpolated"
    assert fix.latitude == pytest.approx(33.0 + 25.0 / 111_320, abs=1e-7)


def test_absolute_iso_csv_with_manual_start(tmp_path):
    log = load_gps_log(write_gps_csv(tmp_path / "g.csv", seconds=5, start_iso="2026-12-03T10:00:00+05:00"))
    assert not log.relative
    clock = make_clock(log, offset_s=0, manual_start="2026-12-03T10:00:02+05:00")
    fix = locate(log, clock, 1.0, max_gap_s=10)  # 10:00:03 -> 3 s into the log
    assert fix.available and fix.method == "manual start time"
    assert fix.latitude == pytest.approx(33.0 + 30.0 / 111_320, abs=1e-7)


def test_time_offset_shifts_lookup(tmp_path):
    log = load_gps_log(write_gps_csv(tmp_path / "g.csv", seconds=10))
    a = locate(log, make_clock(log, 0.0), 2.0, 10)
    b = locate(log, make_clock(log, 3.0), 2.0, 10)
    assert b.latitude > a.latitude


def test_gpx_parsing(tmp_path):
    gpx = tmp_path / "t.gpx"
    gpx.write_text("""<?xml version="1.0"?><gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>
<trkpt lat="33.70" lon="73.05"><time>2026-12-03T05:00:00Z</time></trkpt>
<trkpt lat="33.7001" lon="73.05"><time>2026-12-03T05:00:01Z</time></trkpt>
</trkseg></trk></gpx>""")
    log = load_gps_log(gpx)
    assert len(log) == 2 and not log.relative


def test_drift_and_accuracy_filters(tmp_path):
    p = tmp_path / "g.csv"
    p.write_text("elapsed_s,lat,lon,accuracy\n0,33.0,73.0,5\n1,33.0001,73.0,5\n2,33.5,73.0,5\n3,33.0003,73.0,5\n4,33.0004,73.0,90\n5,abc,73,5\n")
    log = load_gps_log(p, max_speed_kmh=160, max_accuracy_m=50)
    assert len(log) == 3 and log.dropped_drift == 1 and log.dropped_accuracy == 1 and log.dropped_invalid == 1


def test_missing_data_is_never_invented(tmp_path):
    p = tmp_path / "g.csv"
    p.write_text("elapsed_s,lat,lon\n0,33.0,73.0\n1,33.0001,73.0\n30,33.003,73.0\n")
    log = load_gps_log(p, max_speed_kmh=1000)
    assert log.lookup(15, max_gap_s=10).status == "gap_too_large"
    assert log.lookup(100, max_gap_s=10).status == "outside_log_range"
    assert not log.lookup(15, max_gap_s=10).available
    assert locate(None, make_clock(None), 1.0, 10).status == "no_gps_log"
    absolute = load_gps_log(write_gps_csv(tmp_path / "a.csv", 5, start_iso="2026-12-03T10:00:00"))
    fix = locate(absolute, make_clock(absolute), 1.0, 10)  # no video start time known
    assert fix.status == "no_time_reference" and not fix.available


def test_bad_gps_files(tmp_path):
    with pytest.raises(MissingFileError):
        load_gps_log(tmp_path / "none.csv")
    (tmp_path / "g.txt").write_text("x")
    with pytest.raises(InvalidFormatError):
        load_gps_log(tmp_path / "g.txt")
    (tmp_path / "nocols.csv").write_text("a,b\n1,2\n")
    with pytest.raises(GPSLogError, match="latitude"):
        load_gps_log(tmp_path / "nocols.csv")
    (tmp_path / "allbad.csv").write_text("elapsed_s,lat,lon\n0,0,0\n1,999,73\n")
    with pytest.raises(GPSLogError, match="no valid fixes"):
        load_gps_log(tmp_path / "allbad.csv")

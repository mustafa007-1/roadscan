"""Streamlit application start-up and page rendering (headless AppTest)."""

import pytest

from conftest import HAS_FOLIUM, HAS_STREAMLIT, ROOT
from synthetic import BlobDetector, make_drive_video, write_gps_csv

pytestmark = pytest.mark.skipif(not (HAS_STREAMLIT and HAS_FOLIUM), reason="streamlit / folium not installed")

PAGES = ["app_pages/dashboard.py", "app_pages/video_analysis.py", "app_pages/image_detection.py",
         "app_pages/detection_results.py",
         "app_pages/severity_analysis.py", "app_pages/interactive_map.py", "app_pages/reports.py"]


@pytest.fixture
def seeded_outputs(tmp_path, monkeypatch, calibration):
    """An outputs folder containing one processed run (made with the test-only blob detector)."""
    from roadscan.config import load_config
    from roadscan.models.gps import load_gps_log
    from roadscan.pipeline.runner import VideoAnalyzer

    out = tmp_path / "outputs"
    monkeypatch.setenv("ROADSCAN_OUTPUTS_DIR", str(out))
    video = make_drive_video(tmp_path / "drive.mp4", seconds=6, potholes=((0.5, 330, 1.0), (3.0, 250, 1.6)))
    gps = load_gps_log(write_gps_csv(tmp_path / "gps.csv", seconds=6))
    VideoAnalyzer(load_config(), BlobDetector(), calibration, gps).run(video, run_id="apptest")
    return out


def _run(page_path: str):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    if page_path != PAGES[0]:
        at.switch_page(page_path)
        at.run()
    return at


def test_app_starts_without_any_outputs(tmp_path, monkeypatch):
    monkeypatch.setenv("ROADSCAN_OUTPUTS_DIR", str(tmp_path / "empty"))
    at = _run(PAGES[0])
    assert not at.exception
    assert any("RoadScan" in m.value for m in at.markdown)


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_with_a_processed_run(seeded_outputs, page):
    at = _run(page)
    assert not at.exception, at.exception


def test_results_page_shows_unique_count(seeded_outputs):
    at = _run("app_pages/detection_results.py")
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Unique defects"] == "2"

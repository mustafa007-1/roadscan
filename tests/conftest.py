import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from synthetic import SYNTHETIC_ROAD_CALIBRATION  # noqa: E402


def _has(module: str) -> bool:
    try:
        __import__(module)
        return True
    except ImportError:
        return False


HAS_ULTRALYTICS = _has("ultralytics")
HAS_TORCHVISION = _has("torchvision")
HAS_FOLIUM = _has("folium")
HAS_STREAMLIT = _has("streamlit")


@pytest.fixture
def calibration():
    from roadscan.pipeline.calibration import Calibration

    return Calibration.from_dict(SYNTHETIC_ROAD_CALIBRATION)


@pytest.fixture
def cfg(tmp_path):
    from roadscan.config import load_config

    return load_config(overrides={"output": {"outputs_dir": str(tmp_path / "outputs")}})


@pytest.fixture(scope="session")
def untrained_roadscan_weights(tmp_path_factory):
    """A YOLO11n checkpoint with the RoadScan class names but random weights.

    Built from the YAML shipped with Ultralytics (no download). It exercises model
    loading and the real Ultralytics/ByteTrack code path; it is NOT a trained model.
    """
    if not HAS_ULTRALYTICS:
        pytest.skip("ultralytics not installed")
    import torch
    from ultralytics.nn.tasks import DetectionModel

    model = DetectionModel("yolo11n.yaml", nc=4, verbose=False)
    model.names = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}
    model.args = {"imgsz": 320}
    path = tmp_path_factory.mktemp("weights") / "untrained_roadscan_y11n.pt"
    torch.save({"model": model.half(), "train_args": {}, "epoch": -1, "date": "test"}, path)
    return path

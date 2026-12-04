"""RDD2022 download (resume, verification, broken-link detection) and selective extraction."""

import hashlib
import io
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from conftest import ROOT
from roadscan.datasets.rdd2022 import convert_rdd2022, inspect_rdd2022

sys.path.insert(0, str(ROOT / "training"))
import download_rdd2022 as dl  # noqa: E402

PAYLOAD = bytes(range(256)) * 4000  # ~1 MB


class _Handler(BaseHTTPRequestHandler):
    body = PAYLOAD
    ctype = "application/zip"

    def log_message(self, *args):
        pass

    def do_GET(self):
        start = 0
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
            self.send_response(206)
        else:
            self.send_response(200)
        data = self.body[start:]
        self.send_header("Content-Type", self.ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/file"
    srv.shutdown()


def test_download_resumes_a_partial_file(server, tmp_path):
    dest = tmp_path / "a.zip"
    dest.write_bytes(PAYLOAD[:300_000])  # interrupted earlier
    dl.download(server, dest, len(PAYLOAD))
    assert dest.read_bytes() == PAYLOAD
    assert dl.md5sum(dest) == hashlib.md5(PAYLOAD).hexdigest()


def test_error_page_is_rejected(server, tmp_path, monkeypatch):
    monkeypatch.setattr(_Handler, "ctype", "application/xml")
    monkeypatch.setattr(_Handler, "body", b"<Error><Code>AccessDenied</Code></Error>")
    with pytest.raises(RuntimeError):
        dl.download(server, tmp_path / "b.zip", 13_000, retries=1)


def test_country_matching():
    assert dl._matches("RDD2022/RDD2022_Japan.zip", {"Japan"})
    assert dl._matches("RDD2022_all_countries/Japan/train/xmls/a.xml", {"Japan"})
    assert not dl._matches("RDD2022/China_MotorBike/train/a.xml", {"China_Drone"})
    assert not dl._matches("RDD2022/Norway/train/a.xml", {"Japan", "India"})


def _country_zip(country: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"{country}/train/images/{country}_000001.jpg", b"jpg")
        z.writestr(f"{country}/train/annotations/xmls/{country}_000001.xml", "<annotation/>")
        z.writestr(f"{country}/test/images/{country}_t.jpg", b"jpg")
    return buf.getvalue()


def test_extract_selected_countries_from_nested_zips(tmp_path):
    archive = tmp_path / "big.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for c in ("Japan", "India", "Norway"):
            z.writestr(f"RDD2022_all_countries/RDD2022_{c}.zip", _country_zip(c))
        z.writestr("RDD2022_all_countries/label_map.pbtxt", "x")
    out = tmp_path / "RDD2022"
    found = dl.extract(archive, out, ["Japan", "India"])
    assert found == ["India", "Japan"]
    assert not list(out.rglob("Norway*")) and not list(out.rglob("*.zip"))
    assert set(inspect_rdd2022(out)["countries"]) == {"Japan", "India"}


def test_broken_downloads_give_a_clear_message(tmp_path):
    root = tmp_path / "RDD2022"
    (root / "zips").mkdir(parents=True)
    (root / "zips" / "RDD2022_Japan.zip").write_text("<Error>AccessDenied</Error>")
    assert any("Invalid zip" in w for w in inspect_rdd2022(root)["warnings"])
    with pytest.raises(FileNotFoundError, match="error page"):
        convert_rdd2022(root, tmp_path / "out")

import io

from cardiac_coordinates import datasets


def test_download_has_a_timeout(tmp_path, monkeypatch):
    """The download passes a timeout, so a stalled connection fails instead of hanging."""
    seen = {}

    def fake_urlopen(url, timeout=None):
        seen["timeout"] = timeout
        return io.BytesIO(b"data")

    monkeypatch.delenv("CARDIAC_COORDINATES_DATA", raising=False)
    monkeypatch.setattr(datasets.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(datasets, "_check", lambda path: None)
    target = datasets.cobivecox_zip(cache=tmp_path)
    assert seen["timeout"] == datasets.DOWNLOAD_TIMEOUT > 0
    assert target.read_bytes() == b"data"

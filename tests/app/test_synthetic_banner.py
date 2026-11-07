"""Every page carries a synthetic-results banner unless the loaded run is a real-data run."""
import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[2] / "app" / "main.py"
PAGES = ("Map", "Investment", "Operations", "Agent log")
MARK = "Synthetic results"
HINT = "make data FETCH=1 && make train && make eval"


def _banners(at):
    return [w.value for w in at.warning if MARK in w.value]


def _walk(at):
    """Yield the AppTest after each page has rendered; the first page is the default one."""
    yield at
    for name in PAGES[1:]:
        at.radio(key="nav").set_value(name).run()
        assert not at.exception, [e.value for e in at.exception]
        yield at


@pytest.fixture(autouse=True)
def _no_site_assessment(tmp_path, monkeypatch):
    """Keep the page loads cheap: no site assessment and an empty output directory unless a test sets one."""
    monkeypatch.setenv("GRIDSIGHT_SITE_ASSESSMENT", str(tmp_path / "missing.parquet"))
    monkeypatch.setenv("GRIDSIGHT_OUTPUT_DIR", str(tmp_path / "none"))


def test_synthetic_run_shows_banner_on_every_page(tmp_path, monkeypatch):
    d = tmp_path / "synthetic"
    d.mkdir()
    (d / "run_meta.json").write_text(json.dumps({"mode": "synthetic", "city": "bucharest", "date": "2025-06-12"}))
    monkeypatch.setenv("GRIDSIGHT_OUTPUT_DIR", str(d))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    for page in _walk(at):
        banners = _banners(page)
        assert len(banners) == 1, page.radio(key="nav").value
        assert HINT in banners[0]


def test_missing_run_meta_counts_as_synthetic(tmp_path, monkeypatch):
    d = tmp_path / "no_meta"
    d.mkdir()
    monkeypatch.setenv("GRIDSIGHT_OUTPUT_DIR", str(d))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert len(_banners(at)) == 1


def test_real_run_has_no_banner_on_any_page(tmp_path, monkeypatch):
    d = tmp_path / "real"
    d.mkdir()
    (d / "run_meta.json").write_text(json.dumps({"mode": "real", "city": "bucharest", "date": "2025-06-12"}))
    monkeypatch.setenv("GRIDSIGHT_OUTPUT_DIR", str(d))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    for page in _walk(at):
        assert _banners(page) == [], page.radio(key="nav").value

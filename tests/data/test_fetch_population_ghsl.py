"""D6 GHS-POP fetcher on a synthetic pixel fixture (no network, no rasterio needed except the last test)."""
import csv
import hashlib
from pathlib import Path

import h3
import pytest

from gridsight.contracts.schemas import validate
from gridsight.data import fetch_population_ghsl as pop

FIXTURE = Path(__file__).parents[1] / "fixtures" / "ghs_pop_sample.csv"
BBOX = [44.43, 26.09, 44.44, 26.11]  # south, west, north, east (same test box as D5)
RES = 8


def _rows():
    with open(FIXTURE, newline="") as f:
        out = []
        for r in csv.DictReader(f):
            out.append((float(r["lat"]), float(r["lon"]), float(r["pop"]) if r["pop"] else float("nan")))
        return out


def _in_bbox(lat, lon):
    s, w, n, e = BBOX
    return s <= lat <= n and w <= lon <= e


def _valid_pixels():
    """Independent rule: inside bbox, finite and positive. Mirrors the spec, not the code under test."""
    return [(la, lo, v) for la, lo, v in _rows() if _in_bbox(la, lo) and v == v and v > 0]


@pytest.fixture(scope="module")
def df():
    rows = _rows()
    return pop.aggregate("testville", BBOX, RES, [r[0] for r in rows], [r[1] for r in rows],
                         [r[2] for r in rows])


def test_total_population_matches_valid_inside_pixels(df):
    expected = sum(v for _, _, v in _valid_pixels())
    assert expected == pytest.approx(98.25)
    assert df.population.sum() == pytest.approx(expected)


def test_each_pixel_lands_in_the_cell_of_its_centre(df):
    by_cell = df.set_index("h3_id").population
    for la, lo, v in _valid_pixels():
        cell = h3.latlng_to_cell(la, lo, RES)
        assert cell in by_cell.index
        assert by_cell[cell] >= v  # cell holds at least this pixel


def test_nodata_negative_nan_and_outside_pixels_are_dropped(df):
    # 44.4290 (south of bbox), 44.5 (far outside), -200 (nodata) and NaN must not add population
    assert df.population.sum() < sum(v for _, _, v in _rows() if v == v and v > 0)


def test_one_row_per_cell_zero_filled_and_contract(df):
    assert df.h3_id.is_unique
    assert set(pop.cells_for_bbox(BBOX, RES)) <= set(df.h3_id)
    assert (df.population >= 0).all()
    pop.check_contract(df)
    full = df.assign(poi_retail=0.0, poi_office=0.0, poi_restaurant=0.0, poi_parking=0.0,
                     road_density=0.0, dist_main_road_m=0.0, existing_chargers=0,
                     existing_power_kw=0.0, label_kwh=float("nan"))
    validate("cells", full)


def test_ensure_raster_reuses_a_matching_file_without_downloading(tmp_path):
    raster = tmp_path / "r.tif"
    raster.write_bytes(b"synthetic raster bytes")
    sha = hashlib.sha256(raster.read_bytes()).hexdigest()

    def boom(url, dest):  # must not be called
        raise AssertionError("download called for a cached, verified file")

    assert pop.ensure_raster(raster, url="https://example.invalid/x.tif", sha256=sha, download=boom) == raster


def test_ensure_raster_rejects_a_bad_download(tmp_path):
    raster = tmp_path / "r.tif"

    def bad(url, dest):
        dest.write_bytes(b"not the expected file")

    with pytest.raises(ValueError, match="sha256 mismatch"):
        pop.ensure_raster(raster, url="https://example.invalid/x.tif", sha256="0" * 64, download=bad)
    assert not raster.exists()


def test_ensure_raster_refuses_an_unset_checksum(tmp_path):
    with pytest.raises(RuntimeError, match="not set"):
        pop.ensure_raster(tmp_path / "r.tif", sha256="TBD", download=lambda u, d: None)


def test_pinned_checksum_is_a_sha256():
    assert len(pop.EXPECTED_SHA256) == 64 and set(pop.EXPECTED_SHA256) <= set("0123456789abcdef")
    assert pop.EXPECTED_SHA256 == "e4420c488de9483bc93498f5718367d71a9f85f72c8f94f33f495252cecd2561"


def test_read_window_on_a_tiny_geotiff(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    import numpy as np
    from rasterio.transform import from_origin

    # 4x4 synthetic pixels of 0.001 deg covering [44.43, 44.434] x [26.09, 26.094]
    data = np.arange(16, dtype="float32").reshape(4, 4)
    path = tmp_path / "tiny.tif"
    with rasterio.open(path, "w", driver="GTiff", height=4, width=4, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(26.09, 44.434, 0.001, 0.001)) as dst:
        dst.write(data, 1)
    lats, lons, vals = pop.read_window(path, [44.43, 26.09, 44.434, 26.094])
    assert len(vals) == 16
    assert sum(vals) == pytest.approx(float(data.sum()))
    assert min(lats) == pytest.approx(44.4305) and max(lons) == pytest.approx(26.0935)


def test_remote_read_uses_vsicurl_window(monkeypatch):
    from gridsight.data import fetch_population_ghsl as fp

    seen = {}

    def fake_window(raster, bbox):
        seen["raster"] = raster
        return [44.40], [26.10], [12.0]

    monkeypatch.setattr(fp, "read_window", fake_window)
    df = fp.fetch_remote("bucharest", [44.33, 25.97, 44.55, 26.23], 8)
    assert seen["raster"] == f"/vsicurl/{fp.SOURCE_URL}"
    assert df.population.sum() == 12.0


def test_verify_against_full_run():
    import pandas as pd
    import pytest

    from gridsight.data import fetch_population_ghsl as fp

    bbox = [44.33, 25.97, 44.55, 26.23]
    ok = pd.DataFrame({"h3_id": [f"c{i}" for i in range(687)], "population": [2076164 / 687] * 687})
    assert "matches" in fp.verify_against_full_run(ok, "bucharest", bbox, 8)
    with pytest.raises(ValueError, match="verified full run"):
        fp.verify_against_full_run(ok.head(10), "bucharest", bbox, 8)
    assert "not cross-checked" in fp.verify_against_full_run(ok, "elsewhere", bbox, 8)

"""GRI-66 neighbourhood names from a hand-made Overpass-style fixture (no network)."""
import h3
import pandas as pd

from gridsight.data import fetch_osm_places as pl

BBOX = [44.43, 26.09, 44.44, 26.11]
RES = 8
CELLS = pl.cells_for_bbox(BBOX, RES)
C0 = h3.cell_to_latlng(CELLS[0])
# a square sector around the first cell centre, split into two outer ways that must be joined
S, W, N, E = C0[0] - 0.002, C0[1] - 0.002, C0[0] + 0.002, C0[1] + 0.002
SECTORS = {"elements": [{"type": "relation", "tags": {"name": "Sector 9"}, "members": [
    {"type": "way", "role": "outer", "geometry": [{"lat": S, "lon": W}, {"lat": S, "lon": E}, {"lat": N, "lon": E}]},
    {"type": "way", "role": "outer", "geometry": [{"lat": N, "lon": E}, {"lat": N, "lon": W}, {"lat": S, "lon": W}]},
]}]}
PLACES = {"elements": [
    {"type": "node", "lat": C0[0] + 0.001, "lon": C0[1], "tags": {"place": "suburb", "name": "Testville"}},
    {"type": "node", "lat": 45.5, "lon": 27.5, "tags": {"place": "suburb", "name": "Faraway"}},
    {"type": "node", "lat": C0[0], "lon": C0[1], "tags": {"place": "suburb"}},        # no name: ignored
]}


def fake_client(url, query):
    assert url == pl.OVERPASS_URL
    return SECTORS if "boundary" in query else PLACES


def test_names_combine_neighbourhood_and_sector():
    df = pl.fetch(BBOX, RES, client=fake_client)
    assert list(df.columns) == ["h3_id", "neighbourhood", "sector", "name"]
    assert df.h3_id.is_unique and set(df.h3_id) == set(CELLS)
    row = df.set_index("h3_id").loc[CELLS[0]]
    assert (row.neighbourhood, row.sector, row["name"]) == ("Testville", "Sector 9", "Testville, Sector 9")


def test_far_place_is_not_used_and_unnamed_cell_is_null():
    far = {"elements": PLACES["elements"][1:2]}
    df = pl.assign(CELLS, far, {"elements": []})
    assert df.name.isna().all()
    assert pl.name_map(df) == {}


def test_name_map_and_raw_cache(tmp_path):
    calls = []

    def client(url, query):
        calls.append(query)
        return fake_client(url, query)

    pl.fetch(BBOX, RES, client=client, cache_dir=tmp_path)
    df = pl.fetch(BBOX, RES, client=client, cache_dir=tmp_path)
    assert len(calls) == 2                                   # second run read the cache
    assert pl.name_map(df)[CELLS[0]] == "Testville, Sector 9"
    assert pl.name_map(None) == {} and isinstance(df, pd.DataFrame)

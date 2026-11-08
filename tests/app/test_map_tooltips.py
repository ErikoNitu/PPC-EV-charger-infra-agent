"""Every selectable map layer supplies safe, relevant hover details."""
import json
import re

import h3
import numpy as np
import pandas as pd

from app.views import Ctx
from app.views.map_view import _deck


def test_pickable_layers_have_escaped_tooltips_and_compact_transformer_labels(tmp_path):
    cells = [h3.latlng_to_cell(44.43, 26.10, 8), h3.latlng_to_cell(44.45, 26.12, 8)]
    zones = pd.DataFrame({
        "h3_id": cells, "transformer_id": ["assumed:0", "osm:1"],
        "transformer_source": ["assumed", "osm"], "trafo_lat": [44.43, 44.45], "trafo_lon": [26.10, 26.12],
    })
    stations = pd.DataFrame({"station_id": ["station<script>"], "lat": [44.43], "lon": [26.10],
                             "max_power_kw": [22.0], "n_connectors": [2], "operator": ['Operator <img src="x">']})
    ranked = pd.DataFrame({"h3_id": cells, "rank": [1, 2], "charger_type": ["AC22", "DC50"],
                           "score": [90.0, 50.0], "feasible": [True, False], "confidence": [0.9, 0.3]})
    ctx = Ctx(out=tmp_path, sa=None, cells=pd.DataFrame({"h3_id": cells, "label_kwh": [1000.0, np.nan]}),
              stations=stations, zones=zones,
              headroom=pd.DataFrame({"transformer_id": ["assumed:0", "osm:1"], "headroom_pct": [25.0, 5.0]}),
              tid={"assumed:0": "T-01", "osm:1": "T-02"}, names={cells[0]: "Dristor <script>"})
    original_stations = stations.copy(deep=True)
    original_ranked = ranked.copy(deep=True)
    original_zones = zones.copy(deep=True)
    deck = _deck(ctx, ranked, dict.fromkeys(("demand", "stations", "candidates", "zones"), True))
    serialized = json.loads(deck.to_json())
    template_fields = set(re.findall(r"\{([^}]+)\}", deck._tooltip["html"]))
    assert template_fields == {"tooltip_title", "tooltip_detail"}
    pickable = [layer for layer in serialized["layers"] if layer.get("pickable")]
    assert len(pickable) == 6  # demand, zone outline, zone label, OSM transformer, station, candidate
    for layer in pickable:
        for row in layer["data"]:
            assert all(isinstance(row[field], str) and row[field] for field in template_fields)
            hover = row["tooltip_title"] + row["tooltip_detail"]
            assert "<script>" not in hover and "<img" not in hover
    hover_text = " ".join(row["tooltip_title"] + row["tooltip_detail"] for layer in pickable for row in layer["data"])
    assert "&lt;script&gt;" in hover_text and "&lt;img" in hover_text
    assert "Headroom at base-load peak: +25%" in hover_text
    assert "Position: assumed" in hover_text and "Position from OpenStreetMap" in hover_text
    assert "Demand estimate unavailable" in hover_text
    transformer_labels = [row["text"] for layer in serialized["layers"] if layer["@@type"] == "TextLayer"
                          for row in layer["data"] if "text" in row]
    assert transformer_labels == ["T-01", "T-02"]
    pd.testing.assert_frame_equal(stations, original_stations)
    pd.testing.assert_frame_equal(ranked, original_ranked)
    pd.testing.assert_frame_equal(zones, original_zones)

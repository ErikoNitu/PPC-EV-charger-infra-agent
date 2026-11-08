"""Chart specs retain readable text and reference curves on their light surface."""
import altair as alt
import pandas as pd
import pytest

from app import charts
from app.theme import RED


def _contrast(first, second):
    def luminance(color):
        channels = [int(color[position:position + 2], 16) / 255 for position in (1, 3, 5)]
        linear = [value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in channels]
        return sum(weight * value for weight, value in zip((0.2126, 0.7152, 0.0722), linear))

    lighter, darker = sorted((luminance(first), luminance(second)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


@pytest.fixture
def frames():
    timestamps = pd.date_range("2025-06-12T12:00:00Z", periods=4, freq="15min")
    timeseries = pd.DataFrame({
        "ts": timestamps, "lp_kw": [2.0, 4.0, 0.0, 5.0], "uncontrolled_kw": [5.0, 0.0, 2.0, 8.0],
        "pv_kw": [0.0, 1.0, 2.0, 3.0], "cap_kw": 10.0, "price_eur_mwh": [50.0, 60.0, 70.0, 80.0],
        "loading_lp_pct": [40.0, 45.0, 30.0, 50.0], "loading_uncontrolled_pct": [50.0, 30.0, 40.0, 60.0],
        "loading_base_pct": 30.0,
    })
    sessions = pd.DataFrame({
        "station_id": ["PALO ALTO CA / BRYANT #1#p1"], "connect_ts": timestamps[:1],
        "disconnect_ts": timestamps[:1] + pd.Timedelta(hours=1), "kwh_requested": [4.0],
        "kwh_lp": [2.0], "kwh_uncontrolled": [4.0],
    })
    schedule = pd.DataFrame({"charger_id": [sessions.station_id.iloc[0]] * 2, "ts": timestamps[:2],
                             "power_kw": [6.6, 3.3], "binding_constraint": ["none", "transformer"]})
    return timeseries, sessions, schedule


def _chart(name, frames):
    timeseries, sessions, schedule = frames
    if name == "gantt":
        return charts.gantt(sessions, schedule, 6.6)
    if name == "price_strip":
        return charts.price_strip(timeseries)
    return getattr(charts, name)(timeseries, "lp")


@pytest.mark.parametrize("name", ["hub_power", "transformer_loading", "price_strip", "gantt"])
def test_charts_override_dark_theme_for_all_text_and_plot_surfaces(name, frames):
    with alt.theme.enable("dark"):
        spec = _chart(name, frames).to_dict()
    assert spec["background"] == "#ffffff"
    assert spec["config"]["view"]["fill"] == "#ffffff"
    for component, colors in (("axis", ("labelColor", "titleColor")),
                              ("legend", ("labelColor", "titleColor")),
                              ("header", ("labelColor", "titleColor")),
                              ("title", ("color",)), ("text", ("color",))):
        for color in colors:
            assert _contrast(spec["config"][component][color], spec["background"]) >= 4.5
    assert spec["usermeta"]["embedOptions"]["theme"] is None
    assert spec["usermeta"]["embedOptions"]["tooltip"]["theme"] == "light"


@pytest.mark.parametrize("name", ["hub_power", "transformer_loading"])
def test_reference_and_selected_curves_remain_distinguishable_on_white(name, frames):
    spec = _chart(name, frames).to_dict()
    lines = next(layer for layer in spec["layer"] if layer["mark"]["type"] == "line")
    colors = lines["encoding"]["color"]["scale"]["range"]
    assert len(colors) == len(set(colors))
    assert all(_contrast(color, spec["background"]) >= 3 for color in colors)
    if name == "transformer_loading":
        rule = next(layer for layer in spec["layer"] if layer["mark"]["type"] == "rule")
        assert rule["mark"]["color"] == RED


def test_gantt_puts_legend_above_plot_and_keeps_availability_visible(frames):
    spec = _chart("gantt", frames).to_dict()
    assert spec["config"]["legend"]["orient"] == "top"
    assert spec["config"]["legend"]["columns"] == 2
    plugged, power = spec["layer"][:2]
    assert power["encoding"]["color"]["legend"].get("orient", "top") == "top"
    assert _contrast(plugged["mark"]["stroke"], spec["background"]) >= 3
    assert all(_contrast(color, spec["background"]) >= 3
               for color in power["encoding"]["color"]["scale"]["range"])
    assert any(field["field"] == "station_id" for field in plugged["encoding"]["tooltip"])
    assert any(field["field"] == "charger_id" for field in power["encoding"]["tooltip"])


def test_selected_controller_and_utc_data_survive_chart_styling(frames):
    timeseries, sessions, schedule = frames
    original = timeseries.copy(deep=True)
    for controller in ("lp", "uncontrolled"):
        spec = charts.hub_power(timeseries, controller).to_dict()
        lines = next(layer for layer in spec["layer"] if layer["mark"]["type"] == "line")
        label = "LP controller" if controller == "lp" else "Uncontrolled"
        assert lines["encoding"]["color"]["scale"]["domain"][0] == label
        values = spec["datasets"][lines["data"]["name"]]
        selected = [row for row in values if row["series"] == label]
        assert [row["kW"] for row in selected] == timeseries[f"{controller}_kw"].tolist()
        assert selected[0]["ts"] == "2025-06-12T12:00:00"
    pd.testing.assert_frame_equal(timeseries, original)
    lp = charts.gantt(sessions, schedule, 6.6, controller="lp").to_dict()
    uncontrolled = charts.gantt(sessions, schedule, 6.6, controller="uncontrolled").to_dict()
    assert len(lp["layer"]) == 3  # the selected controller leaves proxy energy outstanding
    assert len(uncontrolled["layer"]) == 2


def test_shared_style_preserves_embedding_options_and_metadata():
    original = alt.Chart(pd.DataFrame({"x": [1], "y": [2]})).mark_point().encode(x="x:Q", y="y:Q").properties(
        usermeta={"audit": {"id": "example"}, "embedOptions": {"renderer": "svg", "tooltip": {"anchor": "mark"}}})
    spec = charts.style_chart(original, 180).to_dict()
    assert spec["usermeta"]["audit"] == {"id": "example"}
    assert spec["usermeta"]["embedOptions"]["renderer"] == "svg"
    assert spec["usermeta"]["embedOptions"]["tooltip"] == {"anchor": "mark", "theme": "light"}
    assert original.usermeta["embedOptions"]["tooltip"] == {"anchor": "mark"}


def test_shared_style_keeps_explicitly_disabled_tooltips_disabled():
    chart = alt.Chart(pd.DataFrame({"x": [1]})).mark_point().encode(x="x:Q").properties(
        usermeta={"embedOptions": {"tooltip": False}})
    assert charts.style_chart(chart, 100).to_dict()["usermeta"]["embedOptions"]["tooltip"] is False

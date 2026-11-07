"""Altair charts for the Operations view. Inputs are the pipeline's ops_* files; times are shown in UTC.

Vega-Lite renders tz-aware timestamps in the viewer's local time zone, so every frame is converted to naive UTC
first (`_utc`): the axes then match the UTC times written in the "Why this schedule" cards.
"""
from __future__ import annotations

import altair as alt
import pandas as pd

from app.theme import AMBER, INK, MUTED, RED, TEAL

AXIS = dict(labelColor=MUTED, titleColor=MUTED, gridColor="#eef0ec", domainColor="#d8dbd5", tickColor="#d8dbd5",
            labelFont="IBM Plex Mono", titleFont="IBM Plex Sans", labelFontSize=11)
X_TIME = alt.X("ts:T", title=None, axis=alt.Axis(format="%H:%M", **AXIS))


def _utc(df: pd.DataFrame, *cols: str) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df and getattr(df[c].dt, "tz", None) is not None:
            df[c] = df[c].dt.tz_convert("UTC").dt.tz_localize(None)
    return df


def _style(chart: alt.Chart, height: int) -> alt.Chart:
    return (chart.properties(height=height, background="#ffffff").configure_view(strokeWidth=0)
            .configure_legend(orient="top", labelColor=INK, labelFont="IBM Plex Sans", title=None, symbolSize=80))


def hub_power(ts: pd.DataFrame, controller: str) -> alt.Chart:
    ts = _utc(ts, "ts")
    other = "uncontrolled" if controller == "lp" else "lp"
    names = {"lp": "LP controller", "uncontrolled": "Uncontrolled"}
    base = alt.Chart(ts)
    y = alt.Y("kW:Q", title="kW", axis=alt.Axis(**AXIS))
    pv = base.mark_area(color=AMBER, opacity=0.25).encode(X_TIME, y=alt.Y("pv_kw:Q", title="kW", axis=alt.Axis(**AXIS)))
    long = ts.melt(id_vars="ts", value_vars=[f"{controller}_kw", f"{other}_kw", "cap_kw", "pv_kw"],
                   var_name="series", value_name="kW")
    long["series"] = long.series.map({f"{controller}_kw": names[controller], f"{other}_kw": names[other],
                                      "cap_kw": "Hub cap from headroom", "pv_kw": "PV forecast"})
    order = [names[controller], names[other], "PV forecast", "Hub cap from headroom"]
    color = alt.Color("series:N", scale=alt.Scale(domain=order, range=[TEAL, "#9aa3ad", AMBER, RED]),
                      legend=alt.Legend(orient="top", title=None))
    dash = alt.StrokeDash("series:N", scale=alt.Scale(domain=order, range=[[1, 0], [5, 4], [1, 0], [2, 3]]),
                          legend=None)
    width = alt.condition(alt.datum.series == names[controller], alt.value(2.6), alt.value(1.6))
    lines = alt.Chart(long).mark_line(interpolate="monotone").encode(
        X_TIME, y, color=color, strokeDash=dash, strokeWidth=width,
        tooltip=[alt.Tooltip("ts:T", format="%H:%M"), "series:N", alt.Tooltip("kW:Q", format=".1f")])
    return _style(pv + lines, 230)


def transformer_loading(ts: pd.DataFrame, controller: str) -> alt.Chart:
    ts = _utc(ts, "ts")
    col = f"loading_{'lp' if controller == 'lp' else 'uncontrolled'}_pct"
    long = ts.melt(id_vars="ts", value_vars=[col, "loading_base_pct"], var_name="series", value_name="pct")
    long["series"] = long.series.map({col: "Base load + hub", "loading_base_pct": "Base load"})
    y = alt.Y("pct:Q", title="% of rating", axis=alt.Axis(**AXIS),
              scale=alt.Scale(domain=[0, max(110.0, float(long.pct.max()) + 5)]))
    lines = alt.Chart(long).mark_line(interpolate="monotone").encode(
        X_TIME, y, color=alt.Color("series:N", scale=alt.Scale(domain=["Base load + hub", "Base load"],
                                                                range=[INK, "#b8bec6"])),
        tooltip=[alt.Tooltip("ts:T", format="%H:%M"), "series:N", alt.Tooltip("pct:Q", format=".1f")])
    limit = alt.Chart(pd.DataFrame({"pct": [100.0]})).mark_rule(color=RED, strokeWidth=1.5).encode(y=alt.Y("pct:Q"))
    return _style(lines + limit, 190)


PRICE_BINS = (80.0, 140.0)


def price_strip(ts: pd.DataFrame) -> alt.Chart:
    ts = _utc(ts, "ts")
    h = ts.assign(hour=ts.ts.dt.floor("h")).groupby("hour", as_index=False).price_eur_mwh.mean()
    h["end"] = h.hour + pd.Timedelta(hours=1)
    lo, hi = PRICE_BINS
    h["band"] = pd.cut(h.price_eur_mwh, [-1e9, lo, hi, 1e9], labels=[f"under {lo:.0f}", f"{lo:.0f} to {hi:.0f}",
                                                                      f"over {hi:.0f}"]).astype(str)
    h["row"] = "price"
    return _style(alt.Chart(h).mark_rect(stroke="#fff", strokeWidth=1).encode(
        x=alt.X("hour:T", title=None, axis=alt.Axis(format="%H:%M", **AXIS)), x2="end:T",
        y=alt.Y("row:N", title=None, axis=None),
        color=alt.Color("band:N", title=None, legend=None, scale=alt.Scale(
            domain=[f"under {lo:.0f}", f"{lo:.0f} to {hi:.0f}", f"over {hi:.0f}"],
            range=["#dbe6f7", "#86a8e6", "#2f5fc4"])),
        tooltip=[alt.Tooltip("hour:T", format="%H:%M"), alt.Tooltip("price_eur_mwh:Q", format=".1f", title="€/MWh")]),
        34)


def gantt(sessions: pd.DataFrame, schedule: pd.DataFrame, charger_kw: float,
          day: tuple[pd.Timestamp, pd.Timestamp] | None = None, controller: str = "lp") -> alt.Chart:
    """Per-charger timeline: plugged-in windows, LP power (full or throttled), sessions not full at departure."""
    s = _utc(sessions, "connect_ts", "disconnect_ts")
    delivered = f"kwh_{controller}"
    schedule = _utc(schedule, "ts")
    s["charger"] = s.station_id.map(charger_label)
    dom = None
    if day is not None:
        dom = [pd.Timestamp(d).tz_convert("UTC").tz_localize(None).isoformat() for d in day]
    plugged = alt.Chart(s).mark_bar(color="#e5e7e3", height=14, cornerRadius=2).encode(
        x=alt.X("connect_ts:T", title=None, axis=alt.Axis(format="%H:%M", **AXIS),
                scale=alt.Scale(domain=dom) if dom else alt.Undefined), x2="disconnect_ts:T",
        y=alt.Y("charger:N", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=220, labelFont="IBM Plex Mono",
                                                      labelColor=MUTED, labelFontSize=11, domainColor="#d8dbd5",
                                                      tickColor="#d8dbd5")),
        tooltip=[alt.Tooltip("connect_ts:T", format="%H:%M", title="plugged in"),
                 alt.Tooltip("disconnect_ts:T", format="%H:%M", title="leaves"),
                 alt.Tooltip("kwh_requested:Q", format=".1f", title="kWh needed"),
                 alt.Tooltip(f"{delivered}:Q", format=".1f", title=f"kWh delivered ({controller})")])
    p = schedule[schedule.power_kw > 1e-6].copy()
    p["charger"] = p.charger_id.map(charger_label)
    p["end"] = p.ts + pd.Timedelta(minutes=15)
    p["mode"] = (p.power_kw >= 0.98 * charger_kw).map({True: "Full power", False: "Throttled"})
    power = alt.Chart(p).mark_bar(height=14).encode(
        x="ts:T", x2="end:T", y="charger:N",
        color=alt.Color("mode:N", legend=alt.Legend(orient="right", title=None),
                        scale=alt.Scale(domain=["Full power", "Throttled"], range=[TEAL, "#7cc4b5"])),
        tooltip=[alt.Tooltip("ts:T", format="%H:%M"), alt.Tooltip("power_kw:Q", format=".2f"), "binding_constraint:N"])
    short = s[s[delivered] < s.kwh_requested - 0.01]
    layers = plugged + power
    if len(short):
        layers += alt.Chart(short).mark_bar(height=16, fillOpacity=0, stroke=RED, strokeWidth=1.5).encode(
            x="connect_ts:T", x2="disconnect_ts:T", y="charger:N")
    n = len(set(s.charger) | set(p.charger))
    return _style(layers, max(120, 30 * n))


def charger_label(station_id: str) -> str:
    """'PALO ALTO CA / BRYANT #4#p1' -> 'Bryant #4 · port 1' (station name from the source data, port appended)."""
    name, _, port = str(station_id).rpartition("#p")
    name = name.split(" / ")[-1].title() if name else str(station_id)
    return f"{name} · port {port}" if port.isdigit() else name

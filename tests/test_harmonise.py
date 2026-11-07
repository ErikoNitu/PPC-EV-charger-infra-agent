"""GRI-22 harmonisation tests on synthetic data only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from gridsight.contracts.schemas import validate
from gridsight.data import harmonise as h
from gridsight.synthetic.generate import generate


def _sessions():
    return generate(days=3)["sessions"]


def test_clean_data_passes_untouched():
    s = _sessions()
    c = h.clean_sessions(h.harmonise_sessions({"synthetic": s}))
    assert len(c.sessions) == len(s) and c.flagged.empty
    validate("sessions", c.sessions)


def test_bad_records_are_flagged_not_dropped():
    s = _sessions().copy()
    s.loc[0, "kwh_delivered"] = -5.0
    s.loc[1, "disconnect_ts"] = s.loc[1, "connect_ts"] - pd.Timedelta(minutes=5)
    s = pd.concat([s, s.iloc[[2]]], ignore_index=True)
    s.loc[3, "station_id"] = None
    c = h.clean_sessions(h.harmonise_sessions({"synthetic": s}))
    assert len(c.sessions) + len(c.flagged) == len(s) == c.n_input
    flags = dict(zip(c.flagged["session_id"], c.flagged["dq_flag"], strict=True))
    assert flags[s.loc[0, "session_id"]] == h.F_NEG_KWH
    assert flags[s.loc[1, "session_id"]] == h.F_DEPART
    assert flags[s.loc[3, "session_id"]] == h.F_MISSING
    assert (c.flagged["dq_flag"] == h.F_DUP).sum() == 1
    validate("sessions", c.sessions)


def test_harmonise_multi_source_utc_and_missing_columns():
    a = pd.DataFrame(dict(session_id=["a1"], city="x", site_id="s", station_id="st",
                          connect_ts=["2025-01-01 10:00"], disconnect_ts=["2025-01-01 12:00"],
                          kwh_delivered=[5.0]))
    b = _sessions().head(2)
    out = h.harmonise_sessions({"acn": a, "synthetic": b}, source_tz={"acn": "America/Los_Angeles"})
    assert set(out.source) == {"acn", "synthetic"}
    assert out.loc[0, "connect_ts"] == pd.Timestamp("2025-01-01 18:00", tz="UTC")
    c = h.clean_sessions(out)
    assert c.flagged.empty
    validate("sessions", c.sessions)


def test_site_hourly_flags_gap_suspect_and_weather():
    d = generate(days=5)
    s, w = d["sessions"].copy(), d["weather"].copy()
    s = s[s.site_id == "site0"]
    mid = s.connect_ts.min().ceil("h") + pd.Timedelta(days=2)
    s = s[~((s.connect_ts >= mid) & (s.connect_ts < mid + pd.Timedelta(hours=30)))]
    bad = s.iloc[[0]].copy()
    bad["session_id"] = "bad-1"
    bad["kwh_delivered"] = -1.0
    w.loc[w.index[10], "temp_c"] = np.nan  # single NaN -> imputed
    w.loc[w.index[50:60], "temp_c"] = np.nan  # long NaN run -> stays NaN
    c = h.clean_sessions(h.harmonise_sessions({"synthetic": pd.concat([s, bad])}))
    sh = h.build_site_hourly(c.sessions, c.flagged, w)
    validate("site_hourly", sh)
    flags = " ".join(sh.data_quality_flag)
    for code in (h.F_GAP, h.F_SUSPECT, h.F_W_NAN, h.F_W_IMPUTED):
        assert code in flags
    assert sh.set_index("ts").loc[mid + pd.Timedelta(hours=5), "energy_kwh"] == 0.0
    assert np.isclose(sh.energy_kwh.sum(), c.sessions.kwh_delivered.sum())


def test_report_numbers_come_from_data(tmp_path):
    d = generate()
    s, w = h.inject_faults(d["sessions"], d["weather"])
    c = h.clean_sessions(h.harmonise_sessions({"synthetic": s}))
    sh = h.build_site_hourly(c.sessions, c.flagged, w)
    text = h.build_report(c, sh)
    assert f"| Flagged and excluded (kept in flagged table) | {len(c.flagged)} |" in text
    assert h.F_NEG_KWH in text and h.F_DEPART in text
    p = h.write_report(text, tmp_path / "r" / "q.md")
    assert p.read_text() == text

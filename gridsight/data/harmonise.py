"""Harmonisation, cleaning, `site_hourly` and the data-quality report (GRI-22, plan D9).

Pipeline
    harmonise_sessions   many source frames -> one `sessions` schema, UTC timestamps
    clean_sessions       split into contract-valid sessions and a *flagged* table; nothing is dropped
                         silently: every excluded row keeps its original values plus a `dq_flag`
    clean_weather        reindex to the full hourly grid, interpolate short gaps, flag NaN/missing hours
    build_site_hourly    hourly demand per site with a `data_quality_flag` (never "ok" for suspect rows)
    build_report         markdown report whose every number is computed from the tables

Conventions
    * `n_sessions` / `energy_kwh` are attributed to the hour the session was plugged in (as in the
      synthetic generator).
    * Flags are `;`-joined, sorted reason codes; `ok` means no reason applies.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from gridsight.contracts.schemas import CONTRACTS, validate

SESSION_COLS = list(CONTRACTS["sessions"][0])
TS_COLS = ["connect_ts", "disconnect_ts", "done_charging_ts", "requested_departure_ts"]
REQUIRED = ["session_id", "source", "city", "site_id", "station_id", "connect_ts", "disconnect_ts",
            "kwh_delivered"]

F_NEG_KWH = "negative_kwh"
F_DEPART = "departure_before_arrival"
F_DUP = "duplicate_session"
F_MISSING = "missing_required_field"
F_GAP = "missing_hours"
F_SUSPECT = "suspect_sessions_excluded"
F_W_NAN = "weather_nan"
F_W_IMPUTED = "weather_imputed"

MAX_WEATHER_FILL_HOURS = 3
MIN_GAP_HOURS = 24  # a run of this many empty hours at a site is treated as missing data, not demand


def _to_utc(series: pd.Series, source_tz: str | None) -> pd.Series:
    """Parse to tz-aware UTC. Naive values are interpreted in `source_tz` (UTC when None)."""
    ts = pd.to_datetime(series, errors="coerce")
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(source_tz or "UTC", ambiguous="NaT", nonexistent="NaT")
    return ts.dt.tz_convert("UTC")


def harmonise_sessions(frames: Mapping[str, pd.DataFrame],
                       source_tz: Mapping[str, str] | None = None) -> pd.DataFrame:
    """Merge per-source frames (already in contract column names) into one `sessions` schema.

    Missing optional columns are added as null, naive timestamps are localised with
    `source_tz[source]` and converted to UTC. Values are not judged here; see `clean_sessions`.
    """
    source_tz = source_tz or {}
    parts = []
    for name, df in frames.items():
        d = df.copy()
        for c in SESSION_COLS:
            if c not in d.columns:
                d[c] = pd.NA
        d["source"] = d["source"].where(d["source"].notna(), name)
        for c in TS_COLS:
            d[c] = _to_utc(d[c], source_tz.get(name))
        d["kwh_delivered"] = pd.to_numeric(d["kwh_delivered"], errors="coerce").astype(float)
        d["kwh_requested"] = pd.to_numeric(d["kwh_requested"], errors="coerce").astype(float)
        for c in ("session_id", "city", "site_id", "station_id"):
            d[c] = d[c].astype(object).where(d[c].notna(), None)
        parts.append(d[SESSION_COLS])
    if not parts:
        return pd.DataFrame(columns=SESSION_COLS)
    return pd.concat(parts, ignore_index=True)


@dataclass
class CleanedSessions:
    sessions: pd.DataFrame  # contract-valid
    flagged: pd.DataFrame   # excluded rows, original values + `dq_flag`
    n_input: int


def clean_sessions(df: pd.DataFrame) -> CleanedSessions:
    """Flag bad records; return valid sessions and the flagged table (union is the input)."""
    d = df.reset_index(drop=True).copy()
    reasons: list[list[str]] = [[] for _ in range(len(d))]

    def add(mask: pd.Series, code: str) -> None:
        for i in np.flatnonzero(mask.to_numpy()):
            reasons[i].append(code)

    add(d[REQUIRED].isna().any(axis=1), F_MISSING)
    add(d["kwh_delivered"] < 0, F_NEG_KWH)
    add(d["disconnect_ts"] < d["connect_ts"], F_DEPART)
    # duplicates: same (source, session_id); the first occurrence stays, later copies are flagged
    add(d.duplicated(["source", "session_id"], keep="first") & d["session_id"].notna(), F_DUP)

    d["dq_flag"] = [";".join(sorted(r)) if r else "ok" for r in reasons]
    bad = d["dq_flag"] != "ok"
    good = d.loc[~bad, SESSION_COLS].reset_index(drop=True)
    flagged = d.loc[bad].reset_index(drop=True)
    if len(good):
        validate("sessions", good)
    return CleanedSessions(good, flagged, len(d))


def clean_weather(weather: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Hourly weather on the full [start, end] grid with a `weather_flag` column.

    Missing hours and NaN values are flagged. Gaps up to MAX_WEATHER_FILL_HOURS are linearly
    interpolated (flag `weather_imputed`); longer gaps stay NaN (flag `weather_nan`).
    """
    grid = pd.date_range(start.floor("h"), end.floor("h"), freq="h", tz="UTC")
    w = weather.drop_duplicates("ts").set_index("ts")[["temp_c", "precip_mm"]].reindex(grid)
    w.index.name = "ts"
    was_nan = w.isna().any(axis=1)
    filled = w.interpolate(limit=MAX_WEATHER_FILL_HOURS, limit_area="inside")
    still_nan = filled.isna().any(axis=1)
    flag = np.where(still_nan, F_W_NAN, np.where(was_nan, F_W_IMPUTED, "ok"))
    out = filled.reset_index()
    out["weather_flag"] = flag
    return out


def _join_flags(parts: list[pd.Series]) -> pd.Series:
    df = pd.concat(parts, axis=1)
    return df.apply(lambda r: ";".join(sorted({x for x in r if x and x != "ok"})) or "ok", axis=1)


def _gap_mask(n_sessions: pd.Series, min_run: int) -> pd.Series:
    """True for hours inside runs of >= min_run consecutive zero-session hours."""
    zero = n_sessions.eq(0)
    run_id = (zero != zero.shift()).cumsum()
    run_len = zero.groupby(run_id).transform("size")
    return zero & (run_len >= min_run)


def build_site_hourly(sessions: pd.DataFrame, flagged: pd.DataFrame | None = None,
                      weather: pd.DataFrame | None = None, min_gap_hours: int = MIN_GAP_HOURS,
                      ) -> pd.DataFrame:
    """Hourly demand per site over each site's own first..last observed hour.

    Flags per row: `missing_hours` (long run with no sessions), `suspect_sessions_excluded` (a flagged
    session started in that hour and was kept out of the energy sum), `weather_nan` /
    `weather_imputed` (weather quality at that hour). Suspect rows are kept, never dropped.
    """
    flagged = flagged if flagged is not None else pd.DataFrame(columns=["site_id", "connect_ts"])
    s = sessions.assign(ts=sessions["connect_ts"].dt.floor("h"))
    agg = s.groupby(["site_id", "ts"]).agg(energy_kwh=("kwh_delivered", "sum"),
                                           n_sessions=("session_id", "count"))
    fl = flagged.dropna(subset=["site_id", "connect_ts"]).copy()
    fl["ts"] = fl["connect_ts"].dt.floor("h")
    fl_hours = set(zip(fl["site_id"], fl["ts"], strict=True))

    w = None
    if weather is not None and len(sessions):
        w = clean_weather(weather, s["ts"].min(), s["ts"].max()).set_index("ts")["weather_flag"]

    out = []
    for site, g in agg.groupby(level="site_id"):
        g = g.droplevel("site_id")
        idx = pd.date_range(g.index.min(), g.index.max(), freq="h", tz="UTC")
        g = g.reindex(idx)
        g["energy_kwh"] = g["energy_kwh"].fillna(0.0).astype(float)
        g["n_sessions"] = g["n_sessions"].fillna(0).astype(int)
        parts = [pd.Series(np.where(_gap_mask(g["n_sessions"], min_gap_hours), F_GAP, "ok"), index=idx),
                 pd.Series([F_SUSPECT if (site, t) in fl_hours else "ok" for t in idx], index=idx)]
        if w is not None:
            parts.append(w.reindex(idx).fillna(F_W_NAN))
        g["data_quality_flag"] = _join_flags(parts)
        g.index.name = "ts"
        g = g.reset_index()
        g.insert(0, "site_id", site)
        out.append(g)
    cols = list(CONTRACTS["site_hourly"][0])
    res = pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)
    return validate("site_hourly", res) if len(res) else res


def build_report(cleaned: CleanedSessions, site_hourly: pd.DataFrame,
                 weather_clean: pd.DataFrame | None = None, title_note: str = "") -> str:
    """Markdown data-quality report; every number is computed from the inputs."""
    L = ["# Data-quality report", ""]
    if title_note:
        L += [f"_{title_note}_", ""]
    n_bad, n_good = len(cleaned.flagged), len(cleaned.sessions)
    L += ["## Sessions", "", "| Measure | Count |", "|---|---|",
          f"| Input rows | {cleaned.n_input} |", f"| Valid (in `sessions`) | {n_good} |",
          f"| Flagged and excluded (kept in flagged table) | {n_bad} |", ""]
    L += ["### Flagged rows by reason", "", "| Reason | Rows |", "|---|---|"]
    counts: dict[str, int] = {}
    for f in cleaned.flagged["dq_flag"]:
        for code in f.split(";"):
            counts[code] = counts.get(code, 0) + 1
    L += [f"| {k} | {v} |" for k, v in sorted(counts.items())] or ["| none | 0 |"]
    L += ["", "### Valid sessions by source", "", "| Source | Rows |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in cleaned.sessions["source"].value_counts().sort_index().items()]
    L += ["", "## site_hourly", "", f"Rows: {len(site_hourly)}; sites: {site_hourly['site_id'].nunique()}",
          "", "| Flag | Rows |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in site_hourly["data_quality_flag"].value_counts().sort_index().items()]
    if weather_clean is not None:
        L += ["", "## Weather", "", "| Flag | Hours |", "|---|---|"]
        L += [f"| {k} | {v} |" for k, v in weather_clean["weather_flag"].value_counts().sort_index().items()]
    return "\n".join(L) + "\n"


def write_report(text: str, path: str | Path = "reports/data_quality_report.md") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def inject_faults(sessions: pd.DataFrame, weather: pd.DataFrame, seed: int = 0,
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically corrupt synthetic data so the cleaning rules have something to catch."""
    rng = np.random.default_rng(seed)
    s, w = sessions.copy(), weather.copy()
    pick = rng.choice(len(s), 12, replace=False)
    s.loc[s.index[pick[:4]], "kwh_delivered"] *= -1
    rows = s.index[pick[4:8]]
    s.loc[rows, "disconnect_ts"] = s.loc[rows, "connect_ts"] - pd.Timedelta(hours=1)
    s = pd.concat([s, s.iloc[pick[8:10]]], ignore_index=True)  # duplicates
    s.loc[s.index[pick[10]], "station_id"] = None
    w.loc[w.index[rng.choice(len(w), 10, replace=False)], "temp_c"] = np.nan
    w = w.drop(w.index[100:110])  # missing hours
    return s, w


def main(out: str = "reports/data_quality_report.md") -> Path:
    from gridsight.synthetic.generate import generate

    d = generate()
    sess, wx = inject_faults(d["sessions"], d["weather"])
    cleaned = clean_sessions(harmonise_sessions({"synthetic": sess}))
    wc = clean_weather(wx, cleaned.sessions["connect_ts"].min().floor("h"),
                       cleaned.sessions["connect_ts"].max().floor("h"))
    sh = build_site_hourly(cleaned.sessions, cleaned.flagged, wx)
    note = ("Generated by `python -m gridsight.data.harmonise` from SYNTHETIC data with deterministic "
            "injected faults (real session fetchers, GRI-10, are not merged yet).")
    return write_report(build_report(cleaned, sh, wc, note), out)


if __name__ == "__main__":
    print(main())

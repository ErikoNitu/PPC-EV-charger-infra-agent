"""CPU session-arrival model and joint empirical dwell/energy proxy sampler.

Only fully observed training sessions enter either component. Generated energy is
a proxy learned from delivered energy, never an estimate of unmet driver demand.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gridsight.contracts.config import load_config
from gridsight.contracts.schemas import CONTRACTS, validate
from gridsight.features.calendar import COUNTRIES, calendar_features

VERSION = 1
ENERGY_LABEL = "historical_delivered_energy_proxy"
FEATURES = ["site_code", "hour", "weekday", "month", "is_holiday", "is_pre_holiday", "is_post_holiday"]
JOINT_COLUMNS = ["site_id", "city", "hour", "weekday", "dwell_hours", "energy_proxy_kwh"]


def _utc(value, label: str, *, date_ok: bool = False) -> pd.Timestamp:
    try:
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp):
            raise ValueError("timestamp is missing")
        if timestamp.tzinfo is None:
            if not date_ok:
                raise ValueError("include a UTC timezone, for example 2019-07-01T00:00:00Z")
            timestamp = timestamp.tz_localize("UTC")
        return timestamp.tz_convert("UTC")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {label}: {exc}") from exc


def _calendar(ts, calendar):
    local = pd.DatetimeIndex(ts).tz_convert(COUNTRIES[calendar][2])
    return pd.DataFrame({"hour": local.hour, "weekday": local.dayofweek, "month": local.month,
                         **calendar_features(pd.DatetimeIndex(ts), calendar)})


def _empty_sessions():
    frame = pd.DataFrame({column: pd.Series(dtype="object") for column in CONTRACTS["sessions"][0]})
    for column in ("connect_ts", "disconnect_ts", "done_charging_ts", "requested_departure_ts"):
        frame[column] = pd.Series(dtype="datetime64[ns, UTC]")
    for column in ("kwh_delivered", "kwh_requested", "energy_proxy_kwh"):
        frame[column] = pd.Series(dtype="float64")
    frame["is_proxy"] = pd.Series(dtype="bool")
    frame["energy_label"] = pd.Series(dtype="object")
    return frame


class SessionModel:
    def __init__(self, arrivals, joint: pd.DataFrame, metadata: dict):
        self.arrivals, self.joint, self.metadata = arrivals, joint, metadata
        self._site_donors = {site: frame for site, frame in joint.groupby("site_id", sort=False)}
        self._donor_pools = {}

    @property
    def sites(self) -> list[str]:
        return list(self.metadata["sites"])

    @classmethod
    def fit(cls, sessions: pd.DataFrame, *, train_start, train_end, calendar="US", seed=42, rounds=150):
        """Fit inside [train_start, train_end), with disconnect strictly before end.

        Date-only boundaries mean midnight UTC. Missing arrivals are interpreted as
        zero counts from each site's first retained arrival to the training cutoff;
        source outages cannot be distinguished without an observation-coverage table.
        """
        import lightgbm as lgb

        start, end = _utc(train_start, "training start", date_ok=True), _utc(train_end, "training end", date_ok=True)
        if start >= end or start != start.floor("h") or end != end.floor("h"):
            raise ValueError("Training boundaries must be ordered and aligned to whole UTC hours")
        if calendar not in COUNTRIES or seed < 0 or rounds < 1:
            raise ValueError("Use calendar US or RO, a nonnegative seed, and positive rounds")
        if "connect_ts" not in sessions or "disconnect_ts" not in sessions:
            raise ValueError("Session training needs connect_ts and disconnect_ts")
        # Filter timestamps before inspecting labels: later partitions/outcomes are
        # neither validated nor used to fit vocabularies, profiles or normalizers.
        for column in ("connect_ts", "disconnect_ts"):
            if not isinstance(sessions[column].dtype, pd.DatetimeTZDtype) or str(sessions[column].dt.tz) != "UTC":
                raise ValueError(f"{column} must be timezone-aware UTC")
        in_window = sessions.connect_ts.ge(start) & sessions.connect_ts.lt(end)
        completed = sessions.disconnect_ts.lt(end)
        train = sessions.loc[in_window & completed].copy()
        validate("sessions", train)
        if train.session_id.duplicated().any():
            raise ValueError("Training session_id values must be unique")
        if not np.isfinite(train.kwh_delivered.to_numpy(dtype=float)).all():
            raise ValueError("Training delivered-energy labels must be finite")
        dwell = (train.disconnect_ts - train.connect_ts).dt.total_seconds() / 3600
        inconsistent = dwell.eq(0) & train.kwh_delivered.gt(0)
        excluded_inconsistent = int(inconsistent.sum())
        train = train.loc[~inconsistent].reset_index(drop=True)
        if train.empty:
            raise ValueError("No fully observed, physically consistent training sessions before the cutoff")
        cal = _calendar(pd.DatetimeIndex(train.connect_ts), calendar)
        joint = pd.DataFrame({"site_id": train.site_id, "city": train.city,
                              "hour": cal.hour, "weekday": cal.weekday,
                              "dwell_hours": (train.disconnect_ts - train.connect_ts).dt.total_seconds() / 3600,
                              "energy_proxy_kwh": train.kwh_delivered.astype(float)})
        sites = sorted(train.site_id.unique())
        count_frames, coverage = [], []
        for site in sites:
            observed = train.loc[train.site_id == site, "connect_ts"].dt.floor("h").value_counts()
            first = observed.index.min()
            hours = pd.date_range(first, end, freq="h", inclusive="left")
            counts = observed.reindex(hours, fill_value=0).to_numpy(dtype=float)
            count_frames.append(pd.DataFrame({"site_id": site, "ts": hours, "n": counts}))
            coverage.append({"site_id": site, "start": first.isoformat(), "end": end.isoformat(), "hours": len(hours)})
        hourly = pd.concat(count_frames, ignore_index=True)
        features = _calendar(pd.DatetimeIndex(hourly.ts), calendar)
        features.insert(0, "site_code", pd.Categorical(hourly.site_id, categories=sites).codes)
        arrivals = lgb.train(
            {"objective": "poisson", "num_leaves": 15, "min_data_in_leaf": 20, "learning_rate": 0.05,
             "num_threads": 1, "verbosity": -1, "deterministic": True, "force_col_wise": True, "seed": seed},
            lgb.Dataset(features[FEATURES], label=hourly.n, categorical_feature=["site_code"]), num_boost_round=rounds)
        hourly["hour_of_week"] = features.weekday * 24 + features.hour
        seasonal = hourly.groupby(["site_id", "hour_of_week"], as_index=False).n.mean().rename(columns={"n": "rate"})
        metadata = {"version": VERSION, "features": FEATURES, "sites": sites, "train_start": start.isoformat(),
                    "train_end": end.isoformat(), "calendar": calendar, "timezone": COUNTRIES[calendar][2],
                    "seed": int(seed), "rounds": int(rounds), "arrival_backend": "lightgbm_poisson",
                    "arrival_selection": "lightgbm_poisson",
                    "sources": sorted(train.source.unique()), "source_is_synthetic": bool((train.source == "synthetic").all()),
                    "energy_label": ENERGY_LABEL, "training_sessions": len(train),
                    "latest_training_disconnect": train.disconnect_ts.max().isoformat(),
                    "excluded_unfinished_sessions": int((in_window & ~completed).sum()),
                    "excluded_zero_duration_positive_energy": excluded_inconsistent,
                    "zero_energy_sessions": int(train.kwh_delivered.eq(0).sum()),
                    "zero_duration_zero_energy_sessions": int(joint.dwell_hours.eq(0).sum()),
                    "coverage": coverage,
                    "coverage_assumption": "Unrecorded hours after each site's first training arrival are zero; outages are unknown.",
                    "outcome_selection": "Only training connections with disconnect strictly before train_end; cutoff-crossing outcomes excluded.",
                    "joint_sampling": "Sample dwell and delivered-energy proxy together from one site/calendar-conditioned training donor.",
                    "seasonal_rates": seasonal.to_dict("records"),
                    "site_rates": hourly.groupby("site_id").n.mean().to_dict()}
        return cls(arrivals, joint, metadata)

    def _grid(self, start, site_id, horizon_h):
        start = _utc(start, "forecast start")
        if site_id not in self.sites:
            raise ValueError(f"Unknown session-model site {site_id!r}; choose one of {self.sites}")
        if not np.isfinite(horizon_h) or horizon_h <= 0:
            raise ValueError("Forecast horizon must be finite and positive")
        end = start + pd.Timedelta(hours=float(horizon_h))
        hours = pd.date_range(start.floor("h"), (end - pd.Timedelta(nanoseconds=1)).floor("h"), freq="h")
        left = pd.DatetimeIndex([max(t, start) for t in hours])
        right = pd.DatetimeIndex([min(t + pd.Timedelta(hours=1), end) for t in hours])
        exposure = (right - left).total_seconds() / 3600
        return hours, left, right, np.asarray(exposure)

    def predict_arrivals(self, start, site_id, horizon_h=24) -> pd.DataFrame:
        hours, left, _, exposure = self._grid(start, site_id, horizon_h)
        features = _calendar(hours, self.metadata["calendar"])
        features.insert(0, "site_code", self.sites.index(site_id))
        rates = np.asarray(self.arrivals.predict(features[FEATURES], num_threads=1), dtype=float)
        if rates.shape != (len(hours),) or not np.isfinite(rates).all() or (rates < 0).any():
            raise ValueError("Session arrival model produced invalid rates")
        lookup = {(row["site_id"], int(row["hour_of_week"])): row["rate"] for row in self.metadata["seasonal_rates"]}
        baseline = [lookup.get((site_id, int(d * 24 + h)), self.metadata["site_rates"][site_id])
                    for d, h in zip(features.weekday, features.hour)]
        selection = self.metadata.get("arrival_selection", "lightgbm_poisson")
        if selection not in {"lightgbm_poisson", "seasonal_baseline"}:
            raise ValueError(f"Unknown arrival model selection {selection!r}")
        model_arrivals, seasonal = rates * exposure, np.asarray(baseline) * exposure
        return pd.DataFrame({"site_id": site_id, "ts": left, "exposure_h": exposure,
                             "model_arrivals": model_arrivals,
                             "expected_arrivals": seasonal if selection == "seasonal_baseline" else model_arrivals,
                             "seasonal_baseline": seasonal})

    def _donors(self, site_id, hour, weekday):
        key = (site_id, int(hour), int(weekday))
        if key in self._donor_pools:
            return self._donor_pools[key]
        site = self._site_donors[site_id]
        for mask in ((site.hour == hour) & (site.weekday == weekday),
                     (site.hour == hour) & ((site.weekday >= 5) == (weekday >= 5)), site.hour == hour):
            pool = site[mask]
            if len(pool) >= 5:
                self._donor_pools[key] = pool
                return pool
        self._donor_pools[key] = site
        return site

    def predict_behavior(self, start, site_id, horizon_h=24) -> pd.DataFrame:
        forecast = self.predict_arrivals(start, site_id, horizon_h)
        features = _calendar(pd.DatetimeIndex(forecast.ts), self.metadata["calendar"])
        pools = [self._donors(site_id, row.hour, row.weekday) for row in features.itertuples()]
        forecast["dwell_hours"] = [float(pool.dwell_hours.mean()) for pool in pools]
        forecast["energy_proxy_kwh"] = [float(pool.energy_proxy_kwh.mean()) for pool in pools]
        return forecast

    def sample_scenarios(self, start, site_id, horizon_h=24, seed=42) -> pd.DataFrame:
        """One reproducible Poisson-arrival scenario with joint observed donor pairs."""
        if seed < 0:
            raise ValueError("Scenario seed must be nonnegative")
        forecast = self.predict_arrivals(start, site_id, horizon_h)
        hours, left, right, _ = self._grid(start, site_id, horizon_h)
        features = _calendar(hours, self.metadata["calendar"])
        rng, rows = np.random.default_rng(seed), []
        counts = rng.poisson(forecast.expected_arrivals.to_numpy())
        for i, count in enumerate(counts):
            pool = self._donors(site_id, features.hour.iloc[i], features.weekday.iloc[i])
            for _ in range(int(count)):
                donor = pool.iloc[int(rng.integers(len(pool)))]
                connected = left[i] + pd.Timedelta(seconds=float(rng.random()) * (right[i] - left[i]).total_seconds())
                energy = float(donor.energy_proxy_kwh)
                rows.append({"session_id": f"sample:{site_id}:{seed}:{left[0].value}:{len(rows)}",
                             "source": "synthetic", "city": str(donor.city), "site_id": site_id,
                             "station_id": f"sampled-vehicle-{len(rows)}", "connect_ts": connected,
                             "disconnect_ts": connected + pd.Timedelta(hours=float(donor.dwell_hours)),
                             "done_charging_ts": pd.NaT, "kwh_delivered": energy, "kwh_requested": np.nan,
                             "requested_departure_ts": pd.NaT, "energy_proxy_kwh": energy,
                             "is_proxy": True, "energy_label": ENERGY_LABEL})
        if not rows:
            return validate("sessions", _empty_sessions())
        frame = pd.DataFrame(rows).sort_values(["connect_ts", "session_id"]).reset_index(drop=True)
        for column in ("connect_ts", "disconnect_ts", "done_charging_ts", "requested_departure_ts"):
            frame[column] = pd.to_datetime(frame[column], utc=True)
        return validate("sessions", frame)

    def save(self, directory):
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        self.arrivals.save_model(str(out / "arrivals.txt"))
        self.joint[JOINT_COLUMNS].to_parquet(out / "joint_sessions.parquet", index=False)
        (out / "behavior_model.json").write_text(json.dumps(self.metadata, indent=2) + "\n")

    @classmethod
    def load(cls, directory):
        import lightgbm as lgb

        out = Path(directory)
        try:
            meta = json.loads((out / "behavior_model.json").read_text())
            if (meta["version"] != VERSION or meta["features"] != FEATURES or meta["calendar"] not in COUNTRIES
                    or not meta["sites"] or meta["energy_label"] != ENERGY_LABEL):
                raise ValueError("incompatible behavior model; retrain")
            joint = pd.read_parquet(out / "joint_sessions.parquet")[JOINT_COLUMNS]
            if (joint.empty or set(joint.site_id) != set(meta["sites"])
                    or not np.isfinite(joint[["dwell_hours", "energy_proxy_kwh"]].to_numpy()).all()
                    or (joint[["dwell_hours", "energy_proxy_kwh"]] < 0).any().any()
                    or (joint.dwell_hours.eq(0) & joint.energy_proxy_kwh.gt(0)).any()):
                raise ValueError("invalid joint duration/energy training artifact")
            return cls(lgb.Booster(model_file=str(out / "arrivals.txt")), joint, meta)
        except Exception as exc:
            raise ValueError(f"Cannot load session model from {out}: {exc}") from exc


def train_sessions(source: str | Path, out: str | Path, config_path=None, calendar="US", rounds=150):
    """Read train-only parquet records using predicates before creating a DataFrame."""
    cfg = load_config(config_path) if config_path else load_config()
    start = _utc(cfg["splits"]["train"][0], "training start", date_ok=True)
    # Config train endpoints are inclusive dates. The following midnight is exclusive.
    end = _utc(cfg["splits"]["train"][1], "training last day", date_ok=True) + pd.Timedelta(days=1)
    out, source = Path(out), Path(source)
    if (out / "behavior_model.json").exists():
        raise ValueError(f"{out} already contains a session model; choose a new output directory")
    path = source / "sessions.parquet" if source.is_dir() else source
    if not path.is_file():
        raise ValueError(f"No sessions parquet at {path}; fetch an existing supported dataset first")
    sessions = pd.read_parquet(path, filters=[("connect_ts", ">=", start), ("connect_ts", "<", end),
                                             ("disconnect_ts", "<", end)])
    model = SessionModel.fit(sessions, train_start=start, train_end=end, calendar=calendar,
                             seed=cfg["seeds"]["global"], rounds=rounds)
    model.metadata["source_path"] = str(path)
    model.metadata["excluded_unfinished_sessions"] = None
    model.metadata["unfinished_count_scope"] = "Unknown: unfinished sessions were excluded by the parquet read predicate."
    model.metadata["read_filter"] = {"connect_start_inclusive": start.isoformat(), "connect_end_exclusive": end.isoformat(),
                                     "disconnect_before": end.isoformat()}
    model.save(out)
    return model

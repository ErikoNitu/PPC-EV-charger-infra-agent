"""Named entry points. Workers implement these; they do not rename them."""
from __future__ import annotations

from typing import Protocol

import pandas as pd


class Forecaster(Protocol):
    def fit(self, site_hourly: pd.DataFrame, weather: pd.DataFrame) -> None: ...
    def predict(self, site_ids: list[str], start: pd.Timestamp, horizon_h: int = 24) -> pd.DataFrame:
        """Returns `forecast` contract."""
    def explain(self, forecast: pd.DataFrame) -> pd.DataFrame: ...


class GridModel(Protocol):
    def build(self, grid_zones: pd.DataFrame) -> None: ...
    def check(self, extra_load_kw: pd.DataFrame) -> pd.DataFrame:
        """Returns `grid_check_result` contract."""


class Planner(Protocol):
    def score(self, cells: pd.DataFrame, forecasts: pd.DataFrame, grid: GridModel) -> pd.DataFrame: ...
    def select(self, assessments: pd.DataFrame, budget_eur: float, n_sites: int) -> pd.DataFrame: ...


class Controller(Protocol):
    def step(self, state: dict, forecast: pd.DataFrame, headroom_kw: float) -> pd.DataFrame:
        """Returns `schedule` rows for the next horizon."""

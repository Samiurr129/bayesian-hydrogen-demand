"""Synthetic corridor data. Every value here is simulated from stated assumptions.

No real corridor, station, traffic or sales data are used anywhere in this project.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Stated synthetic assumptions (not measurements)
STATIONS = ["Station A", "Station B", "Station C", "Station D", "Station E", "Station F"]
POSITION_KM = np.array([0, 55, 110, 165, 220, 275], dtype=float)
BASE_TRUCK_FLOW = np.array([900, 1400, 2100, 1800, 1200, 750], dtype=float)  # trucks/day, assumed
N_DAYS = 180
MEAN_KG_PER_FILL = 28.0
KG_LOG_SIGMA = 0.25
CAPACITY_KG_PER_DAY = 500.0

# True values used only to simulate the synthetic data, so recovery can be checked.
TRUE_BETA = np.array([2.20, 0.60, -0.40, 0.15])
PARAM_NAMES = ["intercept", "log_truck_flow_z", "weekend", "trend_per_month"]
SCENARIOS = {"Low adoption": 0.5, "Central adoption": 1.0, "High adoption": 1.8}


def flow_zscores() -> np.ndarray:
    log_flow = np.log(BASE_TRUCK_FLOW)
    return (log_flow - log_flow.mean()) / log_flow.std(ddof=0)


def make_design(station_idx: np.ndarray, weekend: np.ndarray, month: np.ndarray) -> np.ndarray:
    """Columns: intercept, standardised log truck flow, weekend flag, centred month."""
    return np.column_stack(
        [np.ones(len(station_idx)), flow_zscores()[station_idx], weekend, month - 3.0]
    )


def generate_synthetic(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for s, name in enumerate(STATIONS):
        for day in range(N_DAYS):
            weekend = 1.0 if day % 7 in (5, 6) else 0.0
            month = day / 30.0
            x = make_design(np.array([s]), np.array([weekend]), np.array([month]))[0]
            lam = float(np.exp(x @ TRUE_BETA))
            events = int(rng.poisson(lam))
            # Daily mean fill size varies a little around the assumed 28 kg.
            mu = np.log(MEAN_KG_PER_FILL) - KG_LOG_SIGMA**2 / 2
            mean_fill = float(rng.lognormal(mu, KG_LOG_SIGMA))
            rows.append(
                {
                    "station": name,
                    "position_km": POSITION_KM[s],
                    "assumed_trucks_per_day": BASE_TRUCK_FLOW[s],
                    "day": day,
                    "month": round(month, 3),
                    "weekend": int(weekend),
                    "refuelling_events": events,
                    "kg_demand": round(events * mean_fill, 2),
                    "data_type": "synthetic",
                }
            )
    return pd.DataFrame(rows)


def design_from_frame(df: pd.DataFrame) -> np.ndarray:
    idx = df["station"].map({name: i for i, name in enumerate(STATIONS)}).to_numpy()
    return make_design(idx, df["weekend"].to_numpy(dtype=float), df["month"].to_numpy(dtype=float))

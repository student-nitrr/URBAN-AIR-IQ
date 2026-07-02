from __future__ import annotations

import io
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "timestamp",
    "city",
    "ward",
    "latitude",
    "longitude",
    "pm25",
    "pm10",
    "no2",
    "so2",
    "co",
    "o3",
    "temperature",
    "humidity",
    "wind_speed",
    "traffic_index",
    "construction_index",
    "industry_index",
    "fire_index",
    "population",
    "hospital_beds",
    "school_count",
    "elderly_pct",
    "outdoor_workers_pct",
    "aqi",
}


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(
            "CSV is missing required columns: " + ", ".join(sorted(missing))
        )

    clean = df.copy()
    clean["timestamp"] = pd.to_datetime(clean["timestamp"], errors="coerce")
    clean = clean.dropna(subset=["timestamp", "city", "ward"])
    clean = clean.sort_values(["city", "ward", "timestamp"]).reset_index(drop=True)
    return clean


def load_csv_bytes(csv_bytes: bytes) -> pd.DataFrame:
    return validate_data(pd.read_csv(io.BytesIO(csv_bytes)))


def load_csv_path(path: str | Path) -> pd.DataFrame:
    return validate_data(pd.read_csv(path))


def city_latest_snapshot(df: pd.DataFrame, city: str) -> pd.DataFrame:
    city_df = df[df["city"] == city].copy()
    if city_df.empty:
        return city_df

    latest_time = city_df["timestamp"].max()
    return city_df[city_df["timestamp"] == latest_time].copy()

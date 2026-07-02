from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error


FEATURES = [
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
    "hour",
    "dayofweek",
]


@dataclass
class ForecastBundle:
    model: RandomForestRegressor
    rmse: float
    features: list[str]


def _feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"])
    result["hour"] = result["timestamp"].dt.hour
    result["dayofweek"] = result["timestamp"].dt.dayofweek
    return result


def train_forecast_model(df: pd.DataFrame) -> ForecastBundle:
    model_df = _feature_frame(df)
    model_df = model_df.sort_values(["city", "ward", "timestamp"])
    model_df["target_aqi"] = model_df.groupby(["city", "ward"])["aqi"].shift(-1)
    model_df = model_df.dropna(subset=FEATURES + ["target_aqi"]).reset_index(drop=True)

    if len(model_df) < 100:
        raise ValueError("At least 100 valid time-series rows are required to train the model.")

    split_index = max(int(len(model_df) * 0.82), 1)
    train = model_df.iloc[:split_index]
    test = model_df.iloc[split_index:]

    model = RandomForestRegressor(
        n_estimators=90,
        max_depth=14,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train[FEATURES], train["target_aqi"])

    if test.empty:
        rmse = 0.0
    else:
        predictions = model.predict(test[FEATURES])
        rmse = float(mean_squared_error(test["target_aqi"], predictions) ** 0.5)

    return ForecastBundle(model=model, rmse=rmse, features=FEATURES)


def forecast_city(
    bundle: ForecastBundle,
    city_df: pd.DataFrame,
    horizon: int = 24,
) -> pd.DataFrame:
    if city_df.empty:
        return pd.DataFrame()

    city_df = city_df.sort_values("timestamp")
    latest_time = pd.to_datetime(city_df["timestamp"].max())
    latest_snapshot = city_df[city_df["timestamp"] == latest_time]
    numeric_columns = [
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
        "aqi",
    ]

    state = latest_snapshot[numeric_columns].mean().to_dict()
    rng = np.random.default_rng(2026)
    rows = []

    for step in range(1, horizon + 1):
        timestamp = latest_time + pd.Timedelta(hours=step)
        hour = timestamp.hour

        rush = 1.0 if hour in {8, 9, 10, 17, 18, 19, 20} else 0.0
        daylight = max(math.sin(math.pi * (hour - 6) / 12), 0.0)
        night = 1.0 if hour <= 6 or hour >= 21 else 0.0

        state["temperature"] = max(
            8.0,
            state["temperature"] * 0.76
            + (24 + 8 * daylight) * 0.24
            + rng.normal(0, 0.35),
        )
        state["humidity"] = float(
            np.clip(
                state["humidity"] * 0.78
                + (72 - 24 * daylight) * 0.22
                + rng.normal(0, 1.2),
                20,
                98,
            )
        )
        state["wind_speed"] = float(
            np.clip(state["wind_speed"] * 0.80 + rng.normal(1.0, 0.35), 0.2, 14)
        )
        state["traffic_index"] = float(
            np.clip(
                state["traffic_index"] * 0.55
                + (75 if rush else 34) * 0.45
                + rng.normal(0, 2.0),
                0,
                100,
            )
        )
        state["construction_index"] = float(
            np.clip(
                state["construction_index"] * 0.72
                + (48 if 8 <= hour <= 18 else 10) * 0.28,
                0,
                100,
            )
        )

        dispersion = 1.0 + state["wind_speed"] * 0.018
        state["pm25"] = float(
            np.clip(
                (state["pm25"] * 0.94 + 0.18 * state["traffic_index"] + 3.5 * night)
                / dispersion
                + rng.normal(0, 1.2),
                2,
                500,
            )
        )
        state["pm10"] = float(
            np.clip(
                (state["pm10"] * 0.93 + 0.22 * state["construction_index"])
                / dispersion
                + rng.normal(0, 1.8),
                5,
                700,
            )
        )
        state["no2"] = float(
            np.clip(
                state["no2"] * 0.90 + 0.25 * state["traffic_index"] + rng.normal(0, 1),
                2,
                500,
            )
        )
        state["so2"] = float(
            np.clip(state["so2"] * 0.95 + 0.08 * state["industry_index"], 1, 900)
        )
        state["co"] = float(
            np.clip(state["co"] * 0.92 + 0.006 * state["traffic_index"], 0.1, 35)
        )
        state["o3"] = float(
            np.clip(
                state["o3"] * 0.84 + 0.45 * daylight * state["temperature"],
                2,
                500,
            )
        )

        feature_row = pd.DataFrame(
            [
                {
                    **state,
                    "hour": hour,
                    "dayofweek": timestamp.dayofweek,
                }
            ]
        )
        predicted_aqi = float(bundle.model.predict(feature_row[bundle.features])[0])
        predicted_aqi = float(np.clip(predicted_aqi, 0, 500))
        state["aqi"] = predicted_aqi

        rows.append(
            {
                "timestamp": timestamp,
                "Predicted AQI": round(predicted_aqi, 1),
                "PM2.5": round(state["pm25"], 1),
                "PM10": round(state["pm10"], 1),
                "NO2": round(state["no2"], 1),
                "Temperature": round(state["temperature"], 1),
                "Humidity": round(state["humidity"], 1),
                "Wind Speed": round(state["wind_speed"], 1),
            }
        )

    return pd.DataFrame(rows)

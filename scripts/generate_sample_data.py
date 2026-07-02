from __future__ import annotations

from pathlib import Path
import math

import numpy as np
import pandas as pd

from src.aqi import calculate_aqi


CITIES = {
    "Delhi": {"lat": 28.6139, "lon": 77.2090, "base": 180},
    "Mumbai": {"lat": 19.0760, "lon": 72.8777, "base": 125},
    "Kolkata": {"lat": 22.5726, "lon": 88.3639, "base": 150},
    "Bengaluru": {"lat": 12.9716, "lon": 77.5946, "base": 85},
    "Chennai": {"lat": 13.0827, "lon": 80.2707, "base": 95},
}

WARDS = {
    "Central": (-0.015, 0.008),
    "North": (0.045, 0.005),
    "South": (-0.050, -0.006),
    "East": (0.005, 0.050),
    "West": (-0.006, -0.055),
}


def build_dataset(days: int = 14) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    timestamps = pd.date_range(
        end=pd.Timestamp("2026-06-30 23:00:00"),
        periods=days * 24,
        freq="h",
    )

    rows = []
    for city, city_meta in CITIES.items():
        for ward_index, (ward, (lat_delta, lon_delta)) in enumerate(WARDS.items()):
            ward_bias = rng.normal(0, 14)
            population = int(rng.integers(110000, 420000))
            hospital_beds = int(rng.integers(180, 1400))
            school_count = int(rng.integers(20, 130))
            elderly_pct = float(rng.uniform(6, 16))
            outdoor_workers_pct = float(rng.uniform(18, 42))

            for timestamp in timestamps:
                hour = timestamp.hour
                weekday = timestamp.dayofweek
                rush = 1 if hour in {8, 9, 10, 17, 18, 19, 20} else 0
                daylight = max(math.sin(math.pi * (hour - 6) / 12), 0)
                weekend_factor = 0.82 if weekday >= 5 else 1.0

                temperature = (
                    24
                    + 8.5 * daylight
                    + (2.5 if city in {"Delhi", "Chennai"} else 0)
                    + rng.normal(0, 1.0)
                )
                humidity = np.clip(
                    74
                    - 24 * daylight
                    + (10 if city in {"Mumbai", "Kolkata", "Chennai"} else 0)
                    + rng.normal(0, 4),
                    25,
                    98,
                )
                wind_speed = np.clip(
                    rng.gamma(2.2, 1.0)
                    + (1.1 if city in {"Mumbai", "Chennai"} else 0),
                    0.2,
                    13,
                )

                traffic_index = np.clip(
                    34 + 42 * rush * weekend_factor + ward_index * 2 + rng.normal(0, 7),
                    5,
                    100,
                )
                construction_index = np.clip(
                    (52 if 8 <= hour <= 18 else 12)
                    + ward_index * 3
                    + rng.normal(0, 10),
                    0,
                    100,
                )
                industry_index = np.clip(
                    34
                    + (20 if ward in {"East", "West"} else 0)
                    + rng.normal(0, 8),
                    0,
                    100,
                )
                fire_index = np.clip(
                    8
                    + (16 if city == "Delhi" and hour >= 20 else 0)
                    + rng.normal(0, 5),
                    0,
                    100,
                )

                base = city_meta["base"] + ward_bias
                stagnation = 1.0 + max(3.5 - wind_speed, 0) * 0.06
                night_factor = 1.12 if hour <= 6 or hour >= 21 else 1.0

                pm25 = np.clip(
                    (base * 0.45 + traffic_index * 0.50 + fire_index * 0.45)
                    * stagnation
                    * night_factor
                    + rng.normal(0, 9),
                    5,
                    480,
                )
                pm10 = np.clip(
                    (base * 0.58 + construction_index * 0.95 + traffic_index * 0.22)
                    * stagnation
                    + rng.normal(0, 13),
                    10,
                    600,
                )
                no2 = np.clip(
                    18 + traffic_index * 0.72 + industry_index * 0.18 + rng.normal(0, 6),
                    3,
                    420,
                )
                so2 = np.clip(
                    7 + industry_index * 0.47 + rng.normal(0, 4),
                    2,
                    320,
                )
                co = np.clip(
                    0.45 + traffic_index * 0.018 + fire_index * 0.008 + rng.normal(0, 0.12),
                    0.1,
                    18,
                )
                o3 = np.clip(
                    18 + daylight * temperature * 1.9 + rng.normal(0, 7),
                    4,
                    260,
                )

                aqi = calculate_aqi(pm25, pm10, no2, so2, co, o3)

                rows.append(
                    {
                        "timestamp": timestamp,
                        "city": city,
                        "ward": ward,
                        "latitude": city_meta["lat"] + lat_delta + rng.normal(0, 0.003),
                        "longitude": city_meta["lon"] + lon_delta + rng.normal(0, 0.003),
                        "pm25": round(float(pm25), 2),
                        "pm10": round(float(pm10), 2),
                        "no2": round(float(no2), 2),
                        "so2": round(float(so2), 2),
                        "co": round(float(co), 3),
                        "o3": round(float(o3), 2),
                        "temperature": round(float(temperature), 2),
                        "humidity": round(float(humidity), 2),
                        "wind_speed": round(float(wind_speed), 2),
                        "traffic_index": round(float(traffic_index), 2),
                        "construction_index": round(float(construction_index), 2),
                        "industry_index": round(float(industry_index), 2),
                        "fire_index": round(float(fire_index), 2),
                        "population": population,
                        "hospital_beds": hospital_beds,
                        "school_count": school_count,
                        "elderly_pct": round(elderly_pct, 2),
                        "outdoor_workers_pct": round(outdoor_workers_pct, 2),
                        "aqi": aqi,
                    }
                )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    output = Path(__file__).resolve().parents[1] / "data" / "sample_air_quality.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    build_dataset().to_csv(output, index=False)
    print(f"Created {output}")

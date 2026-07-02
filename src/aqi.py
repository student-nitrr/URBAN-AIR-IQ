from __future__ import annotations

from typing import Iterable


AQI_BANDS = [
    (0, 50, "Good"),
    (51, 100, "Satisfactory"),
    (101, 200, "Moderate"),
    (201, 300, "Poor"),
    (301, 400, "Very Poor"),
    (401, 500, "Severe"),
]


def _sub_index(value: float, breakpoints: Iterable[tuple[float, float, int, int]]) -> float:
    """Linear interpolation across CPCB-style pollutant breakpoints."""
    value = max(float(value), 0.0)
    points = list(breakpoints)

    for low_c, high_c, low_i, high_i in points:
        if low_c <= value <= high_c:
            if high_c == low_c:
                return float(high_i)
            return ((high_i - low_i) / (high_c - low_c)) * (value - low_c) + low_i

    if value < points[0][0]:
        return 0.0

    low_c, high_c, low_i, high_i = points[-1]
    if high_c == low_c:
        return float(high_i)

    extrapolated = ((high_i - low_i) / (high_c - low_c)) * (value - low_c) + low_i
    return min(500.0, extrapolated)


PM25_BP = [
    (0, 30, 0, 50),
    (31, 60, 51, 100),
    (61, 90, 101, 200),
    (91, 120, 201, 300),
    (121, 250, 301, 400),
    (251, 500, 401, 500),
]

PM10_BP = [
    (0, 50, 0, 50),
    (51, 100, 51, 100),
    (101, 250, 101, 200),
    (251, 350, 201, 300),
    (351, 430, 301, 400),
    (431, 600, 401, 500),
]

NO2_BP = [
    (0, 40, 0, 50),
    (41, 80, 51, 100),
    (81, 180, 101, 200),
    (181, 280, 201, 300),
    (281, 400, 301, 400),
    (401, 800, 401, 500),
]

SO2_BP = [
    (0, 40, 0, 50),
    (41, 80, 51, 100),
    (81, 380, 101, 200),
    (381, 800, 201, 300),
    (801, 1600, 301, 400),
    (1601, 2000, 401, 500),
]

CO_BP = [
    (0.0, 1.0, 0, 50),
    (1.1, 2.0, 51, 100),
    (2.1, 10.0, 101, 200),
    (10.1, 17.0, 201, 300),
    (17.1, 34.0, 301, 400),
    (34.1, 50.0, 401, 500),
]

O3_BP = [
    (0, 50, 0, 50),
    (51, 100, 51, 100),
    (101, 168, 101, 200),
    (169, 208, 201, 300),
    (209, 748, 301, 400),
    (749, 1000, 401, 500),
]


def calculate_aqi(
    pm25: float,
    pm10: float,
    no2: float,
    so2: float,
    co: float,
    o3: float,
) -> int:
    """Return the maximum pollutant sub-index, capped to the 0-500 AQI scale."""
    values = [
        _sub_index(pm25, PM25_BP),
        _sub_index(pm10, PM10_BP),
        _sub_index(no2, NO2_BP),
        _sub_index(so2, SO2_BP),
        _sub_index(co, CO_BP),
        _sub_index(o3, O3_BP),
    ]
    return int(round(min(500.0, max(values))))


def aqi_category(aqi: float) -> str:
    score = float(aqi)
    for low, high, label in AQI_BANDS:
        if low <= score <= high:
            return label
    return "Severe" if score > 500 else "Good"


def aqi_emoji(aqi: float) -> str:
    category = aqi_category(aqi)
    return {
        "Good": "🟢",
        "Satisfactory": "🟡",
        "Moderate": "🟠",
        "Poor": "🔴",
        "Very Poor": "🟣",
        "Severe": "🟤",
    }[category]

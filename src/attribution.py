from __future__ import annotations

import pandas as pd


SOURCE_LABELS = {
    "Traffic": "Traffic and diesel movement",
    "Construction": "Construction and road dust",
    "Industry": "Industrial combustion",
    "Biomass": "Biomass burning and fires",
    "Secondary": "Secondary aerosol formation",
}


def source_attribution(row: pd.Series | dict) -> pd.DataFrame:
    """
    Explainable multimodal proxy model.

    The prototype combines pollutant concentrations and contextual indices.
    Replace this module with satellite, land-use and emissions-inventory models
    when production data becomes available.
    """
    traffic = (
        float(row["no2"]) * 0.55
        + float(row["co"]) * 16
        + float(row["traffic_index"]) * 0.75
    )
    construction = (
        float(row["pm10"]) * 0.34
        + float(row["construction_index"]) * 0.95
        + max(float(row["pm10"]) - float(row["pm25"]), 0) * 0.18
    )
    industry = (
        float(row["so2"]) * 0.95
        + float(row["industry_index"]) * 1.05
        + float(row["no2"]) * 0.18
    )
    biomass = (
        float(row["pm25"]) * 0.38
        + float(row["fire_index"]) * 1.25
        + float(row["co"]) * 8
    )
    secondary = (
        float(row["o3"]) * 0.42
        + float(row["humidity"]) * 0.22
        + float(row["pm25"]) * 0.20
    )

    raw = {
        "Traffic": max(traffic, 0.01),
        "Construction": max(construction, 0.01),
        "Industry": max(industry, 0.01),
        "Biomass": max(biomass, 0.01),
        "Secondary": max(secondary, 0.01),
    }

    total = sum(raw.values())
    result = pd.DataFrame(
        {
            "Source": list(raw.keys()),
            "Contribution (%)": [100 * value / total for value in raw.values()],
        }
    )
    result["Description"] = result["Source"].map(SOURCE_LABELS)
    return result.sort_values("Contribution (%)", ascending=False).reset_index(drop=True)


def dominant_source(row: pd.Series | dict) -> tuple[str, float]:
    result = source_attribution(row)
    return str(result.loc[0, "Source"]), float(result.loc[0, "Contribution (%)"])


def enforcement_priority(snapshot: pd.DataFrame) -> pd.DataFrame:
    if snapshot.empty:
        return snapshot

    rows = []
    for _, row in snapshot.iterrows():
        source, strength = dominant_source(row)
        rows.append(
            {
                "Ward": row["ward"],
                "AQI": round(float(row["aqi"])),
                "Dominant Source": source,
                "Source Confidence": round(strength, 1),
                "Population": int(row["population"]),
                "Latitude": float(row["latitude"]),
                "Longitude": float(row["longitude"]),
            }
        )

    result = pd.DataFrame(rows)
    aqi_norm = result["AQI"].clip(0, 500) / 500
    pop_denominator = max(float(result["Population"].max()), 1.0)
    pop_norm = result["Population"] / pop_denominator
    source_norm = result["Source Confidence"] / 100

    result["Priority Score"] = (
        100 * (0.58 * aqi_norm + 0.24 * pop_norm + 0.18 * source_norm)
    ).round(1)

    def label(score: float) -> str:
        if score >= 72:
            return "Critical"
        if score >= 55:
            return "High"
        if score >= 38:
            return "Medium"
        return "Watch"

    result["Priority"] = result["Priority Score"].apply(label)
    result["Recommended Action"] = result["Dominant Source"].map(
        {
            "Traffic": "Traffic diversion, PUC checks, diesel enforcement",
            "Construction": "Inspect sites, dust barriers, water sprinkling",
            "Industry": "Stack-emission inspection and fuel compliance",
            "Biomass": "Fire detection, waste-burning response team",
            "Secondary": "Regional coordination and precursor controls",
        }
    )

    return result.sort_values(["Priority Score", "AQI"], ascending=False).reset_index(drop=True)

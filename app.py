from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.advisory import health_advisory
from src.aqi import aqi_category, aqi_emoji
from src.attribution import dominant_source, enforcement_priority, source_attribution
from src.data import city_latest_snapshot, load_csv_bytes
from src.model import forecast_city, train_forecast_model


APP_DIR = Path(__file__).resolve().parent
SAMPLE_CSV = APP_DIR / "data" / "sample_air_quality.csv"


st.set_page_config(
    page_title="UrbanAirIQ",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background:
                radial-gradient(circle at 15% 0%, rgba(39, 174, 96, 0.10), transparent 28%),
                radial-gradient(circle at 100% 10%, rgba(52, 152, 219, 0.10), transparent 30%);
        }
        .hero {
            padding: 1.3rem 1.5rem;
            border-radius: 22px;
            background: linear-gradient(120deg, #09203f 0%, #1f6f78 55%, #2e8b57 100%);
            color: white;
            margin-bottom: 1rem;
            box-shadow: 0 18px 40px rgba(9, 32, 63, 0.18);
        }
        .hero h1 {
            margin: 0;
            font-size: 2.2rem;
        }
        .hero p {
            opacity: 0.90;
            margin: 0.45rem 0 0 0;
            font-size: 1.02rem;
        }
        .metric-card {
            padding: 1rem;
            border-radius: 18px;
            background: rgba(255,255,255,0.78);
            border: 1px solid rgba(120,120,120,0.16);
            box-shadow: 0 8px 22px rgba(0,0,0,0.05);
        }
        .small-muted {
            color: #667085;
            font-size: 0.86rem;
        }
        div[data-testid="stMetric"] {
            background: rgba(255,255,255,0.82);
            border: 1px solid rgba(120,120,120,0.14);
            padding: 12px 14px;
            border-radius: 16px;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 12px 12px 0 0;
            padding: 0.65rem 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def read_data(csv_bytes: bytes) -> pd.DataFrame:
    return load_csv_bytes(csv_bytes)


@st.cache_resource(show_spinner=False)
def train_cached_model(csv_bytes: bytes):
    data = load_csv_bytes(csv_bytes)
    return train_forecast_model(data)


def get_csv_bytes(uploaded_file) -> bytes:
    if uploaded_file is not None:
        return uploaded_file.getvalue()
    return SAMPLE_CSV.read_bytes()


def metric_block(label: str, value: str, detail: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="small-muted">{label}</div>
            <div style="font-size:1.7rem;font-weight:750;margin-top:0.15rem;">{value}</div>
            <div class="small-muted" style="margin-top:0.25rem;">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown(
    """
    <div class="hero">
        <h1>🌍 UrbanAirIQ</h1>
        <p>AI-powered urban air-quality forecasting, pollution-source attribution,
        enforcement prioritisation and citizen health advisories.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Control Centre")
    uploaded_file = st.file_uploader(
        "Upload city sensor CSV",
        type=["csv"],
        help="Use the sample schema documented in the README.",
    )
    csv_bytes = get_csv_bytes(uploaded_file)

    try:
        data = read_data(csv_bytes)
    except Exception as exc:
        st.error(f"Unable to read the CSV: {exc}")
        st.stop()

    cities = sorted(data["city"].unique().tolist())
    city = st.selectbox("City", cities)
    horizon = st.slider("Forecast horizon", 6, 72, 24, 6)
    advisory_group = st.selectbox(
        "Citizen group",
        [
            "General population",
            "Children",
            "Elderly people",
            "Outdoor workers",
            "People with asthma",
        ],
    )
    language = st.radio("Advisory language", ["English", "Hindi"], horizontal=True)
    st.caption(
        "Demo prototype. The included dataset is synthetic and intended for "
        "testing the product workflow."
    )

city_df = data[data["city"] == city].copy()
snapshot = city_latest_snapshot(data, city)

if snapshot.empty:
    st.warning("No recent records are available for this city.")
    st.stop()

current_aqi = float(snapshot["aqi"].mean())
worst_aqi = float(snapshot["aqi"].max())
worst_ward = str(snapshot.loc[snapshot["aqi"].idxmax(), "ward"])
representative = snapshot.sort_values("aqi", ascending=False).iloc[0]
source_name, source_strength = dominant_source(representative)

with st.spinner("Training the forecasting model..."):
    try:
        model_bundle = train_cached_model(csv_bytes)
        forecast = forecast_city(model_bundle, city_df, horizon=horizon)
    except Exception as exc:
        st.error(f"Forecast model could not be trained: {exc}")
        st.stop()

predicted_peak = float(forecast["Predicted AQI"].max())
predicted_peak_time = forecast.loc[
    forecast["Predicted AQI"].idxmax(), "timestamp"
].strftime("%d %b, %I:%M %p")

col1, col2, col3, col4 = st.columns(4)
with col1:
    metric_block(
        "Current city AQI",
        f"{aqi_emoji(current_aqi)} {current_aqi:.0f}",
        aqi_category(current_aqi),
    )
with col2:
    metric_block(
        f"Peak forecast ({horizon}h)",
        f"{predicted_peak:.0f}",
        predicted_peak_time,
    )
with col3:
    metric_block(
        "Dominant source",
        source_name,
        f"Estimated contribution {source_strength:.1f}%",
    )
with col4:
    metric_block(
        "Highest-risk ward",
        worst_ward,
        f"AQI {worst_aqi:.0f}",
    )

tabs = st.tabs(
    [
        "Command Dashboard",
        "Forecast",
        "Source Attribution",
        "Enforcement",
        "Health Advisory",
        "Multi-City",
        "Data Explorer",
    ]
)

with tabs[0]:
    left, right = st.columns([1.45, 1])

    with left:
        st.subheader("Latest ward-level conditions")
        map_df = snapshot.copy()
        map_df["AQI Category"] = map_df["aqi"].apply(aqi_category)
        map_df["AQI"] = map_df["aqi"].round(0)

        map_fig = px.scatter_mapbox(
            map_df,
            lat="latitude",
            lon="longitude",
            size="AQI",
            color="AQI",
            hover_name="ward",
            hover_data={
                "pm25": ":.1f",
                "pm10": ":.1f",
                "no2": ":.1f",
                "AQI Category": True,
                "latitude": False,
                "longitude": False,
            },
            zoom=9.2,
            height=470,
            size_max=28,
            color_continuous_scale="Turbo",
            range_color=[0, 500],
        )
        map_fig.update_layout(
            mapbox_style="open-street-map",
            margin=dict(l=0, r=0, t=0, b=0),
        )
        st.plotly_chart(map_fig, use_container_width=True)

    with right:
        st.subheader("Pollutant snapshot")
        pollutants = (
            snapshot[["pm25", "pm10", "no2", "so2", "co", "o3"]]
            .mean()
            .rename(
                {
                    "pm25": "PM2.5",
                    "pm10": "PM10",
                    "no2": "NO₂",
                    "so2": "SO₂",
                    "co": "CO",
                    "o3": "O₃",
                }
            )
            .reset_index()
        )
        pollutants.columns = ["Pollutant", "Concentration"]
        pollutant_fig = px.bar(
            pollutants,
            x="Pollutant",
            y="Concentration",
            text_auto=".1f",
            height=330,
        )
        pollutant_fig.update_layout(margin=dict(l=0, r=0, t=15, b=0))
        st.plotly_chart(pollutant_fig, use_container_width=True)

        st.info(
            f"The most affected ward is **{worst_ward}**. "
            f"The source-attribution engine currently points to **{source_name}** "
            f"as the leading contributor."
        )

    st.subheader("Recent AQI trend")
    trend = (
        city_df.groupby("timestamp", as_index=False)["aqi"]
        .mean()
        .tail(24 * 7)
        .rename(columns={"aqi": "AQI"})
    )
    trend_fig = px.line(trend, x="timestamp", y="AQI", markers=False, height=330)
    trend_fig.add_hline(y=100, line_dash="dot", annotation_text="Satisfactory limit")
    trend_fig.add_hline(y=200, line_dash="dot", annotation_text="Poor threshold")
    trend_fig.update_layout(margin=dict(l=0, r=0, t=20, b=0))
    st.plotly_chart(trend_fig, use_container_width=True)

with tabs[1]:
    st.subheader(f"{horizon}-hour hyperlocal AQI forecast")

    forecast_fig = px.line(
        forecast,
        x="timestamp",
        y="Predicted AQI",
        markers=True,
        height=430,
    )
    forecast_fig.add_hline(y=100, line_dash="dot", annotation_text="AQI 100")
    forecast_fig.add_hline(y=200, line_dash="dot", annotation_text="AQI 200")
    forecast_fig.add_hline(y=300, line_dash="dot", annotation_text="AQI 300")
    forecast_fig.update_layout(margin=dict(l=0, r=0, t=20, b=0))
    st.plotly_chart(forecast_fig, use_container_width=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Validation RMSE", f"{model_bundle.rmse:.1f} AQI")
    m2.metric("Forecast peak", f"{predicted_peak:.0f}")
    m3.metric("Peak time", predicted_peak_time)

    st.dataframe(
        forecast,
        use_container_width=True,
        hide_index=True,
        column_config={
            "timestamp": st.column_config.DatetimeColumn("Forecast time"),
            "Predicted AQI": st.column_config.ProgressColumn(
                "Predicted AQI",
                min_value=0,
                max_value=500,
                format="%.1f",
            ),
        },
    )

with tabs[2]:
    st.subheader("Explainable pollution-source attribution")
    selected_ward = st.selectbox(
        "Select ward for source analysis",
        snapshot["ward"].tolist(),
        key="source_ward",
    )
    source_row = snapshot[snapshot["ward"] == selected_ward].iloc[0]
    source_df = source_attribution(source_row)

    source_fig = px.bar(
        source_df,
        x="Contribution (%)",
        y="Source",
        orientation="h",
        text_auto=".1f",
        hover_data=["Description"],
        height=410,
    )
    source_fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        margin=dict(l=0, r=0, t=15, b=0),
    )
    st.plotly_chart(source_fig, use_container_width=True)

    st.markdown(
        f"""
        **Evidence summary for {selected_ward}:**  
        AQI **{source_row['aqi']:.0f}**, PM2.5 **{source_row['pm25']:.1f} µg/m³**,
        PM10 **{source_row['pm10']:.1f} µg/m³**, NO₂ **{source_row['no2']:.1f} µg/m³**,
        wind **{source_row['wind_speed']:.1f} m/s**.
        """
    )
    st.caption(
        "The prototype uses an explainable weighted model combining pollutant "
        "signals with traffic, construction, industry and fire indices."
    )

with tabs[3]:
    st.subheader("Enforcement intelligence and prioritisation")
    priority_df = enforcement_priority(snapshot)

    st.dataframe(
        priority_df[
            [
                "Ward",
                "AQI",
                "Dominant Source",
                "Source Confidence",
                "Population",
                "Priority Score",
                "Priority",
                "Recommended Action",
            ]
        ],
        use_container_width=True,
        hide_index=True,
        column_config={
            "AQI": st.column_config.ProgressColumn(
                "AQI", min_value=0, max_value=500, format="%d"
            ),
            "Priority Score": st.column_config.ProgressColumn(
                "Priority Score", min_value=0, max_value=100, format="%.1f"
            ),
        },
    )

    enforcement_map = px.scatter_mapbox(
        priority_df,
        lat="Latitude",
        lon="Longitude",
        size="Priority Score",
        color="Priority Score",
        hover_name="Ward",
        hover_data=["AQI", "Dominant Source", "Priority", "Recommended Action"],
        zoom=9.2,
        height=430,
        size_max=32,
        color_continuous_scale="RdYlGn_r",
        range_color=[0, 100],
    )
    enforcement_map.update_layout(
        mapbox_style="open-street-map",
        margin=dict(l=0, r=0, t=0, b=0),
    )
    st.plotly_chart(enforcement_map, use_container_width=True)

with tabs[4]:
    st.subheader("Ward-level citizen health advisory")
    advisory_ward = st.selectbox(
        "Ward",
        snapshot["ward"].tolist(),
        key="advisory_ward",
    )
    ward_row = snapshot[snapshot["ward"] == advisory_ward].iloc[0]
    advisory = health_advisory(
        ward_row["aqi"],
        advisory_group,
        language,
    )

    st.markdown(
        f"""
        <div class="metric-card">
            <div style="font-size:1.6rem;font-weight:750;">
                {aqi_emoji(ward_row['aqi'])} {advisory['headline']}
            </div>
            <div style="font-size:1.05rem;margin-top:0.7rem;">
                {advisory['message']}
            </div>
            <div class="small-muted" style="margin-top:0.7rem;">
                {advisory['medical_note']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Population", f"{int(ward_row['population']):,}")
    c2.metric("Schools", f"{int(ward_row['school_count'])}")
    c3.metric("Elderly share", f"{ward_row['elderly_pct']:.1f}%")
    c4.metric("Outdoor workers", f"{ward_row['outdoor_workers_pct']:.1f}%")

    st.markdown("#### Suggested communication channels")
    st.write(
        "Mobile push notification • public display boards • school alerts • "
        "hospital dashboards • municipal IVR and WhatsApp broadcasts"
    )

with tabs[5]:
    st.subheader("Multi-city comparative intelligence")
    latest_by_city = (
        data.sort_values("timestamp")
        .groupby(["city", "ward"], as_index=False)
        .tail(1)
        .groupby("city", as_index=False)
        .agg(
            AQI=("aqi", "mean"),
            PM25=("pm25", "mean"),
            PM10=("pm10", "mean"),
            NO2=("no2", "mean"),
            Wind=("wind_speed", "mean"),
        )
    )
    latest_by_city["AQI"] = latest_by_city["AQI"].round(1)

    comparison_fig = px.bar(
        latest_by_city.sort_values("AQI", ascending=False),
        x="city",
        y="AQI",
        color="AQI",
        text_auto=".0f",
        color_continuous_scale="Turbo",
        range_color=[0, 500],
        height=430,
    )
    comparison_fig.update_layout(
        xaxis_title="City",
        margin=dict(l=0, r=0, t=15, b=0),
    )
    st.plotly_chart(comparison_fig, use_container_width=True)
    st.dataframe(latest_by_city, use_container_width=True, hide_index=True)

with tabs[6]:
    st.subheader("Data explorer")
    st.write(
        f"Loaded **{len(data):,}** records from "
        f"**{data['timestamp'].min()}** to **{data['timestamp'].max()}**."
    )

    visible_columns = [
        "timestamp",
        "city",
        "ward",
        "aqi",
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
    ]
    st.dataframe(
        city_df[visible_columns].sort_values("timestamp", ascending=False).head(1000),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Download latest enforcement plan",
        data=enforcement_priority(snapshot).to_csv(index=False).encode("utf-8"),
        file_name=f"{city.lower()}_enforcement_plan.csv",
        mime="text/csv",
    )

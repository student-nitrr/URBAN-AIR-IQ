# UrbanAirIQ

A complete, beginner-friendly AI prototype for the challenge:

**AI-Powered Urban Air Quality Intelligence for Smart City Intervention**

The project includes:

- Ward-level AQI monitoring dashboard
- 6–72 hour AQI forecasting
- Explainable pollution-source attribution
- Enforcement-priority ranking
- Citizen health advisories in English and Hindi
- Multi-city comparison
- CSV upload and downloadable enforcement plan
- Synthetic demonstration dataset for five Indian cities

## 1. Project architecture

```mermaid
flowchart LR
    A[Sensor and contextual data] --> B[Data validation]
    B --> C[Forecasting model]
    B --> D[Source attribution engine]
    B --> E[Health-risk engine]
    C --> F[Command dashboard]
    D --> F
    E --> F
    F --> G[Enforcement plan]
    F --> H[Citizen advisory]
```

## 2. Folder structure

```text
UrbanAirIQ/
├── app.py
├── requirements.txt
├── Dockerfile
├── run.bat
├── run.sh
├── data/
│   └── sample_air_quality.csv
├── scripts/
│   └── generate_sample_data.py
├── src/
│   ├── __init__.py
│   ├── advisory.py
│   ├── aqi.py
│   ├── attribution.py
│   ├── data.py
│   └── model.py
└── .streamlit/
    └── config.toml
```

## 3. Run on Windows

Open PowerShell inside the project folder:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

You may also double-click `run.bat` after Python is installed.

## 4. Run on Linux or macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## 5. CSV schema

Uploaded CSV files must include these columns:

```text
timestamp, city, ward, latitude, longitude,
pm25, pm10, no2, so2, co, o3,
temperature, humidity, wind_speed,
traffic_index, construction_index, industry_index, fire_index,
population, hospital_beds, school_count,
elderly_pct, outdoor_workers_pct, aqi
```

## 6. Regenerate the sample dataset

From the project root:

```bash
python scripts/generate_sample_data.py
```

## 7. Deploy on Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload this project.
3. Open Streamlit Community Cloud.
4. Select the repository.
5. Set the main file to `app.py`.
6. Click Deploy.

No API key is required.

## 8. Deploy with Docker

```bash
docker build -t urbanairiq .
docker run -p 8501:8501 urbanairiq
```

Open:

```text
http://localhost:8501
```

## 9. Model notes

The included prototype trains a Random Forest regressor on historical pollutant,
weather, traffic, construction, industry and fire indicators.

The source-attribution module is intentionally explainable. It uses weighted pollutant
and contextual signals to estimate the relative contribution of:

- Traffic
- Construction and road dust
- Industry
- Biomass burning
- Secondary aerosol formation

For a production system, replace synthetic inputs with CAAQMS feeds, satellite
products, meteorological forecasts, emissions inventories and municipal enforcement
records.

## 10. Important disclaimer

The supplied data is synthetic and the health messages are demonstration content.
Do not use this prototype as an emergency-warning or medical-decision system without
validation by environmental and public-health authorities.

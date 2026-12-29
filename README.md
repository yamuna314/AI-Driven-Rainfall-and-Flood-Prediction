
# AI/ML-Based Integrated Heavy Rainfall Early Warning and Inundation Prediction System

An intelligent environmental monitoring and disaster early warning system that integrates multiple meteorological data sources with Artificial Intelligence and Machine Learning to forecast heavy rainfall, predict flood inundation, and generate location-based early warning alerts.

## Project Overview

Heavy rainfall and flooding are among the major natural disasters that affect human lives, infrastructure, agriculture, and transportation. Traditional weather forecasting systems may not always provide sufficiently localized flood information for timely decision-making.

This project aims to develop an integrated prediction framework using satellite imagery, Doppler weather radar, rain-gauge observations, Automatic Weather Station (AWS) data, and Numerical Weather Prediction (NWP) models.

The system combines multi-source data fusion, deep learning, terrain analysis, and alert-generation techniques to support early flood risk assessment.

## Objectives

- Integrate multiple meteorological data sources into a unified framework.
- Forecast rainfall for the next three hours using ConvLSTM.
- Predict potential flood inundation depth using U-Net.
- Analyze terrain characteristics for flood risk assessment.
- Generate zone-wise early warning alerts.
- Visualize rainfall forecasts and flood-prone regions through an interactive web dashboard.
- Provide prediction results through REST API services.

## System Architecture

```text
 Satellite Data ────────┐
 Doppler Radar Data ────┤
 Rain Gauge / AWS ──────┼──► Data Preprocessing
 NWP Model Data ────────┘           │
                                   ▼
                         Multi-Source Data Fusion
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                             ▼
             Rainfall Forecasting          Terrain Analysis
                (ConvLSTM)                        │
                    │                             │
                    └──────────────┬──────────────┘
                                   ▼
                         Inundation Prediction
                                (U-Net)
                                   │
                                   ▼
                         Early Warning System
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                             ▼
              REST API                    Web Dashboard
```

## Major Modules

### 1. Multi-Source Data Collection

Collects and integrates meteorological information from:

- Satellite-based rainfall observations
- Doppler Weather Radar
- Rain gauges and Automatic Weather Stations
- Numerical Weather Prediction models

The current prototype uses synthetic datasets that represent these data sources.

### 2. Data Preprocessing and Fusion

- Data quality checking
- Spatial regridding
- Missing-value handling
- Radar reflectivity-to-rainfall conversion
- Rain-gauge spatial interpolation using IDW
- Bias correction
- Weighted multi-source data fusion

### 3. Heavy Rainfall Forecasting

A ConvLSTM-based deep learning model analyzes spatial and temporal rainfall patterns to predict rainfall intensity for the next three hours at 30-minute intervals.

Input features include:

- Fused rainfall
- Radar rainfall
- Satellite rainfall
- Gauge rainfall
- NWP rainfall
- Humidity
- Elevation
- Slope
- Terrain depression index
- Impervious surface information

### 4. Flood Inundation Prediction

A U-Net deep learning model estimates potential flood-water depth using predicted rainfall and terrain characteristics.

The model considers:

- Past rainfall accumulation
- Forecast rainfall accumulation
- Maximum rainfall intensity
- Elevation
- Slope
- Depression index
- Imperviousness

The output is a spatial flood-depth map expressed in metres.

### 5. Early Warning and Alert Generation

The system classifies flood risk into four warning levels based on configured thresholds.

| Alert | Risk Level | Description |
|---|---|---|
| 🟢 Green | Low | Normal conditions |
| 🟡 Yellow | Moderate | Stay alert and monitor conditions |
| 🟠 Orange | High | Prepare for possible flooding |
| 🔴 Red | Severe | Immediate attention and precaution required |

The alert thresholds used in the prototype are configurable and are not official disaster warning thresholds.

### 6. Interactive Web Dashboard

The dashboard provides:

- Rainfall forecast visualization
- Flood inundation map
- Time-based forecast slider
- Zone-wise warning information
- Key performance indicators
- Predicted flood depth
- Risk monitoring interface

### 7. REST API Integration

FastAPI provides endpoints for accessing system health, available data scenes, and prediction results.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Check system health |
| GET | `/api/scenes` | Retrieve available scenes |
| GET | `/api/forecast/{id}` | Generate forecast for a scene |
| GET | `/docs` | Interactive API documentation |

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning model development |
| ConvLSTM | Spatiotemporal rainfall forecasting |
| U-Net | Flood inundation prediction |
| FastAPI | Backend REST API |
| NumPy | Numerical data processing |
| HTML, CSS, JavaScript | Web dashboard |
| YAML | Configuration management |
| Docker | Containerization |
| GitHub Actions | Continuous integration |
| Pytest | Software testing |

## Repository Structure

```text
Rainfall-Flood-Prediction/
│
├── config/
│   └── config.yaml
│
├── src/
│   └── rainflood/
│       ├── data/
│       ├── fusion/
│       ├── models/
│       ├── training/
│       ├── warning/
│       ├── evaluation/
│       └── api/
│
├── frontend/
├── scripts/
├── tests/
├── docs/
│   ├── ARCHITECTURE.md
│   └── GITHUB_PLAN.md
│
├── .github/workflows/
├── Dockerfile
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Installation and Setup

### Prerequisites

- Python
- pip
- Git
- Make utility
- CPU or GPU environment

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd Rainfall-Flood-Prediction
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

### Step 3: Generate Dataset

```bash
make data
```

Generates synthetic multi-source meteorological scenes for model training and testing.

### Step 4: Train the Models

```bash
make train
```

Trains the rainfall forecasting and inundation prediction models and saves their checkpoints.

### Step 5: Evaluate Model Performance

```bash
make evaluate
```

Compares baseline and deep learning models using rainfall and flood prediction evaluation metrics.

### Step 6: Start the Application

```bash
make serve
```

Open the application in your browser:

- Dashboard: http://localhost:8000
- API Documentation: http://localhost:8000/docs

### Step 7: Run Tests

```bash
make test
```

**Note:** The current setup commands assume that the required tools are installed. The Make commands may require additional configuration on Windows.

## Model Evaluation

The prototype evaluates prediction performance using:

- **RMSE** – Root Mean Square Error
- **POD** – Probability of Detection
- **FAR** – False Alarm Ratio
- **CSI** – Critical Success Index
- **IoU** – Intersection over Union for flood prediction

Evaluation results are generated in `outputs/metrics.json`.

The API can also operate using baseline prediction methods before model training.

## Current Project Status

- [x] System architecture design
- [x] Synthetic dataset generation
- [x] Multi-source data fusion pipeline
- [x] ConvLSTM model implementation
- [x] U-Net model implementation
- [x] Alert generation logic
- [x] FastAPI backend
- [x] Dashboard prototype
- [ ] Real-time meteorological data integration
- [ ] Real-world flood validation
- [ ] Administrative boundary integration
- [ ] Operational deployment

## Real-World Data Integration

The project can be extended using the following data sources:

| Data Source | Application |
|---|---|
| NASA GPM IMERG | Satellite precipitation |
| INSAT | Satellite weather observations |
| IMD Doppler Weather Radar | Radar rainfall estimation |
| IMD Rain Gauge / AWS | Ground rainfall observations |
| GFS / NCUM | Numerical weather forecasts |
| Sentinel-1 | Flood extent mapping |
| SRTM / DEM | Terrain and elevation analysis |

Provider adapters are planned in:

```text
src/rainflood/data/sources.py
```

## Limitations

- The current implementation uses synthetic meteorological datasets.
- Generated evaluation metrics do not represent verified real-world forecasting accuracy.
- Flood predictions require validation using observed flood maps or hydrodynamic simulation data.
- Alert thresholds require regional calibration.
- The prototype must not be used for official emergency decision-making without operational validation.

## Future Enhancements

- Real-time satellite and radar data integration
- Hydrodynamic model integration
- Live weather monitoring
- Mobile-based early warning notifications
- GIS-based administrative boundary mapping
- District-wise and village-wise flood alerts
- Cloud deployment
- Historical flood event analysis
- Improved prediction accuracy using real-world datasets

## Applications

- Disaster management support
- Flood-prone region monitoring
- Smart city planning
- Agricultural risk assessment
- Environmental monitoring
- Academic research and education

## Conclusion

This project demonstrates how multi-source meteorological data fusion and deep learning can be combined to develop an integrated heavy rainfall forecasting and flood inundation prediction framework. It serves as an academic prototype for exploring intelligent early warning systems and future real-world disaster management applications.

## Documentation

- [System Architecture](docs/ARCHITECTURE.md)
- [GitHub Development Plan](docs/GITHUB_PLAN.md)

## License

This project is intended for academic and research purposes.

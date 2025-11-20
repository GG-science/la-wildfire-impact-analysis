# LA Wildfire Impact Analysis (2000-2025)

A comprehensive analysis of Los Angeles wildfire impacts using environmental data from EPA AQS, NOAA, and CalFire APIs. This project analyzes air quality (PM2.5), weather patterns, and fire perimeters to understand trends and predict future air quality impacts.

## Overview

This repository contains:
- **Data Collection**: Scripts to fetch data from EPA AQS (air quality), NOAA (weather), and CalFire (fire perimeters)
- **Data Processing**: Pipeline to clean, merge, and prepare data for analysis
- **Time Series Prediction**: ML models to predict and forecast PM2.5 levels using weather and fire variables
- **Fire Severity Analysis**: Analysis of fire trends from 2000-2025 with visualizations
- **Feature Importance**: Identification of key drivers affecting PM2.5 levels

## Data Sources

1. **EPA AQS API**: Air quality data, specifically PM2.5 measurements
   - URL: https://aqs.epa.gov/aqsweb/documents/data_api.html
   - Requires API key (sign up at the EPA website)

2. **NOAA API**: Weather and climate data
   - URL: https://www.ncei.noaa.gov/support/access-data-service-api
   - Free access, may require token for some endpoints

3. **CalFire Fire Perimeters**: California wildfire perimeter data
   - URL: https://data.cnra.ca.gov/dataset/fire-perimeters
   - Public dataset, accessible via API or direct download

## Project Structure

```
.
├── README.md
├── requirements.txt
├── config.py                    # Configuration file for API keys and parameters
├── data/
│   ├── raw/                     # Raw data from APIs
│   ├── processed/               # Cleaned and merged data
│   └── models/                  # Saved ML models
├── scripts/
│   ├── fetch_epa_data.py        # Fetch EPA AQS data
│   ├── fetch_noaa_data.py       # Fetch NOAA weather data
│   ├── fetch_calfire_data.py    # Fetch CalFire fire perimeter data
│   ├── process_data.py          # Data processing pipeline
│   ├── train_pm25_model.py      # Train PM2.5 prediction model
│   ├── analyze_fire_trends.py   # Fire severity analysis
│   └── visualize.py             # Generate charts and visualizations
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_pm25_analysis.ipynb
│   └── 03_fire_trends.ipynb
└── outputs/
    ├── charts/                  # Generated visualizations
    └── reports/                  # Analysis reports
```

## Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd la-wildfire-impact-analysis
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API keys**:
   - Copy `config.py.example` to `config.py`
   - Add your EPA AQS API key (email and key)
   - Add NOAA token if required
   - CalFire data is public, no key needed

4. **Create data directories**:
   ```bash
   mkdir -p data/raw data/processed data/models outputs/charts outputs/reports
   ```

## Usage

### 1. Fetch Data

Fetch data from all three sources:
```bash
python scripts/fetch_epa_data.py
python scripts/fetch_noaa_data.py
python scripts/fetch_calfire_data.py
```

Or fetch all at once:
```bash
python scripts/fetch_all_data.py
```

### 2. Process Data

Clean and merge datasets:
```bash
python scripts/process_data.py
```

### 3. Train PM2.5 Prediction Model

Train the model and generate forecasts:
```bash
python scripts/train_pm25_model.py
```

### 4. Analyze Fire Trends

Generate fire severity analysis:
```bash
python scripts/analyze_fire_trends.py
```

### 5. Generate Visualizations

Create all charts and visualizations:
```bash
python scripts/visualize.py
```

## Key Features

- **PM2.5 Time Series Prediction**: Uses weather and fire variables to predict air quality
- **Feature Importance Analysis**: Identifies which variables most impact PM2.5 levels
- **Fire Severity Trends**: Analyzes how fire intensity has changed from 2000-2025
- **Interactive Visualizations**: Charts showing trends, correlations, and forecasts

## Outputs

- PM2.5 forecasts with confidence intervals
- Feature importance plots
- Fire severity trend charts
- Correlation analysis between fires, weather, and air quality
- Time series visualizations

## Requirements

- Python 3.8+
- See `requirements.txt` for full list of dependencies

## License

This project is for research and educational purposes.

## Contributing

Contributions are welcome! Please open an issue or submit a pull request.

## Contact

For questions or issues, please open an issue on GitHub.


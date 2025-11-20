# Project Summary: LA Wildfire Impact Analysis

## Overview
This repository provides a comprehensive analysis framework for studying Los Angeles wildfire impacts on air quality (PM2.5) from 2000-2025 using data from EPA AQS, NOAA, and CalFire APIs.

## Repository Structure

```
la-wildfire-impact-analysis/
├── README.md                    # Main project documentation
├── SETUP.md                     # Detailed setup instructions
├── requirements.txt             # Python dependencies
├── config.py                    # Configuration (API keys, parameters)
├── config.py.example            # Example configuration template
├── .env.example                 # Environment variables template
├── .gitignore                   # Git ignore rules
│
├── scripts/                     # Python scripts
│   ├── fetch_epa_data.py        # Fetch EPA AQS PM2.5 data
│   ├── fetch_noaa_data.py      # Fetch NOAA weather data
│   ├── fetch_calfire_data.py   # Fetch CalFire fire perimeter data
│   ├── fetch_all_data.py       # Fetch all data sources
│   ├── process_data.py         # Data processing and merging pipeline
│   ├── train_pm25_model.py     # PM2.5 prediction model training
│   ├── analyze_fire_trends.py  # Fire severity trend analysis
│   └── visualize.py            # Comprehensive visualizations
│
├── notebooks/                   # Jupyter notebooks
│   └── 01_data_exploration.ipynb
│
├── data/                        # Data storage
│   ├── raw/                     # Raw data from APIs
│   ├── processed/              # Cleaned and merged data
│   └── models/                  # Trained ML models
│
└── outputs/                     # Analysis outputs
    ├── charts/                  # Generated visualizations
    └── reports/                 # Analysis reports
```

## Key Features

### 1. Data Collection
- **EPA AQS API**: Fetches PM2.5 air quality data for Los Angeles County
- **NOAA API**: Retrieves weather data (temperature, precipitation, wind)
- **CalFire API**: Downloads fire perimeter data for California wildfires

### 2. Data Processing
- Cleans and standardizes data from all sources
- Merges datasets by date
- Creates lag features and seasonal indicators
- Handles missing values and data quality issues

### 3. PM2.5 Prediction Model
- Trains multiple ML models (Random Forest, XGBoost, LightGBM, Gradient Boosting)
- Selects best model based on performance
- Generates 30-day PM2.5 forecasts
- Analyzes feature importance using:
  - Built-in feature importance
  - SHAP (SHapley Additive exPlanations) values

### 4. Fire Severity Analysis
- Analyzes fire trends from 2000-2025
- Calculates temporal trends and growth rates
- Examines seasonal patterns
- Studies fire size distribution
- Correlates fire activity with weather variables
- Identifies key drivers of fire intensity

### 5. Visualizations
- PM2.5 time series with fire events
- Correlation heatmaps
- Seasonal patterns
- Fire impact analysis
- Year-over-year comparisons
- Interactive Plotly dashboards

## Workflow

1. **Setup**: Install dependencies and configure API keys
2. **Data Collection**: Fetch data from all three APIs
3. **Data Processing**: Clean, merge, and prepare data
4. **Model Training**: Train PM2.5 prediction models
5. **Analysis**: Analyze fire trends and generate insights
6. **Visualization**: Create charts and dashboards

## Key Questions Answered

1. **What is causing PM2.5 increases?**
   - Feature importance analysis identifies key drivers
   - Weather and fire variables are analyzed for correlation

2. **How grave have fires become?**
   - Temporal trend analysis shows fire severity over time
   - Growth rates and percentage changes are calculated
   - Fire size distribution shows evolution of fire intensity

3. **What variables drive fires?**
   - Weather correlations (temperature, precipitation, wind)
   - Seasonal patterns
   - Statistical trend analysis

## Outputs

### Charts
- Feature importance plots
- Fire trends over time
- PM2.5 time series
- Correlation heatmaps
- Seasonal patterns
- Fire impact analysis
- Interactive dashboards

### Reports
- Fire trends analysis report with statistics
- Model performance metrics
- Feature importance rankings

### Models
- Trained PM2.5 prediction models (saved as .pkl files)
- Forecasts for next 30 days

## Technical Stack

- **Python 3.8+**
- **Data Processing**: pandas, numpy
- **Machine Learning**: scikit-learn, xgboost, lightgbm
- **Visualization**: matplotlib, seaborn, plotly
- **Model Interpretation**: shap
- **Geospatial**: geopandas (for future enhancements)

## Next Steps

1. Configure API keys in `config.py` or `.env`
2. Run `python scripts/fetch_all_data.py` to collect data
3. Process data with `python scripts/process_data.py`
4. Train models with `python scripts/train_pm25_model.py`
5. Analyze trends with `python scripts/analyze_fire_trends.py`
6. Generate visualizations with `python scripts/visualize.py`

## Notes

- EPA API requires sign-up and has rate limits (5 seconds between requests)
- NOAA API may require token for some endpoints
- CalFire data is public, no authentication needed
- Data processing may take time depending on data volume
- Model training time varies by dataset size

## Contributing

This is a research project. Contributions and improvements are welcome!


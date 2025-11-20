# Setup Guide

## Quick Start

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure API Keys**
   
   Option A: Using environment variables (recommended)
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```
   
   Option B: Direct configuration
   ```bash
   cp config.py.example config.py
   # Edit config.py with your API keys
   ```

3. **Fetch Data**
   ```bash
   # Fetch all data at once
   python scripts/fetch_all_data.py
   
   # Or fetch individually
   python scripts/fetch_epa_data.py
   python scripts/fetch_noaa_data.py
   python scripts/fetch_calfire_data.py
   ```

4. **Process Data**
   ```bash
   python scripts/process_data.py
   ```

5. **Run Analysis**
   ```bash
   # Train PM2.5 prediction model
   python scripts/train_pm25_model.py
   
   # Analyze fire trends
   python scripts/analyze_fire_trends.py
   
   # Generate visualizations
   python scripts/visualize.py
   ```

## API Key Setup

### EPA AQS API
1. Visit: https://aqs.epa.gov/aqsweb/documents/data_api.html
2. Sign up for an account
3. You'll receive an email and key
4. Add to `.env` or `config.py`:
   ```
   EPA_EMAIL=your-email@example.com
   EPA_KEY=your-api-key
   ```

### NOAA API
1. Visit: https://www.ncei.noaa.gov/support/access-data-service-api
2. Request a token (optional for most endpoints)
3. Add to `.env` or `config.py`:
   ```
   NOAA_TOKEN=your-token
   ```

### CalFire API
- No API key required - public dataset

## Data Structure

After running the scripts, you'll have:

```
data/
├── raw/
│   ├── epa_pm25_la_2000_2025.csv
│   ├── noaa_weather_la_2000_2025.csv
│   └── calfire_perimeters_2000_2025.csv
├── processed/
│   └── merged_data.csv
└── models/
    └── pm25_model_*.pkl

outputs/
├── charts/
│   ├── feature_importance_*.png
│   ├── fire_trends_overview.png
│   ├── pm25_timeseries.png
│   └── ...
└── reports/
    └── fire_trends_analysis_report.txt
```

## Troubleshooting

### EPA API Issues
- Ensure you've signed up and verified your email
- Check rate limits (5 seconds between requests)
- Verify your email and key are correct

### NOAA API Issues
- Most endpoints work without a token
- If you get rate limited, add a token
- Check station IDs are valid

### CalFire API Issues
- Resource ID may need updating if API changes
- Check: https://data.cnra.ca.gov/dataset/fire-perimeters

### Data Processing Issues
- Ensure all raw data files exist before processing
- Check for missing date columns
- Verify data date ranges overlap

## Next Steps

1. Explore data in Jupyter notebooks: `notebooks/01_data_exploration.ipynb`
2. Review generated charts in `outputs/charts/`
3. Read analysis reports in `outputs/reports/`
4. Customize analysis in the scripts


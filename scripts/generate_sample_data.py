"""
Generate sample data for testing the analysis pipeline
This creates realistic sample datasets when API access is unavailable
"""

import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime, timedelta

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

def generate_sample_epa_data():
    """Generate sample EPA PM2.5 data"""
    print("Generating sample EPA PM2.5 data...")
    
    # Create date range
    start_date = datetime(START_YEAR, 1, 1)
    end_date = datetime(END_YEAR, 12, 31)
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    
    # Generate realistic PM2.5 values with seasonal patterns
    np.random.seed(42)
    n_days = len(dates)
    
    # Base PM2.5 with seasonal variation
    seasonal = np.sin(2 * np.pi * np.arange(n_days) / 365.25) * 5
    trend = np.linspace(12, 8, n_days)  # Decreasing trend over time
    noise = np.random.normal(0, 3, n_days)
    
    pm25_values = trend + seasonal + noise
    pm25_values = np.clip(pm25_values, 2, 50)  # Realistic range
    
    # Create dataframe
    df = pd.DataFrame({
        'date_local': dates,
        'arithmetic_mean': pm25_values,
        'sample_measurement': pm25_values,
        'state_code': '06',
        'county_code': '037',
        'site_num': '0001',
        'parameter_code': PM25_PARAM_CODE,
        'parameter_name': 'PM2.5 - Local Conditions',
        'units_of_measure': 'Micrograms/Cubic Meter'
    })
    
    # Save
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    filename = f"epa_pm25_la_{START_YEAR}_{END_YEAR}.csv"
    filepath = os.path.join(RAW_DATA_DIR, filename)
    df.to_csv(filepath, index=False)
    print(f"✅ Saved {len(df)} EPA records to {filepath}")
    
    return df

def generate_sample_noaa_data():
    """Generate sample NOAA weather data"""
    print("Generating sample NOAA weather data...")
    
    # Create date range
    start_date = datetime(START_YEAR, 1, 1)
    end_date = datetime(END_YEAR, 12, 31)
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    
    np.random.seed(42)
    n_days = len(dates)
    
    # Generate realistic weather data with seasonal patterns
    # Temperature (in Celsius)
    seasonal_temp = np.sin(2 * np.pi * np.arange(n_days) / 365.25) * 8
    base_temp = 20  # LA average
    tavg = base_temp + seasonal_temp + np.random.normal(0, 3, n_days)
    tmax = tavg + 5 + np.random.normal(0, 2, n_days)
    tmin = tavg - 5 + np.random.normal(0, 2, n_days)
    
    # Precipitation (in mm) - mostly dry with occasional rain
    prcp = np.random.exponential(0.5, n_days)
    prcp = np.where(np.random.random(n_days) > 0.85, prcp * 10, 0)  # 15% chance of rain
    
    # Wind speed (in m/s)
    awnd = np.random.normal(3, 1.5, n_days)
    awnd = np.clip(awnd, 0, 15)
    
    # Create dataframe
    df = pd.DataFrame({
        'date': dates,
        'station': 'USW00023174',  # LAX station
        'TMAX': tmax,
        'TMIN': tmin,
        'TAVG': tavg,
        'PRCP': prcp,
        'AWND': awnd
    })
    
    # Save
    filename = f"noaa_weather_la_{START_YEAR}_{END_YEAR}.csv"
    filepath = os.path.join(RAW_DATA_DIR, filename)
    df.to_csv(filepath, index=False)
    print(f"✅ Saved {len(df)} NOAA records to {filepath}")
    
    return df

def generate_sample_calfire_data():
    """Generate sample CalFire wildfire data"""
    print("Generating sample CalFire wildfire data...")
    
    np.random.seed(42)
    
    # Generate fires across the time period
    fires = []
    years = range(START_YEAR, END_YEAR + 1)
    
    for year in years:
        # Number of fires per year (increasing trend)
        n_fires = int(np.random.poisson(15 + (year - START_YEAR) * 0.5))
        
        for i in range(n_fires):
            # Fire start date (mostly summer/fall)
            month = np.random.choice([6, 7, 8, 9, 10], p=[0.1, 0.2, 0.3, 0.3, 0.1])
            day = np.random.randint(1, 28)
            alarm_date = datetime(year, month, day)
            
            # Fire duration (1-60 days)
            duration = int(np.random.exponential(7))
            duration = max(1, min(duration, 60))
            cont_date = alarm_date + timedelta(days=duration)
            
            # Fire size in acres (log-normal distribution)
            acres = np.random.lognormal(mean=5, sigma=2)
            acres = max(10, min(acres, 50000))
            
            # Fire location (LA area)
            lat = np.random.uniform(LA_BOUNDS['min_lat'], LA_BOUNDS['max_lat'])
            lon = np.random.uniform(LA_BOUNDS['min_lon'], LA_BOUNDS['max_lon'])
            
            fires.append({
                'YEAR': year,
                'ALARM_DATE': alarm_date,
                'CONT_DATE': cont_date,
                'ACRES': acres,
                'FIRE_ID': f"FIRE_{year}_{i+1:03d}",
                'FIRE_NAME': f"Sample Fire {year}-{i+1}",
                'LATITUDE': lat,
                'LONGITUDE': lon,
                'COUNTY': 'Los Angeles',
                'UNIT_ID': 'LAC',
                'FIRE_SIZE_CATEGORY': pd.cut([acres], 
                    bins=[0, 100, 300, 1000, 5000, float('inf')],
                    labels=['Small', 'Medium', 'Large', 'Very Large', 'Extreme'])[0]
            })
    
    df = pd.DataFrame(fires)
    
    # Save
    filename = f"calfire_perimeters_{START_YEAR}_{END_YEAR}.csv"
    filepath = os.path.join(RAW_DATA_DIR, filename)
    df.to_csv(filepath, index=False)
    print(f"✅ Saved {len(df)} CalFire records to {filepath}")
    print(f"   Total acres: {df['ACRES'].sum():,.0f}")
    
    return df

def main():
    """Generate all sample data"""
    print("=" * 60)
    print("Generating Sample Data for Testing")
    print("=" * 60)
    print()
    
    # Generate sample data
    epa_df = generate_sample_epa_data()
    noaa_df = generate_sample_noaa_data()
    calfire_df = generate_sample_calfire_data()
    
    print()
    print("=" * 60)
    print("Sample data generation complete!")
    print("=" * 60)
    print(f"\nGenerated:")
    print(f"  - EPA PM2.5: {len(epa_df):,} records")
    print(f"  - NOAA Weather: {len(noaa_df):,} records")
    print(f"  - CalFire Fires: {len(calfire_df):,} records")
    print(f"\nYou can now run:")
    print(f"  python scripts/process_data.py")
    print(f"  python scripts/analyze_fire_trends.py")
    print(f"  python scripts/visualize.py")

if __name__ == "__main__":
    main()


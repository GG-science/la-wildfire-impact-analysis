"""
Process and merge data from EPA, NOAA, and CalFire sources
"""

import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime, timedelta

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

def load_epa_data():
    """Load EPA PM2.5 data"""
    filename = f"epa_pm25_la_{START_YEAR}_{END_YEAR}.csv"
    filepath = os.path.join(RAW_DATA_DIR, filename)
    
    if not os.path.exists(filepath):
        print(f"EPA data file not found: {filepath}")
        return pd.DataFrame()
    
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} EPA records")
    return df

def load_noaa_data():
    """Load NOAA weather data"""
    filename = f"noaa_weather_la_{START_YEAR}_{END_YEAR}.csv"
    filepath = os.path.join(RAW_DATA_DIR, filename)
    
    if not os.path.exists(filepath):
        print(f"NOAA data file not found: {filepath}")
        return pd.DataFrame()
    
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} NOAA records")
    return df

def load_calfire_data():
    """Load CalFire fire data"""
    filename = f"calfire_perimeters_{START_YEAR}_{END_YEAR}.csv"
    filepath = os.path.join(RAW_DATA_DIR, filename)
    
    if not os.path.exists(filepath):
        print(f"CalFire data file not found: {filepath}")
        return pd.DataFrame()
    
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} CalFire records")
    return df

def process_epa_data(df):
    """Process EPA PM2.5 data"""
    if df.empty:
        return df
    
    # Convert date column
    if 'date_local' in df.columns:
        df['date'] = pd.to_datetime(df['date_local'])
    elif 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
    
    # Extract date components
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['day_of_year'] = df['date'].dt.dayofyear
    
    # Convert PM2.5 to numeric
    if 'arithmetic_mean' in df.columns:
        df['pm25'] = pd.to_numeric(df['arithmetic_mean'], errors='coerce')
    elif 'sample_measurement' in df.columns:
        df['pm25'] = pd.to_numeric(df['sample_measurement'], errors='coerce')
    
    # Aggregate by date and site (if multiple monitors)
    if 'site_number' in df.columns or 'site_num' in df.columns:
        site_col = 'site_number' if 'site_number' in df.columns else 'site_num'
        df_agg = df.groupby(['date', site_col]).agg({
            'pm25': 'mean'
        }).reset_index()
    else:
        df_agg = df.groupby('date').agg({
            'pm25': 'mean'
        }).reset_index()
    
    return df_agg

def process_noaa_data(df):
    """Process NOAA weather data"""
    if df.empty:
        return df
    
    # Convert date column
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
    
    # Aggregate by date (average across stations)
    numeric_cols = ['TMAX', 'TMIN', 'TAVG', 'PRCP', 'AWND']
    available_cols = [col for col in numeric_cols if col in df.columns]
    
    if available_cols:
        df_agg = df.groupby('date')[available_cols].mean().reset_index()
    else:
        df_agg = df.groupby('date').first().reset_index()
    
    # Extract date components
    df_agg['year'] = df_agg['date'].dt.year
    df_agg['month'] = df_agg['date'].dt.month
    df_agg['day_of_year'] = df_agg['date'].dt.dayofyear
    
    return df_agg

def process_calfire_data(df):
    """Process CalFire data and create daily fire indicators"""
    if df.empty:
        return df
    
    # Convert date columns
    date_cols = ['ALARM_DATE', 'CONT_DATE']
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')
    
    # Create date range for each fire
    fire_dates = []
    
    for _, row in df.iterrows():
        if pd.notna(row.get('ALARM_DATE')) and pd.notna(row.get('CONT_DATE')):
            date_range = pd.date_range(
                start=row['ALARM_DATE'],
                end=row['CONT_DATE'],
                freq='D'
            )
            
            for date in date_range:
                fire_dates.append({
                    'date': date,
                    'fire_acres': row.get('ACRES', 0),
                    'fire_count': 1,
                    'year': date.year
                })
    
    if fire_dates:
        fire_df = pd.DataFrame(fire_dates)
        
        # Aggregate by date
        fire_daily = fire_df.groupby('date').agg({
            'fire_acres': 'sum',
            'fire_count': 'sum'
        }).reset_index()
        
        # Create rolling averages
        fire_daily['fire_acres_7d'] = fire_daily['fire_acres'].rolling(7, min_periods=1).mean()
        fire_daily['fire_acres_30d'] = fire_daily['fire_acres'].rolling(30, min_periods=1).mean()
        
        return fire_daily
    else:
        return pd.DataFrame(columns=['date', 'fire_acres', 'fire_count'])

def merge_all_data(epa_df, noaa_df, fire_df):
    """Merge all datasets by date"""
    # Start with EPA data as base
    merged = epa_df.copy()
    
    # Merge NOAA weather data
    if not noaa_df.empty:
        merged = merged.merge(
            noaa_df,
            on='date',
            how='left',
            suffixes=('', '_weather')
        )
    
    # Merge fire data
    if not fire_df.empty:
        merged = merged.merge(
            fire_df,
            on='date',
            how='left',
            suffixes=('', '_fire')
        )
        # Fill NaN fire values with 0
        fire_cols = ['fire_acres', 'fire_count', 'fire_acres_7d', 'fire_acres_30d']
        for col in fire_cols:
            if col in merged.columns:
                merged[col] = merged[col].fillna(0)
    else:
        # Add empty fire columns
        merged['fire_acres'] = 0
        merged['fire_count'] = 0
        merged['fire_acres_7d'] = 0
        merged['fire_acres_30d'] = 0
    
    # Sort by date
    merged = merged.sort_values('date').reset_index(drop=True)
    
    # Create lag features for PM2.5
    merged['pm25_lag1'] = merged['pm25'].shift(1)
    merged['pm25_lag7'] = merged['pm25'].shift(7)
    merged['pm25_lag30'] = merged['pm25'].shift(30)
    
    # Create seasonal features
    merged['sin_day'] = np.sin(2 * np.pi * merged['day_of_year'] / 365.25)
    merged['cos_day'] = np.cos(2 * np.pi * merged['day_of_year'] / 365.25)
    merged['sin_month'] = np.sin(2 * np.pi * merged['month'] / 12)
    merged['cos_month'] = np.cos(2 * np.pi * merged['month'] / 12)
    
    return merged

def save_processed_data(df, filename='merged_data.csv'):
    """Save processed data"""
    filepath = os.path.join(PROCESSED_DATA_DIR, filename)
    df.to_csv(filepath, index=False)
    print(f"Processed data saved to {filepath}")
    return filepath

def main():
    """Main processing pipeline"""
    print("=" * 60)
    print("Data Processing Pipeline")
    print("=" * 60)
    
    # Create output directory
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    
    # Load data
    print("\n1. Loading data...")
    epa_df = load_epa_data()
    noaa_df = load_noaa_data()
    fire_df = load_calfire_data()
    
    # Process data
    print("\n2. Processing data...")
    epa_processed = process_epa_data(epa_df)
    noaa_processed = process_noaa_data(noaa_df)
    fire_processed = process_calfire_data(fire_df)
    
    # Merge data
    print("\n3. Merging datasets...")
    merged_df = merge_all_data(epa_processed, noaa_processed, fire_processed)
    
    # Save processed data
    print("\n4. Saving processed data...")
    save_processed_data(merged_df)
    
    # Print summary
    print("\n" + "=" * 60)
    print("Processing Complete!")
    print("=" * 60)
    print(f"\nTotal records: {len(merged_df)}")
    print(f"Date range: {merged_df['date'].min()} to {merged_df['date'].max()}")
    print(f"\nColumns: {', '.join(merged_df.columns)}")
    print(f"\nMissing values:")
    print(merged_df.isnull().sum()[merged_df.isnull().sum() > 0])

if __name__ == "__main__":
    main()


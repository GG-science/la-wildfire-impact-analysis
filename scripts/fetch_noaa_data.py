"""
Fetch weather data from NOAA API for Los Angeles area
"""

import requests
import pandas as pd
import time
import os
import sys
from datetime import datetime
from tqdm import tqdm

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

def get_noaa_stations(lat_min, lat_max, lon_min, lon_max):
    """
    Get NOAA weather stations in the specified bounding box
    
    Parameters:
    -----------
    lat_min, lat_max, lon_min, lon_max : float
        Geographic bounds
    
    Returns:
    --------
    list : List of station IDs
    """
    # Using NOAA's station search API
    base_url = "https://www.ncei.noaa.gov/cdo-web/api/v2/stations"
    
    params = {
        'extent': f"{lat_min},{lon_min},{lat_max},{lon_max}",
        'datatypeid': 'TMAX,TMIN,PRCP,AWND',
        'limit': 1000
    }
    
    headers = {}
    if NOAA_TOKEN:
        headers['token'] = NOAA_TOKEN
    
    try:
        response = requests.get(base_url, params=params, headers=headers, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        stations = data.get('results', [])
        
        # Filter for stations with good data coverage
        station_ids = [s['id'] for s in stations if s.get('datacoverage', 0) > 0.5]
        
        print(f"Found {len(station_ids)} NOAA stations in LA area")
        return station_ids
        
    except Exception as e:
        print(f"Error fetching stations: {e}")
        # Fallback to known LA stations
        return ['USW00023174', 'USW00023188', 'USC00044730']  # LAX, BUR, Downtown LA

def fetch_noaa_data_by_year(year, station_ids, datatypes=['TMAX', 'TMIN', 'PRCP', 'AWND']):
    """
    Fetch NOAA data for specific year and stations
    
    Parameters:
    -----------
    year : int
        Year to fetch
    station_ids : list
        List of station IDs
    datatypes : list
        Data types to fetch
    
    Returns:
    --------
    pd.DataFrame : Weather data
    """
    base_url = "https://www.ncei.noaa.gov/cdo-web/api/v2/data"
    
    all_data = []
    
    for station_id in station_ids:
        for datatype in datatypes:
            params = {
                'datasetid': 'GHCND',  # Daily Summaries
                'stationid': station_id,
                'datatypeid': datatype,
                'startdate': f"{year}-01-01",
                'enddate': f"{year}-12-31",
                'limit': 1000
            }
            
            headers = {}
            if NOAA_TOKEN:
                headers['token'] = NOAA_TOKEN
            
            try:
                response = requests.get(base_url, params=params, headers=headers, timeout=30)
                response.raise_for_status()
                
                data = response.json()
                results = data.get('results', [])
                
                if results:
                    df = pd.DataFrame(results)
                    all_data.append(df)
                
                time.sleep(NOAA_RATE_LIMIT_DELAY)
                
            except Exception as e:
                print(f"Error fetching {datatype} for station {station_id} in {year}: {e}")
                continue
    
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        return combined_df
    else:
        return pd.DataFrame()

def fetch_all_noaa_data(start_year=START_YEAR, end_year=END_YEAR):
    """
    Fetch NOAA data for all years
    
    Parameters:
    -----------
    start_year : int
        Starting year
    end_year : int
        Ending year
    
    Returns:
    --------
    pd.DataFrame : Combined weather data
    """
    # Get stations in LA area
    stations = get_noaa_stations(
        LA_BOUNDS['min_lat'], 
        LA_BOUNDS['max_lat'],
        LA_BOUNDS['min_lon'],
        LA_BOUNDS['max_lon']
    )
    
    if not stations:
        print("No stations found, using default LA stations")
        stations = ['USW00023174', 'USW00023188']  # LAX and Burbank
    
    all_data = []
    
    print(f"Fetching NOAA weather data from {start_year} to {end_year}...")
    
    for year in tqdm(range(start_year, end_year + 1)):
        df = fetch_noaa_data_by_year(year, stations)
        if not df.empty:
            all_data.append(df)
        
        time.sleep(NOAA_RATE_LIMIT_DELAY)
    
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        print(f"\nFetched {len(combined_df)} weather records")
        return combined_df
    else:
        print("No weather data fetched")
        return pd.DataFrame()

def process_noaa_data(df):
    """
    Process and pivot NOAA data into daily format
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw NOAA data
    
    Returns:
    --------
    pd.DataFrame : Processed daily weather data
    """
    if df.empty:
        return df
    
    # Pivot data to have one row per date/station
    df['date'] = pd.to_datetime(df['date'])
    
    # Pivot by station and date
    pivoted = df.pivot_table(
        index=['station', 'date'],
        columns='datatype',
        values='value',
        aggfunc='first'
    ).reset_index()
    
    # Rename columns
    pivoted.columns.name = None
    
    # Convert temperature from tenths of degrees C to degrees C
    if 'TMAX' in pivoted.columns:
        pivoted['TMAX'] = pivoted['TMAX'] / 10.0
    if 'TMIN' in pivoted.columns:
        pivoted['TMIN'] = pivoted['TMIN'] / 10.0
    
    # Convert precipitation from tenths of mm to mm
    if 'PRCP' in pivoted.columns:
        pivoted['PRCP'] = pivoted['PRCP'] / 10.0
    
    # Calculate average temperature
    if 'TMAX' in pivoted.columns and 'TMIN' in pivoted.columns:
        pivoted['TAVG'] = (pivoted['TMAX'] + pivoted['TMIN']) / 2.0
    
    return pivoted

def save_noaa_data(df, filename=None):
    """
    Save NOAA data to CSV
    
    Parameters:
    -----------
    df : pd.DataFrame
        Data to save
    filename : str, optional
        Output filename
    """
    if filename is None:
        filename = f"noaa_weather_la_{START_YEAR}_{END_YEAR}.csv"
    
    filepath = os.path.join(RAW_DATA_DIR, filename)
    df.to_csv(filepath, index=False)
    print(f"Data saved to {filepath}")

def main():
    """Main function to fetch and save NOAA data"""
    # Create output directory
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    
    # Fetch data
    df = fetch_all_noaa_data()
    
    if not df.empty:
        # Process data
        processed_df = process_noaa_data(df)
        
        # Save data
        save_noaa_data(processed_df)
        
        # Print summary
        print("\nData Summary:")
        print(f"Total records: {len(processed_df)}")
        if 'date' in processed_df.columns:
            print(f"Date range: {processed_df['date'].min()} to {processed_df['date'].max()}")
        print(f"Columns: {', '.join(processed_df.columns)}")
    else:
        print("No data to save")

if __name__ == "__main__":
    main()


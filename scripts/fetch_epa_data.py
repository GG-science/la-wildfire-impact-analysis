"""
Fetch PM2.5 air quality data from EPA AQS API for Los Angeles County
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

def fetch_epa_data_by_year(year, param_code=PM25_PARAM_CODE, state_code=LA_STATE_CODE, 
                          county_code=LA_COUNTY_CODE):
    """
    Fetch EPA AQS data for a specific year
    
    Parameters:
    -----------
    year : int
        Year to fetch data for
    param_code : str
        Parameter code (default: PM2.5)
    state_code : str
        State code (default: California)
    county_code : str
        County code (default: Los Angeles)
    
    Returns:
    --------
    pd.DataFrame : Air quality data
    """
    base_url = "https://aqs.epa.gov/data/api/dailyData/byCounty"
    
    # EPA API requires dates in YYYYMMDD format
    bdate = f"{year}0101"
    edate = f"{year}1231"
    
    params = {
        'email': EPA_EMAIL,
        'key': EPA_KEY,
        'param': param_code,
        'bdate': bdate,
        'edate': edate,
        'state': state_code,
        'county': county_code
    }
    
    try:
        response = requests.get(base_url, params=params, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        if data.get('Header', [{}])[0].get('status') == 'Success':
            rows = data.get('Data', [])
            if rows:
                df = pd.DataFrame(rows)
                return df
            else:
                print(f"No data returned for year {year}")
                return pd.DataFrame()
        else:
            error_msg = data.get('Header', [{}])[0].get('error', ['Unknown error'])
            print(f"Error fetching data for {year}: {error_msg}")
            return pd.DataFrame()
            
    except requests.exceptions.RequestException as e:
        print(f"Request error for year {year}: {e}")
        return pd.DataFrame()
    except Exception as e:
        print(f"Unexpected error for year {year}: {e}")
        return pd.DataFrame()

def fetch_all_epa_data(start_year=START_YEAR, end_year=END_YEAR):
    """
    Fetch EPA data for all years in range
    
    Parameters:
    -----------
    start_year : int
        Starting year
    end_year : int
        Ending year
    
    Returns:
    --------
    pd.DataFrame : Combined data for all years
    """
    all_data = []
    
    print(f"Fetching EPA AQS data from {start_year} to {end_year}...")
    
    for year in tqdm(range(start_year, end_year + 1)):
        df = fetch_epa_data_by_year(year)
        if not df.empty:
            all_data.append(df)
        
        # Rate limiting - wait between requests
        if year < end_year:
            time.sleep(EPA_RATE_LIMIT_DELAY)
    
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        print(f"\nFetched {len(combined_df)} records")
        return combined_df
    else:
        print("No data fetched")
        return pd.DataFrame()

def save_epa_data(df, filename=None):
    """
    Save EPA data to CSV
    
    Parameters:
    -----------
    df : pd.DataFrame
        Data to save
    filename : str, optional
        Output filename
    """
    if filename is None:
        filename = f"epa_pm25_la_{START_YEAR}_{END_YEAR}.csv"
    
    filepath = os.path.join(RAW_DATA_DIR, filename)
    df.to_csv(filepath, index=False)
    print(f"Data saved to {filepath}")

def main():
    """Main function to fetch and save EPA data"""
    # Check if config is set
    if EPA_EMAIL == 'your-email@example.com' or EPA_KEY == 'your-epa-api-key':
        print("ERROR: Please configure your EPA API credentials in config.py")
        print("Sign up at: https://aqs.epa.gov/aqsweb/documents/data_api.html")
        return
    
    # Create output directory if it doesn't exist
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    
    # Fetch data
    df = fetch_all_epa_data()
    
    if not df.empty:
        # Save data
        save_epa_data(df)
        
        # Print summary
        print("\nData Summary:")
        print(f"Total records: {len(df)}")
        if 'date_local' in df.columns:
            print(f"Date range: {df['date_local'].min()} to {df['date_local'].max()}")
        print(f"Columns: {', '.join(df.columns)}")
    else:
        print("No data to save")

if __name__ == "__main__":
    main()


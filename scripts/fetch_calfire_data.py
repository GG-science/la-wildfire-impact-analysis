"""
Fetch California fire perimeter data from CalFire API
"""

import requests
import pandas as pd
import os
import sys
from datetime import datetime
from tqdm import tqdm

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

def fetch_calfire_data():
    """
    Fetch all CalFire fire perimeter data
    
    Returns:
    --------
    pd.DataFrame : Fire perimeter data
    """
    # CalFire uses CKAN API
    base_url = "https://data.cnra.ca.gov/api/3/action/datastore_search"
    
    # Fire perimeters resource ID (this may need to be updated)
    resource_id = "ee6a3c31-7756-4c58-8c34-79bda893f828"
    
    all_records = []
    offset = 0
    limit = 32000  # Max records per request
    
    print("Fetching CalFire fire perimeter data...")
    
    while True:
        params = {
            'resource_id': resource_id,
            'limit': limit,
            'offset': offset
        }
        
        try:
            response = requests.get(base_url, params=params, timeout=60)
            response.raise_for_status()
            
            data = response.json()
            
            if data.get('success'):
                records = data.get('result', {}).get('records', [])
                
                if not records:
                    break
                
                all_records.extend(records)
                offset += len(records)
                
                print(f"Fetched {len(all_records)} records...")
                
                # Check if we've got all records
                total_count = data.get('result', {}).get('total', 0)
                if offset >= total_count:
                    break
            else:
                print(f"API returned unsuccessful response: {data.get('error', 'Unknown error')}")
                break
                
        except Exception as e:
            print(f"Error fetching data at offset {offset}: {e}")
            break
    
    if all_records:
        df = pd.DataFrame(all_records)
        print(f"\nFetched {len(df)} fire perimeter records")
        return df
    else:
        print("No fire data fetched")
        return pd.DataFrame()

def filter_la_fires(df):
    """
    Filter fires that affect Los Angeles County
    
    Parameters:
    -----------
    df : pd.DataFrame
        All fire data
    
    Returns:
    --------
    pd.DataFrame : Fires affecting LA area
    """
    if df.empty:
        return df
    
    # Filter by year range
    if 'YEAR_' in df.columns or 'YEAR' in df.columns:
        year_col = 'YEAR_' if 'YEAR_' in df.columns else 'YEAR'
        df = df[(df[year_col] >= START_YEAR) & (df[year_col] <= END_YEAR)]
    
    # Filter by geographic bounds (if coordinates available)
    # LA County bounds
    la_lat_min, la_lat_max = LA_BOUNDS['min_lat'], LA_BOUNDS['max_lat']
    la_lon_min, la_lon_max = LA_BOUNDS['min_lon'], LA_BOUNDS['max_lon']
    
    # Check if fire intersects LA bounds
    # This is simplified - in practice, you'd want to check polygon intersection
    if 'LATITUDE' in df.columns and 'LONGITUDE' in df.columns:
        df = df[
            (df['LATITUDE'] >= la_lat_min) & (df['LATITUDE'] <= la_lat_max) &
            (df['LONGITUDE'] >= la_lon_min) & (df['LONGITUDE'] <= la_lon_max)
        ]
    
    # Also include fires in nearby counties that might affect LA air quality
    # Ventura, Kern, San Bernardino, Riverside counties
    nearby_counties = ['VENTURA', 'KERN', 'SAN BERNARDINO', 'RIVERSIDE', 'SANTA BARBARA']
    
    if 'COUNTY' in df.columns:
        df_la = df[df['COUNTY'].str.contains('LOS ANGELES', case=False, na=False)]
        df_nearby = df[df['COUNTY'].str.contains('|'.join(nearby_counties), case=False, na=False)]
        df = pd.concat([df_la, df_nearby]).drop_duplicates()
    
    return df

def process_calfire_data(df):
    """
    Process and clean CalFire data
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw fire data
    
    Returns:
    --------
    pd.DataFrame : Processed fire data
    """
    if df.empty:
        return df
    
    # Standardize column names
    column_mapping = {
        'YEAR_': 'YEAR',
        'ALARM_DATE': 'ALARM_DATE',
        'CONT_DATE': 'CONT_DATE',
        'GIS_ACRES': 'ACRES',
        'OBJECTID': 'FIRE_ID'
    }
    
    for old_col, new_col in column_mapping.items():
        if old_col in df.columns and new_col not in df.columns:
            df[new_col] = df[old_col]
    
    # Convert date columns
    date_cols = ['ALARM_DATE', 'CONT_DATE']
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')
    
    # Calculate fire duration
    if 'ALARM_DATE' in df.columns and 'CONT_DATE' in df.columns:
        df['FIRE_DURATION_DAYS'] = (df['CONT_DATE'] - df['ALARM_DATE']).dt.days
    
    # Convert acres to numeric
    if 'ACRES' in df.columns:
        df['ACRES'] = pd.to_numeric(df['ACRES'], errors='coerce')
    
    # Create fire intensity categories
    if 'ACRES' in df.columns:
        df['FIRE_SIZE_CATEGORY'] = pd.cut(
            df['ACRES'],
            bins=[0, 100, 300, 1000, 5000, float('inf')],
            labels=['Small', 'Medium', 'Large', 'Very Large', 'Extreme']
        )
    
    return df

def save_calfire_data(df, filename=None):
    """
    Save CalFire data to CSV
    
    Parameters:
    -----------
    df : pd.DataFrame
        Data to save
    filename : str, optional
        Output filename
    """
    if filename is None:
        filename = f"calfire_perimeters_{START_YEAR}_{END_YEAR}.csv"
    
    filepath = os.path.join(RAW_DATA_DIR, filename)
    df.to_csv(filepath, index=False)
    print(f"Data saved to {filepath}")

def main():
    """Main function to fetch and save CalFire data"""
    # Create output directory
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    
    # Fetch data
    df = fetch_calfire_data()
    
    if not df.empty:
        # Filter for LA area
        df_la = filter_la_fires(df)
        
        # Process data
        processed_df = process_calfire_data(df_la)
        
        # Save data
        save_calfire_data(processed_df)
        
        # Print summary
        print("\nData Summary:")
        print(f"Total fire records: {len(processed_df)}")
        if 'YEAR' in processed_df.columns:
            print(f"Year range: {processed_df['YEAR'].min()} to {processed_df['YEAR'].max()}")
        if 'ACRES' in processed_df.columns:
            print(f"Total acres burned: {processed_df['ACRES'].sum():,.0f}")
        print(f"Columns: {', '.join(processed_df.columns)}")
    else:
        print("No data to save")

if __name__ == "__main__":
    main()


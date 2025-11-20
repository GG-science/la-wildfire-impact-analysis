"""
Analyze fire severity trends from 2000-2025
Identify variables driving fire intensity
"""

import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

def load_fire_data():
    """Load CalFire data"""
    filename = f"calfire_perimeters_{START_YEAR}_{END_YEAR}.csv"
    filepath = os.path.join(RAW_DATA_DIR, filename)
    
    if not os.path.exists(filepath):
        print(f"CalFire data file not found: {filepath}")
        return None
    
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} fire records")
    return df

def load_weather_data():
    """Load NOAA weather data"""
    filename = f"noaa_weather_la_{START_YEAR}_{END_YEAR}.csv"
    filepath = os.path.join(RAW_DATA_DIR, filename)
    
    if not os.path.exists(filepath):
        print(f"NOAA data file not found: {filepath}")
        return None
    
    df = pd.read_csv(filepath, parse_dates=['date'])
    return df

def load_epa_data():
    """Load EPA PM2.5 air quality data"""
    filename = f"epa_pm25_la_{START_YEAR}_{END_YEAR}.csv"
    filepath = os.path.join(RAW_DATA_DIR, filename)
    
    if not os.path.exists(filepath):
        print(f"EPA data file not found: {filepath}")
        return None
    
    df = pd.read_csv(filepath)
    
    # Convert date column
    if 'date_local' in df.columns:
        df['date'] = pd.to_datetime(df['date_local'])
    elif 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
    
    # Find PM2.5 column
    pm25_col = None
    for col in df.columns:
        if 'pm25' in col.lower() or 'arithmetic_mean' in col.lower() or ('sample' in col.lower() and 'value' in col.lower()):
            pm25_col = col
            break
    
    if pm25_col:
        # Create daily averages
        epa_daily = df.groupby('date').agg({
            pm25_col: 'mean'
        }).reset_index()
        epa_daily.rename(columns={pm25_col: 'pm25'}, inplace=True)
        epa_daily['year'] = epa_daily['date'].dt.year
        return epa_daily
    
    return None

def process_fire_data(df):
    """Process and clean fire data"""
    # Convert date columns
    date_cols = ['ALARM_DATE', 'CONT_DATE']
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')
    
    # Standardize year column
    if 'YEAR_' in df.columns:
        df['YEAR'] = df['YEAR_']
    
    # Convert acres to numeric
    if 'ACRES' in df.columns:
        df['ACRES'] = pd.to_numeric(df['ACRES'], errors='coerce')
    elif 'GIS_ACRES' in df.columns:
        df['ACRES'] = pd.to_numeric(df['GIS_ACRES'], errors='coerce')
    
    # Calculate fire duration
    if 'ALARM_DATE' in df.columns and 'CONT_DATE' in df.columns:
        df['DURATION'] = (df['CONT_DATE'] - df['ALARM_DATE']).dt.days
    
    # Filter valid data
    df = df[df['ACRES'] > 0].copy()
    df = df[df['YEAR'] >= START_YEAR].copy()
    df = df[df['YEAR'] <= END_YEAR].copy()
    
    return df

def analyze_temporal_trends(df):
    """Analyze fire trends over time"""
    # Annual statistics
    annual_stats = df.groupby('YEAR').agg({
        'ACRES': ['sum', 'mean', 'max', 'count'],
        'DURATION': 'mean' if 'DURATION' in df.columns else lambda x: 0
    }).reset_index()
    
    annual_stats.columns = ['YEAR', 'TOTAL_ACRES', 'AVG_ACRES', 'MAX_ACRES', 'FIRE_COUNT', 'AVG_DURATION']
    
    # Calculate growth rates
    annual_stats['ACRES_GROWTH'] = annual_stats['TOTAL_ACRES'].pct_change() * 100
    annual_stats['COUNT_GROWTH'] = annual_stats['FIRE_COUNT'].pct_change() * 100
    
    return annual_stats

def analyze_seasonal_patterns(df):
    """Analyze seasonal fire patterns"""
    if 'ALARM_DATE' in df.columns:
        df['MONTH'] = pd.to_datetime(df['ALARM_DATE']).dt.month
        df['SEASON'] = df['MONTH'].apply(lambda x: 
            'Winter' if x in [12, 1, 2] else
            'Spring' if x in [3, 4, 5] else
            'Summer' if x in [6, 7, 8] else 'Fall'
        )
        
        count_col = 'FIRE_ID' if 'FIRE_ID' in df.columns else 'ACRES'
        seasonal_stats = df.groupby(['YEAR', 'SEASON']).agg({
            'ACRES': 'sum',
            count_col: 'count'
        }).reset_index()
        seasonal_stats.rename(columns={count_col: 'FIRE_COUNT'}, inplace=True)
        
        return seasonal_stats, df
    return None, df

def analyze_fire_size_distribution(df):
    """Analyze fire size distribution"""
    # Create size categories
    df['SIZE_CATEGORY'] = pd.cut(
        df['ACRES'],
        bins=[0, 100, 300, 1000, 5000, float('inf')],
        labels=['Small (<100)', 'Medium (100-300)', 'Large (300-1K)', 
                'Very Large (1K-5K)', 'Extreme (>5K)']
    )
    
    size_trends = df.groupby(['YEAR', 'SIZE_CATEGORY']).size().reset_index(name='COUNT')
    
    return size_trends, df

def correlate_with_weather(fire_df, weather_df, epa_df=None):
    """Correlate fire activity with weather variables and PM2.5"""
    if weather_df is None:
        return None, None
    
    # Aggregate weather by year
    weather_df['YEAR'] = pd.to_datetime(weather_df['date']).dt.year
    weather_annual = weather_df.groupby('YEAR').agg({
        'TMAX': 'mean',
        'TMIN': 'mean',
        'TAVG': 'mean',
        'PRCP': 'sum',
        'AWND': 'mean'
    }).reset_index()
    
    # Aggregate fires by year
    count_col = 'FIRE_ID' if 'FIRE_ID' in fire_df.columns else 'ACRES'
    fire_annual = fire_df.groupby('YEAR').agg({
        'ACRES': 'sum',
        count_col: 'count'
    }).reset_index()
    fire_annual.columns = ['YEAR', 'TOTAL_ACRES', 'FIRE_COUNT']
    
    # Merge weather and fire data
    merged = fire_annual.merge(weather_annual, on='YEAR', how='inner')
    
    # Add PM2.5 data if available
    if epa_df is not None:
        epa_annual = epa_df.groupby('year').agg({
            'pm25': 'mean'
        }).reset_index()
        epa_annual.columns = ['YEAR', 'PM25_MEAN']
        merged = merged.merge(epa_annual, on='YEAR', how='left')
    
    # Calculate correlations
    correlations = {}
    
    # Weather correlations
    for col in ['TMAX', 'TMIN', 'TAVG', 'PRCP', 'AWND']:
        if col in merged.columns:
            corr_acres = merged['TOTAL_ACRES'].corr(merged[col])
            corr_count = merged['FIRE_COUNT'].corr(merged[col])
            correlations[col] = {
                'acres_correlation': corr_acres,
                'count_correlation': corr_count
            }
    
    # PM2.5 correlations
    if 'PM25_MEAN' in merged.columns:
        corr_acres_pm25 = merged['TOTAL_ACRES'].corr(merged['PM25_MEAN'])
        corr_count_pm25 = merged['FIRE_COUNT'].corr(merged['PM25_MEAN'])
        correlations['PM25'] = {
            'acres_correlation': corr_acres_pm25,
            'count_correlation': corr_count_pm25
        }
    
    return correlations, merged

def plot_fire_trends(annual_stats):
    """Plot fire trend charts"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Total acres burned over time
    axes[0, 0].plot(annual_stats['YEAR'], annual_stats['TOTAL_ACRES'], marker='o', linewidth=2)
    axes[0, 0].set_xlabel('Year', fontsize=12)
    axes[0, 0].set_ylabel('Total Acres Burned', fontsize=12)
    axes[0, 0].set_title('Total Acres Burned by Year', fontsize=14, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Fire count over time
    axes[0, 1].plot(annual_stats['YEAR'], annual_stats['FIRE_COUNT'], marker='o', color='orange', linewidth=2)
    axes[0, 1].set_xlabel('Year', fontsize=12)
    axes[0, 1].set_ylabel('Number of Fires', fontsize=12)
    axes[0, 1].set_title('Number of Fires by Year', fontsize=14, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Average fire size
    axes[1, 0].plot(annual_stats['YEAR'], annual_stats['AVG_ACRES'], marker='o', color='green', linewidth=2)
    axes[1, 0].set_xlabel('Year', fontsize=12)
    axes[1, 0].set_ylabel('Average Fire Size (Acres)', fontsize=12)
    axes[1, 0].set_title('Average Fire Size by Year', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Growth rates
    axes[1, 1].bar(annual_stats['YEAR'], annual_stats['ACRES_GROWTH'], alpha=0.7, color='red')
    axes[1, 1].axhline(y=0, color='black', linestyle='--', linewidth=1)
    axes[1, 1].set_xlabel('Year', fontsize=12)
    axes[1, 1].set_ylabel('Growth Rate (%)', fontsize=12)
    axes[1, 1].set_title('Year-over-Year Growth in Acres Burned', fontsize=14, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    filepath = os.path.join(CHARTS_DIR, 'fire_trends_overview.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Fire trends chart saved to {filepath}")
    plt.close()

def plot_fire_size_distribution(size_trends):
    """Plot fire size distribution over time"""
    plt.figure(figsize=(14, 8))
    
    # Pivot for stacked area chart
    pivot = size_trends.pivot(index='YEAR', columns='SIZE_CATEGORY', values='COUNT').fillna(0)
    
    pivot.plot(kind='area', stacked=True, alpha=0.7, figsize=(14, 8))
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Number of Fires', fontsize=12)
    plt.title('Fire Size Distribution Over Time', fontsize=16, fontweight='bold')
    plt.legend(title='Fire Size Category', loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    filepath = os.path.join(CHARTS_DIR, 'fire_size_distribution.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Fire size distribution chart saved to {filepath}")
    plt.close()

def plot_seasonal_patterns(seasonal_stats):
    """Plot seasonal fire patterns"""
    if seasonal_stats is None:
        return
    
    plt.figure(figsize=(14, 8))
    
    # Pivot for grouped bar chart
    pivot = seasonal_stats.pivot(index='YEAR', columns='SEASON', values='ACRES')
    
    pivot.plot(kind='bar', figsize=(14, 8), width=0.8)
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Acres Burned', fontsize=12)
    plt.title('Seasonal Fire Patterns Over Time', fontsize=16, fontweight='bold')
    plt.legend(title='Season', loc='upper left')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    filepath = os.path.join(CHARTS_DIR, 'seasonal_fire_patterns.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Seasonal patterns chart saved to {filepath}")
    plt.close()

def plot_weather_correlations(merged):
    """Plot correlations between weather, PM2.5, and fires"""
    if merged is None:
        return
    
    # Determine layout based on available variables
    weather_vars = ['TMAX', 'TMIN', 'TAVG', 'PRCP', 'AWND']
    available_vars = [var for var in weather_vars if var in merged.columns]
    
    # Add PM2.5 if available
    if 'PM25_MEAN' in merged.columns:
        available_vars.append('PM25_MEAN')
    
    n_vars = len(available_vars)
    if n_vars == 0:
        return
    
    # Create grid layout (2 rows, 3 cols = 6 subplots)
    n_cols = 3
    n_rows = (n_vars + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 6*n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()
    
    for i, var in enumerate(available_vars):
        if var in merged.columns:
            axes[i].scatter(merged[var], merged['TOTAL_ACRES'], alpha=0.6)
            
            # Label based on variable type
            if var == 'PM25_MEAN':
                axes[i].set_xlabel('PM2.5 (μg/m³)', fontsize=12)
                axes[i].set_title('PM2.5 vs Acres Burned', fontsize=12, fontweight='bold')
            else:
                axes[i].set_xlabel(var, fontsize=12)
                axes[i].set_title(f'{var} vs Acres Burned', fontsize=12, fontweight='bold')
            
            axes[i].set_ylabel('Total Acres Burned', fontsize=12)
            
            # Add trend line
            valid_data = merged[[var, 'TOTAL_ACRES']].dropna()
            if len(valid_data) > 1:
                z = np.polyfit(valid_data[var], valid_data['TOTAL_ACRES'], 1)
                p = np.poly1d(z)
                sorted_var = valid_data[var].sort_values()
                axes[i].plot(sorted_var, p(sorted_var), "r--", alpha=0.8)
                
                # Add correlation coefficient
                corr = merged[var].corr(merged['TOTAL_ACRES'])
                axes[i].text(0.05, 0.95, f'r = {corr:.3f}', transform=axes[i].transAxes,
                            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            axes[i].grid(True, alpha=0.3)
    
    # Remove empty subplots
    for i in range(n_vars, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    filepath = os.path.join(CHARTS_DIR, 'weather_fire_correlations.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Weather and PM2.5 correlations chart saved to {filepath}")
    plt.close()

def calculate_trend_statistics(annual_stats):
    """Calculate statistical trends"""
    # Linear regression for trend
    X = annual_stats['YEAR'].values.reshape(-1, 1)
    y_acres = annual_stats['TOTAL_ACRES'].values
    y_count = annual_stats['FIRE_COUNT'].values
    
    # Acres trend
    reg_acres = LinearRegression().fit(X, y_acres)
    slope_acres = reg_acres.coef_[0]
    r2_acres = reg_acres.score(X, y_acres)
    
    # Count trend
    reg_count = LinearRegression().fit(X, y_count)
    slope_count = reg_count.coef_[0]
    r2_count = reg_count.score(X, y_count)
    
    # Calculate percentage change from first to last year
    first_year = annual_stats.iloc[0]
    last_year = annual_stats.iloc[-1]
    
    pct_change_acres = ((last_year['TOTAL_ACRES'] - first_year['TOTAL_ACRES']) / first_year['TOTAL_ACRES']) * 100
    pct_change_count = ((last_year['FIRE_COUNT'] - first_year['FIRE_COUNT']) / first_year['FIRE_COUNT']) * 100
    
    return {
        'acres_slope': slope_acres,
        'acres_r2': r2_acres,
        'count_slope': slope_count,
        'count_r2': r2_count,
        'pct_change_acres': pct_change_acres,
        'pct_change_count': pct_change_count
    }

def generate_report(annual_stats, correlations, trends, size_trends):
    """Generate analysis report"""
    report = []
    report.append("=" * 60)
    report.append("LA WILDFIRE IMPACT ANALYSIS REPORT")
    report.append(f"Period: {START_YEAR} - {END_YEAR}")
    report.append("=" * 60)
    report.append("")
    
    report.append("EXECUTIVE SUMMARY")
    report.append("-" * 60)
    report.append(f"Total fires analyzed: {annual_stats['FIRE_COUNT'].sum():,.0f}")
    report.append(f"Total acres burned: {annual_stats['TOTAL_ACRES'].sum():,.0f}")
    report.append(f"Average fires per year: {annual_stats['FIRE_COUNT'].mean():.1f}")
    report.append(f"Average acres per year: {annual_stats['TOTAL_ACRES'].mean():,.0f}")
    report.append("")
    
    report.append("TREND ANALYSIS")
    report.append("-" * 60)
    report.append(f"Acres burned trend: {trends['acres_slope']:,.0f} acres/year (R² = {trends['acres_r2']:.3f})")
    report.append(f"Fire count trend: {trends['count_slope']:.1f} fires/year (R² = {trends['count_r2']:.3f})")
    report.append(f"Percentage change in acres ({START_YEAR} to {END_YEAR}): {trends['pct_change_acres']:.1f}%")
    report.append(f"Percentage change in count ({START_YEAR} to {END_YEAR}): {trends['pct_change_count']:.1f}%")
    report.append("")
    
    if correlations:
        # Separate weather and PM2.5 correlations
        weather_vars = ['TMAX', 'TMIN', 'TAVG', 'PRCP', 'AWND']
        weather_corrs = {k: v for k, v in correlations.items() if k in weather_vars}
        pm25_corr = correlations.get('PM25')
        
        if weather_corrs:
            report.append("WEATHER CORRELATIONS")
            report.append("-" * 60)
            for var, corr_data in weather_corrs.items():
                report.append(f"{var}:")
                report.append(f"  Correlation with acres: {corr_data['acres_correlation']:.3f}")
                report.append(f"  Correlation with count: {corr_data['count_correlation']:.3f}")
            report.append("")
        
        if pm25_corr:
            report.append("AIR QUALITY (PM2.5) CORRELATIONS")
            report.append("-" * 60)
            report.append("PM25:")
            report.append(f"  Correlation with acres: {pm25_corr['acres_correlation']:.3f}")
            report.append(f"  Correlation with count: {pm25_corr['count_correlation']:.3f}")
            report.append("")
    
    report.append("KEY FINDINGS")
    report.append("-" * 60)
    if trends['pct_change_acres'] > 0:
        report.append(f"⚠️  Fire severity has INCREASED by {trends['pct_change_acres']:.1f}% over the analysis period")
    else:
        report.append(f"✓ Fire severity has DECREASED by {abs(trends['pct_change_acres']):.1f}% over the analysis period")
    
    # Add PM2.5 finding if available
    if 'PM25' in correlations:
        pm25_corr = correlations['PM25']['acres_correlation']
        if abs(pm25_corr) > 0.3:
            if pm25_corr > 0:
                report.append(f"📊 PM2.5 levels show STRONG POSITIVE correlation (r={pm25_corr:.3f}) with fire acres burned")
            else:
                report.append(f"📊 PM2.5 levels show STRONG NEGATIVE correlation (r={pm25_corr:.3f}) with fire acres burned")
        else:
            report.append(f"📊 PM2.5 levels show WEAK correlation (r={pm25_corr:.3f}) with fire acres burned")
    
    report.append("")
    report.append("=" * 60)
    
    report_text = "\n".join(report)
    
    # Save report
    filepath = os.path.join(REPORTS_DIR, 'fire_trends_analysis_report.txt')
    with open(filepath, 'w') as f:
        f.write(report_text)
    
    print(report_text)
    print(f"\nReport saved to {filepath}")

def main():
    """Main analysis pipeline"""
    print("=" * 60)
    print("Fire Severity Trends Analysis")
    print("=" * 60)
    
    # Create output directories
    os.makedirs(CHARTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    # Load data
    print("\n1. Loading data...")
    fire_df = load_fire_data()
    if fire_df is None:
        return
    
    weather_df = load_weather_data()
    epa_df = load_epa_data()
    
    if epa_df is not None:
        print(f"Loaded {len(epa_df)} EPA PM2.5 records")
    else:
        print("EPA PM2.5 data not available - analysis will continue without air quality data")
    
    # Process data
    print("\n2. Processing fire data...")
    fire_df = process_fire_data(fire_df)
    
    # Analyze trends
    print("\n3. Analyzing temporal trends...")
    annual_stats = analyze_temporal_trends(fire_df)
    
    # Seasonal patterns
    print("\n4. Analyzing seasonal patterns...")
    seasonal_stats, fire_df = analyze_seasonal_patterns(fire_df)
    
    # Size distribution
    print("\n5. Analyzing fire size distribution...")
    size_trends, fire_df = analyze_fire_size_distribution(fire_df)
    
    # Weather and PM2.5 correlations
    print("\n6. Analyzing weather and PM2.5 correlations...")
    correlations, merged = correlate_with_weather(fire_df, weather_df, epa_df)
    
    # Calculate statistics
    print("\n7. Calculating trend statistics...")
    trends = calculate_trend_statistics(annual_stats)
    
    # Generate visualizations
    print("\n8. Generating visualizations...")
    plot_fire_trends(annual_stats)
    plot_fire_size_distribution(size_trends)
    plot_seasonal_patterns(seasonal_stats)
    if merged is not None:
        plot_weather_correlations(merged)
    
    # Generate report
    print("\n9. Generating report...")
    generate_report(annual_stats, correlations, trends, size_trends)
    
    print("\n" + "=" * 60)
    print("Analysis Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()


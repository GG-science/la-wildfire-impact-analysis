"""
Generate comprehensive visualizations for LA wildfire impact analysis
"""

import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def load_merged_data():
    """Load processed merged data"""
    filepath = os.path.join(PROCESSED_DATA_DIR, 'merged_data.csv')
    
    if not os.path.exists(filepath):
        print(f"Merged data file not found: {filepath}")
        return None
    
    df = pd.read_csv(filepath, parse_dates=['date'])
    return df

def plot_pm25_timeseries(df):
    """Plot PM2.5 time series with fire events"""
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Plot PM2.5
    ax.plot(df['date'], df['pm25'], alpha=0.6, linewidth=1, label='PM2.5', color='blue')
    
    # Highlight fire periods
    fire_periods = df[df['fire_acres'] > 0]
    if not fire_periods.empty:
        ax.scatter(fire_periods['date'], fire_periods['pm25'], 
                  c=fire_periods['fire_acres'], cmap='Reds', 
                  s=50, alpha=0.7, label='Fire Events', edgecolors='black', linewidth=0.5)
        cbar = plt.colorbar(ax.collections[0], ax=ax)
        cbar.set_label('Fire Acres', fontsize=12)
    
    # Add moving average
    df['pm25_ma30'] = df['pm25'].rolling(30, min_periods=1).mean()
    ax.plot(df['date'], df['pm25_ma30'], linewidth=2, label='30-day Moving Average', color='red')
    
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('PM2.5 (μg/m³)', fontsize=12)
    ax.set_title('PM2.5 Time Series with Fire Events (2000-2025)', fontsize=16, fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    filepath = os.path.join(CHARTS_DIR, 'pm25_timeseries.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"PM2.5 time series saved to {filepath}")
    plt.close()

def plot_correlation_heatmap(df):
    """Plot correlation heatmap between variables"""
    # Select numeric columns
    numeric_cols = ['pm25', 'TMAX', 'TMIN', 'TAVG', 'PRCP', 'AWND', 
                    'fire_acres', 'fire_count', 'fire_acres_7d', 'fire_acres_30d']
    available_cols = [col for col in numeric_cols if col in df.columns]
    
    corr_matrix = df[available_cols].corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Correlation Matrix: PM2.5, Weather, and Fire Variables', 
              fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    
    filepath = os.path.join(CHARTS_DIR, 'correlation_heatmap.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Correlation heatmap saved to {filepath}")
    plt.close()

def plot_seasonal_pm25_patterns(df):
    """Plot seasonal PM2.5 patterns"""
    df['month'] = df['date'].dt.month
    df['season'] = df['month'].apply(lambda x: 
        'Winter' if x in [12, 1, 2] else
        'Spring' if x in [3, 4, 5] else
        'Summer' if x in [6, 7, 8] else 'Fall'
    )
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Monthly average
    monthly_avg = df.groupby('month')['pm25'].mean()
    axes[0, 0].plot(monthly_avg.index, monthly_avg.values, marker='o', linewidth=2, markersize=8)
    axes[0, 0].set_xlabel('Month', fontsize=12)
    axes[0, 0].set_ylabel('Average PM2.5 (μg/m³)', fontsize=12)
    axes[0, 0].set_title('Average PM2.5 by Month', fontsize=14, fontweight='bold')
    axes[0, 0].set_xticks(range(1, 13))
    axes[0, 0].grid(True, alpha=0.3)
    
    # Seasonal comparison
    seasonal_avg = df.groupby('season')['pm25'].mean()
    axes[0, 1].bar(seasonal_avg.index, seasonal_avg.values, color=['lightblue', 'lightgreen', 'orange', 'brown'])
    axes[0, 1].set_xlabel('Season', fontsize=12)
    axes[0, 1].set_ylabel('Average PM2.5 (μg/m³)', fontsize=12)
    axes[0, 1].set_title('Average PM2.5 by Season', fontsize=14, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # PM2.5 distribution by season
    seasons = df['season'].unique()
    data_by_season = [df[df['season'] == s]['pm25'].dropna() for s in seasons]
    axes[1, 0].boxplot(data_by_season, labels=seasons)
    axes[1, 0].set_xlabel('Season', fontsize=12)
    axes[1, 0].set_ylabel('PM2.5 (μg/m³)', fontsize=12)
    axes[1, 0].set_title('PM2.5 Distribution by Season', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # Fire impact by season
    fire_by_season = df[df['fire_acres'] > 0].groupby('season')['pm25'].mean()
    if not fire_by_season.empty:
        axes[1, 1].bar(fire_by_season.index, fire_by_season.values, color='red', alpha=0.7)
        axes[1, 1].set_xlabel('Season', fontsize=12)
        axes[1, 1].set_ylabel('Average PM2.5 During Fires (μg/m³)', fontsize=12)
        axes[1, 1].set_title('PM2.5 During Fire Events by Season', fontsize=14, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    filepath = os.path.join(CHARTS_DIR, 'seasonal_pm25_patterns.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Seasonal patterns saved to {filepath}")
    plt.close()

def plot_fire_impact_on_pm25(df):
    """Plot impact of fires on PM2.5 levels"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Compare PM2.5 with and without fires
    no_fire = df[df['fire_acres'] == 0]['pm25'].dropna()
    with_fire = df[df['fire_acres'] > 0]['pm25'].dropna()
    
    if not with_fire.empty:
        axes[0, 0].hist([no_fire, with_fire], bins=30, alpha=0.7, 
                       label=['No Fire', 'Fire Active'], color=['blue', 'red'])
        axes[0, 0].set_xlabel('PM2.5 (μg/m³)', fontsize=12)
        axes[0, 0].set_ylabel('Frequency', fontsize=12)
        axes[0, 0].set_title('PM2.5 Distribution: Fire vs No Fire', fontsize=14, fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        
        # Box plot comparison
        axes[0, 1].boxplot([no_fire, with_fire], labels=['No Fire', 'Fire Active'])
        axes[0, 1].set_ylabel('PM2.5 (μg/m³)', fontsize=12)
        axes[0, 1].set_title('PM2.5 Comparison: Fire vs No Fire', fontsize=14, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # Scatter: Fire acres vs PM2.5
        fire_data = df[df['fire_acres'] > 0]
        axes[1, 0].scatter(fire_data['fire_acres'], fire_data['pm25'], 
                          alpha=0.5, s=30, color='red')
        axes[1, 0].set_xlabel('Fire Acres', fontsize=12)
        axes[1, 0].set_ylabel('PM2.5 (μg/m³)', fontsize=12)
        axes[1, 0].set_title('Fire Size vs PM2.5 Levels', fontsize=14, fontweight='bold')
        axes[1, 0].set_xscale('log')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Lag effect: PM2.5 after fire events
        fire_dates = df[df['fire_acres'] > 0]['date'].unique()
        lag_effects = []
        for fire_date in fire_dates[:10]:  # Sample first 10 fires
            fire_idx = df[df['date'] == fire_date].index[0]
            if fire_idx < len(df) - 7:
                lag_data = df.iloc[fire_idx:fire_idx+7]['pm25'].values
                lag_effects.append(lag_data)
        
        if lag_effects:
            lag_df = pd.DataFrame(lag_effects).T
            lag_df.columns = [f'Fire {i+1}' for i in range(len(lag_effects))]
            axes[1, 1].plot(range(7), lag_df.mean(axis=1), marker='o', linewidth=2, markersize=8)
            axes[1, 1].fill_between(range(7), lag_df.min(axis=1), lag_df.max(axis=1), alpha=0.3)
            axes[1, 1].set_xlabel('Days After Fire Start', fontsize=12)
            axes[1, 1].set_ylabel('Average PM2.5 (μg/m³)', fontsize=12)
            axes[1, 1].set_title('PM2.5 Lag Effect After Fire Events', fontsize=14, fontweight='bold')
            axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    filepath = os.path.join(CHARTS_DIR, 'fire_impact_on_pm25.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Fire impact analysis saved to {filepath}")
    plt.close()

def plot_interactive_dashboard(df):
    """Create interactive Plotly dashboard"""
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=('PM2.5 Time Series', 'Fire Acres Over Time', 
                       'Temperature vs PM2.5', 'Precipitation vs PM2.5',
                       'Fire Count Over Time', 'PM2.5 Distribution'),
        specs=[[{"secondary_y": True}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"type": "histogram"}]]
    )
    
    # PM2.5 time series
    fig.add_trace(
        go.Scatter(x=df['date'], y=df['pm25'], name='PM2.5', 
                  line=dict(color='blue', width=1)),
        row=1, col=1
    )
    
    # Fire acres (secondary y-axis)
    if 'fire_acres' in df.columns:
        fire_data = df[df['fire_acres'] > 0]
        fig.add_trace(
            go.Scatter(x=fire_data['date'], y=fire_data['fire_acres'], 
                      name='Fire Acres', mode='markers', 
                      marker=dict(color='red', size=5, opacity=0.6)),
            row=1, col=1, secondary_y=True
        )
    
    # Fire acres over time
    if 'fire_acres' in df.columns:
        daily_fire = df.groupby('date')['fire_acres'].sum().reset_index()
        fig.add_trace(
            go.Bar(x=daily_fire['date'], y=daily_fire['fire_acres'], 
                  name='Daily Fire Acres', marker_color='orange'),
            row=1, col=2
        )
    
    # Temperature vs PM2.5
    if 'TAVG' in df.columns:
        fig.add_trace(
            go.Scatter(x=df['TAVG'], y=df['pm25'], mode='markers',
                      name='Temp vs PM2.5', marker=dict(size=3, opacity=0.5)),
            row=2, col=1
        )
    
    # Precipitation vs PM2.5
    if 'PRCP' in df.columns:
        fig.add_trace(
            go.Scatter(x=df['PRCP'], y=df['pm25'], mode='markers',
                      name='Precip vs PM2.5', marker=dict(size=3, opacity=0.5, color='green')),
            row=2, col=2
        )
    
    # Fire count
    if 'fire_count' in df.columns:
        daily_count = df.groupby('date')['fire_count'].sum().reset_index()
        fig.add_trace(
            go.Bar(x=daily_count['date'], y=daily_count['fire_count'], 
                  name='Daily Fire Count', marker_color='red'),
            row=3, col=1
        )
    
    # PM2.5 distribution
    fig.add_trace(
        go.Histogram(x=df['pm25'].dropna(), name='PM2.5 Distribution', 
                    marker_color='blue', opacity=0.7),
        row=3, col=2
    )
    
    # Update layout
    fig.update_layout(
        height=1200,
        title_text="LA Wildfire Impact Analysis Dashboard",
        showlegend=True
    )
    
    # Save interactive HTML
    filepath = os.path.join(CHARTS_DIR, 'interactive_dashboard.html')
    fig.write_html(filepath)
    print(f"Interactive dashboard saved to {filepath}")

def plot_year_over_year_comparison(df):
    """Compare PM2.5 levels year over year"""
    df['year'] = df['date'].dt.year
    
    # Calculate annual statistics
    annual_stats = df.groupby('year').agg({
        'pm25': ['mean', 'max', 'std'],
        'fire_acres': 'sum'
    }).reset_index()
    annual_stats.columns = ['year', 'pm25_mean', 'pm25_max', 'pm25_std', 'total_fire_acres']
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # PM2.5 trends
    axes[0].plot(annual_stats['year'], annual_stats['pm25_mean'], 
                marker='o', linewidth=2, label='Mean PM2.5', color='blue')
    axes[0].fill_between(annual_stats['year'], 
                        annual_stats['pm25_mean'] - annual_stats['pm25_std'],
                        annual_stats['pm25_mean'] + annual_stats['pm25_std'],
                        alpha=0.3, color='blue', label='±1 Std Dev')
    axes[0].set_xlabel('Year', fontsize=12)
    axes[0].set_ylabel('PM2.5 (μg/m³)', fontsize=12)
    axes[0].set_title('Annual PM2.5 Trends', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Fire acres and PM2.5
    ax2 = axes[1]
    ax2_twin = ax2.twinx()
    
    ax2.bar(annual_stats['year'], annual_stats['total_fire_acres'], 
           alpha=0.6, color='red', label='Fire Acres')
    ax2_twin.plot(annual_stats['year'], annual_stats['pm25_mean'], 
                 marker='o', linewidth=2, color='blue', label='Mean PM2.5')
    
    ax2.set_xlabel('Year', fontsize=12)
    ax2.set_ylabel('Total Fire Acres', fontsize=12, color='red')
    ax2_twin.set_ylabel('Mean PM2.5 (μg/m³)', fontsize=12, color='blue')
    ax2.set_title('Fire Acres and PM2.5 Levels by Year', fontsize=14, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='red')
    ax2_twin.tick_params(axis='y', labelcolor='blue')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    filepath = os.path.join(CHARTS_DIR, 'year_over_year_comparison.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Year-over-year comparison saved to {filepath}")
    plt.close()

def main():
    """Main visualization pipeline"""
    print("=" * 60)
    print("Generating Visualizations")
    print("=" * 60)
    
    # Create output directory
    os.makedirs(CHARTS_DIR, exist_ok=True)
    
    # Load data
    print("\n1. Loading merged data...")
    df = load_merged_data()
    if df is None:
        print("Please run process_data.py first to create merged dataset")
        return
    
    print(f"Loaded {len(df)} records")
    
    # Generate visualizations
    print("\n2. Generating PM2.5 time series...")
    plot_pm25_timeseries(df)
    
    print("\n3. Generating correlation heatmap...")
    plot_correlation_heatmap(df)
    
    print("\n4. Generating seasonal patterns...")
    plot_seasonal_pm25_patterns(df)
    
    print("\n5. Analyzing fire impact on PM2.5...")
    plot_fire_impact_on_pm25(df)
    
    print("\n6. Creating year-over-year comparison...")
    plot_year_over_year_comparison(df)
    
    print("\n7. Creating interactive dashboard...")
    plot_interactive_dashboard(df)
    
    print("\n" + "=" * 60)
    print("All visualizations generated!")
    print("=" * 60)

if __name__ == "__main__":
    main()


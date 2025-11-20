"""
Train PM2.5 time series prediction model with feature importance analysis
"""

import pandas as pd
import numpy as np
import os
import sys
import pickle
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

def load_processed_data():
    """Load processed merged data"""
    filepath = os.path.join(PROCESSED_DATA_DIR, 'merged_data.csv')
    
    if not os.path.exists(filepath):
        print(f"Processed data file not found: {filepath}")
        print("Please run process_data.py first")
        return None
    
    df = pd.read_csv(filepath, parse_dates=['date'])
    print(f"Loaded {len(df)} records")
    return df

def prepare_features(df):
    """Prepare features for modeling"""
    # Select feature columns
    feature_cols = [
        # Weather features
        'TMAX', 'TMIN', 'TAVG', 'PRCP', 'AWND',
        # Fire features
        'fire_acres', 'fire_count', 'fire_acres_7d', 'fire_acres_30d',
        # Lag features
        'pm25_lag1', 'pm25_lag7', 'pm25_lag30',
        # Seasonal features
        'sin_day', 'cos_day', 'sin_month', 'cos_month',
        # Time features
        'year', 'month', 'day_of_year'
    ]
    
    # Filter to available columns
    available_cols = [col for col in feature_cols if col in df.columns]
    
    # Create feature matrix
    X = df[available_cols].copy()
    y = df['pm25'].copy()
    
    # Remove rows with missing target
    mask = ~y.isna()
    X = X[mask]
    y = y[mask]
    
    # Fill missing values in features
    X = X.fillna(X.median())
    
    return X, y, available_cols

def train_models(X, y, test_size=0.2):
    """Train multiple models and select best"""
    # Use time series split to maintain temporal order
    split_idx = int(len(X) * (1 - test_size))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    models = {
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'LightGBM': lgb.LGBMRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1)
    }
    
    results = {}
    
    print("Training models...")
    for name, model in models.items():
        print(f"  Training {name}...")
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        # Metrics
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        test_mae = mean_absolute_error(y_test, y_pred_test)
        test_r2 = r2_score(y_test, y_pred_test)
        
        results[name] = {
            'model': model,
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'test_mae': test_mae,
            'test_r2': test_r2,
            'y_pred_test': y_pred_test
        }
        
        print(f"    Test RMSE: {test_rmse:.2f}, Test MAE: {test_mae:.2f}, Test R²: {test_r2:.3f}")
    
    # Select best model (lowest test RMSE)
    best_model_name = min(results.keys(), key=lambda k: results[k]['test_rmse'])
    print(f"\nBest model: {best_model_name}")
    
    return results, best_model_name, X_test, y_test

def analyze_feature_importance(model, feature_names, model_name):
    """Analyze and visualize feature importance"""
    # Get feature importance
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'get_feature_importance'):
        importances = model.get_feature_importance()
    else:
        print("Model does not support feature importance")
        return None
    
    # Create importance dataframe
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    # Plot feature importance
    plt.figure(figsize=(12, 8))
    sns.barplot(data=importance_df.head(20), x='importance', y='feature')
    plt.title(f'Feature Importance - {model_name}', fontsize=16)
    plt.xlabel('Importance', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.tight_layout()
    
    filepath = os.path.join(CHARTS_DIR, f'feature_importance_{model_name.lower().replace(" ", "_")}.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Feature importance plot saved to {filepath}")
    plt.close()
    
    return importance_df

def shap_analysis(model, X_sample, feature_names, model_name):
    """Perform SHAP analysis for model interpretability"""
    try:
        # Sample data for SHAP (use subset for speed)
        if len(X_sample) > 1000:
            X_sample = X_sample.sample(1000, random_state=42)
        
        # Create SHAP explainer
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        
        # Summary plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
        plt.title(f'SHAP Summary Plot - {model_name}', fontsize=16)
        plt.tight_layout()
        
        filepath = os.path.join(CHARTS_DIR, f'shap_summary_{model_name.lower().replace(" ", "_")}.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"SHAP summary plot saved to {filepath}")
        plt.close()
        
        # Bar plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_sample, plot_type="bar", feature_names=feature_names, show=False)
        plt.title(f'SHAP Feature Importance - {model_name}', fontsize=16)
        plt.tight_layout()
        
        filepath = os.path.join(CHARTS_DIR, f'shap_bar_{model_name.lower().replace(" ", "_")}.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"SHAP bar plot saved to {filepath}")
        plt.close()
        
    except Exception as e:
        print(f"Error in SHAP analysis: {e}")

def forecast_pm25(model, df, feature_names, n_days=30):
    """Generate PM2.5 forecast for next n days"""
    # Get last available data point
    last_date = df['date'].max()
    last_idx = df.index[df['date'] == last_date].max()
    
    # Create forecast dates
    forecast_dates = pd.date_range(start=last_date + timedelta(days=1), periods=n_days, freq='D')
    
    # Initialize forecast dataframe
    forecast_df = pd.DataFrame({'date': forecast_dates})
    forecast_df['year'] = forecast_df['date'].dt.year
    forecast_df['month'] = forecast_df['date'].dt.month
    forecast_df['day_of_year'] = forecast_df['date'].dt.dayofyear
    forecast_df['sin_day'] = np.sin(2 * np.pi * forecast_df['day_of_year'] / 365.25)
    forecast_df['cos_day'] = np.cos(2 * np.pi * forecast_df['day_of_year'] / 365.25)
    forecast_df['sin_month'] = np.sin(2 * np.pi * forecast_df['month'] / 12)
    forecast_df['cos_month'] = np.cos(2 * np.pi * forecast_df['month'] / 12)
    
    # Use average values for weather and fire features (or could use forecasts)
    for col in feature_names:
        if col not in forecast_df.columns:
            if col in df.columns:
                # Use recent average
                forecast_df[col] = df[col].tail(30).mean()
            else:
                forecast_df[col] = 0
    
    # Prepare features in correct order
    X_forecast = forecast_df[feature_names].fillna(0)
    
    # Generate forecast
    forecast_df['pm25_forecast'] = model.predict(X_forecast)
    
    return forecast_df[['date', 'pm25_forecast']]

def plot_predictions(y_test, y_pred, model_name):
    """Plot predictions vs actual"""
    plt.figure(figsize=(12, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual PM2.5', fontsize=12)
    plt.ylabel('Predicted PM2.5', fontsize=12)
    plt.title(f'Predictions vs Actual - {model_name}', fontsize=16)
    plt.tight_layout()
    
    filepath = os.path.join(CHARTS_DIR, f'predictions_{model_name.lower().replace(" ", "_")}.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Predictions plot saved to {filepath}")
    plt.close()

def save_model(model, model_name):
    """Save trained model"""
    filepath = os.path.join(MODELS_DIR, f'pm25_model_{model_name.lower().replace(" ", "_")}.pkl')
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {filepath}")

def main():
    """Main training pipeline"""
    print("=" * 60)
    print("PM2.5 Time Series Prediction Model Training")
    print("=" * 60)
    
    # Create output directories
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(CHARTS_DIR, exist_ok=True)
    
    # Load data
    print("\n1. Loading processed data...")
    df = load_processed_data()
    if df is None:
        return
    
    # Prepare features
    print("\n2. Preparing features...")
    X, y, feature_names = prepare_features(df)
    print(f"   Features: {', '.join(feature_names)}")
    print(f"   Samples: {len(X)}")
    
    # Train models
    print("\n3. Training models...")
    results, best_model_name, X_test, y_test = train_models(X, y)
    
    # Get best model
    best_model = results[best_model_name]['model']
    
    # Feature importance
    print("\n4. Analyzing feature importance...")
    importance_df = analyze_feature_importance(best_model, feature_names, best_model_name)
    if importance_df is not None:
        print("\nTop 10 Most Important Features:")
        print(importance_df.head(10).to_string(index=False))
    
    # SHAP analysis
    print("\n5. Performing SHAP analysis...")
    shap_analysis(best_model, X_test, feature_names, best_model_name)
    
    # Plot predictions
    print("\n6. Generating prediction plots...")
    plot_predictions(y_test, results[best_model_name]['y_pred_test'], best_model_name)
    
    # Generate forecast
    print("\n7. Generating 30-day forecast...")
    forecast = forecast_pm25(best_model, df, feature_names, n_days=30)
    forecast_path = os.path.join(OUTPUTS_DIR, 'pm25_forecast.csv')
    forecast.to_csv(forecast_path, index=False)
    print(f"Forecast saved to {forecast_path}")
    print("\nForecast Preview:")
    print(forecast.head(10).to_string(index=False))
    
    # Save model
    print("\n8. Saving model...")
    save_model(best_model, best_model_name)
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()


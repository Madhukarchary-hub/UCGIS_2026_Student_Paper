"""
Spatiotemporal Forecasting for Mosquito Surveillance
======================================================
Feature Engineering Pipeline

This script processes mosquito trap count data and weather data to create
features for predictive modeling, following the methodology outlined in:

"Spatiotemporal Forecasting for Proactive Vector Control: Integrating
Weather-Lagged Prediction Models with Spatial Optimization to Enhance
Mosquito Surveillance Networks"

Author: [Your Name]
Date: February 2026
Location: Corpus Christi, Texas

Key Features Created:
- Lagged weather variables (7, 10, 14, 21, 28 days)
- Rolling aggregates (7, 14, 21 day windows)
- Cumulative precipitation features
- Degree-day calculations
- Trap-specific historical features
- Weather-biology interaction features
- Cyclical temporal encodings
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# CONFIGURATION
# ==============================================================================

# File paths
INPUT_FILE = '/mnt/user-data/uploads/Vector_Control_Merged_Updated.xlsx'
OUTPUT_DIR = '/home/claude/'

# Lag periods based on mosquito developmental cycle (8-14 days typical)
LAG_PERIODS = [7, 10, 14, 21, 28]

# Rolling window sizes for aggregation
ROLLING_WINDOWS = [7, 14, 21]

# Weather variables to process
WEATHER_VARS = ['temp_mean', 'temp_max', 'temp_min', 'precipitation', 
                'humidity', 'wind_speed', 'dew_point']

# Mosquito development base temperature (Celsius)
BASE_TEMP_CELSIUS = 10

# Trap coordinates (Corpus Christi, TX)
TRAP_COORDINATES = {
    '13421 Leopard St': (27.8094, -97.4975),
    '3818 Surfside Blvd': (27.6442, -97.2853),
    '2120 Rand Morgan': (27.8217, -97.4850),
    '1702 Horne Rd': (27.7989, -97.4128),
    '6300 Ocean Dr': (27.7139, -97.3392),
    '4645 Kostoryz': (27.7456, -97.3981),
    '402 Hanger Ln': (27.7628, -97.4992),
    '4917 Holly': (27.7364, -97.4189),
    '2626 Holly': (27.7506, -97.4189),
    '5325 Greely': (27.7344, -97.4103),
    '337 Yorktown': (27.7572, -97.4481),
    '14202 Commodores': (27.6483, -97.3264),
    '8545 S. Staples': (27.6947, -97.3928),
    '6869 Yorktown Blvd': (27.7239, -97.3847),
    '7335 Everhart': (27.7119, -97.3761)
}


# ==============================================================================
# STEP 1: LOAD AND CLEAN TRAP DATA
# ==============================================================================

def load_trap_data(filepath):
    """Load trap count data and clean operational status codes."""
    print("=" * 60)
    print("STEP 1: LOADING AND CLEANING TRAP DATA")
    print("=" * 60)
    
    df = pd.read_excel(filepath, sheet_name='Trap Counts')
    
    # Identify trap columns (exclude metadata)
    trap_cols = [c for c in df.columns 
                 if c not in ['Season', 'Date', 'Daily Trap Total']]
    
    # Store operational status codes before numeric conversion
    operational_status = {}
    for col in trap_cols:
        non_numeric = df[col][
            pd.to_numeric(df[col], errors='coerce').isna() & df[col].notna()
        ]
        if len(non_numeric) > 0:
            for idx, val in non_numeric.items():
                if idx not in operational_status:
                    operational_status[idx] = {}
                operational_status[idx][col] = val
    
    # Convert dates and numeric columns
    df['Date'] = pd.to_datetime(df['Date'])
    for col in trap_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    print(f"Loaded {len(df)} collection days with {len(trap_cols)} traps")
    print(f"Date range: {df['Date'].min():%Y-%m-%d} to {df['Date'].max():%Y-%m-%d}")
    print(f"Operational issues found on {len(operational_status)} days")
    
    return df, trap_cols, operational_status


# ==============================================================================
# STEP 2: RESHAPE TO LONG FORMAT
# ==============================================================================

def reshape_to_long(df, trap_cols, operational_status):
    """Convert wide format (traps as columns) to long format."""
    print("\n" + "=" * 60)
    print("STEP 2: RESHAPING DATA TO LONG FORMAT")
    print("=" * 60)
    
    df_long = df.melt(
        id_vars=['Season', 'Date'],
        value_vars=trap_cols,
        var_name='Trap',
        value_name='Count'
    )
    
    # Add operational status flags
    def get_status(row):
        date_idx = df[df['Date'] == row['Date']].index
        if len(date_idx) > 0:
            idx = date_idx[0]
            if idx in operational_status and row['Trap'] in operational_status[idx]:
                return operational_status[idx][row['Trap']]
        return np.nan
    
    df_long['OperationalStatus'] = df_long.apply(get_status, axis=1)
    df_long['IsMissing'] = df_long['Count'].isna()
    df_long['IsOperational'] = df_long['OperationalStatus'].notna()
    
    print(f"Long format shape: {df_long.shape}")
    print(f"Valid counts: {df_long['Count'].notna().sum()}")
    print(f"Missing due to operational issues: {df_long['IsOperational'].sum()}")
    
    return df_long


# ==============================================================================
# STEP 3: ADD SPATIAL FEATURES
# ==============================================================================

def add_spatial_features(df, trap_coords):
    """Add trap coordinates for spatial analysis."""
    print("\n" + "=" * 60)
    print("STEP 3: ADDING SPATIAL FEATURES")
    print("=" * 60)
    
    df['Latitude'] = df['Trap'].map(lambda x: trap_coords.get(x, (None, None))[0])
    df['Longitude'] = df['Trap'].map(lambda x: trap_coords.get(x, (None, None))[1])
    
    print(f"Added coordinates for {df['Latitude'].notna().sum()} observations")
    
    return df


# ==============================================================================
# STEP 4: ADD TEMPORAL FEATURES
# ==============================================================================

def add_temporal_features(df):
    """Add temporal features including cyclical encodings."""
    print("\n" + "=" * 60)
    print("STEP 4: ADDING TEMPORAL FEATURES")
    print("=" * 60)
    
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Week'] = df['Date'].dt.isocalendar().week.astype(int)
    df['DayOfYear'] = df['Date'].dt.dayofyear
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    
    # Cyclical encoding for seasonal patterns
    df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
    df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)
    df['DayOfYear_sin'] = np.sin(2 * np.pi * df['DayOfYear'] / 365)
    df['DayOfYear_cos'] = np.cos(2 * np.pi * df['DayOfYear'] / 365)
    
    print("Added: Year, Month, Week, DayOfYear, DayOfWeek")
    print("Added: Month_sin/cos, DayOfYear_sin/cos (cyclical encodings)")
    
    return df


# ==============================================================================
# STEP 5: FETCH/GENERATE WEATHER DATA
# ==============================================================================

def fetch_weather_data(date_range, api_source='open-meteo'):
    """
    Fetch weather data from Open-Meteo API.
    
    In production, replace this with actual API calls:
    
    import openmeteo_requests
    import requests_cache
    from retry_requests import retry
    
    cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)
    
    params = {
        "latitude": 27.7506,  # Corpus Christi
        "longitude": -97.4018,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ["temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
                  "precipitation_sum", "relative_humidity_2m_mean", 
                  "wind_speed_10m_max", "dew_point_2m_mean"]
    }
    """
    print("\n" + "=" * 60)
    print("STEP 5: GENERATING WEATHER DATA")
    print("=" * 60)
    print("NOTE: Using synthetic data. Replace with Open-Meteo API in production.")
    
    n = len(date_range)
    day_of_year = np.array([d.timetuple().tm_yday for d in date_range])
    
    np.random.seed(42)  # For reproducibility
    
    # Temperature patterns (Corpus Christi subtropical climate)
    temp_mean_annual = 28 + 10 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
    temp_mean = temp_mean_annual + np.random.normal(0, 3, n)
    temp_max = temp_mean + np.random.uniform(5, 10, n)
    temp_min = temp_mean - np.random.uniform(5, 10, n)
    
    # Precipitation patterns (bimodal: spring and fall)
    precip_base = 3 + 2 * np.sin(2 * np.pi * (day_of_year - 120) / 365)
    precip_base += 1.5 * np.sin(2 * np.pi * (day_of_year - 260) / 365)
    rain_chance = np.random.random(n)
    precipitation = np.where(rain_chance < 0.25, 
                            np.random.exponential(precip_base + 2), 0)
    precipitation = np.clip(precipitation, 0, 80)
    
    # Humidity (coastal influence)
    humidity = 65 + 15 * np.sin(2 * np.pi * (day_of_year - 180) / 365)
    humidity += np.random.normal(0, 8, n)
    humidity = np.clip(humidity, 40, 98)
    
    # Wind speed (Gulf breeze)
    wind_speed = 15 + 5 * np.random.random(n) + np.random.normal(0, 3, n)
    wind_speed = np.clip(wind_speed, 3, 45)
    
    # Dew point
    dew_point = temp_mean - ((100 - humidity) / 5)
    
    weather_df = pd.DataFrame({
        'Date': date_range,
        'temp_mean': np.round(temp_mean, 1),
        'temp_max': np.round(temp_max, 1),
        'temp_min': np.round(temp_min, 1),
        'precipitation': np.round(precipitation, 1),
        'humidity': np.round(humidity, 1),
        'wind_speed': np.round(wind_speed, 1),
        'dew_point': np.round(dew_point, 1)
    })
    
    print(f"Weather data shape: {weather_df.shape}")
    
    return weather_df


# ==============================================================================
# STEP 6: CREATE LAGGED WEATHER FEATURES
# ==============================================================================

def create_weather_lag_features(weather_df, weather_vars, lag_periods, 
                                 rolling_windows, base_temp):
    """
    Create lagged and aggregated weather features.
    
    Based on literature:
    - 7-14 day lags capture mosquito egg-to-adult development cycle
    - Cumulative precipitation better predicts breeding habitat availability
    - Degree-days capture temperature-dependent development rates
    """
    print("\n" + "=" * 60)
    print("STEP 6: CREATING LAGGED WEATHER FEATURES")
    print("=" * 60)
    
    df = weather_df.sort_values('Date').reset_index(drop=True)
    
    # 1. Single-day lag features
    print("Creating single-day lag features...")
    for var in weather_vars:
        for lag in lag_periods:
            df[f'{var}_lag{lag}'] = df[var].shift(lag)
    
    # 2. Rolling mean features
    print("Creating rolling mean features...")
    for var in ['temp_mean', 'humidity', 'wind_speed']:
        for window in rolling_windows:
            df[f'{var}_roll{window}'] = df[var].rolling(window=window).mean()
    
    # 3. Cumulative precipitation
    print("Creating cumulative precipitation features...")
    for window in rolling_windows:
        df[f'precip_cum{window}'] = df['precipitation'].rolling(window=window).sum()
    
    # 4. Lagged rolling features (key predictors!)
    print("Creating lagged rolling features...")
    for var in ['temp_mean', 'humidity']:
        for window in [7, 14]:
            for lag in [7, 14]:
                col_name = f'{var}_roll{window}_lag{lag}'
                df[col_name] = df[var].rolling(window=window).mean().shift(lag)
    
    # 5. Lagged cumulative precipitation
    for window in [7, 14]:
        for lag in [7, 14]:
            col_name = f'precip_cum{window}_lag{lag}'
            df[col_name] = df['precipitation'].rolling(window=window).sum().shift(lag)
    
    # 6. Degree-day calculations
    print("Creating degree-day features...")
    df['degree_days'] = np.maximum(df['temp_mean'] - base_temp, 0)
    for window in rolling_windows:
        df[f'degree_days_cum{window}'] = df['degree_days'].rolling(window=window).sum()
        for lag in [7, 14]:
            col_name = f'degree_days_cum{window}_lag{lag}'
            df[col_name] = df['degree_days'].rolling(window=window).sum().shift(lag)
    
    # 7. Temperature range (daily variability)
    df['temp_range'] = df['temp_max'] - df['temp_min']
    for window in [7, 14]:
        df[f'temp_range_roll{window}'] = df['temp_range'].rolling(window=window).mean()
    
    print(f"Total weather features: {len(df.columns)}")
    
    return df


# ==============================================================================
# STEP 7: MERGE AND CREATE INTERACTION FEATURES
# ==============================================================================

def merge_and_create_interactions(trap_df, weather_df):
    """Merge datasets and create biologically-relevant interaction features."""
    print("\n" + "=" * 60)
    print("STEP 7: MERGING AND CREATING INTERACTION FEATURES")
    print("=" * 60)
    
    # Merge on Date
    df = pd.merge(trap_df, weather_df, on='Date', how='left')
    print(f"Merged shape: {df.shape}")
    
    # Sort for lag calculations
    df = df.sort_values(['Trap', 'Date']).reset_index(drop=True)
    
    # Trap historical features
    print("Creating trap historical features...")
    df['prev_count'] = df.groupby('Trap')['Count'].shift(1)
    
    for window in [3, 5]:
        col_name = f'trap_count_roll{window}'
        df[col_name] = df.groupby('Trap')['Count'].transform(
            lambda x: x.shift(1).rolling(window=window, min_periods=1).mean()
        )
    
    df['trap_avg_count'] = df.groupby('Trap')['Count'].transform('mean')
    df['days_since_prev'] = df.groupby('Trap')['Date'].diff().dt.days
    
    # Interaction features
    print("Creating interaction features...")
    
    # Temperature-humidity interaction (affects mosquito survival)
    df['temp_humidity_interact'] = (
        df['temp_mean_lag7'] * df['humidity_lag7'] / 100
    )
    
    # Precipitation-temperature interaction (breeding conditions)
    df['precip_temp_interact'] = (
        df['precip_cum14_lag7'] * df['temp_mean_lag7'] / 100
    )
    
    # Optimal temperature indicator (20-30°C optimal for most species)
    df['temp_optimal_lag7'] = (
        (df['temp_mean_lag7'] >= 20) & (df['temp_mean_lag7'] <= 30)
    ).astype(int)
    
    df['temp_optimal_lag14'] = (
        (df['temp_mean_lag14'] >= 20) & (df['temp_mean_lag14'] <= 30)
    ).astype(int)
    
    # Optimal precipitation indicator (8-40mm range)
    df['precip_optimal_lag7'] = (
        (df['precip_cum7_lag7'] >= 8) & (df['precip_cum7_lag7'] <= 40)
    ).astype(int)
    
    return df


# ==============================================================================
# STEP 8: FINALIZE MODELING DATASET
# ==============================================================================

def finalize_dataset(df):
    """Create final modeling-ready dataset with quality flags."""
    print("\n" + "=" * 60)
    print("STEP 8: FINALIZING MODELING DATASET")
    print("=" * 60)
    
    # Flag valid rows for modeling
    df['valid_for_modeling'] = (
        df['Count'].notna() & 
        df['temp_mean_lag7'].notna() & 
        df['precip_cum14_lag7'].notna()
    )
    
    valid_count = df['valid_for_modeling'].sum()
    total_count = len(df)
    print(f"Valid rows for modeling: {valid_count} / {total_count} ({valid_count/total_count*100:.1f}%)")
    
    # Summary statistics
    df_valid = df[df['valid_for_modeling']]
    print(f"\nTarget variable (Count) statistics:")
    print(f"  Mean: {df_valid['Count'].mean():.2f}")
    print(f"  Median: {df_valid['Count'].median():.0f}")
    print(f"  Std: {df_valid['Count'].std():.2f}")
    print(f"  Max: {df_valid['Count'].max():.0f}")
    print(f"  Zero counts: {(df_valid['Count'] == 0).sum()} ({(df_valid['Count'] == 0).mean()*100:.1f}%)")
    
    return df


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

def main():
    """Execute the complete feature engineering pipeline."""
    print("\n" + "=" * 70)
    print("MOSQUITO SURVEILLANCE FEATURE ENGINEERING PIPELINE")
    print("=" * 70)
    
    # Load and clean trap data
    df, trap_cols, operational_status = load_trap_data(INPUT_FILE)
    
    # Reshape to long format
    df_long = reshape_to_long(df, trap_cols, operational_status)
    
    # Add spatial features
    df_long = add_spatial_features(df_long, TRAP_COORDINATES)
    
    # Add temporal features
    df_long = add_temporal_features(df_long)
    
    # Get date range for weather data (extend for lag calculations)
    min_date = df_long['Date'].min() - timedelta(days=35)
    max_date = df_long['Date'].max()
    date_range = pd.date_range(start=min_date, end=max_date, freq='D')
    
    # Fetch/generate weather data
    weather_df = fetch_weather_data(date_range)
    
    # Create weather lag features
    weather_df = create_weather_lag_features(
        weather_df, WEATHER_VARS, LAG_PERIODS, ROLLING_WINDOWS, BASE_TEMP_CELSIUS
    )
    
    # Merge and create interaction features
    df_merged = merge_and_create_interactions(df_long, weather_df)
    
    # Finalize dataset
    df_final = finalize_dataset(df_merged)
    
    # Save outputs
    print("\n" + "=" * 60)
    print("SAVING OUTPUT FILES")
    print("=" * 60)
    
    df_final.to_csv(f'{OUTPUT_DIR}mosquito_modeling_data.csv', index=False)
    print(f"Saved: mosquito_modeling_data.csv")
    
    df_modeling = df_final[df_final['valid_for_modeling']].copy()
    df_modeling.to_csv(f'{OUTPUT_DIR}mosquito_modeling_ready.csv', index=False)
    print(f"Saved: mosquito_modeling_ready.csv")
    
    # Print feature summary
    print("\n" + "=" * 60)
    print("FEATURE SUMMARY")
    print("=" * 60)
    
    feature_groups = {
        'Temporal': ['Year', 'Month', 'Week', 'DayOfYear', 'DayOfWeek',
                     'Month_sin', 'Month_cos', 'DayOfYear_sin', 'DayOfYear_cos'],
        'Spatial': ['Latitude', 'Longitude'],
        'Trap Historical': ['prev_count', 'trap_count_roll3', 'trap_count_roll5',
                           'trap_avg_count', 'days_since_prev'],
        'Weather Lag': [c for c in df_final.columns if 'lag' in c],
        'Interaction': ['temp_humidity_interact', 'precip_temp_interact',
                       'temp_optimal_lag7', 'temp_optimal_lag14', 'precip_optimal_lag7']
    }
    
    for group, features in feature_groups.items():
        available = [f for f in features if f in df_final.columns]
        print(f"  {group}: {len(available)} features")
    
    print(f"\nTotal columns: {len(df_final.columns)}")
    print(f"Total features for modeling: ~{len([c for c in df_final.columns if c not in ['Date', 'Trap', 'Count', 'Season', 'OperationalStatus', 'IsMissing', 'IsOperational', 'valid_for_modeling']])}")
    
    return df_final


if __name__ == "__main__":
    df = main()
    print("\n✓ Feature engineering complete!")

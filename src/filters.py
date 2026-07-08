import numpy as np
import pandas as pd
from pykalman import KalmanFilter

def apply_kalman_filter(series: pd.Series) -> pd.Series:
    """
    Applies a basic Kalman filter to a price series to reduce market noise.
    Uses a simple random walk model.
    """
    if series.empty:
        return series
        
    # Handle NaN values by forward filling them
    series = series.ffill().bfill()
    
    # A simple 1D random walk: state(t) = state(t-1) + noise
    kf = KalmanFilter(
        transition_matrices=[1],
        observation_matrices=[1],
        initial_state_mean=series.iloc[0],
        initial_state_covariance=1,
        observation_covariance=1, # Increased observation noise assumption
        transition_covariance=0.01 # Smooth transition
    )
    
    # Filter the data
    state_means, _ = kf.filter(series.values)
    
    return pd.Series(state_means.flatten(), index=series.index)

def filter_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies Kalman filters to OHLC columns.
    Returns a dataframe with added kalman-filtered columns.
    """
    df_filtered = df.copy()
    
    cols_to_filter = ["open", "high", "low", "close"]
    
    for col in cols_to_filter:
        actual_col = col if col in df_filtered.columns else col.capitalize()
        if actual_col in df_filtered.columns:
            try:
                filtered_series = apply_kalman_filter(df_filtered[actual_col])
                df_filtered[f"{col}_kalman"] = filtered_series
            except Exception as e:
                print(f"Failed to apply Kalman filter on {actual_col}: {e}")
                df_filtered[f"{col}_kalman"] = df_filtered[actual_col]
                
    return df_filtered

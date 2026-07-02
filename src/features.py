"""
Stationary feature engineering for XAUUSD / GC=F.

All features in FEATURE_COLS are scale-invariant so a StandardScaler trained
on older (lower price) data remains valid as gold price drifts over years.
Includes: price transforms, momentum, trend, volatility, volume, session,
candle patterns, order blocks, fair value gaps, and key price levels.
"""

import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import MACD, EMAIndicator, ADXIndicator
from ta.volatility import AverageTrueRange, BollingerBands
from ta.volume import OnBalanceVolumeIndicator

import sys, os
sys.path.append(os.path.dirname(__file__))
from orderflow import add_orderflow, ORDERFLOW_COLS


def _fast_rolling_mean_std(values, window):
    n = len(values)
    means = np.empty(n)
    stds = np.empty(n)
    means[:window-1] = np.nan
    stds[:window-1] = np.nan
    for i in range(window - 1, n):
        s = 0.0
        for k in range(i - window + 1, i + 1):
            s += values[k]
        m = s / window
        v = 0.0
        for k in range(i - window + 1, i + 1):
            d = values[k] - m
            v += d * d
        means[i] = m
        stds[i] = np.sqrt(v / window)
    return means, stds

FEATURE_COLS = [
    # Returns
    "returns",
    "log_returns",
    # Candle geometry (% of price)
    "hl_range_pct",
    "body_pct",
    "upper_wick_pct",
    "lower_wick_pct",
    # Momentum
    "rsi",
    "macd_pct",
    "macd_signal_pct",
    "macd_diff_pct",
    "stoch_k",
    "stoch_d",
    # Trend (EMA distances as % of price)
    "ema9_dist",
    "ema21_dist",
    "ema50_dist",
    "ema9_21_dist",
    "ema21_50_dist",
    # ADX
    "adx",
    "adx_pos",
    "adx_neg",
    # Volatility
    "atr_pct",
    "bb_width",
    "bb_pos",
    # Volume
    "obv_zscore",
    "volume_zscore",
    # Session
    "hour_sin",
    "hour_cos",
    # Candle patterns
    "pattern_doji",
    "pattern_bull_engulfing",
    "pattern_bear_engulfing",
    # VWAP + session levels
    "vwap_dist_pct",
    "dist_prev_hi",
    "dist_prev_lo",
    # Order flow
    *ORDERFLOW_COLS,
]


def add_features(df):
    df = df.copy()
    
    close = df["close"].values
    open_arr = df["open"].values
    high = df["high"].values
    low = df["low"].values
    volume = df["volume"].values
    
    hl_range = high - low
    body_size = np.abs(close - open_arr)
    upper_wick = high - np.maximum(open_arr, close)
    lower_wick = np.minimum(open_arr, close) - low
    
    df["hl_range_pct"] = hl_range / close
    df["body_pct"] = body_size / close
    df["upper_wick_pct"] = upper_wick / close
    df["lower_wick_pct"] = lower_wick / close
    
    n = len(df)
    returns_arr = np.empty(n)
    log_returns_arr = np.empty(n)
    returns_arr[0] = np.nan
    log_returns_arr[0] = np.nan
    for i in range(1, n):
        returns_arr[i] = (close[i] - close[i-1]) / close[i-1]
        log_returns_arr[i] = np.log(close[i] / close[i-1])
    df["returns"] = returns_arr
    df["log_returns"] = log_returns_arr
    
    df["rsi"] = RSIIndicator(close=df["close"], window=14).rsi()
    
    macd = MACD(close=df["close"])
    df["macd_pct"] = macd.macd() / close
    df["macd_signal_pct"] = macd.macd_signal() / close
    df["macd_diff_pct"] = macd.macd_diff() / close
    
    stoch = StochasticOscillator(
        high=df["high"], low=df["low"], close=df["close"],
        window=14, smooth_window=3,
    )
    df["stoch_k"] = stoch.stoch()
    df["stoch_d"] = stoch.stoch_signal()
    
    ema_9 = EMAIndicator(close=df["close"], window=9).ema_indicator()
    ema_21 = EMAIndicator(close=df["close"], window=21).ema_indicator()
    ema_50 = EMAIndicator(close=df["close"], window=50).ema_indicator()
    df["ema9_dist"] = (close - ema_9.values) / close
    df["ema21_dist"] = (close - ema_21.values) / close
    df["ema50_dist"] = (close - ema_50.values) / close
    df["ema9_21_dist"] = (ema_9.values - ema_21.values) / close
    df["ema21_50_dist"] = (ema_21.values - ema_50.values) / close
    
    adx = ADXIndicator(high=df["high"], low=df["low"], close=df["close"], window=14)
    df["adx"] = adx.adx()
    df["adx_pos"] = adx.adx_pos()
    df["adx_neg"] = adx.adx_neg()
    
    df["atr"] = AverageTrueRange(
        high=df["high"], low=df["low"], close=df["close"], window=14
    ).average_true_range()
    df["atr_pct"] = df["atr"] / close
    
    bb = BollingerBands(close=df["close"], window=20, window_dev=2)
    bb_high = bb.bollinger_hband()
    bb_low = bb.bollinger_lband()
    df["bb_width"] = (bb_high.values - bb_low.values) / close
    df["bb_pos"] = (close - bb_low.values) / (bb_high.values - bb_low.values)
    
    obv = OnBalanceVolumeIndicator(
        close=df["close"], volume=df["volume"]
    ).on_balance_volume()
    obv_vals = obv.values
    obv_mean, obv_std = _fast_rolling_mean_std(obv_vals, 20)
    df["obv_zscore"] = np.where(obv_std == 0, 0, (obv_vals - obv_mean) / obv_std)
    
    vol_mean, vol_std = _fast_rolling_mean_std(volume, 20)
    df["volume_zscore"] = np.where(vol_std == 0, 0, (volume - vol_mean) / vol_std)
    
    typical = (high + low + close) / 3
    rolling_vol_sum = np.empty(len(df))
    rolling_tvol = np.empty(len(df))
    rolling_vol_sum[:19] = np.nan
    rolling_tvol[:19] = np.nan
    for i in range(19, len(df)):
        vs = 0.0
        ts = 0.0
        for k in range(i - 19, i + 1):
            vs += volume[k]
            ts += typical[k] * volume[k]
        rolling_vol_sum[i] = vs
        rolling_tvol[i] = ts
    vwap = rolling_tvol / np.where(rolling_vol_sum == 0, 1, rolling_vol_sum)
    df["vwap_dist_pct"] = (close - vwap) / close
    
    df["prev_day_high"] = df["high"].shift(1).rolling(24).max()
    df["prev_day_low"] = df["low"].shift(1).rolling(24).min()
    df["dist_prev_hi"] = (df["prev_day_high"].values - close) / close
    df["dist_prev_lo"] = (close - df["prev_day_low"].values) / close
    
    ts = pd.to_datetime(df["time"], utc=True, errors="coerce")
    hour = ts.dt.hour.astype(float).values
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    
    df["pattern_doji"] = (body_size <= (hl_range * 0.1)).astype(int)
    bull_eng = np.zeros(len(df), dtype=float)
    bear_eng = np.zeros(len(df), dtype=float)
    for i in range(1, len(df) - 1):
        if (close[i] > open_arr[i] and 
            open_arr[i-1] > close[i-1] and
            close[i] >= open_arr[i-1] and
            open_arr[i] <= close[i-1]):
            bull_eng[i] = 1.0
        if (close[i] < open_arr[i] and 
            open_arr[i-1] < close[i-1] and
            close[i] <= open_arr[i-1] and
            open_arr[i] >= close[i-1]):
            bear_eng[i] = 1.0
    df["pattern_bull_engulfing"] = bull_eng
    df["pattern_bear_engulfing"] = bear_eng
    
    df = add_orderflow(df)
    
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=FEATURE_COLS + ["close"]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    import sys as _sys
    _sys.path.insert(0, os.path.dirname(__file__))
    import symbols as _sym
    args = _sys.argv[1:]
    targets = (_sym.keys() if "--all" in args
               else [args[0].upper()] if args
               else [_sym.DEFAULT_SYMBOL])
    for _k in targets:
        s = _sym.get(_k)
        raw_path = s.raw_csv("h1")
        out_path = s.features_csv()
        try:
            df = pd.read_csv(raw_path)
        except FileNotFoundError:
            print(f"[{s.display}] raw file not found: {raw_path} — run data_pipeline.py first.")
            continue
        df_feat = add_features(df)
        df_feat.to_csv(out_path, index=False)
        print(f"[{s.display}] features added. shape={df_feat.shape}  → {out_path}")
        print(f"           total features: {len(FEATURE_COLS)}")

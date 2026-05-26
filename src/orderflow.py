"""
Order flow features: order blocks, fair value gaps (FVG), and key price levels.

All output features are stationary (price-level-normalized) so the existing
StandardScaler trained on older data stays valid as gold price drifts.
"""

import numpy as np
import pandas as pd


def detect_order_blocks(df, impulse_atr_mult=2.5, lookback=3):
    n = len(df)
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    atr = df["atr"].values if "atr" in df.columns else (h - l)
    
    bull_ob_hi = np.full(n, np.nan)
    bull_ob_lo = np.full(n, np.nan)
    bear_ob_hi = np.full(n, np.nan)
    bear_ob_lo = np.full(n, np.nan)
    
    last_bull_h = np.nan
    last_bull_l = np.nan
    last_bear_h = np.nan
    last_bear_l = np.nan
    
    for i in range(lookback, n):
        impulse = float(atr[i])
        body_up = (c[i] - o[i]) > impulse_atr_mult * impulse
        body_dn = (o[i] - c[i]) > impulse_atr_mult * impulse
        
        if body_up:
            for j in range(i - 1, max(i - lookback - 1, -1), -1):
                if c[j] < o[j]:
                    last_bull_h = h[j]
                    last_bull_l = l[j]
                    break
        if body_dn:
            for j in range(i - 1, max(i - lookback - 1, -1), -1):
                if c[j] > o[j]:
                    last_bear_h = h[j]
                    last_bear_l = l[j]
                    break
        
        bull_ob_hi[i] = last_bull_h
        bull_ob_lo[i] = last_bull_l
        bear_ob_hi[i] = last_bear_h
        bear_ob_lo[i] = last_bear_l
    
    df = df.copy()
    df["ob_bull_hi"] = bull_ob_hi
    df["ob_bull_lo"] = bull_ob_lo
    df["ob_bear_hi"] = bear_ob_hi
    df["ob_bear_lo"] = bear_ob_lo
    
    bull_mask = ~np.isnan(bull_ob_hi)
    bear_mask = ~np.isnan(bear_ob_hi)
    
    df["in_bull_ob"] = (bull_mask & (c >= bull_ob_lo) & (c <= bull_ob_hi)).astype(float)
    df["in_bear_ob"] = (bear_mask & (c >= bear_ob_lo) & (c <= bear_ob_hi)).astype(float)
    
    bull_mid = (bull_ob_hi + bull_ob_lo) / 2
    bear_mid = (bear_ob_hi + bear_ob_lo) / 2
    df["dist_bull_ob_pct"] = np.where(bull_mask, (c - bull_mid) / c, np.nan)
    df["dist_bear_ob_pct"] = np.where(bear_mask, (c - bear_mid) / c, np.nan)
    
    return df


def detect_fvg(df):
    n = len(df)
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    
    bull_fvg_hi = np.full(n, np.nan)
    bull_fvg_lo = np.full(n, np.nan)
    bear_fvg_hi = np.full(n, np.nan)
    bear_fvg_lo = np.full(n, np.nan)
    
    last_bull_l = np.nan
    last_bull_h = np.nan
    last_bear_h = np.nan
    last_bear_l = np.nan
    
    for i in range(2, n):
        if h[i - 2] < l[i]:
            last_bull_l = l[i]
            last_bull_h = h[i - 2]
        if l[i - 2] > h[i]:
            last_bear_h = l[i - 2]
            last_bear_l = h[i]
        
        if not np.isnan(last_bull_h) and c[i] <= last_bull_h:
            last_bull_h = np.nan
            last_bull_l = np.nan
        if not np.isnan(last_bear_l) and c[i] >= last_bear_l:
            last_bear_h = np.nan
            last_bear_l = np.nan
        
        bull_fvg_hi[i] = last_bull_h
        bull_fvg_lo[i] = last_bull_l
        bear_fvg_hi[i] = last_bear_h
        bear_fvg_lo[i] = last_bear_l
    
    df = df.copy()
    df["bull_fvg_active"] = (~np.isnan(bull_fvg_hi)).astype(float)
    df["bear_fvg_active"] = (~np.isnan(bear_fvg_hi)).astype(float)
    
    bull_gap_mask = ~np.isnan(bull_fvg_hi)
    bear_gap_mask = ~np.isnan(bear_fvg_hi)
    
    gap_bull = np.where(bull_gap_mask, bull_fvg_hi - bull_fvg_lo, np.nan)
    gap_bear = np.where(bear_gap_mask, bear_fvg_hi - bear_fvg_lo, np.nan)
    
    df["bull_fvg_fill_pct"] = np.where(gap_bull > 0, np.clip((c - bull_fvg_lo) / gap_bull, 0, 1), 0.0)
    df["bear_fvg_fill_pct"] = np.where(gap_bear > 0, np.clip((bear_fvg_hi - c) / gap_bear, 0, 1), 0.0)
    return df


def detect_key_levels(df, swing_n=5):
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    n = len(c)
    
    dist_res = np.full(n, np.nan)
    dist_sup = np.full(n, np.nan)
    
    for i in range(swing_n, n):
        price = c[i]
        above = h[:i][h[:i] > price]
        below = l[:i][l[:i] < price]
        
        if len(above) > 0:
            dist_res[i] = (np.min(above) - price) / price
        else:
            dist_res[i] = 0.0
            
        if len(below) > 0:
            dist_sup[i] = (price - np.max(below)) / price
        else:
            dist_sup[i] = 0.0
    
    df = df.copy()
    df["dist_resistance_pct"] = dist_res
    df["dist_support_pct"] = dist_sup
    df["swing_range_pct"] = np.where(
        (~np.isnan(dist_res)) & (~np.isnan(dist_sup)),
        dist_res + dist_sup,
        np.nan,
    )
    return df


ORDERFLOW_COLS = [
    "in_bull_ob", "in_bear_ob",
    "dist_bull_ob_pct", "dist_bear_ob_pct",
    "bull_fvg_active", "bear_fvg_active",
    "bull_fvg_fill_pct", "bear_fvg_fill_pct",
    "dist_resistance_pct", "dist_support_pct",
    "swing_range_pct",
]


def add_orderflow(df):
    df = detect_order_blocks(df)
    df = detect_fvg(df)
    df = detect_key_levels(df)
    return df
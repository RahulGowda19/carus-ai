"""
Multi-timeframe data pipeline.

  Daily  (5 years)  → long-term trend model
  15-min (60 days)  → entry signal model (yfinance hard limit for 15m)
  Hourly (730 days) → core CNN/XGB training data (yfinance hard cap)

Run:
  python src/data_pipeline.py                 # default: XAUUSD
  python src/data_pipeline.py NIFTY50
  python src/data_pipeline.py SENSEX
  python src/data_pipeline.py --all           # all symbols
"""

import sys
import os
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(__file__))
import symbols as sym


def _normalize(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    df.columns = [c.lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "time"})
    elif "datetime" in df.columns:
        df = df.rename(columns={"datetime": "time"})
    return df[["time", "open", "high", "low", "close", "volume"]].dropna()


def fetch_daily(ticker, years=5):
    print(f"Fetching {years}y daily data for {ticker}...")
    df = yf.download(ticker, interval="1d", period=f"{years}y", progress=False)
    if df.empty:
        raise RuntimeError(f"No daily data for {ticker}")
    df = _normalize(df)
    print(f"  Daily rows: {len(df)}")
    return df


def fetch_15m(ticker):
    """60 calendar days of 15m candles — yfinance hard ceiling, fetched in two chunks."""
    print(f"Fetching 15m data for {ticker} (60-day limit)...")
    end = datetime.now()
    frames = []
    for offset_days in (30, 0):
        end_dt = end - timedelta(days=offset_days)
        start_dt = end_dt - timedelta(days=30)
        chunk = yf.download(
            ticker, interval="15m",
            start=start_dt.strftime("%Y-%m-%d"),
            end=end_dt.strftime("%Y-%m-%d"),
            progress=False,
        )
        if not chunk.empty:
            frames.append(_normalize(chunk))
    if not frames:
        raise RuntimeError(f"No 15m data for {ticker}")
    df = pd.concat(frames).drop_duplicates("time").sort_values("time").reset_index(drop=True)
    print(f"  15m rows: {len(df)}")
    return df


def fetch_1h(ticker):
    """Maximum hourly data yfinance allows (~730 days)."""
    print(f"Fetching 1h data for {ticker} (730d max)...")
    df = yf.download(ticker, interval="1h", period="730d", progress=False)
    if df.empty:
        raise RuntimeError(f"No 1h data for {ticker}")
    df = _normalize(df)
    print(f"  1h rows: {len(df)}")
    return df


def save(df, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  Saved → {path}")
    return path


def run_for_symbol(key: str):
    s = sym.get(key)
    print(f"\n=== {s.display}  ticker={s.ticker} ===")
    daily = fetch_daily(s.ticker)
    save(daily, s.raw_csv("1d"))
    m15 = fetch_15m(s.ticker)
    save(m15, s.raw_csv("15m"))
    h1 = fetch_1h(s.ticker)
    save(h1, s.raw_csv("h1"))
    print(f"Data pipeline complete for {s.display}.")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--all" in args:
        targets = sym.keys()
    elif args:
        targets = [args[0].upper()]
    else:
        targets = [sym.DEFAULT_SYMBOL]
    for k in targets:
        run_for_symbol(k)

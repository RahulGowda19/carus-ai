"""
Multi-timeframe data pipeline for XAUUSD / GC=F.

  Daily  (5 years)  → long-term trend model
  15-min (60 days)  → entry signal model (yfinance hard limit for 15m)

yfinance 15m is capped at 60 calendar days — there is no workaround for
free data. We use the full 60-day window and make the most of it.
"""

import yfinance as yf
import pandas as pd
import os
from datetime import datetime, timedelta

SYMBOL = "GC=F"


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


def fetch_daily(symbol=SYMBOL, years=5):
    """5 years of daily candles — enough for long-term trend model."""
    print(f"Fetching {years}y daily data for {symbol}...")
    df = yf.download(symbol, interval="1d", period=f"{years}y", progress=False)
    if df.empty:
        raise RuntimeError(f"No daily data for {symbol}")
    df = _normalize(df)
    print(f"  Daily rows: {len(df)}")
    return df


def fetch_15m(symbol=SYMBOL):
    """
    60 calendar days of 15m candles — yfinance hard ceiling.
    We fetch in two 30-day chunks to maximise coverage.
    """
    print(f"Fetching 15m data for {symbol} (60-day limit)...")
    end = datetime.now()
    frames = []
    for offset_days in (30, 0):
        end_dt = end - timedelta(days=offset_days)
        start_dt = end_dt - timedelta(days=30)
        chunk = yf.download(
            symbol, interval="15m",
            start=start_dt.strftime("%Y-%m-%d"),
            end=end_dt.strftime("%Y-%m-%d"),
            progress=False,
        )
        if not chunk.empty:
            frames.append(_normalize(chunk))
    if not frames:
        raise RuntimeError(f"No 15m data for {symbol}")
    df = pd.concat(frames).drop_duplicates("time").sort_values("time").reset_index(drop=True)
    print(f"  15m rows: {len(df)}")
    return df


def fetch_1h(symbol=SYMBOL):
    """Maximum hourly data yfinance allows (~730 days)."""
    print(f"Fetching 1h data for {symbol} (730d max)...")
    df = yf.download(symbol, interval="1h", period="730d", progress=False)
    if df.empty:
        raise RuntimeError(f"No 1h data for {symbol}")
    df = _normalize(df)
    print(f"  1h rows: {len(df)}")
    return df


def save(df, filename):
    os.makedirs("data", exist_ok=True)
    path = os.path.join("data", filename)
    df.to_csv(path, index=False)
    print(f"  Saved → {path}")
    return path


if __name__ == "__main__":
    daily = fetch_daily()
    save(daily, "xauusd_1d.csv")

    m15 = fetch_15m()
    save(m15, "xauusd_15m.csv")

    h1 = fetch_1h()
    save(h1, "xauusd_h1.csv")
    print("Data pipeline complete.")

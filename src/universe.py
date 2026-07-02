"""
Universal model — training universe and pooled dataset builder.

The whole point of the universal model: because every feature in
features.FEATURE_COLS is stationary / scale-invariant (returns, %-of-price
distances, bounded oscillators), a single model trained on a pooled basket
of very different instruments generalises to ANY ticker at inference time —
including ones it never saw during training (e.g. you ask for a random NSE
small-cap or US mid-cap and it still produces a calibrated direction).

This module:
  * defines BASKET  — the diverse training instruments
  * fetches + caches each ticker's hourly OHLCV under data/universe/
  * turns each into stationary-feature sequences (reusing features.py /
    preprocessing.py) with a per-ticker chronological split (no leakage)
  * pools them, fits ONE StandardScaler on the pooled train split, and
    saves the arrays + scaler under processed_data/UNIVERSAL/
"""

from __future__ import annotations
import os
import sys
import time

import numpy as np
import pandas as pd
import yfinance as yf
import joblib
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from features import add_features, FEATURE_COLS
from preprocessing import label_data, create_sequences

WINDOW = 60

# --- Prediction horizon ----------------------------------------------------
# We predict NEXT-DAY direction, not next-hour. Hourly direction pooled across
# a diverse basket is ~50% noise (confirmed: train 70% / val 51% = pure
# overfit). Daily bars carry real momentum/trend persistence, which is where a
# modest but genuine directional edge lives. Horizon is the lever, not the model.
INTERVAL       = "1d"
TRAIN_PERIOD   = "10y"      # as much daily history as yfinance will give
PREDICT_PERIOD = "400d"     # enough for WINDOW + indicator warmup at inference
HORIZON_LABEL  = "next-day"

# --- Universal artifact paths (mirrors symbols.Symbol layout) --------------
KEY            = "UNIVERSAL"
MODELS_DIR     = os.path.join("models", KEY)
PROCESSED_DIR  = os.path.join("processed_data", KEY)
RAW_DIR        = os.path.join("data", "universe_1d")

XGB_PATH       = os.path.join(MODELS_DIR, "xgb_model.pkl")
SCALER_PATH    = os.path.join(PROCESSED_DIR, "scaler.pkl")
FEATURES_TXT   = os.path.join(PROCESSED_DIR, "features.txt")


def npy(name: str) -> str:
    return os.path.join(PROCESSED_DIR, f"{name}.npy")


# ---------------------------------------------------------------------------
# Training universe — diverse on purpose: US mega/large-caps across sectors,
# NSE large-caps, major indices (US + India), and commodities. Diversity is
# what teaches the model market-agnostic price behaviour.
# ---------------------------------------------------------------------------
BASKET: list[str] = [
    # US equities (sector spread)
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AMD", "NFLX",
    "JPM", "BAC", "V", "MA", "WMT", "XOM", "CVX", "KO", "PEP", "JNJ", "PFE",
    "BA", "CAT", "DIS", "INTC", "ORCL", "CRM", "QCOM", "ADBE",
    # NSE equities (sector spread)
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "SBIN.NS", "HINDUNILVR.NS", "ITC.NS", "LT.NS", "AXISBANK.NS",
    "KOTAKBANK.NS", "BHARTIARTL.NS", "BAJFINANCE.NS", "MARUTI.NS",
    "WIPRO.NS", "TATAMOTORS.NS", "SUNPHARMA.NS", "ASIANPAINT.NS",
    # Indices
    "^GSPC", "^IXIC", "^DJI", "^NSEI", "^BSESN",
    # Commodities
    "GC=F", "SI=F", "CL=F",
]


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    df.columns = [c.lower() for c in df.columns]
    for old, new in (("date", "time"), ("datetime", "time")):
        if old in df.columns:
            df = df.rename(columns={old: new})
    keep = [c for c in ["time", "open", "high", "low", "close", "volume"] if c in df.columns]
    return df[keep].dropna()


def fetch_one(ticker: str, force: bool = False) -> pd.DataFrame | None:
    """Fetch (and cache) daily bars (TRAIN_PERIOD) for one ticker."""
    os.makedirs(RAW_DIR, exist_ok=True)
    cache = os.path.join(RAW_DIR, f"{ticker.replace('=', '_').replace('^', '_')}.csv")
    if os.path.exists(cache) and not force:
        try:
            df = pd.read_csv(cache)
            if len(df) >= WINDOW + 60:
                return df
        except Exception:
            pass
    try:
        raw = yf.download(ticker, interval=INTERVAL, period=TRAIN_PERIOD,
                          progress=False, auto_adjust=True)
    except Exception as e:
        print(f"  [{ticker}] fetch error: {repr(e)[:80]}")
        return None
    if raw is None or raw.empty:
        print(f"  [{ticker}] no data")
        return None
    df = _normalize(raw)
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df.to_csv(cache, index=False)
    return df


def _sequences_for(ticker: str, force: bool = False):
    """ticker -> (X, y) stationary-feature sequences, or None on failure."""
    df = fetch_one(ticker, force=force)
    if df is None or len(df) < WINDOW + 80:
        return None
    try:
        df = add_features(df)
        df = label_data(df)
        if len(df) < WINDOW + 10:
            return None
        X, y, _ = create_sequences(df, WINDOW)
    except Exception as e:
        print(f"  [{ticker}] feature/label error: {repr(e)[:80]}")
        return None
    if len(X) == 0:
        return None
    return X, y


def build_pooled_dataset(force: bool = False, pause: float = 0.4):
    """
    Build the pooled UNIVERSAL train/val/test arrays + scaler.

    Each ticker is split chronologically (70/15/15) BEFORE pooling so the
    test split only ever contains each instrument's most-recent bars — no
    look-ahead leakage across the pool.
    """
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    tr_X, tr_y, vl_X, vl_y, te_X, te_y = [], [], [], [], [], []
    used, skipped = [], []

    for i, ticker in enumerate(BASKET, 1):
        print(f"[{i:2d}/{len(BASKET)}] {ticker} ...", flush=True)
        seq = _sequences_for(ticker, force=force)
        if seq is None:
            skipped.append(ticker)
            continue
        X, y = seq
        n = len(X)
        a, b = int(n * 0.70), int(n * 0.85)
        if a < 1 or (b - a) < 1 or (n - b) < 1:
            skipped.append(ticker)
            continue
        tr_X.append(X[:a]);  tr_y.append(y[:a])
        vl_X.append(X[a:b]); vl_y.append(y[a:b])
        te_X.append(X[b:]);  te_y.append(y[b:])
        used.append(ticker)
        print(f"        +{n} seqs  (train {a} / val {b-a} / test {n-b})")
        if pause:
            time.sleep(pause)

    if not tr_X:
        raise RuntimeError("No tickers produced data — check network / yfinance.")

    X_train = np.concatenate(tr_X); y_train = np.concatenate(tr_y)
    X_val   = np.concatenate(vl_X); y_val   = np.concatenate(vl_y)
    X_test  = np.concatenate(te_X); y_test  = np.concatenate(te_y)

    print(f"\nPooled: train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")
    print(f"Used {len(used)} tickers; skipped {len(skipped)}: {skipped}")

    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, X_train.shape[-1]))

    def scale(X):
        s = X.shape
        return scaler.transform(X.reshape(-1, s[-1])).reshape(s)

    np.save(npy("X_train"), scale(X_train)); np.save(npy("y_train"), y_train)
    np.save(npy("X_val"),   scale(X_val));   np.save(npy("y_val"),   y_val)
    np.save(npy("X_test"),  scale(X_test));  np.save(npy("y_test"),  y_test)

    joblib.dump(scaler, SCALER_PATH)
    with open(FEATURES_TXT, "w") as f:
        f.write("\n".join(FEATURE_COLS))

    print(f"Artifacts -> {PROCESSED_DIR}/  (scaler + 6 npy + features.txt)")
    return used, skipped


if __name__ == "__main__":
    force = "--force" in sys.argv
    build_pooled_dataset(force=force)

"""
Ask for a prediction by name.

    python src/predict.py nvidia
    python src/predict.py nifty
    python src/predict.py reliance tcs infosys      # several at once
    python src/predict.py RELIANCE.NS               # raw ticker also fine

Resolves the name -> yfinance ticker (src/resolver.py), fetches recent
hourly bars, builds the same stationary features the universal model was
trained on, and prints the next-bar direction + an honest confidence.

The universal model is market-agnostic, so any Indian or foreign stock /
index works — even ones outside the training basket.
"""

import os
import sys
import logging

import numpy as np
import pandas as pd
import yfinance as yf
import joblib

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

sys.path.insert(0, os.path.dirname(__file__))
from features import add_features, FEATURE_COLS
from xgb_model import load_xgb_model
import universe as U
import resolver as R

WINDOW = 60
CLASSES = ["DOWN", "UP"]

# ANSI
G = "\033[32m"; Rc = "\033[31m"; Y = "\033[33m"; DIM = "\033[2m"; BLD = "\033[1m"; RST = "\033[0m"

_model = _scaler = None


def _load():
    global _model, _scaler
    if _model is None:
        if not os.path.exists(U.XGB_PATH):
            sys.exit(f"Universal model not found at {U.XGB_PATH}. "
                     f"Train it first:  python src/train_universal.py")
        _model = load_xgb_model(U.XGB_PATH)
        _scaler = joblib.load(U.SCALER_PATH)
        with open(U.FEATURES_TXT) as f:
            saved = f.read().splitlines()
        if saved != FEATURE_COLS:
            sys.exit("features.txt mismatch — retrain: python src/train_universal.py")
    return _model, _scaler


def _fetch(ticker: str, period: str | None = None) -> pd.DataFrame | None:
    try:
        raw = yf.download(ticker, interval=U.INTERVAL,
                          period=period or U.PREDICT_PERIOD,
                          progress=False, auto_adjust=True)
    except Exception:
        return None
    if raw is None or raw.empty:
        return None
    return U._normalize(raw)


def predict_one(name: str):
    r = R.resolve(name)
    if r is None:
        print(f"\n{Rc}✗ Could not resolve '{name}' to a tradable symbol.{RST}")
        return

    model, scaler = _load()
    df = _fetch(r.ticker)
    if df is None or len(df) < WINDOW + 70:
        print(f"\n{Y}! {r.label} ({r.ticker}): not enough recent data "
              f"(market may be closed / illiquid).{RST}")
        return

    feat = add_features(df)
    if len(feat) < WINDOW:
        print(f"\n{Y}! {r.label} ({r.ticker}): not enough bars after feature build.{RST}")
        return

    seq   = feat[FEATURE_COLS].tail(WINDOW).values
    seq_s = scaler.transform(seq).reshape(1, WINDOW, len(FEATURE_COLS))
    probs = model.predict(seq_s, verbose=0)[0]

    idx   = int(np.argmax(probs))
    pred  = CLASSES[idx]
    conf  = float(probs[idx])
    price = float(feat["close"].iloc[-1])
    last_t = pd.to_datetime(feat["time"].iloc[-1])

    last = feat.iloc[-1]
    rsi      = float(last.get("rsi", 50.0))
    adx      = float(last.get("adx", 0.0))
    atr_pct  = float(last.get("atr_pct", 0.0))
    e21      = float(last.get("ema21_dist", 0.0))
    e50      = float(last.get("ema50_dist", 0.0))
    cur = r.currency or ""

    # Trend context (this IS informative — momentum/regime persists)
    if e21 > 0 and e50 > 0:
        trend, tcol = "uptrend", G
    elif e21 < 0 and e50 < 0:
        trend, tcol = "downtrend", Rc
    else:
        trend, tcol = "mixed", Y
    exp_move = price * atr_pct  # typical 1-day range, from 14-day ATR

    col = G if pred == "UP" else Rc
    arrow = "▲" if pred == "UP" else "▼"

    print(f"\n{BLD}{r.label}{RST}  {DIM}({r.ticker} · {r.market}){RST}")
    print(f"  last close : {cur}{price:,.2f}   {DIM}as of {last_t:%Y-%m-%d}{RST}")
    print(f"  trend      : {tcol}{trend}{RST}   {DIM}RSI {rsi:.0f} · ADX {adx:.0f}{RST}")
    print(f"  exp. move  : {DIM}±{atr_pct*100:.1f}%  (~{cur}{exp_move:,.2f}/day, 14-day ATR){RST}")

    # Directional lean — honestly gated. The model genuinely has ~no edge on
    # next-bar direction (tested: loses to majority baseline at 1h and 1d), so
    # never dress a ~0.5 output up as a confident call.
    if conf < 0.53:
        print(f"  {U.HORIZON_LABEL:9s}: {Y}≈ 50/50 — no directional edge{RST}  "
              f"{DIM}P(UP)={probs[1]*100:.0f}%{RST}")
    elif conf < 0.58:
        print(f"  {U.HORIZON_LABEL:9s}: {col}slight {pred} lean{RST} {conf*100:.0f}%  "
              f"{Y}⚠ within noise (~50/50){RST}")
    else:
        print(f"  {U.HORIZON_LABEL:9s}: {col}{BLD}{arrow} {pred} lean{RST} {conf*100:.0f}%  "
              f"{DIM}(weak edge){RST}")


def main():
    names = sys.argv[1:]
    if not names:
        print("Usage: python src/predict.py <name> [<name> ...]")
        print("  e.g. python src/predict.py nvidia nifty reliance")
        return
    _load()
    for n in names:
        predict_one(n)
    print(f"\n{DIM}Trend & expected-move are informative; the up/down lean is a "
          f"weak ~coin-flip signal — not a guarantee. Not financial advice.{RST}")


if __name__ == "__main__":
    main()

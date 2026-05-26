"""
CARUS.AI Web Backend
Runs the same engine as inference.py but serves state to the React UI.
"""

import sys, os, time, logging, threading, uuid
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import yfinance as yf
import joblib
import tensorflow as tf

_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if _src not in sys.path:
    sys.path.insert(0, _src)

from features import add_features, FEATURE_COLS
from news_feed import get_feed
from llm_sentiment import SentimentManager
from ensemble import combine
from xgb_model import load_xgb_model, XGB_PATH, KERAS_PATH
from stat_forecast import get_forecaster
from self_trainer import get_logger, get_trainer

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

logging.basicConfig(level=logging.WARNING,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)

CLASSES  = ["DOWN", "UP"]
SYMBOL   = "GC=F"
WINDOW   = 60
FORECAST = 10

TF_CONFIG = {
    # yfinance max periods: 5m/15m/30m → 60d, 1h → 730d
    "5m":  {"interval": "5m",  "period": "60d",  "minutes": 5,  "label": "5-min"},
    "15m": {"interval": "15m", "period": "60d",  "minutes": 15, "label": "15-min"},
    "30m": {"interval": "30m", "period": "60d",  "minutes": 30, "label": "30-min"},
    "1h":  {"interval": "1h",  "period": "150d", "minutes": 60, "label": "1-hour"},
}
DEFAULT_TF = "1h"

# ---------------------------------------------------------------------------
# Shared engine state — written by background thread, read by API
# ---------------------------------------------------------------------------

_state_lock = threading.Lock()
_engine_tf  = DEFAULT_TF
_STATE = {
    "timestamp": None,
    "tf":        DEFAULT_TF,
    "price":     0.0,
    "ensemble":  {"direction": "—", "confidence": 0.0, "edge": 0.0, "rationale": "Loading…"},
    "signals":   {},
    "indicators":{},
    "forecast":  [],
    "chart":     [],
    "forecast_candles": [],
    "news":      [],
    "llm_details": {},
    "accuracy":  "n/a",
    "bar_closes_min": 0,
    "status":    "starting",
}


def _get_state():
    with _state_lock:
        import copy; return copy.deepcopy(_STATE)


def _set_state(patch: dict):
    with _state_lock:
        _STATE.update(patch)


# ---------------------------------------------------------------------------
# Data helpers (mirror of inference.py)
# ---------------------------------------------------------------------------

def _normalize(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    df.columns = [c.lower() for c in df.columns]
    for old, new in (("date", "time"), ("datetime", "time")):
        if old in df.columns:
            df = df.rename(columns={old: new})
    return df[["time", "open", "high", "low", "close", "volume"]].dropna()


def fetch_tf(tf_key):
    cfg = TF_CONFIG[tf_key]
    df  = yf.download(SYMBOL, interval=cfg["interval"],
                      period=cfg["period"], progress=False)
    return _normalize(df) if not df.empty else None


def project_candle(pred, conviction, price, band):
    strength = max(0.0, min(1.0, (conviction - 1/3) / (2/3)))
    move = price * band * (0.4 + 1.4 * strength)
    wick = price * band * 0.6
    if pred == "UP":
        o, c2 = price, price + move
        return o, c2 + wick, o - wick * 0.4, c2
    if pred == "DOWN":
        o, c2 = price, price - move
        return o, o + wick * 0.4, c2 - wick, c2
    return price, price + wick, price - wick, price


def forecast_path(model, scaler, df_raw, tf_minutes, steps=10,
                  cnn_probs=None):
    """
    Generate forecast candles using ARIMA price paths + GARCH volatility.
    CNN/XGB provides directional bias (runs once on real data).
    """
    close_vals = df_raw["close"].values
    last_price = float(close_vals[-1])
    last_time  = pd.to_datetime(df_raw["time"].iloc[-1])

    # Fit ARIMA + GARCH on actual closes
    sf = get_forecaster()
    sf.fit(close_vals)
    arima_prices, ci_lo, ci_hi = sf.forecast_prices(steps)
    garch_vols = sf.forecast_volatility(steps)

    # CNN directional bias (single run on real data)
    if cnn_probs is None:
        df_f = add_features(df_raw.copy())
        if len(df_f) >= WINDOW:
            seq   = df_f[FEATURE_COLS].tail(WINDOW).values
            seq_s = scaler.transform(seq).reshape(1, WINDOW, len(FEATURE_COLS))
            cnn_probs = model.predict(seq_s, verbose=0)[0]
        else:
            cnn_probs = np.array([0.5, 0.5])

    cnn_idx  = int(np.argmax(cnn_probs))
    cnn_pred = CLASSES[cnn_idx]
    raw_conf = float(cnn_probs[cnn_idx])

    path = []
    for s in range(steps):
        target_price = float(arima_prices[s])
        vol          = float(garch_vols[s])
        disc_conf    = raw_conf * (0.90 ** s)
        t = last_time + timedelta(minutes=tf_minutes * (s + 1))

        o, h, lo, c2 = project_candle(cnn_pred, raw_conf, target_price, vol)

        path.append({
            "step": s + 1,
            "time": t.strftime("%H:%M"),
            "timestamp": int(t.timestamp()),
            "pred": cnn_pred,
            "conf": round(disc_conf * 100, 1),
            "o": round(o, 2), "h": round(h, 2),
            "l": round(lo, 2), "c": round(c2, 2),
            "arima_price": round(target_price, 2),
            "ci_lo": round(float(ci_lo[s]), 2),
            "ci_hi": round(float(ci_hi[s]), 2),
            "garch_vol": round(vol * 100, 4),
        })
    return path


# ---------------------------------------------------------------------------
# Engine — background thread
# ---------------------------------------------------------------------------

_model = _scaler = None


def _run_engine():
    global _engine_tf
    log.warning("Engine starting…")

    try:
        if os.path.exists(XGB_PATH):
            model = load_xgb_model(XGB_PATH)
        else:
            model = tf.keras.models.load_model(KERAS_PATH, compile=False)
        scaler = joblib.load("processed_data/scaler.pkl")
    except Exception as e:
        _set_state({"status": f"model load failed: {e}"})
        return

    news_feed    = get_feed(poll_s=60)
    sentiment_mgr = SentimentManager(news_feed=news_feed)
    sentiment_mgr.start()
    pred_logger  = get_logger()
    get_trainer()

    _set_state({"status": "running"})

    while True:
        tf_key = _engine_tf
        tf     = TF_CONFIG[tf_key]
        tf_min = tf["minutes"]

        try:
            df = fetch_tf(tf_key)
            if df is None or len(df) < WINDOW + 10:
                _set_state({"status": "no data — market closed or rate-limited"})
                time.sleep(120)
                continue

            df_feat  = add_features(df)
            if len(df_feat) < WINDOW:
                time.sleep(60); continue

            seq       = df_feat[FEATURE_COLS].tail(WINDOW).values
            seq_s     = scaler.transform(seq).reshape(1, WINDOW, len(FEATURE_COLS))
            cnn_probs = model.predict(seq_s, verbose=0)[0]

            price    = float(df_feat["close"].iloc[-1])
            last_row = df_feat.iloc[-1].to_dict()
            now_utc  = datetime.now(timezone.utc)

            sentiment_mgr.update_market({
                "price":   f"{price:,.2f}",
                "rsi":     f"{last_row.get('rsi', 0):.1f}",
                "adx":     f"{last_row.get('adx', 0):.1f}",
                "atr_pct": last_row.get("atr_pct", 0.005),
                "in_bull_ob": bool(last_row.get("in_bull_ob", 0)),
                "in_bear_ob": bool(last_row.get("in_bear_ob", 0)),
                "bull_fvg":   bool(last_row.get("bull_fvg_active", 0)),
                "bear_fvg":   bool(last_row.get("bear_fvg_active", 0)),
                "dist_res": last_row.get("dist_resistance_pct", 0.01) or 0.01,
                "dist_sup": last_row.get("dist_support_pct", 0.01) or 0.01,
                "cnn_signal": CLASSES[int(np.argmax(cnn_probs))],
                "cnn_conf":   float(np.max(cnn_probs)) * 100,
                "fast_sentiment": sentiment_mgr.state["fast"].get("sentiment", "neutral"),
                "fast_conf":      sentiment_mgr.state["fast"].get("confidence", 0.5),
                "fast_driver":    sentiment_mgr.state["fast"].get("key_driver", "—"),
            })

            sent_state = sentiment_mgr.get()
            ens  = combine(cnn_probs, last_row, sent_state)
            path = forecast_path(model, scaler, df, tf_min,
                                 steps=FORECAST, cnn_probs=cnn_probs)

            pred_logger.log_prediction(
                pred_id=str(uuid.uuid4())[:8],
                timestamp=now_utc.isoformat(),
                direction=ens["direction"],
                probs=ens["probs"],
                price=price,
                features_summary={
                    "rsi": last_row.get("rsi"),
                    "adx": last_row.get("adx"),
                    "in_bull_ob": last_row.get("in_bull_ob"),
                    "in_bear_ob": last_row.get("in_bear_ob"),
                },
            )

            acc = pred_logger.recent_accuracy(50)
            acc_str = f"{acc*100:.1f}%" if acc == acc else "n/a"

            mins_left = tf_min - (now_utc.minute % tf_min or tf_min)

            # Chart data — all completed bars (full period fetched)
            # Last row is the still-forming live candle; exclude from completed history
            completed = df.iloc[:-1]
            chart_data = [
                {
                    "time":  int(pd.Timestamp(r["time"]).timestamp()),
                    "open":  round(float(r["open"]), 2),
                    "high":  round(float(r["high"]), 2),
                    "low":   round(float(r["low"]),  2),
                    "close": round(float(r["close"]), 2),
                }
                for _, r in completed.iterrows()
            ]
            # Append live (forming) candle with a flag so the UI can style it
            live = df.iloc[-1]
            chart_data.append({
                "time":  int(pd.Timestamp(live["time"]).timestamp()),
                "open":  round(float(live["open"]),  2),
                "high":  round(float(live["high"]),  2),
                "low":   round(float(live["low"]),   2),
                "close": round(float(live["close"]), 2),
                "live":  True,
            })

            forecast_candles = [
                {
                    "time":  p["timestamp"],
                    "open":  p["o"], "high":  p["h"],
                    "low":   p["l"], "close": p["c"],
                }
                for p in path
            ]

            news_items = [
                {
                    "time":   it.published.strftime("%H:%M"),
                    "source": it.source[:14],
                    "title":  it.title[:80],
                }
                for it in reversed(news_feed.latest(5))
            ] if news_feed else []

            sigs = ens["signals"]
            _set_state({
                "timestamp": now_utc.isoformat(),
                "tf":        tf_key,
                "price":     round(price, 2),
                "ensemble": {
                    "direction":  ens["direction"],
                    "confidence": round(ens["confidence"], 1),
                    "edge":       round(ens["edge"], 1),
                    "rationale":  ens.get("rationale", ""),
                    "probs":      {
                        "DOWN": round(float(ens["probs"][0]), 4),
                        "UP":   round(float(ens["probs"][1]), 4),
                    },
                },
                "signals": {
                    "cnn":        sigs.get("cnn", "—"),
                    "cnn_conf":   round(sigs.get("cnn_conf", 0), 1),
                    "orderflow":  sigs.get("orderflow", "—"),
                    "fast_llm":   str(sigs.get("fast_llm", "—")),
                    "qwen_llm":   str(sigs.get("qwen_llm", "—")),
                    "deep_llm":   str(sigs.get("deep_llm", "—")),
                    "reason_llm": str(sigs.get("reason_llm", "—")),
                    "reason_conv": sigs.get("reason_conv", "—"),
                    "ollama_ok":  bool(sigs.get("ollama_ok", False)),
                },
                "indicators": {
                    "rsi":              round(last_row.get("rsi", 0), 1),
                    "adx":              round(last_row.get("adx", 0), 1),
                    "atr_pct":          round(last_row.get("atr_pct", 0) * 100, 3),
                    "in_bull_ob":       bool(last_row.get("in_bull_ob", 0)),
                    "in_bear_ob":       bool(last_row.get("in_bear_ob", 0)),
                    "bull_fvg":         bool(last_row.get("bull_fvg_active", 0)),
                    "bear_fvg":         bool(last_row.get("bear_fvg_active", 0)),
                    "dist_resistance":  round(last_row.get("dist_resistance_pct", 0) * 100, 3),
                    "dist_support":     round(last_row.get("dist_support_pct", 0) * 100, 3),
                },
                "forecast":          path,
                "chart":             chart_data,
                "forecast_candles":  forecast_candles,
                "news":              news_items,
                "llm_details": {
                    "fast":   sent_state.get("fast", {}),
                    "qwen":   sent_state.get("qwen", {}),
                    "deep":   sent_state.get("deep", {}),
                    "reason": sent_state.get("reason", {}),
                },
                "accuracy":       acc_str,
                "bar_closes_min": mins_left,
                "stat_forecast":  get_forecaster().status_dict(),
                "status":         "ok",
            })

        except Exception as e:
            log.error("Engine error: %s", e, exc_info=True)
            _set_state({"status": f"error: {e}"})

        time.sleep(60)


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="CARUS.AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/state")
def get_state_endpoint():
    return JSONResponse(_get_state())


@app.post("/api/tf/{tf_key}")
def set_timeframe(tf_key: str):
    global _engine_tf
    if tf_key not in TF_CONFIG:
        return JSONResponse({"error": f"Unknown TF. Valid: {list(TF_CONFIG)}"}, status_code=400)
    _engine_tf = tf_key
    return {"ok": True, "tf": tf_key}


@app.get("/api/timeframes")
def get_timeframes():
    return {"timeframes": list(TF_CONFIG.keys()), "current": _engine_tf}


# Serve React build
_frontend = os.path.join(os.path.dirname(__file__), "frontend", "dist")
if os.path.exists(_frontend):
    app.mount("/assets", StaticFiles(directory=os.path.join(_frontend, "assets")), name="assets")

    @app.get("/")
    def serve_index():
        return FileResponse(os.path.join(_frontend, "index.html"))

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str = ""):
        return FileResponse(os.path.join(_frontend, "index.html"))


# ---------------------------------------------------------------------------
# Start engine on process boot
# ---------------------------------------------------------------------------

@asynccontextmanager
async def _lifespan(app):
    threading.Thread(target=_run_engine, daemon=True, name="engine").start()
    yield


app.router.lifespan_context = _lifespan


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)

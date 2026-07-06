"""
XAUUSD Multi-Signal Trading Dashboard
======================================
Signals combined:
  • CNN-LSTM (1h, 44 features incl. order flow)   50% weight
  • Order block / FVG / key level bias             18% weight
  • LLM fast   gemma2:2b    (90s cycle)           10% weight
  • LLM mid    qwen3.5:4b   (120s cycle)          10% weight
  • LLM deep   gemma4:e4b   (15-min cycle)         7% weight
  • LLM reason deepseek-r1  (20-min cycle)         5% weight

Chart: 15m candles (finer resolution) + 1h predicted path.
Self-trainer: logs every prediction, auto-fine-tunes after 40 outcomes.

HONEST ACCURACY CEILING: ~46-52% for hourly gold direction.
Treat all signals as a probabilistic edge, not certainties.
"""

import sys, os, time, logging, uuid
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import yfinance as yf
import tensorflow as tf
import joblib

sys.path.insert(0, os.path.dirname(__file__))
from features import add_features, FEATURE_COLS
from news_feed import get_feed
from llm_sentiment import SentimentManager
from ensemble import combine
from xgb_model import load_xgb_model, XGB_PATH, KERAS_PATH
from stat_forecast import get_forecaster
CLASSES = ["DOWN", "UP"]
from self_trainer import get_logger, get_trainer
import symbols as sym


logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger(__name__)

SYMBOL_KEY = "XAUUSD"
WINDOW    = 60
REFRESH_S = 60
CHART_N   = 30    # history candles shown left of the now-line
CHART_H   = 40    # chart height in rows
FORECAST  = 40    # predicted candles to show right of now-line

from stat_forecast import REFIT_BARS

# Supported timeframes — interval matches yfinance string
TF_CONFIG = {
    # yfinance max periods: 5m/15m/30m → 60d, 1h → 730d
    "5m":  {"interval": "5m",  "period": "60d",  "minutes": 5,  "label": "5-min"},
    "15m": {"interval": "15m", "period": "60d",  "minutes": 15, "label": "15-min"},
    "30m": {"interval": "30m", "period": "60d",  "minutes": 30, "label": "30-min"},
    "1h":  {"interval": "1h",  "period": "150d", "minutes": 60, "label": "1-hour"},
}
DEFAULT_TF = "1h"

# ANSI colours
G = "\033[32m"; R = "\033[31m"; M = "\033[35m"
C = "\033[36m"; Y = "\033[33m"; B = "\033[34m"
W = "\033[37m"; DIM = "\033[2m"; BLD = "\033[1m"
RST = "\033[0m"


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _normalize(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    df.columns = [c.lower() for c in df.columns]
    for old, new in (("date","time"),("datetime","time")):
        if old in df.columns:
            df = df.rename(columns={old: new})
    return df[["time","open","high","low","close","volume"]].dropna()


def fetch_raw(symbol, interval, period):
    df = yf.download(symbol, interval=interval, period=period, progress=False)
    return _normalize(df) if not df.empty else None


def fetch_tf(tf_key: str):
    cfg = TF_CONFIG[tf_key]
    return fetch_raw(sym.get(SYMBOL_KEY).ticker, cfg["interval"], cfg["period"])


# ---------------------------------------------------------------------------
# Model loader (cached)
# ---------------------------------------------------------------------------
_model = _scaler = None

def load_artifacts():
    global _model, _scaler
    if _model is None:
        if os.path.exists(sym.get(SYMBOL_KEY).xgb_path):
            _model = load_xgb_model(sym.get(SYMBOL_KEY).xgb_path)
            print(f"Loaded XGBoost model ({sym.get(SYMBOL_KEY).xgb_path})")
        else:
            _model = tf.keras.models.load_model(sym.get(SYMBOL_KEY).keras_best_path, compile=False)
            print(f"Loaded Keras model ({sym.get(SYMBOL_KEY).keras_best_path})")
        _scaler = joblib.load(sym.get(SYMBOL_KEY).scaler_path)
        with open(sym.get(SYMBOL_KEY).features_txt) as f:
            saved = f.read().splitlines()
        if saved != FEATURE_COLS:
            raise RuntimeError(
                "features.txt mismatch — retrain: python src/train_xgb.py"
            )
    return _model, _scaler


# ---------------------------------------------------------------------------
# Predicted candle shape
# ---------------------------------------------------------------------------

def project_candle(pred, conviction, price, band):
    strength = max(0.0, min(1.0, (conviction - 1/3) / (2/3)))
    move = price * band * (0.4 + 1.4 * strength)
    wick = price * band * 0.6
    if pred == "UP":
        o, c2 = price, price + move
        return o, c2 + wick, o - wick*0.4, c2
    if pred == "DOWN":
        o, c2 = price, price - move
        return o, o + wick*0.4, c2 - wick, c2
    return price, price + wick, price - wick, price  # doji


def forecast_path(model, scaler, df_raw, tf_minutes: int, steps=10,
                  cnn_probs=None):
    """
    Generate forecast candles using ARIMA price paths + GARCH volatility.

    ARIMA provides the price-level forecast in one shot (no compounding
    error).  GARCH provides per-step conditional volatility.  The CNN/XGB
    model runs once on real data to supply directional bias for candle
    colouring / body direction.
    """
    close_vals = df_raw["close"].values
    last_price = float(close_vals[-1])
    last_time  = pd.to_datetime(df_raw["time"].iloc[-1])

    # --- Fit ARIMA + GARCH on actual closes --------------------------------
    sf = get_forecaster()
    sf.fit(close_vals)
    arima_prices, ci_lo, ci_hi = sf.forecast_prices(steps)
    garch_vols = sf.forecast_volatility(steps)

    # --- CNN directional bias (single run on real data) --------------------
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

    # --- Build forecast candle path ----------------------------------------
    path = []
    prev_price = last_price
    for s in range(steps):
        target_price = float(arima_prices[s])
        vol          = float(garch_vols[s])
        disc_conf    = raw_conf * (0.90 ** s)
        t            = last_time + timedelta(minutes=tf_minutes * (s + 1))

        # Use ARIMA price as candle center; CNN bias determines body direction
        o, h, lo, c2 = project_candle(cnn_pred, raw_conf, target_price, vol)

        path.append({
            "o": o, "h": h, "l": lo, "c": c2,
            "pred": cnn_pred,
            "conf": disc_conf, "raw_conf": raw_conf, "probs": cnn_probs,
            "time": t, "step": s + 1,
            # Extra fields from statistical models
            "arima_price": target_price,
            "ci_lo": float(ci_lo[s]),
            "ci_hi": float(ci_hi[s]),
            "garch_vol": vol,
        })
        prev_price = target_price
    return path


# ---------------------------------------------------------------------------
# ASCII chart
# ---------------------------------------------------------------------------

def _price_to_row(price, hi, lo, height):
    r = int(round((hi - price) / (hi - lo) * (height - 1)))
    return min(height - 1, max(0, r))


def render_chart(df, path, tf_label: str):
    """
    Left  : CHART_N completed candles (green=bull / red=bear)
    Center: yellow │ vertical NOW-line  +  cyan live forming candle
    Right : FORECAST predicted candles (purple)
    """
    # Split: last CHART_N completed bars + the live (forming) bar
    hist   = df.iloc[-(CHART_N + 1):-1]
    o15 = hist["open"].to_numpy(float)
    h15 = hist["high"].to_numpy(float)
    l15 = hist["low"].to_numpy(float)
    c15 = hist["close"].to_numpy(float)

    live   = df.iloc[-1]
    oh1 = float(live["open"])
    hh1 = float(live["high"])
    lh1 = float(live["low"])
    ch1 = float(live["close"])

    # Price range across all visible candles
    all_h = list(h15) + [hh1] + [p["h"] for p in path]
    all_l = list(l15) + [lh1] + [p["l"] for p in path]
    hi = max(all_h); lo = min(all_l)
    pad = (hi - lo) * 0.05
    hi += pad; lo -= pad
    if hi == lo: hi += 1.0

    def level_at(r):
        return hi - (r + 0.5) * (hi - lo) / CHART_H

    # Column layout:
    # [15m × CHART_N] [yellow │] [cyan 1h] [gap] [pred0][gap][pred1]...
    GAP = 2
    n15 = len(c15)

    cols = []
    for i in range(n15):
        cols.append(("15m", i))
    cols.append(("now",))        # yellow vertical divider
    cols.append(("live",))       # cyan forming 1h candle
    pred_xs = []
    for k in range(len(path)):
        for _ in range(GAP):
            cols.append(("gap",))
        pred_xs.append(len(cols))
        cols.append(("pred", k))

    width = len(cols)
    now_row = _price_to_row(ch1, hi, lo, CHART_H)

    print(f"{DIM}{'─'*8}┬{'─'*width}{RST}")
    for r in range(CHART_H):
        lv = level_at(r)
        cells = []
        for col in cols:
            tag = col[0]
            if tag == "15m":
                i = col[1]
                bull = c15[i] >= o15[i]
                body_hi = max(o15[i], c15[i])
                body_lo = min(o15[i], c15[i])
                if body_lo <= lv <= body_hi:
                    ch = "█"
                elif l15[i] <= lv <= h15[i]:
                    ch = "│"
                else:
                    ch = " "
                cells.append(f"{G if bull else R}{ch}{RST}" if ch != " " else " ")

            elif tag == "now":
                # Full-height yellow vertical line = present moment
                cells.append(f"{Y}│{RST}")

            elif tag == "live":
                bull = ch1 >= oh1
                body_hi = max(oh1, ch1)
                body_lo = min(oh1, ch1)
                if body_lo <= lv <= body_hi:
                    ch = "█"
                elif lh1 <= lv <= hh1:
                    ch = "│"
                else:
                    ch = " "
                cells.append(f"{C}{ch}{RST}" if ch != " " else " ")

            elif tag == "pred":
                k = col[1]; p = path[k]
                bull = p["c"] >= p["o"]
                body_hi = max(p["o"], p["c"])
                body_lo = min(p["o"], p["c"])
                if body_lo <= lv <= body_hi:
                    ch = "█"
                elif p["l"] <= lv <= p["h"]:
                    ch = "│"
                else:
                    ch = " "
                fade = DIM if k >= 5 else ""
                cells.append(f"{fade}{M}{ch}{RST}" if ch != " " else " ")

            else:  # gap
                cells.append(" ")

        now_marker = f" {Y}◄ now {ch1:,.1f}{RST}" if r == now_row else ""
        print(f"{lv:8.1f}│{''.join(cells)}{now_marker}")

    print(f"{DIM}{'─'*8}┴{'─'*width}{RST}")
    print(f"{DIM}  ← {n15}×{tf_label}  {Y}│{DIM}=NOW  {C}cyan{DIM}=live  "
          f"{M}purple{DIM}=H+1…H+{len(path)} ({tf_label} each){RST}")
    print()

    # Forecast table
    for p in path:
        arrow = f"{G}▲{RST}" if p["pred"] == "UP" else f"{R}▼{RST}"
        col_d = G if p["pred"] == "UP" else R
        fade  = DIM if p["step"] > 5 else ""
        # Show ARIMA target + GARCH vol alongside CNN direction
        arima_str = ""
        if "arima_price" in p:
            arima_str = (f"  ARIMA={p['arima_price']:,.1f}"
                         f"  CI=[{p['ci_lo']:,.1f},{p['ci_hi']:,.1f}]"
                         f"  vol={p['garch_vol']*100:.2f}%")
        print(f"  {fade}H+{p['step']:2d}  {p['time']:%H:%M}  {arrow} "
              f"{col_d}{p['pred']:4s}{RST}{fade}  "
              f"close {p['c']:,.1f}   conf {p['conf']*100:.0f}%"
              f"{DIM}{arima_str}{RST}")


# ---------------------------------------------------------------------------
# Signal summary box
# ---------------------------------------------------------------------------

def render_signals(ens, df_feat_last, now_utc):
    sigs = ens["signals"]
    d = ens["direction"]; conf = ens["confidence"]; edge = ens["edge"]
    dir_col = G if d=="UP" else (R if d=="DOWN" else Y)

    print(f"\n{BLD}{'═'*52}{RST}")
    print(f"{BLD}  XAUUSD MULTI-SIGNAL FORECAST   "
          f"{now_utc:%Y-%m-%d %H:%M:%S} UTC{RST}")
    print(f"{'═'*52}")

    # Ensemble verdict
    arrow = "▲" if d=="UP" else ("▼" if d=="DOWN" else "→")
    print(f"  {BLD}ENSEMBLE{RST}   {dir_col}{BLD}{arrow} {d:8s}{RST}"
          f"  conf {conf:.1f}%   edge {edge:+.1f}pts")
    print(f"  {DIM}{ens['rationale'][:80]}{RST}")
    print(f"{'─'*52}")

    # Individual signals
    cnn_col = G if sigs["cnn"]=="UP" else (R if sigs["cnn"]=="DOWN" else Y)
    of_col  = G if sigs["orderflow"]=="UP" else (R if sigs["orderflow"]=="DOWN" else Y)

    fl  = sigs["fast_llm"];   fl_col  = G if "bull" in str(fl).lower() else (R if "bear" in str(fl).lower() else Y)
    ql  = sigs["qwen_llm"];   ql_col  = G if "bull" in str(ql).lower() else (R if "bear" in str(ql).lower() else Y)
    dl  = sigs["deep_llm"];   dl_col  = G if dl=="UP" else (R if dl=="DOWN" else Y)
    rl  = sigs["reason_llm"]; rl_col  = G if rl=="UP" else (R if rl=="DOWN" else Y)
    rc  = sigs["reason_conv"]

    ollama_badge = f"{G}● Ollama online{RST}" if sigs["ollama_ok"] else f"{DIM}○ Ollama offline{RST}"

    print(f"  CNN-LSTM    {cnn_col}{sigs['cnn']:8s}{RST}  {sigs['cnn_conf']:.0f}%       50% weight")
    print(f"  OrderFlow   {of_col}{sigs['orderflow']:8s}{RST}                  18% weight")
    print(f"  gemma2:2b   {fl_col}{str(fl):8s}{RST}  fast  90s    10%  {ollama_badge}")
    print(f"  qwen3.5:4b  {ql_col}{str(ql):8s}{RST}  mid  120s    10%")
    print(f"  gemma4:e4b  {dl_col}{str(dl):8s}{RST}  deep  15m     7%")
    print(f"  deepseek-r1 {rl_col}{str(rl):8s}{RST}  reason 20m   5%  conv:{rc}")
    print(f"{'─'*52}")

    # Order flow detail
    row = df_feat_last
    ob_bull = f"{G}●{RST}" if row.get("in_bull_ob",0) else f"{DIM}○{RST}"
    ob_bear = f"{R}●{RST}" if row.get("in_bear_ob",0) else f"{DIM}○{RST}"
    fvg_bull = f"{G}●{RST}" if row.get("bull_fvg_active",0) else f"{DIM}○{RST}"
    fvg_bear = f"{R}●{RST}" if row.get("bear_fvg_active",0) else f"{DIM}○{RST}"
    res = row.get("dist_resistance_pct",float("nan"))
    sup = row.get("dist_support_pct",float("nan"))
    print(f"  BullOB:{ob_bull}  BearOB:{ob_bear}  "
          f"BullFVG:{fvg_bull}  BearFVG:{fvg_bear}  "
          f"Res:+{res*100:.2f}%  Sup:-{sup*100:.2f}%")

    # Technical indicators
    rsi = row.get("rsi",0); adx = row.get("adx",0)
    atr = row.get("atr_pct",0)*100
    print(f"  RSI {rsi:.1f}  ADX {adx:.1f}  ATR {atr:.2f}%")

    # Statistical forecast status
    sf = get_forecaster()
    if sf.is_fitted:
        st = sf.status_dict()
        print(f"{'─'*52}")
        print(f"  {BLD}STAT FORECAST{RST}  "
              f"ARIMA{st['arima_order']}  GARCH({st['garch_order'][0]},{st['garch_order'][1]})  "
              f"hist_vol={st['hist_vol_pct']:.2f}%  "
              f"refit_in={REFIT_BARS - st['bars_since_fit']} bars")
    else:
        print(f"{'─'*52}")
        print(f"  {DIM}STAT FORECAST: not yet fitted{RST}")


def render_news(news_feed, sentiment_state):
    print(f"{'─'*52}")
    print(f"  {BLD}LIVE NEWS{RST}  (RSS — no API key needed)")
    items = news_feed.latest(5)
    if not items:
        print(f"  {DIM}Fetching news... (check back in 60s){RST}")
    else:
        for it in reversed(items[-5:]):
            print(f"  {DIM}{it.published:%H:%M}{RST} [{it.source[:12]:12s}] "
                  f"{it.title[:55]}")
    fast = sentiment_state.get("fast", {})
    if fast.get("timestamp"):
        snt = fast.get("sentiment","?")
        snt_col = G if "bull" in str(snt) else (R if "bear" in str(snt) else Y)
        print(f"\n  {BLD}gemma2:2b{RST}:   {snt_col}{snt}{RST}  "
              f"conf {fast.get('confidence',0)*100:.0f}%  "
              f"urgency {fast.get('urgency','?')}  "
              f"driver: {fast.get('key_driver','—')}")
        print(f"  {DIM}{fast.get('reasoning','—')[:80]}{RST}")
    qwen = sentiment_state.get("qwen", {})
    if qwen.get("timestamp"):
        qs = qwen.get("sentiment","?")
        qs_col = G if "bull" in str(qs) else (R if "bear" in str(qs) else Y)
        print(f"  {BLD}qwen3.5:4b{RST}:  {qs_col}{qs}{RST}  "
              f"conf {qwen.get('confidence',0)*100:.0f}%  "
              f"catalyst: {qwen.get('catalyst','—')}")
        print(f"  {DIM}{qwen.get('reasoning','—')[:80]}{RST}")
    deep = sentiment_state.get("deep", {})
    if deep.get("timestamp"):
        d = deep.get("direction","?")
        d_col = G if d=="UP" else (R if d=="DOWN" else Y)
        print(f"  {BLD}gemma4:e4b{RST}:  {d_col}{d}{RST}  "
              f"conf {deep.get('confidence',0)*100:.0f}%  "
              f"catalyst: {deep.get('primary_catalyst','—')}")
        print(f"  {DIM}{deep.get('reasoning','—')[:80]}{RST}")
    reason = sentiment_state.get("reason", {})
    if reason.get("timestamp"):
        rd = reason.get("direction","?")
        rd_col = G if rd=="UP" else (R if rd=="DOWN" else Y)
        print(f"  {BLD}deepseek-r1{RST}: {rd_col}{rd}{RST}  "
              f"conf {reason.get('confidence',0)*100:.0f}%  "
              f"conv:{reason.get('conviction','?')}  "
              f"{reason.get('key_reason','—')[:50]}")
        print(f"  {DIM}{reason.get('reasoning','—')[:80]}{RST}")


def render_tracker(pred_logger):
    acc = pred_logger.recent_accuracy(50)
    print(f"{'─'*52}")
    acc_str = f"{acc*100:.1f}%" if not (acc != acc) else "n/a"  # nan check
    print(f"  {BLD}Self-trainer{RST}  recent accuracy (last 50): {acc_str}")
    print(f"  Log: logs/predictions.jsonl   "
          f"Auto-retrain after {40} new outcomes")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run(once=False, refresh_s=REFRESH_S, tf_key=DEFAULT_TF):
    tf = TF_CONFIG[tf_key]
    tf_minutes = tf["minutes"]
    tf_label   = tf["label"]

    print(f"Timeframe : {tf_label}  (interval={tf['interval']})")
    print("Loading model artifacts...")
    model, scaler = load_artifacts()

    print("Starting news feed (RSS)...")
    news_feed = get_feed(poll_s=60)

    print("Starting LLM sentiment (async)...")
    sentiment_mgr = SentimentManager(news_feed=news_feed)
    sentiment_mgr.start()

    print("Starting self-trainer...")
    pred_logger = get_logger()
    get_trainer()

    print("System ready.\n")

    while True:
        try:
            df = fetch_tf(tf_key)
            if df is None or len(df) < WINDOW + 10:
                print("No data — market closed or rate-limited. Retrying...")
                time.sleep(120); continue

            df_feat = add_features(df)
            if len(df_feat) < WINDOW:
                time.sleep(60); continue

            seq      = df_feat[FEATURE_COLS].tail(WINDOW).values
            seq_s    = scaler.transform(seq).reshape(1, WINDOW, len(FEATURE_COLS))
            cnn_probs = model.predict(seq_s, verbose=0)[0]

            price    = float(df_feat["close"].iloc[-1])
            last_row = df_feat.iloc[-1].to_dict()
            now_utc  = datetime.now(timezone.utc)

            sentiment_mgr.update_market({
                "price": f"{price:,.2f}",
                "rsi":   f"{last_row.get('rsi',0):.1f}",
                "adx":   f"{last_row.get('adx',0):.1f}",
                "atr_pct": last_row.get("atr_pct", 0.005),
                "in_bull_ob": bool(last_row.get("in_bull_ob",0)),
                "in_bear_ob": bool(last_row.get("in_bear_ob",0)),
                "bull_fvg": bool(last_row.get("bull_fvg_active",0)),
                "bear_fvg": bool(last_row.get("bear_fvg_active",0)),
                "dist_res": last_row.get("dist_resistance_pct",0.01) or 0.01,
                "dist_sup": last_row.get("dist_support_pct",0.01) or 0.01,
                "cnn_signal": CLASSES[int(np.argmax(cnn_probs))],
                "cnn_conf": float(np.max(cnn_probs))*100,
                "fast_sentiment": sentiment_mgr.state["fast"].get("sentiment","neutral"),
                "fast_conf": sentiment_mgr.state["fast"].get("confidence",0.5),
                "fast_driver": sentiment_mgr.state["fast"].get("key_driver","—"),
            })

            sent_state = sentiment_mgr.get()
            ens  = combine(cnn_probs, last_row, sent_state)
            path = forecast_path(model, scaler, df, tf_minutes,
                                 steps=FORECAST, cnn_probs=cnn_probs)

            pred_id = str(uuid.uuid4())[:8]
            pred_logger.log_prediction(
                pred_id=pred_id,
                timestamp=now_utc.isoformat(),
                direction=ens["direction"],
                probs=ens["probs"],
                price=price,
                features_summary={
                    "rsi": last_row.get("rsi"), "adx": last_row.get("adx"),
                    "in_bull_ob": last_row.get("in_bull_ob"),
                    "in_bear_ob": last_row.get("in_bear_ob"),
                },
            )

            if not once:
                print("\033[2J\033[H", end="")  # clear screen

            render_signals(ens, last_row, now_utc)
            render_chart(df, path, tf_label)
            render_news(news_feed, sent_state)
            render_tracker(pred_logger)

            mins_left = tf_minutes - (now_utc.minute % tf_minutes or tf_minutes)
            print(f"{'─'*52}")
            print(f"  TF: {tf_label}  │  Bar closes ~{mins_left} min  "
                  f"│  Refresh: {refresh_s}s  │  Ctrl+C to stop")
            print(f"{'═'*52}")
            print(f"{DIM}HONEST CEILING ~46-52% directional accuracy. "
                  f"Not financial advice.{RST}")

        except Exception as e:
            log.error("Main loop error: %s", e, exc_info=True)

        if once:
            break
        time.sleep(refresh_s)


if __name__ == "__main__":
    once   = "--once" in sys.argv
    ref    = REFRESH_S
    tf_key = DEFAULT_TF
    for a in sys.argv:
        if a.startswith("--refresh="):
            ref = max(15, int(a.split("=", 1)[1]))
        elif a.startswith("--tf="):
            k = a.split("=", 1)[1]
            if k in TF_CONFIG:
                tf_key = k
            else:
                print(f"Unknown timeframe '{k}'. Valid: {list(TF_CONFIG)}")
                sys.exit(1)
    try:
        run(once=once, refresh_s=ref, tf_key=tf_key)
    except KeyboardInterrupt:
        print("\nStopped.")

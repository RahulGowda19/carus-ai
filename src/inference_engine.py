"""
inference_engine.py — Stateful InferenceEngine class.

Extracted from inference.py so both the CLI and the FastAPI server
can share a single inference object without code duplication.

The original `inference.py` CLI is untouched — it still works
by importing `run()` as before.
"""

from __future__ import annotations

import logging
import os
import sys
import uuid
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from features import add_features, FEATURE_COLS
from news_feed import get_feed
from llm_sentiment import SentimentManager
from ensemble import combine
from xgb_model import load_xgb_model
from stat_forecast import get_forecaster, REFIT_BARS
import symbols as sym

log = logging.getLogger("carus.engine")

CLASSES = ["DOWN", "UP"]
WINDOW = 60

TF_CONFIG = {
    "5m":  {"interval": "5m",  "period": "60d",  "minutes": 5,  "label": "5-min"},
    "15m": {"interval": "15m", "period": "60d",  "minutes": 15, "label": "15-min"},
    "30m": {"interval": "30m", "period": "60d",  "minutes": 30, "label": "30-min"},
    "1h":  {"interval": "1h",  "period": "150d", "minutes": 60, "label": "1-hour"},
}


class InferenceEngine:
    """
    Singleton-safe inference engine.

    Lifecycle:
      - __init__  → starts news feed + LLM sentiment threads
      - run_inference(symbol_key, tf_key) → returns a result dict
        that api_server.py converts to a SignalResponse Pydantic model.
    """

    def __init__(self, symbol_key: str = "XAUUSD"):
        self._model = None
        self._scaler = None
        self._symbol_key = symbol_key
        self.model_ready = False
        self.last_data_utc: str | None = None

        # Start auxiliary services
        log.info("Starting news feed…")
        self._news_feed = get_feed(poll_s=60)

        log.info("Starting LLM sentiment manager…")
        self.sentiment_mgr = SentimentManager(news_feed=self._news_feed)
        self.sentiment_mgr.start()

        # Pre-load model artifacts
        self._load_artifacts()

    # ── model loading ─────────────────────────────────────────────────────────

    def _load_artifacts(self):
        """Load ML model + scaler. Logs on failure but does not raise."""
        try:
            s = sym.get(self._symbol_key)
            if os.path.exists(s.xgb_path):
                self._model = load_xgb_model(s.xgb_path)
                log.info("Loaded XGBoost model: %s", s.xgb_path)
            else:
                import tensorflow as tf
                self._model = tf.keras.models.load_model(s.keras_best_path, compile=False)
                log.info("Loaded Keras model: %s", s.keras_best_path)

            import joblib
            self._scaler = joblib.load(s.scaler_path)

            with open(s.features_txt) as f:
                saved = f.read().splitlines()
            if saved != FEATURE_COLS:
                raise RuntimeError(
                    "features.txt mismatch — retrain: python src/train_xgb.py"
                )
            self.model_ready = True
        except Exception as exc:
            log.error("Model load failed: %s", exc)
            self.model_ready = False

    # ── data helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _normalize(df):
        import pandas as pd
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index()
        df.columns = [c.lower() for c in df.columns]
        for old, new in (("date", "time"), ("datetime", "time")):
            if old in df.columns:
                df = df.rename(columns={old: new})
        return df[["time", "open", "high", "low", "close", "volume"]].dropna()

    def _fetch_tf(self, symbol_key: str, tf_key: str):
        import yfinance as yf
        cfg = TF_CONFIG[tf_key]
        s = sym.get(symbol_key)
        df = yf.download(s.ticker, interval=cfg["interval"], period=cfg["period"], progress=False)
        return self._normalize(df) if not df.empty else None

    # ── forecast path ─────────────────────────────────────────────────────────

    @staticmethod
    def _project_candle(pred, conviction, price, band):
        strength = max(0.0, min(1.0, (conviction - 1 / 3) / (2 / 3)))
        move = price * band * (0.4 + 1.4 * strength)
        wick = price * band * 0.6
        if pred == "UP":
            o, c2 = price, price + move
            return o, c2 + wick, o - wick * 0.4, c2
        if pred == "DOWN":
            o, c2 = price, price - move
            return o, o + wick * 0.4, c2 - wick, c2
        return price, price + wick, price - wick, price

    def _forecast_path(self, df_raw, tf_minutes, steps=10, cnn_probs=None):
        from datetime import timedelta
        close_vals = df_raw["close"].values
        last_price = float(close_vals[-1])
        import pandas as pd
        last_time = pd.to_datetime(df_raw["time"].iloc[-1])

        sf = get_forecaster()
        sf.fit(close_vals)
        arima_prices, ci_lo, ci_hi = sf.forecast_prices(steps)
        garch_vols = sf.forecast_volatility(steps)

        if cnn_probs is None:
            df_f = add_features(df_raw.copy())
            if len(df_f) >= WINDOW:
                seq = df_f[FEATURE_COLS].tail(WINDOW).values
                seq_s = self._scaler.transform(seq).reshape(1, WINDOW, len(FEATURE_COLS))
                cnn_probs = self._model.predict(seq_s, verbose=0)[0]
            else:
                cnn_probs = np.array([0.5, 0.5])

        cnn_idx = int(np.argmax(cnn_probs))
        cnn_pred = CLASSES[cnn_idx]
        raw_conf = float(cnn_probs[cnn_idx])

        path = []
        for s_idx in range(steps):
            target_price = float(arima_prices[s_idx])
            vol = float(garch_vols[s_idx])
            disc_conf = raw_conf * (0.90 ** s_idx)
            t = last_time + timedelta(minutes=tf_minutes * (s_idx + 1))
            o, h, lo, c2 = self._project_candle(cnn_pred, raw_conf, target_price, vol)
            path.append({
                "o": o, "h": h, "l": lo, "c": c2,
                "pred": cnn_pred,
                "conf": disc_conf, "raw_conf": raw_conf, "probs": cnn_probs,
                "time": t, "step": s_idx + 1,
                "arima_price": target_price,
                "ci_lo": float(ci_lo[s_idx]),
                "ci_hi": float(ci_hi[s_idx]),
                "garch_vol": vol,
            })
        return path

    # ── main inference call ───────────────────────────────────────────────────

    def run_inference(
        self,
        symbol_key: str = "XAUUSD",
        tf_key: str = "1h",
        forecast_steps: int = 10,
    ) -> dict:
        """
        Run the full pipeline for one symbol/timeframe.

        Returns a dict with keys:
          price, ensemble, last_row, forecast_path, stat_forecast, pred_id
        """
        if not self.model_ready:
            self._load_artifacts()
            if not self.model_ready:
                raise RuntimeError("Model not loaded — check logs for load errors")

        if symbol_key not in sym.keys():
            raise ValueError(f"Unknown symbol '{symbol_key}'. Available: {sym.keys()}")
        if tf_key not in TF_CONFIG:
            raise ValueError(f"Unknown timeframe '{tf_key}'. Available: {list(TF_CONFIG)}")

        cfg = TF_CONFIG[tf_key]
        df = self._fetch_tf(symbol_key, tf_key)
        if df is None or len(df) < WINDOW + 10:
            raise RuntimeError("Insufficient market data — market may be closed or rate-limited")

        df_feat = add_features(df)
        if len(df_feat) < WINDOW:
            raise RuntimeError("Not enough feature rows after indicator calculation")

        seq = df_feat[FEATURE_COLS].tail(WINDOW).values
        seq_s = self._scaler.transform(seq).reshape(1, WINDOW, len(FEATURE_COLS))
        cnn_probs = self._model.predict(seq_s, verbose=0)[0]

        price = float(df_feat["close"].iloc[-1])
        last_row = df_feat.iloc[-1].to_dict()
        now_utc = datetime.now(timezone.utc)
        self.last_data_utc = now_utc.isoformat()

        # Update LLM sentiment context
        self.sentiment_mgr.update_market({
            "price": f"{price:,.2f}",
            "rsi":   f"{last_row.get('rsi', 0):.1f}",
            "adx":   f"{last_row.get('adx', 0):.1f}",
            "atr_pct": last_row.get("atr_pct", 0.005),
            "in_bull_ob": bool(last_row.get("in_bull_ob", 0)),
            "in_bear_ob": bool(last_row.get("in_bear_ob", 0)),
            "bull_fvg": bool(last_row.get("bull_fvg_active", 0)),
            "bear_fvg": bool(last_row.get("bear_fvg_active", 0)),
            "dist_res": last_row.get("dist_resistance_pct", 0.01) or 0.01,
            "dist_sup": last_row.get("dist_support_pct", 0.01) or 0.01,
            "cnn_signal": CLASSES[int(np.argmax(cnn_probs))],
            "cnn_conf": float(np.max(cnn_probs)) * 100,
            "fast_sentiment": self.sentiment_mgr.state["fast"].get("sentiment", "neutral"),
            "fast_conf": self.sentiment_mgr.state["fast"].get("confidence", 0.5),
            "fast_driver": self.sentiment_mgr.state["fast"].get("key_driver", "—"),
        })

        sent_state = self.sentiment_mgr.get()
        ensemble = combine(cnn_probs, last_row, sent_state)
        path = self._forecast_path(df, cfg["minutes"], steps=forecast_steps, cnn_probs=cnn_probs)

        # Statistical forecast metadata
        sf = get_forecaster()
        sf_status: dict = {}
        if sf.is_fitted:
            st = sf.status_dict()
            sf_status = {
                "fitted": True,
                "arima_order": str(st.get("arima_order", "?")),
                "garch_order": str(st.get("garch_order", "?")),
                "hist_vol_pct": st.get("hist_vol_pct"),
                "refit_in_bars": REFIT_BARS - st.get("bars_since_fit", 0),
            }
        else:
            sf_status = {"fitted": False}

        pred_id = str(uuid.uuid4())[:8]

        return {
            "price": price,
            "ensemble": ensemble,
            "last_row": last_row,
            "forecast_path": path,
            "stat_forecast": sf_status,
            "pred_id": pred_id,
            "timestamp_utc": now_utc,
        }

"""
Self-trainer: prediction logging + incremental CNN-LSTM retraining.

Every prediction is logged to logs/predictions.jsonl.
After each candle closes (detected by polling price), the actual outcome
is recorded. When >= RETRAIN_THRESHOLD new outcomes accumulate, the
CNN-LSTM is fine-tuned on recent history (low LR, few epochs).

This is the honest maximum of "self-training": the neural network
actually updates its weights from live outcome data.
LLMs (Ollama) cannot be fine-tuned this way — only their prompt context
is updated (handled in llm_sentiment.py).
"""

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone, timedelta

import numpy as np

log = logging.getLogger(__name__)

LOG_PATH = "logs/predictions.jsonl"
RETRAIN_THRESHOLD = 40   # trigger retraining after this many new outcomes
RETRAIN_LR = 1e-4        # fine-tune learning rate (much lower than initial)
RETRAIN_EPOCHS = 3       # short — just nudge weights, don't overfit


class PredictionLogger:
    """Thread-safe logger for predictions and their eventual outcomes."""

    def __init__(self, path=LOG_PATH):
        self._path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._lock = threading.Lock()
        self._pending: dict[str, dict] = {}   # id → entry awaiting outcome
        self._new_outcomes = 0

    def log_prediction(self, pred_id: str, timestamp: str, direction: str,
                       probs: list, price: float, features_summary: dict):
        entry = {
            "id": pred_id,
            "timestamp": timestamp,
            "direction": direction,
            "probs": probs,
            "price_at_pred": price,
            "features": features_summary,
            "actual": None,
            "correct": None,
        }
        with self._lock:
            self._pending[pred_id] = entry

    def record_outcome(self, pred_id: str, actual_direction: str,
                       price_at_close: float):
        with self._lock:
            if pred_id not in self._pending:
                return
            entry = self._pending.pop(pred_id)
        entry["actual"] = actual_direction
        entry["price_change_pct"] = (
            (price_at_close - entry["price_at_pred"]) / entry["price_at_pred"]
        ) * 100
        entry["correct"] = entry["direction"] == actual_direction
        self._append(entry)
        with self._lock:
            self._new_outcomes += 1
        if entry["correct"] is False:
            log.info("Outcome logged — WRONG: predicted %s, got %s",
                     entry["direction"], actual_direction)

    def needs_retrain(self) -> bool:
        with self._lock:
            return self._new_outcomes >= RETRAIN_THRESHOLD

    def reset_retrain_counter(self):
        with self._lock:
            self._new_outcomes = 0

    def recent_accuracy(self, n=50) -> float:
        entries = self._load_recent(n)
        if not entries:
            return float("nan")
        correct = sum(1 for e in entries if e.get("correct"))
        return correct / len(entries)

    def _append(self, entry: dict):
        with self._lock:
            with open(self._path, "a") as f:
                f.write(json.dumps(entry) + "\n")

    def _load_recent(self, n: int) -> list:
        if not os.path.exists(self._path):
            return []
        lines = []
        with open(self._path) as f:
            for line in f:
                try:
                    lines.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return [e for e in lines[-n:] if e.get("actual") is not None]


class IncrementalTrainer:
    """
    Watches the PredictionLogger and triggers fine-tuning when enough
    new outcomes have accumulated.
    Runs in a background thread so it never blocks inference.
    """

    def __init__(self, logger: PredictionLogger, check_interval_s=300):
        self._logger = logger
        self._interval = check_interval_s
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._running = False
        self._last_retrain: datetime | None = None

    def start(self):
        self._running = True
        self._thread.start()
        log.info("IncrementalTrainer started — checking every %ds",
                 self._interval)

    def stop(self):
        self._running = False

    def _run(self):
        while self._running:
            time.sleep(self._interval)
            if self._logger.needs_retrain():
                self._do_retrain()

    def _do_retrain(self):
        log.info("IncrementalTrainer: triggering fine-tune...")
        try:
            import tensorflow as tf
            import joblib
            import sys
            sys.path.append(os.path.dirname(__file__))
            from features import add_features, FEATURE_COLS
            from preprocessing import label_data, create_sequences
            import pandas as pd

            # Load the recent data file (h1 is the base; 15m if available).
            data_path = (
                "data/xauusd_15m.csv" if os.path.exists("data/xauusd_15m.csv")
                else "data/xauusd_h1.csv"
            )
            df_raw = pd.read_csv(data_path)
            df_feat = add_features(df_raw)
            df_labeled = label_data(df_feat)

            # Use only the most recent 2000 bars for fine-tuning (recent regime).
            df_labeled = df_labeled.tail(2000).reset_index(drop=True)
            X, y, _ = create_sequences(df_labeled, window_size=60)
            if len(X) < 100:
                log.warning("Not enough sequences for fine-tune (%d)", len(X))
                return

            scaler = joblib.load("processed_data/scaler.pkl")
            X_scaled = scaler.transform(
                X.reshape(-1, X.shape[-1])
            ).reshape(X.shape)

            model = tf.keras.models.load_model("models/best_model.keras")
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=RETRAIN_LR),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )
            model.fit(X_scaled, y, epochs=RETRAIN_EPOCHS, batch_size=32,
                      verbose=0, shuffle=False)
            model.save("models/best_model.keras")
            self._last_retrain = datetime.now(timezone.utc)
            self._logger.reset_retrain_counter()
            log.info("Fine-tune complete. Last retrain: %s",
                     self._last_retrain.isoformat())
        except Exception as e:
            log.error("Fine-tune failed: %s", e)


_logger: PredictionLogger | None = None
_trainer: IncrementalTrainer | None = None


def get_logger() -> PredictionLogger:
    global _logger
    if _logger is None:
        _logger = PredictionLogger()
    return _logger


def get_trainer() -> IncrementalTrainer:
    global _trainer, _logger
    if _logger is None:
        _logger = PredictionLogger()
    if _trainer is None:
        _trainer = IncrementalTrainer(_logger)
        _trainer.start()
    return _trainer

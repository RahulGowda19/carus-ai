"""
XGBoost model wrapper for direction classification (multi-symbol).

Why XGBoost instead of CNN-LSTM:
  - Only ~4,500 training samples — too few for LSTM to generalise
  - Tabular features (RSI, ADX, OB flags…) suit tree models naturally
  - XGBoost handles class imbalance via scale_pos_weight
  - Training takes seconds, not hours

Feature extraction: each 60-bar sequence → flat vector of:
  - Last 5 bars raw features  (5 × 44 = 220)
  - Window mean               (44)
  - Window std                (44)
  - Trend: last - first bar   (44)
  Total: 352 features per sample
"""

import numpy as np
import joblib
import os

N_LAST_BARS = 5


def extract_features(X_3d: np.ndarray) -> np.ndarray:
    """Convert (N, window, n_feat) → (N, flat_features)."""
    last_n  = X_3d[:, -N_LAST_BARS:, :].reshape(X_3d.shape[0], -1)
    mean_f  = X_3d.mean(axis=1)
    std_f   = X_3d.std(axis=1)
    trend_f = X_3d[:, -1, :] - X_3d[:, 0, :]
    return np.concatenate([last_n, mean_f, std_f, trend_f], axis=1)


class XGBWrapper:
    """Wraps XGBClassifier to match Keras model.predict() interface."""

    def __init__(self, model):
        self._model = model

    def predict(self, X_3d, verbose=0) -> np.ndarray:
        """Input: (N, window, n_feat) → Output: (N, 2) probabilities."""
        flat = extract_features(X_3d)
        return self._model.predict_proba(flat)

    def summary(self):
        m = self._model
        print(f"XGBoost  n_estimators={m.n_estimators}  "
              f"max_depth={m.max_depth}  lr={m.learning_rate}")


def load_xgb_model(path: str) -> XGBWrapper:
    model = joblib.load(path)
    return XGBWrapper(model)


# Legacy paths kept only for tests / one-off scripts that import them.
# Production code uses symbols.Symbol.xgb_path / keras_best_path instead.
XGB_PATH   = "models/xgb_model.pkl"
KERAS_PATH = "models/best_model.keras"

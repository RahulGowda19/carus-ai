import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from features import FEATURE_COLS
import symbols as sym

# Binary: 0 = DOWN, 1 = UP  (SIDEWAYS rows are dropped)
CLASSES = ["DOWN", "UP"]


def label_data(df, vol_coef=0.5, vol_window=50):
    """
    Binary labeling: UP (1) or DOWN (0).
    SIDEWAYS rows (within the volatility band) are dropped entirely.
    """
    df = df.copy()
    df["future_close"] = df["close"].shift(-1)
    df["change"] = (df["future_close"] - df["close"]) / df["close"]

    rolling_vol = df["returns"].rolling(window=vol_window).std()
    df["dyn_thresh"] = (rolling_vol * vol_coef).fillna(
        df["returns"].std() * vol_coef
    )

    df["label"] = np.where(
        df["change"] > df["dyn_thresh"],  1,   # UP
        np.where(
        df["change"] < -df["dyn_thresh"], 0,   # DOWN
        np.nan                                  # SIDEWAYS → drop
    ))

    df = df.dropna(subset=["label"]).reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    return df


def create_sequences(df, window_size=60):
    data   = df[FEATURE_COLS].values
    labels = df["label"].values
    X, y = [], []
    for i in range(window_size, len(data)):
        X.append(data[i - window_size : i])
        y.append(labels[i])
    return np.array(X), np.array(y, dtype=np.int64), FEATURE_COLS


def preprocess_and_save(symbol_key: str = None, window_size: int = 60):
    s = sym.get(symbol_key or sym.DEFAULT_SYMBOL)
    input_path = s.features_csv()
    print(f"[{s.display}] Loading data from {input_path}...")
    df = pd.read_csv(input_path)

    print(f"[{s.display}] Labeling data (binary: DOWN=0 / UP=1, SIDEWAYS dropped)...")
    df = label_data(df)
    dist = df["label"].value_counts().sort_index()
    print(f"[{s.display}] Label balance  DOWN/UP: {dist.to_dict()}")

    print(f"[{s.display}] Creating sequences from {len(FEATURE_COLS)} features...")
    X, y, feature_cols = create_sequences(df, window_size)

    n = len(X)
    train_end = int(n * 0.7)
    val_end   = int(n * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val,   y_val   = X[train_end:val_end], y[train_end:val_end]
    X_test,  y_test  = X[val_end:], y[val_end:]

    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, X_train.shape[-1]))

    def scale(X):
        shape = X.shape
        return scaler.transform(X.reshape(-1, shape[-1])).reshape(shape)

    X_train_s = scale(X_train)
    X_val_s   = scale(X_val)
    X_test_s  = scale(X_test)

    os.makedirs(s.processed_dir, exist_ok=True)
    np.save(s.npy("X_train"), X_train_s)
    np.save(s.npy("y_train"), y_train)
    np.save(s.npy("X_val"),   X_val_s)
    np.save(s.npy("y_val"),   y_val)
    np.save(s.npy("X_test"),  X_test_s)
    np.save(s.npy("y_test"),  y_test)

    joblib.dump(scaler, s.scaler_path)
    with open(s.features_txt, "w") as f:
        f.write("\n".join(feature_cols))

    print(f"[{s.display}] Preprocessing complete. "
          f"Train: {X_train_s.shape}  Val: {X_val_s.shape}  Test: {X_test_s.shape}")
    print(f"[{s.display}] Artifacts → {s.processed_dir}/")
    return X_train_s, y_train


if __name__ == "__main__":
    args = sys.argv[1:]
    targets = (sym.keys() if "--all" in args
               else [args[0].upper()] if args
               else [sym.DEFAULT_SYMBOL])
    for k in targets:
        try:
            preprocess_and_save(k)
        except Exception as e:
            print(f"[{k}] Error: {e}"); raise

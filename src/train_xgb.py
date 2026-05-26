"""
Train an XGBoost classifier on the preprocessed sequences.
Run: python src/train_xgb.py
Takes ~30 seconds on CPU.
"""

import numpy as np
import joblib
import os
import json
import sys
sys.path.append(os.path.dirname(__file__))

from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score
from xgb_model import extract_features, XGB_PATH


def train_xgb():
    print("Loading processed data...")
    X_train = np.load("processed_data/X_train.npy")
    y_train = np.load("processed_data/y_train.npy")
    X_val   = np.load("processed_data/X_val.npy")
    y_val   = np.load("processed_data/y_val.npy")
    X_test  = np.load("processed_data/X_test.npy")
    y_test  = np.load("processed_data/y_test.npy")

    print(f"Sequences : train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    # Flatten sequences to tabular feature vectors
    X_tr = extract_features(X_train)
    X_vl = extract_features(X_val)
    X_te = extract_features(X_test)
    print(f"XGB features per sample: {X_tr.shape[1]}")

    # Class weight via scale_pos_weight (XGBoost's equivalent)
    n_down = int((y_train == 0).sum())
    n_up   = int((y_train == 1).sum())
    spw    = n_down / n_up
    print(f"Label balance: DOWN={n_down}  UP={n_up}  scale_pos_weight={spw:.3f}")

    model = XGBClassifier(
        n_estimators=1000,
        max_depth=4,
        learning_rate=0.01,
        subsample=0.8,
        colsample_bytree=0.7,
        min_child_weight=5,
        gamma=0.1,
        scale_pos_weight=spw,
        eval_metric="logloss",
        early_stopping_rounds=50,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )

    print("Training XGBoost...")
    model.fit(
        X_tr, y_train,
        eval_set=[(X_vl, y_val)],
        verbose=100,
    )

    print(f"\nBest iteration: {model.best_iteration}")

    # Validation metrics
    y_val_pred = model.predict(X_vl)
    val_acc    = accuracy_score(y_val, y_val_pred)
    print(f"\nVal accuracy : {val_acc:.4f}")
    print(classification_report(y_val, y_val_pred, target_names=["DOWN", "UP"]))

    # Test metrics
    y_te_pred = model.predict(X_te)
    test_acc  = accuracy_score(y_test, y_te_pred)
    print(f"Test accuracy: {test_acc:.4f}")
    print(classification_report(y_test, y_te_pred, target_names=["DOWN", "UP"]))

    # Save
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, XGB_PATH)
    print(f"\nModel saved → {XGB_PATH}")

    results = {
        "val_accuracy":  val_acc,
        "test_accuracy": test_acc,
        "best_iteration": int(model.best_iteration),
        "n_features": X_tr.shape[1],
    }
    with open("results/xgb_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Metrics saved → results/xgb_metrics.json")


if __name__ == "__main__":
    train_xgb()

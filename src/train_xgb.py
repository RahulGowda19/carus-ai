"""
Train an XGBoost classifier on the preprocessed sequences for a given symbol.
Run:
  python src/train_xgb.py              # default: XAUUSD
  python src/train_xgb.py NIFTY50
  python src/train_xgb.py --all
"""

import numpy as np
import joblib
import os
import json
import sys

sys.path.insert(0, os.path.dirname(__file__))

from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score
from xgb_model import extract_features
import symbols as sym


def train_xgb(symbol_key: str = None):
    s = sym.get(symbol_key or sym.DEFAULT_SYMBOL)
    print(f"[{s.display}] Loading processed data...")
    X_train = np.load(s.npy("X_train"))
    y_train = np.load(s.npy("y_train"))
    X_val   = np.load(s.npy("X_val"))
    y_val   = np.load(s.npy("y_val"))
    X_test  = np.load(s.npy("X_test"))
    y_test  = np.load(s.npy("y_test"))

    print(f"[{s.display}] Sequences : train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    X_tr = extract_features(X_train)
    X_vl = extract_features(X_val)
    X_te = extract_features(X_test)
    print(f"[{s.display}] XGB features per sample: {X_tr.shape[1]}")

    n_down = int((y_train == 0).sum())
    n_up   = int((y_train == 1).sum())
    spw    = n_down / max(n_up, 1)
    print(f"[{s.display}] Label balance: DOWN={n_down}  UP={n_up}  scale_pos_weight={spw:.3f}")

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

    print(f"[{s.display}] Training XGBoost...")
    model.fit(
        X_tr, y_train,
        eval_set=[(X_vl, y_val)],
        verbose=100,
    )

    print(f"[{s.display}] Best iteration: {model.best_iteration}")

    y_val_pred = model.predict(X_vl)
    val_acc    = accuracy_score(y_val, y_val_pred)
    print(f"[{s.display}] Val accuracy : {val_acc:.4f}")
    print(classification_report(y_val, y_val_pred, target_names=["DOWN", "UP"]))

    y_te_pred = model.predict(X_te)
    test_acc  = accuracy_score(y_test, y_te_pred)
    print(f"[{s.display}] Test accuracy: {test_acc:.4f}")
    print(classification_report(y_test, y_te_pred, target_names=["DOWN", "UP"]))

    os.makedirs(s.models_dir, exist_ok=True)
    joblib.dump(model, s.xgb_path)
    print(f"[{s.display}] Model saved → {s.xgb_path}")

    results_dir = os.path.join("results", s.key)
    os.makedirs(results_dir, exist_ok=True)
    results = {
        "val_accuracy":   val_acc,
        "test_accuracy":  test_acc,
        "best_iteration": int(model.best_iteration),
        "n_features":     X_tr.shape[1],
    }
    with open(os.path.join(results_dir, "xgb_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[{s.display}] Metrics → {results_dir}/xgb_metrics.json")


if __name__ == "__main__":
    args = sys.argv[1:]
    targets = (sym.keys() if "--all" in args
               else [args[0].upper()] if args
               else [sym.DEFAULT_SYMBOL])
    for k in targets:
        train_xgb(k)

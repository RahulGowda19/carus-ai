"""
Train the UNIVERSAL direction model.

One XGBoost classifier over the pooled, stationary-feature sequences from
universe.BASKET. Because the features are scale-invariant, this single model
serves predictions for ANY ticker (Indian or foreign) at inference time.

Run:
  python src/train_universal.py            # build pooled data (cached) + train
  python src/train_universal.py --rebuild  # re-fetch + rebuild pooled data first
"""

import os
import sys
import json

import numpy as np
import joblib
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report

sys.path.insert(0, os.path.dirname(__file__))
import universe as U
from xgb_model import extract_features


def _have_pooled() -> bool:
    return all(os.path.exists(U.npy(n)) for n in
               ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test"))


def train(rebuild: bool = False):
    if rebuild or not _have_pooled():
        print("Building pooled dataset (this fetches the basket)...")
        U.build_pooled_dataset(force=rebuild)

    print("Loading pooled arrays...")
    X_train = np.load(U.npy("X_train")); y_train = np.load(U.npy("y_train"))
    X_val   = np.load(U.npy("X_val"));   y_val   = np.load(U.npy("y_val"))
    X_test  = np.load(U.npy("X_test"));  y_test  = np.load(U.npy("y_test"))
    print(f"  train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    X_tr = extract_features(X_train)
    X_vl = extract_features(X_val)
    X_te = extract_features(X_test)
    print(f"  flat features/sample: {X_tr.shape[1]}")

    n_down = int((y_train == 0).sum())
    n_up   = int((y_train == 1).sum())
    spw    = n_down / max(n_up, 1)
    print(f"  balance DOWN={n_down} UP={n_up}  scale_pos_weight={spw:.3f}")

    model = XGBClassifier(
        n_estimators=2000,
        max_depth=5,
        learning_rate=0.01,
        subsample=0.8,
        colsample_bytree=0.7,
        min_child_weight=5,
        gamma=0.1,
        scale_pos_weight=spw,
        eval_metric="logloss",
        early_stopping_rounds=60,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )

    print("Training XGBoost (universal)...")
    model.fit(X_tr, y_train, eval_set=[(X_vl, y_val)], verbose=200)
    print(f"  best_iteration={model.best_iteration}")

    val_acc  = accuracy_score(y_val,  model.predict(X_vl))
    test_acc = accuracy_score(y_test, model.predict(X_te))
    print(f"\n  Val  accuracy: {val_acc:.4f}")
    print(f"  Test accuracy: {test_acc:.4f}")
    print(classification_report(y_test, model.predict(X_te),
                                target_names=["DOWN", "UP"]))

    os.makedirs(U.MODELS_DIR, exist_ok=True)
    joblib.dump(model, U.XGB_PATH)
    print(f"  Model -> {U.XGB_PATH}")

    results_dir = os.path.join("results", U.KEY)
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "metrics.json"), "w") as f:
        json.dump({
            "val_accuracy": float(val_acc),
            "test_accuracy": float(test_acc),
            "best_iteration": int(model.best_iteration),
            "n_features": int(X_tr.shape[1]),
            "n_train": int(len(X_train)),
            "basket_size": len(U.BASKET),
        }, f, indent=2)
    print(f"  Metrics -> {results_dir}/metrics.json")


if __name__ == "__main__":
    train(rebuild="--rebuild" in sys.argv)

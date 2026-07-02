import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import json

from xgb_model import load_xgb_model
import symbols as sym


def evaluate(symbol_key: str = None):
    s = sym.get(symbol_key or sym.DEFAULT_SYMBOL)
    print(f"[{s.display}] Loading test data...")
    X_test = np.load(s.npy("X_test"))
    y_test = np.load(s.npy("y_test"))

    print(f"[{s.display}] Loading model...")
    if os.path.exists(s.xgb_path):
        model = load_xgb_model(s.xgb_path)
        print(f"  Using XGBoost ({s.xgb_path})")
    else:
        import tensorflow as tf
        model = tf.keras.models.load_model(s.keras_best_path, compile=False)
        print(f"  Using Keras ({s.keras_best_path})")

    print(f"[{s.display}] Generating predictions...")
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    acc    = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["DOWN", "UP"],
                                   output_dict=True, zero_division=0)
    cm     = confusion_matrix(y_test, y_pred)

    print(f"\n[{s.display}] Accuracy: {acc:.4f}")
    print(f"\n[{s.display}] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["DOWN", "UP"],
                                zero_division=0))

    results_dir = os.path.join("results", s.key)
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "metrics.json"), "w") as f:
        json.dump({"accuracy": acc, "classification_report": report}, f, indent=4)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["DOWN", "UP"], yticklabels=["DOWN", "UP"])
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title(f"{s.display} Confusion Matrix")
    plt.savefig(os.path.join(results_dir, "confusion_matrix.png"))
    plt.close()
    print(f"[{s.display}] Confusion matrix → {results_dir}/confusion_matrix.png")

    plt.figure(figsize=(10, 6))
    plt.hist(np.max(y_pred_probs, axis=1), bins=50)
    plt.title(f"{s.display} Prediction Confidence Distribution")
    plt.xlabel("Confidence"); plt.ylabel("Count")
    plt.savefig(os.path.join(results_dir, "confidence_dist.png"))
    plt.close()
    print(f"[{s.display}] Confidence distribution → {results_dir}/confidence_dist.png")


if __name__ == "__main__":
    args = sys.argv[1:]
    targets = (sym.keys() if "--all" in args
               else [args[0].upper()] if args
               else [sym.DEFAULT_SYMBOL])
    for k in targets:
        try:
            evaluate(k)
        except Exception as e:
            print(f"[{k}] Error during evaluation: {e}")
            raise

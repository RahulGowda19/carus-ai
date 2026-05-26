import numpy as np
import sys, os
sys.path.append(os.path.dirname(__file__))

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import json

from xgb_model import load_xgb_model, XGB_PATH, KERAS_PATH


def evaluate():
    print("Loading test data...")
    X_test = np.load("processed_data/X_test.npy")
    y_test = np.load("processed_data/y_test.npy")

    print("Loading model...")
    if os.path.exists(XGB_PATH):
        model = load_xgb_model(XGB_PATH)
        print(f"  Using XGBoost ({XGB_PATH})")
    else:
        import tensorflow as tf
        model = tf.keras.models.load_model(KERAS_PATH, compile=False)
        print(f"  Using Keras ({KERAS_PATH})")

    print("Generating predictions...")
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    acc    = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["DOWN", "UP"],
                                   output_dict=True, zero_division=0)
    cm     = confusion_matrix(y_test, y_pred)

    print(f"\nAccuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["DOWN", "UP"],
                                zero_division=0))

    os.makedirs("results", exist_ok=True)
    with open("results/metrics.json", "w") as f:
        json.dump({"accuracy": acc, "classification_report": report}, f, indent=4)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["DOWN", "UP"], yticklabels=["DOWN", "UP"])
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.savefig("results/confusion_matrix.png")
    print("Confusion matrix saved to results/confusion_matrix.png")

    plt.figure(figsize=(10, 6))
    plt.hist(np.max(y_pred_probs, axis=1), bins=50)
    plt.title("Prediction Confidence Distribution")
    plt.xlabel("Confidence"); plt.ylabel("Count")
    plt.savefig("results/confidence_dist.png")
    print("Confidence distribution saved to results/confidence_dist.png")


if __name__ == "__main__":
    try:
        evaluate()
    except Exception as e:
        print(f"Error during evaluation: {e}")
        raise

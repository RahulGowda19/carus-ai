import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt
import os
import json
import sys

sys.path.insert(0, os.path.dirname(__file__))
from model import build_model
import symbols as sym


def train(symbol_key: str = None):
    s = sym.get(symbol_key or sym.DEFAULT_SYMBOL)
    print(f"[{s.display}] Loading processed data...")
    X_train = np.load(s.npy("X_train"))
    y_train = np.load(s.npy("y_train"))
    X_val   = np.load(s.npy("X_val"))
    y_val   = np.load(s.npy("y_val"))

    print(f"[{s.display}] X_train shape : {X_train.shape}")
    vals, counts = np.unique(y_train, return_counts=True)
    label_dist = dict(zip(vals.tolist(), counts.tolist()))
    print(f"[{s.display}] Label balance : {label_dist}")

    n_total = len(y_train)
    n_classes = 2
    class_weight = {
        int(v): float(n_total / (n_classes * c))
        for v, c in zip(vals, counts)
    }
    print(f"[{s.display}] Class weights : {class_weight}")

    input_shape = (X_train.shape[1], X_train.shape[2])
    model = build_model(input_shape, num_classes=2)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    os.makedirs(s.models_dir, exist_ok=True)
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=30,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=10, min_lr=1e-6, verbose=1),
        ModelCheckpoint(s.keras_best_path, monitor="val_loss",
                        save_best_only=True, verbose=0),
    ]

    print(f"[{s.display}] Starting training (binary DOWN/UP, cross-entropy + class weights)...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=150,
        batch_size=64,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    model.save(s.keras_final_path)
    print(f"[{s.display}] Model saved to {s.models_dir}/")

    # Plots
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"],     label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.title(f"{s.display} Loss"); plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history["accuracy"],     label="Train Acc")
    plt.plot(history.history["val_accuracy"], label="Val Acc")
    plt.title(f"{s.display} Accuracy"); plt.legend()
    results_dir = os.path.join("results", s.key)
    os.makedirs(results_dir, exist_ok=True)
    plt.savefig(os.path.join(results_dir, "training_history.png"))
    plt.close()
    print(f"[{s.display}] Training history → {results_dir}/training_history.png")

    with open(os.path.join(results_dir, "history.json"), "w") as f:
        json.dump({k: [float(v) for v in vs]
                   for k, vs in history.history.items()}, f)


if __name__ == "__main__":
    args = sys.argv[1:]
    targets = (sym.keys() if "--all" in args
               else [args[0].upper()] if args
               else [sym.DEFAULT_SYMBOL])
    for k in targets:
        train(k)

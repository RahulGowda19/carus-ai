import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt
import os
import json
import sys
sys.path.append(os.path.dirname(__file__))
from model import build_model


def train():
    print("Loading processed data...")
    X_train = np.load("processed_data/X_train.npy")
    y_train = np.load("processed_data/y_train.npy")
    X_val   = np.load("processed_data/X_val.npy")
    y_val   = np.load("processed_data/y_val.npy")

    print(f"X_train shape : {X_train.shape}")
    vals, counts = np.unique(y_train, return_counts=True)
    label_dist = dict(zip(vals.tolist(), counts.tolist()))
    print(f"Label balance : {label_dist}")

    # Class weights — force model to learn minority class (DOWN)
    n_total = len(y_train)
    n_classes = 2
    class_weight = {
        int(v): float(n_total / (n_classes * c))
        for v, c in zip(vals, counts)
    }
    print(f"Class weights : {class_weight}")

    input_shape = (X_train.shape[1], X_train.shape[2])
    model = build_model(input_shape, num_classes=2)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    os.makedirs("models", exist_ok=True)
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=30,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=10, min_lr=1e-6, verbose=1),
        ModelCheckpoint("models/best_model.keras", monitor="val_loss",
                        save_best_only=True, verbose=0),
    ]

    print("Starting training (binary: DOWN=0 / UP=1, cross-entropy + class weights)...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=150,
        batch_size=64,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    model.save("models/final_model.keras")
    print("Model saved to models/")

    # Plots
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"],     label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.title("Loss"); plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history["accuracy"],     label="Train Acc")
    plt.plot(history.history["val_accuracy"], label="Val Acc")
    plt.title("Accuracy"); plt.legend()
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/training_history.png")
    print("Training history saved to results/training_history.png")

    with open("results/history.json", "w") as f:
        json.dump({k: [float(v) for v in vs]
                   for k, vs in history.history.items()}, f)


if __name__ == "__main__":
    train()

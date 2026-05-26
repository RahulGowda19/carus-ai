import tensorflow as tf
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, LSTM, Dense, Dropout,
    BatchNormalization, Input,
)


def build_model(input_shape, num_classes=2):
    """
    Lightweight CNN → LSTM → Dense for binary UP/DOWN classification.

    Deliberately small: ~4,500 training samples can't support a deep network.
    Removed L2 regularization, reduced filters/units, dropped attention.
    num_classes=2: output is [P(DOWN), P(UP)] via softmax.
    """
    inp = Input(shape=input_shape)

    # CNN — local candlestick micro-patterns
    x = Conv1D(32, 3, padding="same", activation="relu")(inp)
    x = BatchNormalization()(x)
    x = Conv1D(64, 3, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.2)(x)

    # LSTM — temporal sequence memory
    x = LSTM(64, dropout=0.2, recurrent_dropout=0.1)(x)

    # Classifier head
    x = Dense(32, activation="relu")(x)
    x = Dropout(0.25)(x)

    out = Dense(num_classes, activation="softmax")(x)  # [P(DOWN), P(UP)]

    return tf.keras.Model(inp, out)


if __name__ == "__main__":
    model = build_model(input_shape=(60, 44))
    model.summary()

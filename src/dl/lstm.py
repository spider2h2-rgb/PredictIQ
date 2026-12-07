"""PHASE 2 STEP 6: Long Short-Term Memory (LSTM) Architecture for RUL Regression."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_lstm_model(
    window_size: int,
    n_features: int,
    lstm_units: tuple[int, ...] = (64, 32),
    dense_units: int = 32,
    dropout_rate: float = 0.2,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Build and compile a stacked LSTM regressor for sequential RUL estimation."""
    inputs = keras.Input(shape=(window_size, n_features), name="sensor_sequence")
    x = inputs

    n_lstm_layers = len(lstm_units)
    for idx, units in enumerate(lstm_units, start=1):
        return_sequences = idx < n_lstm_layers
        x = layers.LSTM(
            units,
            return_sequences=return_sequences,
            name=f"lstm_{idx}",
        )(x)
        if dropout_rate > 0.0:
            x = layers.Dropout(dropout_rate, name=f"dropout_{idx}")(x)

    x = layers.Dense(dense_units, activation="relu", name="dense_head")(x)
    outputs = layers.Dense(1, activation="linear", name="rul_output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="PredictIQ_LSTM")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model

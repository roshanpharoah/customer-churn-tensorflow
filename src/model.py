"""TensorFlow/Keras model definition, metrics, and threshold utilities."""

from __future__ import annotations

import contextlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data import PROJECT_ROOT, RANDOM_STATE

MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODEL_DIR / "churn_model.keras"
DEFAULT_METADATA_PATH = MODEL_DIR / "model_metadata.json"

# Architectures tried during training. Selection uses validation ROC-AUC first,
# then validation F1 at the tuned threshold. The test set is never consulted.
VARIANTS: dict[str, dict[str, Any]] = {
    "baseline": {
        "hidden_units": [64, 32],
        "dropout_rates": [0.3, 0.2],
        "learning_rate": 1e-3,
        "batch_size": 32,
        "l2": 0.0,
    },
    "wide": {
        "hidden_units": [128, 64],
        "dropout_rates": [0.4, 0.3],
        "learning_rate": 1e-3,
        "batch_size": 32,
        "l2": 0.0,
    },
    "regularized": {
        "hidden_units": [64, 32],
        "dropout_rates": [0.35, 0.25],
        "learning_rate": 5e-4,
        "batch_size": 64,
        "l2": 1e-4,
    },
}


def set_global_seed(seed: int = RANDOM_STATE) -> None:
    """Make Python, NumPy, and TensorFlow as deterministic as practical."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    # Not available on every TF build/platform; determinism is best-effort.
    with contextlib.suppress(Exception):  # pragma: no cover
        tf.config.experimental.enable_op_determinism()


def build_model(
    input_dim: int,
    hidden_units: tuple[int, ...] | list[int] = (64, 32),
    dropout_rates: tuple[float, ...] | list[float] = (0.3, 0.2),
    learning_rate: float = 1e-3,
    l2: float = 0.0,
    seed: int = RANDOM_STATE,
) -> tf.keras.Model:
    """Build and compile the binary churn classifier.

    Architecture: Dense(64) + ReLU + BatchNormalization + Dropout(0.3),
    Dense(32) + ReLU + Dropout(0.2), Dense(1) + Sigmoid (default variant).
    """
    if len(hidden_units) != len(dropout_rates):
        raise ValueError("hidden_units and dropout_rates must have equal length")
    if input_dim <= 0:
        raise ValueError("input_dim must be positive")

    tf.keras.utils.set_random_seed(seed)
    regularizer = tf.keras.regularizers.l2(l2) if l2 > 0 else None

    inputs = tf.keras.Input(shape=(input_dim,), name="features")
    x = inputs
    for index, (units, dropout) in enumerate(
        zip(hidden_units, dropout_rates, strict=True), start=1
    ):
        x = tf.keras.layers.Dense(
            units,
            activation="relu",
            kernel_regularizer=regularizer,
            name=f"dense_{index}",
        )(x)
        if index == 1:
            x = tf.keras.layers.BatchNormalization(name="batch_normalization_1")(x)
        x = tf.keras.layers.Dropout(dropout, name=f"dropout_{index}")(x)

    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="churn_probability")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="churn_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def build_callbacks(
    checkpoint_path: str | Path,
    early_stopping_patience: int = 10,
    reduce_lr_patience: int = 4,
) -> list[tf.keras.callbacks.Callback]:
    """Callbacks: early stopping, LR reduction, and best-model checkpointing."""
    checkpoint = Path(checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=early_stopping_patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=reduce_lr_patience,
            min_lr=1e-5,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint),
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
    ]


def find_best_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    low: float = 0.05,
    high: float = 0.95,
    step: float = 0.005,
) -> tuple[float, float]:
    """Return the probability threshold that maximizes F1.

    Ties are broken toward 0.5. Intended for validation data only.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).ravel()
    thresholds = np.round(np.arange(low, high + step / 2, step), 3)

    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        score = f1_score(y_true, y_pred, zero_division=0)
        if score > best_f1 or (
            np.isclose(score, best_f1) and abs(threshold - 0.5) < abs(best_threshold - 0.5)
        ):
            best_threshold = float(threshold)
            best_f1 = float(score)
    return best_threshold, best_f1


def binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute the full metric set for a binary classifier at one threshold."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob).ravel()
    y_pred = (y_prob >= threshold).astype(int)

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["No churn", "Churn"],
        output_dict=True,
        zero_division=0,
    )
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": {
            "tn": int(matrix[0, 0]),
            "fp": int(matrix[0, 1]),
            "fn": int(matrix[1, 0]),
            "tp": int(matrix[1, 1]),
        },
        "confusion_matrix_array": matrix.tolist(),
        "classification_report": report,
        "predicted_positive_rate": float(y_pred.mean()),
    }


def make_json_safe(value: Any) -> Any:
    """Recursively convert NumPy scalars/arrays into JSON-serializable values."""
    if isinstance(value, dict):
        return {str(key): make_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(payload: dict[str, Any], path: str | Path) -> Path:
    """Write a JSON document, creating parent directories as needed."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(make_json_safe(payload), indent=2),
        encoding="utf-8",
    )
    return destination

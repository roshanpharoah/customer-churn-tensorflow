"""Tests for the Keras architecture, metrics, thresholding, and a training smoke test."""

from __future__ import annotations

import numpy as np
import pytest
import tensorflow as tf

from src.model import (
    binary_metrics,
    build_model,
    find_best_threshold,
    set_global_seed,
)


def test_model_architecture_and_compile_config() -> None:
    model = build_model(
        input_dim=10,
        hidden_units=(64, 32),
        dropout_rates=(0.3, 0.2),
        learning_rate=1e-3,
        seed=42,
    )

    assert model.input_shape == (None, 10)
    assert model.output_shape == (None, 1)
    assert model.get_layer("dense_1").units == 64
    assert model.get_layer("dense_2").units == 32
    assert model.get_layer("dropout_1").rate == pytest.approx(0.3)
    assert model.get_layer("dropout_2").rate == pytest.approx(0.2)
    assert model.get_layer("churn_probability").activation.__name__ == "sigmoid"
    assert model.loss == "binary_crossentropy"
    assert model.optimizer.__class__.__name__ == "Adam"


def test_training_smoke_test_and_keras_roundtrip(tmp_path) -> None:
    set_global_seed(42)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(96, 12)).astype("float32")
    y = (rng.random(96) > 0.6).astype("int32")

    model = build_model(input_dim=12, hidden_units=(16, 8), dropout_rates=(0.1, 0.1))
    history = model.fit(x, y, epochs=2, batch_size=16, verbose=0)
    assert "loss" in history.history

    probabilities = model.predict(x, verbose=0).ravel()
    assert probabilities.shape == (96,)
    assert np.all((probabilities >= 0) & (probabilities <= 1))

    path = tmp_path / "smoke_model.keras"
    model.save(path)
    reloaded = tf.keras.models.load_model(path, compile=False)
    np.testing.assert_allclose(
        probabilities, reloaded.predict(x, verbose=0).ravel(), rtol=1e-5, atol=1e-5
    )


def test_find_best_threshold_maximizes_f1_and_ties_toward_half() -> None:
    y = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])

    threshold, best_f1 = find_best_threshold(y, probabilities)
    assert threshold == pytest.approx(0.5)
    assert best_f1 == pytest.approx(1.0)


def test_binary_metrics_confusion_matrix_and_scores() -> None:
    y = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.6, 0.4, 0.9])

    metrics = binary_metrics(y, probabilities, threshold=0.5)
    assert metrics["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert metrics["classification_report"]["Churn"]["support"] == 2


def test_invalid_architecture_arguments() -> None:
    with pytest.raises(ValueError):
        build_model(input_dim=0)
    with pytest.raises(ValueError):
        build_model(input_dim=10, hidden_units=(64, 32), dropout_rates=(0.3,))

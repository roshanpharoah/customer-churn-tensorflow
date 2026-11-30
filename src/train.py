"""Train multiple Keras variants and keep the best by validation ROC-AUC and F1.

The test split is never used here. Selection and threshold tuning happen on the
validation split; the held-out test set is evaluated once by ``src.evaluate``.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from src.data import RANDOM_STATE, load_clean_data, split_data
from src.model import (
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    MODEL_DIR,
    VARIANTS,
    binary_metrics,
    build_callbacks,
    build_model,
    find_best_threshold,
    save_json,
    set_global_seed,
)
from src.preprocessing import (
    PREPROCESSOR_PATH,
    SPLIT_INDICES_PATH,
    compute_class_weights,
    fit_preprocessor,
    save_preprocessor,
    save_split_indices,
    transform_features,
)

EPOCHS = 100
HISTORY_PATH = MODEL_DIR / "history.json"


def _load_best_checkpoint(checkpoint_path: Path) -> tf.keras.Model:
    """Load the checkpoint written by ModelCheckpoint."""
    return tf.keras.models.load_model(checkpoint_path)


def train_variant(
    name: str,
    config: dict[str, Any],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    class_weights: dict[int, float],
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Train one architecture variant and return its validation results."""
    print(f"\n{'=' * 72}\nTraining variant: {name}\n{config}\n{'=' * 72}", flush=True)
    model = build_model(
        input_dim=x_train.shape[1],
        hidden_units=config["hidden_units"],
        dropout_rates=config["dropout_rates"],
        learning_rate=config["learning_rate"],
        l2=config["l2"],
        seed=seed,
    )
    checkpoint_path = MODEL_DIR / "candidates" / f"{name}.keras"
    callbacks = build_callbacks(checkpoint_path)

    started = time.perf_counter()
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=config["batch_size"],
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )
    elapsed = time.perf_counter() - started

    best_model = _load_best_checkpoint(checkpoint_path)
    val_prob = best_model.predict(x_val, verbose=0).ravel()
    threshold, tuned_f1 = find_best_threshold(y_val, val_prob)
    default_metrics = binary_metrics(y_val, val_prob, threshold=0.5)
    tuned_metrics = binary_metrics(y_val, val_prob, threshold=threshold)
    history_dict = {
        key: [float(value) for value in values] for key, values in history.history.items()
    }
    best_epoch = int(np.argmax(history_dict["val_auc"]) + 1)

    save_json(history_dict, MODEL_DIR / f"history_{name}.json")
    print(
        f"[{name}] epochs={len(history_dict['loss'])} best_epoch={best_epoch} "
        f"val_auc={tuned_metrics['roc_auc']:.4f} "
        f"val_f1@0.5={default_metrics['f1']:.4f} "
        f"val_f1@{threshold:.3f}={tuned_f1:.4f} "
        f"({elapsed:.1f}s)",
        flush=True,
    )

    return {
        "name": name,
        "config": config,
        "model": best_model,
        "checkpoint": str(checkpoint_path),
        "threshold": threshold,
        "history": history_dict,
        "best_epoch": best_epoch,
        "epochs_trained": len(history_dict["loss"]),
        "train_seconds": round(elapsed, 2),
        "validation": {
            "default_threshold_0_5": default_metrics,
            "tuned_threshold": tuned_metrics,
        },
    }


def main() -> None:
    set_global_seed(RANDOM_STATE)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading and cleaning data...", flush=True)
    df = load_clean_data()
    train_df, val_df, test_df = split_data(df, random_state=RANDOM_STATE)
    print(
        f"Split sizes -> train: {len(train_df):,} | validation: {len(val_df):,} "
        f"| test: {len(test_df):,}",
        flush=True,
    )
    print(
        "Churn rates -> "
        f"train: {train_df['Churn'].mean():.4f} | "
        f"validation: {val_df['Churn'].mean():.4f} | "
        f"test: {test_df['Churn'].mean():.4f}",
        flush=True,
    )

    # Fit preprocessing on the training split only, then persist it.
    preprocessor, x_train, y_train = fit_preprocessor(train_df)
    x_val = transform_features(preprocessor, val_df)
    y_val = val_df["Churn"].to_numpy()
    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
    class_weights = compute_class_weights(y_train)

    save_preprocessor(preprocessor, PREPROCESSOR_PATH)
    save_split_indices(train_df, val_df, test_df, SPLIT_INDICES_PATH, RANDOM_STATE)
    print(f"Encoded feature count: {x_train.shape[1]}", flush=True)
    print(f"Class weights: {class_weights}", flush=True)

    results = []
    for name, config in VARIANTS.items():
        results.append(
            train_variant(
                name=name,
                config=config,
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                class_weights=class_weights,
                seed=RANDOM_STATE,
            )
        )

    # Primary criterion: validation ROC-AUC. Tie-breaker: tuned validation F1.
    best = max(
        results,
        key=lambda result: (
            result["validation"]["tuned_threshold"]["roc_auc"],
            result["validation"]["tuned_threshold"]["f1"],
        ),
    )
    print(f"\nBest variant: {best['name']}", flush=True)

    best["model"].save(DEFAULT_MODEL_PATH)
    save_json(best["history"], HISTORY_PATH)

    metadata = {
        "project": "customer-churn-tensorflow",
        "created_at": datetime.now(UTC).isoformat(),
        "seed": RANDOM_STATE,
        "tensorflow_version": tf.__version__,
        "best_variant": best["name"],
        "architecture": best["config"],
        "input_dim": int(x_train.shape[1]),
        "feature_names": feature_names,
        "class_weights": class_weights,
        "decision_threshold": best["threshold"],
        "threshold_selection": (
            "Maximum F1 on the validation split (sweep 0.05-0.95, step 0.005, "
            "tie-break toward 0.5)"
        ),
        "selection_rule": (
            "Highest validation ROC-AUC, then highest validation F1 at the tuned "
            "threshold. Test set not used."
        ),
        "split": {
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df),
            "random_state": RANDOM_STATE,
        },
        "training": {
            "epochs_requested": EPOCHS,
            "epochs_trained": best["epochs_trained"],
            "best_epoch": best["best_epoch"],
            "train_seconds": best["train_seconds"],
        },
        "validation": best["validation"],
        "variants": [
            {
                "name": result["name"],
                "config": result["config"],
                "threshold": result["threshold"],
                "epochs_trained": result["epochs_trained"],
                "best_epoch": result["best_epoch"],
                "train_seconds": result["train_seconds"],
                "validation": result["validation"],
            }
            for result in results
        ],
    }
    save_json(metadata, DEFAULT_METADATA_PATH)

    # Keep a small human-readable summary next to the artifacts.
    summary_path = MODEL_DIR / "training_summary.txt"
    lines = [
        "Customer churn training summary",
        f"Best variant: {best['name']}",
        f"Decision threshold: {best['threshold']:.3f}",
        "",
        f"{'variant':<14}{'val_auc':>10}{'val_f1@0.5':>13}{'val_f1@tuned':>15}",
    ]
    for result in results:
        lines.append(
            f"{result['name']:<14}"
            f"{result['validation']['tuned_threshold']['roc_auc']:>10.4f}"
            f"{result['validation']['default_threshold_0_5']['f1']:>13.4f}"
            f"{result['validation']['tuned_threshold']['f1']:>15.4f}"
        )
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)
    print(f"\nSaved model to {DEFAULT_MODEL_PATH}", flush=True)
    print(f"Saved metadata to {DEFAULT_METADATA_PATH}", flush=True)


if __name__ == "__main__":
    main()

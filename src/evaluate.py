"""Evaluate the selected model once on the held-out test set.

Produces ``reports/metrics.json`` and the ROC, confusion-matrix, training-curve,
and threshold-analysis figures. The test set is transformed with the persisted
training-time preprocessor and is never used for model or threshold selection.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    precision_recall_curve,
    roc_curve,
)

from src.data import (  # noqa: E402
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    RANDOM_STATE,
    load_clean_data,
)
from src.model import (  # noqa: E402
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    MODEL_DIR,
    binary_metrics,
    save_json,
)
from src.preprocessing import (  # noqa: E402
    SPLIT_INDICES_PATH,
    load_preprocessor,
    load_split_indices,
    select_rows,
    transform_features,
)

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_PATH = REPORTS_DIR / "metrics.json"
HISTORY_PATH = MODEL_DIR / "history.json"

sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["figure.dpi"] = 110


def _load_history() -> dict[str, list[float]]:
    if not HISTORY_PATH.exists():
        raise FileNotFoundError(f"Training history not found at {HISTORY_PATH}.")
    return json.loads(HISTORY_PATH.read_text(encoding="utf-8"))


def _plot_roc(y_test: np.ndarray, test_prob: np.ndarray, roc_auc: float) -> Path:
    fpr, tpr, _ = roc_curve(y_test, test_prob)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.plot(fpr, tpr, color="#C44E52", linewidth=2.2, label=f"Churn classifier (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", linewidth=1, label="Random guess")
    ax.fill_between(fpr, tpr, alpha=0.12, color="#C44E52")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve — held-out test set")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    path = FIGURES_DIR / "roc_curve.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_confusion(
    y_test: np.ndarray, test_prob: np.ndarray, default: dict[str, Any], tuned: dict[str, Any]
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, metrics, title in zip(
        axes,
        [default, tuned],
        ["Default threshold 0.50", f"Tuned threshold {tuned['threshold']:.3f}"],
        strict=True,
    ):
        matrix = np.asarray(metrics["confusion_matrix_array"])
        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix, display_labels=["No churn", "Churn"]
        )
        display.plot(ax=ax, cmap="Blues", colorbar=False, values_format=",d")
        ax.set_title(
            f"{title}\naccuracy={metrics['accuracy']:.3f} | F1={metrics['f1']:.3f}"
        )
    fig.suptitle("Confusion matrix — held-out test set", fontsize=13)
    fig.tight_layout()
    path = FIGURES_DIR / "confusion_matrix.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_training_curves(history: dict[str, list[float]], best_epoch: int) -> Path:
    epochs = np.arange(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    panels = [
        ("loss", "Binary cross-entropy loss"),
        ("auc", "ROC-AUC"),
        ("precision", "Precision"),
        ("recall", "Recall"),
    ]
    for ax, (metric, label) in zip(axes.ravel(), panels, strict=True):
        ax.plot(epochs, history[metric], label="Train", color="#4C72B0", linewidth=1.6)
        val_key = f"val_{metric}"
        if val_key in history:
            ax.plot(epochs, history[val_key], label="Validation", color="#C44E52", linewidth=1.6)
        ax.axvline(best_epoch, color="#555555", linestyle=":", linewidth=1.2, label="Best epoch")
        ax.set_title(label)
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.suptitle("Training curves — selected model", fontsize=13)
    fig.tight_layout()
    path = FIGURES_DIR / "training_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_threshold_analysis(
    y_val: np.ndarray, val_prob: np.ndarray, selected_threshold: float
) -> Path:
    grid = np.round(np.arange(0.05, 0.951, 0.005), 3)
    precision_scores: list[float] = []
    recall_scores: list[float] = []
    f1_scores: list[float] = []
    for threshold in grid:
        pred = (val_prob >= threshold).astype(int)
        tp = int(((pred == 1) & (y_val == 1)).sum())
        fp = int(((pred == 1) & (y_val == 0)).sum())
        fn = int(((pred == 0) & (y_val == 1)).sum())
        precision_scores.append(tp / (tp + fp) if tp + fp else 0.0)
        recall_scores.append(tp / (tp + fn) if tp + fn else 0.0)
        f1_scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(grid, precision_scores, label="Precision", color="#4C72B0")
    ax.plot(grid, recall_scores, label="Recall", color="#DD8452")
    ax.plot(grid, f1_scores, label="F1", color="#C44E52", linewidth=2)
    ax.axvline(
        selected_threshold,
        color="#222222",
        linestyle="--",
        label=f"Selected = {selected_threshold:.3f}",
    )
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title("Validation threshold tuning (F1 objective)")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="best")
    fig.tight_layout()
    path = FIGURES_DIR / "threshold_analysis.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_pr_curve(y_test: np.ndarray, test_prob: np.ndarray) -> Path:
    precision, recall, _ = precision_recall_curve(y_test, test_prob)
    baseline = float(np.mean(y_test))
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.plot(recall, precision, color="#4C72B0", linewidth=2.2, label="Churn classifier")
    ax.axhline(baseline, color="#777777", linestyle="--", label=f"Prevalence = {baseline:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curve — held-out test set")
    ax.legend(loc="best")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    path = FIGURES_DIR / "precision_recall_curve.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    if not DEFAULT_MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {DEFAULT_MODEL_PATH}. Run `make train` first.")
    if not DEFAULT_METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {DEFAULT_METADATA_PATH}. Run `make train` first."
        )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(DEFAULT_METADATA_PATH.read_text(encoding="utf-8"))
    preprocessor = load_preprocessor()
    model = tf.keras.models.load_model(DEFAULT_MODEL_PATH)
    indices = load_split_indices(SPLIT_INDICES_PATH)
    df = load_clean_data()

    val_df = select_rows(df, indices["validation"])
    test_df = select_rows(df, indices["test"])
    x_val = transform_features(preprocessor, val_df)
    x_test = transform_features(preprocessor, test_df)
    y_val = val_df["Churn"].to_numpy()
    y_test = test_df["Churn"].to_numpy()

    threshold = float(metadata["decision_threshold"])
    val_prob = model.predict(x_val, verbose=0).ravel()
    test_prob = model.predict(x_test, verbose=0).ravel()

    default_metrics = binary_metrics(y_test, test_prob, threshold=0.5)
    tuned_metrics = binary_metrics(y_test, test_prob, threshold=threshold)
    roc_auc = float(tuned_metrics["roc_auc"])

    history = _load_history()
    figures = {
        "roc_curve": "reports/figures/roc_curve.png",
        "confusion_matrix": "reports/figures/confusion_matrix.png",
        "training_curves": "reports/figures/training_curves.png",
        "threshold_analysis": "reports/figures/threshold_analysis.png",
        "precision_recall_curve": "reports/figures/precision_recall_curve.png",
    }

    payload = {
        "project": "customer-churn-tensorflow",
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "name": "IBM Telco Customer Churn",
            "rows": int(len(df)),
            "feature_columns": len(FEATURE_COLUMNS),
            "encoded_features": int(x_test.shape[1]),
            "churn_rate": float(df["Churn"].mean()),
        },
        "split": metadata["split"],
        "seed": RANDOM_STATE,
        "model": {
            "best_variant": metadata["best_variant"],
            "architecture": metadata["architecture"],
            "class_weights": metadata["class_weights"],
            "decision_threshold": threshold,
            "threshold_selection": metadata["threshold_selection"],
            "selection_rule": metadata["selection_rule"],
            "training": metadata["training"],
        },
        "validation": metadata["validation"],
        "test": {
            "n": int(len(y_test)),
            "positive_rate": float(y_test.mean()),
            "default_threshold_0_5": default_metrics,
            "tuned_threshold": tuned_metrics,
            "roc_auc": roc_auc,
        },
        "targets": {
            "accuracy": 0.85,
            "roc_auc": 0.80,
            "churn_f1": 0.55,
        },
        "targets_met": {
            "accuracy": bool(default_metrics["accuracy"] >= 0.85),
            "roc_auc": bool(roc_auc >= 0.80),
            "churn_f1": bool(tuned_metrics["f1"] >= 0.55),
        },
        "figures": figures,
    }
    # Persist metrics before rendering figures so a plotting failure cannot lose
    # the held-out evaluation.
    save_json(payload, METRICS_PATH)

    _plot_roc(y_test, test_prob, roc_auc)
    _plot_confusion(y_test, test_prob, default_metrics, tuned_metrics)
    _plot_training_curves(history, int(metadata["training"]["best_epoch"]))
    _plot_threshold_analysis(y_val, val_prob, threshold)
    _plot_pr_curve(y_test, test_prob)

    print("\n" + "=" * 78)
    print("HELD-OUT TEST RESULTS (evaluated once)")
    print("=" * 78)
    print(f"Samples: {len(y_test):,} | Churn prevalence: {y_test.mean():.2%}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    for label, result in [
        ("Default threshold 0.500", default_metrics),
        (f"Tuned threshold {threshold:.3f}", tuned_metrics),
    ]:
        print(f"\n{label}")
        print(
            f"  accuracy={result['accuracy']:.4f} precision={result['precision']:.4f} "
            f"recall={result['recall']:.4f} f1={result['f1']:.4f}"
        )
        print(f"  confusion matrix: {result['confusion_matrix']}")
    print("\nTargets:")
    for name, value in payload["targets"].items():
        print(f"  {name} >= {value}: {'PASS' if payload['targets_met'][name] else 'MISS'}")
    print(f"\nSaved {METRICS_PATH}")
    print(f"Figures: {', '.join(figures.values())}")


if __name__ == "__main__":
    main()

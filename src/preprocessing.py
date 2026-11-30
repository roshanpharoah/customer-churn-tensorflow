"""Reusable, leakage-safe preprocessing for the churn model.

Only the training split is passed to :func:`fit_preprocessor`. The fitted
transformer is serialized with joblib so training, evaluation, and inference all
use exactly the same encoding.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from src.data import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    PROJECT_ROOT,
    TARGET_COLUMN,
    feature_target_split,
)

MODEL_DIR = PROJECT_ROOT / "models"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"
SPLIT_INDICES_PATH = MODEL_DIR / "split_indices.json"


def build_preprocessor() -> ColumnTransformer:
    """Build the unfitted preprocessing transformer.

    Numeric features: median imputation (handles the 11 blank ``TotalCharges``
    rows) followed by standardization.
    Categorical features: most-frequent imputation followed by one-hot
    encoding. Unknown categories at inference time are ignored.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def fit_preprocessor(
    train_df: pd.DataFrame,
) -> tuple[ColumnTransformer, np.ndarray, np.ndarray]:
    """Fit the preprocessor on the training split only.

    Returns the fitted transformer plus transformed training features and the
    training target as NumPy arrays.
    """
    x_train, y_train = feature_target_split(train_df)
    preprocessor = build_preprocessor()
    x_train_transformed = preprocessor.fit_transform(x_train)
    return preprocessor, np.asarray(x_train_transformed), y_train.to_numpy()


def transform_features(preprocessor: ColumnTransformer, df: pd.DataFrame) -> np.ndarray:
    """Transform a feature dataframe with an already-fitted preprocessor."""
    missing = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Feature dataframe is missing columns: {missing}")
    return np.asarray(preprocessor.transform(df[FEATURE_COLUMNS]))


def compute_class_weights(y: np.ndarray | pd.Series) -> dict[int, float]:
    """Compute balanced class weights for the binary churn target."""
    y_array = np.asarray(y)
    classes = np.unique(y_array)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_array)
    return {int(label): float(weight) for label, weight in zip(classes, weights, strict=True)}


def save_preprocessor(
    preprocessor: ColumnTransformer, path: str | Path = PREPROCESSOR_PATH
) -> Path:
    """Serialize a fitted preprocessor."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, destination)
    return destination


def load_preprocessor(path: str | Path = PREPROCESSOR_PATH) -> ColumnTransformer:
    """Load a fitted preprocessor."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(
            f"Preprocessor not found at {source}. Run `make train` first."
        )
    return joblib.load(source)


def save_split_indices(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    path: str | Path = SPLIT_INDICES_PATH,
    random_state: int = 42,
) -> Path:
    """Persist the row indices for the exact train/validation/test split."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "random_state": random_state,
        "target": TARGET_COLUMN,
        "train": [int(index) for index in train_df.index],
        "validation": [int(index) for index in val_df.index],
        "test": [int(index) for index in test_df.index],
    }
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return destination


def load_split_indices(path: str | Path = SPLIT_INDICES_PATH) -> dict[str, list[int]]:
    """Load persisted split indices."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(
            f"Split indices not found at {source}. Run `make train` first."
        )
    return json.loads(source.read_text(encoding="utf-8"))


def select_rows(df: pd.DataFrame, indices: list[int]) -> pd.DataFrame:
    """Select rows by original dataframe index, preserving the given order."""
    return df.loc[indices].reset_index(drop=True)

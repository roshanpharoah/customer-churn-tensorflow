"""Data loading, cleaning, and splitting utilities.

The raw IBM Telco CSV is treated as read-only. Cleaning happens in memory and
the target is encoded as 0/1. No fitted transformations live in this module:
those belong to the scikit-learn pipeline in :mod:`src.preprocessing` so they
can be fitted on the training split only.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "telco_churn.csv"

TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RAW_COLUMNS = [ID_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]

# 70% train / 15% validation / 15% test
TEST_SIZE = 0.15
VAL_SIZE = 0.15
RANDOM_STATE = 42


def load_raw_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the raw CSV without modifying it.

    Parameters
    ----------
    path:
        Optional CSV path. Defaults to ``data/raw/telco_churn.csv``.

    Raises
    ------
    FileNotFoundError
        With download instructions when the dataset is absent.
    """
    csv_path = Path(path) if path is not None else DEFAULT_DATA_PATH
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. "
            "Download it using the instructions in data/README.md."
        )
    return pd.read_csv(csv_path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw dataframe in memory.

    - Drops ``customerID``.
    - Converts ``TotalCharges`` to numeric, turning blank strings into NaN.
    - Strips whitespace from string columns.
    - Encodes ``Churn`` as 1 (Yes) / 0 (No).

    The returned frame has feature columns plus the encoded target. Missing
    values are intentionally left as NaN so imputation can be fitted on the
    training split only.
    """
    missing = [column for column in RAW_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Raw dataframe is missing required columns: {missing}")

    cleaned = df.copy()

    string_columns = cleaned.select_dtypes(include="object").columns
    for column in string_columns:
        cleaned[column] = cleaned[column].astype(str).str.strip()

    if ID_COLUMN in cleaned.columns:
        cleaned = cleaned.drop(columns=[ID_COLUMN])

    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    cleaned["SeniorCitizen"] = pd.to_numeric(cleaned["SeniorCitizen"], errors="coerce").astype(
        "Int64"
    )
    cleaned["tenure"] = pd.to_numeric(cleaned["tenure"], errors="coerce").astype("Int64")
    cleaned["MonthlyCharges"] = pd.to_numeric(cleaned["MonthlyCharges"], errors="coerce")

    target_map = {"Yes": 1, "No": 0}
    unknown_targets = set(cleaned[TARGET_COLUMN].unique()) - set(target_map)
    if unknown_targets:
        raise ValueError(f"Unexpected Churn values: {sorted(unknown_targets)}")
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].map(target_map).astype("int64")

    # Convert nullable integer dtypes to float so scikit-learn transformers see
    # a consistent numeric dtype (imputation can introduce NaN anyway).
    cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].astype("float64")
    cleaned["tenure"] = cleaned["tenure"].astype("float64")

    return cleaned.reset_index(drop=True)


def load_clean_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load and clean the dataset."""
    return clean_data(load_raw_data(path))


def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    val_size: float = VAL_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create a stratified 70/15/15 train/validation/test split.

    The returned frames keep their original row indices so splits can be
    persisted and reproduced exactly.
    """
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Dataframe must contain the target column {TARGET_COLUMN!r}")

    train_val, test = train_test_split(
        df,
        test_size=test_size,
        stratify=df[TARGET_COLUMN],
        random_state=random_state,
    )
    # Express validation size as a fraction of the remaining train+validation set.
    val_fraction = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=val_fraction,
        stratify=train_val[TARGET_COLUMN],
        random_state=random_state,
    )
    return train, val, test


def feature_target_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return model features and the encoded target."""
    return df[FEATURE_COLUMNS].copy(), df[TARGET_COLUMN].astype("int64").copy()

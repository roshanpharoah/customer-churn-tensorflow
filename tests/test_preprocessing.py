"""Tests for data cleaning, splitting, and the preprocessing pipeline."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data import (
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    clean_data,
    split_data,
)
from src.preprocessing import (
    compute_class_weights,
    fit_preprocessor,
    save_preprocessor,
    transform_features,
)


def test_clean_data_drops_id_and_encodes_target(synthetic_raw_df: pd.DataFrame) -> None:
    raw_before = synthetic_raw_df.copy(deep=True)
    cleaned = clean_data(synthetic_raw_df)

    assert "customerID" not in cleaned.columns
    assert set(cleaned.columns) == set(FEATURE_COLUMNS + [TARGET_COLUMN])
    assert cleaned[TARGET_COLUMN].dtype == np.int64
    assert set(cleaned[TARGET_COLUMN].unique()) == {0, 1}
    assert pd.api.types.is_float_dtype(cleaned["TotalCharges"])
    assert cleaned["TotalCharges"].isna().sum() == 1
    # The raw frame must not be mutated.
    assert synthetic_raw_df.loc[0, "TotalCharges"] == ""
    pd.testing.assert_frame_equal(synthetic_raw_df, raw_before)


def test_split_is_stratified_disjoint_and_sized(clean_df: pd.DataFrame) -> None:
    train, val, test = split_data(clean_df)

    assert len(train) + len(val) + len(test) == len(clean_df)
    assert len(test) == round(len(clean_df) * 0.15)
    assert len(val) == round(len(clean_df) * 0.15)

    train_idx = set(train.index)
    val_idx = set(val.index)
    test_idx = set(test.index)
    assert train_idx.isdisjoint(val_idx)
    assert train_idx.isdisjoint(test_idx)
    assert val_idx.isdisjoint(test_idx)
    assert train_idx | val_idx | test_idx == set(clean_df.index)

    overall = clean_df[TARGET_COLUMN].mean()
    for split in (train, val, test):
        assert abs(split[TARGET_COLUMN].mean() - overall) < 0.05


def test_preprocessor_fits_on_train_only(split_frames: tuple[pd.DataFrame, ...]) -> None:
    train, val, _ = split_frames
    preprocessor, x_train, y_train = fit_preprocessor(train)

    assert x_train.shape[0] == len(train)
    assert x_train.shape[1] == len(preprocessor.get_feature_names_out())
    assert np.isfinite(x_train).all()
    assert len(y_train) == len(train)

    numeric = preprocessor.named_transformers_["numeric"]
    scaler = numeric.named_steps["scaler"]
    imputer = numeric.named_steps["imputer"]

    tenure_position = NUMERIC_FEATURES.index("tenure")
    total_charges_position = NUMERIC_FEATURES.index("TotalCharges")
    assert scaler.mean_[tenure_position] == pytest.approx(train["tenure"].mean())
    assert imputer.statistics_[total_charges_position] == pytest.approx(
        train["TotalCharges"].median()
    )

    x_val = transform_features(preprocessor, val)
    assert x_val.shape == (len(val), x_train.shape[1])
    assert np.isfinite(x_val).all()


def test_unknown_categories_are_ignored(split_frames: tuple[pd.DataFrame, ...]) -> None:
    train, val, _ = split_frames
    preprocessor, x_train, _ = fit_preprocessor(train)

    unseen = val.copy()
    unseen.loc[unseen.index[0], "Contract"] = "Three year (unseen)"
    transformed = transform_features(preprocessor, unseen)

    assert transformed.shape == (len(unseen), x_train.shape[1])
    assert np.isfinite(transformed).all()


def test_class_weights_are_balanced() -> None:
    y = np.array([0] * 70 + [1] * 30)
    weights = compute_class_weights(y)

    assert set(weights) == {0, 1}
    assert weights[0] == pytest.approx(100 / (2 * 70))
    assert weights[1] == pytest.approx(100 / (2 * 30))
    assert weights[1] > weights[0]


def test_save_and_load_preprocessor(
    tmp_path, split_frames: tuple[pd.DataFrame, ...]
) -> None:
    train, val, _ = split_frames
    preprocessor, _, _ = fit_preprocessor(train)
    path = tmp_path / "preprocessor.joblib"
    save_preprocessor(preprocessor, path)

    loaded = joblib.load(path)
    np.testing.assert_allclose(
        preprocessor.transform(val[FEATURE_COLUMNS]),
        loaded.transform(val[FEATURE_COLUMNS]),
    )


def test_preprocessor_configuration(split_frames: tuple[pd.DataFrame, ...]) -> None:
    train, _, _ = split_frames
    preprocessor, _, _ = fit_preprocessor(train)

    assert "numeric" in preprocessor.named_transformers_
    assert "categorical" in preprocessor.named_transformers_
    encoder = preprocessor.named_transformers_["categorical"].named_steps["encoder"]
    assert encoder.handle_unknown == "ignore"
    assert "StandardScaler" in str(
        preprocessor.named_transformers_["numeric"].named_steps["scaler"]
    )

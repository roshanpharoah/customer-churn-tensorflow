"""Shared pytest fixtures: synthetic data, artifacts, and a TestClient."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.data import RAW_COLUMNS, clean_data, split_data
from src.model import build_model
from src.preprocessing import fit_preprocessor


def _cycle(values: list[str], n: int) -> list[str]:
    return [values[index % len(values)] for index in range(n)]


@pytest.fixture(scope="session")
def synthetic_raw_df() -> pd.DataFrame:
    """Deterministic, schema-complete synthetic Telco dataframe (240 rows)."""
    n = 240
    frame = pd.DataFrame(
        {
            "customerID": [f"CUST-{index:04d}" for index in range(n)],
            "gender": _cycle(["Female", "Male"], n),
            "SeniorCitizen": [index % 2 for index in range(n)],
            "Partner": _cycle(["Yes", "No"], n),
            "Dependents": _cycle(["No", "Yes"], n),
            "tenure": np.tile(np.arange(0, 72, 3), n // 24 + 1)[:n],
            "PhoneService": _cycle(["Yes", "No"], n),
            "MultipleLines": _cycle(["Yes", "No", "No phone service"], n),
            "InternetService": _cycle(["DSL", "Fiber optic", "No"], n),
            "OnlineSecurity": _cycle(["Yes", "No", "No internet service"], n),
            "OnlineBackup": _cycle(["No", "Yes", "No internet service"], n),
            "DeviceProtection": _cycle(["Yes", "No", "No internet service"], n),
            "TechSupport": _cycle(["No", "Yes", "No internet service"], n),
            "StreamingTV": _cycle(["Yes", "No", "No internet service"], n),
            "StreamingMovies": _cycle(["No", "Yes", "No internet service"], n),
            "Contract": _cycle(["Month-to-month", "One year", "Two year"], n),
            "PaperlessBilling": _cycle(["Yes", "No"], n),
            "PaymentMethod": _cycle(
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                n,
            ),
            "MonthlyCharges": np.round(np.linspace(20.0, 120.0, n), 2),
            "TotalCharges": [f"{value:.2f}" for value in np.linspace(0.0, 8000.0, n)],
            "Churn": _cycle(["No", "No", "No", "Yes", "No", "No", "No", "Yes", "No", "No"], n),
        }
    )
    # 30% churn exactly, and a blank TotalCharges value to exercise imputation.
    frame["Churn"] = ["Yes" if index % 10 < 3 else "No" for index in range(n)]
    frame.loc[0, "TotalCharges"] = ""
    assert set(frame.columns) == set(RAW_COLUMNS)
    return frame


@pytest.fixture(scope="session")
def clean_df(synthetic_raw_df: pd.DataFrame) -> pd.DataFrame:
    return clean_data(synthetic_raw_df)


@pytest.fixture(scope="session")
def split_frames(clean_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return split_data(clean_df)


@pytest.fixture(scope="session")
def api_artifacts(
    tmp_path_factory: pytest.TempPathFactory,
    clean_df: pd.DataFrame,
    split_frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> dict[str, object]:
    """Create a tiny trained model + fitted preprocessor for API tests."""
    directory = tmp_path_factory.mktemp("api_artifacts")
    train_df, _, _ = split_frames
    preprocessor, x_train, y_train = fit_preprocessor(train_df)

    preprocessor_path = directory / "preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_path)

    model = build_model(
        input_dim=x_train.shape[1],
        hidden_units=(8,),
        dropout_rates=(0.1,),
        learning_rate=1e-3,
        seed=42,
    )
    model.fit(x_train, y_train, epochs=1, batch_size=32, verbose=0)
    model_path = directory / "churn_model.keras"
    model.save(model_path)

    metadata_path = directory / "model_metadata.json"
    metadata_path.write_text(
        json.dumps({"decision_threshold": 0.5, "best_variant": "test-tiny"}),
        encoding="utf-8",
    )
    return {
        "model_path": model_path,
        "preprocessor_path": preprocessor_path,
        "metadata_path": metadata_path,
        "feature_count": x_train.shape[1],
    }


@pytest.fixture(scope="session")
def client(api_artifacts: dict[str, object]) -> Iterator[TestClient]:
    app = create_app(
        model_path=Path(api_artifacts["model_path"]),
        preprocessor_path=Path(api_artifacts["preprocessor_path"]),
        metadata_path=Path(api_artifacts["metadata_path"]),
    )
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def high_risk_payload() -> dict[str, object]:
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.7,
        "TotalCharges": 151.65,
    }


@pytest.fixture
def low_risk_payload() -> dict[str, object]:
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 69,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 113.25,
        "TotalCharges": 7895.15,
    }

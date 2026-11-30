"""API tests using FastAPI's TestClient and temporary model artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.data import PROJECT_ROOT
from src.model import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH
from src.preprocessing import PREPROCESSOR_PATH


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["threshold"] == pytest.approx(0.5)
    assert body["model_variant"] == "test-tiny"


def test_predict_single_record(client: TestClient, high_risk_payload: dict) -> None:
    response = client.post("/predict", json=high_risk_payload)
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    assert body["threshold"] == pytest.approx(0.5)
    assert body["model_variant"] == "test-tiny"

    prediction = body["predictions"][0]
    assert 0.0 <= prediction["churn_probability"] <= 1.0
    assert prediction["predicted_label"] in {"Churn", "No Churn"}
    assert prediction["predicted_churn"] is (
        prediction["predicted_label"] == "Churn"
    )


def test_predict_batch(
    client: TestClient, high_risk_payload: dict, low_risk_payload: dict
) -> None:
    response = client.post("/predict", json=[high_risk_payload, low_risk_payload])
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2
    for prediction in body["predictions"]:
        assert 0.0 <= prediction["churn_probability"] <= 1.0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tenure", -1),
        ("Contract", "Invalid contract"),
        ("unknown_field", "value"),
    ],
)
def test_invalid_payloads_are_rejected(
    client: TestClient, high_risk_payload: dict, field: str, value: object
) -> None:
    response = client.post("/predict", json={**high_risk_payload, field: value})
    assert response.status_code == 422


def test_missing_field_is_rejected(client: TestClient, high_risk_payload: dict) -> None:
    payload = high_risk_payload.copy()
    del payload["Contract"]
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_empty_batch_is_rejected(client: TestClient) -> None:
    response = client.post("/predict", json=[])
    assert response.status_code == 422


def test_docs_and_openapi_are_available(client: TestClient) -> None:
    assert client.get("/docs").status_code == 200
    openapi = client.get("/openapi.json")
    assert openapi.status_code == 200
    schema = openapi.json()
    assert "/predict" in schema["paths"]
    assert "/health" in schema["paths"]


def test_root_serves_frontend(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert 'id="churn-form"' in response.text
    assert "/static/app.js" in response.text
    assert "/static/styles.css" in response.text


def test_static_assets_are_served(client: TestClient) -> None:
    styles = client.get("/static/styles.css")
    script = client.get("/static/app.js")
    favicon = client.get("/static/favicon.svg")
    assert styles.status_code == 200
    assert script.status_code == 200
    assert favicon.status_code == 200
    assert "text/css" in styles.headers["content-type"]
    assert "javascript" in script.headers["content-type"]
    assert "svg" in favicon.headers["content-type"]


@pytest.mark.skipif(
    not all(
        path.exists() for path in (DEFAULT_MODEL_PATH, PREPROCESSOR_PATH, DEFAULT_METADATA_PATH)
    ),
    reason="Real trained artifacts are not present (run `make train`).",
)
def test_real_artifacts_end_to_end(
    high_risk_payload: dict, low_risk_payload: dict
) -> None:
    app = create_app()
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True

        high = client.post("/predict", json=high_risk_payload)
        low = client.post("/predict", json=low_risk_payload)
        assert high.status_code == 200
        assert low.status_code == 200
        high_probability = high.json()["predictions"][0]["churn_probability"]
        low_probability = low.json()["predictions"][0]["churn_probability"]
        assert high_probability > low_probability
        assert high_probability > high.json()["threshold"]
        assert low_probability < low.json()["threshold"]


def test_artifact_paths_are_project_relative() -> None:
    assert Path(DEFAULT_MODEL_PATH).is_relative_to(PROJECT_ROOT)
    assert Path(PREPROCESSOR_PATH).is_relative_to(PROJECT_ROOT)

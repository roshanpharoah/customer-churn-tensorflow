"""FastAPI inference service for the TensorFlow churn classifier."""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src import __version__
from src.api.schemas import (
    CustomerFeatures,
    HealthResponse,
    Prediction,
    PredictResponse,
)
from src.data import FEATURE_COLUMNS, NUMERIC_FEATURES
from src.model import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH
from src.preprocessing import PREPROCESSOR_PATH

logger = logging.getLogger("churn_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _resolve_path(explicit: str | Path | None, env_name: str, default: Path) -> Path:
    if explicit is not None:
        return Path(explicit)
    if os.getenv(env_name):
        return Path(os.environ[env_name])
    return default


def create_app(
    model_path: str | Path | None = None,
    preprocessor_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
) -> FastAPI:
    """Application factory.

    Paths can be overridden explicitly (useful in tests) or with the
    ``MODEL_PATH``, ``PREPROCESSOR_PATH``, and ``METADATA_PATH`` environment
    variables (useful in containers).
    """
    resolved_model_path = _resolve_path(model_path, "MODEL_PATH", DEFAULT_MODEL_PATH)
    resolved_preprocessor_path = _resolve_path(
        preprocessor_path, "PREPROCESSOR_PATH", PREPROCESSOR_PATH
    )
    resolved_metadata_path = _resolve_path(metadata_path, "METADATA_PATH", DEFAULT_METADATA_PATH)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not resolved_model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {resolved_model_path}. Run `make train` first."
            )
        if not resolved_preprocessor_path.exists():
            raise FileNotFoundError(
                f"Preprocessor not found at {resolved_preprocessor_path}. Run `make train` first."
            )

        logger.info("Loading model from %s", resolved_model_path)
        app.state.model = tf.keras.models.load_model(resolved_model_path, compile=False)
        app.state.preprocessor = joblib.load(resolved_preprocessor_path)

        threshold = 0.5
        variant = "unknown"
        if resolved_metadata_path.exists():
            metadata = json.loads(resolved_metadata_path.read_text(encoding="utf-8"))
            threshold = float(metadata.get("decision_threshold", 0.5))
            variant = str(metadata.get("best_variant", "unknown"))
        else:
            logger.warning("Metadata not found at %s; using threshold 0.5", resolved_metadata_path)

        app.state.threshold = threshold
        app.state.model_variant = variant
        logger.info("Model ready (variant=%s, threshold=%.3f)", variant, threshold)
        yield
        app.state.model = None
        app.state.preprocessor = None
        logger.info("Model resources released")

    app = FastAPI(
        title="Customer Churn Prediction API",
        version=__version__,
        description=(
            "Serve churn probabilities from a TensorFlow/Keras classifier trained on the "
            "IBM Telco Customer Churn dataset. Send one customer record or a list of records."
        ),
        lifespan=lifespan,
    )

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def root() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health() -> HealthResponse:
        model_loaded = getattr(app.state, "model", None) is not None
        return HealthResponse(
            status="ok" if model_loaded else "degraded",
            model_loaded=model_loaded,
            threshold=getattr(app.state, "threshold", None),
            model_variant=getattr(app.state, "model_variant", None),
        )

    @app.post("/predict", response_model=PredictResponse, tags=["inference"])
    def predict(payload: CustomerFeatures | list[CustomerFeatures]) -> PredictResponse:
        model = getattr(app.state, "model", None)
        preprocessor = getattr(app.state, "preprocessor", None)
        if model is None or preprocessor is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")

        records = [payload] if isinstance(payload, CustomerFeatures) else payload
        if not records:
            raise HTTPException(status_code=422, detail="At least one customer record is required")

        frame = pd.DataFrame([record.model_dump() for record in records])
        frame = frame[FEATURE_COLUMNS].copy()
        for column in NUMERIC_FEATURES:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

        transformed = preprocessor.transform(frame)
        probabilities = model.predict(transformed, verbose=0).ravel()
        threshold = float(getattr(app.state, "threshold", 0.5))

        predictions = [
            Prediction(
                churn_probability=float(probability),
                predicted_label="Churn" if probability >= threshold else "No Churn",
                predicted_churn=bool(probability >= threshold),
            )
            for probability in probabilities
        ]
        return PredictResponse(
            predictions=predictions,
            count=len(predictions),
            threshold=threshold,
            model_variant=str(getattr(app.state, "model_variant", "unknown")),
        )

    return app


app = create_app()

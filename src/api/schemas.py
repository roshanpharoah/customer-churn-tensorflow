"""Pydantic request and response schemas for the churn API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]
InternetAddOn = Literal["Yes", "No", "No internet service"]


class CustomerFeatures(BaseModel):
    """One customer record using the original IBM Telco column names.

    ``customerID`` is intentionally not accepted: it is an identifier with no
    predictive value and is dropped during training.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "gender": "Female",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 2,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 95.5,
                "TotalCharges": 191.0,
            }
        },
    )

    gender: Literal["Female", "Male"] = Field(..., description="Customer gender")
    SeniorCitizen: int = Field(..., ge=0, le=1, description="1 if senior citizen, else 0")
    Partner: YesNo = Field(..., description="Has a partner")
    Dependents: YesNo = Field(..., description="Has dependents")
    tenure: int = Field(..., ge=0, le=100, description="Months with the company")
    PhoneService: YesNo = Field(..., description="Has phone service")
    MultipleLines: Literal["Yes", "No", "No phone service"] = Field(
        ..., description="Multiple phone lines"
    )
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(
        ..., description="Internet service type"
    )
    OnlineSecurity: InternetAddOn = Field(..., description="Online security add-on")
    OnlineBackup: InternetAddOn = Field(..., description="Online backup add-on")
    DeviceProtection: InternetAddOn = Field(..., description="Device protection add-on")
    TechSupport: InternetAddOn = Field(..., description="Tech support add-on")
    StreamingTV: InternetAddOn = Field(..., description="TV streaming add-on")
    StreamingMovies: InternetAddOn = Field(..., description="Movie streaming add-on")
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(
        ..., description="Contract term"
    )
    PaperlessBilling: YesNo = Field(..., description="Paperless billing")
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(..., description="Payment method")
    MonthlyCharges: float = Field(..., ge=0, description="Current monthly charges (USD)")
    TotalCharges: float | None = Field(
        None,
        ge=0,
        description="Lifetime charges (USD); null/omitted values are median-imputed",
    )


class Prediction(BaseModel):
    """Prediction for one customer."""

    churn_probability: float = Field(..., ge=0.0, le=1.0)
    predicted_label: Literal["Churn", "No Churn"]
    predicted_churn: bool


class PredictResponse(BaseModel):
    """Batch-friendly prediction response."""

    model_config = ConfigDict(protected_namespaces=())

    predictions: list[Prediction]
    count: int = Field(..., ge=0)
    threshold: float = Field(..., ge=0.0, le=1.0)
    model_variant: str


class HealthResponse(BaseModel):
    """Service health and loaded-artifact information."""

    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok", "degraded"]
    model_loaded: bool
    threshold: float | None
    model_variant: str | None

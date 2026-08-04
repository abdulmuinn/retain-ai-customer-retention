"""Pydantic schemas untuk RetainAI Prediction API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


YesNo = Literal["Yes", "No"]

InternetAddon = Literal[
    "Yes",
    "No",
    "No internet service",
]


class CustomerInput(BaseModel):
    """Data satu pelanggan yang diterima API."""

    model_config = ConfigDict(
        extra="forbid",
    )

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo

    tenure: int = Field(
        ge=0,
        description="Customer tenure in months.",
    )

    PhoneService: YesNo

    MultipleLines: Literal[
        "Yes",
        "No",
        "No phone service",
    ]

    InternetService: Literal[
        "DSL",
        "Fiber optic",
        "No",
    ]

    OnlineSecurity: InternetAddon
    OnlineBackup: InternetAddon
    DeviceProtection: InternetAddon
    TechSupport: InternetAddon
    StreamingTV: InternetAddon
    StreamingMovies: InternetAddon

    Contract: Literal[
        "Month-to-month",
        "One year",
        "Two year",
    ]

    PaperlessBilling: YesNo

    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]

    MonthlyCharges: float = Field(
        ge=0,
    )

    TotalCharges: float | None = Field(
        default=None,
        ge=0,
    )


class SinglePredictionRequest(BaseModel):
    """Request untuk prediksi satu pelanggan."""

    model_config = ConfigDict(
        extra="forbid",
    )

    customer: CustomerInput

    threshold: float = Field(
        default=0.50,
        ge=0,
        le=1,
    )


class BatchPredictionRequest(BaseModel):
    """Request untuk prediksi beberapa pelanggan."""

    model_config = ConfigDict(
        extra="forbid",
    )

    customers: list[CustomerInput] = Field(
        min_length=1,
        max_length=1000,
    )

    threshold: float = Field(
        default=0.50,
        ge=0,
        le=1,
    )


class PredictionResult(BaseModel):
    """Hasil prediksi satu pelanggan."""

    predicted_churn: Literal[0, 1]
    predicted_label: Literal["Yes", "No"]

    churn_probability: float = Field(
        ge=0,
        le=1,
    )

    threshold: float = Field(
        ge=0,
        le=1,
    )


class BatchPredictionResponse(BaseModel):
    """Response prediksi batch."""

    count: int = Field(
        ge=1,
    )

    results: list[PredictionResult]


class HealthResponse(BaseModel):
    """Response pemeriksaan kesehatan API."""

    status: Literal["ok"]
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    """Informasi model machine learning."""

    model_name: str
    algorithm: str
    model_version: str
    feature_count: int
    default_threshold: float
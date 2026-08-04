"""FastAPI application untuk RetainAI churn prediction."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionResult,
    SinglePredictionRequest,
)
from src.features.customer_schema import (
    EXPECTED_FEATURES,
    InvalidCustomerData,
)
from src.models.predict import ChurnPredictor


@asynccontextmanager
async def lifespan(
    app: FastAPI,
) -> AsyncIterator[None]:
    """
    Memuat model satu kali ketika aplikasi dimulai.

    Model yang sama kemudian digunakan oleh seluruh request.
    """

    app.state.predictor = ChurnPredictor()

    yield

    del app.state.predictor


app = FastAPI(
    title="RetainAI Customer Churn API",
    description=(
        "Prediction API untuk mengestimasi risiko "
        "customer churn menggunakan Logistic Regression."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def get_predictor(
    request: Request,
) -> ChurnPredictor:
    """Mengambil predictor yang sudah dimuat saat startup."""

    predictor = getattr(
        request.app.state,
        "predictor",
        None,
    )

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not available.",
        )

    return predictor


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
)
def health_check(
    request: Request,
) -> HealthResponse:
    """Memeriksa apakah API dan model tersedia."""

    model_loaded = (
        getattr(
            request.app.state,
            "predictor",
            None,
        )
        is not None
    )

    return HealthResponse(
        status="ok",
        model_loaded=model_loaded,
    )


@app.get(
    "/model-info",
    response_model=ModelInfoResponse,
    tags=["System"],
)
def model_info() -> ModelInfoResponse:
    """Menampilkan metadata model final."""

    return ModelInfoResponse(
        model_name="RetainAI Logistic Regression",
        algorithm="Logistic Regression",
        model_version="1.0.0",
        feature_count=len(EXPECTED_FEATURES),
        default_threshold=0.50,
    )


@app.post(
    "/predict",
    response_model=PredictionResult,
    tags=["Prediction"],
)
def predict_customer(
    payload: SinglePredictionRequest,
    request: Request,
) -> PredictionResult:
    """Memprediksi risiko churn satu pelanggan."""

    predictor = get_predictor(request)

    try:
        result = predictor.predict_one(
            record=payload.customer.model_dump(),
            threshold=payload.threshold,
        )
    except InvalidCustomerData as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    return PredictionResult(**result)


@app.post(
    "/predict-batch",
    response_model=BatchPredictionResponse,
    tags=["Prediction"],
)
def predict_customer_batch(
    payload: BatchPredictionRequest,
    request: Request,
) -> BatchPredictionResponse:
    """Memprediksi risiko churn beberapa pelanggan."""

    predictor = get_predictor(request)

    customer_records = [
        customer.model_dump()
        for customer in payload.customers
    ]

    try:
        results = predictor.predict_batch(
            records=customer_records,
            threshold=payload.threshold,
        )
    except InvalidCustomerData as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    return BatchPredictionResponse(
        count=len(results),
        results=[
            PredictionResult(**result)
            for result in results
        ],
    )
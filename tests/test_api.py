"""Tests untuk RetainAI FastAPI application."""

from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture(scope="module")
def client() -> Generator[TestClient, None, None]:
    """Menjalankan aplikasi beserta lifespan-nya."""

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def valid_customer() -> dict:
    """Contoh pelanggan valid."""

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
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.70,
        "TotalCharges": 190.40,
    }


def test_health_endpoint(
    client: TestClient,
) -> None:
    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
    }


def test_model_info_endpoint(
    client: TestClient,
) -> None:
    response = client.get("/model-info")

    assert response.status_code == 200

    body = response.json()

    assert body["algorithm"] == (
        "Logistic Regression"
    )

    assert body["feature_count"] == 19


def test_predict_endpoint(
    client: TestClient,
    valid_customer: dict,
) -> None:
    response = client.post(
        "/predict",
        json={
            "customer": valid_customer,
            "threshold": 0.50,
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["predicted_churn"] in {0, 1}
    assert body["predicted_label"] in {
        "Yes",
        "No",
    }

    assert (
        0
        <= body["churn_probability"]
        <= 1
    )


def test_batch_prediction_endpoint(
    client: TestClient,
    valid_customer: dict,
) -> None:
    response = client.post(
        "/predict-batch",
        json={
            "customers": [
                valid_customer,
                valid_customer,
            ],
            "threshold": 0.50,
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["count"] == 2
    assert len(body["results"]) == 2


def test_inconsistent_customer_returns_422(
    client: TestClient,
    valid_customer: dict,
) -> None:
    invalid_customer = valid_customer.copy()

    invalid_customer["PhoneService"] = "No"
    invalid_customer["MultipleLines"] = "Yes"

    response = client.post(
        "/predict",
        json={
            "customer": invalid_customer,
            "threshold": 0.50,
        },
    )

    assert response.status_code == 422
    assert "tidak konsisten" in response.json()[
        "detail"
    ]


def test_extra_field_returns_422(
    client: TestClient,
    valid_customer: dict,
) -> None:
    invalid_customer = valid_customer.copy()

    invalid_customer["unknown_feature"] = "value"

    response = client.post(
        "/predict",
        json={
            "customer": invalid_customer,
            "threshold": 0.50,
        },
    )

    assert response.status_code == 422
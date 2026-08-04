"""Unit test untuk reusable churn prediction service."""

import pytest

from src.features.customer_schema import (
    InvalidCustomerData,
)
from src.models.predict import ChurnPredictor


@pytest.fixture(scope="module")
def predictor() -> ChurnPredictor:
    """Memuat model satu kali untuk seluruh test."""

    return ChurnPredictor()


@pytest.fixture()
def valid_customer() -> dict:
    """Contoh input pelanggan yang valid."""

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


def test_predict_one_returns_valid_result(
    predictor: ChurnPredictor,
    valid_customer: dict,
) -> None:
    result = predictor.predict_one(
        valid_customer
    )

    assert result["predicted_churn"] in {0, 1}
    assert result["predicted_label"] in {
        "Yes",
        "No",
    }

    assert (
        0
        <= result["churn_probability"]
        <= 1
    )

    assert result["threshold"] == 0.50


def test_missing_feature_is_rejected(
    predictor: ChurnPredictor,
    valid_customer: dict,
) -> None:
    invalid_customer = valid_customer.copy()

    invalid_customer.pop("Contract")

    with pytest.raises(
        InvalidCustomerData,
        match="belum tersedia",
    ):
        predictor.predict_one(
            invalid_customer
        )


def test_inconsistent_phone_service_is_rejected(
    predictor: ChurnPredictor,
    valid_customer: dict,
) -> None:
    invalid_customer = valid_customer.copy()

    invalid_customer["PhoneService"] = "No"
    invalid_customer["MultipleLines"] = "Yes"

    with pytest.raises(
        InvalidCustomerData,
        match="tidak konsisten",
    ):
        predictor.predict_one(
            invalid_customer
        )


def test_invalid_threshold_is_rejected(
    predictor: ChurnPredictor,
    valid_customer: dict,
) -> None:
    with pytest.raises(
        ValueError,
        match="antara 0 dan 1",
    ):
        predictor.predict_one(
            valid_customer,
            threshold=1.5,
        )
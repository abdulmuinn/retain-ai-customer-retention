"""Prediction client untuk deployment Streamlit tanpa FastAPI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from app.api_client import RetainAIAPIError
from scripts.download_model import download_model
from src.features.customer_schema import EXPECTED_FEATURES
from src.models.predict import ChurnPredictor


class DirectPredictionClient:
    """
    Menjalankan prediksi langsung menggunakan model lokal.

    Class ini mempunyai interface yang sama dengan RetainAIClient,
    sehingga Streamlit dapat memakai API mode atau direct mode.
    """

    def __init__(self) -> None:
        try:
            download_model()

            self.predictor = ChurnPredictor()

        except Exception as error:
            raise RetainAIAPIError(
                "Model RetainAI gagal disiapkan."
            ) from error

    def health(self) -> dict[str, Any]:
        """Mengembalikan status model lokal."""

        return {
            "status": "ok",
            "model_loaded": True,
            "deployment_mode": "direct",
        }

    def model_info(self) -> dict[str, Any]:
        """Mengembalikan metadata model final."""

        return {
            "model_name": "RetainAI Logistic Regression",
            "algorithm": "Logistic Regression",
            "model_version": "1.0.0",
            "feature_count": len(EXPECTED_FEATURES),
            "default_threshold": 0.50,
            "deployment_mode": "direct",
        }

    def predict_one(
        self,
        customer: Mapping[str, Any],
        threshold: float = 0.50,
    ) -> dict[str, Any]:
        """Memprediksi churn satu pelanggan."""

        try:
            return self.predictor.predict_one(
                record=customer,
                threshold=threshold,
            )

        except Exception as error:
            raise RetainAIAPIError(
                f"Prediksi pelanggan gagal: {error}"
            ) from error

    def predict_batch(
        self,
        customers: Sequence[Mapping[str, Any]],
        threshold: float = 0.50,
    ) -> list[dict[str, Any]]:
        """Memprediksi churn beberapa pelanggan."""

        try:
            return self.predictor.predict_batch(
                records=customers,
                threshold=threshold,
            )

        except Exception as error:
            raise RetainAIAPIError(
                f"Batch scoring gagal: {error}"
            ) from error
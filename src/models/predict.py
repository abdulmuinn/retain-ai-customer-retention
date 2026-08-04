"""Reusable prediction service untuk model churn RetainAI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib

from src.config import MODEL_PATH
from src.features.customer_schema import (
    customer_records_to_frame,
)


class ChurnPredictor:
    """Memuat artifact model dan menjalankan prediksi churn."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
    ) -> None:
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                "Model artifact tidak ditemukan di: "
                f"{self.model_path}\n"
                "Jalankan notebook "
                "06_final_model_evaluation.ipynb "
                "untuk membuat model."
            )

        try:
            self.model = joblib.load(
                self.model_path
            )
        except Exception as error:
            raise RuntimeError(
                "Model artifact gagal dimuat."
            ) from error

    @staticmethod
    def _validate_threshold(
        threshold: float,
    ) -> None:
        if not 0 <= threshold <= 1:
            raise ValueError(
                "Threshold harus berada antara 0 dan 1."
            )

    def predict_batch(
        self,
        records: Sequence[Mapping[str, Any]],
        threshold: float = 0.50,
    ) -> list[dict[str, Any]]:
        """
        Menjalankan prediksi untuk satu atau beberapa pelanggan.
        """

        self._validate_threshold(threshold)

        customer_frame = customer_records_to_frame(
            records
        )

        churn_probabilities = (
            self.model
            .predict_proba(customer_frame)[:, 1]
        )

        predicted_classes = (
            churn_probabilities >= threshold
        ).astype(int)

        results: list[dict[str, Any]] = []

        for probability, predicted_class in zip(
            churn_probabilities,
            predicted_classes,
            strict=True,
        ):
            results.append({
                "predicted_churn": int(
                    predicted_class
                ),
                "predicted_label": (
                    "Yes"
                    if predicted_class == 1
                    else "No"
                ),
                "churn_probability": round(
                    float(probability),
                    6,
                ),
                "threshold": threshold,
            })

        return results

    def predict_one(
        self,
        record: Mapping[str, Any],
        threshold: float = 0.50,
    ) -> dict[str, Any]:
        """Menjalankan prediksi untuk satu pelanggan."""

        return self.predict_batch(
            records=[record],
            threshold=threshold,
        )[0]


if __name__ == "__main__":
    sample_customer = {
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

    predictor = ChurnPredictor()

    prediction = predictor.predict_one(
        sample_customer
    )

    print("Prediction result:")
    print(prediction)
"""Schema dan validasi data pelanggan untuk prediksi churn."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd


EXPECTED_FEATURES: tuple[str, ...] = (
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
)


INTERNET_ADDON_FEATURES: tuple[str, ...] = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)


ALLOWED_CATEGORIES: dict[str, set[str]] = {
    "gender": {"Female", "Male"},
    "SeniorCitizen": {"0", "1"},
    "Partner": {"Yes", "No"},
    "Dependents": {"Yes", "No"},
    "PhoneService": {"Yes", "No"},
    "MultipleLines": {
        "Yes",
        "No",
        "No phone service",
    },
    "InternetService": {
        "DSL",
        "Fiber optic",
        "No",
    },
    "OnlineSecurity": {
        "Yes",
        "No",
        "No internet service",
    },
    "OnlineBackup": {
        "Yes",
        "No",
        "No internet service",
    },
    "DeviceProtection": {
        "Yes",
        "No",
        "No internet service",
    },
    "TechSupport": {
        "Yes",
        "No",
        "No internet service",
    },
    "StreamingTV": {
        "Yes",
        "No",
        "No internet service",
    },
    "StreamingMovies": {
        "Yes",
        "No",
        "No internet service",
    },
    "Contract": {
        "Month-to-month",
        "One year",
        "Two year",
    },
    "PaperlessBilling": {"Yes", "No"},
    "PaymentMethod": {
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    },
}


class InvalidCustomerData(ValueError):
    """Error ketika data pelanggan tidak memenuhi schema."""


def _validate_columns(
    record: Mapping[str, Any],
    row_number: int,
) -> None:
    """Memastikan semua fitur tersedia dan tidak ada fitur asing."""

    supplied_features = set(record)
    expected_features = set(EXPECTED_FEATURES)

    missing_features = expected_features - supplied_features
    unexpected_features = supplied_features - expected_features

    if missing_features:
        raise InvalidCustomerData(
            f"Baris {row_number}: fitur berikut belum tersedia: "
            f"{sorted(missing_features)}"
        )

    if unexpected_features:
        raise InvalidCustomerData(
            f"Baris {row_number}: fitur berikut tidak dikenali: "
            f"{sorted(unexpected_features)}"
        )


def _validate_categories(frame: pd.DataFrame) -> None:
    """Memastikan nilai kategori sesuai dengan kategori training."""

    for column, allowed_values in ALLOWED_CATEGORIES.items():
        actual_values = set(
            frame[column]
            .dropna()
            .astype(str)
            .unique()
        )

        invalid_values = actual_values - allowed_values

        if invalid_values:
            raise InvalidCustomerData(
                f"Nilai tidak valid pada '{column}': "
                f"{sorted(invalid_values)}. "
                f"Nilai yang diperbolehkan: "
                f"{sorted(allowed_values)}"
            )

def _get_invalid_row_numbers(
    invalid_mask: pd.Series,
) -> list[int]:
    """Mengubah boolean mask menjadi nomor baris mulai dari 1."""

    return [
        position + 1
        for position, is_invalid in enumerate(invalid_mask)
        if bool(is_invalid)
    ]

def _validate_business_consistency(
    frame: pd.DataFrame,
) -> None:
    """Memeriksa konsistensi logis antarfitur layanan."""

    invalid_phone_service = (
        (
            (frame["PhoneService"] == "No")
            & (
                frame["MultipleLines"]
                != "No phone service"
            )
        )
        |
        (
            (frame["PhoneService"] == "Yes")
            & (
                frame["MultipleLines"]
                == "No phone service"
            )
        )
    )

    if invalid_phone_service.any():
        invalid_rows = _get_invalid_row_numbers(
            invalid_phone_service
        )

        raise InvalidCustomerData(
            "Data PhoneService dan MultipleLines "
            f"tidak konsisten pada baris: {invalid_rows}"
        )

    for column in INTERNET_ADDON_FEATURES:
        invalid_internet_service = (
            (
                (frame["InternetService"] == "No")
                & (
                    frame[column]
                    != "No internet service"
                )
            )
            |
            (
                (frame["InternetService"] != "No")
                & (
                    frame[column]
                    == "No internet service"
                )
            )
        )

        if invalid_internet_service.any():
            invalid_rows = _get_invalid_row_numbers(
                invalid_internet_service
            )

            raise InvalidCustomerData(
                f"Data InternetService dan {column} "
                f"tidak konsisten pada baris: {invalid_rows}"
            )


def customer_records_to_frame(
    records: Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    """
    Mengubah sekumpulan record pelanggan menjadi DataFrame
    yang siap diterima pipeline machine learning.
    """

    if not records:
        raise InvalidCustomerData(
            "Minimal harus tersedia satu data pelanggan."
        )

    validated_rows: list[dict[str, Any]] = []

    for row_number, record in enumerate(
        records,
        start=1,
    ):
        _validate_columns(record, row_number)

        validated_rows.append({
            feature: record[feature]
            for feature in EXPECTED_FEATURES
        })

    frame = pd.DataFrame(
        validated_rows,
        columns=EXPECTED_FEATURES,
    )

    # SeniorCitizen adalah kategori biner pada training.
    frame["SeniorCitizen"] = (
        frame["SeniorCitizen"]
        .astype(str)
    )

    # Fitur numerik wajib memiliki nilai valid.
    for column in ("tenure", "MonthlyCharges"):
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

        if frame[column].isna().any():
            raise InvalidCustomerData(
                f"'{column}' harus berupa angka."
            )

    # TotalCharges boleh kosong untuk pelanggan baru.
    frame["TotalCharges"] = pd.to_numeric(
        frame["TotalCharges"],
        errors="coerce",
    )

    if (frame["tenure"] < 0).any():
        raise InvalidCustomerData(
            "'tenure' tidak boleh bernilai negatif."
        )

    if not (
        frame["tenure"] % 1 == 0
    ).all():
        raise InvalidCustomerData(
            "'tenure' harus berupa jumlah bulan bulat."
        )

    frame["tenure"] = frame["tenure"].astype(int)

    if (frame["MonthlyCharges"] < 0).any():
        raise InvalidCustomerData(
            "'MonthlyCharges' tidak boleh negatif."
        )

    non_missing_total = frame[
        "TotalCharges"
    ].dropna()

    if (non_missing_total < 0).any():
        raise InvalidCustomerData(
            "'TotalCharges' tidak boleh negatif."
        )

    _validate_categories(frame)
    _validate_business_consistency(frame)

    return frame
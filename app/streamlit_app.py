"""Streamlit dashboard untuk RetainAI Customer Retention System."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path


# Memastikan root repository tersedia di Python import path.
# Dibutuhkan ketika Streamlit Community Cloud menjalankan
# entrypoint dari direktori app/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )


import pandas as pd
import streamlit as st

from app.api_client import (
    RetainAIAPIError,
    RetainAIClient,
)
from app.direct_client import DirectPredictionClient


st.set_page_config(
    page_title="RetainAI",
    page_icon="📊",
    layout="wide",
)


def get_deployment_mode() -> str:
    """
    Menentukan cara Streamlit menjalankan prediksi.

    api:
        Streamlit berkomunikasi dengan FastAPI.

    direct:
        Streamlit memuat model dan melakukan prediksi langsung.
    """

    configured_mode = os.getenv(
        "RETAINAI_DEPLOYMENT_MODE"
    )

    if not configured_mode:
        try:
            configured_mode = str(
                st.secrets[
                    "RETAINAI_DEPLOYMENT_MODE"
                ]
            )
        except Exception:
            configured_mode = "api"

    normalized_mode = (
        configured_mode
        .strip()
        .lower()
    )

    if normalized_mode not in {
        "api",
        "direct",
    }:
        return "api"

    return normalized_mode


@st.cache_resource(
    show_spinner="Menyiapkan RetainAI..."
)
def get_prediction_client(
    deployment_mode: str,
) -> RetainAIClient | DirectPredictionClient:
    """Membuat prediction client sesuai mode deployment."""

    if deployment_mode == "direct":
        return DirectPredictionClient()

    return RetainAIClient()


def internet_addon_input(
    label: str,
    internet_service: str,
    key: str,
) -> str:
    """Membuat input layanan tambahan internet yang konsisten."""

    if internet_service == "No":
        return st.selectbox(
            label,
            options=["No internet service"],
            disabled=True,
            key=key,
        )

    return st.selectbox(
        label,
        options=["No", "Yes"],
        key=key,
    )


def generate_recommendations(
    customer: dict,
) -> list[str]:
    """
    Membuat rekomendasi operasional sederhana.

    Rekomendasi ini berbasis aturan bisnis,
    bukan keputusan kausal dari model.
    """

    recommendations: list[str] = []

    if customer["Contract"] == "Month-to-month":
        recommendations.append(
            "Tawarkan insentif perpindahan ke kontrak tahunan."
        )

    if customer["tenure"] <= 6:
        recommendations.append(
            "Lakukan onboarding follow-up dan pengecekan kepuasan."
        )

    if customer["TechSupport"] == "No":
        recommendations.append(
            "Tawarkan trial atau edukasi layanan technical support."
        )

    if customer["PaymentMethod"] == "Electronic check":
        recommendations.append(
            "Tawarkan migrasi menuju pembayaran otomatis."
        )

    if customer["OnlineSecurity"] == "No":
        recommendations.append(
            "Tawarkan edukasi atau bundling online security."
        )

    if not recommendations:
        recommendations.append(
            "Pertahankan komunikasi rutin dan pantau perubahan risiko."
        )

    return recommendations


deployment_mode = get_deployment_mode()

try:
    client = get_prediction_client(
        deployment_mode
    )
except RetainAIAPIError as error:
    st.error(
        "RetainAI gagal disiapkan."
    )
    st.error(str(error))
    st.stop()

st.title("RetainAI Customer Retention System")

st.caption(
    "End-to-end machine learning system untuk memprioritaskan "
    "pelanggan berdasarkan risiko churn."
)

with st.sidebar:
    st.header("System Status")

    try:
        health = client.health()

        if health["model_loaded"]:
            if deployment_mode == "direct":
                st.success(
                    "Direct model mode — model loaded"
                )
            else:
                st.success(
                    "API online — model loaded"
                )
        else:
            st.warning(
                "Prediction model unavailable"
            )

    except RetainAIAPIError as error:
        if deployment_mode == "direct":
            st.error(
                "Direct model mode unavailable"
            )
            st.caption(str(error))
        else:
            st.error("API offline")

            st.code(
                "python -m uvicorn "
                "src.api.main:app --reload"
            )

    st.caption(
        f"Deployment mode: "
        f"{deployment_mode.upper()}"
    )

    st.divider()

    st.markdown(
        """
        **Champion model**

        Logistic Regression

        **Final test performance**

        - ROC-AUC: 0.8449
        - Recall@20%: 51.60%
        - Precision@20%: 68.40%
        - Lift@20%: 2.57×
        """
    )


single_tab, batch_tab, info_tab = st.tabs(
    [
        "Individual Prediction",
        "Batch Scoring",
        "Model Information",
    ]
)


with single_tab:
    st.subheader("Individual Customer Prediction")

    st.write(
        "Masukkan profil pelanggan untuk memperoleh "
        "probabilitas churn."
    )

    demographic_column, account_column = st.columns(2)

    with demographic_column:
        st.markdown("#### Customer Profile")

        gender = st.selectbox(
            "Gender",
            options=["Female", "Male"],
        )

        senior_citizen = st.selectbox(
            "Senior citizen",
            options=[0, 1],
            format_func=lambda value: (
                "Yes" if value == 1 else "No"
            ),
        )

        partner = st.selectbox(
            "Partner",
            options=["No", "Yes"],
        )

        dependents = st.selectbox(
            "Dependents",
            options=["No", "Yes"],
        )

        tenure = st.number_input(
            "Tenure in months",
            min_value=0,
            max_value=120,
            value=2,
            step=1,
        )

        phone_service = st.selectbox(
            "Phone service",
            options=["Yes", "No"],
        )

        if phone_service == "No":
            multiple_lines = st.selectbox(
                "Multiple lines",
                options=["No phone service"],
                disabled=True,
            )
        else:
            multiple_lines = st.selectbox(
                "Multiple lines",
                options=["No", "Yes"],
            )

    with account_column:
        st.markdown("#### Services and Billing")

        internet_service = st.selectbox(
            "Internet service",
            options=[
                "DSL",
                "Fiber optic",
                "No",
            ],
            index=1,
        )

        online_security = internet_addon_input(
            "Online security",
            internet_service,
            "online_security",
        )

        online_backup = internet_addon_input(
            "Online backup",
            internet_service,
            "online_backup",
        )

        device_protection = internet_addon_input(
            "Device protection",
            internet_service,
            "device_protection",
        )

        tech_support = internet_addon_input(
            "Technical support",
            internet_service,
            "tech_support",
        )

        streaming_tv = internet_addon_input(
            "Streaming TV",
            internet_service,
            "streaming_tv",
        )

        streaming_movies = internet_addon_input(
            "Streaming movies",
            internet_service,
            "streaming_movies",
        )

        contract = st.selectbox(
            "Contract",
            options=[
                "Month-to-month",
                "One year",
                "Two year",
            ],
        )

        paperless_billing = st.selectbox(
            "Paperless billing",
            options=["Yes", "No"],
        )

        payment_method = st.selectbox(
            "Payment method",
            options=[
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

        monthly_charges = st.number_input(
            "Monthly charges",
            min_value=0.0,
            value=95.70,
            step=0.50,
        )

        total_charges_text = st.text_input(
            "Total charges",
            value="190.40",
            help=(
                "Boleh dikosongkan untuk pelanggan baru "
                "yang belum memiliki total tagihan."
            ),
        )

    threshold = st.slider(
        "Classification threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
    )

    predict_button = st.button(
        "Predict churn risk",
        type="primary",
        width="stretch",
    )

    if predict_button:
        try:
            total_charges = (
                float(total_charges_text)
                if total_charges_text.strip()
                else None
            )

            customer = {
                "gender": gender,
                "SeniorCitizen": senior_citizen,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
            }

            result = client.predict_one(
                customer=customer,
                threshold=threshold,
            )

            probability = result[
                "churn_probability"
            ]

            st.divider()
            st.subheader("Prediction Result")

            metric_one, metric_two, metric_three = (
                st.columns(3)
            )

            metric_one.metric(
                "Churn probability",
                f"{probability:.1%}",
            )

            metric_two.metric(
                "Predicted churn",
                result["predicted_label"],
            )

            metric_three.metric(
                "Decision threshold",
                f"{result['threshold']:.0%}",
            )

            st.progress(probability)

            if result["predicted_churn"] == 1:
                st.error(
                    "Customer is classified as high churn risk."
                )
            else:
                st.success(
                    "Customer is classified as lower churn risk."
                )

            st.markdown("#### Suggested Retention Actions")

            for recommendation in generate_recommendations(
                customer
            ):
                st.write(f"- {recommendation}")

            st.caption(
                "Rekomendasi bersifat rule-based dan bukan "
                "bukti bahwa suatu tindakan pasti mencegah churn."
            )

        except ValueError:
            st.error(
                "Total charges harus berupa angka "
                "atau dikosongkan."
            )

        except RetainAIAPIError as error:
            st.error(str(error))


with batch_tab:
    st.subheader("Batch Customer Scoring")

    st.write(
        "Upload CSV untuk memberi skor risiko "
        "kepada beberapa pelanggan sekaligus."
    )

    uploaded_file = st.file_uploader(
        "Upload customer CSV",
        type=["csv"],
    )

    batch_threshold = st.slider(
        "Batch classification threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
        key="batch_threshold",
    )

    if uploaded_file is not None:
        uploaded_df = pd.read_csv(
            uploaded_file
        )

        st.write(
            f"Rows: {len(uploaded_df):,} | "
            f"Columns: {uploaded_df.shape[1]}"
        )

        st.dataframe(
            uploaded_df.head(10),
            width="stretch",
        )

        if st.button(
            "Score uploaded customers",
            type="primary",
        ):
            try:
                customer_ids = None

                if "customerID" in uploaded_df.columns:
                    customer_ids = uploaded_df[
                        "customerID"
                    ].copy()

                feature_df = uploaded_df.drop(
                    columns=[
                        "customerID",
                        "Churn",
                    ],
                    errors="ignore",
                ).copy()
                
                # Membersihkan spasi pada kolom teks
                text_columns = feature_df.select_dtypes(
                    include=["object", "str"]
                ).columns
                
                for column in text_columns:
                    feature_df[column] = feature_df[column].apply(
                        lambda value: (
                            value.strip()
                            if isinstance(value, str)
                            else value
                        )
                    )
                
                # TotalCharges pada dataset memiliki beberapa nilai kosong.
                # Nilai kosong diubah menjadi NaN, lalu dikirim sebagai None.
                if "TotalCharges" in feature_df.columns:
                    feature_df["TotalCharges"] = pd.to_numeric(
                        feature_df["TotalCharges"].replace(
                            "",
                            pd.NA,
                        ),
                        errors="coerce",
                    )
                
                serializable_df = (
                    feature_df
                    .astype(object)
                    .where(
                        pd.notna(feature_df),
                        None,
                    )
                )

                customer_records = (
                    serializable_df
                    .to_dict(orient="records")
                )

                all_results: list[dict] = []

                # API membatasi maksimal 1.000 pelanggan
                # dalam satu request.
                for start in range(
                    0,
                    len(customer_records),
                    1000,
                ):
                    batch = customer_records[
                        start:start + 1000
                    ]

                    batch_results = client.predict_batch(
                        customers=batch,
                        threshold=batch_threshold,
                    )

                    all_results.extend(
                        batch_results
                    )

                result_df = uploaded_df.copy()

                result_df["predicted_churn"] = [
                    result["predicted_churn"]
                    for result in all_results
                ]

                result_df["predicted_label"] = [
                    result["predicted_label"]
                    for result in all_results
                ]

                result_df["churn_probability"] = [
                    result["churn_probability"]
                    for result in all_results
                ]

                contact_limit = max(
                    1,
                    math.ceil(
                        len(result_df) * 0.20
                    ),
                )

                priority_indexes = (
                    result_df[
                        "churn_probability"
                    ]
                    .nlargest(contact_limit)
                    .index
                )

                result_df[
                    "retention_priority"
                ] = "Standard"

                result_df.loc[
                    priority_indexes,
                    "retention_priority",
                ] = "Top 20%"

                result_df = result_df.sort_values(
                    "churn_probability",
                    ascending=False,
                )

                metric_one, metric_two, metric_three = (
                    st.columns(3)
                )

                metric_one.metric(
                    "Scored customers",
                    f"{len(result_df):,}",
                )

                metric_two.metric(
                    "Predicted churn",
                    int(
                        result_df[
                            "predicted_churn"
                        ].sum()
                    ),
                )

                metric_three.metric(
                    "Top 20% priority",
                    contact_limit,
                )

                st.dataframe(
                    result_df.head(50),
                    width="stretch",
                )

                csv_result = result_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download scoring results",
                    data=csv_result,
                    file_name=(
                        "retainai_scoring_results.csv"
                    ),
                    mime="text/csv",
                )

            except RetainAIAPIError as error:
                st.error(str(error))

            except Exception as error:
                st.error(
                    "Batch scoring gagal: "
                    f"{error}"
                )


with info_tab:
    st.subheader("Model Information")

    try:
        model_information = client.model_info()

        st.json(model_information)

    except RetainAIAPIError as error:
        st.error(str(error))

    st.markdown(
        """
        ### System Architecture

        ```text
        Streamlit
            ↓
        FastAPI
            ↓
        Validation Layer
            ↓
        Scikit-learn Pipeline
            ↓
        Logistic Regression
        ```

        ### Operational Strategy

        Model mengurutkan pelanggan berdasarkan probabilitas
        churn. Tim retention kemudian memprioritaskan 20%
        pelanggan dengan skor risiko tertinggi.
        """
    )
"""Streamlit dashboard for the RetainAI Customer Retention System."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

# Streamlit Community Cloud can execute the entrypoint from app/.
# Adding the repository root keeps imports consistent across local,
# Docker, and cloud deployments.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from app.api_client import (
    RetainAIAPIError,
    RetainAIClient,
)
from app.direct_client import DirectPredictionClient


RETENTION_CONTACT_RATE = 0.20
API_BATCH_SIZE = 1_000

FINAL_TEST_METRICS = {
    "ROC-AUC": "0.8449",
    "Recall@20%": "51.60%",
    "Precision@20%": "68.40%",
    "Lift@20%": "2.57×",
}


st.set_page_config(
    page_title="RetainAI",
    page_icon="📊",
    layout="wide",
)


def get_deployment_mode() -> str:
    """
    Resolve the active prediction mode.

    api:
        Streamlit communicates with a separate FastAPI service.

    direct:
        Streamlit loads the model and performs predictions directly.
    """

    configured_mode = os.getenv("RETAINAI_DEPLOYMENT_MODE")

    if not configured_mode:
        try:
            configured_mode = str(
                st.secrets["RETAINAI_DEPLOYMENT_MODE"]
            )
        except Exception:
            configured_mode = "api"

    normalized_mode = configured_mode.strip().lower()

    if normalized_mode not in {"api", "direct"}:
        return "api"

    return normalized_mode


@st.cache_resource(show_spinner="Preparing RetainAI...")
def get_prediction_client(
    deployment_mode: str,
) -> RetainAIClient | DirectPredictionClient:
    """Create one cached prediction client for the active mode."""

    if deployment_mode == "direct":
        return DirectPredictionClient()

    return RetainAIClient()


def internet_addon_input(
    label: str,
    internet_service: str,
    key: str,
) -> str:
    """Render a consistent internet add-on input."""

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
    customer: dict[str, Any],
) -> list[str]:
    """
    Generate operational retention suggestions.

    These suggestions are based on business rules and should not be
    interpreted as causal conclusions from the machine learning model.
    """

    recommendations: list[str] = []

    if customer["Contract"] == "Month-to-month":
        recommendations.append(
            "Offer an incentive to move to an annual contract."
        )

    if customer["tenure"] <= 6:
        recommendations.append(
            "Schedule an onboarding follow-up and satisfaction check."
        )

    if customer["TechSupport"] == "No":
        recommendations.append(
            "Offer a technical support trial or product education."
        )

    if customer["PaymentMethod"] == "Electronic check":
        recommendations.append(
            "Encourage migration to an automatic payment method."
        )

    if customer["OnlineSecurity"] == "No":
        recommendations.append(
            "Offer online security education or a bundled package."
        )

    if not recommendations:
        recommendations.append(
            "Maintain regular engagement and monitor future risk changes."
        )

    return recommendations


def prepare_batch_records(
    uploaded_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Clean an uploaded dataset and convert it to prediction records."""

    feature_df = uploaded_df.drop(
        columns=[
            "customerID",
            "Churn",
        ],
        errors="ignore",
    ).copy()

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

    return serializable_df.to_dict(orient="records")


def score_batch_records(
    prediction_client: RetainAIClient | DirectPredictionClient,
    customer_records: list[dict[str, Any]],
    threshold: float,
) -> list[dict[str, Any]]:
    """Score records in bounded batches for API and direct modes."""

    all_results: list[dict[str, Any]] = []

    for start in range(
        0,
        len(customer_records),
        API_BATCH_SIZE,
    ):
        batch = customer_records[
            start:start + API_BATCH_SIZE
        ]

        batch_results = prediction_client.predict_batch(
            customers=batch,
            threshold=threshold,
        )

        all_results.extend(batch_results)

    if len(all_results) != len(customer_records):
        raise RetainAIAPIError(
            "The prediction service returned an unexpected "
            "number of batch results."
        )

    return all_results


def format_percentage(
    value: Any,
    *,
    decimals: int = 0,
) -> str:
    """Format a decimal value as a percentage with a safe fallback."""

    try:
        return f"{float(value):.{decimals}%}"
    except (TypeError, ValueError):
        return "Unavailable"


def render_model_information(
    model_information: dict[str, Any],
    deployment_mode: str,
) -> None:
    """Render client-friendly model cards and expandable raw metadata."""

    model_name = str(
        model_information.get(
            "model_name",
            "RetainAI Churn Model",
        )
    )
    algorithm = str(
        model_information.get(
            "algorithm",
            model_information.get(
                "model_type",
                "Unavailable",
            ),
        )
    )
    model_version = str(
        model_information.get(
            "model_version",
            model_information.get(
                "version",
                "Unavailable",
            ),
        )
    )
    feature_count = model_information.get(
        "feature_count",
        model_information.get(
            "input_features",
            "Unavailable",
        ),
    )
    default_threshold = model_information.get(
        "default_threshold",
        0.50,
    )
    active_mode = str(
        model_information.get(
            "deployment_mode",
            deployment_mode,
        )
    ).upper()

    st.markdown(f"#### {model_name}")
    st.caption(
        "Production metadata for the currently loaded champion model."
    )

    metric_one, metric_two, metric_three = st.columns(3)

    metric_one.metric(
        "Algorithm",
        algorithm,
    )
    metric_two.metric(
        "Model version",
        model_version,
    )
    metric_three.metric(
        "Input features",
        str(feature_count),
    )

    metric_four, metric_five = st.columns(2)

    metric_four.metric(
        "Default threshold",
        format_percentage(default_threshold),
    )
    metric_five.metric(
        "Deployment mode",
        active_mode,
    )

    with st.expander("View technical model metadata"):
        st.json(model_information)


def get_architecture_diagram(
    deployment_mode: str,
) -> str:
    """Return an architecture diagram for the active deployment mode."""

    if deployment_mode == "direct":
        return """
Browser
    ↓
Streamlit Community Cloud
    ↓
Direct Prediction Client
    ↓
Input Validation Layer
    ↓
Scikit-learn Pipeline
    ↓
Logistic Regression
""".strip()

    return """
Browser
    ↓
Streamlit Dashboard
    ↓
FastAPI Prediction Service
    ↓
Input Validation Layer
    ↓
Scikit-learn Pipeline
    ↓
Logistic Regression
""".strip()


deployment_mode = get_deployment_mode()

try:
    client = get_prediction_client(deployment_mode)
except RetainAIAPIError as error:
    st.error("RetainAI could not be initialized.")
    st.error(str(error))
    st.stop()


st.title("RetainAI Customer Retention System")

st.caption(
    "An end-to-end machine learning system that prioritizes "
    "customers based on their predicted churn risk."
)


with st.sidebar:
    st.header("System Status")

    try:
        health = client.health()

        if health.get("model_loaded", False):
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
        f"Deployment mode: {deployment_mode.upper()}"
    )

    st.divider()

    st.markdown("**Champion model**")
    st.write("Logistic Regression")

    st.markdown("**Final test performance**")

    for metric_name, metric_value in FINAL_TEST_METRICS.items():
        st.write(f"- {metric_name}: {metric_value}")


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
        "Enter a customer profile to estimate churn probability "
        "and generate retention recommendations."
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
                "Leave this field empty for a new customer "
                "who does not yet have accumulated charges."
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

            probability = float(
                result["churn_probability"]
            )
            progress_value = min(
                max(probability, 0.0),
                1.0,
            )

            st.divider()
            st.subheader("Prediction Result")

            metric_one, metric_two, metric_three = st.columns(3)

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
                f"{float(result['threshold']):.0%}",
            )

            st.progress(progress_value)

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
                "These recommendations are rule-based operational "
                "suggestions. They do not prove that an action will "
                "prevent customer churn."
            )

        except ValueError:
            st.error(
                "Total charges must be a valid number or left empty."
            )

        except RetainAIAPIError as error:
            st.error(str(error))


with batch_tab:
    st.subheader("Batch Customer Scoring")

    st.write(
        "Upload a CSV file to score multiple customers, "
        "rank their churn risk, and identify the top 20% priority group."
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
        try:
            uploaded_df = pd.read_csv(uploaded_file)
        except Exception as error:
            st.error(
                "The uploaded CSV could not be read: "
                f"{error}"
            )
        else:
            st.write(
                f"Rows: {len(uploaded_df):,} | "
                f"Columns: {uploaded_df.shape[1]}"
            )

            if uploaded_df.empty:
                st.warning(
                    "The uploaded CSV does not contain any customer rows."
                )
            else:
                st.dataframe(
                    uploaded_df.head(10),
                    width="stretch",
                )

                if st.button(
                    "Score uploaded customers",
                    type="primary",
                ):
                    try:
                        customer_records = prepare_batch_records(
                            uploaded_df
                        )

                        all_results = score_batch_records(
                            prediction_client=client,
                            customer_records=customer_records,
                            threshold=batch_threshold,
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

                        contact_limit = math.ceil(
                            len(result_df)
                            * RETENTION_CONTACT_RATE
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
                            kind="stable",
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

                        st.caption(
                            "Priority is assigned by probability ranking, "
                            "independently of the classification threshold."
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
                            "Batch scoring failed: "
                            f"{error}"
                        )


with info_tab:
    st.subheader("Model Information")

    try:
        model_information = client.model_info()

        if not isinstance(model_information, dict):
            raise RetainAIAPIError(
                "The prediction service returned invalid model metadata."
            )

        render_model_information(
            model_information=model_information,
            deployment_mode=deployment_mode,
        )

    except RetainAIAPIError as error:
        st.error(str(error))

    st.markdown("### Active System Architecture")
    st.code(
        get_architecture_diagram(deployment_mode),
        language="text",
    )

    st.markdown(
        """
        ### Operational Strategy

        The model ranks customers by predicted churn probability.
        The retention team can then prioritize the 20% of customers
        with the highest risk scores.

        ### Important Interpretation

        Churn probability is a model-generated risk score, not a
        guarantee that a customer will leave. Retention actions should
        be validated through controlled business experiments.
        """
    )

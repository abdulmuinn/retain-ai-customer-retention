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

CUSTOMER_FORM_DEFAULTS: dict[str, Any] = {
    "customer_gender": "Female",
    "customer_senior_citizen": 0,
    "customer_partner": "No",
    "customer_dependents": "No",
    "customer_tenure": 2,
    "customer_phone_service": "Yes",
    "customer_multiple_lines": "No",
    "customer_internet_service": "Fiber optic",
    "customer_online_security": "No",
    "customer_online_backup": "No",
    "customer_device_protection": "No",
    "customer_tech_support": "No",
    "customer_streaming_tv": "No",
    "customer_streaming_movies": "No",
    "customer_contract": "Month-to-month",
    "customer_paperless_billing": "Yes",
    "customer_payment_method": "Electronic check",
    "customer_monthly_charges": 95.70,
    "customer_total_charges": "190.40",
    "customer_threshold": 0.50,
}


HIGH_RISK_EXAMPLE: dict[str, Any] = {
    "customer_gender": "Female",
    "customer_senior_citizen": 1,
    "customer_partner": "No",
    "customer_dependents": "No",
    "customer_tenure": 2,
    "customer_phone_service": "Yes",
    "customer_multiple_lines": "Yes",
    "customer_internet_service": "Fiber optic",
    "customer_online_security": "No",
    "customer_online_backup": "No",
    "customer_device_protection": "No",
    "customer_tech_support": "No",
    "customer_streaming_tv": "Yes",
    "customer_streaming_movies": "Yes",
    "customer_contract": "Month-to-month",
    "customer_paperless_billing": "Yes",
    "customer_payment_method": "Electronic check",
    "customer_monthly_charges": 95.70,
    "customer_total_charges": "191.40",
    "customer_threshold": 0.50,
}


LOW_RISK_EXAMPLE: dict[str, Any] = {
    "customer_gender": "Male",
    "customer_senior_citizen": 0,
    "customer_partner": "Yes",
    "customer_dependents": "Yes",
    "customer_tenure": 60,
    "customer_phone_service": "Yes",
    "customer_multiple_lines": "No",
    "customer_internet_service": "DSL",
    "customer_online_security": "Yes",
    "customer_online_backup": "Yes",
    "customer_device_protection": "Yes",
    "customer_tech_support": "Yes",
    "customer_streaming_tv": "No",
    "customer_streaming_movies": "No",
    "customer_contract": "Two year",
    "customer_paperless_billing": "No",
    "customer_payment_method": "Bank transfer (automatic)",
    "customer_monthly_charges": 65.00,
    "customer_total_charges": "3900.00",
    "customer_threshold": 0.50,
}

DEMO_BATCH_CUSTOMERS: list[dict[str, Any]] = [
    {
        "customerID": "DEMO-001",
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
        "MonthlyCharges": 95.70,
        "TotalCharges": 191.40,
    },
    {
        "customerID": "DEMO-002",
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 60,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 65.00,
        "TotalCharges": 3900.00,
    },
    {
        "customerID": "DEMO-003",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 5,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 88.50,
        "TotalCharges": 442.50,
    },
    {
        "customerID": "DEMO-004",
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 36,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 61.20,
        "TotalCharges": 2203.20,
    },
    {
        "customerID": "DEMO-005",
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 82.40,
        "TotalCharges": 82.40,
    },
    {
        "customerID": "DEMO-006",
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 72,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 76.00,
        "TotalCharges": 5472.00,
    },
]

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
    """Render and synchronize an internet add-on input."""

    if internet_service == "No":
        st.session_state[key] = "No internet service"

        return st.selectbox(
            label,
            options=["No internet service"],
            disabled=True,
            key=key,
        )

    if (
        st.session_state.get(key)
        == "No internet service"
    ):
        st.session_state[key] = "No"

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

def initialize_customer_form() -> None:
    """Initialize customer form values once per Streamlit session."""

    for state_key, default_value in (
        CUSTOMER_FORM_DEFAULTS.items()
    ):
        st.session_state.setdefault(
            state_key,
            default_value,
        )


def load_customer_profile(
    profile: dict[str, Any],
) -> None:
    """Load one predefined profile into the customer form."""

    for state_key, value in profile.items():
        st.session_state[state_key] = value

def get_demo_batch_dataframe() -> pd.DataFrame:
    """Return built-in customer records for the batch-scoring demo."""

    return pd.DataFrame(
        DEMO_BATCH_CUSTOMERS
    ).copy()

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

def assign_risk_segment(probability: float) -> str:
    """Convert churn probability into a business-friendly risk segment."""

    if probability >= 0.75:
        return "Critical"

    if probability >= 0.50:
        return "High"

    if probability >= 0.25:
        return "Medium"

    return "Low"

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
    
    initialize_customer_form()
    
    st.markdown("#### Quick Start")
    
    st.caption(
        "Load an illustrative customer profile, review the inputs, "
        "and run the model without completing every field manually."
    )
    
    high_risk_column, low_risk_column, reset_column = (
        st.columns(3)
    )
    
    high_risk_column.button(
        "Load high-risk example",
        on_click=load_customer_profile,
        args=(HIGH_RISK_EXAMPLE,),
        width="stretch",
    )
    
    low_risk_column.button(
        "Load low-risk example",
        on_click=load_customer_profile,
        args=(LOW_RISK_EXAMPLE,),
        width="stretch",
    )
    
    reset_column.button(
        "Reset form",
        on_click=load_customer_profile,
        args=(CUSTOMER_FORM_DEFAULTS,),
        width="stretch",
    )
    
    st.divider()
    
    

    demographic_column, account_column = st.columns(2)

    with demographic_column:
        st.markdown("#### Customer Profile")

        gender = st.selectbox(
            "Gender",
            options=["Female", "Male"],
            key="customer_gender",
        )

        senior_citizen = st.selectbox(
            "Senior citizen",
            options=[0, 1],
            format_func=lambda value: (
                "Yes" if value == 1 else "No"
            ),
            key="customer_senior_citizen",
        )

        partner = st.selectbox(
            "Partner",
            options=["No", "Yes"],
            key="customer_partner",
        )

        dependents = st.selectbox(
            "Dependents",
            options=["No", "Yes"],
            key="customer_dependents",
        )

        tenure = st.number_input(
            "Tenure in months",
            min_value=0,
            max_value=120,
            step=1,
            key="customer_tenure",
        )

        phone_service = st.selectbox(
            "Phone service",
            options=["Yes", "No"],
            key="customer_phone_service",
        )
        
        if phone_service == "No":
            st.session_state[
                "customer_multiple_lines"
            ] = "No phone service"
        
        elif (
            st.session_state.get(
                "customer_multiple_lines"
            )
            == "No phone service"
        ):
            st.session_state[
                "customer_multiple_lines"
            ] = "No"

        if phone_service == "No":
            multiple_lines = st.selectbox(
                "Multiple lines",
                options=["No phone service"],
                disabled=True,
                key="customer_multiple_lines",
            )
        else:
            multiple_lines = st.selectbox(
                "Multiple lines",
                options=["No", "Yes"],
                key="customer_multiple_lines",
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
            key="customer_internet_service",
        )

        online_security = internet_addon_input(
            "Online security",
            internet_service,
            "customer_online_security",
        )

        online_backup = internet_addon_input(
            "Online backup",
            internet_service,
            "customer_online_backup",
        )

        device_protection = internet_addon_input(
            "Device protection",
            internet_service,
            "customer_device_protection",
        )

        tech_support = internet_addon_input(
            "Technical support",
            internet_service,
            "customer_tech_support",
        )

        streaming_tv = internet_addon_input(
            "Streaming TV",
            internet_service,
            "customer_streaming_tv",
        )

        streaming_movies = internet_addon_input(
            "Streaming movies",
            internet_service,
            "customer_streaming_movies",
        )

        contract = st.selectbox(
            "Contract",
            options=[
                "Month-to-month",
                "One year",
                "Two year",
            ],
            key="customer_contract",
        )

        paperless_billing = st.selectbox(
            "Paperless billing",
            options=["Yes", "No"],
            key="customer_paperless_billing"
        )

        payment_method = st.selectbox(
            "Payment method",
            options=[
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            key="customer_payment_method",
        )

        monthly_charges = st.number_input(
            "Monthly charges",
            min_value=0.0,
            step=0.50,
            key="customer_monthly_charges",
        )

        total_charges_text = st.text_input(
            "Total charges",
            help=(
                "Leave this field empty for a new customer "
                "who does not yet have accumulated charges."
            ),
            key="customer_total_charges",
        )

    threshold = st.slider(
        "Classification threshold",
        min_value=0.05,
        max_value=0.95,
        step=0.05,
        key="customer_threshold",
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
        "Score multiple customers, rank them by predicted churn risk, "
        "and identify the highest-priority retention group."
    )

    st.markdown("#### Data Source")

    batch_data_source = st.radio(
        "Choose how you want to provide customer data",
        options=[
            "Built-in demo",
            "Upload CSV",
        ],
        horizontal=True,
        key="batch_data_source",
    )

    uploaded_df: pd.DataFrame | None = None

    if batch_data_source == "Built-in demo":
        uploaded_df = get_demo_batch_dataframe()

        st.success(
            "Demo dataset loaded — ready for scoring."
        )

        st.caption(
            "These are illustrative customer profiles created "
            "specifically for demonstrating RetainAI."
        )

        demo_csv = uploaded_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download sample CSV",
            data=demo_csv,
            file_name="retainai_demo_customers.csv",
            mime="text/csv",
        )

    else:
        uploaded_file = st.file_uploader(
            "Upload customer CSV",
            type=["csv"],
        )

        if uploaded_file is not None:
            try:
                uploaded_df = pd.read_csv(
                    uploaded_file
                )
            except Exception as error:
                st.error(
                    "The uploaded CSV could not be read: "
                    f"{error}"
                )

    batch_threshold = st.slider(
        "Batch classification threshold",
        min_value=0.05,
        max_value=0.95,
        step=0.05,
        key="batch_threshold",
    )

if uploaded_df is not None:
    st.write(
        f"Rows: {len(uploaded_df):,} | "
        f"Columns: {uploaded_df.shape[1]}"
    )

    if uploaded_df.empty:
        st.warning(
            "The dataset does not contain any customer rows."
        )

    else:
        st.dataframe(
            uploaded_df.head(10),
            width="stretch",
        )

        if st.button(
            "Score customers",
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
                
                result_df["risk_segment"] = (
                    result_df["churn_probability"]
                    .apply(assign_risk_segment)
                )

                contact_limit = math.ceil(
                    len(result_df)
                    * RETENTION_CONTACT_RATE
                )

                priority_indexes = (
                    result_df["churn_probability"]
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
                
                highest_risk_row = result_df.iloc[0]

                highest_risk_probability = float(
                    highest_risk_row["churn_probability"]
                )
                
                average_risk_probability = float(
                    result_df["churn_probability"].mean()
                )
                
                predicted_churn_count = int(
                    result_df["predicted_churn"].sum()
                )
                
                predicted_churn_rate = (
                    predicted_churn_count
                    / len(result_df)
                )
                
                priority_customers = result_df.loc[
                    result_df["retention_priority"] == "Top 20%"
                ].copy()
                
                priority_customer_ids = (
                    priority_customers["customerID"]
                    .astype(str)
                    .tolist()
                    if "customerID" in priority_customers.columns
                    else []
                )
                
                risk_segment_counts = (
                    result_df["risk_segment"]
                    .value_counts()
                    .reindex(
                        ["Critical", "High", "Medium", "Low"],
                        fill_value=0,
                    )
                )
                
                st.markdown("#### Risk Distribution")

                segment_col_one, segment_col_two, segment_col_three, segment_col_four = (
                    st.columns(4)
                )
                
                segment_col_one.metric(
                    "Critical",
                    int(risk_segment_counts["Critical"]),
                )
                
                segment_col_two.metric(
                    "High",
                    int(risk_segment_counts["High"]),
                )
                
                segment_col_three.metric(
                    "Medium",
                    int(risk_segment_counts["Medium"]),
                )
                
                segment_col_four.metric(
                    "Low",
                    int(risk_segment_counts["Low"]),
                )
                
                st.divider()
                
                st.subheader("Executive Summary")
                
                st.write(
                    f"**{contact_limit} of {len(result_df)} customers** "
                    "should be prioritized for retention outreach based on "
                    "their predicted churn risk."
                )
                
                summary_col_one, summary_col_two, summary_col_three = (
                    st.columns(3)
                )
                
                summary_col_one.metric(
                    "Highest churn risk",
                    f"{highest_risk_probability:.1%}",
                )
                
                summary_col_two.metric(
                    "Average predicted risk",
                    f"{average_risk_probability:.1%}",
                )
                
                summary_col_three.metric(
                    "Predicted churn rate",
                    f"{predicted_churn_rate:.1%}",
                )
                
                if "customerID" in result_df.columns:
                    highest_risk_customer = str(
                        highest_risk_row["customerID"]
                    )
                
                    st.info(
                        f"Highest-risk customer: **{highest_risk_customer}** "
                        f"with a predicted churn probability of "
                        f"**{highest_risk_probability:.1%}**."
                    )
                
                if priority_customer_ids:
                    st.write(
                        "**Recommended retention outreach:** "
                        + ", ".join(priority_customer_ids)
                    )
                
                st.caption(
                    "These recommendations prioritize customers by model-generated "
                    "risk scores. They do not guarantee that a customer will churn "
                    "or that a retention action will prevent churn."
                )

                st.caption(
                    "Priority is assigned by probability ranking, "
                    "independently of the classification threshold."
                )
                
                result_df.insert(
                    0,
                    "risk_rank",
                    range(
                        1,
                        len(result_df) + 1,
                    ),
                )
                
                st.subheader("Detailed Customer Risk Ranking")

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
                    file_name="retainai_scoring_results.csv",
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

# RetainAI — Customer Churn Prediction and Retention Prioritization

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B)
![Docker](https://img.shields.io/badge/Deployment-Docker-2496ED)
![Model](https://img.shields.io/badge/Model-v1.0.0-purple)
[![RetainAI CI](https://github.com/abdulmuinn/retain-ai-customer-retention/actions/workflows/ci.yml/badge.svg)](https://github.com/abdulmuinn/retain-ai-customer-retention/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20Application-brightgreen)](https://retainai-customer-retention.streamlit.app)

## RetainAI in Action

> An end-to-end customer retention intelligence system — from churn
> prediction to actionable retention prioritization.

[**🚀 Open Live Demo**](https://retainai-customer-retention.streamlit.app)

### 1. Load Customer Data

Use the built-in demo or upload customer data for batch churn scoring.

![RetainAI Batch Scoring Data Source](docs/images/retainai-batch-executive-summary1.png)

### 2. Identify High-Risk Customers

RetainAI scores customers, assigns risk segments, and identifies the
highest-risk 20% for retention prioritization.

![RetainAI Risk Distribution](docs/images/retainai-batch-executive-summary2.png)

### 3. Turn Predictions into Retention Decisions

The executive summary translates model predictions into actionable
retention priorities, including the highest-risk customer, recommended
outreach group, and detailed customer risk ranking.

![RetainAI Executive Retention Summary](docs/images/retainai-batch-executive-summary3.png)

---

## At a Glance

| | |
|---|---|
| **Business Goal** | Prioritize customers most likely to churn |
| **Operational Constraint** | Retention team can contact only 20% of customers |
| **Champion Model** | Logistic Regression |
| **Test ROC-AUC** | 84.49% |
| **Recall@20%** | 51.60% |
| **Precision@20%** | 68.40% |
| **Lift@20%** | 2.57× |
| **Deployment** | Streamlit Cloud + FastAPI/Docker architecture |
| **Quality Assurance** | Pytest + GitHub Actions CI |
| **Model Distribution** | Versioned GitHub Release + SHA-256 verification |

### What RetainAI Delivers

**From raw customer data to an actionable retention priority list.**

```text
Customer Data
      ↓
Validated ML Pipeline
      ↓
Churn Probability
      ↓
Risk Segmentation
      ↓
Top 20% Priority Group
      ↓
Retention Outreach Decision
```


## Live Demo

Try the deployed application:

**[Open RetainAI Customer Retention System](https://retainai-customer-retention.streamlit.app)**

The public demo runs in direct prediction mode:

```text
Browser
   ↓
Streamlit Community Cloud
   ↓
Direct Prediction Client
   ↓
Verified Scikit-learn Model
```

The model artifact is downloaded from GitHub Releases and verified using
its SHA-256 checksum before being loaded.

The repository also includes a separate FastAPI prediction service and
Docker Compose deployment for production-oriented local execution.

The public demo may take a few moments to start after a period of
inactivity.

---

## Business Problem

A subscription-based company wants to reduce customer churn.

The retention team cannot contact every customer. Its operational
capacity is limited to approximately **20% of customers per month**.

Therefore, the primary business question is:

> Which 20% of customers should be prioritized to capture as many
> potential churners as possible?

The system ranks customers by churn probability and identifies the
highest-risk 20% as the retention priority group.

---

## Business Value

Traditional classification metrics alone do not directly answer the
retention team's operational problem.

RetainAI therefore evaluates the model using business-oriented ranking
metrics:

- **Recall@20%** — percentage of all churn customers captured in the
  highest-risk 20%
- **Precision@20%** — percentage of contacted customers who actually churn
- **Lift@20%** — concentration of churn in the priority group compared with
  the overall customer population

### Final Test Results

| Metric | Result |
|---|---:|
| Test customers | 1,057 |
| Customers contacted | 212 |
| Actual churn customers | 281 |
| Churn customers captured | 145 |
| Recall@20% | **51.60%** |
| Precision@20% | **68.40%** |
| Lift@20% | **2.57×** |

With only 20% of customers contacted, the model captures approximately
51.6% of all customers who actually churn.

The selected group is approximately 2.57 times more concentrated with
churn customers than the general population.

---

## Final Model Performance

The champion model is a Scikit-learn Logistic Regression pipeline.

| Metric | Final Test Score |
|---|---:|
| Accuracy | 80.70% |
| Precision | 67.58% |
| Recall | 52.67% |
| F1-score | 59.20% |
| ROC-AUC | **84.49%** |
| Average Precision | **65.74%** |

Accuracy is not used as the primary decision metric because the target
classes are imbalanced and the business operates under a limited contact
capacity.

---

## Model Selection

Three algorithms were compared using the same training and validation
splits.

| Model | ROC-AUC | Recall@20% | Precision@20% | Lift@20% |
|---|---:|---:|---:|---:|
| **Logistic Regression** | **0.8453** | **51.79%** | **68.40%** | **2.58×** |
| LightGBM | 0.8359 | 48.57% | 64.15% | 2.42× |
| Random Forest | 0.8210 | 46.43% | 61.32% | 2.31× |

Logistic Regression was selected because it:

- Produced the strongest business-oriented metrics
- Had the highest validation ROC-AUC
- Trained faster than the tree-based alternatives
- Was easier to explain and maintain
- Did not require additional complexity to outperform the baseline

Hyperparameter tuning was also performed using five-fold stratified
cross-validation. The tuned model did not improve the validation business
metrics, so the simpler baseline configuration was retained.

---

## System Architecture

```mermaid
flowchart LR
    U[User] --> S[Streamlit Dashboard]
    S -->|HTTP Request| A[FastAPI Service]
    A --> V[Input Validation Layer]
    V --> P[Prediction Service]
    P --> M[Scikit-learn Pipeline]
    M --> R[Logistic Regression]
    R --> O[Churn Probability]
    O --> S
```

### Docker Architecture

```mermaid
flowchart LR
    B[Browser] -->|localhost:8501| D[Streamlit Container]
    D -->|http://api:8000| A[FastAPI Container]
    A --> P[Validation and Prediction Layer]
    P --> M[Verified Model Artifact]
    G[GitHub Release v1.0.0] -->|Download during image build| M
```

Docker Compose creates an internal network where the Streamlit dashboard
communicates with the FastAPI service through the service hostname
`api`.

During the API image build, the versioned model artifact is downloaded
from GitHub Releases and verified using its SHA-256 checksum.

---

## Application Features

### Individual Prediction

Users can enter one customer profile and receive:

- Churn probability
- Churn classification
- Decision threshold
- Suggested retention actions

### Batch Scoring

Users can upload a CSV file and receive:

- Churn probability for every customer
- Predicted churn label
- Top 20% retention priority
- Downloadable scoring results

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check API and model availability |
| GET | `/model-info` | Display model metadata |
| POST | `/predict` | Score one customer |
| POST | `/predict-batch` | Score multiple customers |
| GET | `/docs` | Interactive Swagger documentation |

---

## Model Explainability

Explainability is implemented at three levels.

### Global Coefficients

Logistic Regression coefficients show which transformed features push
the model toward churn or no churn.

Examples of features associated with a higher churn score include:

- Month-to-month contract
- Fiber optic internet
- Electronic check payment
- No online security
- No technical support

Longer tenure and two-year contracts generally push predictions toward
no churn.

### Permutation Importance

Permutation importance measures how much ROC-AUC decreases when an
original feature is randomly shuffled.

The most important original features were:

1. Tenure
2. Contract
3. Internet service
4. Total charges
5. Monthly charges

![Permutation Feature Importance](reports/figures/permutation_feature_importance.png)

### Individual Explanation

For an individual customer, feature contributions are calculated on the
Logistic Regression log-odds scale.

![Individual Customer Explanation](reports/figures/individual_customer_explanation.png)

Explainability describes how the model produces a prediction. It does not
prove that a feature causes customer churn.

---

## Final Confusion Matrix

![Final Test Confusion Matrix](reports/figures/final_test_confusion_matrix.png)

At the default classification threshold of 0.50:

- True negatives: 705
- False positives: 71
- False negatives: 133
- True positives: 148

The Top 20% strategy uses probability ranking rather than the default
classification threshold, which is why its captured-churn count differs
from the confusion matrix.

---

## Model Artifact Distribution

The final champion model is published as a versioned GitHub Release asset.

### Release Information

| Item | Value |
|---|---|
| Release | `v1.0.0` |
| Artifact | `retainai_logistic_regression.joblib` |
| Framework | Scikit-learn |
| Python | 3.11 |
| Input features | 19 |
| Default threshold | 0.50 |

Release page:

```text
https://github.com/abdulmuinn/retain-ai-customer-retention/releases/tag/v1.0.0
```

Direct artifact URL:

```text
https://github.com/abdulmuinn/retain-ai-customer-retention/releases/download/v1.0.0/retainai_logistic_regression.joblib
```

Expected SHA-256:

```text
1493c3453fef21ea395ca9be72aadbf03f7b834b2a1bafcf5db74906bcc98905
```

The script below downloads the model and verifies its checksum before the
artifact is used:

```bash
python scripts/download_model.py
```

The `.joblib` artifact is intentionally excluded from Git version control.
This keeps the repository lightweight while preserving a reproducible,
versioned, and verifiable model distribution process.

Only load model artifacts from trusted sources. Python pickle-based
formats such as Joblib can execute code during deserialization.

---

## Technology Stack

### Machine Learning

- Python
- Pandas
- NumPy
- Scikit-learn
- LightGBM
- Joblib
- Jupyter Notebook

### Backend

- FastAPI
- Pydantic
- Uvicorn

### Frontend

- Streamlit
- HTTPX

### Deployment and Quality

- Docker
- Docker Compose
- GitHub Releases
- Pytest
- Health checks
- SHA-256 verification
- Runtime-specific dependency files

---

## Quick Start with Docker

### Prerequisites

Install:

- Git
- Docker Desktop
- Docker Compose

An internet connection is required during the first API image build so
Docker can download the versioned model artifact from GitHub Releases.

### 1. Clone the repository

```bash
git clone https://github.com/abdulmuinn/retain-ai-customer-retention.git
cd retain-ai-customer-retention
```

### 2. Build and run the application

```bash
docker compose up -d --build
```

During the API image build, Docker automatically:

1. Installs the API runtime dependencies
2. Downloads model version `v1.0.0` from GitHub Releases
3. Verifies the artifact using its SHA-256 checksum
4. Stores the verified model inside the API image
5. Starts the FastAPI and Streamlit services

No manual model placement is required.

### 3. Check service status

```bash
docker compose ps
```

Both services should report a healthy status:

```text
retainai-api-1         Up (healthy)
retainai-dashboard-1   Up (healthy)
```

### 4. Open the applications

| Service | Address |
|---|---|
| Streamlit dashboard | `http://localhost:8501` |
| FastAPI health check | `http://localhost:8000/health` |
| Swagger API documentation | `http://localhost:8000/docs` |

### 5. Stop the application

```bash
docker compose down
```

### Rebuild After Source Changes

```bash
docker compose up -d --build
```

### View Service Logs

```bash
docker compose logs --tail=100
```

Follow logs in real time:

```bash
docker compose logs -f
```

Press `Ctrl + C` to stop following logs without stopping the containers.

---

## Running Without Docker

### 1. Create an environment

```bash
conda create --name retain-ai python=3.11 -y
conda activate retain-ai
```

### 2. Install dependencies

```bash
python -m pip install -r requirements-api.txt
python -m pip install -r requirements-dashboard.txt
python -m pip install pytest
```

### 3. Download and verify the model

```bash
python scripts/download_model.py
```

Expected output:

```text
Downloading model version: v1.0.0
Model berhasil diunduh dan diverifikasi:
.../models/retainai_logistic_regression.joblib
```

If the model already exists and its checksum is valid, the script will
reuse the local artifact.

### 4. Start FastAPI

```bash
python -m uvicorn src.api.main:app --reload
```

### 5. Start Streamlit in another terminal

```bash
python -m streamlit run app/streamlit_app.py
```

---

## Running the Tests

Ensure the model is available first:

```bash
python scripts/download_model.py
```

Then run:

```bash
python -m pytest -q
```

Expected result:

```text
10 passed
```

The automated tests cover:

- Prediction service output
- Missing input features
- Invalid thresholds
- Business consistency validation
- API health endpoint
- Model information endpoint
- Individual prediction
- Batch prediction
- Invalid API input
- Unknown input fields

A dependency deprecation warning may appear in the current local test
environment. It does not cause a test failure.

---

## Dataset

The project uses the **IBM Telco Customer Churn** dataset.

Expected filename:

```text
data/raw/telco_customer_churn.csv
```

Dataset characteristics:

- 7,043 customer records
- 21 original columns
- Binary target: `Churn`
- Customer demographics
- Subscription services
- Contract information
- Billing and payment information

The raw dataset is not modified directly. Intermediate and processed data
should be stored separately.

See:

- [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md)
- [`data/raw/README.md`](data/raw/README.md)

---

## Reproducing the Machine Learning Workflow

Place the dataset at:

```text
data/raw/telco_customer_churn.csv
```

Run the notebooks in order:

```text
01_data_understanding.ipynb
02_exploratory_analysis.ipynb
03_baseline_model.ipynb
04_model_experiments.ipynb
05_champion_model_tuning.ipynb
06_final_model_evaluation.ipynb
07_model_explainability.ipynb
```

The final model artifact is generated by:

```text
06_final_model_evaluation.ipynb
```

and saved locally to:

```text
models/retainai_logistic_regression.joblib
```

The published production artifact is distributed through GitHub Releases.

---

## Project Structure

```text
retain-ai-customer-retention/
├── app/
│   ├── __init__.py
│   ├── api_client.py
│   ├── direct_client.py
│   ├── requirements.txt
│   └── streamlit_app.py
├── render.yaml  # optional Render deployment configuration
├── data/
│   ├── interim/
│   ├── processed/
│   └── raw/
├── docker/
│   ├── Dockerfile.api
│   └── Dockerfile.streamlit
├── models/
│   └── retainai_logistic_regression.joblib  # generated or downloaded locally
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_exploratory_analysis.ipynb
│   ├── 03_baseline_model.ipynb
│   ├── 04_model_experiments.ipynb
│   ├── 05_champion_model_tuning.ipynb
│   ├── 06_final_model_evaluation.ipynb
│   └── 07_model_explainability.ipynb
├── reports/
│   ├── figures/
│   └── *.csv
├── scripts/
│   ├── download_model.py
│   └── export_runtime_requirements.py
├── src/
│   ├── __init__.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   └── schemas.py
│   ├── features/
│   │   ├── __init__.py
│   │   └── customer_schema.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── predict.py
│   └── config.py
├── tests/
│   ├── test_api.py
│   └── test_predict.py
├── .dockerignore
├── .gitignore
├── compose.yaml
├── requirements-api.txt
├── requirements-dashboard.txt
└── README.md
```

---

## Important Limitations

This project is a portfolio-grade implementation and has several
limitations that must be considered before real business deployment.

- The dataset is a public benchmark dataset, not live company data.
- Churn definitions may differ between businesses.
- Customer lifetime value is not included.
- Retention offer cost is not included.
- Retention campaign success rate is unknown.
- Predictions indicate statistical relationships, not causality.
- Model calibration and probability monitoring should be evaluated.
- Data drift and model drift monitoring are not implemented.
- Fairness analysis requires further development.
- Business recommendations are rule-based and should be validated through
  controlled experiments.
- The model artifact is downloaded during the image build, so the first
  Docker build requires network access to GitHub Releases.

Before production deployment, the business should define:

- Cost of each retention offer
- Expected customer lifetime value
- Retention campaign conversion rate
- Operational definition of churn
- Acceptable false-positive and false-negative costs

---

## Roadmap

- [x] Data understanding and quality audit
- [x] Exploratory data analysis
- [x] Reproducible preprocessing pipeline
- [x] Model comparison
- [x] Business-oriented evaluation
- [x] Model tuning
- [x] Final test evaluation
- [x] Global and local explainability
- [x] Reusable prediction service
- [x] FastAPI endpoints
- [x] Streamlit dashboard
- [x] Automated tests
- [x] Docker Compose deployment
- [x] Publish model artifact through GitHub Releases
- [x] Add verified model artifact downloader
- [x] Download and verify the model during API image build
- [x] Add GitHub Actions CI
- [x] Add direct prediction mode for public Streamlit deployment
- [x] Deploy the application to a cloud platform
- [ ] Add structured logging and monitoring
- [ ] Add data-drift detection
- [ ] Add model-version tracking
- [ ] Add fairness evaluation
- [ ] Add probability calibration analysis

---

## Author

**Abdul Muin**

Machine Learning and AI Engineer focused on transforming data into
deployable, business-oriented machine learning systems.

GitHub: [abdulmuinn](https://github.com/abdulmuinn)

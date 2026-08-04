"""Konfigurasi path utama proyek RetainAI."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "retainai_logistic_regression.joblib"
)
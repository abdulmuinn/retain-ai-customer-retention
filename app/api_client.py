"""HTTP client untuk menghubungkan Streamlit dengan RetainAI API."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

import httpx


DEFAULT_API_URL = "http://127.0.0.1:8000"
DEFAULT_API_TIMEOUT = 30.0


def get_api_timeout() -> float:
    """Mengambil timeout API dari environment variable."""

    raw_timeout = os.getenv(
        "RETAINAI_API_TIMEOUT"
    )

    if raw_timeout is None:
        return DEFAULT_API_TIMEOUT

    try:
        timeout = float(raw_timeout)
    except ValueError:
        return DEFAULT_API_TIMEOUT

    return max(
        timeout,
        1.0,
    )


class RetainAIAPIError(RuntimeError):
    """Error ketika Streamlit gagal berkomunikasi dengan API."""


class RetainAIClient:
    """Client sederhana untuk RetainAI FastAPI service."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float | None = None,
    ) -> None:
        configured_url = (
            base_url
            or os.getenv("RETAINAI_API_URL")
            or DEFAULT_API_URL
        )

        self.base_url = configured_url.rstrip("/")
        self.timeout = (
            timeout
            if timeout is not None
            else get_api_timeout()
        )

    def _request(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"

        try:
            response = httpx.request(
                method=method,
                url=url,
                json=payload,
                timeout=self.timeout,
            )
        except httpx.RequestError as error:
            raise RetainAIAPIError(
                "Tidak dapat terhubung ke RetainAI API. "
                "Pastikan FastAPI sedang berjalan."
            ) from error

        if response.is_error:
            try:
                response_body = response.json()
                detail = response_body.get(
                    "detail",
                    response_body,
                )
            except ValueError:
                detail = response.text

            raise RetainAIAPIError(
                f"API mengembalikan status "
                f"{response.status_code}: {detail}"
            )

        return response.json()

    def health(self) -> dict[str, Any]:
        """Memeriksa status API."""

        return self._request(
            method="GET",
            path="/health",
        )

    def model_info(self) -> dict[str, Any]:
        """Mengambil informasi model."""

        return self._request(
            method="GET",
            path="/model-info",
        )

    def predict_one(
        self,
        customer: Mapping[str, Any],
        threshold: float = 0.50,
    ) -> dict[str, Any]:
        """Mengirim satu data pelanggan untuk diprediksi."""

        return self._request(
            method="POST",
            path="/predict",
            payload={
                "customer": dict(customer),
                "threshold": threshold,
            },
        )

    def predict_batch(
        self,
        customers: Sequence[Mapping[str, Any]],
        threshold: float = 0.50,
    ) -> list[dict[str, Any]]:
        """Mengirim beberapa pelanggan untuk diprediksi."""

        response = self._request(
            method="POST",
            path="/predict-batch",
            payload={
                "customers": [
                    dict(customer)
                    for customer in customers
                ],
                "threshold": threshold,
            },
        )

        return response["results"]
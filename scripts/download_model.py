"""Download dan verifikasi model artifact RetainAI."""

from __future__ import annotations

import hashlib
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIRECTORY = PROJECT_ROOT / "models"

MODEL_PATH = (
    MODEL_DIRECTORY
    / "retainai_logistic_regression.joblib"
)

MODEL_VERSION = os.getenv(
    "RETAINAI_MODEL_VERSION",
    "v1.0.0",
)

MODEL_URL = os.getenv(
    "RETAINAI_MODEL_URL",
    (
        "https://github.com/"
        "abdulmuinn/"
        "retain-ai-customer-retention/"
        f"releases/download/{MODEL_VERSION}/"
        "retainai_logistic_regression.joblib"
    ),
)

EXPECTED_SHA256 = os.getenv(
    "RETAINAI_MODEL_SHA256",
    (
        "1493c3453fef21ea395ca9be72aadbf03"
        "f7b834b2a1bafcf5db74906bcc98905"
    ),
).removeprefix("sha256:")


def calculate_sha256(
    file_path: Path,
) -> str:
    """Menghitung checksum SHA-256 sebuah file."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def verify_model(
    file_path: Path,
) -> bool:
    """Memeriksa apakah checksum model sesuai."""

    actual_sha256 = calculate_sha256(
        file_path
    )

    return (
        actual_sha256.lower()
        == EXPECTED_SHA256.lower()
    )


def download_model() -> None:
    """Mengunduh model apabila belum tersedia atau tidak valid."""

    MODEL_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    if MODEL_PATH.exists():
        if verify_model(MODEL_PATH):
            print(
                "Model sudah tersedia dan checksum valid:"
            )
            print(MODEL_PATH)
            return

        print(
            "Checksum model lokal tidak valid. "
            "Model akan diunduh ulang."
        )

    temporary_path = MODEL_PATH.with_suffix(
        ".joblib.part"
    )

    temporary_path.unlink(
        missing_ok=True
    )

    request = urllib.request.Request(
        MODEL_URL,
        headers={
            "User-Agent": (
                "RetainAI-model-downloader/1.0"
            ),
        },
    )

    print(f"Downloading model version: {MODEL_VERSION}")
    print(f"Source: {MODEL_URL}")

    try:
        with urllib.request.urlopen(
            request,
            timeout=60,
        ) as response:
            with temporary_path.open("wb") as output:
                shutil.copyfileobj(
                    response,
                    output,
                )

    except (
        urllib.error.URLError,
        TimeoutError,
    ) as error:
        temporary_path.unlink(
            missing_ok=True
        )

        raise RuntimeError(
            "Model gagal diunduh dari GitHub Release."
        ) from error

    actual_sha256 = calculate_sha256(
        temporary_path
    )

    if actual_sha256.lower() != EXPECTED_SHA256.lower():
        temporary_path.unlink(
            missing_ok=True
        )

        raise RuntimeError(
            "Checksum model tidak sesuai.\n"
            f"Expected: {EXPECTED_SHA256}\n"
            f"Actual  : {actual_sha256}"
        )

    temporary_path.replace(
        MODEL_PATH
    )

    print(
        "Model berhasil diunduh dan diverifikasi:"
    )
    print(MODEL_PATH)


if __name__ == "__main__":
    download_model()
"""Membuat requirements runtime dari environment aktif."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


REQUIREMENT_GROUPS: dict[str, tuple[str, ...]] = {
    "requirements-api.txt": (
        "fastapi",
        "uvicorn",
        "pydantic",
        "pandas",
        "numpy",
        "scipy",
        "scikit-learn",
        "joblib",
        "threadpoolctl",
    ),
    "requirements-dashboard.txt": (
        "streamlit",
        "pandas",
        "httpx",
    ),
}


def export_requirements(
    output_name: str,
    packages: tuple[str, ...],
) -> None:
    """Menyimpan versi package aktif ke file requirements."""

    requirement_lines: list[str] = []

    for package in packages:
        try:
            installed_version = version(package)
        except PackageNotFoundError as error:
            raise SystemExit(
                f"Package '{package}' belum tersedia "
                "di environment retain-ai."
            ) from error

        requirement_lines.append(
            f"{package}=={installed_version}"
        )

    output_path = Path(output_name)

    output_path.write_text(
        "\n".join(requirement_lines) + "\n",
        encoding="utf-8",
    )

    print(f"Created: {output_path}")


def main() -> None:
    """Membuat seluruh runtime requirements."""

    for output_name, packages in REQUIREMENT_GROUPS.items():
        export_requirements(
            output_name=output_name,
            packages=packages,
        )


if __name__ == "__main__":
    main()
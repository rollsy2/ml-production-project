"""Application configuration."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    app_env: str
    model_path: Path
    log_level: str
    test_size: float
    random_state: int


def load_settings() -> Settings:
    """Load and validate application settings."""

    load_dotenv()

    try:
        test_size = float(os.getenv("TEST_SIZE", "0.2"))
        random_state = int(os.getenv("RANDOM_STATE", "42"))
    except ValueError as exc:
        raise ValueError(
            "TEST_SIZE must be a float and RANDOM_STATE must be an integer."
        ) from exc

    log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper()

    if not 0 < test_size < 1:
        raise ValueError("TEST_SIZE must be between 0 and 1.")

    if random_state < 0:
        raise ValueError("RANDOM_STATE cannot be negative.")

    if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ValueError(f"Invalid LOG_LEVEL: {log_level}")

    return Settings(
        app_env=os.getenv("APP_ENV", "development").strip().lower(),
        model_path=Path(
            os.getenv("MODEL_PATH", "models/breast_cancer_pipeline.joblib")
        ),
        log_level=log_level,
        test_size=test_size,
        random_state=random_state,
    )

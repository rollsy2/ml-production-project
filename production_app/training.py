"""Model training."""

import logging

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from production_app.config import load_settings
from production_app.preprocessing import create_preprocessor

logger = logging.getLogger(__name__)


def create_pipeline() -> Pipeline:
    """Create preprocessing and model pipeline."""

    settings = load_settings()

    pipeline = Pipeline(
        steps=[
            ("scaler", create_preprocessor()),
            (
                "model",
                LogisticRegression(random_state=settings.random_state),
            ),
        ]
    )

    logger.info("ML pipeline created successfully")

    return pipeline


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    """Train the ML pipeline."""

    pipeline = create_pipeline()

    try:
        logger.info("Model training started")

        pipeline.fit(X_train, y_train)

        logger.info("Model training completed successfully")

        return pipeline

    except ValueError:
        logger.exception("Model training failed")
        raise

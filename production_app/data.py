"""Data loading and splitting."""

import logging

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from production_app.config import load_settings

logger = logging.getLogger(__name__)


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load Breast Cancer Wisconsin dataset."""

    try:
        dataset = load_breast_cancer()

        df = pd.DataFrame(
            dataset.data,
            columns=dataset.feature_names,
        )
        df["target"] = dataset.target

        X = df.drop("target", axis=1)
        y = df["target"]

        logger.info(
            "Dataset loaded: %d samples, %d features",
            X.shape[0],
            X.shape[1],
        )

        return X, y

    except (OSError, ValueError) as exc:
        logger.exception("Failed to load dataset")
        raise RuntimeError("Dataset loading failed.") from exc


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split data into training and testing sets."""

    settings = load_settings()

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=settings.test_size,
            random_state=settings.random_state,
            stratify=y,
        )

        logger.info(
            "Data split completed: train=%d, test=%d",
            len(X_train),
            len(X_test),
        )

        return X_train, X_test, y_train, y_test

    except ValueError:
        logger.exception("Failed to split dataset")
        raise

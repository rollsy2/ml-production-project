"""Model evaluation."""

import logging

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Evaluate the trained model."""

    try:
        logger.info("Model evaluation started")

        y_pred = model.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1_score": f1_score(y_test, y_pred, zero_division=0),
        }

        matrix = confusion_matrix(y_test, y_pred)

        for metric, value in metrics.items():
            logger.info("%s: %.4f", metric, value)

        logger.info("Confusion Matrix:\n%s", matrix)
        logger.info("Model evaluation completed")

        return metrics

    except ValueError:
        logger.exception("Model evaluation failed")
        raise

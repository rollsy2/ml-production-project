"""Main application workflows."""

import logging

import numpy as np

from production_app.data import load_data, split_data
from production_app.evaluation import evaluate_model
from production_app.model_service import (
    load_model,
    predict,
    save_model,
)
from production_app.training import train_model

logger = logging.getLogger(__name__)


def run_training() -> dict[str, float]:
    """Execute the complete training workflow."""

    logger.info("Training workflow started")

    X, y = load_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    model = train_model(X_train, y_train)

    metrics = evaluate_model(model, X_test, y_test)

    save_model(model)

    logger.info("Training workflow completed")

    return metrics


def run_prediction() -> np.ndarray:
    """Load saved model and generate a sample prediction."""

    logger.info("Prediction workflow started")

    X, _ = load_data()

    sample = X.iloc[[0]]

    model = load_model()

    prediction = predict(model, sample)

    logger.info("Predicted class: %s", prediction[0])

    return prediction

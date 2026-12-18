"""Model saving, loading, and prediction."""

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from production_app.config import load_settings

logger = logging.getLogger(__name__)


def save_model(
    model: Pipeline,
    model_path: Path | None = None,
) -> None:
    """Save the trained pipeline."""

    settings = load_settings()
    path = model_path or settings.model_path

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)

        logger.info("Model saved successfully at %s", path)

    except OSError as exc:
        logger.exception("Failed to save model")
        raise RuntimeError("Model saving failed.") from exc


def load_model(
    model_path: Path | None = None,
) -> Pipeline:
    """Load a previously saved pipeline."""

    settings = load_settings()
    path = model_path or settings.model_path

    try:
        model = joblib.load(path)

        if not isinstance(model, Pipeline):
            raise TypeError("Saved artifact is not an sklearn Pipeline.")

        logger.info("Model loaded successfully from %s", path)

        return model

    except FileNotFoundError:
        logger.exception("Saved model not found: %s", path)
        raise

    except (OSError, EOFError) as exc:
        logger.exception("Failed to load model")
        raise RuntimeError("Model loading failed.") from exc


def predict(
    model: Pipeline,
    X: pd.DataFrame,
) -> np.ndarray:
    """Generate predictions using the loaded pipeline."""

    if X.empty:
        raise ValueError("Prediction input cannot be empty.")

    predictions = model.predict(X)

    logger.info("Prediction completed for %d samples", len(X))

    return predictions


def predict_from_features(
    model: Pipeline,
    features: dict[str, float],
) -> np.ndarray:
    """Convert validated API features into the model's expected DataFrame."""

    expected_features = list(model.feature_names_in_)

    input_features = {name.replace("_", " "): value for name, value in features.items()}

    if set(input_features) != set(expected_features):
        raise ValueError("Input features do not match the trained model.")

    X = pd.DataFrame(
        [input_features],
        columns=expected_features,
    )

    return predict(model, X)

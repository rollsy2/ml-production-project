"""FastAPI application for serving the trained breast cancer model."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from production_app.logging_config import get_logger, setup_logging
from production_app.model_service import load_model, predict_from_features
from production_app.schemas import PredictionRequest, PredictionResponse

setup_logging()
logger = get_logger(__name__)

CLASS_LABELS: dict[int, str] = {
    0: "Malignant",
    1: "Benign",
}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the saved model once when the application starts."""

    app.state.model = None

    try:
        app.state.model = load_model()
        logger.info("API started successfully. Model is ready.")

    except (FileNotFoundError, RuntimeError, TypeError):
        logger.exception("API started without a loaded model.")

    yield


app = FastAPI(
    title="Breast Cancer Prediction API",
    description="API for breast cancer classification using a saved ML pipeline.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health_check(request: Request) -> JSONResponse:
    """Check whether the API and its model are ready."""

    model_loaded = request.app.state.model is not None

    if not model_loaded:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unhealthy",
                "model_loaded": False,
                "message": "The prediction model is unavailable.",
            },
        )

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": "healthy",
            "model_loaded": True,
            "message": "The API is ready to make predictions.",
        },
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_endpoint(
    payload: PredictionRequest,
    request: Request,
) -> PredictionResponse:
    """Predict the class of one breast cancer observation."""

    model = request.app.state.model

    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction model is currently unavailable.",
        )

    try:
        features = payload.model_dump()
        predictions = predict_from_features(model, features)

        predicted_class = int(predictions[0])
        predicted_label = CLASS_LABELS.get(predicted_class)

        if predicted_label is None:
            raise RuntimeError("Model returned an unsupported class.")

        return PredictionResponse(
            predicted_class=predicted_class,
            predicted_label=predicted_label,
        )

    except (ValueError, RuntimeError):
        logger.exception("Prediction failed.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction could not be completed.",
        ) from None

# Production Python – ML Classification & FastAPI

A machine learning classification project developed to practice building production-oriented Python applications. The project starts with a modular ML pipeline and extends it with a FastAPI backend for serving predictions through validated HTTP requests.

## Project Overview

The project uses the Breast Cancer Wisconsin dataset and a Logistic Regression model to classify tumors as **Malignant** or **Benign**.

The main focus is on:

- Structuring ML applications into reusable Python modules.
- Configuration management and logging.
- Training, evaluating, saving, and loading ML pipelines.
- Serving predictions through FastAPI.
- Validating API inputs and outputs using Pydantic.

## System Architecture

The project is organized into two connected workflows: **Model Development** and **Model Serving**.

The first workflow handles data loading, preprocessing, training, evaluation, and saving the fitted ML pipeline. The second workflow uses the saved pipeline to serve predictions through a FastAPI application with Pydantic input validation.

### Project Workflow

```mermaid
flowchart TD
    subgraph Training["Part 1 — Model Development"]
        A[run.py] --> B[main.py]
        B --> C[data.py]
        B --> D[training.py]
        B --> E[evaluation.py]
        B --> F[model_service.py]
        D --> G[preprocessing.py]
        D --> H[config.py]
        C --> H
        F --> H
        F --> I[(Saved ML Pipeline)]
    end

    subgraph Serving["Part 2 — Model Serving"]
        J[Uvicorn] --> K[api.py]
        K --> L[schemas.py]
        K --> M[model_service.py]
        M --> I
        K --> N[JSON Response]
    end
``` 

### Main Components

- **Model Development:** Responsible for preparing data, training and evaluating the ML pipeline, and saving the fitted model.
- **Model Serving:** Exposes the saved model through FastAPI endpoints.
- **Pydantic Schemas:** Validate incoming prediction requests and define the response structure.
- **Model Service:** Provides reusable model loading and inference functionality.
- **Configuration and Logging:** Centralize application settings and operational logging.

## ML Pipeline

The training workflow follows this process:

`Load Data → Split Data → Preprocess → Train → Evaluate → Save`

The preprocessing steps and Logistic Regression model are combined into a scikit-learn Pipeline to prevent data leakage and ensure consistent preprocessing during inference.

The fitted pipeline is saved as:

`models/breast_cancer_pipeline.joblib`

The API loads this existing artifact and uses it for inference. It does not retrain or refit the model during API requests.

## Evaluation Results

The model was evaluated on the test set (114 samples).

| Metric | Score |
|---|---:|
| Accuracy | 0.9825 |
| Precision | 0.9861 |
| Recall | 0.9861 |
| F1-score | 0.9861 |

**Confusion Matrix:**

```text
[[41  1]
 [ 1 71]]
```

These results are from the current training run and are included as a baseline evaluation.

## Project Structure

```text
ml-production-project/
│
├── notebooks/
│   └── 01_exploration.ipynb
│
├── production_app/
│   ├── __init__.py
│   ├── api.py
│   ├── config.py
│   ├── data.py
│   ├── evaluation.py
│   ├── logging_config.py
│   ├── main.py
│   ├── model_service.py
│   ├── preprocessing.py
│   ├── schemas.py
│   └── training.py
│
├── src/
│   └── ml_production_project/
│       └── __init__.py
│
├── models/
├── run.py
├── .env.example
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

## Getting Started

### Prerequisites

- Python
- Git
- uv

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
cd ml-production-project
```

### 2. Install Dependencies

```bash
uv sync
```

### 3. Configure Environment Variables

Create a `.env` file from the example:

```powershell
Copy-Item .env.example .env
```

### 4. Prepare the Saved Model

Generate the fitted model artifact by running:

```powershell
uv run python run.py train
```

This command loads the dataset, splits the data, creates the preprocessing and ML pipeline, trains and evaluates the model, then saves the fitted pipeline to:

`models/breast_cancer_pipeline.joblib`

This step is required before starting the API if the model artifact is not already available.

### 5. Run the Original Prediction Workflow

```powershell
uv run python run.py predict
```

This command loads the saved pipeline, selects a sample from the dataset, and generates a prediction without retraining the model.

Class labels:

- `0`: Malignant
- `1`: Benign

## FastAPI Model Serving

Assignment 02 extends the original project by exposing the saved ML pipeline through a FastAPI backend.

### API Workflow

The prediction flow is:

`HTTP/JSON Request → FastAPI Endpoint → Pydantic Validation → Saved ML Pipeline → JSON Response`

The API uses:

- **api.py:** Defines the FastAPI application and API endpoints.
- **schemas.py:** Defines Pydantic request and response schemas.
- **model_service.py:** Loads the saved pipeline and performs inference.

The model is loaded when the application starts. Prediction requests reuse the loaded fitted pipeline without retraining.

### Start the API

```powershell
uv run uvicorn production_app.api:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

### Interactive API Documentation

FastAPI automatically generates interactive documentation.

Open:

`http://127.0.0.1:8000/docs`

Use Swagger UI to inspect the endpoints and send requests.

To stop the server, press `Ctrl + C` in the terminal.

## API Endpoints

### 1. GET /health

Checks whether the API service is healthy and whether the saved model has been loaded successfully.

**Successful response: HTTP 200**

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

If the model cannot be loaded, the endpoint returns an unavailable service status with HTTP 503.

### 2. POST /predict

Accepts one observation containing the 30 required Breast Cancer Wisconsin features and returns the predicted class and its readable label.

**Request Body:**

```json
{
  "mean_radius": 17.99,
  "mean_texture": 10.38,
  "mean_perimeter": 122.8,
  "mean_area": 1001.0,
  "mean_smoothness": 0.1184,
  "mean_compactness": 0.2776,
  "mean_concavity": 0.3001,
  "mean_concave_points": 0.1471,
  "mean_symmetry": 0.2419,
  "mean_fractal_dimension": 0.07871,

  "radius_error": 1.095,
  "texture_error": 0.9053,
  "perimeter_error": 8.589,
  "area_error": 153.4,
  "smoothness_error": 0.006399,
  "compactness_error": 0.04904,
  "concavity_error": 0.05373,
  "concave_points_error": 0.01587,
  "symmetry_error": 0.03003,
  "fractal_dimension_error": 0.006193,

  "worst_radius": 25.38,
  "worst_texture": 17.33,
  "worst_perimeter": 184.6,
  "worst_area": 2019.0,
  "worst_smoothness": 0.1622,
  "worst_compactness": 0.6656,
  "worst_concavity": 0.7119,
  "worst_concave_points": 0.2654,
  "worst_symmetry": 0.4601,
  "worst_fractal_dimension": 0.1189
}
```

**Successful Response: HTTP 200**

```json
{
  "predicted_class": 0,
  "predicted_label": "Malignant"
}
```

Class labels:

| Predicted Class | Label |
|---|---|
| 0 | Malignant |
| 1 | Benign |

The request values above are an example observation. The response illustrates the expected response structure.

## Input Validation

The `PredictionRequest` Pydantic schema enforces the following rules:

- All 30 features are required.
- Every feature must be a numeric value accepted as a float.
- Feature values must be greater than or equal to zero.
- Additional or unexpected fields are rejected.

### Validation Errors

Invalid requests are rejected automatically by FastAPI and Pydantic.

| Scenario | HTTP Status |
|---|---:|
| Missing required feature | 422 Unprocessable Entity |
| Incorrect feature type | 422 Unprocessable Entity |
| Negative feature value | 422 Unprocessable Entity |
| Unexpected additional field | 422 Unprocessable Entity |
| Model unavailable | 503 Service Unavailable |

Validation errors include details identifying the invalid field and the reason for rejection.

## Code Quality

The project uses:

- **Ruff** for linting.
- **Black** for code formatting.
- **pre-commit** for automated code-quality checks before commits.

Run Ruff:

```powershell
uv run ruff check .
```

Check formatting with Black:

```powershell
uv run black --check .
```

Format Python files:

```powershell
uv run black production_app run.py
```

## Notes

- The saved model artifact is generated locally and is not committed to the repository.
- Run the training command before starting the API if the artifact is missing.
- Keep `.env`, credentials, and other sensitive information out of version control.
- The API uses the same fitted pipeline and feature order established in Assignment 01.
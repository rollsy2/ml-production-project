# Production Python – ML Classification

A simple machine learning project developed for learning purposes. The ML model is intentionally basic; the main goal is to practice transforming notebook experiments into a structured, modular Python application.

## Project Overview

The project uses the Breast Cancer Wisconsin dataset and a basic Logistic Regression model to classify tumors as Malignant or Benign.

The focus is on Python application structure, configuration management, logging, model saving/loading, and separating training from inference.

## ML Pipeline

The application follows this workflow:

`Load Data → Split Data → Preprocess → Train → Evaluate → Save → Load → Predict`

The preprocessing and model are combined in a scikit-learn Pipeline to prevent data leakage and ensure consistent preprocessing during prediction.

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
│   ├── config.py
│   ├── data.py
│   ├── evaluation.py
│   ├── logging_config.py
│   ├── main.py
│   ├── model_service.py
│   ├── preprocessing.py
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

### 4. Train the Model

```powershell
uv run python run.py train
```

This command loads the dataset, splits the data, creates the preprocessing and ML pipeline, trains and evaluates the model, then saves the fitted pipeline to:

`models/breast_cancer_pipeline.joblib`

Training progress and evaluation metrics are displayed through application logs.

### 5. Run Prediction

```powershell
uv run python run.py predict
```

This command loads the saved pipeline, selects a sample from the dataset, and generates a prediction without retraining the model.

The predicted class is displayed in the application logs:

- `0`: Malignant
- `1`: Benign

## Code Quality

The project uses:

- **Ruff** for linting.
- **Black** for code formatting.

Run checks:

```powershell
uv run ruff check .
uv run black --check .
```
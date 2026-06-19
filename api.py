"""FastAPI service for Heart Attack Logistic Regression model."""

from pathlib import Path
from typing import Literal
import warnings

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "TrainedOutput" / "model.joblib"
DATASET_PATH = BASE_DIR / "Data" / "heart.csv"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Missing model artifact: {MODEL_PATH}. "
        "Run the notebook to train and save the model before starting the API."
    )

clf = joblib.load(MODEL_PATH)

CATEGORICAL_FEATURES = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
NUMERIC_FEATURES = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]


def _compute_train_accuracy() -> float | None:
    if not DATASET_PATH.exists():
        warnings.warn(
            f"Cannot compute accuracy because dataset is missing at {DATASET_PATH}",
            stacklevel=2,
        )
        return None

    df = pd.read_csv(DATASET_PATH)
    required_cols = set(CATEGORICAL_FEATURES + NUMERIC_FEATURES + ["HeartDisease"])
    missing = required_cols.difference(df.columns)
    if missing:
        warnings.warn(f"Dataset missing expected columns: {sorted(missing)}", stacklevel=2)
        return None

    X = df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y = df["HeartDisease"]
    try:
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        return float(clf.score(X_train, y_train))
    except Exception as err:  # pragma: no cover - defensive
        warnings.warn(f"Failed to compute accuracy: {err}", stacklevel=2)
        return None


MODEL_TRAIN_ACCURACY = _compute_train_accuracy()


class HeartFeatures(BaseModel):
    Sex: Literal["M", "F"] = Field(default="M", description="Biological sex")
    ChestPainType: Literal["TA", "ATA", "NAP", "ASY"] = Field(default="ATA")
    RestingECG: Literal["Normal", "ST", "LVH"] = Field(default="Normal")
    ExerciseAngina: Literal["Y", "N"] = Field(default="N")
    ST_Slope: Literal["Up", "Flat", "Down"] = Field(default="Up")
    Age: int = Field(default=54, ge=0, le=120)
    RestingBP: int = Field(default=130, ge=0, le=300)
    Cholesterol: int = Field(default=240, ge=0, le=1000)
    FastingBS: Literal[0, 1] = Field(default=0)
    MaxHR: int = Field(default=150, ge=0, le=250)
    Oldpeak: float = Field(default=1.0, ge=-5, le=10)


app = FastAPI(
    title="Heart Attack Prediction API",
    description="Serves predictions from the logistic regression pipeline.",
    version="0.1.0",
)


@app.get("/")
def root():
    return {"message": "Heart Attack Prediction API. Use /predict to get risk scores."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return {"train_accuracy": MODEL_TRAIN_ACCURACY}


@app.post("/predict")
def predict(features: HeartFeatures):
    try:
        inputs = pd.DataFrame([features.dict()])
        proba = float(clf.predict_proba(inputs)[0, 1])
        pred = int(clf.predict(inputs)[0])
    except Exception as err:  # pragma: no cover - defensive catch
        raise HTTPException(status_code=500, detail=str(err)) from err

    return {
        "prediction": pred,
        "probability": proba,
        "accuracy": MODEL_TRAIN_ACCURACY,
        "train_accuracy": MODEL_TRAIN_ACCURACY,
        "explanation": (
            "prediction = 1 indicates likely heart disease; "
            "0 indicates low risk"
        ),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)



import json
import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]

MODEL = joblib.load(
    ROOT / "artifacts" / "churn_model_pipeline.joblib"
)

with open(ROOT / "artifacts" / "model_config.json") as f:
    CONFIG = json.load(f)

app = FastAPI(
    title="Customer Churn Prediction API",
    version="1.0.0"
)

class CustomerInput(BaseModel):
    gender: Literal["Male", "Female"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, le=120)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": CONFIG["model_name"]
    }

@app.post("/predict")
def predict(customer: CustomerInput):

    try:
        data = pd.DataFrame([customer.model_dump()])

        probability = float(
            MODEL.predict_proba(data)[0, 1]
        )

        prediction = int(
            probability >= CONFIG["decision_threshold"]
        )

        return {
            "status": "success",
            "churn_prediction": prediction,
            "churn_label": "Yes" if prediction else "No",
            "churn_probability": round(probability, 4),
            "decision_threshold": CONFIG["decision_threshold"]
        }

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Model inference unavailable. Manual review required."
        )

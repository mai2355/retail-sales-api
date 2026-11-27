
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

# Load the trained pipeline
model = joblib.load("retail_sales_pipeline.joblib")


class PredictionRequest(BaseModel):
    features: dict


# Features used during training
feature_names = [
    "Customer ID",
    "Payment Method",
    "Location",
    "Discount Applied",
    "Price Per Unit",
    "Quantity",
    "Total Spent"
]


@app.get("/")
def home():
    return {"message": "API is running"}


@app.post("/predict")
def predict(data: PredictionRequest):
    features = data.features

    missing_features = [
        name for name in feature_names if name not in features
    ]

    unexpected_features = [
        name for name in features if name not in feature_names
    ]

    if missing_features or unexpected_features:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Input features do not match the model requirements",
                "missing_features": missing_features,
                "unexpected_features": unexpected_features
            }
        )

    input_data = pd.DataFrame([features])

    prediction = model.predict(input_data)[0]

    return {"prediction": str(prediction)}

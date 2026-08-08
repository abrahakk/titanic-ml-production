import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

from src.pipeline import create_features


MODEL_PATH = "models/titanic_pipeline.pkl"

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Titanic Survival Prediction API",
    description="Machine learning API for Titanic survival prediction",
    version="1.0.0"
)


class Passenger(BaseModel):
    PassengerId: int
    Pclass: int
    Name: str
    Sex: str
    Age: float | None = None
    SibSp: int
    Parch: int
    Ticket: str
    Fare: float
    Cabin: str | None = None
    Embarked: str | None = None


@app.get("/")
def root():
    return {
        "message": "Titanic ML API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "loaded"
    }


@app.post("/predict")
def predict(passenger: Passenger):

    # Convert Pydantic object to dictionary
    data = passenger.model_dump()

    # Convert dictionary to DataFrame
    df = pd.DataFrame([data])

    # Apply the same feature engineering used during training
    features = create_features(df)

    # Make prediction
    prediction = model.predict(features)[0]

    # Get prediction probabilities
    probability = model.predict_proba(features)[0]

    return {
        "prediction": int(prediction),
        "probability_not_surviving": float(probability[0]),
        "probability_surviving": float(probability[1])
    }
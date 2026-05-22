from fastapi import FastAPI
import joblib
import pandas as pd

# Create FastAPI app
app = FastAPI()

# Load model and columns
model = joblib.load("app/model.pkl")
columns = joblib.load("app/columns.pkl")


@app.get("/")
def home():
    return {"message": "Churn Prediction API is running!"}


@app.post("/predict")
def predict(data: dict):

    # Convert input to dataframe
    df = pd.DataFrame([data])

    # Ensure all columns exist
    for col in columns:
        if col not in df.columns:
            df[col] = 0

    # Reorder columns
    df = df[columns]

    # Predict
    prediction = model.predict(df)[0]

    return {"prediction": int(prediction)}
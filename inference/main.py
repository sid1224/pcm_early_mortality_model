from fastapi import FastAPI, Request
import pandas as pd
import joblib

app = FastAPI()
model = joblib.load("fraud_model.joblib")

@app.get("/")
def root():
    return {"status": "Fraud model is live"}

@app.post("/predict")
def predict(req: Request):
    data = pd.DataFrame([req.json()])
    result = model.predict(data)
    return {"prediction": result.tolist()}

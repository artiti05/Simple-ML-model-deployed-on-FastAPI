import os
import pickle
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="Student Exam Pass/Fail Predictor API",
    description="A simple ML API deployment to predict whether a student will pass an exam based on study hours, attendance, sleep hours, and mock exam score.",
    version="1.0.0"
)

# Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

# Load model pipeline on startup
model = None

@app.on_event("startup")
def load_model():
    global model
    if not os.path.exists(MODEL_PATH):
        # We raise a runtime error so that the user knows to train the model first.
        print(f"WARNING: Model file not found at {MODEL_PATH}. Please run train_model.py first.")
        return
    
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        print("Model pipeline loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {str(e)}")

class StudentFeatures(BaseModel):
    study_hours: float = Field(..., description="Number of hours spent studying per week (0 to 40)", ge=0.0, le=40.0, json_schema_extra={"example": 15.5})
    attendance_rate: float = Field(..., description="Percentage of lectures attended (0 to 100)", ge=0.0, le=100.0, json_schema_extra={"example": 85.0})
    sleep_hours: float = Field(..., description="Average daily hours of sleep (0 to 24)", ge=0.0, le=24.0, json_schema_extra={"example": 7.0})
    mock_exam_score: float = Field(..., description="Score on a mock exam (0 to 100)", ge=0.0, le=100.0, json_schema_extra={"example": 68.5})

class PredictionResponse(BaseModel):
    passed_prediction: int = Field(..., description="Predicted outcome: 1 for Pass, 0 for Fail")
    label: str = Field(..., description="Human-readable prediction ('Pass' or 'Fail')")
    pass_probability: float = Field(..., description="Probability of passing (0.0 to 1.0)")

@app.get("/")
def read_root():
    return {
        "project": "Exam Pass/Fail Prediction Model Deployment",
        "status": "API is online",
        "docs_url": "/docs",
        "features_required": [
            "study_hours",
            "attendance_rate",
            "sleep_hours",
            "mock_exam_score"
        ],
        "model_loaded": model is not None
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(features: StudentFeatures):
    global model
    if model is None:
        # Try to load again if it wasn't loaded during startup
        if os.path.exists(MODEL_PATH):
            load_model()
        
        if model is None:
            raise HTTPException(status_code=503, detail="Model pipeline is not loaded. Please train the model using train_model.py first.")
        
    # Convert input Pydantic model to a pandas DataFrame with correct feature names
    input_data = pd.DataFrame([{
        'study_hours': features.study_hours,
        'attendance_rate': features.attendance_rate,
        'sleep_hours': features.sleep_hours,
        'mock_exam_score': features.mock_exam_score
    }])
    
    try:
        # Perform prediction and extract probabilities
        prediction = int(model.predict(input_data)[0])
        probabilities = model.predict_proba(input_data)[0]
        # probability of class 1 (Pass)
        pass_prob = float(probabilities[1])
        
        label = "Pass" if prediction == 1 else "Fail"
        
        return PredictionResponse(
            passed_prediction=prediction,
            label=label,
            pass_probability=round(pass_prob, 4)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

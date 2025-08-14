from fastapi import FastAPI
from pydantic import BaseModel
import joblib
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # frontend dev server
    allow_credentials=True,
    allow_methods=["*"],  # allow all HTTP methods (including OPTIONS)
    allow_headers=["*"],  # allow all headers
)

# Load all models
models = joblib.load("models.pkl")

# Reverse mapping for numeric predictions
reverse_mapping = {0: "deficient", 1: "optimal", 2: "elevated"}


@app.get("/")  # root route
def home():
    return {"message": "API is working"}

# Define request schema
class PredictRequest(BaseModel):
    carb_sugar_intake: float
    exercise_intensity: float
    sleep_quality: float
    screen_time_before_bed: float
    stress_level: float
    sun_exposure: float
    meat: float
    dairy: float
@app.post("/predict")
def predict(data: PredictRequest):
    # Map frontend keys to Excel column names
    input_data = {
        "Carb/Sugar Intake(grams)": data.carb_sugar_intake,
        "Exercise Intensity(minutes)": data.exercise_intensity,
        "Sleep Quality(hours)": data.sleep_quality,
        "Screen Time Before Bed(minutes)": data.screen_time_before_bed,
        "Stress Level(1-10 rating)": data.stress_level,
        "Sun Exposure(minutes)": data.sun_exposure,
        "Meat(grams)": data.meat,
        "dairy(grams)": data.dairy
    }

    # Convert to DataFrame
    df = pd.DataFrame([input_data])

    # Run predictions
    predictions = {}
    predictions["insulin"] = reverse_mapping[models['insulin'].predict(df[["Carb/Sugar Intake(grams)", "Exercise Intensity(minutes)"]])[0]]
    predictions["cortisol"] = reverse_mapping[models['cortisol'].predict(df[["Exercise Intensity(minutes)", "Stress Level(1-10 rating)"]])[0]]
    predictions["melatonin"] = reverse_mapping[models['melatonin'].predict(df[["Sleep Quality(hours)", "Screen Time Before Bed(minutes)"]])[0]]
    predictions["vitamin_d3"] = reverse_mapping[models['d3'].predict(df[["Sun Exposure(minutes)"]])[0]]
    predictions["vitamin_b12"] = reverse_mapping[models['b12'].predict(df[["dairy(grams)", "Meat(grams)"]])[0]]
    predictions["iron"] = reverse_mapping[models['iron'].predict(df[["Meat(grams)", "dairy(grams)"]])[0]]

    return {"predictions": predictions}
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib

from data_processing import clean_text

app = FastAPI(title="Airline Sentiment API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
model = joblib.load("models/best_model.joblib")


class Tweet(BaseModel):
    text: str


@app.post("/predict")
def predict(tweet: Tweet):
    label = model.predict([clean_text(tweet.text)])[0]
    return {"text": tweet.text, "sentiment": label}
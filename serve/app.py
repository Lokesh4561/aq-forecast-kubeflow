"""FastAPI service that serves the published PM2.5 model.

    uvicorn serve.app:app --reload
    POST /predict  {"city": "Delhi", "pm2_5": [...last 24+ hourly values, oldest first...],
                    "pm10": 120, "nitrogen_dioxide": 30, "carbon_monoxide": 600}
"""
import os
from datetime import datetime, timedelta

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model.joblib")
app = FastAPI(title="PM2.5 forecast (Kubeflow-trained model)")
_bundle = None


def bundle():
    global _bundle
    if _bundle is None:
        if not os.path.exists(MODEL_PATH):
            raise HTTPException(503, "no published model yet - run the pipeline first")
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


class Readings(BaseModel):
    city: str
    pm2_5: list[float] = Field(min_length=25, description="last 25+ hourly PM2.5 values, oldest first")
    pm10: float
    nitrogen_dioxide: float
    carbon_monoxide: float
    as_of: datetime | None = None


def build_features(r: Readings, b: dict) -> pd.DataFrame:
    if r.city not in b["city_codes"]:
        raise HTTPException(422, f"unknown city {r.city!r}")
    s = r.pm2_5
    as_of = r.as_of or datetime.now()
    target = as_of + timedelta(hours=b["horizon_hours"])
    row = {f"pm25_lag{k}": s[-1 - k] for k in (0, 1, 2, 3, 6, 12, 24)}
    row.update({"pm10_lag0": r.pm10, "no2_lag0": r.nitrogen_dioxide, "co_lag0": r.carbon_monoxide,
                "pm25_roll6": sum(s[-6:]) / 6, "pm25_roll24": sum(s[-24:]) / 24,
                "hour": target.hour, "dow": target.weekday(), "city_code": b["city_codes"][r.city]})
    return pd.DataFrame([row])[b["features"]]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": os.path.exists(MODEL_PATH)}


@app.post("/predict")
def predict(r: Readings):
    b = bundle()
    value = float(b["model"].predict(build_features(r, b))[0])
    return {"city": r.city, "horizon_hours": b["horizon_hours"], "pm2_5_forecast": round(max(value, 0.0), 1)}

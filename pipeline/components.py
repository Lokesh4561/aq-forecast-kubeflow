"""Kubeflow Pipelines (KFP v2) components for the PM2.5 forecasting pipeline.

Each component is a self-contained lightweight Python component, so the same code runs
locally (kfp.local), in GitHub Actions and on Vertex AI Pipelines without a custom image.
"""
from kfp import dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output

BASE_IMAGE = "python:3.11-slim"
PKGS = ["pandas==2.2.3", "numpy==2.1.3", "scikit-learn==1.5.2", "joblib==1.4.2", "requests>=2.33,<3"]


@dsl.component(base_image=BASE_IMAGE, packages_to_install=PKGS)
def ingest(past_days: int, offline: bool, raw: Output[Dataset], stats: Output[Metrics]):
    """Pull hourly air quality for 20 Indian cities from Open-Meteo (one batched request).

    offline=True builds a small synthetic dataset instead; it is only used by the tests.
    """
    import time

    import numpy as np
    import pandas as pd
    import requests

    cities = [
        ("Delhi", 28.6139, 77.2090), ("Mumbai", 19.0760, 72.8777), ("Bengaluru", 12.9716, 77.5946),
        ("Kolkata", 22.5726, 88.3639), ("Chennai", 13.0827, 80.2707), ("Hyderabad", 17.3850, 78.4867),
        ("Pune", 18.5204, 73.8567), ("Ahmedabad", 23.0225, 72.5714), ("Jaipur", 26.9124, 75.7873),
        ("Lucknow", 26.8467, 80.9462), ("Kanpur", 26.4499, 80.3319), ("Patna", 25.5941, 85.1376),
        ("Chandigarh", 30.7333, 76.7794), ("Bhopal", 23.2599, 77.4126), ("Nagpur", 21.1458, 79.0882),
        ("Visakhapatnam", 17.6868, 83.2185), ("Vijayawada", 16.5062, 80.6480), ("Kochi", 9.9312, 76.2673),
        ("Guwahati", 26.1445, 91.7362), ("Varanasi", 25.3176, 82.9739),
    ]
    cols = ["pm2_5", "pm10", "nitrogen_dioxide", "carbon_monoxide"]

    if offline:
        rng = np.random.default_rng(7)
        ts = pd.date_range(end=pd.Timestamp.now().floor("h"), periods=past_days * 24, freq="h")
        frames = []
        for i, (city, _, _) in enumerate(cities[:5]):
            base = 30 + 10 * i
            daily = 15 * np.sin(2 * np.pi * (ts.hour - 6) / 24)
            noise = rng.normal(0, 4, len(ts)).cumsum() * 0.2
            pm25 = np.clip(base + daily + noise, 1, None)
            frames.append(pd.DataFrame({"city": city, "ts": ts, "pm2_5": pm25, "pm10": pm25 * 1.6,
                                        "nitrogen_dioxide": 20 + daily / 2, "carbon_monoxide": 400 + 5 * pm25}))
        df = pd.concat(frames, ignore_index=True)
    else:
        params = {
            "latitude": ",".join(str(c[1]) for c in cities),
            "longitude": ",".join(str(c[2]) for c in cities),
            "hourly": ",".join(cols), "timezone": "Asia/Kolkata", "past_days": past_days, "forecast_days": 0,
        }
        for attempt in range(4):
            try:
                resp = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", params=params, timeout=90)
                resp.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt * 5)
        payloads = resp.json()
        payloads = payloads if isinstance(payloads, list) else [payloads]
        frames = []
        for (city, _, _), p in zip(cities, payloads):
            h = p["hourly"]
            frames.append(pd.DataFrame({"city": city, "ts": pd.to_datetime(h["time"]), **{c: h[c] for c in cols}}))
        df = pd.concat(frames, ignore_index=True)
        df = df[df["ts"] <= pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)]

    df.to_parquet(raw.path, index=False)
    stats.log_metric("rows", int(len(df)))
    stats.log_metric("cities", int(df["city"].nunique()))


@dsl.component(base_image=BASE_IMAGE, packages_to_install=PKGS)
def validate(raw: Input[Dataset], max_null_rate: float, clean: Output[Dataset], report: Output[Metrics]):
    """Data quality gate: schema, null rate, value ranges, duplicates and freshness. Fails the run if broken."""
    import pandas as pd

    df = pd.read_parquet(raw.path)
    required = {"city", "ts", "pm2_5", "pm10", "nitrogen_dioxide", "carbon_monoxide"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    null_rate = float(df["pm2_5"].isna().mean())
    dupes = int(df.duplicated(["city", "ts"]).sum())
    out_of_range = int(((df["pm2_5"] < 0) | (df["pm2_5"] > 2000)).sum())
    age_h = float((df["ts"].max() - df.groupby("city")["ts"].max().min()).total_seconds() / 3600)

    report.log_metric("pm25_null_rate", round(null_rate, 4))
    report.log_metric("duplicate_rows", dupes)
    report.log_metric("out_of_range_rows", out_of_range)
    report.log_metric("max_city_lag_hours", round(age_h, 1))

    problems = []
    if null_rate > max_null_rate:
        problems.append(f"pm2_5 null rate {null_rate:.1%} > {max_null_rate:.0%}")
    if age_h > 6:
        problems.append(f"a city is {age_h:.0f}h behind the newest data")
    if problems:
        raise ValueError("data quality checks failed: " + "; ".join(problems))

    df = df.drop_duplicates(["city", "ts"])
    df = df[(df["pm2_5"] >= 0) & (df["pm2_5"] <= 2000)]
    df = df.sort_values(["city", "ts"])
    num = ["pm2_5", "pm10", "nitrogen_dioxide", "carbon_monoxide"]
    df[num] = df.groupby("city")[num].transform(lambda s: s.interpolate(limit=3))
    df = df.dropna(subset=["pm2_5"])
    report.log_metric("clean_rows", int(len(df)))
    df.to_parquet(clean.path, index=False)


@dsl.component(base_image=BASE_IMAGE, packages_to_install=PKGS)
def train(clean: Input[Dataset], horizon_hours: int, test_days: int,
          model: Output[Model], test_set: Output[Dataset], metrics: Output[Metrics]):
    """Build lag features and train a gradient-boosted model that forecasts PM2.5 `horizon_hours` ahead.

    Time-based split: the last `test_days` days are held out for evaluation (no leakage).
    """
    import joblib
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingRegressor

    df = pd.read_parquet(clean.path).sort_values(["city", "ts"])
    g = df.groupby("city")
    for lag in (0, 1, 2, 3, 6, 12, 24):
        df[f"pm25_lag{lag}"] = g["pm2_5"].shift(lag)
    df["pm25_roll6"] = g["pm2_5"].transform(lambda s: s.rolling(6).mean())
    df["pm25_roll24"] = g["pm2_5"].transform(lambda s: s.rolling(24).mean())
    df["pm10_lag0"] = df["pm10"]
    df["no2_lag0"] = df["nitrogen_dioxide"]
    df["co_lag0"] = df["carbon_monoxide"]
    target_ts = df["ts"] + pd.Timedelta(hours=horizon_hours)
    df["hour"] = target_ts.dt.hour
    df["dow"] = target_ts.dt.dayofweek
    df["city_code"] = df["city"].astype("category").cat.codes
    df["target"] = g["pm2_5"].shift(-horizon_hours)
    feats = [c for c in df.columns if c.endswith(("lag0", "lag1", "lag2", "lag3", "lag6", "lag12", "lag24"))
             or c.startswith("pm25_roll")] + ["hour", "dow", "city_code"]
    df = df.dropna(subset=feats + ["target"])

    cutoff = df["ts"].max() - pd.Timedelta(days=test_days)
    tr, te = df[df["ts"] <= cutoff], df[df["ts"] > cutoff]
    if len(tr) < 200 or len(te) < 24:
        raise ValueError(f"not enough data to train (train={len(tr)}, test={len(te)})")

    reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, categorical_features=[feats.index("city_code")],
                                        random_state=42)
    reg.fit(tr[feats], tr["target"])

    cities = dict(enumerate(df["city"].astype("category").cat.categories))
    joblib.dump({"model": reg, "features": feats, "horizon_hours": horizon_hours,
                 "city_codes": {v: k for k, v in cities.items()}}, model.path)
    model.metadata.update({"framework": "scikit-learn", "horizon_hours": horizon_hours, "features": len(feats)})
    te.to_parquet(test_set.path, index=False)
    metrics.log_metric("train_rows", int(len(tr)))
    metrics.log_metric("test_rows", int(len(te)))


@dsl.component(base_image=BASE_IMAGE, packages_to_install=PKGS)
def evaluate(model: Input[Model], test_set: Input[Dataset], max_ratio_to_baseline: float,
             metrics: Output[Metrics]) -> bool:
    """Compare the model with a persistence baseline (PM2.5 stays the same). Returns True to promote."""
    import joblib
    import numpy as np
    import pandas as pd

    bundle = joblib.load(model.path)
    te = pd.read_parquet(test_set.path)
    pred = bundle["model"].predict(te[bundle["features"]])
    y = te["target"].to_numpy()
    mae = float(np.mean(np.abs(pred - y)))
    base = float(np.mean(np.abs(te["pm25_lag0"].to_numpy() - y)))
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    ratio = mae / base if base else 1.0

    metrics.log_metric("mae", round(mae, 2))
    metrics.log_metric("rmse", round(rmse, 2))
    metrics.log_metric("baseline_mae", round(base, 2))
    metrics.log_metric("improvement_vs_baseline_pct", round((1 - ratio) * 100, 1))
    promote = ratio <= max_ratio_to_baseline
    metrics.log_metric("promoted", int(promote))
    return promote


@dsl.component(base_image=BASE_IMAGE, packages_to_install=PKGS)
def publish(model: Input[Model], served_model: Output[Model]):
    """Promote the model: copy it to the serving artifact with a small model card."""
    import json
    import shutil

    shutil.copy(model.path, served_model.path)
    served_model.metadata.update({**model.metadata, "stage": "production"})
    with open(served_model.path + ".card.json", "w") as f:
        json.dump(served_model.metadata, f, indent=2)

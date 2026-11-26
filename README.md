# PM2.5 Forecasting Pipeline on Kubeflow

A **Kubeflow Pipelines (KFP v2)** ML pipeline that forecasts PM2.5 air pollution **3 hours ahead** for **20 Indian cities**.
It has five steps: ingest, data quality checks, training, evaluation against a baseline, and publishing. A model only goes to the **FastAPI** service if it beats the baseline.

The same compiled pipeline runs **locally with `kfp.local`** (no cluster), in **GitHub Actions** every week, and on **Vertex AI Pipelines** (Google's managed Kubeflow).

```
ingest ──► validate ──► train ──► evaluate ──► [if better than baseline] publish ──► FastAPI /predict
(Open-Meteo,  (quality    (lag      (MAE vs
 20 cities,    gate:       features,  "no change"
 60 days)      nulls,      gradient   baseline)
               ranges,     boosting)
               freshness)
```

## What each step does

| Step | What it does |
|---|---|
| **ingest** | One batched API call to Open-Meteo for 60 days of hourly PM2.5, PM10, NO₂ and CO in 20 cities, with retries and backoff |
| **validate** | Quality gate: checks schema, null rate, value ranges, duplicates and freshness. **Fails the run** if the data is bad, then cleans it (dedupe, short-gap interpolation) |
| **train** | Builds lag and rolling features (1–24 h), hour of day and city, then trains a `HistGradientBoostingRegressor`. The **time-based split** holds out the last 7 days so there's no leakage |
| **evaluate** | Measures MAE and RMSE against a **persistence baseline** ("PM2.5 stays the same") and returns `promote = True/False` |
| **publish** | Runs only when promoted (`dsl.If`). Copies the model to the serving artifact with a model card |

## Results

Latest run (60 days of hourly data, 20 cities, last 7 days held out, 3-hour-ahead forecast):

| Metric | Value |
|---|---|
| Rows ingested | 28,800 (0% nulls, 0 duplicates) |
| Model MAE | **7.24 µg/m³** |
| Baseline MAE (no change) | 10.12 µg/m³ |
| Improvement | **28.5% better than baseline → model promoted** |

Every weekly run updates [`artifacts/run_summary.json`](artifacts/run_summary.json).

## Run it

```bash
pip install -r requirements.txt

python run_local.py            # full pipeline on real data (needs internet)
python run_local.py --offline  # synthetic data, no internet

uvicorn serve.app:app --reload # serve the published model at http://127.0.0.1:8000/docs
pytest -q                      # compile check, quality gate test, end-to-end run, API test
```

**On Vertex AI Pipelines (optional):**

```bash
python -m pipeline.pipeline    # compile -> pipeline.yaml
python vertex/submit.py --project MY_PROJECT --bucket gs://MY_BUCKET
```

## CI/CD (GitHub Actions)

- **CI** (every push): compiles the pipeline, then runs the tests, including a full offline pipeline run and an API test.
- **Train** (weekly, or by hand): runs the real pipeline, uploads the model as a build artifact, and commits the run summary and model card.

## Tech

Kubeflow Pipelines v2 (KFP SDK, `kfp.local`, `dsl.If`, artifacts and metrics) · Python · pandas · scikit-learn · FastAPI · GitHub Actions · Vertex AI Pipelines

Data: [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api) (free, no key). Related project: [India Air Quality Pipeline](https://github.com/Lokesh4561/india-air-quality-pipeline).

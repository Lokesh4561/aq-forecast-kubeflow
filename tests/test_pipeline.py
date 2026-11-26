"""Tests: the pipeline compiles, runs end to end offline, the quality gate fails bad data, and the API serves."""
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


class FakeMetrics:
    def __init__(self):
        self.values = {}

    def log_metric(self, k, v):
        self.values[k] = v


def test_pipeline_compiles(tmp_path):
    from kfp import compiler

    from pipeline.pipeline import aq_pipeline

    out = tmp_path / "p.yaml"
    compiler.Compiler().compile(aq_pipeline, str(out))
    text = out.read_text()
    for task in ("ingest", "validate", "train", "evaluate", "publish"):
        assert f"comp-{task}" in text


def test_quality_gate_rejects_bad_data(tmp_path):
    from pipeline.components import validate

    ts = pd.date_range("2026-01-01", periods=48, freq="h")
    df = pd.DataFrame({"city": "Delhi", "ts": ts, "pm2_5": [None] * 30 + [50.0] * 18,
                       "pm10": 80.0, "nitrogen_dioxide": 20.0, "carbon_monoxide": 400.0})
    raw = tmp_path / "raw.parquet"
    df.to_parquet(raw)
    with pytest.raises(ValueError, match="null rate"):
        validate.python_func(raw=SimpleNamespace(path=str(raw)), max_null_rate=0.1,
                             clean=SimpleNamespace(path=str(tmp_path / "c.parquet")), report=FakeMetrics())


def test_end_to_end_offline_and_api():
    subprocess.run([sys.executable, "run_local.py", "--offline", "--past-days", "30"], cwd=ROOT, check=True,
                   capture_output=True)
    summary = json.load(open(os.path.join(ROOT, "artifacts", "run_summary.json")))
    assert summary["published"] is True
    assert summary["tasks"]["evaluate"]["mae"] < summary["tasks"]["evaluate"]["baseline_mae"]

    from fastapi.testclient import TestClient

    from serve.app import app

    client = TestClient(app)
    body = {"city": "Delhi", "pm2_5": [40.0 + i % 5 for i in range(30)], "pm10": 70, "nitrogen_dioxide": 25,
            "carbon_monoxide": 500}
    r = client.post("/predict", json=body)
    assert r.status_code == 200 and r.json()["pm2_5_forecast"] >= 0
    assert client.post("/predict", json={**body, "city": "Atlantis"}).status_code == 422

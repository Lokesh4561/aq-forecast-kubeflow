"""PM2.5 forecasting pipeline: ingest -> validate -> train -> evaluate -> (if better than baseline) publish."""
from kfp import compiler, dsl

from pipeline.components import evaluate, ingest, publish, train, validate


@dsl.pipeline(name="aq-pm25-forecast", description="Forecast PM2.5 for 20 Indian cities, gated on beating a baseline")
def aq_pipeline(past_days: int = 60, horizon_hours: int = 3, test_days: int = 7,
                max_null_rate: float = 0.10, max_ratio_to_baseline: float = 0.95, offline: bool = False):
    raw = ingest(past_days=past_days, offline=offline)
    clean = validate(raw=raw.outputs["raw"], max_null_rate=max_null_rate)
    trained = train(clean=clean.outputs["clean"], horizon_hours=horizon_hours, test_days=test_days)
    ev = evaluate(model=trained.outputs["model"], test_set=trained.outputs["test_set"],
                  max_ratio_to_baseline=max_ratio_to_baseline)
    with dsl.If(ev.outputs["Output"] == True):  # noqa: E712  (KFP condition syntax)
        publish(model=trained.outputs["model"])


if __name__ == "__main__":
    compiler.Compiler().compile(aq_pipeline, "pipeline.yaml")
    print("compiled -> pipeline.yaml")

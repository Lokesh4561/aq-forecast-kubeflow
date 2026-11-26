"""Run the whole Kubeflow pipeline on this machine (no cluster needed) with kfp.local.

    python run_local.py            # real data from Open-Meteo (needs internet)
    python run_local.py --offline  # small synthetic dataset, no internet (used by the tests)

Writes artifacts/run_summary.json (all task metrics) and, if the model beat the baseline,
artifacts/model.joblib for the FastAPI service in serve/.
"""
import argparse
import glob
import json
import os
import shutil

from kfp import local

from pipeline.pipeline import aq_pipeline


def collect(run_dir: str) -> dict:
    """Gather every metric each task logged, from the KFP executor output files."""
    summary = {}
    for out in sorted(glob.glob(f"{run_dir}/*/executor_output.json")):
        task = os.path.basename(os.path.dirname(out))
        data = json.load(open(out))
        task_metrics = {}
        for arts in data.get("artifacts", {}).values():
            for art in arts.get("artifacts", []):
                if art.get("name") in ("metrics", "report", "stats"):
                    task_metrics.update(art.get("metadata", {}))
        if task_metrics:
            summary[task] = task_metrics
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--past-days", type=int, default=60)
    args = ap.parse_args()

    root = os.path.abspath("local_outputs")
    local.init(runner=local.SubprocessRunner(use_venv=False), pipeline_root=root)
    aq_pipeline(past_days=args.past_days, offline=args.offline)

    run_dir = max(glob.glob(f"{root}/aq-pm25-forecast-*"), key=os.path.getmtime)
    os.makedirs("artifacts", exist_ok=True)
    summary = {"run": os.path.basename(run_dir), "offline": args.offline, "tasks": collect(run_dir)}
    served = f"{run_dir}/publish/served_model"
    summary["published"] = os.path.exists(served)
    if summary["published"]:
        shutil.copy(served, "artifacts/model.joblib")
        shutil.copy(served + ".card.json", "artifacts/model_card.json")
    with open("artifacts/run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Optional: run the same compiled pipeline on Vertex AI Pipelines (Google's managed Kubeflow).

    pip install google-cloud-aiplatform
    gcloud auth application-default login
    python -m pipeline.pipeline                      # writes pipeline.yaml
    python vertex/submit.py --project MY_PROJECT --bucket gs://MY_BUCKET
"""
import argparse

from google.cloud import aiplatform

ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
ap.add_argument("--bucket", required=True, help="gs:// bucket for pipeline artifacts")
ap.add_argument("--region", default="asia-south1")
args = ap.parse_args()

aiplatform.init(project=args.project, location=args.region, staging_bucket=args.bucket)
job = aiplatform.PipelineJob(
    display_name="aq-pm25-forecast",
    template_path="pipeline.yaml",
    pipeline_root=f"{args.bucket}/pipeline_root",
    parameter_values={"past_days": 60, "horizon_hours": 3},
    enable_caching=False,
)
job.submit()
print("Submitted. Open it in the console:", job._dashboard_uri())

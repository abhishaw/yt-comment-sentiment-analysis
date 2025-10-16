import json
from mlflow.tracking import MlflowClient
import mlflow
import os

def register_from_experiment_info(exp_info_path):
    with open(exp_info_path, "r") as f:
        exp_info = json.load(f)

    run_id = exp_info.get("run_id")
    model_logged = exp_info.get("model_logged", False)
    artifact_path = "lgbm_model"
    model_name = "InfluencerInsights-LGBM"

    if not run_id or not model_logged:
        print("Model not logged or missing run_id.")
        return

    mlflow.set_tracking_uri("http://ec2-16-170-211-254.eu-north-1.compute.amazonaws.com:5000/")
    client = MlflowClient()

    try:
        client.create_registered_model(model_name)
    except Exception:
        pass  # Already exists

    model_uri = f"runs:/{run_id}/{artifact_path}"
    mv = client.create_model_version(name=model_name, source=model_uri, run_id=run_id)
    print(f"Created model version {mv.version}")

    client.transition_model_version_stage(
        name=model_name,
        version=mv.version,
        stage="Staging",
        archive_existing_versions=True
    )

    print(f"Model {model_name} version {mv.version} transitioned to Staging.")

if __name__ == "__main__":
    register_from_experiment_info("experiment_info.json")

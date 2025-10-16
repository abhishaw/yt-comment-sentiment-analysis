#!/usr/bin/env python3
"""
model_evaluation.py

Robust, corrected script to evaluate a LightGBM sentiment model, log metrics/artifacts to MLflow,
and ensure the model is logged reliably (tries lightgbm flavor first, falls back to sklearn flavor
or a pickle artifact backup).

Adjust paths (root_dir, model/vectorizer filenames) as needed for your repository layout.
"""
import os
import json
import pickle
import logging
from typing import Tuple, Any

import numpy as np
import pandas as pd
import yaml
import mlflow
import mlflow.sklearn
import mlflow.lightgbm
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

import matplotlib.pyplot as plt
import seaborn as sns


# ---------- Logging ----------
logger = logging.getLogger("model_evaluation")
logger.setLevel(logging.DEBUG)
ch = logging.StreamHandler()
ch.setLevel(logging.DEBUG)
fh = logging.FileHandler("model_evaluation_errors.log")
fh.setLevel(logging.ERROR)
fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
ch.setFormatter(fmt)
fh.setFormatter(fmt)
logger.addHandler(ch)
logger.addHandler(fh)


# ---------- Utility functions ----------
def load_data(file_path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(file_path)
        df.fillna("", inplace=True)
        logger.debug("Loaded data from %s (shape=%s)", file_path, df.shape)
        return df
    except Exception as e:
        logger.error("Failed to load data %s: %s", file_path, e)
        raise


def load_pickle(path: str):
    try:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.debug("Loaded pickle from %s", path)
        return obj
    except Exception as e:
        logger.error("Failed to load pickle %s: %s", path, e)
        raise


def load_params(path: str) -> dict:
    try:
        with open(path, "r") as f:
            params = yaml.safe_load(f)
        logger.debug("Loaded params from %s", path)
        return params or {}
    except Exception as e:
        logger.error("Failed to load params %s: %s", path, e)
        raise


def evaluate_model(model: Any, X: np.ndarray, y: np.ndarray) -> Tuple[dict, np.ndarray]:
    try:
        y_pred = model.predict(X)
        report = classification_report(y, y_pred, output_dict=True, zero_division=0)
        cm = confusion_matrix(y, y_pred)
        logger.debug("Evaluation done: report keys=%s", list(report.keys()))
        return report, cm
    except Exception as e:
        logger.error("Evaluation failed: %s", e)
        raise


def log_confusion_matrix(cm: np.ndarray, filename: str) -> str:
    """Save confusion matrix plot locally and return the filepath."""
    try:
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(filename)
        plt.close()
        logger.debug("Saved confusion matrix to %s", filename)
        return filename
    except Exception as e:
        logger.error("Failed to save confusion matrix: %s", e)
        raise


def save_json(obj: dict, filepath: str) -> None:
    try:
        with open(filepath, "w") as f:
            json.dump(obj, f, indent=2)
        logger.debug("Saved JSON to %s", filepath)
    except Exception as e:
        logger.error("Failed to save JSON %s: %s", filepath, e)
        raise


# ---------- Main ----------
def main():
    # --- Configuration: adjust as necessary ---
    mlflow_tracking_uri = "http://ec2-16-170-211-254.eu-north-1.compute.amazonaws.com:5000/"
    experiment_name = "dvc-pipeline-1"

    # Paths relative to repo root (adjust if your structure differs)
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
    params_path = os.path.join(root_dir, "params.yaml")
    model_pickle_path = os.path.join(root_dir, "lgbm_model.pkl")       # existing local model file
    vectorizer_path = os.path.join(root_dir, "tfidf_vectorizer.pkl")  # saved vectorizer
    test_data_path = os.path.join(root_dir, "data/interim/test_processed.csv")
    model_info_filepath = os.path.join(root_dir, "experiment_info.json")

    # Set MLflow
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run() as run:
        try:
            logger.info("Started MLflow run %s", run.info.run_id)

            # Load params and log them
            if os.path.exists(params_path):
                params = load_params(params_path)
                for k, v in params.items():
                    try:
                        mlflow.log_param(k, v)
                    except Exception:
                        # mlflow may not accept certain complex types as params; stringify
                        mlflow.log_param(k, str(v))
                logger.debug("Logged params to MLflow")
            else:
                logger.debug("params.yaml not found at %s", params_path)

            # Load model & vectorizer
            model = load_pickle(model_pickle_path)
            vectorizer: TfidfVectorizer = load_pickle(vectorizer_path)

            # Load test data
            test_df = load_data(test_data_path)
            X_tfidf = vectorizer.transform(test_df["clean_comment"].astype(str).values)
            y_test = test_df["category"].values

            # Prepare input_example (dense) for signature - use very small subset
            if X_tfidf.shape[0] >= 1:
                n_example = min(5, X_tfidf.shape[0])
                input_example = pd.DataFrame(X_tfidf.toarray()[:n_example],
                                             columns=vectorizer.get_feature_names_out())
            else:
                # fallback: empty single-row example with zero features
                input_example = pd.DataFrame(columns=vectorizer.get_feature_names_out())

            # Create a prediction sample for signature inference
            sample_preds = model.predict(X_tfidf[: max(1, min(5, X_tfidf.shape[0]))])

            signature = infer_signature(input_example, sample_preds)

            # --- Try to log the model using the best-suited flavor ---
            logged_model = False
            log_errors = []

            # 1) If model is a native LightGBM Booster or sklearn wrapper, pick appropriate flavor
            try:
                # If it is a sklearn wrapper (LGBMClassifier), mlflow.sklearn should handle it
                # If it is a native lightgbm.Booster, use mlflow.lightgbm
                # We attempt lightgbm flavor first (works for booster and sklearn model via underlying booster)
                try:
                    mlflow.lightgbm.log_model(
                        model,
                        artifact_path="lgbm_model",
                        signature=signature,
                        input_example=input_example
                    )
                    logger.info("Logged model using mlflow.lightgbm.log_model")
                    logged_model = True
                except Exception as lightgbm_exc:
                    log_errors.append(("lightgbm_log_error", str(lightgbm_exc)))
                    logger.warning("mlflow.lightgbm.log_model failed: %s", lightgbm_exc)

                    # Try sklearn flavor as a fallback
                    try:
                        mlflow.sklearn.log_model(
                            model,
                            artifact_path="lgbm_model",
                            signature=signature,
                            input_example=input_example
                        )
                        logger.info("Logged model using mlflow.sklearn.log_model (fallback)")
                        logged_model = True
                    except Exception as sklearn_exc:
                        log_errors.append(("sklearn_log_error", str(sklearn_exc)))
                        logger.error("Both lightgbm and sklearn log_model failed: %s ; %s",
                                     lightgbm_exc, sklearn_exc)

            except Exception as e:
                log_errors.append(("model_log_outer_error", str(e)))
                logger.error("Unexpected error while trying to log model: %s", e)

            # 2) Always create a local pickle backup artifact and log it to ensure something is uploaded
            try:
                backup_dir = os.path.join(root_dir, "lgbm_model_backup")
                os.makedirs(backup_dir, exist_ok=True)
                backup_pickle = os.path.join(backup_dir, "model.pkl")
                with open(backup_pickle, "wb") as bf:
                    pickle.dump(model, bf)
                mlflow.log_artifact(backup_dir, artifact_path="lgbm_model_backup")
                logger.info("Logged backup pickle artifact to MLflow under lgbm_model_backup")
            except Exception as e:
                log_errors.append(("backup_pickle_error", str(e)))
                logger.error("Failed to save/log backup pickle: %s", e)

            # 3) Log the vectorizer as an artifact
            try:
                mlflow.log_artifact(vectorizer_path, artifact_path="preprocessing")
                logger.info("Logged vectorizer artifact")
            except Exception as e:
                log_errors.append(("vectorizer_artifact_error", str(e)))
                logger.error("Failed to log vectorizer: %s", e)

            # 4) Evaluate and log metrics
            report, cm = evaluate_model(model, X_tfidf, y_test)

            # Log classification metrics (per-label)
            for label, metrics in report.items():
                if isinstance(metrics, dict):
                    for metric_name in ["precision", "recall", "f1-score", "support"]:
                        val = metrics.get(metric_name)
                        if val is not None:
                            # Avoid logging 'support' as a metric name collision; prefix test_
                            mlflow.log_metric(f"test_{label}_{metric_name}", float(val))

            # Log aggregate metrics if present (accuracy)
            if "accuracy" in report:
                try:
                    mlflow.log_metric("test_accuracy", float(report["accuracy"]))
                except Exception:
                    pass

            # 5) Confusion matrix artifact
            try:
                cm_file = os.path.join(root_dir, "confusion_matrix_test.png")
                log_confusion_matrix(cm, cm_file)
                mlflow.log_artifact(cm_file, artifact_path="plots")
                logger.info("Logged confusion matrix plot")
            except Exception as e:
                log_errors.append(("confusion_matrix_error", str(e)))
                logger.error("Failed to save/log confusion matrix: %s", e)

            # 6) Save run/model info json
            try:
                model_info = {
                    "run_id": run.info.run_id,
                    "artifact_uri": mlflow.get_artifact_uri(),
                    "model_logged": bool(logged_model),
                    "errors": log_errors,
                }
                save_json(model_info, model_info_filepath)
                mlflow.log_artifact(model_info_filepath, artifact_path="meta")
                logger.info("Saved and logged model info JSON")
            except Exception as e:
                logger.error("Failed to save/log model info JSON: %s", e)

            # 7) Add tags
            mlflow.set_tag("model_type", "LightGBM")
            mlflow.set_tag("task", "Sentiment Analysis")
            mlflow.set_tag("dataset", "YouTube Comments")

            # 8) List artifacts to confirm
            try:
                client = MlflowClient()
                artifacts_root = client.list_artifacts(run.info.run_id, path="")
                logger.info("Artifacts at run root: %s", [a.path for a in artifacts_root])
                # list lgbm_model folder if present
                try:
                    artifacts_model = client.list_artifacts(run.info.run_id, path="lgbm_model")
                    logger.info("Artifacts in lgbm_model: %s", [a.path for a in artifacts_model])
                except Exception:
                    logger.debug("No lgbm_model artifact folder found")
            except Exception as e:
                logger.warning("Could not list artifacts programmatically: %s", e)

            logger.info("Run finished: %s", run.info.run_id)

        except Exception as exc:
            logger.error("Top-level failure in run %s: %s", run.info.run_id if 'run' in locals() else "unknown", exc)
            raise


if __name__ == "__main__":
    main()

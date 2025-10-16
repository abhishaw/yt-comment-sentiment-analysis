# flask_app/app.py
#!/usr/bin/env python3
import os
import io
import json
import logging
import pickle
import re
from typing import List

from flask import Flask, request, jsonify, send_file
from flask_restful import Resource, Api
from flask_cors import CORS

import joblib
import mlflow
from mlflow.tracking import MlflowClient
import pandas as pd

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ================== CONFIG ==================
MLFLOW_TRACKING_URI = "http://ec2-16-170-211-254.eu-north-1.compute.amazonaws.com:5000/"
# If you want to prefer registry load, set MODEL_NAME; otherwise keep None to load via experiment_info.json
MODEL_NAME = "InfluencerInsights-LGBM"   # or None
MODEL_STAGE = "Staging"
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXPERIMENT_INFO_PATH = os.path.join(ROOT_DIR, "experiment_info.json")
LOCAL_VECTORIZER_PATH = os.path.join(ROOT_DIR, "tfidf_vectorizer.pkl")  # fallback local
VECTOR_ARTIFACT_CANDIDATES = [
    "preprocessing/tfidf_vectorizer.pkl",
    "tfidf_vectorizer.pkl",
    "preprocessing/vectorizer.pkl",
    "preprocessing/tfidf_vectorizer/joblib.pkl",
]

# ================== LOGGING ==================
logger = logging.getLogger("flask_rest_api")
logger.setLevel(logging.DEBUG)
sh = logging.StreamHandler()
sh.setLevel(logging.DEBUG)
fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
sh.setFormatter(fmt)
logger.addHandler(sh)

# ================== FLASK APP ==================
app = Flask(__name__)
api = Api(app)
CORS(app)

# Globals
MODEL = None
VECTORIZER = None


# ================== UTIL: text preprocess ==================
def preprocess_comment(comment: str) -> str:
    try:
        s = str(comment).lower().strip()
        s = re.sub(r"\n", " ", s)
        s = re.sub(r"[^A-Za-z0-9\s!?.,]", "", s)
        st = set(stopwords.words("english")) - {"not", "but", "however", "no", "yet"}
        s = " ".join([w for w in s.split() if w not in st])
        lemm = WordNetLemmatizer()
        s = " ".join([lemm.lemmatize(w) for w in s.split()])
        return s
    except Exception:
        return str(comment)


# ================== MLflow helpers ==================
def read_experiment_info(path: str) -> dict:
    if not os.path.exists(path):
        logger.debug("experiment_info.json not found at %s", path)
        return {}
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception as e:
        logger.exception("Failed to read experiment_info.json: %s", e)
        return {}


def try_download_vectorizer(client: MlflowClient, run_id: str):
    for rel in VECTOR_ARTIFACT_CANDIDATES:
        try:
            logger.info("Attempting download artifact '%s' from run %s", rel, run_id)
            local_path = client.download_artifacts(run_id=run_id, path=rel)
            if os.path.isdir(local_path):
                candidates = [f for f in os.listdir(local_path) if f.endswith((".pkl", ".joblib"))]
                if not candidates:
                    continue
                local_file = os.path.join(local_path, candidates[0])
            else:
                local_file = local_path

            logger.info("Loading vectorizer from %s", local_file)
            try:
                return joblib.load(local_file)
            except Exception:
                with open(local_file, "rb") as fh:
                    return pickle.load(fh)
        except Exception as e:
            logger.debug("Could not load vectorizer from %s: %s", rel, e)
            continue
    logger.warning("Vectorizer not found in run artifacts for run %s", run_id)
    return None


def load_model_and_vectorizer():
    global MODEL, VECTORIZER
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    exp_info = read_experiment_info(EXPERIMENT_INFO_PATH)

    run_id = exp_info.get("run_id")
    model_path = exp_info.get("model_path", "lgbm_model")
    model_logged = exp_info.get("model_logged", False)

    # 1) try registry (if configured)
    if MODEL_NAME:
        try:
            model_uri = f"models:/{MODEL_NAME}/{MODEL_STAGE}"
            logger.info("Loading from registry: %s", model_uri)
            MODEL = mlflow.pyfunc.load_model(model_uri)
            # get run_id of registry model if available
            versions = client.get_latest_versions(MODEL_NAME, stages=[MODEL_STAGE])
            if versions:
                run_id = versions[0].run_id
                logger.info("Registry model's run_id: %s", run_id)
        except Exception as e:
            logger.exception("Registry load failed; will try run artifact. Error: %s", e)
            MODEL = None

    # 2) fallback to runs:/ if registry not used or failed
    if MODEL is None:
        if not run_id:
            logger.error("No run_id available to load model.")
        else:
            run_model_uri = f"runs:/{run_id}/{model_path}"
            try:
                logger.info("Loading model from run URI: %s", run_model_uri)
                MODEL = mlflow.pyfunc.load_model(run_model_uri)
                logger.info("Loaded model from run")
            except Exception as e:
                logger.exception("Failed to load model from run URI %s : %s", run_model_uri, e)
                MODEL = None

    # 3) Try to download/load vectorizer if run_id available
    if run_id:
        VECTORIZER = try_download_vectorizer(client, run_id)

    # 4) fallback to local vectorizer if vectorizer still None
    if VECTORIZER is None and os.path.exists(LOCAL_VECTORIZER_PATH):
        try:
            logger.info("Loading local vectorizer from %s", LOCAL_VECTORIZER_PATH)
            VECTORIZER = joblib.load(LOCAL_VECTORIZER_PATH)
        except Exception as e:
            logger.exception("Failed loading local vectorizer: %s", e)
            VECTORIZER = None

    logger.info("Model loaded: %s, Vectorizer loaded: %s", bool(MODEL), bool(VECTORIZER))


# Call loader at startup
load_model_and_vectorizer()


# ================== Helpers for prediction ==================
def prepare_input(comments: List[str]) -> pd.DataFrame:
    if VECTORIZER is not None:
        X = VECTORIZER.transform(comments)
        try:
            feature_names = VECTORIZER.get_feature_names_out()
        except Exception:
            feature_names = None
        if feature_names is not None:
            return pd.DataFrame(X.toarray(), columns=feature_names)
        else:
            return pd.DataFrame(X.toarray())
    else:
        # model might accept raw text column named 'text'
        return pd.DataFrame({"text": comments})


# ================== REST Resources ==================
class Health(Resource):
    def get(self):
        return {
            "model_loaded": MODEL is not None,
            "vectorizer_loaded": VECTORIZER is not None
        }, 200


class Predict(Resource):
    def post(self):
        if MODEL is None:
            return {"error": "Model not loaded"}, 500

        payload = request.get_json(force=True, silent=True)
        if not payload:
            return {"error": "Invalid JSON payload"}, 400

        comments = payload.get("comments")
        if not comments or not isinstance(comments, list):
            return {"error": "Provide 'comments' as a list"}, 400

        try:
            pre = [preprocess_comment(c) for c in comments]
            X = prepare_input(pre)
            preds = MODEL.predict(X)
            try:
                preds_list = list(preds)
            except Exception:
                preds_list = [preds]
            preds_list = [str(p) for p in preds_list]
            response = [{"comment": c, "sentiment": s} for c, s in zip(comments, preds_list)]
            return response, 200
        except Exception as e:
            logger.exception("Prediction error: %s", e)
            return {"error": str(e)}, 500


class PredictWithTimestamps(Resource):
    def post(self):
        if MODEL is None:
            return {"error": "Model not loaded"}, 500

        payload = request.get_json(force=True, silent=True)
        if not payload:
            return {"error": "Invalid JSON payload"}, 400

        comments_data = payload.get("comments")
        if not comments_data or not isinstance(comments_data, list):
            return {"error": "Provide 'comments' as a list of {'text','timestamp'} objects"}, 400

        try:
            comments = [item.get("text", "") for item in comments_data]
            timestamps = [item.get("timestamp") for item in comments_data]
            pre = [preprocess_comment(c) for c in comments]
            X = prepare_input(pre)
            preds = MODEL.predict(X)
            try:
                preds_list = list(preds)
            except Exception:
                preds_list = [preds]
            preds_list = [str(p) for p in preds_list]
            response = [{"comment": c, "sentiment": s, "timestamp": t} for c, s, t in zip(comments, preds_list, timestamps)]
            return response, 200
        except Exception as e:
            logger.exception("Predict with timestamps error: %s", e)
            return {"error": str(e)}, 500


# register routes
api.add_resource(Health, "/health")
api.add_resource(Predict, "/predict")
api.add_resource(PredictWithTimestamps, "/predict_with_timestamps")

# ================== RUN ==================
if __name__ == "__main__":
    logger.info("Starting Flask-RESTful API on 0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)

"""FastAPI inference and SHAP explanation service for Loan Default Risk."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException

from loan_risk.config import ARTIFACTS_DIR
from loan_risk.features import engineer_features, select_model_columns
from loan_risk.schemas import (
    ExplainedPredictionResponse,
    FeatureContribution,
    LoanApplicationRequest,
    PredictionResponse,
)

app = FastAPI(
    title="Loan Default Risk API",
    description="Predicts borrower default probability with cost-sensitive approval decisions and SHAP reason codes.",
    version="1.0.0",
)


@lru_cache(maxsize=1)
def load_bundle(bundle_path: Path | None = None) -> tuple[dict, shap.TreeExplainer]:
    path = bundle_path or (ARTIFACTS_DIR / "model_bundle.joblib")
    if not path.exists():
        raise FileNotFoundError(f"Trained model bundle not found at {path}. Run `python -m loan_risk.train`.")
    bundle = joblib.load(path)
    explainer = shap.TreeExplainer(bundle["model"])
    return bundle, explainer


def risk_band_for(prob: float) -> str:
    if prob < 0.05:
        return "LOW"
    if prob < 0.12:
        return "MODERATE"
    if prob < 0.25:
        return "ELEVATED"
    return "HIGH"


def _score_request(payload: LoanApplicationRequest) -> tuple[dict, shap.TreeExplainer, np.ndarray, float]:
    try:
        bundle, explainer = load_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    row = pd.DataFrame([payload.model_dump()])
    X_feat = select_model_columns(engineer_features(row))
    X_trans = bundle["preprocessor"].transform(X_feat)
    prob = float(bundle["model"].predict_proba(X_trans)[0, 1])
    return bundle, explainer, X_trans, prob


@app.get("/health")
def health() -> dict[str, str]:
    bundle_exists = (ARTIFACTS_DIR / "model_bundle.joblib").exists()
    return {"status": "ok", "model_loaded": str(bundle_exists).lower()}


@app.get("/model/info")
def model_info() -> dict:
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="metrics.json not found")
    return json.loads(metrics_path.read_text())


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: LoanApplicationRequest) -> PredictionResponse:
    bundle, _, _, prob = _score_request(payload)
    threshold = float(bundle["threshold"])
    decision = "DECLINE" if prob >= threshold else "APPROVE"
    return PredictionResponse(
        default_probability=round(prob, 4),
        decision=decision,
        threshold=threshold,
        risk_band=risk_band_for(prob),
        model_name=bundle["model_name"],
        expected_cost_approve=round(prob * float(bundle["fn_cost"]), 2),
        expected_cost_decline=round((1.0 - prob) * float(bundle["fp_cost"]), 2),
    )


@app.post("/predict/explain", response_model=ExplainedPredictionResponse)
def predict_explain(payload: LoanApplicationRequest) -> ExplainedPredictionResponse:
    bundle, explainer, X_trans, prob = _score_request(payload)
    threshold = float(bundle["threshold"])
    decision = "DECLINE" if prob >= threshold else "APPROVE"
    shap_vals = explainer.shap_values(X_trans)[0]
    base_val = float(np.atleast_1d(explainer.expected_value)[0])
    feature_names = bundle["feature_names"]

    top_idx = np.argsort(np.abs(shap_vals))[::-1][:5]
    drivers = [
        FeatureContribution(
            feature=str(feature_names[i]),
            value=None if np.isnan(X_trans[0, i]) else round(float(X_trans[0, i]), 4),
            shap_value=round(float(shap_vals[i]), 4),
            direction="increases_risk" if shap_vals[i] > 0 else "decreases_risk",
        )
        for i in top_idx
    ]
    return ExplainedPredictionResponse(
        default_probability=round(prob, 4),
        decision=decision,
        threshold=threshold,
        risk_band=risk_band_for(prob),
        model_name=bundle["model_name"],
        expected_cost_approve=round(prob * float(bundle["fn_cost"]), 2),
        expected_cost_decline=round((1.0 - prob) * float(bundle["fp_cost"]), 2),
        base_log_odds=round(base_val, 4),
        top_risk_drivers=drivers,
    )

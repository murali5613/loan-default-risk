"""API contract and validation tests (uses mock bundle when artifact not trained in CI)."""

import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from loan_risk import api
from loan_risk.config import ALL_NUMERIC_COLS, CATEGORICAL_COLS
from loan_risk.features import engineer_features, select_model_columns

SAMPLE_PAYLOAD = {
    "AMT_INCOME_TOTAL": 180000.0,
    "AMT_CREDIT": 500000.0,
    "AMT_ANNUITY": 25000.0,
    "AMT_GOODS_PRICE": 450000.0,
    "DAYS_BIRTH": -13500,
    "DAYS_EMPLOYED": -2200,
    "EXT_SOURCE_1": 0.45,
    "EXT_SOURCE_2": 0.62,
    "EXT_SOURCE_3": 0.51,
}


def _make_tiny_bundle():
    rows = []
    labels = []
    for i in range(40):
        r = dict(SAMPLE_PAYLOAD)
        r["EXT_SOURCE_2"] = 0.15 if i % 5 == 0 else 0.72
        r["AMT_CREDIT"] = 900000.0 if i % 5 == 0 else 300000.0
        rows.append(r)
        labels.append(1 if i % 5 == 0 else 0)
    df = select_model_columns(engineer_features(pd.DataFrame(rows)))
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), ALL_NUMERIC_COLS),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), CATEGORICAL_COLS),
    ])
    X = pre.fit_transform(df)
    model = xgb.XGBClassifier(n_estimators=10, max_depth=2, random_state=42)
    model.fit(X, np.array(labels))
    import shap
    return {
        "model_name": "test_xgb",
        "preprocessor": pre,
        "model": model,
        "feature_names": ALL_NUMERIC_COLS + CATEGORICAL_COLS,
        "threshold": 0.15,
        "fn_cost": 50000.0,
        "fp_cost": 5000.0,
    }, shap.TreeExplainer(model)


def test_health_endpoint():
    client = TestClient(api.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_and_explain(monkeypatch):
    tiny = _make_tiny_bundle()
    monkeypatch.setattr(api, "load_bundle", lambda: tiny)
    client = TestClient(api.app)

    resp = client.post("/predict", json=SAMPLE_PAYLOAD)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["default_probability"] <= 1.0
    assert body["decision"] in {"APPROVE", "DECLINE"}
    assert body["risk_band"] in {"LOW", "MODERATE", "ELEVATED", "HIGH"}

    resp2 = client.post("/predict/explain", json=SAMPLE_PAYLOAD)
    assert resp2.status_code == 200
    body2 = resp2.json()
    assert len(body2["top_risk_drivers"]) == 5


def test_validation_rejects_negative_income():
    client = TestClient(api.app)
    bad = dict(SAMPLE_PAYLOAD)
    bad["AMT_INCOME_TOTAL"] = -5000
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 422

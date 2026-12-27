"""Unit tests for feature engineering."""

import numpy as np
import pandas as pd

from loan_risk.config import ALL_NUMERIC_COLS, CATEGORICAL_COLS
from loan_risk.features import engineer_features, select_model_columns


def test_days_employed_anomaly_replaced():
    df = pd.DataFrame([
        {
            "AMT_INCOME_TOTAL": 180000.0,
            "AMT_CREDIT": 450000.0,
            "AMT_ANNUITY": 22500.0,
            "DAYS_BIRTH": -15000,
            "DAYS_EMPLOYED": 365243,
            "EXT_SOURCE_1": 0.4,
            "EXT_SOURCE_2": 0.6,
            "EXT_SOURCE_3": np.nan,
        }
    ])
    feat = engineer_features(df)
    assert feat.loc[0, "DAYS_EMPLOYED_ANOM"] == 1.0
    assert np.isnan(feat.loc[0, "DAYS_EMPLOYED"])
    assert np.isclose(feat.loc[0, "CREDIT_INCOME_RATIO"], 2.5)
    assert np.isclose(feat.loc[0, "EXT_SOURCE_MEAN"], 0.5)
    assert feat.loc[0, "EXT_SOURCE_MISSING_COUNT"] == 1.0

    selected = select_model_columns(feat)
    assert list(selected.columns) == ALL_NUMERIC_COLS + CATEGORICAL_COLS
    assert "CODE_GENDER" not in selected.columns


def test_zero_income_safe_division():
    df = pd.DataFrame([
        {
            "AMT_INCOME_TOTAL": 0.0,
            "AMT_CREDIT": 100000.0,
            "AMT_ANNUITY": 0.0,
            "DAYS_BIRTH": -10000,
            "DAYS_EMPLOYED": -500,
            "CNT_FAM_MEMBERS": 0.0,
        }
    ])
    feat = engineer_features(df)
    assert np.isnan(feat.loc[0, "CREDIT_INCOME_RATIO"])
    assert np.isnan(feat.loc[0, "CREDIT_TERM_MONTHS"])
    assert np.isnan(feat.loc[0, "INCOME_PER_FAMILY_MEMBER"])

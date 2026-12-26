"""Domain feature engineering for Home Credit loan default applications."""

from __future__ import annotations

import numpy as np
import pandas as pd

from loan_risk.config import ALL_NUMERIC_COLS, CATEGORICAL_COLS, NUMERIC_BASE_COLS


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free domain features from raw Home Credit application rows."""
    out = df.copy()

    # Ensure expected base columns exist (useful for API single-row scoring)
    for col in NUMERIC_BASE_COLS:
        if col not in out.columns:
            out[col] = np.nan
    for col in CATEGORICAL_COLS:
        if col not in out.columns:
            out[col] = "Unknown"
    for col in ("FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_PHONE", "FLAG_EMAIL"):
        if col not in out.columns:
            out[col] = 0

    # Handle known Home Credit anomaly: DAYS_EMPLOYED == 365243 encodes retired/unemployed
    out["DAYS_EMPLOYED_ANOM"] = (out["DAYS_EMPLOYED"] == 365243).astype(float)
    days_employed_clean = out["DAYS_EMPLOYED"].replace({365243: np.nan})
    out["DAYS_EMPLOYED"] = days_employed_clean

    # Replace 0 denominators safely
    income = out["AMT_INCOME_TOTAL"].replace({0: np.nan})
    credit = out["AMT_CREDIT"].replace({0: np.nan})
    annuity = out["AMT_ANNUITY"].replace({0: np.nan})
    fam = out["CNT_FAM_MEMBERS"].replace({0: np.nan})

    # Core credit affordability ratios
    out["CREDIT_INCOME_RATIO"] = out["AMT_CREDIT"] / income
    out["ANNUITY_INCOME_RATIO"] = out["AMT_ANNUITY"] / income
    out["CREDIT_TERM_MONTHS"] = out["AMT_CREDIT"] / annuity
    out["GOODS_CREDIT_RATIO"] = out["AMT_GOODS_PRICE"] / credit
    out["INCOME_PER_FAMILY_MEMBER"] = out["AMT_INCOME_TOTAL"] / fam

    # Demographics & stability
    out["AGE_YEARS"] = (-out["DAYS_BIRTH"]) / 365.25
    out["YEARS_EMPLOYED"] = (-days_employed_clean) / 365.25
    out["EMPLOYED_TO_AGE_RATIO"] = out["YEARS_EMPLOYED"] / out["AGE_YEARS"].replace({0: np.nan})

    # External bureau credit score aggregations (strongest predictive signals)
    ext_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    ext_df = out[ext_cols]
    out["EXT_SOURCE_MEAN"] = ext_df.mean(axis=1)
    out["EXT_SOURCE_MIN"] = ext_df.min(axis=1)
    out["EXT_SOURCE_MAX"] = ext_df.max(axis=1)
    out["EXT_SOURCE_STD"] = ext_df.std(axis=1)
    out["EXT_SOURCE_MISSING_COUNT"] = ext_df.isna().sum(axis=1).astype(float)

    # Overall missingness count across numeric inputs
    out["DOCS_MISSING_COUNT"] = out[NUMERIC_BASE_COLS].isna().sum(axis=1).astype(float)

    # Social circle default ratio
    out["DEF_30_RATIO_SOCIAL"] = out["DEF_30_CNT_SOCIAL_CIRCLE"] / (
        out["OBS_30_CNT_SOCIAL_CIRCLE"].fillna(0) + 1.0
    )

    # Cast categoricals cleanly to strings with missing placeholder
    for col in CATEGORICAL_COLS:
        out[col] = out[col].fillna("Unknown").astype(str)

    # Clip extreme infinite ratios
    for col in (
        "CREDIT_INCOME_RATIO",
        "ANNUITY_INCOME_RATIO",
        "CREDIT_TERM_MONTHS",
        "GOODS_CREDIT_RATIO",
        "INCOME_PER_FAMILY_MEMBER",
        "EMPLOYED_TO_AGE_RATIO",
    ):
        out[col] = out[col].replace([np.inf, -np.inf], np.nan)

    return out


def select_model_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return ordered numeric + categorical columns expected by pipelines."""
    return df[ALL_NUMERIC_COLS + CATEGORICAL_COLS].copy()

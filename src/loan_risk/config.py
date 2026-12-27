"""Configuration constants for the Loan Default Risk project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "application_train.csv"
SHARED_DATA_PATH = PROJECT_ROOT.parents[1] / "data" / "home_credit" / "application_train.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

TARGET_COL = "TARGET"
ID_COL = "SK_ID_CURR"
RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.15  # fraction of train used for early stopping / threshold tuning

# Business cost assumptions (illustrative retail lending unit economics, INR)
# Missed default (False Negative): average loss given default on unpaid balance
FN_COST = 50_000.0
# Rejected good borrower (False Positive): foregone net interest margin
FP_COST = 5_000.0

NUMERIC_BASE_COLS = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "REGION_POPULATION_RELATIVE",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "DAYS_REGISTRATION",
    "DAYS_ID_PUBLISH",
    "OWN_CAR_AGE",
    "CNT_CHILDREN",
    "CNT_FAM_MEMBERS",
    "REGION_RATING_CLIENT",
    "REGION_RATING_CLIENT_W_CITY",
    "HOUR_APPR_PROCESS_START",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "DAYS_LAST_PHONE_CHANGE",
    "AMT_REQ_CREDIT_BUREAU_YEAR",
    "DEF_30_CNT_SOCIAL_CIRCLE",
    "DEF_60_CNT_SOCIAL_CIRCLE",
    "OBS_30_CNT_SOCIAL_CIRCLE",
]

# Protected attribute CODE_GENDER is intentionally excluded to comply with
# RBI Fair Practices Code (no lending discrimination on the basis of sex).
CATEGORICAL_COLS = [
    "NAME_CONTRACT_TYPE",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
    "ORGANIZATION_TYPE",
]

FLAG_COLS = [
    "FLAG_EMP_PHONE",
    "FLAG_WORK_PHONE",
    "FLAG_PHONE",
    "FLAG_EMAIL",
]

ENGINEERED_COLS = [
    "CREDIT_INCOME_RATIO",
    "ANNUITY_INCOME_RATIO",
    "CREDIT_TERM_MONTHS",
    "GOODS_CREDIT_RATIO",
    "INCOME_PER_FAMILY_MEMBER",
    "AGE_YEARS",
    "YEARS_EMPLOYED",
    "DAYS_EMPLOYED_ANOM",
    "EMPLOYED_TO_AGE_RATIO",
    "EXT_SOURCE_MEAN",
    "EXT_SOURCE_MIN",
    "EXT_SOURCE_MAX",
    "EXT_SOURCE_STD",
    "EXT_SOURCE_MISSING_COUNT",
    "DOCS_MISSING_COUNT",
    "DEF_30_RATIO_SOCIAL",
]

ALL_NUMERIC_COLS = NUMERIC_BASE_COLS + FLAG_COLS + ENGINEERED_COLS

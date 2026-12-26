"""Pydantic v2 request and response schemas for the Loan Default Risk API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class LoanApplicationRequest(BaseModel):
    """Input features for a single loan application."""

    AMT_INCOME_TOTAL: float = Field(..., gt=0, description="Annual applicant income")
    AMT_CREDIT: float = Field(..., gt=0, description="Requested loan credit amount")
    AMT_ANNUITY: float = Field(..., gt=0, description="Loan annuity (monthly/periodic payment)")
    AMT_GOODS_PRICE: float | None = Field(default=None, ge=0, description="Price of goods for loan")
    DAYS_BIRTH: int = Field(..., lt=-6570, gt=-36500, description="Applicant age in negative days (min 18y)")
    DAYS_EMPLOYED: int = Field(..., description="Employment duration in negative days (or 365243 if retired)")
    CNT_CHILDREN: int = Field(default=0, ge=0, le=20)
    CNT_FAM_MEMBERS: float = Field(default=2.0, ge=1.0, le=25.0)
    REGION_POPULATION_RELATIVE: float = Field(default=0.02, ge=0.0, le=0.2)
    REGION_RATING_CLIENT: int = Field(default=2, ge=1, le=3)
    REGION_RATING_CLIENT_W_CITY: int = Field(default=2, ge=1, le=3)
    HOUR_APPR_PROCESS_START: int = Field(default=12, ge=0, le=23)
    EXT_SOURCE_1: float | None = Field(default=None, ge=0.0, le=1.0)
    EXT_SOURCE_2: float | None = Field(default=None, ge=0.0, le=1.0)
    EXT_SOURCE_3: float | None = Field(default=None, ge=0.0, le=1.0)
    OWN_CAR_AGE: float | None = Field(default=None, ge=0.0, le=100.0)
    DAYS_REGISTRATION: float | None = Field(default=None)
    DAYS_ID_PUBLISH: float | None = Field(default=None)
    DAYS_LAST_PHONE_CHANGE: float | None = Field(default=None)
    AMT_REQ_CREDIT_BUREAU_YEAR: float | None = Field(default=1.0, ge=0.0)
    DEF_30_CNT_SOCIAL_CIRCLE: float | None = Field(default=0.0, ge=0.0)
    DEF_60_CNT_SOCIAL_CIRCLE: float | None = Field(default=0.0, ge=0.0)
    OBS_30_CNT_SOCIAL_CIRCLE: float | None = Field(default=0.0, ge=0.0)
    FLAG_EMP_PHONE: int = Field(default=1, ge=0, le=1)
    FLAG_WORK_PHONE: int = Field(default=0, ge=0, le=1)
    FLAG_PHONE: int = Field(default=0, ge=0, le=1)
    FLAG_EMAIL: int = Field(default=0, ge=0, le=1)
    NAME_CONTRACT_TYPE: str = Field(default="Cash loans")
    CODE_GENDER: str = Field(default="M")
    FLAG_OWN_CAR: str = Field(default="N")
    FLAG_OWN_REALTY: str = Field(default="Y")
    NAME_INCOME_TYPE: str = Field(default="Working")
    NAME_EDUCATION_TYPE: str = Field(default="Secondary / secondary special")
    NAME_FAMILY_STATUS: str = Field(default="Married")
    NAME_HOUSING_TYPE: str = Field(default="House / apartment")
    OCCUPATION_TYPE: str = Field(default="Unknown")
    ORGANIZATION_TYPE: str = Field(default="Business Entity Type 3")


class FeatureContribution(BaseModel):
    feature: str
    value: float | str | None
    shap_value: float
    direction: str


class PredictionResponse(BaseModel):
    default_probability: float
    decision: str
    threshold: float
    risk_band: str
    model_name: str
    expected_cost_approve: float
    expected_cost_decline: float


class ExplainedPredictionResponse(PredictionResponse):
    base_log_odds: float
    top_risk_drivers: list[FeatureContribution]

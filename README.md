# Loan Default Risk Model

End-to-end credit default risk modeling on **307,511 real Home Credit loan applications** (`8.07%` default rate) that **excludes gender** (`CODE_GENDER`): comparing Logistic Regression, XGBoost, and a PyTorch tabular neural network, optimizing the approval cut-off from business unit economics, auditing residual men-vs-women approval-rate disparity, explaining predictions with SHAP, and serving via a validated FastAPI + Docker service.

> **Protected-attribute exclusion:** `CODE_GENDER` is **explicitly excluded** from training features and the API schema (enforced by automated unit tests) to align with the **RBI Fair Practices Code** prohibiting discrimination by sex. Note that excluding gender alone does not guarantee full legal fair-lending compliance because correlated proxies (e.g. occupation, education, region) remain — see the **Gender Disparity Audit** below. Removing `CODE_GENDER` changed XGBoost test ROC-AUC by only `−0.0002` (`0.7696 → 0.7694`).

![ROC and Precision-Recall Curves](reports/figures/roc_pr_curves.png)

## Key Results (Held-Out Test Set: 61,503 Applications, 52 Features)

| Model | ROC-AUC | PR-AUC | Brier Score | Log Loss |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression (baseline) | 0.7484 | 0.2327 | 0.0684 | 0.2488 |
| PyTorch Tabular MLP (BatchNorm + Dropout) | 0.7551 | 0.2428 | 0.0680 | 0.2470 |
| **XGBoost (best, iter 727)** | **0.7694** | **0.2600** | **0.0670** | **0.2425** |

## Cost-Sensitive Approval Cut-Off

Using illustrative retail lending unit economics (missed default FN cost = **₹50,000** vs rejected good borrower FP cost = **₹5,000**, a **10:1** cost ratio):

- **Validation-selected optimal threshold:** **`0.095`**
- **Expected cost / applicant:** **₹2,588** vs **₹3,938** at naive `0.50` cut-off (**34.3% cost reduction**) and **₹4,036** approve-all (**35.9% reduction**)
- **Approval rate:** **72.7%** | **Default recall:** **63.4%** | **Default precision:** **18.7%**

![Cost-Sensitive Threshold Curve](reports/figures/cost_threshold_curve.png)

| FN:FP Cost Ratio | Optimal Cut-Off | Approval Rate | Default Recall | Cost / Applicant |
| --- | ---: | ---: | ---: | ---: |
| 5:1 | 0.155 | 86.6% | 43.3% | ₹1,641 |
| **10:1** | **0.095** | **72.7%** | **63.4%** | **₹2,588** |
| 15:1 | 0.065 | 59.2% | 77.0% | ₹3,119 |
| 20:1 | 0.050 | 48.8% | 84.7% | ₹3,449 |

## Explainability (SHAP)

Top 5 global default drivers from `shap.TreeExplainer` (zero protected gender features):

1. `EXT_SOURCE_MEAN` (mean \|SHAP\| `0.4269`)
2. `CREDIT_TERM_MONTHS` (`0.1731`)
3. `EXT_SOURCE_3` (`0.1270`)
4. `GOODS_CREDIT_RATIO` (`0.1122`)
5. `NAME_EDUCATION_TYPE` (`0.0934`)

## Gender Disparity Audit (Held-Out Test Set, threshold = `0.095`)

Even with `CODE_GENDER` excluded from training and serving, correlated proxy features still create measurable group differences:

| Group (`n = 61,501`; 2 `XNA` omitted) | Actual Default Rate | Mean Pred Prob | Approval Rate | Default Recall (TPR) | Good-Borrower Rejection (FPR) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Female (`F`, 40,561) | 6.99% | 7.36% | **76.02%** | 58.64% | 21.37% |
| Male (`M`, 20,940) | 10.17% | 9.34% | **66.28%** | 69.66% | 29.65% |

- **Approval-rate gap (`F − M`):** **9.74 percentage points**
- **Disparate impact ratio (`M / F`):** **`0.872`** *(above the 0.80 four-fifths rule, but worth monitoring closely because good male borrowers face a higher false-positive rejection rate: `29.65%` vs `21.37%`)*

![SHAP Summary](reports/figures/shap_summary.png)
![SHAP Waterfall](reports/figures/shap_waterfall_sample.png)

## API Endpoints

- `GET /health` — liveness & model load status
- `GET /model/info` — metrics, cost sensitivity table, and top SHAP drivers
- `POST /predict` — validated applicant scoring returning probability, decision (`APPROVE`/`DECLINE`), risk band, and expected costs
- `POST /predict/explain` — returns prediction plus top-5 individual SHAP reason codes

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
PYTHONPATH=src python -m loan_risk.train
PYTHONPATH=src uvicorn loan_risk.api:app --reload
```

### Docker & Tests

```bash
docker build -t loan-default-risk .
docker run -p 8000:8000 loan-default-risk
PYTHONPATH=src pytest -v
```

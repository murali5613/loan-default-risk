# Loan Default Risk Model

End-to-end credit default risk modeling on **307,511 real Home Credit loan applications** (`8.07%` default rate): comparing Logistic Regression, XGBoost, and a PyTorch tabular neural network, optimizing the approval cut-off from business unit economics, explaining predictions with SHAP, and serving via a validated FastAPI + Docker service.

![ROC and Precision-Recall Curves](reports/figures/roc_pr_curves.png)

## Key Results (Held-Out Test Set: 61,503 Applications)

| Model | ROC-AUC | PR-AUC | Brier Score | Log Loss |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression (baseline) | 0.7498 | 0.2345 | 0.0683 | 0.2484 |
| PyTorch Tabular MLP (BatchNorm + Dropout) | 0.7573 | 0.2461 | 0.0679 | 0.2464 |
| **XGBoost (best, iter 573)** | **0.7696** | **0.2626** | **0.0669** | **0.2422** |

## Cost-Sensitive Approval Cut-Off

Using illustrative retail lending unit economics (missed default FN cost = **₹50,000** vs rejected good borrower FP cost = **₹5,000**, a **10:1** cost ratio):

- **Validation-selected optimal threshold:** **`0.09`**
- **Expected cost / applicant:** **₹2,559** vs **₹3,948** at naive `0.50` cut-off (**35.2% cost reduction**) and **₹4,036** approve-all (**36.6% reduction**)
- **Approval rate:** **70.8%** | **Default recall:** **66.2%**

![Cost-Sensitive Threshold Curve](reports/figures/cost_threshold_curve.png)

| FN:FP Cost Ratio | Optimal Cut-Off | Approval Rate | Default Recall | Cost / Applicant |
| --- | ---: | ---: | ---: | ---: |
| 5:1 | 0.160 | 87.4% | 41.5% | ₹1,646 |
| **10:1** | **0.090** | **70.8%** | **66.2%** | **₹2,559** |
| 15:1 | 0.055 | 52.6% | 81.9% | ₹3,136 |
| 20:1 | 0.050 | 48.7% | 84.4% | ₹3,480 |

## Explainability (SHAP)

Top global default drivers from `shap.TreeExplainer`: `EXT_SOURCE_MEAN` (mean |SHAP| `0.423`), `CREDIT_TERM_MONTHS` (`0.156`), `EXT_SOURCE_3` (`0.135`), `CODE_GENDER` (`0.117`), `GOODS_CREDIT_RATIO` (`0.112`).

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

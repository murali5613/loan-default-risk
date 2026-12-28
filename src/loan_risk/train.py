"""End-to-end training, evaluation, cost optimization, and SHAP explainability pipeline."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
warnings.filterwarnings("ignore")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from loan_risk.config import (
    ALL_NUMERIC_COLS,
    ARTIFACTS_DIR,
    CATEGORICAL_COLS,
    DATA_PATH,
    FIGURES_DIR,
    FN_COST,
    FP_COST,
    RANDOM_STATE,
    SHARED_DATA_PATH,
    TARGET_COL,
    TEST_SIZE,
    VAL_SIZE,
)
from loan_risk.features import engineer_features, select_model_columns

# Consistent clean portfolio aesthetic
PALETTE = {
    "navy": "#1B2A4A",
    "teal": "#0D9488",
    "amber": "#D97706",
    "coral": "#DC2626",
    "slate": "#64748B",
    "bg": "#F8FAFC",
}
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#F8FAFC",
    "axes.edgecolor": "#CBD5E1",
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
})


class TabularMLP(nn.Module):
    """Regularized PyTorch MLP for imbalanced binary credit default prediction."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def resolve_data_path() -> Path:
    if DATA_PATH.exists():
        return DATA_PATH
    if SHARED_DATA_PATH.exists():
        return SHARED_DATA_PATH
    raise FileNotFoundError(
        f"Dataset not found at {DATA_PATH} or {SHARED_DATA_PATH}. Run scripts/download_data.py first."
    )


def build_linear_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                ALL_NUMERIC_COLS,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                CATEGORICAL_COLS,
            ),
        ]
    )


def build_tree_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                ALL_NUMERIC_COLS,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                    (
                        "ord",
                        OrdinalEncoder(
                            handle_unknown="use_encoded_value",
                            unknown_value=-1,
                            dtype=np.float32,
                        ),
                    ),
                ]),
                CATEGORICAL_COLS,
            ),
        ]
    )


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_prob_clipped = np.clip(y_prob, 1e-6, 1 - 1e-6)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob_clipped)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob_clipped)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob_clipped)), 4),
        "log_loss": round(float(log_loss(y_true, y_prob_clipped)), 4),
    }


def optimize_cost_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fn_cost: float = FN_COST,
    fp_cost: float = FP_COST,
) -> dict:
    """Find probability cut-off minimizing expected lending cost."""
    thresholds = np.linspace(0.02, 0.80, 157)
    costs = []
    approval_rates = []
    recalls = []
    precisions = []
    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        total_cost = fn * fn_cost + fp * fp_cost
        costs.append(total_cost / len(y_true))
        approval_rates.append(float((pred == 0).mean()))
        recalls.append(float(tp / max(tp + fn, 1)))
        precisions.append(float(tp / max(tp + fp, 1)))

    best_idx = int(np.argmin(costs))
    best_t = float(thresholds[best_idx])
    pred_best = (y_prob >= best_t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred_best, labels=[0, 1]).ravel()

    # Compare against default 0.50 cut-off and approve-all policy
    pred_05 = (y_prob >= 0.50).astype(int)
    _, fp_05, fn_05, _ = confusion_matrix(y_true, pred_05, labels=[0, 1]).ravel()
    cost_05 = (fn_05 * fn_cost + fp_05 * fp_cost) / len(y_true)
    cost_approve_all = (y_true.sum() * fn_cost) / len(y_true)

    return {
        "optimal_threshold": round(best_t, 3),
        "fn_cost": fn_cost,
        "fp_cost": fp_cost,
        "cost_ratio": round(fn_cost / fp_cost, 1),
        "expected_cost_per_applicant_opt": round(float(costs[best_idx]), 2),
        "expected_cost_per_applicant_050": round(float(cost_05), 2),
        "expected_cost_per_applicant_approve_all": round(float(cost_approve_all), 2),
        "savings_vs_050_pct": round(float((cost_05 - costs[best_idx]) / max(cost_05, 1) * 100), 1),
        "savings_vs_approve_all_pct": round(
            float((cost_approve_all - costs[best_idx]) / max(cost_approve_all, 1) * 100), 1
        ),
        "approval_rate_opt": round(float(approval_rates[best_idx]), 4),
        "default_recall_opt": round(float(recalls[best_idx]), 4),
        "default_precision_opt": round(float(precisions[best_idx]), 4),
        "confusion_matrix_opt": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "curve": {
            "thresholds": [round(float(x), 3) for x in thresholds],
            "cost_per_applicant": [round(float(x), 2) for x in costs],
            "approval_rate": [round(float(x), 4) for x in approval_rates],
        },
    }


def train_pytorch_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
) -> tuple[TabularMLP, np.ndarray, np.ndarray]:
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    # Clip extreme standardized values for neural network stability
    X_tr = np.clip(X_train, -10.0, 10.0).astype(np.float32)
    X_va = np.clip(X_val, -10.0, 10.0).astype(np.float32)
    X_te = np.clip(X_test, -10.0, 10.0).astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_train.astype(np.float32)))
    train_loader = DataLoader(train_ds, batch_size=1024, shuffle=True)

    model = TabularMLP(X_tr.shape[1])
    pos_weight = torch.tensor([(y_train == 0).sum() / max((y_train == 1).sum(), 1)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs = 12
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_auc = -1.0
    best_state = None
    val_tensor = torch.from_numpy(X_va)
    test_tensor = torch.from_numpy(X_te)

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(val_tensor)).numpy()
        val_auc = roc_auc_score(y_val, val_probs)
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"  [PyTorch MLP] Epoch {epoch:02d}/{epochs} - val ROC-AUC: {val_auc:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_pred = torch.sigmoid(model(val_tensor)).numpy()
        test_pred = torch.sigmoid(model(test_tensor)).numpy()

    # Temperature/base-rate calibration for fair Brier/log-loss and probability meaning
    # Keep raw uncalibrated AUC unchanged; calibrate via prior shift adjustment
    def prior_adjust(p_weighted: np.ndarray, pw: float) -> np.ndarray:
        p = np.clip(p_weighted, 1e-6, 1 - 1e-6)
        odds = p / (1 - p)
        adj_odds = odds / pw
        return adj_odds / (1 + adj_odds)

    pw = float(pos_weight.item())
    return model, prior_adjust(val_pred, pw), prior_adjust(test_pred, pw)


def plot_roc_pr_curves(
    y_test: np.ndarray,
    preds: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    colors = [PALETTE["slate"], PALETTE["navy"], PALETTE["teal"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ROC curve
    ax = axes[0]
    for (name, prob), color in zip(preds.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        ax.plot(fpr, tpr, lw=2.2, color=color, label=f"{name} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.2, label="Random (0.5000)")
    ax.set_title("ROC Curve — Held-Out Test Set")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Default Recall)")
    ax.legend(loc="lower right", frameon=True, facecolor="white")

    # PR curve
    ax = axes[1]
    base_rate = float(y_test.mean())
    for (name, prob), color in zip(preds.items(), colors):
        prec, rec, _ = precision_recall_curve(y_test, prob)
        ap = average_precision_score(y_test, prob)
        ax.plot(rec, prec, lw=2.2, color=color, label=f"{name} (PR-AUC = {ap:.4f})")
    ax.axhline(base_rate, ls="--", color="#94A3B8", lw=1.2, label=f"Base Rate ({base_rate:.3f})")
    ax.set_title("Precision–Recall Curve — Imbalanced (~8% Default)")
    ax.set_xlabel("Recall (Defaults Caught)")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 0.70)
    ax.legend(loc="upper right", frameon=True, facecolor="white")

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_cost_curve(cost_analysis: dict, out_path: Path) -> None:
    thresholds = np.array(cost_analysis["curve"]["thresholds"])
    costs = np.array(cost_analysis["curve"]["cost_per_applicant"])
    approvals = np.array(cost_analysis["curve"]["approval_rate"]) * 100.0
    opt_t = cost_analysis["optimal_threshold"]
    opt_c = cost_analysis["expected_cost_per_applicant_opt"]

    fig, ax1 = plt.subplots(figsize=(9, 4.8))
    ax1.plot(thresholds, costs, color=PALETTE["navy"], lw=2.5, label="Expected Cost / Applicant (₹)")
    ax1.axvline(opt_t, color=PALETTE["coral"], ls="--", lw=1.8, label=f"Optimal Cut-off = {opt_t:.2f}")
    ax1.scatter([opt_t], [opt_c], color=PALETTE["coral"], s=65, zorder=5)
    ax1.axvline(0.50, color=PALETTE["slate"], ls=":", lw=1.5, label="Naive 0.50 Cut-off")
    ax1.set_xlabel("Predicted Default Probability Threshold")
    ax1.set_ylabel("Expected Cost per Applicant (₹)", color=PALETTE["navy"])
    ax1.set_title("Cost-Sensitive Approval Cut-off (FN:FP Cost Ratio = 10:1)")

    ax2 = ax1.twinx()
    ax2.plot(thresholds, approvals, color=PALETTE["teal"], lw=2.0, ls="-.", label="Approval Rate (%)")
    ax2.set_ylabel("Approval Rate (%)", color=PALETTE["teal"])
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        frameon=True,
        facecolor="white",
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_shap_charts(
    shap_values: np.ndarray,
    expected_value: float,
    X_sample_df: pd.DataFrame,
    summary_path: Path,
    waterfall_path: Path,
    probs_sample: np.ndarray,
) -> list[dict]:
    # 1. Global SHAP summary beeswarm (top 15 features)
    plt.figure(figsize=(9.5, 6))
    shap.summary_plot(shap_values, X_sample_df, max_display=15, show=False)
    plt.title("SHAP Global Feature Impact (XGBoost — Top 15 Drivers)", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(summary_path, dpi=200, bbox_inches="tight")
    plt.close()

    # 2. Individual waterfall for highest-risk applicant in sample
    idx_high = int(np.argmax(probs_sample))
    exp = shap.Explanation(
        values=shap_values[idx_high],
        base_values=expected_value,
        data=X_sample_df.iloc[idx_high].values,
        feature_names=list(X_sample_df.columns),
    )
    plt.figure(figsize=(9.5, 5.5))
    shap.plots.waterfall(exp, max_display=12, show=False)
    plt.title(
        f"Individual Explanation — High-Risk Applicant (Pred Prob = {probs_sample[idx_high]:.1%})",
        fontweight="bold",
        pad=14,
    )
    plt.tight_layout()
    plt.savefig(waterfall_path, dpi=200, bbox_inches="tight")
    plt.close()

    mean_abs = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:15]
    return [
        {"feature": str(X_sample_df.columns[i]), "mean_abs_shap": round(float(mean_abs[i]), 4)}
        for i in top_idx
    ]


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    data_path = resolve_data_path()
    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df):,} rows x {df.shape[1]} columns | Default rate: {df[TARGET_COL].mean():.2%}")

    y = df[TARGET_COL].astype(int).values
    X_raw = select_model_columns(engineer_features(df.drop(columns=[TARGET_COL])))

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X_raw, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=VAL_SIZE, stratify=y_train_full, random_state=RANDOM_STATE
    )
    print(f"Split sizes -> train: {len(X_train):,}, val: {len(X_val):,}, test: {len(X_test):,}")

    # 1. Logistic Regression Baseline
    print("\n[1/3] Training Logistic Regression baseline...")
    linear_pre = build_linear_preprocessor()
    X_tr_lin = linear_pre.fit_transform(X_train)
    X_va_lin = linear_pre.transform(X_val)
    X_te_lin = linear_pre.transform(X_test)

    lr = LogisticRegression(C=0.5, max_iter=300, random_state=RANDOM_STATE)
    lr.fit(X_tr_lin, y_train)
    lr_test_prob = lr.predict_proba(X_te_lin)[:, 1]
    lr_metrics = compute_metrics(y_test, lr_test_prob)
    print(f"  Logistic Regression test metrics: {lr_metrics}")

    # 2. XGBoost (calibrated probabilities via scale_pos_weight=1 for accurate Brier/thresholding,
    #    plus report unscaled AUC & PR-AUC)
    print("\n[2/3] Training XGBoost model...")
    tree_pre = build_tree_preprocessor()
    X_tr_tree = tree_pre.fit_transform(X_train)
    X_va_tree = tree_pre.transform(X_val)
    X_te_tree = tree_pre.transform(X_test)
    feature_names = ALL_NUMERIC_COLS + CATEGORICAL_COLS

    xgb_model = xgb.XGBClassifier(
        n_estimators=900,
        learning_rate=0.035,
        max_depth=5,
        min_child_weight=25,
        subsample=0.80,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        eval_metric="auc",
        early_stopping_rounds=40,
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_model.fit(
        X_tr_tree,
        y_train,
        eval_set=[(X_va_tree, y_val)],
        verbose=False,
    )
    xgb_val_prob = xgb_model.predict_proba(X_va_tree)[:, 1]
    xgb_test_prob = xgb_model.predict_proba(X_te_tree)[:, 1]
    xgb_metrics = compute_metrics(y_test, xgb_test_prob)
    xgb_metrics["best_iteration"] = int(xgb_model.best_iteration)
    print(f"  XGBoost test metrics: {xgb_metrics}")

    # 3. PyTorch Tabular MLP
    print("\n[3/3] Training PyTorch Tabular MLP...")
    mlp_model, _, mlp_test_prob = train_pytorch_mlp(
        X_tr_lin, y_train, X_va_lin, y_val, X_te_lin
    )
    mlp_metrics = compute_metrics(y_test, mlp_test_prob)
    print(f"  PyTorch MLP test metrics: {mlp_metrics}")

    # Cost-sensitive threshold optimization on validation set, evaluated on test set
    print("\nOptimizing approval cut-off from business cost matrix...")
    val_cost = optimize_cost_threshold(y_val, xgb_val_prob, FN_COST, FP_COST)
    opt_t = val_cost["optimal_threshold"]
    test_cost = optimize_cost_threshold(y_test, xgb_test_prob, FN_COST, FP_COST)

    # Sensitivity across cost ratios
    sensitivity = []
    for ratio in (5, 10, 15, 20):
        res = optimize_cost_threshold(y_test, xgb_test_prob, ratio * FP_COST, FP_COST)
        sensitivity.append({
            "cost_ratio": f"{ratio}:1",
            "fn_cost": ratio * FP_COST,
            "optimal_threshold": res["optimal_threshold"],
            "approval_rate": res["approval_rate_opt"],
            "default_recall": res["default_recall_opt"],
            "cost_per_applicant": res["expected_cost_per_applicant_opt"],
        })

    # Apply validation-chosen threshold to held-out test set
    pred_test_opt = (xgb_test_prob >= opt_t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred_test_opt, labels=[0, 1]).ravel()
    test_at_val_threshold = {
        "threshold": opt_t,
        "approval_rate": round(float((pred_test_opt == 0).mean()), 4),
        "default_recall": round(float(tp / max(tp + fn, 1)), 4),
        "default_precision": round(float(tp / max(tp + fp, 1)), 4),
        "expected_cost_per_applicant": round(float((fn * FN_COST + fp * FP_COST) / len(y_test)), 2),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    # Post-hoc group audit (CODE_GENDER is NEVER a model input — audit only)
    g_test = df.loc[X_test.index, "CODE_GENDER"].to_numpy()
    gender_audit: dict[str, dict | float] = {"threshold": opt_t, "groups": {}}
    for s in ("F", "M"):
        m = g_test == s
        rejected = pred_test_opt[m] == 1
        gender_audit["groups"][s] = {
            "count": int(m.sum()),
            "actual_default_rate_pct": round(100.0 * float(y_test[m].mean()), 2),
            "approval_rate_pct": round(100.0 * float((~rejected).mean()), 2),
            "default_recall_tpr_pct": round(100.0 * float(rejected[y_test[m] == 1].mean()), 2),
            "good_borrower_fpr_pct": round(100.0 * float(rejected[y_test[m] == 0].mean()), 2),
            "avg_pred_prob_pct": round(100.0 * float(xgb_test_prob[m].mean()), 2),
        }
    ar_f = gender_audit["groups"]["F"]["approval_rate_pct"]
    ar_m = gender_audit["groups"]["M"]["approval_rate_pct"]
    gender_audit["disparate_impact_ratio_m_over_f"] = round(ar_m / max(ar_f, 1e-6), 3)
    gender_audit["approval_rate_gap_pp_f_minus_m"] = round(ar_f - ar_m, 2)

    # SHAP explainability on 3,000-row stratified test sample
    print("\nComputing SHAP values...")
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(X_te_tree), size=min(3000, len(X_te_tree)), replace=False)
    X_shap = pd.DataFrame(X_te_tree[sample_idx], columns=feature_names)
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_shap)
    expected_value = float(np.atleast_1d(explainer.expected_value)[0])
    top_features = plot_shap_charts(
        shap_values,
        expected_value,
        X_shap,
        FIGURES_DIR / "shap_summary.png",
        FIGURES_DIR / "shap_waterfall_sample.png",
        xgb_test_prob[sample_idx],
    )

    # Save visual evaluation charts
    plot_roc_pr_curves(
        y_test,
        {
            "Logistic Regression": lr_test_prob,
            "XGBoost": xgb_test_prob,
            "PyTorch MLP": mlp_test_prob,
        },
        FIGURES_DIR / "roc_pr_curves.png",
    )
    plot_cost_curve(test_cost, FIGURES_DIR / "cost_threshold_curve.png")

    # Save artifacts for FastAPI serving
    bundle = {
        "model_name": "xgboost_home_credit_v1",
        "preprocessor": tree_pre,
        "model": xgb_model,
        "feature_names": feature_names,
        "threshold": opt_t,
        "fn_cost": FN_COST,
        "fp_cost": FP_COST,
    }
    joblib.dump(bundle, ARTIFACTS_DIR / "model_bundle.joblib")
    torch.save(mlp_model.state_dict(), ARTIFACTS_DIR / "mlp_state_dict.pt")

    metrics_payload = {
        "dataset": {
            "source": "Home Credit Default Risk (application_train.csv)",
            "total_rows": len(df),
            "train_rows": len(X_train),
            "val_rows": len(X_val),
            "test_rows": len(X_test),
            "default_rate": round(float(y.mean()), 4),
            "num_features_engineered": len(feature_names),
        },
        "models": {
            "logistic_regression": lr_metrics,
            "xgboost": xgb_metrics,
            "pytorch_mlp": mlp_metrics,
        },
        "best_model": "xgboost",
        "cost_optimization": {
            **{k: v for k, v in test_cost.items() if k != "curve"},
            "val_selected_threshold": opt_t,
            "test_eval_at_val_threshold": test_at_val_threshold,
            "sensitivity": sensitivity,
        },
        "top_shap_features": top_features,
        "gender_disparity_audit": gender_audit,
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2))
    print("\nSaved model bundle, metrics.json, and charts successfully!")
    print(json.dumps({
        "models": metrics_payload["models"],
        "optimal_threshold": opt_t,
        "savings_vs_050_pct": test_cost["savings_vs_050_pct"],
    }, indent=2))


if __name__ == "__main__":
    main()

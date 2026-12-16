"""Part 4: Model Training, Comparison, Stacking Ensemble, and Interpretation."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    recall_score,
    precision_score,
    f1_score,
    accuracy_score,
    roc_curve,
    confusion_matrix,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from preprocessing import (
    load_raw_data,
    clean_and_engineer_features,
    split_features_target,
    build_preprocessor,
    prepare_native_categorical_df,
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]

BASE_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = BASE_DIR / "figures"
RES_DIR = BASE_DIR / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


def _compute_metrics(name: str, y_true, y_prob, cv_auc_mean: float, cv_auc_std: float) -> dict:
    """Compute standardized evaluation metrics for a model."""
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "model": name,
        "cv_roc_auc_mean": float(cv_auc_mean),
        "cv_roc_auc_std": float(cv_auc_std),
        "test_roc_auc": float(roc_auc_score(y_true, y_prob)),
        "test_pr_auc": float(average_precision_score(y_true, y_prob)),
        "test_recall": float(recall_score(y_true, y_pred)),
        "test_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "test_f1": float(f1_score(y_true, y_pred)),
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
    }


def _prepare_catboost_df(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Convert categorical columns to string for CatBoost native handling."""
    X_tr = X_train.copy()
    X_te = X_test.copy()
    cat_cols = X_tr.select_dtypes(include=["category", "object", "string"]).columns.tolist()
    for col in cat_cols:
        X_tr[col] = X_tr[col].astype(str)
        X_te[col] = X_te[col].astype(str)
    return X_tr, X_te, cat_cols


def evaluate_models():
    """Train, cross-validate, stack, and evaluate baseline and tuned ML models."""
    raw_df = load_raw_data()
    feat_df = clean_and_engineer_features(raw_df)
    X_train, X_test, y_train, y_test = split_features_target(feat_df)

    test_idx = X_test.index
    test_meta = feat_df.loc[test_idx, ["Customer_ID", "rev_Mean", "eqpdays", "months"]].copy()

    prep_scaled = build_preprocessor(X_train, scale_numeric=True)
    X_train_sc = prep_scaled.fit_transform(X_train)
    X_test_sc = prep_scaled.transform(X_test)

    prep_tree = build_preprocessor(X_train, scale_numeric=False)
    X_train_tr = prep_tree.fit_transform(X_train)
    X_test_tr = prep_tree.transform(X_test)

    X_train_nat, X_test_nat = prepare_native_categorical_df(X_train, X_test)
    X_train_cb, X_test_cb, cb_cat_cols = _prepare_catboost_df(X_train_nat, X_test_nat)

    models = {
        "Dummy Baseline": (DummyClassifier(strategy="most_frequent"), X_train_tr, X_test_tr),
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=42),
            X_train_sc,
            X_test_sc,
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=200, max_depth=14, min_samples_leaf=20, n_jobs=-1, random_state=42
            ),
            X_train_tr,
            X_test_tr,
        ),
        "XGBoost (Tuned)": (
            XGBClassifier(
                n_estimators=550,
                max_depth=5,
                learning_rate=0.035,
                min_child_weight=25,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_lambda=5.0,
                enable_categorical=True,
                eval_metric="logloss",
                n_jobs=-1,
                random_state=42,
            ),
            X_train_nat,
            X_test_nat,
        ),
        "LightGBM (Tuned)": (
            LGBMClassifier(
                n_estimators=550,
                max_depth=6,
                num_leaves=31,
                min_child_samples=50,
                learning_rate=0.035,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_alpha=1.0,
                reg_lambda=5.0,
                n_jobs=-1,
                random_state=42,
                verbose=-1,
            ),
            X_train_nat,
            X_test_nat,
        ),
        "CatBoost (Tuned)": (
            CatBoostClassifier(
                iterations=800,
                depth=6,
                learning_rate=0.04,
                l2_leaf_reg=5.0,
                cat_features=cb_cat_cols,
                random_seed=42,
                verbose=0,
                thread_count=-1,
            ),
            X_train_cb,
            X_test_cb,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    roc_curves = {}
    fitted_models = {}
    oof_probs = {}
    test_probs = {}

    print("=== PART 4: IMPROVED MODEL TRAINING, CATBOOST & STACKING ===")
    for name, (model, X_tr, X_te) in models.items():
        if name in ("XGBoost (Tuned)", "LightGBM (Tuned)", "CatBoost (Tuned)"):
            if name == "CatBoost (Tuned)":
                oof_p = np.zeros(len(y_train))
                for tr_i, va_i in cv.split(X_tr, y_train):
                    m_fold = CatBoostClassifier(
                        iterations=800, depth=6, learning_rate=0.04, l2_leaf_reg=5.0,
                        cat_features=cb_cat_cols, random_seed=42, verbose=0, thread_count=-1,
                    )
                    m_fold.fit(X_tr.iloc[tr_i], y_train.iloc[tr_i])
                    oof_p[va_i] = m_fold.predict_proba(X_tr.iloc[va_i])[:, 1]
            else:
                oof_p = cross_val_predict(model, X_tr, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
            oof_probs[name] = oof_p
            fold_aucs = [
                roc_auc_score(y_train.iloc[va_idx], oof_p[va_idx])
                for _, va_idx in cv.split(X_tr, y_train)
            ]
            cv_mean, cv_std = float(np.mean(fold_aucs)), float(np.std(fold_aucs))
        else:
            cv_auc = cross_val_score(model, X_tr, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
            cv_mean, cv_std = float(cv_auc.mean()), float(cv_auc.std())

        model.fit(X_tr, y_train)
        fitted_models[name] = model
        y_prob = model.predict_proba(X_te)[:, 1]
        test_probs[name] = y_prob

        metrics = _compute_metrics(name, y_test, y_prob, cv_mean, cv_std)
        results.append(metrics)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_curves[name] = (fpr, tpr, metrics["test_roc_auc"])
        print(
            f"{name:20s} | CV AUC: {metrics['cv_roc_auc_mean']:.4f} ± {metrics['cv_roc_auc_std']:.4f} "
            f"| Test AUC: {metrics['test_roc_auc']:.4f} | PR-AUC: {metrics['test_pr_auc']:.4f} "
            f"| Recall: {metrics['test_recall']:.4f} | F1: {metrics['test_f1']:.4f} | Acc: {metrics['test_accuracy']:.4f}"
        )

    # 3-Model Stacking Ensemble (LogisticRegression meta-learner on OOF probabilities)
    stack_X_train = np.column_stack([
        oof_probs["LightGBM (Tuned)"],
        oof_probs["XGBoost (Tuned)"],
        oof_probs["CatBoost (Tuned)"],
    ])
    stack_X_test = np.column_stack([
        test_probs["LightGBM (Tuned)"],
        test_probs["XGBoost (Tuned)"],
        test_probs["CatBoost (Tuned)"],
    ])
    meta_oof = cross_val_predict(
        LogisticRegression(max_iter=1000), stack_X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    stack_fold_aucs = [
        roc_auc_score(y_train.iloc[va_idx], meta_oof[va_idx])
        for _, va_idx in cv.split(stack_X_train, y_train)
    ]
    meta_model = LogisticRegression(max_iter=1000)
    meta_model.fit(stack_X_train, y_train)
    stack_test = meta_model.predict_proba(stack_X_test)[:, 1]
    print(f"Stacking Meta-Weights (LGBM, XGB, CatBoost): {np.round(meta_model.coef_[0], 3)}")

    stack_metrics = _compute_metrics(
        "3-Model Stack", y_test, stack_test, np.mean(stack_fold_aucs), np.std(stack_fold_aucs)
    )
    results.append(stack_metrics)
    fpr_s, tpr_s, _ = roc_curve(y_test, stack_test)
    roc_curves["3-Model Stack"] = (fpr_s, tpr_s, stack_metrics["test_roc_auc"])
    print(
        f"{'3-Model Stack':20s} | CV AUC: {stack_metrics['cv_roc_auc_mean']:.4f} ± {stack_metrics['cv_roc_auc_std']:.4f} "
        f"| Test AUC: {stack_metrics['test_roc_auc']:.4f} | PR-AUC: {stack_metrics['test_pr_auc']:.4f} "
        f"| Recall: {stack_metrics['test_recall']:.4f} | F1: {stack_metrics['test_f1']:.4f} | Acc: {stack_metrics['test_accuracy']:.4f}"
    )

    res_df = pd.DataFrame(results).sort_values("test_roc_auc", ascending=False)
    best_name = res_df.iloc[0]["model"]
    y_prob_best = stack_test if best_name == "3-Model Stack" else test_probs[best_name]

    print(f"\nBest Model Selected: {best_name} (Test ROC-AUC = {res_df.iloc[0]['test_roc_auc']:.4f})")
    for thresh in [0.50, 0.40]:
        yp = (y_prob_best >= thresh).astype(int)
        print(
            f"  Threshold {thresh:.2f} -> Recall: {recall_score(y_test, yp):.4f}, "
            f"Precision: {precision_score(y_test, yp):.4f}, F1: {f1_score(y_test, yp):.4f}, "
            f"Acc: {accuracy_score(y_test, yp):.4f}"
        )

    # Risk Quintile Analysis on Test Set
    test_meta["y_true"] = y_test.values
    test_meta["y_prob"] = y_prob_best
    test_meta["risk_quintile"] = pd.qcut(
        test_meta["y_prob"], q=5, labels=["Lowest (Q1)", "Low-Mid (Q2)", "Mid (Q3)", "High-Mid (Q4)", "Highest (Q5)"]
    )
    quintile_summary = (
        test_meta.groupby("risk_quintile", observed=False)
        .agg(
            customers=("y_true", "count"),
            actual_churn_rate=("y_true", "mean"),
            avg_pred_prob=("y_prob", "mean"),
            avg_monthly_rev=("rev_Mean", "mean"),
            total_monthly_rev=("rev_Mean", "sum"),
        )
        .reset_index()
    )
    print("\n=== TEST SET RISK QUINTILE ANALYSIS ===")
    print(quintile_summary.to_string(index=False))

    # SHAP on Tuned LightGBM
    shap_model = fitted_models["LightGBM (Tuned)"]
    shap_sample = X_test_nat.iloc[:2000]
    explainer = shap.TreeExplainer(shap_model)
    shap_vals = explainer.shap_values(shap_sample)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_df = (
        pd.DataFrame({"feature": X_test_nat.columns.tolist(), "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .head(12)
    )
    print("\n=== TOP 12 CHURN DRIVERS (MEAN |SHAP|) ===")
    print(shap_df.to_string(index=False))

    with open(RES_DIR / "model_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    quintile_summary.to_csv(RES_DIR / "risk_quintiles.csv", index=False)
    test_meta.to_csv(RES_DIR / "test_predictions.csv", index=False)

    _plot_model_comparison(res_df, roc_curves)
    _plot_risk_and_shap(quintile_summary, shap_df, best_name)


def _plot_model_comparison(res_df: pd.DataFrame, roc_curves: dict) -> None:
    """Plot model ROC-AUC comparison and ROC curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))

    plot_df = res_df.sort_values("test_roc_auc", ascending=True)
    colors = ["#2b5c8f" if i == len(plot_df) - 1 else "#7f9eb2" for i in range(len(plot_df))]
    axes[0].barh(plot_df["model"], plot_df["test_roc_auc"] * 100, color=colors)
    axes[0].set_xlabel("Test ROC-AUC (%)")
    axes[0].set_title("Model Comparison (Test Set ROC-AUC)", fontweight="bold")
    axes[0].set_xlim(45, 76)
    for i, v in enumerate(plot_df["test_roc_auc"] * 100):
        axes[0].text(v + 0.4, i, f"{v:.2f}%", va="center", fontsize=9, fontweight="bold")

    best_model_name = res_df.iloc[0]["model"]
    for name, (fpr, tpr, auc_val) in roc_curves.items():
        lw = 2.4 if name == best_model_name else 1.2
        ls = "--" if "Dummy" in name else "-"
        axes[1].plot(fpr, tpr, lw=lw, linestyle=ls, label=f"{name} ({auc_val:.3f})")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].set_title("ROC Curves on Held-Out Test Set (n=20,000)", fontweight="bold")
    axes[1].legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_comparison.png")
    plt.close()


def _plot_risk_and_shap(quintile_summary: pd.DataFrame, shap_df: pd.DataFrame, best_name: str) -> None:
    """Plot churn rate by predicted risk quintile and top SHAP drivers."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))

    q_colors = ["#4a7c9b", "#4a7c9b", "#6c8ea4", "#e67e22", "#d9534f"]
    bars = axes[0].bar(
        quintile_summary["risk_quintile"].astype(str),
        quintile_summary["actual_churn_rate"] * 100,
        color=q_colors,
    )
    axes[0].set_ylabel("Actual Churn Rate (%)")
    axes[0].set_title(f"Actual Churn Rate by {best_name} Risk Quintile", fontweight="bold")
    axes[0].tick_params(axis="x", rotation=18)
    axes[0].set_ylim(0, 82)
    for bar, val in zip(bars, quintile_summary["actual_churn_rate"] * 100):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", fontweight="bold")

    top_s = shap_df.iloc[::-1]
    axes[1].barh(top_s["feature"], top_s["mean_abs_shap"], color="#2b5c8f")
    axes[1].set_xlabel("Mean |SHAP value| (Impact on Churn Prediction)")
    axes[1].set_title("Top 12 Churn Drivers (Tuned LightGBM SHAP)", fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_risk_and_drivers.png")
    plt.close()


if __name__ == "__main__":
    evaluate_models()

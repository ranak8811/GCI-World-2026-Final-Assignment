"""Build a clean, modular, human-style Jupyter Notebook: Anwar8811.ipynb."""

import nbformat as nbf
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
NB_PATH = BASE_DIR / "Anwar8811.ipynb"

nb = nbf.v4.new_notebook()
cells = []

# Title
cells.append(nbf.v4.new_markdown_cell("""# GCI World 2026 Final Assignment — Company A Telecom Retention Proposal
**Omnicampus Account:** `Anwar8811`  
**Goal:** Conduct EDA on Company A's 100,000-customer telecom dataset, build and compare churn prediction models, and deliver a data-driven retention proposal with quantified ROI."""))

# 1. Setup
cells.append(nbf.v4.new_markdown_cell("## 1. Setup & Libraries"))
cells.append(nbf.v4.new_code_cell("""from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120"""))

cells.append(nbf.v4.new_code_cell("""from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, recall_score,
    precision_score, f1_score, accuracy_score
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier"""))

cells.append(nbf.v4.new_code_cell("""# Locate dataset folder flexibly (local repo or Colab)
for candidate in [Path("Final Assignment/telecom"), Path("telecom"), Path(".")]:
    if (candidate / "Client.csv").exists() and (candidate / "Record.csv").exists():
        DATA_DIR = candidate
        break
else:
    raise FileNotFoundError("Could not locate Client.csv and Record.csv")

print(f"Dataset directory: {DATA_DIR.resolve()}")"""))

# 2. Market Context
cells.append(nbf.v4.new_markdown_cell("""## 2. Market Context & Problem Definition
- **Market Size & Growth:** The global telecom services market reached **~$2.1T in 2025** (~$2.12T–$2.2T in 2026, **7.1% CAGR**), with wireless holding **~78–79%** share (Grand View Research; Fortune Business Insights).
- **Retention vs. Acquisition:** Telecom averages **~21.5% annual churn** (Focus Digital), while **CAC (~$300)** is **14–17x higher** than **CRC (~$18)** (Artisan Growth Strategies). Predictive churn models can cut churn by **12%–25%** (Wipro).
- **ML Task & Objective:** Binary classification (`churn` ∈ {0, 1}, 31–60 days post-observation) to rank at-risk customers and target high-value subscribers with a **$20 retention offer**.
- **Metrics:** **ROC-AUC** (ranking quality), **PR-AUC**, and **Recall / F1** (catching churners avoids ~$58/mo revenue loss per customer)."""))

# 3. Load & Merge
cells.append(nbf.v4.new_markdown_cell("## 3. Data Loading, Merging & Quality Checks"))
cells.append(nbf.v4.new_code_cell("""client = pd.read_csv(DATA_DIR / "Client.csv")
record = pd.read_csv(DATA_DIR / "Record.csv")
df = pd.merge(client, record, on="Customer_ID", how="inner")

print(f"Client.csv: {client.shape} | Record.csv: {record.shape}")
print(f"Merged: {df.shape[0]:,} rows x {df.shape[1]} cols | Duplicates: {df.duplicated().sum()}")"""))

cells.append(nbf.v4.new_code_cell("""# Target balance & revenue at risk
churn_rate = df["churn"].mean() * 100
total_rev = df["rev_Mean"].sum()
churn_rev = df.loc[df["churn"] == 1, "rev_Mean"].sum()

print(f"Overall Churn Rate: {churn_rate:.2f}% ({df['churn'].sum():,} churned)")
print(f"Monthly Revenue at Risk: ${churn_rev:,.2f} / ${total_rev:,.2f} ({churn_rev/total_rev*100:.2f}%)")"""))

cells.append(nbf.v4.new_code_cell("""# Top missing columns & basic sanity checks
miss_pct = (df.isna().mean() * 100).sort_values(ascending=False)
print("Top 10 missing columns (%):")
display(miss_pct.head(10).round(2))
print(f"Anomalies -> eqpdays < 0: {(df['eqpdays'] < 0).sum()} | rev_Mean < 0: {(df['rev_Mean'] < 0).sum()}")"""))

# 4. EDA Plots
cells.append(nbf.v4.new_markdown_cell("## 4. Exploratory Data Analysis (EDA)"))
cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(11, 4))

churn_pct = df["churn"].value_counts(normalize=True).sort_index() * 100
axes[0].bar(["Retained (0)", "Churned (1)"], churn_pct.values, color=["#2b5c8f", "#d9534f"], width=0.5)
axes[0].set_title("Customer Churn Distribution (n=100,000)", fontweight="bold")
axes[0].set_ylabel("Percentage (%)")
axes[0].set_ylim(0, 65)
for i, v in enumerate(churn_pct.values):
    axes[0].text(i, v + 1.5, f"{v:.1f}%", ha="center", fontweight="bold")

valid_eqp = df[df["eqpdays"] >= 0].copy()
valid_eqp["eqp_bin"] = pd.cut(valid_eqp["eqpdays"], bins=[-1, 180, 365, 545, 730, 5000],
                              labels=["0-6m", "6-12m", "12-18m", "18-24m", "24m+"])
e_grp = valid_eqp.groupby("eqp_bin", observed=False)["churn"].mean() * 100
axes[1].bar(e_grp.index.astype(str), e_grp.values, color=["#4a7c9b"]*3 + ["#d9534f"]*2)
axes[1].set_title("Churn Rate by Handset Age (eqpdays)", fontweight="bold")
axes[1].set_ylabel("Churn Rate (%)")
axes[1].set_ylim(0, 68)
for i, v in enumerate(e_grp.values):
    axes[1].text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)

plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(11, 4))

mou_bin = pd.cut(df["change_mou"], bins=[-1e9, -50, -10, 10, 50, 1e9],
                 labels=["Drop >50", "Drop 10-50", "Stable", "Rise 10-50", "Rise >50"])
m_grp = df.groupby(mou_bin, observed=False)["churn"].mean() * 100
axes[0].bar(m_grp.index.astype(str), m_grp.values, color=["#d9534f", "#e67e22", "#4a7c9b", "#4a7c9b", "#4a7c9b"])
axes[0].set_title("Churn Rate by Usage Change (change_mou)", fontweight="bold")
axes[0].set_ylabel("Churn Rate (%)")
axes[0].set_ylim(0, 65)
axes[0].tick_params(axis="x", rotation=15)
for i, v in enumerate(m_grp.values):
    axes[0].text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)

r_grp = df.groupby("refurb_new")["churn"].mean() * 100
a_grp = df.groupby("asl_flag")["churn"].mean() * 100
labels = [f"Handset: {k}" for k in r_grp.index] + [f"ASL: {k}" for k in a_grp.index]
vals = list(r_grp.values) + list(a_grp.values)
axes[1].bar(labels, vals, color=["#4a7c9b", "#d9534f", "#2b5c8f", "#4a7c9b"])
axes[1].set_title("Churn by Handset Type & Spending Limit", fontweight="bold")
axes[1].set_ylabel("Churn Rate (%)")
axes[1].set_ylim(0, 65)
for i, v in enumerate(vals):
    axes[1].text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)

plt.tight_layout()
plt.show()"""))

# 5. Cleaning & Feature Engineering
cells.append(nbf.v4.new_markdown_cell("## 5. Data Cleaning & Feature Engineering"))
cells.append(nbf.v4.new_code_cell("""feat_df = df.copy()

# Replace invalid negative equipment age / revenue with NaN for clean imputation
feat_df.loc[feat_df["eqpdays"] < 0, "eqpdays"] = np.nan
feat_df.loc[feat_df["rev_Mean"] < 0, "rev_Mean"] = np.nan

demo_cols = ["numbcars", "dwllsize", "HHstatin", "ownrent", "dwlltype", "lor", "income", "adults", "infobase", "hnd_webcap"]
feat_df["missing_demo_count"] = feat_df[[c for c in demo_cols if c in feat_df.columns]].isna().sum(axis=1)"""))

cells.append(nbf.v4.new_code_cell("""# Call quality, overage & customer care ratios
eps = 1e-5
feat_df["drop_blk_rate"] = feat_df["drop_blk_Mean"] / (feat_df["attempt_Mean"] + eps)
feat_df["completion_rate"] = feat_df["complete_Mean"] / (feat_df["attempt_Mean"] + eps)
feat_df["overage_rev_ratio"] = feat_df["ovrrev_Mean"] / (feat_df["rev_Mean"].clip(lower=0) + eps)
feat_df["custcare_per_call"] = feat_df["custcare_Mean"] / (feat_df["attempt_Mean"] + eps)
feat_df["rev_per_mou"] = feat_df["rev_Mean"].clip(lower=0) / (feat_df["mou_Mean"] + eps)
feat_df["voice_drop_rate"] = feat_df["drop_vce_Mean"] / (feat_df["plcd_vce_Mean"] + 1.0)
feat_df["frustration_score"] = feat_df["custcare_Mean"] * feat_df["drop_vce_Mean"]"""))

cells.append(nbf.v4.new_code_cell("""# Usage/revenue momentum & handset lifecycle features
feat_df["mou_3m_vs_6m_ratio"] = feat_df["avg3mou"] / (feat_df["avg6mou"] + eps)
feat_df["rev_3m_vs_6m_ratio"] = feat_df["avg3rev"] / (feat_df["avg6rev"] + eps)
feat_df["mou_3m_vs_life_ratio"] = feat_df["avg3mou"] / (feat_df["avgmou"] + 1.0)
feat_df["rev_3m_vs_life_ratio"] = feat_df["avg3rev"] / (feat_df["avgrev"] + 1.0)
feat_df["mou_curr_vs_3m_ratio"] = feat_df["mou_Mean"] / (feat_df["avg3mou"] + 1.0)
feat_df["rev_curr_vs_3m_ratio"] = feat_df["rev_Mean"].clip(lower=0) / (feat_df["avg3rev"] + 1.0)
feat_df["eqp_to_tenure_ratio"] = feat_df["eqpdays"] / (feat_df["months"] * 30.4 + eps)
feat_df["months_since_upgrade"] = (feat_df["months"] - feat_df["eqpdays"] / 30.4).clip(lower=0)
feat_df["hnd_price_per_month"] = feat_df["hnd_price"] / (feat_df["eqpdays"] / 30.4 + 1.0)"""))

cells.append(nbf.v4.new_code_cell("""# Additional interaction flags & outlier clipping
feat_df["active_sub_ratio"] = feat_df["actvsubs"] / (feat_df["uniqsubs"] + eps)
feat_df["is_zero_mou"] = (feat_df["mou_Mean"] == 0).astype(int)
feat_df["has_overage"] = (feat_df["ovrrev_Mean"] > 0).astype(int)
feat_df["arpu_shift"] = feat_df["rev_Mean"] - feat_df["avgrev"]
feat_df["arpu_ratio"] = feat_df["rev_Mean"].clip(lower=0) / (feat_df["avgrev"].clip(lower=0) + 1.0)
feat_df["eqp_x_mou_drop"] = feat_df["eqpdays"] / (feat_df["mou_curr_vs_3m_ratio"].clip(lower=0) + 0.1)
feat_df["rev_change_vs_3m"] = feat_df["rev_Mean"].clip(lower=0) - feat_df["avg3rev"].clip(lower=0)

ratio_cols = [
    "drop_blk_rate", "completion_rate", "overage_rev_ratio", "custcare_per_call", "rev_per_mou",
    "voice_drop_rate", "frustration_score", "mou_3m_vs_6m_ratio", "rev_3m_vs_6m_ratio",
    "mou_3m_vs_life_ratio", "rev_3m_vs_life_ratio", "mou_curr_vs_3m_ratio", "rev_curr_vs_3m_ratio",
    "eqp_to_tenure_ratio", "hnd_price_per_month", "active_sub_ratio", "arpu_ratio", "eqp_x_mou_drop",
]
for c in ratio_cols:
    feat_df[c] = feat_df[c].clip(lower=feat_df[c].quantile(0.005), upper=feat_df[c].quantile(0.995))

print(f"Feature-engineered shape: {feat_df.shape}")"""))

# 6. Train/Test Split & Preprocessors
cells.append(nbf.v4.new_markdown_cell("## 6. Leak-Free Train/Test Split & Preprocessing"))
cells.append(nbf.v4.new_code_cell("""y = feat_df["churn"].astype(int)
X = feat_df.drop(columns=["churn", "Customer_ID"])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Train: {X_train.shape} (churn={y_train.mean()*100:.2f}%) | Test: {X_test.shape} (churn={y_test.mean()*100:.2f}%)")"""))

cells.append(nbf.v4.new_code_cell("""num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

prep_scaled = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
                      ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=0.005, sparse_output=False))]), cat_cols),
])
prep_tree = ColumnTransformer([
    ("num", SimpleImputer(strategy="median", add_indicator=True), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
                      ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=0.005, sparse_output=False))]), cat_cols),
])

X_train_sc, X_test_sc = prep_scaled.fit_transform(X_train), prep_scaled.transform(X_test)
X_train_tr, X_test_tr = prep_tree.fit_transform(X_train), prep_tree.transform(X_test)"""))

cells.append(nbf.v4.new_code_cell("""# Native categorical DataFrames for LightGBM, XGBoost, and CatBoost
X_train_nat, X_test_nat = X_train.copy(), X_test.copy()
for col in cat_cols:
    tr_v = X_train_nat[col].fillna("Missing").astype(str)
    cats = sorted(tr_v.unique().tolist())
    if "Missing" not in cats:
        cats.append("Missing")
    X_train_nat[col] = pd.Categorical(tr_v, categories=cats)
    te_v = X_test_nat[col].fillna("Missing").astype(str)
    X_test_nat[col] = pd.Categorical(te_v.where(te_v.isin(cats), "Missing"), categories=cats)

X_train_cb, X_test_cb = X_train_nat.copy(), X_test_nat.copy()
for col in cat_cols:
    X_train_cb[col] = X_train_cb[col].astype(str)
    X_test_cb[col] = X_test_cb[col].astype(str)"""))

# 7. Modeling
cells.append(nbf.v4.new_markdown_cell("## 7. Model Training, Comparison & Stacking Ensemble"))
cells.append(nbf.v4.new_code_cell("""cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results, oof_probs, test_probs = [], {}, {}

def record_result(name, cv_auc, y_prob):
    results.append({
        "Model": name,
        "CV_ROC_AUC": round(cv_auc, 4),
        "Test_ROC_AUC": round(roc_auc_score(y_test, y_prob), 4),
        "Test_PR_AUC": round(average_precision_score(y_test, y_prob), 4),
        "Recall_0.5": round(recall_score(y_test, (y_prob >= 0.5).astype(int)), 4),
        "F1_0.5": round(f1_score(y_test, (y_prob >= 0.5).astype(int)), 4),
    })"""))

cells.append(nbf.v4.new_code_cell("""# Baseline models: Dummy & Logistic Regression
for name, model, Xtr, Xte in [
    ("Dummy Baseline", DummyClassifier(strategy="most_frequent"), X_train_tr, X_test_tr),
    ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42), X_train_sc, X_test_sc),
    ("Random Forest", RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=20, n_jobs=-1, random_state=42), X_train_tr, X_test_tr),
]:
    cv_auc = cross_val_score(model, Xtr, y_train, cv=cv, scoring="roc_auc", n_jobs=-1).mean()
    model.fit(Xtr, y_train)
    yp = model.predict_proba(Xte)[:, 1]
    test_probs[name] = yp
    record_result(name, cv_auc, yp)"""))

cells.append(nbf.v4.new_code_cell("""# Tuned XGBoost & LightGBM with 5-fold OOF predictions
xgb_m = XGBClassifier(n_estimators=550, max_depth=5, learning_rate=0.035, min_child_weight=25,
                      subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0, enable_categorical=True,
                      eval_metric="logloss", n_jobs=-1, random_state=42)
lgb_m = LGBMClassifier(n_estimators=550, max_depth=6, num_leaves=31, min_child_samples=50,
                       learning_rate=0.035, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                       reg_alpha=1.0, reg_lambda=5.0, n_jobs=-1, random_state=42, verbose=-1)

for name, model in [("XGBoost (Tuned)", xgb_m), ("LightGBM (Tuned)", lgb_m)]:
    oof_p = cross_val_predict(model, X_train_nat, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    oof_probs[name] = oof_p
    cv_auc = np.mean([roc_auc_score(y_train.iloc[va], oof_p[va]) for _, va in cv.split(X_train_nat, y_train)])
    model.fit(X_train_nat, y_train)
    test_probs[name] = model.predict_proba(X_test_nat)[:, 1]
    record_result(name, cv_auc, test_probs[name])"""))

cells.append(nbf.v4.new_code_cell("""# Tuned CatBoost with 5-fold OOF predictions
oof_cb = np.zeros(len(y_train))
for tr_i, va_i in cv.split(X_train_cb, y_train):
    m_cb = CatBoostClassifier(iterations=800, depth=6, learning_rate=0.04, l2_leaf_reg=5.0,
                              cat_features=cat_cols, random_seed=42, verbose=0, thread_count=-1)
    m_cb.fit(X_train_cb.iloc[tr_i], y_train.iloc[tr_i])
    oof_cb[va_i] = m_cb.predict_proba(X_train_cb.iloc[va_i])[:, 1]

oof_probs["CatBoost (Tuned)"] = oof_cb
cb_full = CatBoostClassifier(iterations=800, depth=6, learning_rate=0.04, l2_leaf_reg=5.0,
                             cat_features=cat_cols, random_seed=42, verbose=0, thread_count=-1).fit(X_train_cb, y_train)
test_probs["CatBoost (Tuned)"] = cb_full.predict_proba(X_test_cb)[:, 1]
cb_cv_auc = np.mean([roc_auc_score(y_train.iloc[va], oof_cb[va]) for _, va in cv.split(X_train_cb, y_train)])
record_result("CatBoost (Tuned)", cb_cv_auc, test_probs["CatBoost (Tuned)"])"""))

cells.append(nbf.v4.new_code_cell("""# 3-Model Stacking Ensemble (Logistic Regression meta-learner)
stack_tr = np.column_stack([oof_probs["LightGBM (Tuned)"], oof_probs["XGBoost (Tuned)"], oof_probs["CatBoost (Tuned)"]])
stack_te = np.column_stack([test_probs["LightGBM (Tuned)"], test_probs["XGBoost (Tuned)"], test_probs["CatBoost (Tuned)"]])

meta_oof = cross_val_predict(LogisticRegression(max_iter=1000), stack_tr, y_train, cv=cv, method="predict_proba")[:, 1]
stack_cv_auc = np.mean([roc_auc_score(y_train.iloc[va], meta_oof[va]) for _, va in cv.split(stack_tr, y_train)])
meta_model = LogisticRegression(max_iter=1000).fit(stack_tr, y_train)
stack_pred = meta_model.predict_proba(stack_te)[:, 1]
record_result("3-Model Stack", stack_cv_auc, stack_pred)

res_df = pd.DataFrame(results).sort_values("Test_ROC_AUC", ascending=False)
display(res_df)
print(f"3-Model Stack Recall at threshold 0.40: {recall_score(y_test, (stack_pred >= 0.40).astype(int)):.4f}")"""))

# 8. Risk Quintiles & SHAP
cells.append(nbf.v4.new_markdown_cell("## 8. Risk Quintile Calibration & SHAP Churn Drivers"))
cells.append(nbf.v4.new_code_cell("""test_meta = feat_df.loc[X_test.index, ["Customer_ID", "rev_Mean"]].copy()
test_meta["y_true"] = y_test.values
test_meta["y_prob"] = stack_pred
test_meta["risk_quintile"] = pd.qcut(test_meta["y_prob"], q=5, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4", "Q5 (Highest)"])

q_sum = test_meta.groupby("risk_quintile", observed=False)["y_true"].mean() * 100
display(q_sum.round(2).rename("Actual Churn Rate (%)"))"""))

cells.append(nbf.v4.new_code_cell("""explainer = shap.TreeExplainer(lgb_m)
sv = explainer.shap_values(X_test_nat.iloc[:2000])
if isinstance(sv, list):
    sv = sv[1]
shap_top = pd.Series(np.abs(sv).mean(axis=0), index=X_test_nat.columns).sort_values(ascending=False).head(12)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].bar(q_sum.index.astype(str), q_sum.values, color=["#4a7c9b", "#4a7c9b", "#6c8ea4", "#e67e22", "#d9534f"])
axes[0].set_title("Actual Churn Rate by 3-Model Stack Risk Quintile", fontweight="bold")
axes[0].set_ylabel("Actual Churn Rate (%)")
axes[0].set_ylim(0, 82)
for i, v in enumerate(q_sum.values):
    axes[0].text(i, v + 1.5, f"{v:.1f}%", ha="center", fontweight="bold")

shap_top.iloc[::-1].plot(kind="barh", ax=axes[1], color="#2b5c8f")
axes[1].set_title("Top 12 Churn Drivers (Tuned LightGBM SHAP)", fontweight="bold")
axes[1].set_xlabel("Mean |SHAP value|")
plt.tight_layout()
plt.show()"""))

# 9. Business Proposal & ROI
cells.append(nbf.v4.new_markdown_cell("""## 9. Quantified Business Proposal & ROI Sensitivity
Comparing **3 targeting strategies** on a **$400,000 budget** ($20 retention offer × 20,000 customers in the 100k base, 6-month retention horizon):
1. **Untargeted Random 20%**
2. **Risk-Only Top 20%** (`P(churn)`)
3. **Value-Weighted Top 20%** (`P(churn) × rev_Mean`) — **Recommended**"""))

cells.append(nbf.v4.new_code_cell("""test_meta["rev_Mean"] = test_meta["rev_Mean"].fillna(test_meta["rev_Mean"].median()).clip(lower=0)
test_meta["expected_rev_at_risk"] = test_meta["y_prob"] * test_meta["rev_Mean"]
scale = 100_000 / len(test_meta)

def eval_strategy(sub, wr=0.20, offer=20.0, months=6):
    n_full = len(sub) * scale
    churners = sub["y_true"].sum() * scale
    ltv = sub.loc[sub["y_true"] == 1, "rev_Mean"].mean() * months
    cost = n_full * offer
    gross = churners * wr * ltv
    net = gross - cost
    return {"Churners Reached": int(round(churners)), "Avg Churner LTV ($)": round(ltv, 2),
            "Break-Even (%)": round(cost / (churners * ltv) * 100, 2),
            "Gross Kept ($)": round(gross, 0), "Net Impact ($)": round(net, 0), "ROI (%)": round(net / cost * 100, 1)}"""))

cells.append(nbf.v4.new_code_cell("""vw = test_meta[test_meta["expected_rev_at_risk"] >= test_meta["expected_rev_at_risk"].quantile(0.80)]
ro = test_meta[test_meta["y_prob"] >= test_meta["y_prob"].quantile(0.80)]
ra = test_meta.sample(frac=0.20, random_state=42)

roi_df = pd.DataFrame({
    "Untargeted Random 20%": eval_strategy(ra),
    "Risk-Only Top 20% (P)": eval_strategy(ro),
    "Value-Weighted Top 20% (P*Rev)": eval_strategy(vw),
}).T
display(roi_df)"""))

cells.append(nbf.v4.new_code_cell("""# Sensitivity across win-back rates (10% to 30%)
wrs = [0.10, 0.15, 0.20, 0.25, 0.30]
vw_nets = [eval_strategy(vw, wr=w)["Net Impact ($)"] / 1e3 for w in wrs]
ro_nets = [eval_strategy(ro, wr=w)["Net Impact ($)"] / 1e3 for w in wrs]

x = np.arange(len(wrs))
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.bar(x - 0.18, vw_nets, 0.35, label="Value-Weighted (P x Rev)", color="#1f4e78")
ax.bar(x + 0.18, ro_nets, 0.35, label="Risk-Only (P(churn))", color="#6c9ac4")
ax.set_xticks(x)
ax.set_xticklabels([f"{int(w*100)}%" for w in wrs])
ax.set_xlabel("Win-Back Rate Assumption")
ax.set_ylabel("Net Financial Impact ($ Thousands)")
ax.set_title("Net Impact Sensitivity: Value-Weighted vs. Risk-Only ($400K Budget)", fontweight="bold")
ax.legend()
for i, v in enumerate(vw_nets):
    ax.text(i - 0.18, v + 25, f"${v:,.0f}K", ha="center", fontsize=8.5, fontweight="bold")
plt.tight_layout()
plt.show()"""))

# 10. Next Steps & References
cells.append(nbf.v4.new_markdown_cell("""## 10. Next Steps, Risks & References
- **3-Month A/B Pilot:** Score active subscribers monthly, rank by `P(churn) × rev_Mean`, and split the Top 20% into **90% Treatment ($20 targeted offer)** / **10% Control**. Scale if win-back beats the **5.22% break-even threshold**.
- **Risk Mitigation:** Quarterly retraining to handle behavioral drift; personalized offers matched to SHAP drivers (handset upgrade credit for high `eqpdays`, plan optimization for `mou_curr_vs_3m_ratio` drops).

### References
1. Grand View Research — *Global Telecom Services Market Size & Share Report*: https://www.grandviewresearch.com/industry-analysis/global-telecom-services-market
2. Fortune Business Insights — *Telecom Services Market Size, Share & Growth*: https://www.fortunebusinessinsights.com/telecom-services-market-116377
3. Artisan Growth Strategies — *Customer Acquisition Cost vs. Retention Cost Analysis & Benchmarks*: https://www.artisangrowthstrategies.com/blog/customer-acquisition-cost-vs-retention-cost-analysis-benchmarks
4. Focus Digital — *Average Churn Rate by Industry*: https://focus-digital.co/average-churn-rate-by-industry/
5. Wipro — *Revenue Enhancement and Churn Prevention for Telecom Service Providers*: https://www.wipro.com/communications/articles/revenue-enhancement-and-churn-prevention-for-telecom-service-pro/"""))

nb["cells"] = cells
nbf.write(nb, NB_PATH)
print(f"Wrote {len(cells)} cells to {NB_PATH}")

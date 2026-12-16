"""Part 3: Data Cleaning, Feature Engineering, and Leak-Free Preprocessing."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Final Assignment" / "telecom"


def load_raw_data() -> pd.DataFrame:
    """Load and inner-merge Client.csv and Record.csv on Customer_ID."""
    client = pd.read_csv(DATA_DIR / "Client.csv")
    record = pd.read_csv(DATA_DIR / "Record.csv")
    return pd.merge(client, record, on="Customer_ID", how="inner")


def clean_and_engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean known anomalies and create domain-specific telecom features."""
    out = df.copy()

    # 1. Clean anomalies discovered in EDA
    if "eqpdays" in out.columns:
        out.loc[out["eqpdays"] < 0, "eqpdays"] = np.nan
    if "rev_Mean" in out.columns:
        out.loc[out["rev_Mean"] < 0, "rev_Mean"] = np.nan

    # 2. Missingness count across demographic columns (row-wise, leak-free)
    demo_cols = [
        "numbcars", "dwllsize", "HHstatin", "ownrent", "dwlltype",
        "lor", "income", "adults", "infobase", "hnd_webcap",
    ]
    existing_demo = [c for c in demo_cols if c in out.columns]
    out["missing_demo_count"] = out[existing_demo].isna().sum(axis=1)

    # 3. Domain-engineered behavioral & lifecycle features
    eps = 1e-5
    out["drop_blk_rate"] = out["drop_blk_Mean"] / (out["attempt_Mean"] + eps)
    out["completion_rate"] = out["complete_Mean"] / (out["attempt_Mean"] + eps)
    out["overage_rev_ratio"] = out["ovrrev_Mean"] / (out["rev_Mean"].clip(lower=0) + eps)
    out["mou_3m_vs_6m_ratio"] = out["avg3mou"] / (out["avg6mou"] + eps)
    out["rev_3m_vs_6m_ratio"] = out["avg3rev"] / (out["avg6rev"] + eps)
    out["custcare_per_call"] = out["custcare_Mean"] / (out["attempt_Mean"] + eps)
    out["eqp_to_tenure_ratio"] = out["eqpdays"] / (out["months"] * 30.4 + eps)
    out["rev_per_mou"] = out["rev_Mean"].clip(lower=0) / (out["mou_Mean"] + eps)

    # 4. Additional behavioral shift & household interaction features
    out["mou_3m_vs_life_ratio"] = out["avg3mou"] / (out["avgmou"] + 1.0)
    out["rev_3m_vs_life_ratio"] = out["avg3rev"] / (out["avgrev"] + 1.0)
    out["mou_curr_vs_3m_ratio"] = out["mou_Mean"] / (out["avg3mou"] + 1.0)
    out["rev_curr_vs_3m_ratio"] = out["rev_Mean"].clip(lower=0) / (out["avg3rev"] + 1.0)
    out["active_sub_ratio"] = out["actvsubs"] / (out["uniqsubs"] + eps)
    out["hnd_price_per_month"] = out["hnd_price"] / (out["eqpdays"] / 30.4 + 1.0)
    out["is_zero_mou"] = (out["mou_Mean"] == 0).astype(int)
    out["has_overage"] = (out["ovrrev_Mean"] > 0).astype(int)

    # 5. Deeper top-driver interactions
    out["months_since_upgrade"] = (out["months"] - out["eqpdays"] / 30.4).clip(lower=0)
    out["arpu_shift"] = out["rev_Mean"] - out["avgrev"]
    out["arpu_ratio"] = out["rev_Mean"].clip(lower=0) / (out["avgrev"].clip(lower=0) + 1.0)
    out["voice_drop_rate"] = out["drop_vce_Mean"] / (out["plcd_vce_Mean"] + 1.0)
    out["frustration_score"] = out["custcare_Mean"] * out["drop_vce_Mean"]
    out["eqp_x_mou_drop"] = out["eqpdays"] / (out["mou_curr_vs_3m_ratio"].clip(lower=0) + 0.1)
    out["rev_change_vs_3m"] = out["rev_Mean"].clip(lower=0) - out["avg3rev"].clip(lower=0)

    # Cap extreme ratios caused by near-zero denominators
    ratio_cols = [
        "drop_blk_rate", "completion_rate", "overage_rev_ratio",
        "mou_3m_vs_6m_ratio", "rev_3m_vs_6m_ratio", "custcare_per_call",
        "eqp_to_tenure_ratio", "rev_per_mou",
        "mou_3m_vs_life_ratio", "rev_3m_vs_life_ratio",
        "mou_curr_vs_3m_ratio", "rev_curr_vs_3m_ratio",
        "active_sub_ratio", "hnd_price_per_month",
        "arpu_ratio", "voice_drop_rate", "frustration_score", "eqp_x_mou_drop",
    ]
    for col in ratio_cols:
        hi = out[col].quantile(0.995)
        lo = out[col].quantile(0.005)
        out[col] = out[col].clip(lower=lo, upper=hi)

    return out


def prepare_native_categorical_df(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Prepare DataFrames with native pandas 'category' dtype for LightGBM/XGBoost."""
    X_tr = X_train.copy()
    X_te = X_test.copy()
    cat_cols = X_tr.select_dtypes(exclude=[np.number]).columns.tolist()

    for col in cat_cols:
        tr_vals = X_tr[col].fillna("Missing").astype(str)
        cats = sorted(tr_vals.unique().tolist())
        if "Missing" not in cats:
            cats.append("Missing")
        X_tr[col] = pd.Categorical(tr_vals, categories=cats)

        te_vals = X_te[col].fillna("Missing").astype(str)
        te_vals = te_vals.where(te_vals.isin(cats), "Missing")
        X_te[col] = pd.Categorical(te_vals, categories=cats)

    return X_tr, X_te


def split_features_target(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Split into stratified train/test sets before any imputation/scaling."""
    y = df["churn"].astype(int)
    X = df.drop(columns=["churn", "Customer_ID"], errors="ignore")

    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def build_preprocessor(X_train: pd.DataFrame, scale_numeric: bool = True) -> ColumnTransformer:
    """Build leak-free sklearn ColumnTransformer for numeric and categorical features."""
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    num_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=0.005, sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


if __name__ == "__main__":
    raw_df = load_raw_data()
    feat_df = clean_and_engineer_features(raw_df)
    X_train, X_test, y_train, y_test = split_features_target(feat_df)

    prep_scaled = build_preprocessor(X_train, scale_numeric=True)
    X_train_proc = prep_scaled.fit_transform(X_train)
    X_test_proc = prep_scaled.transform(X_test)

    print("=== PART 3: PREPROCESSING & FEATURE ENGINEERING SUMMARY ===")
    print(f"Raw merged shape: {raw_df.shape}")
    print(f"After feature engineering: {feat_df.shape}")
    print(f"Train split: {X_train.shape}, Test split: {X_test.shape}")
    print(f"Train churn rate: {y_train.mean()*100:.2f}%, Test churn rate: {y_test.mean()*100:.2f}%")
    print(f"Processed matrix (scaled + OHE + missing indicators): Train={X_train_proc.shape}, Test={X_test_proc.shape}")

    eng_cols = [
        "missing_demo_count", "drop_blk_rate", "completion_rate",
        "overage_rev_ratio", "mou_3m_vs_6m_ratio", "rev_3m_vs_6m_ratio",
        "custcare_per_call", "eqp_to_tenure_ratio", "rev_per_mou",
    ]
    corrs = feat_df[eng_cols].corrwith(feat_df["churn"]).sort_values()
    print("\nEngineered Feature Correlations with Churn:")
    print(corrs.round(4).to_string())

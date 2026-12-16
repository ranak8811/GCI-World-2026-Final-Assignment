"""Step 1: Exploratory Data Analysis (EDA) for Company A Telecom Dataset."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set clean visual style for executive-ready charts
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Final Assignment" / "telecom"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_and_merge() -> pd.DataFrame:
    """Load Client.csv and Record.csv and merge on Customer_ID."""
    client = pd.read_csv(DATA_DIR / "Client.csv")
    record = pd.read_csv(DATA_DIR / "Record.csv")

    print("=== 1. RAW TABLE SHAPES & KEYS ===")
    print(f"Client.csv: {client.shape[0]:,} rows x {client.shape[1]} cols")
    print(f"Record.csv: {record.shape[0]:,} rows x {record.shape[1]} cols")
    print(f"Client unique Customer_ID: {client['Customer_ID'].nunique():,}")
    print(f"Record unique Customer_ID: {record['Customer_ID'].nunique():,}")

    overlap_cols = sorted(set(client.columns).intersection(record.columns) - {"Customer_ID"})
    print(f"Overlapping non-key columns: {overlap_cols}")

    df = pd.merge(client, record, on="Customer_ID", how="inner")
    print(f"Merged (inner): {df.shape[0]:,} rows x {df.shape[1]} cols")
    print(f"Duplicate rows in merged: {df.duplicated().sum()}")
    return df


def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize missingness, data types, and key anomalies."""
    print("\n=== 2. DATA QUALITY & MISSINGNESS ===")
    miss = df.isna().sum()
    miss_pct = (miss / len(df) * 100).round(2)
    miss_df = pd.DataFrame({"missing_count": miss, "missing_pct": miss_pct})
    miss_df = miss_df[miss_df["missing_count"] > 0].sort_values("missing_pct", ascending=False)
    print(f"Columns with missing values: {len(miss_df)} / {df.shape[1]}")
    print(miss_df.head(25).to_string())

    print("\n=== 3. KEY ANOMALIES / SANITY CHECKS ===")
    checks = {
        "eqpdays < 0": (df["eqpdays"] < 0).sum() if "eqpdays" in df else 0,
        "rev_Mean < 0": (df["rev_Mean"] < 0).sum() if "rev_Mean" in df else 0,
        "rev_Mean == 0": (df["rev_Mean"] == 0).sum() if "rev_Mean" in df else 0,
        "mou_Mean == 0": (df["mou_Mean"] == 0).sum() if "mou_Mean" in df else 0,
        "months <= 0": (df["months"] <= 0).sum() if "months" in df else 0,
    }
    for k, v in checks.items():
        print(f"  {k}: {v:,} ({v / len(df) * 100:.2f}%)")

    return miss_df


def target_and_revenue_overview(df: pd.DataFrame) -> None:
    """Analyze churn rate, monthly revenue, and revenue at risk."""
    print("\n=== 4. TARGET (CHURN) & REVENUE OVERVIEW ===")
    churn_counts = df["churn"].value_counts(dropna=False).sort_index()
    churn_rate = df["churn"].mean() * 100
    print(f"Churn counts:\n{churn_counts.to_string()}")
    print(f"Overall churn rate: {churn_rate:.2f}%")

    rev_stats = df.groupby("churn")["rev_Mean"].agg(["count", "mean", "median", "sum"])
    print("\nMonthly Revenue (rev_Mean) by Churn:")
    print(rev_stats.to_string())

    total_monthly_rev = df["rev_Mean"].sum()
    churn_monthly_rev = df.loc[df["churn"] == 1, "rev_Mean"].sum()
    print(f"\nTotal Monthly Revenue (sample): ${total_monthly_rev:,.2f}")
    print(f"Monthly Revenue from Churners: ${churn_monthly_rev:,.2f} ({churn_monthly_rev / total_monthly_rev * 100:.2f}%)")
    print(f"Annualized Revenue at Risk (12x): ${churn_monthly_rev * 12:,.2f}")

    # Top 20% revenue concentration
    sorted_rev = df["rev_Mean"].dropna().sort_values(ascending=False)
    top20_n = int(len(sorted_rev) * 0.2)
    top20_share = sorted_rev.iloc[:top20_n].sum() / sorted_rev.sum() * 100
    print(f"Top 20% customers share of monthly revenue: {top20_share:.2f}%")


def segment_eda(df: pd.DataFrame) -> None:
    """Explore churn drivers across tenure, equipment age, usage trends, and service quality."""
    print("\n=== 5. SEGMENT & DRIVER ANALYSIS ===")

    # Tenure buckets
    df["tenure_bin"] = pd.cut(
        df["months"], bins=[0, 6, 12, 24, 36, 100], labels=["0-6m", "7-12m", "13-24m", "25-36m", "37m+"]
    )
    print("\nChurn by Tenure (months):")
    print(df.groupby("tenure_bin", observed=False)["churn"].agg(["count", "mean"]).to_string())

    # Equipment age buckets (filtering valid >= 0)
    valid_eqp = df[df["eqpdays"] >= 0].copy()
    valid_eqp["eqp_bin"] = pd.cut(
        valid_eqp["eqpdays"],
        bins=[-1, 180, 365, 545, 730, 5000],
        labels=["0-6m", "6-12m", "12-18m", "18-24m", "24m+"],
    )
    print("\nChurn by Equipment Age (eqpdays):")
    print(valid_eqp.groupby("eqp_bin", observed=False)["churn"].agg(["count", "mean"]).to_string())

    # Usage change buckets
    df["mou_change_bin"] = pd.cut(
        df["change_mou"],
        bins=[-1e9, -50, -10, 10, 50, 1e9],
        labels=["Drop >50", "Drop 10-50", "Stable (-10 to +10)", "Rise 10-50", "Rise >50"],
    )
    print("\nChurn by Usage Change (change_mou):")
    print(df.groupby("mou_change_bin", observed=False)["churn"].agg(["count", "mean"]).to_string())

    # Customer care calls
    df["custcare_bin"] = pd.cut(
        df["custcare_Mean"],
        bins=[-1, 0, 1, 3, 1000],
        labels=["0 calls", "0-1 calls", "1-3 calls", "3+ calls"],
    )
    print("\nChurn by Customer Care Calls (custcare_Mean):")
    print(df.groupby("custcare_bin", observed=False)["churn"].agg(["count", "mean"]).to_string())

    # Refurbished vs New
    print("\nChurn by Handset (refurb_new):")
    print(df.groupby("refurb_new", dropna=False)["churn"].agg(["count", "mean"]).to_string())

    # Account spending limit
    print("\nChurn by Account Spending Limit (asl_flag):")
    print(df.groupby("asl_flag", dropna=False)["churn"].agg(["count", "mean"]).to_string())

    # Numeric correlations with churn
    num_cols = df.select_dtypes(include=[np.number]).columns.drop(["Customer_ID", "churn"], errors="ignore")
    corrs = df[num_cols].corrwith(df["churn"]).dropna().sort_values()
    print("\nTop 10 Negative Correlations with Churn:")
    print(corrs.head(10).round(4).to_string())
    print("\nTop 10 Positive Correlations with Churn:")
    print(corrs.tail(10).iloc[::-1].round(4).to_string())


def generate_eda_charts(df: pd.DataFrame, miss_df: pd.DataFrame) -> None:
    """Create clean, publication-grade EDA charts."""
    # 1. Missing values (Top 15)
    fig, ax = plt.subplots(figsize=(8, 5))
    top_miss = miss_df.head(15).iloc[::-1]
    colors = ["#d9534f" if p > 20 else "#4a7c9b" for p in top_miss["missing_pct"]]
    ax.barh(top_miss.index, top_miss["missing_pct"], color=colors)
    ax.set_xlabel("Missing Percentage (%)")
    ax.set_title("Top 15 Columns by Missing Value Percentage", fontweight="bold", pad=12)
    for i, v in enumerate(top_miss["missing_pct"]):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, max(top_miss["missing_pct"]) * 1.15)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_missing_values.png")
    plt.close()

    # 2. Churn Overview & Revenue Distribution
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    churn_pct = df["churn"].value_counts(normalize=True).sort_index() * 100
    bars = axes[0].bar(["Retained (0)", "Churned (1)"], churn_pct.values, color=["#2b5c8f", "#d9534f"], width=0.55)
    axes[0].set_ylabel("Percentage of Customers (%)")
    axes[0].set_title(f"Customer Churn Distribution (n={len(df):,})", fontweight="bold")
    axes[0].set_ylim(0, 70)
    for bar, pct in zip(bars, churn_pct.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, pct + 1.5, f"{pct:.1f}%", ha="center", fontweight="bold")

    # Revenue clipped at 99th percentile for clean visualization
    cap = df["rev_Mean"].quantile(0.99)
    rev_clean = df[df["rev_Mean"].between(0, cap)]
    sns.histplot(data=rev_clean, x="rev_Mean", hue="churn", bins=40, stat="density", common_norm=False,
                 palette={0: "#2b5c8f", 1: "#d9534f"}, alpha=0.45, ax=axes[1])
    axes[1].set_title("Monthly Revenue Distribution (0–99th Pct)", fontweight="bold")
    axes[1].set_xlabel("Mean Monthly Revenue ($)")
    axes[1].legend(title="Churn", labels=["Churned (1)", "Retained (0)"])
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_churn_and_revenue.png")
    plt.close()

    # 3. Key Behavioral & Equipment Drivers of Churn (2x2 grid)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Panel A: Tenure
    t_grp = df.groupby("tenure_bin", observed=False)["churn"].mean() * 100
    axes[0, 0].bar(t_grp.index.astype(str), t_grp.values, color="#4a7c9b")
    axes[0, 0].set_title("Churn Rate by Customer Tenure (months)", fontweight="bold")
    axes[0, 0].set_ylabel("Churn Rate (%)")
    axes[0, 0].set_ylim(0, 65)
    for i, v in enumerate(t_grp.values):
        axes[0, 0].text(i, v + 1.2, f"{v:.1f}%", ha="center", fontsize=9)

    # Panel B: Equipment Age
    valid_eqp = df[df["eqpdays"] >= 0].copy()
    valid_eqp["eqp_bin"] = pd.cut(
        valid_eqp["eqpdays"],
        bins=[-1, 180, 365, 545, 730, 5000],
        labels=["0-6m", "6-12m", "12-18m", "18-24m", "24m+"],
    )
    e_grp = valid_eqp.groupby("eqp_bin", observed=False)["churn"].mean() * 100
    e_colors = ["#4a7c9b"] * 3 + ["#d9534f"] * 2
    axes[0, 1].bar(e_grp.index.astype(str), e_grp.values, color=e_colors)
    axes[0, 1].set_title("Churn Rate by Current Handset Age (eqpdays)", fontweight="bold")
    axes[0, 1].set_ylabel("Churn Rate (%)")
    axes[0, 1].set_ylim(0, 65)
    for i, v in enumerate(e_grp.values):
        axes[0, 1].text(i, v + 1.2, f"{v:.1f}%", ha="center", fontsize=9)

    # Panel C: Usage Change
    m_grp = df.groupby("mou_change_bin", observed=False)["churn"].mean() * 100
    m_colors = ["#d9534f", "#e67e22", "#4a7c9b", "#4a7c9b", "#4a7c9b"]
    axes[1, 0].bar(m_grp.index.astype(str), m_grp.values, color=m_colors)
    axes[1, 0].set_title("Churn Rate by Usage Change vs. 3-Month Avg", fontweight="bold")
    axes[1, 0].set_ylabel("Churn Rate (%)")
    axes[1, 0].tick_params(axis="x", rotation=15)
    axes[1, 0].set_ylim(0, 65)
    for i, v in enumerate(m_grp.values):
        axes[1, 0].text(i, v + 1.2, f"{v:.1f}%", ha="center", fontsize=9)

    # Panel D: Refurbished vs New & ASL Flag
    r_grp = df.groupby("refurb_new")["churn"].mean() * 100
    a_grp = df.groupby("asl_flag")["churn"].mean() * 100
    labels = [f"Handset: {k}" for k in r_grp.index] + [f"ASL Flag: {k}" for k in a_grp.index]
    vals = list(r_grp.values) + list(a_grp.values)
    axes[1, 1].bar(labels, vals, color=["#4a7c9b", "#d9534f", "#2b5c8f", "#4a7c9b"])
    axes[1, 1].set_title("Churn Rate by Handset Type & Spending Limit", fontweight="bold")
    axes[1, 1].set_ylabel("Churn Rate (%)")
    axes[1, 1].set_ylim(0, 65)
    for i, v in enumerate(vals):
        axes[1, 1].text(i, v + 1.2, f"{v:.1f}%", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_churn_drivers.png")
    plt.close()
    print(f"\nSaved 3 EDA figures to: {FIG_DIR}")


if __name__ == "__main__":
    merged_df = load_and_merge()
    missing_df = data_quality_report(merged_df)
    target_and_revenue_overview(merged_df)
    segment_eda(merged_df)
    generate_eda_charts(merged_df, missing_df)

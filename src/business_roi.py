"""Part 5: Quantified Business Proposal — Value-Weighted vs. Risk-Only vs. Random Targeting."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]

BASE_DIR = Path(__file__).resolve().parent.parent
RES_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"


def _evaluate_cohort(sub: pd.DataFrame, scale: float, offer_cost: float, horizon_months: int, winback_rates: list) -> dict:
    """Evaluate churners reached, LTV, break-even, and net impact across win-back rates."""
    n_full = int(round(len(sub) * scale))
    churn_rate = float(sub["y_true"].mean())
    true_churners_full = int(round(sub["y_true"].sum() * scale))
    # Use actual mean monthly revenue of true churners in the targeted cohort
    churners_sub = sub[sub["y_true"] == 1]
    avg_rev_churners = float(churners_sub["rev_Mean"].mean())
    ltv_per_saved = avg_rev_churners * horizon_months
    total_cost = n_full * offer_cost
    breakeven_wr = total_cost / (true_churners_full * ltv_per_saved)

    rows = []
    for wr in winback_rates:
        saved = true_churners_full * wr
        gross = saved * ltv_per_saved
        net = gross - total_cost
        roi = (net / total_cost) * 100
        rows.append({
            "winback_rate": wr,
            "saved_users_100k": int(round(saved)),
            "gross_rev_kept_usd": round(gross, 2),
            "campaign_cost_usd": round(total_cost, 2),
            "net_impact_usd": round(net, 2),
            "roi_pct": round(roi, 1),
        })

    return {
        "targeted_customers_100k": n_full,
        "cohort_churn_rate_pct": round(churn_rate * 100, 2),
        "true_churners_reached_100k": true_churners_full,
        "avg_monthly_rev_of_churners_usd": round(avg_rev_churners, 2),
        "ltv_per_saved_user_usd": round(ltv_per_saved, 2),
        "total_campaign_cost_usd": round(total_cost, 2),
        "breakeven_winback_rate_pct": round(breakeven_wr * 100, 2),
        "sensitivity": rows,
    }


def compute_business_roi():
    """Compare Random 20%, Risk-Only Top 20%, and Value-Weighted Top 20% targeting."""
    df = pd.read_csv(RES_DIR / "test_predictions.csv")
    df["rev_Mean"] = df["rev_Mean"].fillna(df["rev_Mean"].median()).clip(lower=0)
    df["expected_rev_at_risk"] = df["y_prob"] * df["rev_Mean"]

    scale_to_full = 100_000 / len(df)
    offer_cost = 20.0
    horizon_months = 6
    winback_rates = [0.10, 0.15, 0.20, 0.25, 0.30]

    # 1. Value-Weighted Top 20%: Top 20% by Expected Revenue at Risk = P(churn) * rev_Mean
    vw_thresh = df["expected_rev_at_risk"].quantile(0.80)
    vw_cohort = df[df["expected_rev_at_risk"] >= vw_thresh]

    # 2. Risk-Only Top 20%: Top 20% by P(churn)
    ro_thresh = df["y_prob"].quantile(0.80)
    ro_cohort = df[df["y_prob"] >= ro_thresh]

    # 3. Untargeted Random 20%
    rand_cohort = df.sample(frac=0.20, random_state=42)

    vw_res = _evaluate_cohort(vw_cohort, scale_to_full, offer_cost, horizon_months, winback_rates)
    ro_res = _evaluate_cohort(ro_cohort, scale_to_full, offer_cost, horizon_months, winback_rates)
    rand_res = _evaluate_cohort(rand_cohort, scale_to_full, offer_cost, horizon_months, winback_rates)

    # Base case (20% win-back)
    vw_20 = [r for r in vw_res["sensitivity"] if r["winback_rate"] == 0.20][0]
    ro_20 = [r for r in ro_res["sensitivity"] if r["winback_rate"] == 0.20][0]
    rand_20 = [r for r in rand_res["sensitivity"] if r["winback_rate"] == 0.20][0]

    summary = {
        "recommended_strategy": "Value-Weighted Targeting: Top 20% by Expected Revenue at Risk (P(churn) x rev_Mean)",
        "budget_and_parameters": {
            "full_base_size": 100_000,
            "targeted_pct": 20.0,
            "offer_cost_per_user_usd": offer_cost,
            "total_campaign_cost_usd": 400_000.0,
            "retention_horizon_months": horizon_months,
        },
        "value_weighted_top20": vw_res,
        "risk_only_top20": ro_res,
        "untargeted_random20": rand_res,
    }

    with open(RES_DIR / "business_roi_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("=== PART 5: VALUE-WEIGHTED vs. RISK-ONLY vs. RANDOM TARGETING (100k BASE, $400K BUDGET) ===")
    for label, res, base in [
        ("Untargeted Random 20%", rand_res, rand_20),
        ("Risk-Only Top 20% (P(churn))", ro_res, ro_20),
        ("Value-Weighted Top 20% (P*Rev)", vw_res, vw_20),
    ]:
        print(
            f"\n[{label}]"
            f"\n  Churn Rate: {res['cohort_churn_rate_pct']:.2f}% | True Churners Reached: {res['true_churners_reached_100k']:,}"
            f"\n  Avg Churner Monthly Rev: ${res['avg_monthly_rev_of_churners_usd']:.2f} | 6-mo LTV: ${res['ltv_per_saved_user_usd']:.2f}"
            f"\n  Break-Even Win-Back: {res['breakeven_winback_rate_pct']:.2f}%"
            f"\n  At 20% Win-Back -> Saved: {base['saved_users_100k']:,} | Gross: ${base['gross_rev_kept_usd']:,.0f} | "
            f"Net: +${base['net_impact_usd']:,.0f} | ROI: {base['roi_pct']:.1f}%"
        )

    print(f"\nValue-Weighted Lift vs. Risk-Only (at 20% win-back): +${vw_20['net_impact_usd'] - ro_20['net_impact_usd']:,.0f}")
    print(f"Value-Weighted Lift vs. Random 20% (at 20% win-back): +${vw_20['net_impact_usd'] - rand_20['net_impact_usd']:,.0f}")

    _plot_roi_comparison(vw_res, ro_res, rand_res)


def _plot_roi_comparison(vw_res: dict, ro_res: dict, rand_res: dict) -> None:
    """Plot 3-strategy net impact comparison and ROI curve with break-even."""
    vw_df = pd.DataFrame(vw_res["sensitivity"])
    ro_df = pd.DataFrame(ro_res["sensitivity"])
    ra_df = pd.DataFrame(rand_res["sensitivity"])

    labels = [f"{int(r * 100)}%" for r in vw_df["winback_rate"]]
    x = np.arange(len(labels))
    w = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    b1 = axes[0].bar(x - w, vw_df["net_impact_usd"] / 1e3, w, label="Value-Weighted (P × Rev)", color="#1f4e78")
    b2 = axes[0].bar(x, ro_df["net_impact_usd"] / 1e3, w, label="Risk-Only (P(churn))", color="#5b8db8")
    b3 = axes[0].bar(x + w, ra_df["net_impact_usd"] / 1e3, w, label="Untargeted (Random 20%)", color="#b8c7d4")
    axes[0].axhline(0, color="#333333", linewidth=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_xlabel("Win-Back Rate Assumption")
    axes[0].set_ylabel("Net Financial Impact ($ Thousands)")
    axes[0].set_title("Net Impact by Targeting Strategy ($400K Budget)", fontweight="bold")
    axes[0].legend(loc="upper left", fontsize=8.5)
    for b in b1:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 25, f"${h:,.0f}K", ha="center", fontsize=8, fontweight="bold")

    wr_pct = vw_df["winback_rate"] * 100
    be = vw_res["breakeven_winback_rate_pct"]
    axes[1].plot(wr_pct, vw_df["roi_pct"], marker="o", linewidth=2.5, color="#1f4e78", label="Value-Weighted ROI (%)")
    axes[1].plot(wr_pct, ro_df["roi_pct"], marker="s", linewidth=2.0, linestyle="--", color="#5b8db8", label="Risk-Only ROI (%)")
    axes[1].axhline(0, color="#d9534f", linestyle="--", linewidth=1.2, label=f"Value-Weighted Break-Even ({be:.1f}%)")
    axes[1].axvline(be, color="#d9534f", linestyle=":", linewidth=1.2)
    axes[1].set_xlabel("Win-Back Rate (%)")
    axes[1].set_ylabel("Return on Investment (%)")
    axes[1].set_title(f"Campaign ROI & Break-Even ({be:.1f}% Win-Back)", fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=8.5)
    for xv, yv in zip(wr_pct, vw_df["roi_pct"]):
        axes[1].text(xv, yv + 12, f"{yv:.0f}%", ha="center", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "business_roi_impact.png")
    plt.close()


if __name__ == "__main__":
    compute_business_roi()

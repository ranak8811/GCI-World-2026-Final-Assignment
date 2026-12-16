# Part 7: Google Slides (Google AI) — 15-Slide Guide & Exact Prompts

This guide gives you **step-by-step instructions**, **exact copy-paste prompts for Google Slides AI (Gemini)**, **exact slide text**, and **which chart from `figures/` to insert** on each slide.

> **Strict Assessment Rules Reminder:**
> - **Max 15 slides total** (this plan is **exact 15 slides**, including Title & References).
> - **File name & size:** Export from Google Slides as `Anwar8811.pdf` (**≤ 10 MB**).
> - **Explicit Model Reporting:** Slide 9 & 10 must explicitly write the **model name**, **evaluation metric**, and **score** in text (charts alone are not enough).
> - **Citations:** Keep `[1]`–`[5]` tags on slides matching Slide 15 and your Omnicampus **Reference URL** field.

---

## How to Build the Deck in Google Slides Using Google AI

1. Open [Google Slides](https://slides.google.com) → **Blank presentation** → rename it `Anwar8811`.
2. **Set Theme First:** Pick a clean consulting theme (white background, **Dark Navy `#1F4E78`** primary, **Coral Red `#D9534F`** accent for risk/churn, sans-serif font like Arial/Roboto).
3. **Use Gemini in Google Slides ("Help me create a slide" / Side Panel):**
   - For each slide below, click **Insert → Help me create a slide** (or open the Gemini side panel) and paste the **Google AI Prompt** for that slide.
   - Review the generated layout, ensure the **exact numbers** below are preserved, and insert the specified PNG from `figures/`.
4. **Export:** **File → Download → PDF Document (.pdf)** → rename to `Anwar8811.pdf` (verify ≤ 15 pages and ≤ 10 MB).

---

## Slide-by-Slide Content & Exact Google AI Prompts (15 Slides)

### Slide 1 — Title Slide
- **Visual:** Clean title layout (no chart).
- **Google AI Prompt:**
  > Create an executive consulting title slide. Title: "AI-Driven Customer Retention Proposal for Company A". Subtitle: "Turning Churn Prediction into +$1.13M Net Revenue Impact via Value-Weighted Targeting". Footer: "GCI World 2026 Final Assignment | Consulting PoC | Anwar8811". Use a clean dark navy and white corporate theme.

---

### Slide 2 — Executive Summary
- **Visual:** 3-card KPI summary layout (no chart).
- **Google AI Prompt:**
  > Create an executive summary slide with title "Executive Summary: +$1.13M Net Impact on a $400K Retention Budget". Include 3 highlight metric cards: (1) "$2.87M/mo at Risk" — 49.56% churn across 100k subscribers ($34.45M annualized); (2) "0.705 ROC-AUC / 81.6% Recall" — 3-Model Stack (LightGBM + XGBoost + CatBoost) identifies highest-risk quintile at 3.15x risk lift; (3) "+$1.13M Net Impact (283% ROI)" — Value-Weighted targeting of top 20% (P(churn) x Revenue) breaks even at just 5.22% win-back. Add a bottom takeaway: "Recommendation: Approve a 3-month A/B pilot targeting top 20% high-risk, high-ARPU subscribers with a $20 tailored retention offer."

---

### Slide 3 — Market Context: Why Retention Matters in Telecom
- **Visual:** 2-column layout (Market Growth vs. Retention Economics).
- **Google AI Prompt:**
  > Create a 2-column business context slide titled "Market Context: Retention is 15x Cheaper Than Acquisition in Saturated Telecom". Left column "Global Telecom Market": $2.1T market in 2025 growing at 7.1% CAGR to ~$2.2T in 2026 [1,2]; Wireless holds ~78-79% share, making subscriber retention critical in mature markets [1]. Right column "Retention Economics": Average annual telecom churn is ~21.5% [4]; Customer Acquisition Cost (~$300) is 14-17x higher than Retention Cost (~$18) [3]; Predictive churn analytics cuts churn by 12%-25% [5]. Include citation tags [1]-[5] at the bottom.

---

### Slide 4 — Problem Definition & ML Objective
- **Visual:** Structured 4-row table or 4-step horizontal flow.
- **Google AI Prompt:**
  > Create a structured problem definition slide titled "Problem Definition: Predicting 31-60 Day Churn to Target High-Value Subscribers". Show 4 clear blocks: (1) Business Objective: Protect Company A's $2.87M/month revenue at risk by proactively retaining at-risk, high-ARPU subscribers; (2) Business Decision: Rank subscribers by Expected Revenue at Risk (P(churn) x rev_Mean) and target the Top 20% with a $20 tailored offer; (3) ML Task & Target: Binary classification (churn in {0,1} within 31-60 days) across 100,000 customers; (4) Evaluation Metrics: ROC-AUC (risk ranking), PR-AUC, and Recall (missing a churner loses ~$58/month vs. $20 offer cost).

---

### Slide 5 — EDA (1/2): Data Quality & Revenue at Risk
- **Chart to Insert:** `figures/eda_churn_and_revenue.png` (and optionally mention missingness from `figures/eda_missing_values.png`).
- **Google AI Prompt:**
  > Create a slide with space on the right for a chart, titled "EDA: $2.87M Monthly Revenue at Risk Concentrated in Top Subscribers". Left bullet points: Merged Client.csv (50 cols) and Record.csv (51 cols) -> 100,000 rows x 100 cols with 0 duplicates; Overall churn rate is 49.56% (49,562 churned), putting $2.87M/month (~$34.45M/yr) at risk; Top 20% of subscribers generate 42.17% of total monthly revenue; Data quality checks found missing demographic fields (up to 49.4% in numbcars) and 133 invalid negative eqpdays rows cleaned before modeling.

---

### Slide 6 — EDA (2/2): Key Behavioral & Equipment Pain Points
- **Chart to Insert:** `figures/eda_churn_drivers.png`
- **Google AI Prompt:**
  > Create a slide with a large chart area on the right, titled "EDA Pain Points: Aging Handsets & Usage Drops Signal Churn". Left bullet points: (1) Aging Handsets (eqpdays): Churn rises from 41.8% (0-6m) to 57.9% (24m+); (2) Refurbished Devices: Churn at 53.4% vs. 48.9% for new handsets; (3) Usage Decline (change_mou): Subscribers with >50 min drop churn at 52.3% vs. 46.4% for rising usage; (4) Account Spending Limit (asl_flag): Customers without a limit churn at 51.0% vs. 40.9% with a limit.

---

### Slide 7 — Feature Engineering & Leak-Free Pipeline
- **Visual:** Clean 3-pillar diagram (Cleaning, Domain Features, Leak-Free Split).
- **Google AI Prompt:**
  > Create a non-technical methodology slide titled "Feature Engineering: Capturing Usage Momentum & Equipment Lifecycle". Show 3 columns: (1) Data Cleaning: Fixed negative eqpdays/revenue; preserved missingness patterns via missing_demo_count and missing indicators; (2) 24 Engineered Signals: Usage momentum (mou_curr_vs_3m_ratio, mou_3m_vs_life_ratio), handset lifecycle (months_since_upgrade, hnd_price_per_month), and bill shock/quality (overage_rev_ratio, voice_drop_rate); (3) Leak-Free Pipeline: Stratified 80/20 split (80k train / 20k test) performed before any imputation, scaling, or native categorical encoding.

---

### Slide 8 — Model Comparison & Evaluation
- **Chart to Insert:** `figures/model_comparison.png`
- **Google AI Prompt:**
  > Create a slide with a chart on the right, titled "Model Evaluation: 3-Model Stacking Ensemble Outperforms Baselines". Left summary: Evaluated 7 models via 5-fold Stratified CV and held-out Test set (n=20,000); Model Name: 3-Model Stack (LightGBM + XGBoost + CatBoost); Primary Metrics & Scores: Test ROC-AUC = 0.7049 (CV = 0.7066), PR-AUC = 0.6975, Recall = 65.0% at 0.50 threshold and 81.6% at 0.40 threshold (F1 = 0.685); Comparison: Beats Dummy Baseline (0.5000 ROC-AUC) and Logistic Regression (0.6452 ROC-AUC).

---

### Slide 9 — Risk Segmentation & Top Churn Drivers (SHAP)
- **Chart to Insert:** `figures/model_risk_and_drivers.png`
- **Google AI Prompt:**
  > Create a slide with a chart on the right, titled "Model Insights: Top Quintile Churns 3.15x More & Usage Drop Leads Drivers". Left bullet points: (1) Well-Calibrated Risk Tiers: Actual churn rises monotonically from 24.0% (Lowest Q1) to 75.6% (Highest Q5) — a 3.15x risk lift; (2) Top SHAP Churn Drivers: Sudden last-month usage drop (mou_curr_vs_3m_ratio, #1), customer tenure (months, #2), handset age (eqpdays, #3), 3-month vs. lifetime usage shift (#4), and credit class (crclscod, #5); (3) Actionable Link: Each driver maps directly to a tailored retention offer.

---

### Slide 10 — Business Proposal: Value-Weighted Retention Strategy
- **Visual:** 2-column action table (Driver Segment → Tailored $20 Offer).
- **Google AI Prompt:**
  > Create a business strategy slide titled "Business Proposal: Target Top 20% by Expected Revenue at Risk ($20 Offer)". Top banner: "Move from Risk-Only (P(churn)) to Value-Weighted Targeting (P(churn) x rev_Mean) on a $400K budget (20,000 subscribers)". Include a 3-row action table: (1) Aging Handset (eqpdays > 18m) -> $20 handset upgrade credit; (2) Usage Drop (mou_curr_vs_3m_ratio < 0.8) -> $20 loyalty plan optimization / bonus data credit; (3) Overage Shock (overage_rev_ratio high) -> Proactive right-sized plan migration + $20 bill credit.

---

### Slide 11 — Quantified Financial Impact & ROI Sensitivity
- **Chart to Insert:** `figures/business_roi_impact.png`
- **Google AI Prompt:**
  > Create a financial impact slide with a chart on the right, titled "Quantified Impact: +$1.13M Net Revenue & 283% ROI (5.2% Break-Even)". Left comparison table (100k base, $400K budget, 20% win-back, 6-month LTV): Untargeted Random 20% -> +$291K net (73% ROI, 11.6% break-even); Risk-Only Top 20% -> +$611K net (153% ROI, 7.9% break-even); Value-Weighted Top 20% (Recommended) -> $1.53M gross kept, +$1.13M net impact (283% ROI, 5.2% break-even) — +$522K more profit than Risk-Only.

---

### Slide 12 — Risk Management & Mitigation
- **Visual:** Clean 4-row Risk / Impact / Mitigation table.
- **Google AI Prompt:**
  > Create a risk management slide titled "Risks & Mitigations: Protecting Campaign Margin & Model Accuracy". Include a 3-column table (Risk | Why It Matters | Mitigation): (1) Paying offers to customers who would stay -> Wastes $20/user incentive -> Run 90/10 A/B pilot first and verify lift above 5.22% break-even; (2) Behavioral & seasonal drift -> Usage patterns shift over time -> Retrain 3-Model Stack quarterly on fresh data; (3) Missing demographic fields (up to 49%) -> Can bias segment scores -> Use native missingness indicators and behavioral features; (4) Offer cannibalization -> Margin compression -> Cap offers to 1 per 6 months and match offer to SHAP driver.

---

### Slide 13 — Implementation Roadmap & 3-Month A/B Pilot
- **Visual:** 4-phase horizontal timeline.
- **Google AI Prompt:**
  > Create a 4-phase implementation roadmap slide titled "Next Steps: 3-Month A/B Pilot Before Full-Scale Rollout". Phase 1 (Month 1 - Scoring & Split): Data team scores active base with 3-Model Stack; rank by P(churn) x rev_Mean; split Top 20% into 90% Treatment / 10% Control. Phase 2 (Months 2-3 - Execution): CRM team delivers driver-matched $20 offers; track 31-60 day churn and ARPU. Phase 3 (Month 4 - Gate Decision): Scale to full base only if win-back rate exceeds 5.22% break-even. Phase 4 (Ongoing - MLOps): Automated monthly scoring, KPI dashboard, and quarterly retraining.

---

### Slide 14 — Summary of Consulting Value
- **Visual:** Clean 3-point closing summary.
- **Google AI Prompt:**
  > Create a crisp closing slide titled "Conclusion: Data-Driven Retention Turns Churn Risk into $1.13M Net Value". Include 3 executive takeaways: (1) Clear Diagnosis: $2.87M/month is at risk, driven by usage drops and aging handsets; (2) Proven Prediction: 3-Model Stack achieves 0.7049 ROC-AUC (81.6% recall at t=0.40) and 3.15x top-quintile lift; (3) High-ROI Action: Value-Weighted targeting delivers +$1.13M net impact (283% ROI) with a low 5.22% break-even — ready for immediate A/B pilot.

---

### Slide 15 — References
- **Visual:** Clean numbered reference list.
- **Google AI Prompt:**
  > Create a clean References slide titled "References". List these 5 numbered citations cleanly:
  > [1] Grand View Research — Global Telecom Services Market Size & Share Report: https://www.grandviewresearch.com/industry-analysis/global-telecom-services-market
  > [2] Fortune Business Insights — Telecom Services Market Size, Share & Growth: https://www.fortunebusinessinsights.com/telecom-services-market-116377
  > [3] Artisan Growth Strategies — Customer Acquisition Cost vs. Retention Cost Benchmarks: https://www.artisangrowthstrategies.com/blog/customer-acquisition-cost-vs-retention-cost-analysis-benchmarks
  > [4] Focus Digital — Average Churn Rate by Industry: https://focus-digital.co/average-churn-rate-by-industry/
  > [5] Wipro — Revenue Enhancement and Churn Prevention for Telecom Service Providers: https://www.wipro.com/communications/articles/revenue-enhancement-and-churn-prevention-for-telecom-service-pro/
  > Note at bottom: Include your Generative AI chat history URL in the Omnicampus submission References field if AI tools were used for slide drafting.

---

## Final Omnicampus Submission Checklist
- [ ] **Slides PDF:** Named `Anwar8811.pdf`, **≤ 15 slides**, **≤ 10 MB**.
- [ ] **Notebook:** Named `Anwar8811.ipynb` (already generated and executed cleanly!).
- [ ] **References Field on Omnicampus:** Paste the 5 URLs above (one per row) + your Generative AI chat URL.
- [ ] **Explicit Model Metrics Check:** Verify Slide 8 explicitly shows `3-Model Stack (LightGBM + XGBoost + CatBoost)`, `ROC-AUC = 0.7049`, `PR-AUC = 0.6975`, and `Recall = 65.0% (t=0.50) / 81.6% (t=0.40)`.

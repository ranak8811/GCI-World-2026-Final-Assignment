# Part 2: Market Analysis & Problem Definition

## 1. External Market Context (with Citations)
1. **Market Size & Growth:**
   - The global telecom services market was valued at **~$2.1 trillion in 2025** (projected **~$2.12T–$2.2T in 2026**), growing at a **~7.1% CAGR** toward $3.58T–$3.68T by the early-to-mid 2030s.
   - **Wireless services** dominate (~78–79% share), and mobile data services lead service revenue (>34%) due to 5G rollouts and streaming/OTT demand [1, 2].
2. **Churn Pressure in a Saturated Market:**
   - Telecom experiences an average annual churn rate of **~21.5%** (~78.5% retention), making it one of the highest-churn industries [4].
3. **Economics of Retention vs. Acquisition (CAC vs. CRC):**
   - Average telecom **Customer Acquisition Cost (CAC)** is **~$300/user** vs. **Customer Retention Cost (CRC)** of **~$18/user** — a **14:1 to 17:1 cost ratio** [3].
   - In mature wireless markets, retaining existing subscribers is far more capital-efficient than replacing them.
4. **Role of Predictive Analytics & AI:**
   - Deploying predictive churn models to detect early behavioral signals can reduce churn by **12%–25%** and avoid wasting retention budgets on customers who would stay anyway [5].

---

## 2. Company A Specific Pain Points (from Part 1 EDA)
- **Revenue at Risk:** Across 100,000 subscribers, **49,562 (49.56%)** churned within 31–60 days, representing **$2,870,795.53/month (~$34.45M/year)** in revenue at risk.
- **High-Value Concentration:** The **top 20% of subscribers generate 42.17%** of monthly revenue, meaning losing high-ARPU users has an outsized financial impact.
- **Actionable Risk Signals:**
  - **Aging Handsets (`eqpdays`):** Churn climbs from **41.8%** (0–6 months) to **57.9%** (24+ months).
  - **Refurbished Devices (`refurb_new = R`):** Higher churn (**53.4%**) than new devices (**48.9%**).
  - **Usage Decline (`change_mou`):** Subscribers with >50 min usage drop churn at **52.3%** vs. **46.4%** for rising usage.
  - **Account Spending Limit (`asl_flag`):** Customers without a spending limit (`N`) churn at **51.0%** vs. **40.9%** (`Y`).

---

## 3. Problem Definition
- **Business Objective:** Protect Company A's recurring monthly revenue by identifying at-risk subscribers 31–60 days before churn and intervening with targeted, cost-effective retention offers (e.g., handset upgrade credits or plan optimization).
- **Business Decision:** Rank customers by predicted churn probability and target high-risk (especially high-revenue) subscribers rather than offering blanket discounts.
- **ML Task:** **Binary Classification** (`churn` ∈ {0, 1}, one row per `Customer_ID`, `n = 100,000`).
- **Evaluation Metrics:**
  - **Primary Ranking Metric:** **ROC-AUC** (evaluates how well the model separates high-risk vs. low-risk deciles).
  - **Business-Aligned Metric:** **Recall & Precision-Recall AUC (PR-AUC)** alongside **F1-Score**, because a missed churner costs Company A **$58.21/month** in average lost revenue (`rev_Mean` of churners), whereas a targeted retention offer costs significantly less.

---

## 4. Verified References (for Slides & Omnicampus)
1. Grand View Research — *Global Telecom Services Market Size & Share Report*: https://www.grandviewresearch.com/industry-analysis/global-telecom-services-market
2. Fortune Business Insights — *Telecom Services Market Size, Share & Growth*: https://www.fortunebusinessinsights.com/telecom-services-market-116377
3. Artisan Growth Strategies — *Customer Acquisition Cost vs. Retention Cost Analysis & Benchmarks*: https://www.artisangrowthstrategies.com/blog/customer-acquisition-cost-vs-retention-cost-analysis-benchmarks
4. Focus Digital — *Average Churn Rate by Industry*: https://focus-digital.co/average-churn-rate-by-industry/
5. Wipro — *Revenue Enhancement and Churn Prevention for Telecom Service Providers*: https://www.wipro.com/communications/articles/revenue-enhancement-and-churn-prevention-for-telecom-service-pro/

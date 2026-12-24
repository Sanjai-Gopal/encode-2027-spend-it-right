# Spend It Right — AI-Native Creator Campaign Co-Pilot

Built for **EnCode 2027 (UDGAM'27, IIT Guwahati) × Live2.ai**.

Spend It Right replaces creator search forms and spreadsheets with an AI-native co-pilot. A brand manager states a campaign goal and budget in plain English (e.g., *"We are launching a sunscreen for college students and we have ₹10 lakh."*), and three specialist agents collaborate to produce one transparent, adaptable spending plan.

---

## System Architecture

1. **Trend Scout (`src/agents/trend_scout.py`)**: Forecasts topic momentum over the coming weeks using weighted log-view slopes and quarter-over-quarter post velocity strictly prior to the simulated cutoff date (`2025-07-01`).
2. **Influencer Intel (`src/agents/influencer_intel.py`)**: Uses a trained **Residual `HistGradientBoostingRegressor`** + **Conformalized Quantile Regression (CQR)** (`models/influencer_intel.joblib`) to predict each creator's next-post views and an 80% confidence interval (`low_80_views`–`high_80_views`).
3. **Campaign Auditor (`src/agents/campaign_auditor.py`)**: Audits creator engagement authenticity (like-to-view ratios, comment-to-like balance, view volatility, AI-generated/ad density) and brand-fit alignment.
4. **Co-Pilot Planner (`src/agents/planner.py`)**: Resolves inter-agent disagreements explicitly (down-weighting and capping risky creators), allocates budget via greedy marginal-ROI knapsack (1–2 posts/creator), and handles natural-language pushback (*"Cut the budget to ₹6,00,000"*, *"Why not CR-XXXX?"*, *"Prioritize engagement"*).

---

## Dataset & Anonymization

- **Source:** [`Shofo/shofo-tiktok-general-small`](https://huggingface.co/datasets/Shofo/shofo-tiktok-general-small) on Hugging Face (57,960 real public TikTok posts with timestamps and engagement metrics).
- **Privacy:** All creator handles are deterministically anonymized (`CR-XXXXXXXX`) in processed data, UI, and reports.
- **Temporal Split (`2025-07-01` as "today"):**
  - Training: 9,901 posts strictly before `2025-07-01` (8,401 train + 1,500 CQR calibration).
  - Test: 1,091 posts strictly on/after `2025-07-01` across 245 creators.
- **Simulated Figures:** Creator sponsorship rates in INR are simulated sub-linearly from historical median views and explicitly labeled as simulated in the UI and report.

---

## Steps to Reproduce

```bash
# 1. Create virtual environment and install dependencies
uv venv .venv
.venv\Scripts\activate
uv pip install -r requirements.txt

# 2. Download raw dataset (if not present)
# Saved to data/raw/shofo_tiktok.parquet from Hugging Face

# 3. Prepare strictly causal features & anonymized creator summaries
python scripts/01_prepare_data.py

# 4. Train Influencer Intel models & run the 4 required evaluation checks
python scripts/02_train_and_eval.py

# 5. Generate the 5-page PDF report
python scripts/03_generate_report.py

# 6. Launch the live web co-pilot
uvicorn src.api.main:app --host 127.0.0.1 --port 8010
```

Open `http://127.0.0.1:8010` in your browser.

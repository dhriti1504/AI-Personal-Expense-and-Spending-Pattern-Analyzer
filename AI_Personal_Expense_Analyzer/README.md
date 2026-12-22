# AI Personal Expense & Spending Pattern Analyzer

A college-level Python, Data Analytics, Machine Learning, and Streamlit web application for analyzing personal income, expenses, budgets, and unusual spending patterns.

> **Current Status:** All 4 Steps Completed (Dataset → Preprocessing & EDA → Isolation Forest ML → Streamlit Web App)  
> **Note:** Uses 100% synthetic data only. No real banking credentials or paid external AI APIs are used.

---

## Project Structure

```text
AI_Personal_Expense_Analyzer/
│
├── dataset/
│   ├── expense_dataset.csv             # Step 1 raw synthetic dataset (untouched)
│   ├── dataset_info.txt                # Step 1 metadata & validation report
│   └── processed_expense_dataset.csv   # Step 2 cleaned dataset + engineered features
│
├── data/
│   └── expense_analyzer.db             # Auto-created SQLite DB (manual txns & budgets)
│
├── models/
│   ├── isolation_forest_model.pkl      # Step 3 trained Isolation Forest model
│   └── feature_encoder.pkl             # Step 3 fitted preprocessing & encoder pipeline
│
├── output/
│   ├── eda_report.txt                  # Step 2 EDA report
│   ├── eda_charts/                     # Step 2 EDA charts (6 PNGs)
│   ├── anomaly_detection_results.csv   # Step 3 anomaly predictions & scores
│   ├── anomaly_detection_report.txt    # Step 3 ML report & limitations
│   └── anomaly_detection_chart.png     # Step 3 anomaly summary chart
│
├── generate_dataset.py                 # Step 1: Dataset generator & validator
├── preprocess.py                       # Step 2: Preprocessing & feature engineering
├── eda_analysis.py                     # Step 2: EDA stats, charts & text report
├── ml_model.py                         # Step 3: Isolation Forest ML training script
│
├── app.py                              # Step 4: Main Streamlit entry point
├── database.py                         # Step 4: SQLite DB & shared data helpers
├── dashboard.py                        # Step 4: Overview dashboard page
├── expense_manager.py                  # Step 4: Add/Edit/Delete manual transactions
├── dataset_explorer.py                 # Step 4: Raw/processed/uploaded CSV explorer
├── spending_analytics.py               # Step 4: Filtered deep-dive analytics
├── anomaly_detection.py                # Step 4: Saved Isolation Forest UI + live scorer
├── budget_manager.py                   # Step 4: SQLite category-wise monthly budgets
├── ai_insights.py                      # Step 4: Rule-based data-driven insights
├── report_generator.py                 # Step 4: CSV & multi-page PDF report exports
│
├── requirements.txt                    # All Python dependencies
└── README.md                           # Complete guide
```

---

## Setup in Visual Studio Code (VS Code)

### 1. Open the project folder
1. Open **VS Code**.
2. Click **File → Open Folder...** and select `AI_Personal_Expense_Analyzer`.

### 2. Open the integrated terminal
Press `` Ctrl + ` `` (or **Terminal → New Terminal**).

### 3. (Recommended) Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install all required dependencies
```bash
pip install -r requirements.txt
```

---

## Step-by-Step Execution Commands

*(Steps 1–3 outputs are already generated in this folder. Re-run only if needed.)*

```bash
python generate_dataset.py    # Step 1: Generate & validate synthetic dataset
python preprocess.py          # Step 2A: Preprocess & engineer features
python eda_analysis.py        # Step 2B: EDA report & 6 visualizations
python ml_model.py            # Step 3: Train & save Isolation Forest model
```

### Launch the Streamlit Web Application (Step 4)
```bash
streamlit run app.py
```

The app will open automatically in your browser at:

```text
http://localhost:8501
```

Press `Ctrl + C` in the VS Code terminal to stop the server.

---

## Application Pages

1. **Dashboard:** 6 live INR KPI cards + 5 interactive Plotly charts + recent transactions.
2. **Expense Management:** Add, edit, and delete manual Income/Expense transactions in SQLite (`data/expense_analyzer.db`) without modifying original CSV files.
3. **Dataset Explorer:** Inspect original CSV, processed CSV, or upload and validate your own CSV (with option to use it across all pages).
4. **Spending Analytics:** Interactive filters by month, category, and transaction type with category, monthly, payment-method, weekday, and histogram charts.
5. **ML Anomaly Detection:** Reuses the saved Step 3 Isolation Forest model & encoder (read-only), displays flagged unusual transactions with human-review explanation, lets you test a single hypothetical expense, and exports results to CSV.
6. **Budget Management:** Set, edit, and delete category-wise monthly budgets in SQLite with progress bars and overrun alerts.
7. **AI Insights:** Transparent, data-driven observations and actionable tips computed from real transactions, budgets, and ML anomaly outputs.
8. **Reports & Exports:** Download complete expense CSV, monthly expense CSV, anomaly detection CSV, and a 2-page PDF monthly summary report with charts.

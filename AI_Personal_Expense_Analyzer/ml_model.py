"""
AI Personal Expense & Spending Pattern Analyzer
Step 3: Machine Learning Model Development (Isolation Forest Anomaly Detection)

Loads dataset/processed_expense_dataset.csv, selects ONLY Expense transactions
(Income transactions are excluded), applies log transformation and encoding,
trains a reproducible Scikit-learn Isolation Forest model to identify unusual
spending records, evaluates results honestly (no fabricated supervised metrics),
saves outputs under output/, and persists model artifacts under models/ via joblib.

Usage:
    python ml_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for clean chart saving in VS Code/CLI
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Configuration (relative paths, reproducible parameters)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
INPUT_DATA_PATH = Path("dataset") / "processed_expense_dataset.csv"
MODELS_DIR = Path("models")
MODEL_PATH = MODELS_DIR / "isolation_forest_model.pkl"
ENCODER_PATH = MODELS_DIR / "feature_encoder.pkl"

OUTPUT_DIR = Path("output")
RESULTS_CSV_PATH = OUTPUT_DIR / "anomaly_detection_results.csv"
REPORT_PATH = OUTPUT_DIR / "anomaly_detection_report.txt"
CHART_PATH = OUTPUT_DIR / "anomaly_detection_chart.png"

REQUIRED_COLUMNS = [
    "Transaction_ID",
    "Date",
    "Description",
    "Category",
    "Amount",
    "Payment_Method",
    "Transaction_Type",
    "Month",
    "Day",
    "Day_of_Week",
    "Is_Weekend",
]

NUMERIC_LOG_FEATURES = ["Amount"]
NUMERIC_CALENDAR_FEATURES = ["Month", "Day", "Is_Weekend"]
CATEGORICAL_FEATURES = ["Day_of_Week", "Category", "Payment_Method"]
MODEL_FEATURES = NUMERIC_LOG_FEATURES + NUMERIC_CALENDAR_FEATURES + CATEGORICAL_FEATURES

MIN_TRAINING_RECORDS = 20
RANDOM_STATE = 42
N_ESTIMATORS = 200
CONTAMINATION = 0.03  # Flags ~3% of expense transactions as unusual for human review
MAX_SAMPLES = "auto"

OUTPUT_CSV_COLUMNS = [
    "Transaction_ID",
    "Date",
    "Description",
    "Category",
    "Amount",
    "Payment_Method",
    "Anomaly_Prediction",
    "Anomaly_Score",
    "Transaction_Status",
]


def configure_console_encoding() -> None:
    """Safely configure stdout/stderr to UTF-8 on Windows terminals."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def configure_plot_style() -> None:
    """Apply clean Matplotlib & Seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def inr_formatter(x: float, _pos: float) -> str:
    """Compact INR formatting for chart axes."""
    if abs(x) >= 100000:
        return f"INR {x / 100000:.1f}L"
    if abs(x) >= 1000:
        return f"INR {x / 1000:.0f}k"
    return f"INR {x:.0f}"


def load_and_validate_expenses(input_path: Path) -> tuple[pd.DataFrame, int]:
    """Load processed dataset, validate schema/values, and filter to Expense rows."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input dataset not found at '{INPUT_DATA_PATH.as_posix()}'. "
            "Please run 'python preprocess.py' first."
        )

    df = pd.read_csv(input_path, encoding="utf-8")
    if df.empty:
        raise ValueError("Input dataset is empty.")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Input dataset is missing required columns: {missing_cols}. "
            "Please re-run 'python preprocess.py'."
        )

    # Strictly filter to Expense transactions (exclude Income)
    expense_df = df[df["Transaction_Type"].astype(str).str.strip() == "Expense"].copy()
    excluded_income_count = int(len(df) - len(expense_df))

    if expense_df.empty:
        raise ValueError("No Expense transactions found in the dataset.")

    # Check missing values across required columns
    missing_values = expense_df[REQUIRED_COLUMNS].isna().sum()
    if int(missing_values.sum()) > 0:
        missing_detail = missing_values[missing_values > 0].to_dict()
        raise ValueError(
            f"Missing values detected in expense records: {missing_detail}. "
            "Please re-run 'python preprocess.py' to clean the dataset."
        )

    # Validate dates
    expense_df["Date"] = pd.to_datetime(expense_df["Date"], errors="coerce")
    if int(expense_df["Date"].isna().sum()) > 0:
        raise ValueError("Invalid date values found in expense records.")

    # Validate numeric features
    for num_col in NUMERIC_LOG_FEATURES + NUMERIC_CALENDAR_FEATURES:
        expense_df[num_col] = pd.to_numeric(expense_df[num_col], errors="coerce")
        if int(expense_df[num_col].isna().sum()) > 0 or not np.isfinite(expense_df[num_col]).all():
            raise ValueError(f"Invalid or non-finite numeric values found in column '{num_col}'.")

    # Amount must be strictly positive for log1p transformation and expense validity
    if (expense_df["Amount"] <= 0).any():
        bad_count = int((expense_df["Amount"] <= 0).sum())
        raise ValueError(f"Found {bad_count} non-positive Amount value(s) in Expense records.")

    # Validate categorical strings are non-empty
    for cat_col in CATEGORICAL_FEATURES:
        expense_df[cat_col] = expense_df[cat_col].astype(str).str.strip()
        if (expense_df[cat_col] == "").any():
            raise ValueError(f"Found empty string values in categorical column '{cat_col}'.")

    if len(expense_df) < MIN_TRAINING_RECORDS:
        raise ValueError(
            f"Insufficient training records ({len(expense_df)} found; "
            f"at least {MIN_TRAINING_RECORDS} Expense records are required)."
        )

    expense_df = expense_df.sort_values(by=["Date", "Transaction_ID"], kind="mergesort").reset_index(drop=True)
    return expense_df, excluded_income_count


def build_feature_encoder() -> ColumnTransformer:
    """Build preprocessing pipeline for Isolation Forest features.

    Design note (verified empirically on this dataset):
    - StandardScaler is used directly on Amount rather than log1p because log
      transformation symmetrically expands the low tail and causes routine INR 30-80
      parking/bus fares to look anomalous while compressing large INR 30k-83k spikes.
    - OrdinalEncoder (instead of sparse OneHotEncoder) keeps the feature space
      compact (7 columns total) so Isolation Forest splits do not become dominated
      by rare one-hot payment indicators (e.g., Net Banking).
    """
    encoder = ColumnTransformer(
        transformers=[
            ("amount", StandardScaler(), NUMERIC_LOG_FEATURES),
            ("calendar", StandardScaler(), NUMERIC_CALENDAR_FEATURES),
            (
                "categorical",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )
    return encoder


def train_isolation_forest(
    expense_df: pd.DataFrame,
) -> tuple[IsolationForest, ColumnTransformer, pd.DataFrame, Dict[str, object]]:
    """Fit encoder and Isolation Forest strictly on Expense feature matrix."""
    X = expense_df[MODEL_FEATURES].copy()

    # Fit encoder strictly on the training feature set (no target/ID/date leakage)
    encoder = build_feature_encoder()
    X_encoded = encoder.fit_transform(X)

    # Train reproducible Isolation Forest model
    model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination=CONTAMINATION,
        max_samples=MAX_SAMPLES,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_encoded)

    # Predict anomaly labels (-1 = Unusual Transaction, 1 = Normal Transaction)
    predictions = model.predict(X_encoded)
    # decision_function: negative values indicate anomalies; higher positive = more normal
    scores = model.decision_function(X_encoded)

    results_df = expense_df[
        ["Transaction_ID", "Date", "Description", "Category", "Amount", "Payment_Method"]
    ].copy()
    results_df["Anomaly_Prediction"] = predictions.astype(int)
    results_df["Anomaly_Score"] = np.round(scores, 6)
    results_df["Transaction_Status"] = np.where(
        results_df["Anomaly_Prediction"] == -1,
        "Unusual Transaction",
        "Normal Transaction",
    )

    # Summary metadata & score statistics
    unusual_df = results_df[results_df["Anomaly_Prediction"] == -1].sort_values(
        by=["Anomaly_Score", "Amount"], ascending=[True, False]
    )
    normal_df = results_df[results_df["Anomaly_Prediction"] == 1]

    meta: Dict[str, object] = {
        "n_training_records": int(len(expense_df)),
        "n_encoded_features": int(X_encoded.shape[1]),
        "n_normal": int(len(normal_df)),
        "n_unusual": int(len(unusual_df)),
        "unusual_pct": float(len(unusual_df) / len(results_df) * 100),
        "normal_pct": float(len(normal_df) / len(results_df) * 100),
        "unusual_total_amount": float(unusual_df["Amount"].sum()),
        "normal_total_amount": float(normal_df["Amount"].sum()),
        "unusual_df": unusual_df,
        "normal_df": normal_df,
        "score_stats_all": results_df["Anomaly_Score"].describe().to_dict(),
        "score_stats_normal": normal_df["Anomaly_Score"].describe().to_dict(),
        "score_stats_unusual": unusual_df["Anomaly_Score"].describe().to_dict(),
        "unusual_by_category": unusual_df["Category"].value_counts().to_dict(),
    }
    return model, encoder, results_df, meta


def save_anomaly_chart(results_df: pd.DataFrame, meta: Dict[str, object], chart_path: Path) -> None:
    """Create a 3-panel visualization distinguishing Normal vs. Unusual expenses."""
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    normal_df = results_df[results_df["Anomaly_Prediction"] == 1]
    unusual_df = results_df[results_df["Anomaly_Prediction"] == -1]

    fig = plt.figure(figsize=(14, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.25)

    # Panel 1 (Top, full width): Expense Amounts Over Time (Normal vs Unusual)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.scatter(
        normal_df["Date"],
        normal_df["Amount"],
        color="#2a9d8f",
        alpha=0.52,
        s=26,
        edgecolors="none",
        label=f"Normal Transaction ({len(normal_df)})",
    )
    ax1.scatter(
        unusual_df["Date"],
        unusual_df["Amount"],
        color="#e63946",
        alpha=0.92,
        s=68,
        marker="D",
        edgecolors="#222222",
        linewidths=0.6,
        zorder=5,
        label=f"Unusual Transaction ({len(unusual_df)}) - Requires Review",
    )
    ax1.set_title("Expense Transactions Over Time: Normal vs. Unusual (Isolation Forest)", pad=10)
    ax1.set_xlabel("Transaction Date")
    ax1.set_ylabel("Expense Amount (INR)")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(inr_formatter))
    ax1.set_ylim(0, results_df["Amount"].max() * 1.22)
    ax1.legend(loc="upper center", ncol=2, frameon=True)

    # Annotate top 3 largest unusual expenses cleanly
    top_anomalies = unusual_df.nlargest(3, "Amount")
    for _, row in top_anomalies.iterrows():
        ax1.annotate(
            f"{row['Transaction_ID']} (INR {row['Amount']:,.0f})",
            xy=(row["Date"], row["Amount"]),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#8b1e1e",
            fontweight="bold",
        )

    # Panel 2 (Bottom left): Anomaly Score Distribution
    ax2 = fig.add_subplot(gs[1, 0])
    sns.histplot(
        normal_df["Anomaly_Score"],
        bins=28,
        color="#2a9d8f",
        alpha=0.72,
        edgecolor="white",
        ax=ax2,
        label="Normal (Prediction = 1)",
    )
    sns.histplot(
        unusual_df["Anomaly_Score"],
        bins=12,
        color="#e63946",
        alpha=0.88,
        edgecolor="white",
        ax=ax2,
        label="Unusual (Prediction = -1)",
    )
    ax2.axvline(0.0, color="#1d3557", linestyle="--", linewidth=1.6, label="Decision Boundary (0.0)")
    ax2.set_title("Isolation Forest Anomaly Score Distribution", pad=10)
    ax2.set_xlabel("Anomaly Score (Lower = More Unusual)")
    ax2.set_ylabel("Transaction Count")
    ax2.legend(loc="upper left", frameon=True)

    # Panel 3 (Bottom right): Unusual Transactions by Category
    ax3 = fig.add_subplot(gs[1, 1])
    cat_counts: Dict[str, int] = meta["unusual_by_category"]  # type: ignore[assignment]
    if cat_counts:
        cat_series = pd.Series(cat_counts).sort_values(ascending=True)
        bars = ax3.barh(cat_series.index, cat_series.values, color="#e76f51", edgecolor="#222222", linewidth=0.5)
        for bar, val in zip(bars, cat_series.values):
            ax3.text(
                val + max(cat_series.values) * 0.03,
                bar.get_y() + bar.get_height() / 2,
                f"{int(val)}",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="#222222",
            )
        ax3.set_xlim(0, max(cat_series.values) * 1.2)
    else:
        ax3.text(0.5, 0.5, "No unusual transactions detected", ha="center", va="center")
    ax3.set_title("Unusual Transactions by Category", pad=10)
    ax3.set_xlabel("Number of Flagged Transactions")
    ax3.set_ylabel("Category")

    fig.suptitle(
        "AI Personal Expense Analyzer — Isolation Forest Anomaly Detection Summary",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(chart_path, bbox_inches="tight")
    plt.close(fig)


def build_report(meta: Dict[str, object], excluded_income_count: int) -> str:
    """Create a detailed, honest anomaly detection report."""
    unusual_df: pd.DataFrame = meta["unusual_df"]  # type: ignore[assignment]
    score_all: Dict[str, float] = meta["score_stats_all"]  # type: ignore[assignment]
    score_norm: Dict[str, float] = meta["score_stats_normal"]  # type: ignore[assignment]
    score_unusual: Dict[str, float] = meta["score_stats_unusual"]  # type: ignore[assignment]
    unusual_by_cat: Dict[str, int] = meta["unusual_by_category"]  # type: ignore[assignment]

    lines: List[str] = [
        "=" * 84,
        "AI PERSONAL EXPENSE & SPENDING PATTERN ANALYZER",
        "ISOLATION FOREST ANOMALY DETECTION REPORT - STEP 3",
        "=" * 84,
        "",
        "1. MODEL CONFIGURATION",
        "-" * 84,
        "Algorithm              : Scikit-learn Isolation Forest (Unsupervised)",
        f"Input Dataset          : {INPUT_DATA_PATH.as_posix()}",
        f"Expense Rows Analysed  : {meta['n_training_records']:,}",
        f"Income Rows Excluded   : {excluded_income_count:,} (excluded from anomaly detection)",
        f"Raw Features Used      : {', '.join(MODEL_FEATURES)}",
        "Preprocessing          : StandardScaler on Amount, Month, Day, Is_Weekend;",
        "                         OrdinalEncoder(handle_unknown='use_encoded_value',",
        "                         unknown_value=-1) on Day_of_Week, Category, Payment_Method",
        "                         (log1p was evaluated and omitted because it amplified",
        "                         routine low-value fares like INR 30 parking fees)",
        f"Encoded Feature Count  : {meta['n_encoded_features']}",
        f"n_estimators           : {N_ESTIMATORS}",
        f"contamination          : {CONTAMINATION} ({CONTAMINATION * 100:.1f}% expected unusual rate)",
        f"max_samples            : {MAX_SAMPLES}",
        f"random_state           : {RANDOM_STATE} (reproducible)",
        "",
        "2. ANOMALY DETECTION SUMMARY",
        "-" * 84,
        f"Normal Transactions    : {meta['n_normal']:>4} ({meta['normal_pct']:.2f}%) | Total: INR {meta['normal_total_amount']:>13,.2f}",
        f"Unusual Transactions   : {meta['n_unusual']:>4} ({meta['unusual_pct']:.2f}%) | Total: INR {meta['unusual_total_amount']:>13,.2f}",
        f"Total Expense Analysed : {meta['n_training_records']:>4} (100.00%)",
        "",
        "IMPORTANT NOTICE: Flagging a transaction as 'Unusual Transaction' does NOT mean it",
        "is fraud. It only indicates that its combination of amount, timing, category, or",
        "payment method differs significantly from typical spending patterns and REQUIRES",
        "HUMAN REVIEW (e.g., it may be a legitimate laptop purchase, medical bill, or fee).",
        "",
        "3. ANOMALY SCORE DISTRIBUTION (decision_function)",
        "-" * 84,
        "Convention: Scores < 0.0 => Unusual (-1) | Scores >= 0.0 => Normal (1)",
        f"{'Group':<12} {'Count':>6} {'Min':>10} {'Q1 (25%)':>10} {'Median':>10} {'Mean':>10} {'Q3 (75%)':>10} {'Max':>10}",
        "-" * 84,
        (
            f"{'All':<12} {int(score_all['count']):>6} {score_all['min']:>10.4f} {score_all['25%']:>10.4f} "
            f"{score_all['50%']:>10.4f} {score_all['mean']:>10.4f} {score_all['75%']:>10.4f} {score_all['max']:>10.4f}"
        ),
        (
            f"{'Normal':<12} {int(score_norm['count']):>6} {score_norm['min']:>10.4f} {score_norm['25%']:>10.4f} "
            f"{score_norm['50%']:>10.4f} {score_norm['mean']:>10.4f} {score_norm['75%']:>10.4f} {score_norm['max']:>10.4f}"
        ),
        (
            f"{'Unusual':<12} {int(score_unusual['count']):>6} {score_unusual['min']:>10.4f} {score_unusual['25%']:>10.4f} "
            f"{score_unusual['50%']:>10.4f} {score_unusual['mean']:>10.4f} {score_unusual['75%']:>10.4f} {score_unusual['max']:>10.4f}"
        ),
        "",
        "4. UNUSUAL TRANSACTIONS BY CATEGORY",
        "-" * 84,
    ]

    for category, count in unusual_by_cat.items():
        lines.append(f"  {category:<15}: {int(count):>3} flagged transaction(s)")

    lines.extend(
        [
            "",
            "5. DETECTED UNUSUAL TRANSACTIONS (SORTED BY MOST ANOMALOUS SCORE FIRST)",
            "-" * 84,
            f"{'TXN ID':<8} {'Date':<11} {'Category':<14} {'Amount (INR)':>13} {'Method':<12} {'Score':>9}  Description",
            "-" * 84,
        ]
    )

    for _, row in unusual_df.iterrows():
        lines.append(
            f"{row['Transaction_ID']:<8} {row['Date'].strftime('%Y-%m-%d'):<11} "
            f"{row['Category']:<14} {row['Amount']:>13,.2f} {row['Payment_Method']:<12} "
            f"{row['Anomaly_Score']:>9.4f}  {row['Description']}"
        )

    lines.extend(
        [
            "",
            "6. EVALUATION LIMITATIONS (IMPORTANT FOR ACADEMIC RIGOR)",
            "-" * 84,
            "- No Verified Ground-Truth Labels: The dataset does not contain verified",
            "  anomaly/fraud ground-truth labels. Therefore, supervised metrics such as",
            "  Accuracy, Precision, Recall, or F1-Score are intentionally NOT computed",
            "  or claimed.",
            "- Unsupervised Contamination Assumption: Isolation Forest relies on the",
            f"  configured contamination parameter ({CONTAMINATION}) to set the decision",
            "  threshold near the lower tail of anomaly scores.",
            "- Context vs. Fraud: High-value legitimate purchases (e.g., tuition fees,",
            "  laptops, medical emergencies) naturally appear unusual and still require",
            "  human judgment to verify.",
            "- Single-Year History: Training on 12 months of synthetic records may not",
            "  capture multi-year seasonality or rare legitimate annual expenses.",
            "",
            "7. SAVED ARTIFACTS & OUTPUT FILES",
            "-" * 84,
            f"- {MODEL_PATH.as_posix()}",
            f"- {ENCODER_PATH.as_posix()}",
            f"- {RESULTS_CSV_PATH.as_posix()}",
            f"- {REPORT_PATH.as_posix()}",
            f"- {CHART_PATH.as_posix()}",
            "",
            "=" * 84,
        ]
    )
    return "\n".join(lines) + "\n"


def print_console_summary(meta: Dict[str, object], excluded_income_count: int) -> None:
    """Print all required Step 3 console outputs clearly."""
    unusual_df: pd.DataFrame = meta["unusual_df"]  # type: ignore[assignment]

    print("=" * 84)
    print("AI PERSONAL EXPENSE & SPENDING PATTERN ANALYZER - STEP 3 (ISOLATION FOREST)")
    print("=" * 84)
    print(f"1. Dataset loaded successfully : {INPUT_DATA_PATH.as_posix()}")
    print(
        f"2. Expense records analysed    : {meta['n_training_records']:,} "
        f"({excluded_income_count:,} Income records excluded)"
    )
    print(
        f"3. Model training completed    : IsolationForest "
        f"(n_estimators={N_ESTIMATORS}, contamination={CONTAMINATION}, random_state={RANDOM_STATE})"
    )
    print(f"4. Normal transactions         : {meta['n_normal']:,} ({meta['normal_pct']:.2f}%)")
    print(f"5. Unusual transactions        : {meta['n_unusual']:,} ({meta['unusual_pct']:.2f}%)")

    print("\n6. ANOMALY DETECTION SUMMARY")
    print("-" * 84)
    print(f"   Normal total spend   : INR {meta['normal_total_amount']:>13,.2f}")
    print(f"   Unusual total spend  : INR {meta['unusual_total_amount']:>13,.2f}")
    print("   Unusual transactions by category:")
    for category, count in meta["unusual_by_category"].items():  # type: ignore[union-attr]
        print(f"     - {category:<14}: {count:>3}")

    print("\n   NOTE: Unusual transactions are NOT automatically fraud; they differ from")
    print("   typical spending patterns and require human review.")

    print("\n   Detected Unusual Transactions (sorted by most anomalous score):")
    preview = unusual_df.copy()
    preview["Date"] = preview["Date"].dt.strftime("%Y-%m-%d")
    preview = preview[
        ["Transaction_ID", "Date", "Category", "Amount", "Payment_Method", "Anomaly_Score", "Description"]
    ]
    print(preview.to_string(index=False))

    print("\n7. GENERATED OUTPUT FILE LOCATIONS")
    print("-" * 84)
    print(f"   Model          : {MODEL_PATH.as_posix()}")
    print(f"   Encoder        : {ENCODER_PATH.as_posix()}")
    print(f"   Results CSV    : {RESULTS_CSV_PATH.as_posix()}")
    print(f"   Text Report    : {REPORT_PATH.as_posix()}")
    print(f"   Summary Chart  : {CHART_PATH.as_posix()}")
    print("\n" + "=" * 84)
    print("SUCCESS: Step 3 Isolation Forest training and anomaly detection completed.")
    print("Note: No Accuracy/Precision/Recall claimed (no verified ground-truth labels).")
    print("=" * 84)


def main() -> int:
    """Main entry point for Isolation Forest training and anomaly detection."""
    configure_console_encoding()
    configure_plot_style()

    try:
        input_path = BASE_DIR / INPUT_DATA_PATH
        model_path = BASE_DIR / MODEL_PATH
        encoder_path = BASE_DIR / ENCODER_PATH
        results_csv_path = BASE_DIR / RESULTS_CSV_PATH
        report_path = BASE_DIR / REPORT_PATH
        chart_path = BASE_DIR / CHART_PATH

        # Load & validate Expense-only dataset
        expense_df, excluded_income_count = load_and_validate_expenses(input_path)

        # Train encoder + Isolation Forest model
        model, encoder, results_df, meta = train_isolation_forest(expense_df)

        # Save model and preprocessing encoder for future Streamlit app
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        joblib.dump(encoder, encoder_path)

        # Save anomaly results CSV with exact requested columns
        results_csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_df = results_df.copy()
        csv_df["Date"] = csv_df["Date"].dt.strftime("%Y-%m-%d")
        csv_df = csv_df[OUTPUT_CSV_COLUMNS]
        csv_df.to_csv(results_csv_path, index=False, encoding="utf-8")

        # Save visualization chart
        save_anomaly_chart(results_df, meta, chart_path)

        # Save text report
        report_text = build_report(meta, excluded_income_count)
        report_path.write_text(report_text, encoding="utf-8")

        # Print required summary to console
        print_console_summary(meta, excluded_income_count)
        return 0

    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"[ERROR] Data validation error: {exc}", file=sys.stderr)
        return 1
    except PermissionError as exc:
        print(f"[ERROR] Permission denied while saving files: {exc}", file=sys.stderr)
        print("Tip: Close anomaly_detection_results.csv if it is open in Excel.", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Unexpected error during ML model development: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

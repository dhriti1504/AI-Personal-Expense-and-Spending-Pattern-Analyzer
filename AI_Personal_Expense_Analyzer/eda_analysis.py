"""
AI Personal Expense & Spending Pattern Analyzer
Step 2 (Part 2): Exploratory Data Analysis (EDA) & Visualizations

Loads dataset/processed_expense_dataset.csv, computes comprehensive income,
expense, category, monthly, payment-method, and daily spending statistics
using actual dataset values, saves 6 charts under output/eda_charts/, and
writes output/eda_report.txt.

Usage:
    python eda_analysis.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so charts save cleanly in VS Code/CLI
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Configuration (relative paths)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = Path("dataset") / "expense_dataset.csv"
PROCESSED_DATA_PATH = Path("dataset") / "processed_expense_dataset.csv"
OUTPUT_DIR = Path("output")
CHARTS_DIR = OUTPUT_DIR / "eda_charts"
REPORT_PATH = OUTPUT_DIR / "eda_report.txt"

EXPECTED_COLUMNS = [
    "Transaction_ID",
    "Date",
    "Description",
    "Category",
    "Amount",
    "Payment_Method",
    "Transaction_Type",
    "Year",
    "Month",
    "Day",
    "Day_of_Week",
    "Is_Weekend",
    "Transaction_Month",
    "Transaction_Year",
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
    """Set consistent, clean Matplotlib & Seaborn styling for all charts."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def inr_formatter(x: float, _pos: float) -> str:
    """Format axis tick values nicely as compact INR strings."""
    if abs(x) >= 100000:
        return f"INR {x / 100000:.1f}L"
    if abs(x) >= 1000:
        return f"INR {x / 1000:.0f}k"
    return f"INR {x:.0f}"


def load_processed_dataset(processed_path: Path) -> pd.DataFrame:
    """Load the processed dataset and parse Date column."""
    if not processed_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at '{PROCESSED_DATA_PATH.as_posix()}'. "
            "Please run 'python preprocess.py' first."
        )
    df = pd.read_csv(processed_path, encoding="utf-8")
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Processed dataset is missing columns {missing_cols}. "
            "Please re-run 'python preprocess.py'."
        )
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    df["Transaction_Month"] = df["Transaction_Month"].astype(str)
    return df


def compute_analyses(df: pd.DataFrame) -> Dict[str, object]:
    """Compute all required EDA metrics from the actual dataset."""
    income_df = df[df["Transaction_Type"] == "Income"].copy()
    expense_df = df[df["Transaction_Type"] == "Expense"].copy()

    # Data quality summary
    missing_total = int(df.isna().sum().sum())
    missing_by_col = {col: int(val) for col, val in df.isna().sum().items() if val > 0}
    full_duplicates = int(df.duplicated().sum())
    duplicate_ids = int(df["Transaction_ID"].duplicated().sum())

    # 1-6. Core income/expense KPIs
    total_income = float(income_df["Amount"].sum())
    total_expenses = float(expense_df["Amount"].sum())
    net_savings = total_income - total_expenses
    savings_rate = (net_savings / total_income * 100) if total_income > 0 else 0.0

    avg_expense = float(expense_df["Amount"].mean())
    median_expense = float(expense_df["Amount"].median())
    max_exp_row = expense_df.loc[expense_df["Amount"].idxmax()]
    min_exp_row = expense_df.loc[expense_df["Amount"].idxmin()]

    # Expense IQR outlier threshold (for descriptive insight only, no ML yet)
    q1 = float(expense_df["Amount"].quantile(0.25))
    q3 = float(expense_df["Amount"].quantile(0.75))
    iqr_upper = q3 + 1.5 * (q3 - q1)
    high_value_count = int((expense_df["Amount"] > iqr_upper).sum())

    # 7. Category-wise expense analysis (STRICTLY expense rows only)
    cat_expense = (
        expense_df.groupby("Category")["Amount"]
        .agg(Count="count", Total="sum", Average="mean", Median="median", Max="max")
        .sort_values("Total", ascending=False)
    )
    cat_expense["Share_Pct"] = (cat_expense["Total"] / total_expenses * 100) if total_expenses > 0 else 0.0

    # 8 & 9. Monthly expense and income analysis (chronological by YYYY-MM)
    all_months = sorted(df["Transaction_Month"].unique())
    monthly_expense = expense_df.groupby("Transaction_Month")["Amount"].sum().reindex(all_months, fill_value=0.0)
    monthly_income = income_df.groupby("Transaction_Month")["Amount"].sum().reindex(all_months, fill_value=0.0)
    monthly_summary = pd.DataFrame(
        {
            "Transaction_Month": all_months,
            "Income": monthly_income.values,
            "Expense": monthly_expense.values,
        }
    )
    monthly_summary["Net_Savings"] = monthly_summary["Income"] - monthly_summary["Expense"]
    monthly_summary["Expense_Txns"] = (
        expense_df.groupby("Transaction_Month")["Transaction_ID"].count().reindex(all_months, fill_value=0).values
    )

    # 10. Payment-method analysis (overall + expense-only)
    payment_overall = (
        df.groupby("Payment_Method")["Amount"]
        .agg(Total_Txns="count", Total_Amount="sum")
        .sort_values("Total_Txns", ascending=False)
    )
    payment_overall["Txn_Share_Pct"] = payment_overall["Total_Txns"] / len(df) * 100

    payment_expense = (
        expense_df.groupby("Payment_Method")["Amount"]
        .agg(Expense_Txns="count", Expense_Total="sum")
    )
    payment_summary = payment_overall.join(payment_expense, how="left").fillna(0)
    payment_summary["Expense_Txns"] = payment_summary["Expense_Txns"].astype(int)

    # 11. Transaction-type distribution
    txn_type_dist = (
        df.groupby("Transaction_Type")["Amount"]
        .agg(Count="count", Total_Amount="sum", Average_Amount="mean")
    )
    txn_type_dist["Share_Pct"] = txn_type_dist["Count"] / len(df) * 100

    # 12. Daily spending trends (continuous daily calendar across date range)
    full_date_range = pd.date_range(df["Date"].min(), df["Date"].max(), freq="D")
    daily_expense = (
        expense_df.groupby("Date")["Amount"].sum().reindex(full_date_range, fill_value=0.0)
    )
    daily_expense.index.name = "Date"
    daily_df = daily_expense.reset_index().rename(columns={"Amount": "Daily_Expense"})
    daily_df["Rolling_7D"] = daily_df["Daily_Expense"].rolling(window=7, min_periods=1).mean()
    daily_df["Is_Weekend"] = (daily_df["Date"].dt.day_of_week >= 5).astype(int)

    avg_daily_spend = float(daily_df["Daily_Expense"].mean())
    avg_weekday_spend = float(daily_df.loc[daily_df["Is_Weekend"] == 0, "Daily_Expense"].mean())
    avg_weekend_spend = float(daily_df.loc[daily_df["Is_Weekend"] == 1, "Daily_Expense"].mean())
    peak_day_row = daily_df.loc[daily_df["Daily_Expense"].idxmax()]
    zero_spend_days = int((daily_df["Daily_Expense"] == 0).sum())

    # Day-of-week average expense transaction spend
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_expense = (
        expense_df.groupby("Day_of_Week")["Amount"].sum().reindex(day_order, fill_value=0.0)
    )

    return {
        "df": df,
        "income_df": income_df,
        "expense_df": expense_df,
        "missing_total": missing_total,
        "missing_by_col": missing_by_col,
        "full_duplicates": full_duplicates,
        "duplicate_ids": duplicate_ids,
        "total_income": total_income,
        "total_expenses": total_expenses,
        "net_savings": net_savings,
        "savings_rate": savings_rate,
        "avg_expense": avg_expense,
        "median_expense": median_expense,
        "max_exp_row": max_exp_row,
        "min_exp_row": min_exp_row,
        "q1": q1,
        "q3": q3,
        "iqr_upper": iqr_upper,
        "high_value_count": high_value_count,
        "cat_expense": cat_expense,
        "monthly_summary": monthly_summary,
        "payment_summary": payment_summary,
        "txn_type_dist": txn_type_dist,
        "daily_df": daily_df,
        "avg_daily_spend": avg_daily_spend,
        "avg_weekday_spend": avg_weekday_spend,
        "avg_weekend_spend": avg_weekend_spend,
        "peak_day_row": peak_day_row,
        "zero_spend_days": zero_spend_days,
        "dow_expense": dow_expense,
    }


def generate_charts(metrics: Dict[str, object], charts_dir: Path) -> List[Path]:
    """Generate and save all 6 required EDA charts inside output/eda_charts/."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []

    cat_expense: pd.DataFrame = metrics["cat_expense"]  # type: ignore[assignment]
    monthly_summary: pd.DataFrame = metrics["monthly_summary"]  # type: ignore[assignment]
    payment_summary: pd.DataFrame = metrics["payment_summary"]  # type: ignore[assignment]
    daily_df: pd.DataFrame = metrics["daily_df"]  # type: ignore[assignment]
    expense_df: pd.DataFrame = metrics["expense_df"]  # type: ignore[assignment]

    # -----------------------------------------------------------------------
    # 1. Category-wise Expense Bar Chart (Expense-only)
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    palette = sns.color_palette("viridis", n_colors=len(cat_expense))
    bars = ax.bar(cat_expense.index, cat_expense["Total"], color=palette, edgecolor="#333333", linewidth=0.5)
    ax.set_title("Category-Wise Total Expenses (Expense Transactions Only)", pad=14)
    ax.set_xlabel("Category")
    ax.set_ylabel("Total Expense (INR)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(inr_formatter))
    plt.xticks(rotation=25, ha="right")

    for bar, total, share in zip(bars, cat_expense["Total"], cat_expense["Share_Pct"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(cat_expense["Total"]) * 0.015,
            f"INR {total / 1000:.1f}k\n({share:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#222222",
        )
    ax.set_ylim(0, max(cat_expense["Total"]) * 1.18)
    fig.tight_layout()
    chart1 = charts_dir / "01_category_wise_expense.png"
    fig.savefig(chart1)
    plt.close(fig)
    saved_paths.append(chart1)

    # -----------------------------------------------------------------------
    # 2. Monthly Expense Line Chart
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 5.5))
    months = monthly_summary["Transaction_Month"]
    expenses = monthly_summary["Expense"]
    ax.plot(
        months,
        expenses,
        marker="o",
        linewidth=2.4,
        markersize=7,
        color="#d9534f",
        label="Monthly Expenses",
    )
    ax.fill_between(range(len(months)), expenses, color="#d9534f", alpha=0.10)
    mean_monthly_exp = float(expenses.mean())
    ax.axhline(
        mean_monthly_exp,
        color="#555555",
        linestyle="--",
        linewidth=1.3,
        label=f"Monthly Mean (INR {mean_monthly_exp / 1000:.1f}k)",
    )
    ax.set_title("Monthly Expense Trend", pad=14)
    ax.set_xlabel("Month (YYYY-MM)")
    ax.set_ylabel("Total Expense (INR)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(inr_formatter))
    plt.xticks(rotation=35, ha="right")

    for i, val in enumerate(expenses):
        ax.annotate(
            f"{val / 1000:.0f}k",
            (i, val),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
            color="#8b1e1e",
        )
    ax.legend(loc="upper right")
    ax.set_ylim(0, max(expenses) * 1.22)
    fig.tight_layout()
    chart2 = charts_dir / "02_monthly_expense_trend.png"
    fig.savefig(chart2)
    plt.close(fig)
    saved_paths.append(chart2)

    # -----------------------------------------------------------------------
    # 3. Income vs Expense Comparison (Grouped Bar Chart)
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11.5, 6))
    x_idx = range(len(months))
    width = 0.38
    ax.bar(
        [i - width / 2 for i in x_idx],
        monthly_summary["Income"],
        width=width,
        color="#2a9d8f",
        edgecolor="#222222",
        linewidth=0.4,
        label="Monthly Income",
    )
    ax.bar(
        [i + width / 2 for i in x_idx],
        monthly_summary["Expense"],
        width=width,
        color="#e76f51",
        edgecolor="#222222",
        linewidth=0.4,
        label="Monthly Expenses",
    )
    ax.set_title("Monthly Income vs. Expenses Comparison", pad=14)
    ax.set_xlabel("Month (YYYY-MM)")
    ax.set_ylabel("Amount (INR)")
    ax.set_xticks(list(x_idx))
    ax.set_xticklabels(months, rotation=35, ha="right")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(inr_formatter))
    ax.legend(loc="upper right")
    fig.tight_layout()
    chart3 = charts_dir / "03_income_vs_expense_comparison.png"
    fig.savefig(chart3)
    plt.close(fig)
    saved_paths.append(chart3)

    # -----------------------------------------------------------------------
    # 4. Payment Method Distribution Pie Chart
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    pie_colors = sns.color_palette("Set2", n_colors=len(payment_summary))
    counts = payment_summary["Total_Txns"]
    labels = payment_summary.index
    wedges, _texts, autotexts = ax.pie(
        counts,
        autopct="%1.1f%%",
        startangle=140,
        colors=pie_colors,
        pctdistance=0.72,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    for autotext in autotexts:
        autotext.set_fontsize(9.5)
        autotext.set_fontweight("bold")
        autotext.set_color("#222222")

    legend_labels = [
        f"{method} ({int(cnt)} txns, {pct:.1f}%)"
        for method, cnt, pct in zip(labels, counts, payment_summary["Txn_Share_Pct"])
    ]
    ax.legend(
        wedges,
        legend_labels,
        title="Payment Method",
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=True,
    )
    ax.set_title("Payment Method Distribution (All Transactions)", pad=14)
    fig.tight_layout()
    chart4 = charts_dir / "04_payment_method_distribution.png"
    fig.savefig(chart4, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(chart4)

    # -----------------------------------------------------------------------
    # 5. Daily Spending Trend Chart (with 7-day rolling average)
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(
        daily_df["Date"],
        daily_df["Daily_Expense"],
        color="#6c8ebf",
        alpha=0.55,
        linewidth=1.0,
        label="Daily Expense",
    )
    ax.plot(
        daily_df["Date"],
        daily_df["Rolling_7D"],
        color="#1d3557",
        linewidth=2.2,
        label="7-Day Rolling Average",
    )
    peak_row = metrics["peak_day_row"]
    ax.scatter(
        [peak_row["Date"]],
        [peak_row["Daily_Expense"]],
        color="#e63946",
        s=65,
        zorder=5,
        label=f"Peak Day ({peak_row['Date'].strftime('%Y-%m-%d')}: INR {peak_row['Daily_Expense']:,.0f})",
    )
    ax.set_title("Daily Spending Trend & 7-Day Rolling Average", pad=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Expense Amount (INR)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(inr_formatter))
    ax.set_ylim(0, daily_df["Daily_Expense"].max() * 1.15)
    ax.legend(loc="upper right")
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    chart5 = charts_dir / "05_daily_spending_trend.png"
    fig.savefig(chart5)
    plt.close(fig)
    saved_paths.append(chart5)

    # -----------------------------------------------------------------------
    # 6. Expense Amount Distribution Histogram (Full + Zoomed Regular Range)
    # -----------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Left panel: All expense amounts (highlights right-skewed high-value outliers)
    sns.histplot(
        expense_df["Amount"],
        bins=35,
        color="#457b9d",
        edgecolor="white",
        alpha=0.85,
        ax=ax1,
        label="All Expenses",
    )
    iqr_upper = float(metrics["iqr_upper"])
    ax1.axvline(
        iqr_upper,
        color="#e63946",
        linestyle="--",
        linewidth=1.5,
        label=f"IQR Upper Fence (INR {iqr_upper:,.0f})",
    )
    ax1.set_title("All Expense Transactions (Shows Outliers)")
    ax1.set_xlabel("Expense Amount (INR)")
    ax1.set_ylabel("Frequency (Count)")
    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(inr_formatter))
    ax1.legend(loc="upper right")

    # Right panel: Zoomed view of regular expenses (<= INR 10,000)
    regular_view = expense_df[expense_df["Amount"] <= 10000]["Amount"]
    sns.histplot(
        regular_view,
        bins=30,
        kde=True,
        color="#2a9d8f",
        edgecolor="white",
        alpha=0.75,
        ax=ax2,
        label="Expenses <= INR 10,000",
    )
    median_exp = float(metrics["median_expense"])
    ax2.axvline(
        median_exp,
        color="#1d3557",
        linestyle="--",
        linewidth=1.5,
        label=f"Median (INR {median_exp:,.0f})",
    )
    ax2.set_title("Regular Expenses Zoomed (<= INR 10,000)")
    ax2.set_xlabel("Expense Amount (INR)")
    ax2.set_ylabel("Frequency (Count)")
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(inr_formatter))
    ax2.legend(loc="upper right")

    fig.suptitle("Expense Amount Distribution Histogram", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    chart6 = charts_dir / "06_expense_amount_distribution.png"
    fig.savefig(chart6, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(chart6)

    return saved_paths


def build_eda_report(metrics: Dict[str, object], chart_paths: List[Path]) -> str:
    """Build output/eda_report.txt using only actual calculated statistics."""
    df: pd.DataFrame = metrics["df"]  # type: ignore[assignment]
    cat_expense: pd.DataFrame = metrics["cat_expense"]  # type: ignore[assignment]
    monthly_summary: pd.DataFrame = metrics["monthly_summary"]  # type: ignore[assignment]
    payment_summary: pd.DataFrame = metrics["payment_summary"]  # type: ignore[assignment]
    txn_type_dist: pd.DataFrame = metrics["txn_type_dist"]  # type: ignore[assignment]
    dow_expense: pd.Series = metrics["dow_expense"]  # type: ignore[assignment]
    max_exp_row = metrics["max_exp_row"]
    min_exp_row = metrics["min_exp_row"]
    peak_day_row = metrics["peak_day_row"]

    top_cat_name = str(cat_expense.index[0])
    top_cat_total = float(cat_expense.iloc[0]["Total"])
    top_cat_share = float(cat_expense.iloc[0]["Share_Pct"])
    second_cat_name = str(cat_expense.index[1])
    second_cat_share = float(cat_expense.iloc[1]["Share_Pct"])

    top_month_row = monthly_summary.loc[monthly_summary["Expense"].idxmax()]
    low_month_row = monthly_summary.loc[monthly_summary["Expense"].idxmin()]
    top_payment = str(payment_summary.index[0])
    top_payment_pct = float(payment_summary.iloc[0]["Txn_Share_Pct"])
    top_dow = str(dow_expense.idxmax())
    top_dow_total = float(dow_expense.max())

    # Compare weekday vs weekend daily spend dynamically
    avg_weekday = float(metrics["avg_weekday_spend"])
    avg_weekend = float(metrics["avg_weekend_spend"])
    if avg_weekend > avg_weekday:
        wk_comparison = (
            f"Weekend daily spending (INR {avg_weekend:,.2f}) is higher than "
            f"weekday daily spending (INR {avg_weekday:,.2f})."
        )
    else:
        wk_comparison = (
            f"Weekday daily spending (INR {avg_weekday:,.2f}) is higher than "
            f"weekend daily spending (INR {avg_weekend:,.2f})."
        )

    lines = [
        "=" * 78,
        "AI PERSONAL EXPENSE & SPENDING PATTERN ANALYZER",
        "EXPLORATORY DATA ANALYSIS (EDA) REPORT - STEP 2",
        "=" * 78,
        "",
        "1. DATASET DIMENSIONS & DATA QUALITY SUMMARY",
        "-" * 78,
        f"Source File            : {PROCESSED_DATA_PATH.as_posix()}",
        f"Dimensions             : {df.shape[0]:,} rows x {df.shape[1]} columns",
        f"Date Range             : {df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}",
        f"Missing Values (Total) : {metrics['missing_total']}",
        f"Full Duplicate Rows    : {metrics['full_duplicates']}",
        f"Duplicate TXN IDs      : {metrics['duplicate_ids']}",
        "",
        "2. OVERALL FINANCIAL SUMMARY (INR)",
        "-" * 78,
        f"Total Income           : INR {metrics['total_income']:>14,.2f}",
        f"Total Expenses         : INR {metrics['total_expenses']:>14,.2f}",
        f"Net Savings            : INR {metrics['net_savings']:>14,.2f}",
        f"Savings Rate           : {metrics['savings_rate']:>13.2f}%",
        f"Average Expense        : INR {metrics['avg_expense']:>14,.2f}",
        f"Median Expense         : INR {metrics['median_expense']:>14,.2f}",
        (
            f"Maximum Expense        : INR {max_exp_row['Amount']:>14,.2f} "
            f"({max_exp_row['Transaction_ID']} | {max_exp_row['Date'].strftime('%Y-%m-%d')} | "
            f"{max_exp_row['Category']} | {max_exp_row['Description']})"
        ),
        (
            f"Minimum Expense        : INR {min_exp_row['Amount']:>14,.2f} "
            f"({min_exp_row['Transaction_ID']} | {min_exp_row['Date'].strftime('%Y-%m-%d')} | "
            f"{min_exp_row['Category']} | {min_exp_row['Description']})"
        ),
        "",
        "3. TRANSACTION-TYPE DISTRIBUTION",
        "-" * 78,
    ]

    for txn_type, row in txn_type_dist.iterrows():
        lines.append(
            f"{txn_type:<10}: {int(row['Count']):>4} records ({row['Share_Pct']:>5.1f}%) | "
            f"Total: INR {row['Total_Amount']:>13,.2f} | Avg: INR {row['Average_Amount']:>10,.2f}"
        )

    lines.extend(
        [
            "",
            "4. CATEGORY-WISE EXPENSE ANALYSIS (EXPENSE TRANSACTIONS ONLY)",
            "-" * 78,
            f"{'Category':<15} {'Count':>6} {'Total (INR)':>14} {'Share':>8} {'Mean (INR)':>12} {'Median (INR)':>13} {'Max (INR)':>12}",
            "-" * 78,
        ]
    )
    for cat, row in cat_expense.iterrows():
        lines.append(
            f"{cat:<15} {int(row['Count']):>6} {row['Total']:>14,.2f} {row['Share_Pct']:>7.1f}% "
            f"{row['Average']:>12,.2f} {row['Median']:>13,.2f} {row['Max']:>12,.2f}"
        )

    lines.extend(
        [
            "",
            "5. MONTHLY INCOME & EXPENSE SUMMARY",
            "-" * 78,
            f"{'Month':<10} {'Exp Txns':>9} {'Income (INR)':>15} {'Expense (INR)':>15} {'Net (INR)':>15}",
            "-" * 78,
        ]
    )
    for _, row in monthly_summary.iterrows():
        lines.append(
            f"{row['Transaction_Month']:<10} {int(row['Expense_Txns']):>9} "
            f"{row['Income']:>15,.2f} {row['Expense']:>15,.2f} {row['Net_Savings']:>15,.2f}"
        )

    lines.extend(
        [
            "",
            "6. PAYMENT METHOD ANALYSIS",
            "-" * 78,
            f"{'Payment Method':<15} {'All Txns':>9} {'Share':>8} {'Exp Txns':>9} {'Exp Total (INR)':>16}",
            "-" * 78,
        ]
    )
    for method, row in payment_summary.iterrows():
        lines.append(
            f"{method:<15} {int(row['Total_Txns']):>9} {row['Txn_Share_Pct']:>7.1f}% "
            f"{int(row['Expense_Txns']):>9} {row['Expense_Total']:>16,.2f}"
        )

    lines.extend(
        [
            "",
            "7. DAILY SPENDING SUMMARY",
            "-" * 78,
            f"Average Daily Spend    : INR {metrics['avg_daily_spend']:,.2f}",
            f"Weekday Avg Daily Spend: INR {avg_weekday:,.2f}",
            f"Weekend Avg Daily Spend: INR {avg_weekend:,.2f}",
            f"Zero-Spend Days        : {metrics['zero_spend_days']} days",
            (
                f"Peak Spending Day      : {peak_day_row['Date'].strftime('%Y-%m-%d')} "
                f"(INR {peak_day_row['Daily_Expense']:,.2f})"
            ),
            f"Highest Spend Weekday  : {top_dow} (INR {top_dow_total:,.2f} cumulative)",
            "",
            "8. IMPORTANT OBSERVATIONS (COMPUTED FROM ACTUAL DATA)",
            "-" * 78,
            (
                f"- Positive/Negative Net Balance: Over the analyzed period, net savings stood at "
                f"INR {metrics['net_savings']:,.2f} ({metrics['savings_rate']:.2f}% of total income)."
            ),
            (
                f"- Top Spending Categories: '{top_cat_name}' accounts for the largest share of "
                f"expenses at INR {top_cat_total:,.2f} ({top_cat_share:.1f}%), followed by "
                f"'{second_cat_name}' ({second_cat_share:.1f}%)."
            ),
            (
                f"- Mean vs. Median Skew: The mean expense (INR {metrics['avg_expense']:,.2f}) is "
                f"substantially higher than the median (INR {metrics['median_expense']:,.2f}), "
                f"indicating right-skewness driven by large transactions."
            ),
            (
                f"- Potential High-Value Outliers: {metrics['high_value_count']} expense records "
                f"exceed the IQR upper fence of INR {metrics['iqr_upper']:,.2f}. These are strong "
                f"candidates for Machine Learning anomaly detection in a later step."
            ),
            (
                f"- Peak vs. Lowest Month: Highest spending occurred in {top_month_row['Transaction_Month']} "
                f"(INR {top_month_row['Expense']:,.2f}); lowest occurred in {low_month_row['Transaction_Month']} "
                f"(INR {low_month_row['Expense']:,.2f})."
            ),
            (
                f"- Dominant Payment Method: '{top_payment}' is the most frequently used payment "
                f"method ({top_payment_pct:.1f}% of all transactions)."
            ),
            f"- Weekday vs. Weekend: {wk_comparison}",
            "",
            "9. GENERATED VISUALIZATIONS",
            "-" * 78,
        ]
    )
    for path in chart_paths:
        rel = path.relative_to(BASE_DIR).as_posix()
        lines.append(f"- {rel}")

    lines.extend(["", "=" * 78])
    return "\n".join(lines) + "\n"


def print_console_summary(metrics: Dict[str, object], chart_paths: List[Path]) -> None:
    """Print key EDA results and output file paths to the console."""
    cat_expense: pd.DataFrame = metrics["cat_expense"]  # type: ignore[assignment]
    monthly_summary: pd.DataFrame = metrics["monthly_summary"]  # type: ignore[assignment]
    payment_summary: pd.DataFrame = metrics["payment_summary"]  # type: ignore[assignment]
    txn_type_dist: pd.DataFrame = metrics["txn_type_dist"]  # type: ignore[assignment]

    print("=" * 78)
    print("AI PERSONAL EXPENSE & SPENDING PATTERN ANALYZER - EDA SUMMARY")
    print("=" * 78)
    print(f"Input dataset   : {PROCESSED_DATA_PATH.as_posix()}")
    print(f"Report saved    : {REPORT_PATH.as_posix()}")
    print(f"Charts saved    : {len(chart_paths)} PNG files in {CHARTS_DIR.as_posix()}/")

    print("\n--- KEY FINANCIAL METRICS (INR) ---")
    print(f"  Total Income    : INR {metrics['total_income']:>14,.2f}")
    print(f"  Total Expenses  : INR {metrics['total_expenses']:>14,.2f}")
    print(f"  Net Savings     : INR {metrics['net_savings']:>14,.2f} ({metrics['savings_rate']:.2f}%)")
    print(f"  Average Expense : INR {metrics['avg_expense']:>14,.2f}")
    print(f"  Median Expense  : INR {metrics['median_expense']:>14,.2f}")
    print(f"  Maximum Expense : INR {metrics['max_exp_row']['Amount']:>14,.2f} ({metrics['max_exp_row']['Description']})")
    print(f"  Minimum Expense : INR {metrics['min_exp_row']['Amount']:>14,.2f} ({metrics['min_exp_row']['Description']})")

    print("\n--- TRANSACTION TYPE DISTRIBUTION ---")
    for txn_type, row in txn_type_dist.iterrows():
        print(f"  {txn_type:<10}: {int(row['Count']):>4} records ({row['Share_Pct']:>5.1f}%)")

    print("\n--- CATEGORY-WISE EXPENSE ANALYSIS (EXPENSES ONLY) ---")
    for cat, row in cat_expense.iterrows():
        print(
            f"  {cat:<15}: {int(row['Count']):>4} txns | "
            f"INR {row['Total']:>12,.2f} ({row['Share_Pct']:>5.1f}%)"
        )

    print("\n--- PAYMENT METHOD DISTRIBUTION ---")
    for method, row in payment_summary.iterrows():
        print(f"  {method:<15}: {int(row['Total_Txns']):>4} txns ({row['Txn_Share_Pct']:>5.1f}%)")

    print("\n--- MONTHLY SUMMARY (TOP/FULL VIEW IN eda_report.txt) ---")
    for _, row in monthly_summary.iterrows():
        print(
            f"  {row['Transaction_Month']} | Income: INR {row['Income']:>10,.0f} | "
            f"Expense: INR {row['Expense']:>10,.0f} | Net: INR {row['Net_Savings']:>10,.0f}"
        )

    print("\n--- SAVED CHARTS ---")
    for path in chart_paths:
        print(f"  {path.relative_to(BASE_DIR).as_posix()}")

    print("\n" + "=" * 78)
    print("SUCCESS: EDA analysis, charts, and report generated.")
    print("=" * 78)


def main() -> int:
    """Main entry point for EDA analysis."""
    configure_console_encoding()
    configure_plot_style()

    try:
        processed_path = BASE_DIR / PROCESSED_DATA_PATH
        charts_dir = BASE_DIR / CHARTS_DIR
        report_path = BASE_DIR / REPORT_PATH

        df = load_processed_dataset(processed_path)
        if df.empty:
            raise ValueError("Processed dataset is empty.")

        metrics = compute_analyses(df)
        chart_paths = generate_charts(metrics, charts_dir)

        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_text = build_eda_report(metrics, chart_paths)
        report_path.write_text(report_text, encoding="utf-8")

        print_console_summary(metrics, chart_paths)
        return 0

    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except PermissionError as exc:
        print(f"[ERROR] Permission denied while writing outputs: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"[ERROR] Invalid dataset state: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Unexpected error during EDA: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""
AI Personal Expense & Spending Pattern Analyzer
Step 2 (Part 1): Data Preprocessing & Feature Engineering

Loads the raw synthetic dataset without modifying it, checks and handles
missing/duplicate/invalid records, engineers date-based features, and saves
the cleaned dataset to dataset/processed_expense_dataset.csv.

Usage:
    python preprocess.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

# ---------------------------------------------------------------------------
# Configuration (relative paths)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = Path("dataset") / "expense_dataset.csv"
PROCESSED_DATA_PATH = Path("dataset") / "processed_expense_dataset.csv"

REQUIRED_COLUMNS = [
    "Transaction_ID",
    "Date",
    "Description",
    "Category",
    "Amount",
    "Payment_Method",
    "Transaction_Type",
]

VALID_CATEGORIES = [
    "Food",
    "Shopping",
    "Travel",
    "Education",
    "Entertainment",
    "Healthcare",
    "Bills",
    "Others",
]

VALID_PAYMENT_METHODS = [
    "UPI",
    "Cash",
    "Debit Card",
    "Credit Card",
    "Net Banking",
]

VALID_TRANSACTION_TYPES = ["Income", "Expense"]


def configure_console_encoding() -> None:
    """Safely configure stdout/stderr to UTF-8 on Windows terminals."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def load_raw_dataset(raw_path: Path) -> pd.DataFrame:
    """Load the raw CSV dataset without modifying the source file."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at '{RAW_DATA_PATH.as_posix()}'. "
            "Please run 'python generate_dataset.py' first."
        )
    df = pd.read_csv(raw_path, encoding="utf-8")
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Raw dataset is missing required columns: {missing_cols}")
    return df.copy()


def clean_and_validate(df: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, object]]:
    """Validate, clean, and deduplicate records while logging all actions."""
    report: Dict[str, object] = {}
    report["initial_rows"] = int(len(df))
    report["initial_cols"] = int(len(df.columns))

    # Strip leading/trailing whitespace on string columns and treat blank strings as NA
    string_cols = ["Transaction_ID", "Description", "Category", "Payment_Method", "Transaction_Type"]
    for col in string_cols:
        df[col] = df[col].astype("string").str.strip()
        df.loc[df[col] == "", col] = pd.NA

    # 1. Missing-value check (raw)
    missing_by_col = {col: int(val) for col, val in df[REQUIRED_COLUMNS].isna().sum().items()}
    total_missing = sum(missing_by_col.values())
    report["missing_by_col"] = missing_by_col
    report["total_missing"] = total_missing

    # 2. Duplicate checks (raw)
    full_dup_count = int(df.duplicated().sum())
    dup_id_count = int(df["Transaction_ID"].duplicated(keep="first").sum())
    report["full_duplicates"] = full_dup_count
    report["duplicate_ids"] = dup_id_count

    # Remove duplicate rows & duplicate Transaction_IDs (preserving first occurrence)
    df = df.drop_duplicates(keep="first")
    df = df.drop_duplicates(subset=["Transaction_ID"], keep="first")

    # Drop rows with missing critical fields
    before_na_drop = len(df)
    df = df.dropna(subset=REQUIRED_COLUMNS).copy()
    dropped_missing = before_na_drop - len(df)
    report["dropped_missing"] = int(dropped_missing)

    # 3. Convert Date to proper datetime format and drop invalid dates
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    invalid_dates_count = int(df["Date"].isna().sum())
    df = df.dropna(subset=["Date"]).copy()
    report["invalid_dates_removed"] = invalid_dates_count

    # 4. Validate Amount values (numeric, finite, strictly > 0)
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    invalid_amount_mask = df["Amount"].isna() | (df["Amount"] <= 0)
    invalid_amounts_count = int(invalid_amount_mask.sum())
    df = df.loc[~invalid_amount_mask].copy()
    df["Amount"] = df["Amount"].round(2)
    report["invalid_amounts_removed"] = invalid_amounts_count

    # 5. Validate Categories
    invalid_cat_mask = ~df["Category"].isin(VALID_CATEGORIES)
    invalid_cat_count = int(invalid_cat_mask.sum())
    df = df.loc[~invalid_cat_mask].copy()
    report["invalid_categories_removed"] = invalid_cat_count

    # 6. Validate Transaction_Type
    invalid_type_mask = ~df["Transaction_Type"].isin(VALID_TRANSACTION_TYPES)
    invalid_type_count = int(invalid_type_mask.sum())
    df = df.loc[~invalid_type_mask].copy()
    report["invalid_types_removed"] = invalid_type_count

    # 7. Validate Payment_Method
    invalid_method_mask = ~df["Payment_Method"].isin(VALID_PAYMENT_METHODS)
    invalid_method_count = int(invalid_method_mask.sum())
    df = df.loc[~invalid_method_mask].copy()
    report["invalid_methods_removed"] = invalid_method_count

    # Sort chronologically by Date and Transaction_ID
    df = df.sort_values(by=["Date", "Transaction_ID"], kind="mergesort").reset_index(drop=True)
    report["clean_rows"] = int(len(df))
    report["total_removed"] = int(report["initial_rows"]) - int(report["clean_rows"])
    return df, report


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add date-based engineered features while keeping all original columns."""
    df = df.copy()
    df["Year"] = df["Date"].dt.year.astype(int)
    df["Month"] = df["Date"].dt.month.astype(int)
    df["Day"] = df["Date"].dt.day.astype(int)
    df["Day_of_Week"] = df["Date"].dt.day_name()
    df["Is_Weekend"] = (df["Date"].dt.day_of_week >= 5).astype(int)
    df["Transaction_Month"] = df["Date"].dt.strftime("%Y-%m")
    df["Transaction_Year"] = df["Date"].dt.year.astype(int)

    # Keep original columns first, followed by engineered features
    ordered_cols: List[str] = REQUIRED_COLUMNS + [
        "Year",
        "Month",
        "Day",
        "Day_of_Week",
        "Is_Weekend",
        "Transaction_Month",
        "Transaction_Year",
    ]
    return df[ordered_cols]


def print_summary(df: pd.DataFrame, report: Dict[str, object]) -> None:
    """Display preprocessing report and expense-only category summary."""
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)

    print("=" * 78)
    print("AI PERSONAL EXPENSE & SPENDING PATTERN ANALYZER - DATA PREPROCESSING")
    print("=" * 78)
    print(f"Raw dataset (untouched) : {RAW_DATA_PATH.as_posix()}")
    print(f"Processed dataset saved : {PROCESSED_DATA_PATH.as_posix()}")
    print(f"Input shape             : {report['initial_rows']} rows x {report['initial_cols']} columns")
    print(f"Output shape            : {len(df)} rows x {len(df.columns)} columns")
    print(f"Date range              : {df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}")

    print("\n--- DATA QUALITY CHECKS ---")
    print(f"  Missing / blank values       : {report['total_missing']}")
    print(f"  Full duplicate rows          : {report['full_duplicates']}")
    print(f"  Duplicate Transaction_IDs    : {report['duplicate_ids']}")
    print(f"  Dropped (missing values)     : {report['dropped_missing']}")
    print(f"  Invalid dates removed        : {report['invalid_dates_removed']}")
    print(f"  Invalid amounts removed      : {report['invalid_amounts_removed']}")
    print(f"  Invalid categories removed   : {report['invalid_categories_removed']}")
    print(f"  Invalid types removed        : {report['invalid_types_removed']}")
    print(f"  Invalid methods removed      : {report['invalid_methods_removed']}")
    print(f"  Total records removed        : {report['total_removed']}")

    print("\n--- ENGINEERED FEATURES ADDED ---")
    new_features = [c for c in df.columns if c not in REQUIRED_COLUMNS]
    print("  " + ", ".join(new_features))
    print("  Note: Is_Weekend -> 1 = Saturday/Sunday, 0 = Monday-Friday")
    print("  Note: Transaction_Month uses YYYY-MM format to keep years distinct")

    # Expense-only category statistics (income transactions strictly excluded)
    expense_df = df[df["Transaction_Type"] == "Expense"]
    income_count = int((df["Transaction_Type"] == "Income").sum())
    print(f"\n--- EXPENSE-ONLY CATEGORY SUMMARY ({len(expense_df)} Expense rows; {income_count} Income rows excluded) ---")
    cat_summary = (
        expense_df.groupby("Category")["Amount"]
        .agg(Count="count", Total_INR="sum", Avg_INR="mean")
        .reindex(VALID_CATEGORIES)
        .fillna(0)
        .sort_values("Total_INR", ascending=False)
    )
    for cat, row in cat_summary.iterrows():
        print(
            f"  {cat:<15}: {int(row['Count']):>4} txns | "
            f"Total: INR {row['Total_INR']:>11,.2f} | Avg: INR {row['Avg_INR']:>8,.2f}"
        )

    print("\n--- FIRST 5 PROCESSED RECORDS ---")
    preview = df.head(5).copy()
    preview["Date"] = preview["Date"].dt.strftime("%Y-%m-%d")
    print(preview.to_string(index=False))

    print("\n" + "=" * 78)
    print("SUCCESS: Preprocessing and feature engineering completed.")
    print("=" * 78)


def main() -> int:
    """Main entry point for preprocessing pipeline."""
    configure_console_encoding()

    try:
        raw_path = BASE_DIR / RAW_DATA_PATH
        processed_path = BASE_DIR / PROCESSED_DATA_PATH

        df_raw = load_raw_dataset(raw_path)
        df_clean, report = clean_and_validate(df_raw)

        if df_clean.empty:
            raise ValueError("No valid records remained after preprocessing.")

        df_processed = engineer_features(df_clean)

        # Ensure output directory exists and save processed CSV with ISO date format
        processed_path.parent.mkdir(parents=True, exist_ok=True)
        df_to_save = df_processed.copy()
        df_to_save["Date"] = df_to_save["Date"].dt.strftime("%Y-%m-%d")
        df_to_save.to_csv(processed_path, index=False, encoding="utf-8")

        print_summary(df_processed, report)
        return 0

    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except pd.errors.EmptyDataError as exc:
        print(f"[ERROR] Raw CSV file is empty: {exc}", file=sys.stderr)
        return 1
    except PermissionError as exc:
        print(f"[ERROR] Permission denied: {exc}", file=sys.stderr)
        print("Tip: Close processed_expense_dataset.csv if it is open in Excel.", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"[ERROR] Data validation error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Unexpected preprocessing error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

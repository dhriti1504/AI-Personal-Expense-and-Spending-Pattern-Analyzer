"""
AI Personal Expense & Spending Pattern Analyzer
Database Layer & Shared Data Helpers (SQLite)

Manages local SQLite storage inside data/expense_analyzer.db for:
  1. Manually entered transactions (separate from the original CSV files)
  2. Category-wise monthly budgets

Also provides read-only CSV loaders, unified dataset merging, validation,
and INR currency formatting helpers used across all Streamlit pages.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# Relative Project Paths (never modify raw or processed CSVs)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "expense_analyzer.db"

RAW_CSV_PATH = BASE_DIR / "dataset" / "expense_dataset.csv"
PROCESSED_CSV_PATH = BASE_DIR / "dataset" / "processed_expense_dataset.csv"
ANOMALY_CSV_PATH = BASE_DIR / "output" / "anomaly_detection_results.csv"
MODEL_PATH = BASE_DIR / "models" / "isolation_forest_model.pkl"
ENCODER_PATH = BASE_DIR / "models" / "feature_encoder.pkl"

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

# Exact feature list and order used in ml_model.py
ML_FEATURE_COLUMNS = [
    "Amount",
    "Month",
    "Day",
    "Is_Weekend",
    "Day_of_Week",
    "Category",
    "Payment_Method",
]


# ---------------------------------------------------------------------------
# Formatting & Feature Helpers
# ---------------------------------------------------------------------------
def format_inr(amount: float, decimals: int = 2) -> str:
    """Format a numeric value in Indian numbering style with INR prefix.

    Example: 1675316.49 -> 'INR 16,75,316.49' (or '₹16,75,316.49' when preferred).
    """
    try:
        value = float(amount)
    except (TypeError, ValueError):
        return "₹0.00"

    sign = "-" if value < 0 else ""
    abs_val = abs(value)
    if decimals == 0:
        int_part = str(int(round(abs_val)))
        dec_part = ""
    else:
        formatted = f"{abs_val:.{decimals}f}"
        int_part, dec_raw = formatted.split(".")
        dec_part = f".{dec_raw}"

    if len(int_part) > 3:
        last_three = int_part[-3:]
        rest = int_part[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        int_formatted = ",".join(reversed(groups)) + "," + last_three
    else:
        int_formatted = int_part

    return f"{sign}₹{int_formatted}{dec_part}"


def format_inr_ascii(amount: float, decimals: int = 2) -> str:
    """ASCII-safe INR formatter for PDFs/logs where Unicode ₹ glyph may vary."""
    return format_inr(amount, decimals=decimals).replace("₹", "INR ")


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure consistent engineered date columns exist on any transaction DataFrame."""
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
    out["Amount"] = pd.to_numeric(out["Amount"], errors="coerce").round(2)
    out["Year"] = out["Date"].dt.year.astype("Int64")
    out["Month"] = out["Date"].dt.month.astype("Int64")
    out["Day"] = out["Date"].dt.day.astype("Int64")
    out["Day_of_Week"] = out["Date"].dt.day_name()
    out["Is_Weekend"] = (out["Date"].dt.day_of_week >= 5).astype(int)
    out["Transaction_Month"] = out["Date"].dt.strftime("%Y-%m")
    out["Transaction_Year"] = out["Date"].dt.year.astype("Int64")
    return out


# ---------------------------------------------------------------------------
# SQLite Connection & Schema Setup
# ---------------------------------------------------------------------------
@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection and guarantee it is closed cleanly on exit."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> Tuple[bool, str]:
    """Initialize SQLite tables for manual transactions and monthly budgets."""
    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS transactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    transaction_id TEXT UNIQUE NOT NULL,
                    date TEXT NOT NULL,
                    description TEXT NOT NULL,
                    category TEXT NOT NULL,
                    amount REAL NOT NULL CHECK(amount > 0),
                    payment_method TEXT NOT NULL,
                    transaction_type TEXT NOT NULL CHECK(transaction_type IN ('Income', 'Expense')),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS budgets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    month TEXT NOT NULL,
                    category TEXT NOT NULL,
                    budget_amount REAL NOT NULL CHECK(budget_amount > 0),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(month, category)
                )
                """
            )
            conn.commit()
        return True, "Database initialized successfully."
    except sqlite3.Error as exc:
        return False, f"Database initialization error: {exc}"


# ---------------------------------------------------------------------------
# Validation Helpers
# ---------------------------------------------------------------------------
def validate_transaction_input(
    txn_date: date | str,
    description: str,
    category: str,
    amount: float,
    payment_method: str,
    transaction_type: str,
) -> Tuple[bool, str]:
    """Validate manual transaction fields before database insertion/update."""
    # Date
    try:
        if isinstance(txn_date, str):
            datetime.strptime(txn_date.strip(), "%Y-%m-%d")
        elif not isinstance(txn_date, (date, datetime)):
            return False, "Please select a valid transaction date."
    except ValueError:
        return False, "Date must be in YYYY-MM-DD format."

    # Description
    clean_desc = str(description or "").strip()
    if len(clean_desc) < 2:
        return False, "Description must be at least 2 characters long."
    if len(clean_desc) > 120:
        return False, "Description must be 120 characters or fewer."

    # Category
    if category not in VALID_CATEGORIES:
        return False, f"Invalid category. Choose one of: {', '.join(VALID_CATEGORIES)}."

    # Amount
    try:
        num_amount = float(amount)
    except (TypeError, ValueError):
        return False, "Amount must be a valid number."
    if num_amount <= 0:
        return False, "Amount must be greater than ₹0.00."
    if num_amount > 100_000_000:
        return False, "Amount appears unrealistically large (limit: ₹10,00,00,000)."

    # Payment Method
    if payment_method not in VALID_PAYMENT_METHODS:
        return False, f"Invalid payment method. Choose one of: {', '.join(VALID_PAYMENT_METHODS)}."

    # Transaction Type
    if transaction_type not in VALID_TRANSACTION_TYPES:
        return False, "Transaction type must be either 'Income' or 'Expense'."

    return True, "Valid"


def validate_budget_input(month: str, category: str, budget_amount: float) -> Tuple[bool, str]:
    """Validate budget fields before database insert/update."""
    clean_month = str(month or "").strip()
    try:
        datetime.strptime(clean_month, "%Y-%m")
    except ValueError:
        return False, "Month must be in YYYY-MM format (e.g., 2026-12)."

    if category not in VALID_CATEGORIES:
        return False, f"Invalid category. Choose one of: {', '.join(VALID_CATEGORIES)}."

    try:
        num_budget = float(budget_amount)
    except (TypeError, ValueError):
        return False, "Budget amount must be a valid number."
    if num_budget <= 0:
        return False, "Budget amount must be greater than ₹0.00."
    if num_budget > 100_000_000:
        return False, "Budget amount exceeds the allowed maximum."

    return True, "Valid"


# ---------------------------------------------------------------------------
# Transactions CRUD (SQLite)
# ---------------------------------------------------------------------------
def _generate_next_txn_id(conn: sqlite3.Connection) -> str:
    """Create a unique manual Transaction_ID like MAN0001, MAN0002, ..."""
    row = conn.execute("SELECT COALESCE(MAX(id), 0) AS max_id FROM transactions").fetchone()
    next_num = int(row["max_id"]) + 1
    candidate = f"MAN{next_num:04d}"
    while conn.execute("SELECT 1 FROM transactions WHERE transaction_id = ?", (candidate,)).fetchone():
        next_num += 1
        candidate = f"MAN{next_num:04d}"
    return candidate


def add_transaction(
    txn_date: date | str,
    description: str,
    category: str,
    amount: float,
    payment_method: str,
    transaction_type: str,
    db_path: Path = DB_PATH,
) -> Tuple[bool, str]:
    """Insert a validated manual transaction into SQLite."""
    ok, msg = validate_transaction_input(
        txn_date, description, category, amount, payment_method, transaction_type
    )
    if not ok:
        return False, msg

    date_str = txn_date.strftime("%Y-%m-%d") if isinstance(txn_date, (date, datetime)) else str(txn_date).strip()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    clean_desc = str(description).strip()
    clean_amt = round(float(amount), 2)

    try:
        init_db(db_path)
        with get_connection(db_path) as conn:
            txn_id = _generate_next_txn_id(conn)
            conn.execute(
                """
                INSERT INTO transactions
                    (transaction_id, date, description, category, amount, payment_method, transaction_type, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (txn_id, date_str, clean_desc, category, clean_amt, payment_method, transaction_type, now_str, now_str),
            )
            conn.commit()
        return True, f"Transaction '{txn_id}' added successfully."
    except sqlite3.Error as exc:
        return False, f"Failed to add transaction: {exc}"


def update_transaction(
    record_id: int,
    txn_date: date | str,
    description: str,
    category: str,
    amount: float,
    payment_method: str,
    transaction_type: str,
    db_path: Path = DB_PATH,
) -> Tuple[bool, str]:
    """Update an existing manual SQLite transaction."""
    ok, msg = validate_transaction_input(
        txn_date, description, category, amount, payment_method, transaction_type
    )
    if not ok:
        return False, msg

    date_str = txn_date.strftime("%Y-%m-%d") if isinstance(txn_date, (date, datetime)) else str(txn_date).strip()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    clean_desc = str(description).strip()
    clean_amt = round(float(amount), 2)

    try:
        init_db(db_path)
        with get_connection(db_path) as conn:
            cur = conn.execute(
                """
                UPDATE transactions
                SET date = ?, description = ?, category = ?, amount = ?,
                    payment_method = ?, transaction_type = ?, updated_at = ?
                WHERE id = ?
                """,
                (date_str, clean_desc, category, clean_amt, payment_method, transaction_type, now_str, int(record_id)),
            )
            conn.commit()
            if cur.rowcount == 0:
                return False, "Transaction record not found."
        return True, "Transaction updated successfully."
    except sqlite3.Error as exc:
        return False, f"Failed to update transaction: {exc}"


def delete_transaction(record_id: int, db_path: Path = DB_PATH) -> Tuple[bool, str]:
    """Delete a manual SQLite transaction by its internal row ID."""
    try:
        init_db(db_path)
        with get_connection(db_path) as conn:
            cur = conn.execute("DELETE FROM transactions WHERE id = ?", (int(record_id),))
            conn.commit()
            if cur.rowcount == 0:
                return False, "Transaction record not found."
        return True, "Transaction deleted successfully."
    except sqlite3.Error as exc:
        return False, f"Failed to delete transaction: {exc}"


def fetch_manual_transactions(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Return all manual SQLite transactions as a standardized DataFrame."""
    empty_cols = [
        "DB_ID",
        "Transaction_ID",
        "Date",
        "Description",
        "Category",
        "Amount",
        "Payment_Method",
        "Transaction_Type",
        "Source",
    ]
    try:
        init_db(db_path)
        with get_connection(db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, transaction_id, date, description, category, amount,
                       payment_method, transaction_type
                FROM transactions
                ORDER BY date DESC, id DESC
                """
            ).fetchall()
        if not rows:
            return pd.DataFrame(columns=empty_cols)
        data = [dict(row) for row in rows]
        df = pd.DataFrame(data).rename(
            columns={
                "id": "DB_ID",
                "transaction_id": "Transaction_ID",
                "date": "Date",
                "description": "Description",
                "category": "Category",
                "amount": "Amount",
                "payment_method": "Payment_Method",
                "transaction_type": "Transaction_Type",
            }
        )
        df["Source"] = "Manual (SQLite)"
        return add_date_features(df)
    except sqlite3.Error:
        return pd.DataFrame(columns=empty_cols)


# ---------------------------------------------------------------------------
# Budgets CRUD (SQLite)
# ---------------------------------------------------------------------------
def upsert_budget(
    month: str,
    category: str,
    budget_amount: float,
    db_path: Path = DB_PATH,
) -> Tuple[bool, str]:
    """Create or update a category-wise monthly budget in SQLite."""
    ok, msg = validate_budget_input(month, category, budget_amount)
    if not ok:
        return False, msg

    clean_month = str(month).strip()
    clean_amt = round(float(budget_amount), 2)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        init_db(db_path)
        with get_connection(db_path) as conn:
            existing = conn.execute(
                "SELECT id FROM budgets WHERE month = ? AND category = ?",
                (clean_month, category),
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE budgets SET budget_amount = ?, updated_at = ? WHERE id = ?",
                    (clean_amt, now_str, existing["id"]),
                )
                action = "updated"
            else:
                conn.execute(
                    """
                    INSERT INTO budgets (month, category, budget_amount, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (clean_month, category, clean_amt, now_str, now_str),
                )
                action = "saved"
            conn.commit()
        return True, f"Budget for {category} ({clean_month}) {action}: {format_inr(clean_amt)}."
    except sqlite3.Error as exc:
        return False, f"Failed to save budget: {exc}"


def delete_budget(budget_id: int, db_path: Path = DB_PATH) -> Tuple[bool, str]:
    """Delete a budget entry by ID."""
    try:
        init_db(db_path)
        with get_connection(db_path) as conn:
            cur = conn.execute("DELETE FROM budgets WHERE id = ?", (int(budget_id),))
            conn.commit()
            if cur.rowcount == 0:
                return False, "Budget entry not found."
        return True, "Budget deleted successfully."
    except sqlite3.Error as exc:
        return False, f"Failed to delete budget: {exc}"


def fetch_budgets(month: Optional[str] = None, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Fetch all monthly budgets (or filtered for a specific YYYY-MM month)."""
    cols = ["ID", "Month", "Category", "Budget_Amount", "Updated_At"]
    try:
        init_db(db_path)
        with get_connection(db_path) as conn:
            if month:
                rows = conn.execute(
                    """
                    SELECT id, month, category, budget_amount, updated_at
                    FROM budgets
                    WHERE month = ?
                    ORDER BY category ASC
                    """,
                    (month,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, month, category, budget_amount, updated_at
                    FROM budgets
                    ORDER BY month DESC, category ASC
                    """
                ).fetchall()
        if not rows:
            return pd.DataFrame(columns=cols)
        df = pd.DataFrame([dict(r) for r in rows]).rename(
            columns={
                "id": "ID",
                "month": "Month",
                "category": "Category",
                "budget_amount": "Budget_Amount",
                "updated_at": "Updated_At",
            }
        )
        return df
    except sqlite3.Error:
        return pd.DataFrame(columns=cols)


# ---------------------------------------------------------------------------
# Unified Read-Only Dataset Loaders (Base CSV + SQLite Manual Rows)
# ---------------------------------------------------------------------------
def load_csv_safe(csv_path: Path) -> Tuple[Optional[pd.DataFrame], str]:
    """Safely load a CSV file without altering it."""
    if not csv_path.exists():
        return None, f"File not found: {csv_path.name}"
    try:
        df = pd.read_csv(csv_path, encoding="utf-8")
        if df.empty:
            return None, f"CSV file is empty: {csv_path.name}"
        return df, "OK"
    except Exception as exc:  # noqa: BLE001
        return None, f"Failed to read {csv_path.name}: {exc}"


def validate_uploaded_csv(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Validate a user-uploaded CSV dataset before analysis."""
    required = [
        "Transaction_ID",
        "Date",
        "Description",
        "Category",
        "Amount",
        "Payment_Method",
        "Transaction_Type",
    ]
    issues: List[str] = []
    if df is None or df.empty:
        return False, ["Uploaded CSV file is empty."]

    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        issues.append(f"Missing required column(s): {', '.join(missing_cols)}")
        return False, issues

    parsed_dates = pd.to_datetime(df["Date"], errors="coerce")
    bad_dates = int(parsed_dates.isna().sum())
    if bad_dates > 0:
        issues.append(f"{bad_dates} invalid date value(s) detected in 'Date'.")

    amounts = pd.to_numeric(df["Amount"], errors="coerce")
    bad_amts = int(amounts.isna().sum() + (amounts <= 0).sum())
    if bad_amts > 0:
        issues.append(f"{bad_amts} invalid or non-positive value(s) detected in 'Amount'.")

    invalid_types = sorted(set(df["Transaction_Type"].dropna().astype(str).str.strip()) - set(VALID_TRANSACTION_TYPES))
    if invalid_types:
        issues.append(f"Invalid Transaction_Type value(s): {', '.join(invalid_types)}")

    return len(issues) == 0, issues


def load_combined_transactions(
    custom_df: Optional[pd.DataFrame] = None,
    include_sqlite: bool = True,
    db_path: Path = DB_PATH,
) -> Tuple[pd.DataFrame, str]:
    """Return unified transaction DataFrame (base CSV or uploaded CSV + SQLite rows).

    Never modifies dataset/expense_dataset.csv or dataset/processed_expense_dataset.csv.
    """
    frames: List[pd.DataFrame] = []
    source_note_parts: List[str] = []

    if custom_df is not None and not custom_df.empty:
        base_df = add_date_features(custom_df.copy())
        base_df["Source"] = "Uploaded CSV"
        frames.append(base_df)
        source_note_parts.append(f"Uploaded CSV ({len(base_df):,} rows)")
    else:
        proc_df, proc_status = load_csv_safe(PROCESSED_CSV_PATH)
        if proc_df is not None:
            proc_df = add_date_features(proc_df)
            proc_df["Source"] = "Dataset"
            frames.append(proc_df)
            source_note_parts.append(f"Processed Dataset ({len(proc_df):,} rows)")
        else:
            raw_df, raw_status = load_csv_safe(RAW_CSV_PATH)
            if raw_df is not None:
                raw_df = add_date_features(raw_df)
                raw_df["Source"] = "Raw Dataset"
                frames.append(raw_df)
                source_note_parts.append(f"Raw Dataset fallback ({len(raw_df):,} rows)")
            else:
                source_note_parts.append(f"No CSV loaded ({proc_status}; {raw_status})")

    if include_sqlite:
        manual_df = fetch_manual_transactions(db_path=db_path)
        if not manual_df.empty:
            manual_df = manual_df.drop(columns=["DB_ID"], errors="ignore")
            frames.append(manual_df)
            source_note_parts.append(f"SQLite Manual ({len(manual_df):,} rows)")

    if not frames:
        empty_cols = [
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
            "Source",
        ]
        return pd.DataFrame(columns=empty_cols), "No transaction data available."

    common_cols = [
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
        "Source",
    ]
    normalized_frames = []
    for f in frames:
        for c in common_cols:
            if c not in f.columns:
                f[c] = pd.NA
        normalized_frames.append(f[common_cols])

    combined = pd.concat(normalized_frames, ignore_index=True)
    combined = combined.dropna(subset=["Date", "Amount"]).copy()
    combined = combined.sort_values(by=["Date", "Transaction_ID"], kind="mergesort").reset_index(drop=True)
    return combined, " + ".join(source_note_parts)


def get_dataset_metrics(df: pd.DataFrame) -> Dict[str, float]:
    """Compute core KPI metrics from a transaction DataFrame."""
    if df.empty:
        return {
            "total_income": 0.0,
            "total_expenses": 0.0,
            "net_savings": 0.0,
            "savings_rate": 0.0,
            "total_transactions": 0,
            "expense_count": 0,
            "income_count": 0,
            "avg_expense": 0.0,
        }

    income_df = df[df["Transaction_Type"] == "Income"]
    expense_df = df[df["Transaction_Type"] == "Expense"]

    total_income = float(income_df["Amount"].sum())
    total_expenses = float(expense_df["Amount"].sum())
    net_savings = total_income - total_expenses
    savings_rate = (net_savings / total_income * 100.0) if total_income > 0 else 0.0
    avg_expense = float(expense_df["Amount"].mean()) if not expense_df.empty else 0.0

    return {
        "total_income": total_income,
        "total_expenses": total_expenses,
        "net_savings": net_savings,
        "savings_rate": savings_rate,
        "total_transactions": int(len(df)),
        "expense_count": int(len(expense_df)),
        "income_count": int(len(income_df)),
        "avg_expense": avg_expense,
    }

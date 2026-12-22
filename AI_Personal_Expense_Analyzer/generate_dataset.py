"""
AI Personal Expense & Spending Pattern Analyzer
Step 1: Synthetic Dataset Generation & Validation

Generates a realistic, reproducible synthetic personal finance dataset
containing exactly 1,000 transactions (Income & Expense) spanning 12 months,
with amounts in Indian Rupees (INR) and a small set of unusually large expense
records for future ML anomaly detection experiments.

Usage:
    python generate_dataset.py
"""

from __future__ import annotations

import random
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# Configuration (relative paths, fixed seed for reproducibility)
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
TOTAL_RECORDS = 1000
START_DATE = date(2025, 12, 21)  # 12-month window ending 2026-12-20 (365 days)
END_DATE = date(2026, 12, 20)

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = Path("dataset")
OUTPUT_CSV = DATASET_DIR / "expense_dataset.csv"
OUTPUT_INFO = DATASET_DIR / "dataset_info.txt"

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

# ---------------------------------------------------------------------------
# Realistic Synthetic Templates (Indian Personal Finance Context, INR)
# ---------------------------------------------------------------------------
# Format: Category -> list of (description, min_amount, max_amount, method_weights)
# method_weights order: [UPI, Cash, Debit Card, Credit Card, Net Banking]
EXPENSE_TEMPLATES: Dict[str, List[Tuple[str, int, int, List[float]]]] = {
    "Food": [
        ("Chai & Snacks Stall", 40, 180, [0.65, 0.35, 0.0, 0.0, 0.0]),
        ("College Canteen Lunch", 70, 220, [0.60, 0.40, 0.0, 0.0, 0.0]),
        ("Swiggy Food Delivery", 180, 950, [0.55, 0.0, 0.15, 0.30, 0.0]),
        ("Zomato Dinner Order", 220, 1150, [0.55, 0.0, 0.15, 0.30, 0.0]),
        ("Blinkit Grocery Order", 250, 1650, [0.60, 0.0, 0.15, 0.25, 0.0]),
        ("DMart Supermarket Groceries", 450, 2400, [0.35, 0.10, 0.30, 0.25, 0.0]),
        ("Cafe Coffee Day", 160, 650, [0.55, 0.15, 0.15, 0.15, 0.0]),
        ("Local Restaurant Dinner", 350, 1850, [0.45, 0.15, 0.15, 0.25, 0.0]),
        ("Fresh Fruits & Vegetables", 120, 550, [0.50, 0.50, 0.0, 0.0, 0.0]),
        ("Bakery & Breakfast", 90, 420, [0.60, 0.35, 0.05, 0.0, 0.0]),
    ],
    "Shopping": [
        ("Amazon Online Order", 350, 4500, [0.40, 0.0, 0.20, 0.35, 0.05]),
        ("Flipkart Electronics Accessories", 400, 3800, [0.35, 0.0, 0.20, 0.40, 0.05]),
        ("Myntra Apparel Purchase", 600, 4200, [0.35, 0.0, 0.20, 0.40, 0.05]),
        ("Zudio Clothing Store", 499, 2600, [0.45, 0.10, 0.25, 0.20, 0.0]),
        ("Stationery & Notebooks", 120, 750, [0.55, 0.35, 0.10, 0.0, 0.0]),
        ("Footwear Store Purchase", 799, 3600, [0.30, 0.10, 0.30, 0.30, 0.0]),
        ("Personal Care & Toiletries", 220, 1250, [0.50, 0.15, 0.20, 0.15, 0.0]),
        ("Home Essentials & Decor", 350, 2900, [0.35, 0.10, 0.25, 0.30, 0.0]),
        ("Mobile Phone Case & Charger", 299, 1800, [0.55, 0.15, 0.15, 0.15, 0.0]),
    ],
    "Travel": [
        ("Auto Rickshaw Ride", 35, 190, [0.55, 0.45, 0.0, 0.0, 0.0]),
        ("Metro Card Recharge", 200, 1000, [0.65, 0.05, 0.20, 0.10, 0.0]),
        ("Uber Cab Ride", 140, 850, [0.60, 0.0, 0.15, 0.25, 0.0]),
        ("Ola Auto / Mini Ride", 90, 620, [0.65, 0.0, 0.15, 0.20, 0.0]),
        ("Petrol Pump Fuel Refill", 350, 2200, [0.40, 0.15, 0.25, 0.20, 0.0]),
        ("IRCTC Train Ticket", 380, 2650, [0.40, 0.0, 0.20, 0.20, 0.20]),
        ("City Bus Ticket", 25, 120, [0.35, 0.65, 0.0, 0.0, 0.0]),
        ("Intercity Volvo Bus Ticket", 550, 2100, [0.45, 0.0, 0.20, 0.25, 0.10]),
        ("FASTag Toll Recharge", 300, 1200, [0.55, 0.0, 0.20, 0.15, 0.10]),
        ("Two-Wheeler Parking Fee", 20, 100, [0.40, 0.60, 0.0, 0.0, 0.0]),
    ],
    "Education": [
        ("Reference Textbooks Purchase", 350, 2200, [0.35, 0.15, 0.30, 0.20, 0.0]),
        ("Udemy Online Course", 449, 1299, [0.30, 0.0, 0.25, 0.45, 0.0]),
        ("Coursera Certification Fee", 1200, 4200, [0.15, 0.0, 0.25, 0.50, 0.10]),
        ("Photocopy & Lab Printouts", 45, 380, [0.50, 0.50, 0.0, 0.0, 0.0]),
        ("College Exam Registration Fee", 800, 2800, [0.30, 0.0, 0.25, 0.10, 0.35]),
        ("Workshop / Hackathon Fee", 250, 1500, [0.60, 0.0, 0.20, 0.15, 0.05]),
        ("Cloud Lab & Coding Subscription", 400, 1800, [0.20, 0.0, 0.20, 0.55, 0.05]),
        ("Library Membership Renewal", 500, 1500, [0.40, 0.15, 0.25, 0.0, 0.20]),
        ("Project Hardware Components", 300, 2600, [0.45, 0.15, 0.25, 0.15, 0.0]),
    ],
    "Entertainment": [
        ("BookMyShow Movie Tickets", 220, 1150, [0.45, 0.0, 0.20, 0.35, 0.0]),
        ("Netflix Monthly Subscription", 199, 649, [0.30, 0.0, 0.20, 0.50, 0.0]),
        ("Spotify Premium Renewal", 119, 179, [0.55, 0.0, 0.15, 0.30, 0.0]),
        ("YouTube Premium Plan", 149, 299, [0.50, 0.0, 0.20, 0.30, 0.0]),
        ("Gaming Store Purchase", 250, 1950, [0.35, 0.0, 0.20, 0.45, 0.0]),
        ("Bowling / Arcade Outing", 450, 1650, [0.45, 0.10, 0.20, 0.25, 0.0]),
        ("Stand-up Comedy Show Ticket", 499, 1499, [0.45, 0.0, 0.20, 0.35, 0.0]),
        ("Amazon Prime Subscription", 299, 1499, [0.35, 0.0, 0.20, 0.40, 0.05]),
        ("Badminton Court Booking", 300, 900, [0.70, 0.15, 0.10, 0.05, 0.0]),
    ],
    "Healthcare": [
        ("Apollo Pharmacy Medicines", 120, 1450, [0.50, 0.20, 0.15, 0.15, 0.0]),
        ("Doctor Consultation Fee", 300, 1000, [0.45, 0.25, 0.20, 0.10, 0.0]),
        ("Diagnostic Lab Blood Test", 450, 2600, [0.40, 0.05, 0.25, 0.25, 0.05]),
        ("Dental Checkup & Cleaning", 500, 2200, [0.35, 0.15, 0.25, 0.25, 0.0]),
        ("Optical Store / Spectacles", 900, 3800, [0.30, 0.05, 0.30, 0.35, 0.0]),
        ("Vitamins & Supplements", 280, 1650, [0.50, 0.10, 0.20, 0.20, 0.0]),
        ("Local Chemist Purchase", 80, 620, [0.50, 0.45, 0.05, 0.0, 0.0]),
    ],
    "Bills": [
        ("Electricity Bill Payment", 650, 3200, [0.45, 0.0, 0.15, 0.15, 0.25]),
        ("Jio / Airtel Mobile Recharge", 239, 899, [0.70, 0.0, 0.15, 0.15, 0.0]),
        ("LPG Gas Cylinder Refill", 850, 1150, [0.50, 0.20, 0.10, 0.05, 0.15]),
        ("Water Utility Bill", 200, 750, [0.45, 0.0, 0.15, 0.05, 0.35]),
        ("Society Maintenance Charges", 1200, 2800, [0.35, 0.0, 0.15, 0.0, 0.50]),
        ("DTH / Cable TV Recharge", 250, 650, [0.55, 0.0, 0.20, 0.15, 0.10]),
    ],
    "Others": [
        ("Salon / Haircut Service", 150, 900, [0.55, 0.35, 0.10, 0.0, 0.0]),
        ("Laundry & Dry Cleaning", 120, 680, [0.55, 0.40, 0.05, 0.0, 0.0]),
        ("Birthday Gift for Friend", 350, 2200, [0.50, 0.15, 0.20, 0.15, 0.0]),
        ("Charity / Temple Donation", 100, 1500, [0.45, 0.45, 0.0, 0.0, 0.10]),
        ("Courier & Parcel Charges", 80, 550, [0.60, 0.30, 0.10, 0.0, 0.0]),
        ("Miscellaneous Household Item", 120, 1250, [0.50, 0.35, 0.10, 0.05, 0.0]),
        ("Bank SMS / Annual Card Fee", 150, 750, [0.0, 0.0, 0.40, 0.25, 0.35]),
        ("Gym Monthly Membership", 1000, 2800, [0.50, 0.05, 0.25, 0.20, 0.0]),
    ],
}

# Relative frequency weights for regular expense categories
EXPENSE_CATEGORY_WEIGHTS: Dict[str, float] = {
    "Food": 0.30,
    "Travel": 0.18,
    "Shopping": 0.14,
    "Bills": 0.06,
    "Entertainment": 0.10,
    "Education": 0.08,
    "Healthcare": 0.07,
    "Others": 0.07,
}

# Unusually large expense records for future ML anomaly detection (15 records = 1.5%)
ANOMALY_EXPENSES: List[Tuple[str, str, int, int, str]] = [
    ("Emergency Hospitalization Bill", "Healthcare", 48000, 115000, "Credit Card"),
    ("Dental Root Canal & Crown Surgery", "Healthcare", 28000, 46000, "Credit Card"),
    ("MacBook / Laptop Purchase", "Shopping", 68000, 122000, "Credit Card"),
    ("Flagship Smartphone Purchase", "Shopping", 52000, 88000, "Credit Card"),
    ("Home Appliance - Split AC", "Shopping", 36000, 54000, "Debit Card"),
    ("International Flight Booking", "Travel", 42000, 82000, "Credit Card"),
    ("Goa Group Resort & Flight Booking", "Travel", 26000, 45000, "Credit Card"),
    ("Annual College Tuition Fee", "Education", 48000, 96000, "Net Banking"),
    ("Data Science Bootcamp Fee", "Education", 32000, 58000, "Net Banking"),
    ("Family Celebration Banquet Dinner", "Food", 18000, 32000, "Credit Card"),
    ("Annual Vehicle & Health Insurance", "Bills", 24000, 42000, "Net Banking"),
    ("Home Security Deposit Top-Up", "Bills", 30000, 55000, "Net Banking"),
    ("Live Music Festival VIP Pass & Trip", "Entertainment", 19000, 35000, "Credit Card"),
    ("Wedding Gift & Gold Coin Purchase", "Others", 28000, 52000, "Debit Card"),
    ("Laptop Motherboard Replacement", "Others", 22000, 38000, "UPI"),
]

# Occasional (non-monthly) income templates
# Note: All Income transactions use Category="Others" so every row strictly satisfies
# the 8 required valid categories while Transaction_Type identifies "Income".
OCCASIONAL_INCOME_TEMPLATES: List[Tuple[str, int, int, List[float]]] = [
    ("Freelance Web / Data Project", 8000, 28000, [0.30, 0.0, 0.0, 0.0, 0.70]),
    ("Tutoring / Mentoring Fee Received", 3000, 9500, [0.75, 0.15, 0.0, 0.0, 0.10]),
    ("Quarterly Bank Interest Credit", 650, 3200, [0.0, 0.0, 0.0, 0.0, 1.0]),
    ("Shopping Refund Credit", 450, 4800, [0.45, 0.0, 0.25, 0.20, 0.10]),
    ("Credit Card Cashback Reward", 250, 1800, [0.25, 0.0, 0.0, 0.65, 0.10]),
    ("Hackathon / Competition Prize", 5000, 18000, [0.25, 0.0, 0.0, 0.0, 0.75]),
    ("Mutual Fund Dividend Credit", 900, 4200, [0.0, 0.0, 0.0, 0.0, 1.0]),
    ("Sold Used Electronics / Books", 1200, 8500, [0.65, 0.25, 0.0, 0.0, 0.10]),
    ("Family Gift / Festival Money", 2000, 10000, [0.50, 0.35, 0.0, 0.0, 0.15]),
    ("Reimbursement - Travel Claim", 1500, 9000, [0.30, 0.0, 0.0, 0.0, 0.70]),
]


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------
def configure_console_encoding() -> None:
    """Safely configure stdout/stderr to UTF-8 to avoid Windows cp1252 issues."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def random_date_between(rng: random.Random, start: date, end: date) -> date:
    """Return a random date between start and end (inclusive)."""
    delta_days = (end - start).days
    return start + timedelta(days=rng.randint(0, delta_days))


def round_amount(rng: random.Random, low: int, high: int) -> float:
    """Generate a realistic INR amount rounded to 2 decimals or whole rupees."""
    raw = rng.uniform(low, high)
    # Roughly 70% whole-rupee transactions, 30% with paise (realistic UPI/bill amounts)
    if rng.random() < 0.70:
        return float(round(raw))
    return round(raw, 2)


def iter_months(start: date, end: date) -> List[Tuple[int, int]]:
    """List (year, month) tuples covered from start to end."""
    months: List[Tuple[int, int]] = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        months.append((year, month))
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1
    return months


def generate_dataset(seed: int = RANDOM_SEED) -> Tuple[pd.DataFrame, int]:
    """Generate exactly 1,000 realistic synthetic personal finance records.

    Returns:
        Tuple of (DataFrame sorted chronologically, anomaly_count).
    """
    rng = random.Random(seed)
    records: List[Dict[str, object]] = []

    # 1. Fixed monthly income (12 salary/stipend credits + 1 annual bonus = 13)
    #    Cover 12 distinct monthly salary dates within [START_DATE, END_DATE]
    month_list = iter_months(START_DATE, END_DATE)
    # Pick 12 months starting with Jan 2026 .. Dec 2026 so each falls cleanly inside range
    salary_months = [(y, m) for (y, m) in month_list if date(y, m, 1) >= START_DATE][:12]
    for year, month in salary_months:
        pay_day = min(rng.choice([1, 2, 3, 5]), 20 if (year, month) == (2026, 12) else 28)
        pay_date = date(year, month, pay_day)
        salary_amount = float(rng.choice([95000, 98000, 102000, 105000, 110000]))
        records.append(
            {
                "Date": pay_date,
                "Description": "Monthly Salary / Stipend Credit",
                "Category": "Others",
                "Amount": salary_amount,
                "Payment_Method": "Net Banking",
                "Transaction_Type": "Income",
            }
        )

    # Annual performance bonus
    records.append(
        {
            "Date": date(2026, 3, 25),
            "Description": "Annual Performance Bonus Credit",
            "Category": "Others",
            "Amount": float(round(rng.uniform(45000, 65000), -2)),
            "Payment_Method": "Net Banking",
            "Transaction_Type": "Income",
        }
    )

    # 2. Occasional income transactions (57 records -> total 70 Income = 7.0%)
    occasional_income_count = 57
    for _ in range(occasional_income_count):
        desc, low, high, weights = rng.choice(OCCASIONAL_INCOME_TEMPLATES)
        method = rng.choices(VALID_PAYMENT_METHODS, weights=weights, k=1)[0]
        records.append(
            {
                "Date": random_date_between(rng, START_DATE, END_DATE),
                "Description": desc,
                "Category": "Others",
                "Amount": round_amount(rng, low, high),
                "Payment_Method": method,
                "Transaction_Type": "Income",
            }
        )

    # 3. Unusually large anomaly expense records (15 records = 1.5%)
    anomaly_count = len(ANOMALY_EXPENSES)
    for desc, category, low, high, method in ANOMALY_EXPENSES:
        records.append(
            {
                "Date": random_date_between(rng, START_DATE, END_DATE),
                "Description": desc,
                "Category": category,
                "Amount": float(round(rng.uniform(low, high), -2)),
                "Payment_Method": method,
                "Transaction_Type": "Expense",
            }
        )

    # 4. Recurring monthly fixed bills (12 months * 2 = 24 records for realism)
    for year, month in salary_months:
        rent_date = date(year, month, min(rng.randint(3, 7), 20 if (year, month) == (2026, 12) else 28))
        records.append(
            {
                "Date": rent_date,
                "Description": "Monthly Hostel / PG Rent",
                "Category": "Bills",
                "Amount": 9500.0,
                "Payment_Method": rng.choices(["UPI", "Net Banking"], weights=[0.4, 0.6], k=1)[0],
                "Transaction_Type": "Expense",
            }
        )
        wifi_date = date(year, month, min(rng.randint(8, 15), 20 if (year, month) == (2026, 12) else 28))
        records.append(
            {
                "Date": wifi_date,
                "Description": "Broadband Wi-Fi Bill",
                "Category": "Bills",
                "Amount": 943.0,
                "Payment_Method": rng.choices(["UPI", "Credit Card", "Net Banking"], weights=[0.5, 0.25, 0.25], k=1)[0],
                "Transaction_Type": "Expense",
            }
        )

    # 5. Regular daily/discretionary expense records to reach exactly 1,000 rows
    remaining_count = TOTAL_RECORDS - len(records)
    categories = list(EXPENSE_CATEGORY_WEIGHTS.keys())
    cat_weights = list(EXPENSE_CATEGORY_WEIGHTS.values())

    for _ in range(remaining_count):
        category = rng.choices(categories, weights=cat_weights, k=1)[0]
        desc, low, high, method_weights = rng.choice(EXPENSE_TEMPLATES[category])
        method = rng.choices(VALID_PAYMENT_METHODS, weights=method_weights, k=1)[0]
        txn_date = random_date_between(rng, START_DATE, END_DATE)
        amount = round_amount(rng, low, high)

        records.append(
            {
                "Date": txn_date,
                "Description": desc,
                "Category": category,
                "Amount": amount,
                "Payment_Method": method,
                "Transaction_Type": "Expense",
            }
        )

    # Sort chronologically and assign sequential Transaction_IDs
    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(by=["Date", "Transaction_Type", "Category"], kind="mergesort").reset_index(drop=True)
    df.insert(0, "Transaction_ID", [f"TXN{idx:04d}" for idx in range(1, len(df) + 1)])
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
    df["Amount"] = df["Amount"].astype(float).round(2)

    # Ensure exact column order
    df = df[REQUIRED_COLUMNS]
    return df, anomaly_count


def validate_dataset(df: pd.DataFrame) -> List[Tuple[str, bool, str]]:
    """Run all required validation checks on the generated dataset."""
    results: List[Tuple[str, bool, str]] = []

    # Check 0: Required columns
    has_columns = list(df.columns) == REQUIRED_COLUMNS
    results.append(
        (
            "Required columns match",
            has_columns,
            f"Columns: {list(df.columns)}" if has_columns else f"Unexpected columns: {list(df.columns)}",
        )
    )

    # Check 1: Exactly 1,000 records
    row_count = len(df)
    results.append(
        (
            "Exactly 1,000 records",
            row_count == TOTAL_RECORDS,
            f"Found {row_count} records",
        )
    )

    # Check 2: Missing values (nulls or empty/whitespace strings)
    null_count = int(df.isna().sum().sum())
    blank_count = 0
    for col in df.select_dtypes(include=["object", "string"]).columns:
        blank_count += int(df[col].astype(str).str.strip().eq("").sum())
    total_missing = null_count + blank_count
    results.append(
        (
            "No missing or blank values",
            total_missing == 0,
            f"Nulls={null_count}, Blanks={blank_count}",
        )
    )

    # Check 3: Duplicate Transaction_IDs
    dup_count = int(df["Transaction_ID"].duplicated().sum())
    results.append(
        (
            "No duplicate Transaction_IDs",
            dup_count == 0,
            f"Duplicate IDs found: {dup_count}",
        )
    )

    # Check 4: Valid categories
    invalid_cats = sorted(set(df["Category"].dropna()) - set(VALID_CATEGORIES))
    results.append(
        (
            "All categories are valid",
            len(invalid_cats) == 0,
            "All belong to the 8 defined categories" if not invalid_cats else f"Invalid: {invalid_cats}",
        )
    )

    # Check 5: Valid payment methods
    invalid_methods = sorted(set(df["Payment_Method"].dropna()) - set(VALID_PAYMENT_METHODS))
    results.append(
        (
            "All payment methods are valid",
            len(invalid_methods) == 0,
            "All belong to the 5 defined methods" if not invalid_methods else f"Invalid: {invalid_methods}",
        )
    )

    # Check 6: Valid transaction types
    invalid_types = sorted(set(df["Transaction_Type"].dropna()) - set(VALID_TRANSACTION_TYPES))
    results.append(
        (
            "All transaction types are valid",
            len(invalid_types) == 0,
            "All are Income or Expense" if not invalid_types else f"Invalid: {invalid_types}",
        )
    )

    # Check 7: Valid dates
    parsed_dates = pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="coerce")
    invalid_dates = int(parsed_dates.isna().sum())
    if invalid_dates == 0:
        min_d = parsed_dates.min().strftime("%Y-%m-%d")
        max_d = parsed_dates.max().strftime("%Y-%m-%d")
        in_range = (parsed_dates.min().date() >= START_DATE) and (parsed_dates.max().date() <= END_DATE)
        date_ok = in_range
        date_detail = f"Range: {min_d} to {max_d} (all valid)"
    else:
        date_ok = False
        date_detail = f"Invalid dates found: {invalid_dates}"
    results.append(("All dates are valid", date_ok, date_detail))

    # Check 8: Positive numeric transaction amounts
    numeric_amounts = pd.to_numeric(df["Amount"], errors="coerce")
    invalid_amounts = int(numeric_amounts.isna().sum() + (numeric_amounts <= 0).sum())
    if invalid_amounts == 0:
        amt_detail = f"Min=INR {numeric_amounts.min():,.2f}, Max=INR {numeric_amounts.max():,.2f}"
    else:
        amt_detail = f"Non-positive or invalid amounts: {invalid_amounts}"
    results.append(("All amounts are positive", invalid_amounts == 0, amt_detail))

    return results


def build_dataset_info(
    df: pd.DataFrame,
    validation_results: List[Tuple[str, bool, str]],
    anomaly_count: int,
) -> str:
    """Create a comprehensive human-readable dataset_info.txt report."""
    income_df = df[df["Transaction_Type"] == "Income"]
    expense_df = df[df["Transaction_Type"] == "Expense"]

    total_income = float(income_df["Amount"].sum())
    total_expense = float(expense_df["Amount"].sum())
    net_balance = total_income - total_expense

    cat_counts = df["Category"].value_counts()
    pay_counts = df["Payment_Method"].value_counts()

    # Expense summary stats for anomaly awareness
    q1 = float(expense_df["Amount"].quantile(0.25))
    q3 = float(expense_df["Amount"].quantile(0.75))
    iqr = q3 - q1
    iqr_upper = q3 + 1.5 * iqr

    lines = [
        "=" * 70,
        "AI PERSONAL EXPENSE & SPENDING PATTERN ANALYZER",
        "DATASET METADATA & SUMMARY (STEP 1)",
        "=" * 70,
        "",
        "1. GENERAL INFORMATION",
        "-" * 70,
        f"Dataset File           : {OUTPUT_CSV.as_posix()}",
        "Data Type              : 100% Synthetic (No real banking data used)",
        "Currency               : Indian Rupee (INR)",
        f"Random Seed            : {RANDOM_SEED}",
        f"Total Records          : {len(df):,}",
        f"Total Columns          : {len(df.columns)}",
        f"Date Range             : {df['Date'].min()} to {df['Date'].max()}",
        f"Injected Large Outliers: {anomaly_count} unusual expense records (for future ML anomaly detection)",
        "",
        "2. COLUMN DESCRIPTIONS",
        "-" * 70,
        "Transaction_ID   : Unique identifier (TXN0001 to TXN1000, sorted by date)",
        "Date             : Transaction date in YYYY-MM-DD format",
        "Description      : Brief merchant/purpose description",
        "Category         : One of 8 categories (Income rows are categorized under 'Others')",
        "Amount           : Strictly positive transaction amount in INR",
        "Payment_Method   : UPI, Cash, Debit Card, Credit Card, or Net Banking",
        "Transaction_Type : Income or Expense",
        "",
        "3. TRANSACTION TYPE SUMMARY",
        "-" * 70,
        f"Income Transactions    : {len(income_df):,} ({len(income_df) / len(df) * 100:.1f}%)",
        f"Expense Transactions   : {len(expense_df):,} ({len(expense_df) / len(df) * 100:.1f}%)",
        f"Total Income           : INR {total_income:,.2f}",
        f"Total Expenses         : INR {total_expense:,.2f}",
        f"Net Balance (Savings)  : INR {net_balance:,.2f}",
        "",
        "4. CATEGORY-WISE TRANSACTION COUNTS",
        "-" * 70,
    ]

    for category in VALID_CATEGORIES:
        count = int(cat_counts.get(category, 0))
        pct = count / len(df) * 100
        cat_exp_total = float(expense_df[expense_df["Category"] == category]["Amount"].sum())
        lines.append(
            f"{category:<15}: {count:>4} records ({pct:>5.1f}%) | Expense Total: INR {cat_exp_total:>12,.2f}"
        )

    lines.extend(
        [
            "",
            "5. PAYMENT METHOD DISTRIBUTION",
            "-" * 70,
        ]
    )
    for method in VALID_PAYMENT_METHODS:
        count = int(pay_counts.get(method, 0))
        pct = count / len(df) * 100
        lines.append(f"{method:<15}: {count:>4} records ({pct:>5.1f}%)")

    lines.extend(
        [
            "",
            "6. EXPENSE AMOUNT STATISTICS (INR)",
            "-" * 70,
            f"Minimum Expense        : INR {expense_df['Amount'].min():,.2f}",
            f"Median Expense         : INR {expense_df['Amount'].median():,.2f}",
            f"Mean Expense           : INR {expense_df['Amount'].mean():,.2f}",
            f"Maximum Expense        : INR {expense_df['Amount'].max():,.2f}",
            f"Q1 (25th Percentile)   : INR {q1:,.2f}",
            f"Q3 (75th Percentile)   : INR {q3:,.2f}",
            f"IQR Upper Fence        : INR {iqr_upper:,.2f}",
            "",
            "7. DATASET VALIDATION RESULTS",
            "-" * 70,
        ]
    )

    for check_name, passed, detail in validation_results:
        status = "PASS" if passed else "FAIL"
        lines.append(f"[{status}] {check_name:<32} - {detail}")

    lines.extend(
        [
            "",
            "=" * 70,
            "Note: Income transactions are stored under the 'Others' category to",
            "strictly satisfy the 8-category project schema. Filter by",
            "Transaction_Type == 'Expense' before performing expense-only analysis.",
            "=" * 70,
        ]
    )
    return "\n".join(lines) + "\n"


def print_summary(
    df: pd.DataFrame,
    validation_results: List[Tuple[str, bool, str]],
    anomaly_count: int,
) -> None:
    """Display required summaries and validation results to the console."""
    # Ensure clean table display in VS Code terminal without wrapping issues
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    pd.set_option("display.max_colwidth", 36)

    print("=" * 78)
    print("AI PERSONAL EXPENSE & SPENDING PATTERN ANALYZER - STEP 1 OUTPUT")
    print("=" * 78)
    print(f"Saved CSV dataset : {OUTPUT_CSV.as_posix()}")
    print(f"Saved metadata    : {OUTPUT_INFO.as_posix()}")
    print(f"Date range        : {df['Date'].min()} to {df['Date'].max()}")
    print(f"Injected outliers : {anomaly_count} large expense records (for future ML anomaly detection)")

    print("\n--- FIRST 10 RECORDS ---")
    print(df.head(10).to_string(index=False))

    print("\n--- LAST 10 RECORDS ---")
    print(df.tail(10).to_string(index=False))

    print("\n--- CATEGORY-WISE TRANSACTION COUNTS ---")
    cat_counts = df["Category"].value_counts().reindex(VALID_CATEGORIES, fill_value=0)
    for category, count in cat_counts.items():
        print(f"  {category:<15}: {count:>4}")

    income_df = df[df["Transaction_Type"] == "Income"]
    expense_df = df[df["Transaction_Type"] == "Expense"]
    total_income = float(income_df["Amount"].sum())
    total_expense = float(expense_df["Amount"].sum())
    net_balance = total_income - total_expense

    print("\n--- INCOME & EXPENSE COUNTS ---")
    print(f"  Income         : {len(income_df):>4} records")
    print(f"  Expense        : {len(expense_df):>4} records")
    print(f"  Total          : {len(df):>4} records")

    print("\n--- TOTAL INCOME & TOTAL EXPENSES (INR) ---")
    print(f"  Total Income   : INR {total_income:>14,.2f}")
    print(f"  Total Expenses : INR {total_expense:>14,.2f}")
    print(f"  Net Balance    : INR {net_balance:>14,.2f}")

    print("\n--- DATASET VALIDATION RESULTS ---")
    all_passed = True
    for check_name, passed, detail in validation_results:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_passed = False
        print(f"  [{status}] {check_name:<32} | {detail}")

    print("\n" + "=" * 78)
    if all_passed:
        print("SUCCESS: All validation checks passed. Step 1 completed cleanly.")
    else:
        print("WARNING: One or more validation checks failed. Please review above.")
    print("=" * 78)


def main() -> int:
    """Main entry point: generate, validate, save, and display dataset summary."""
    configure_console_encoding()

    try:
        # Resolve relative output paths against the script's directory so the
        # script works reliably regardless of the VS Code terminal cwd.
        csv_path = BASE_DIR / OUTPUT_CSV
        info_path = BASE_DIR / OUTPUT_INFO

        csv_path.parent.mkdir(parents=True, exist_ok=True)

        df, anomaly_count = generate_dataset(seed=RANDOM_SEED)
        validation_results = validate_dataset(df)

        # Save CSV file
        df.to_csv(csv_path, index=False, encoding="utf-8")

        # Save dataset_info.txt report
        info_content = build_dataset_info(df, validation_results, anomaly_count)
        info_path.write_text(info_content, encoding="utf-8")

        # Display console summary
        print_summary(df, validation_results, anomaly_count)

        return 0 if all(passed for _, passed, _ in validation_results) else 1

    except PermissionError as exc:
        print(f"[ERROR] Permission denied while writing output files: {exc}", file=sys.stderr)
        print("Tip: Close expense_dataset.csv if it is open in Excel or another editor.", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"[ERROR] File system error occurred: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - top-level friendly error handler
        print(f"[ERROR] Unexpected error during dataset generation: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

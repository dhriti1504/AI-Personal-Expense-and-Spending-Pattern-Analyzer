"""
AI Insights Page — Data-Driven Spending Insights & Actionable Suggestions.

Generates deterministic, transparent insights strictly from actual project data
(expenses, income, SQLite budgets, and Isolation Forest anomaly outputs).
Does NOT require any paid external AI API and does NOT fabricate statistics.
"""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd
import streamlit as st

from anomaly_detection import load_ml_artifacts, run_inference
from database import ANOMALY_CSV_PATH, fetch_budgets, format_inr, get_dataset_metrics


def _insight_card(title: str, body: str, tone: str = "info") -> None:
    """Render a styled insight callout card."""
    colors = {
        "positive": ("#ecfdf5", "#10b981", "#065f46"),
        "warning": ("#fffbeb", "#f59e0b", "#92400e"),
        "alert": ("#fef2f2", "#ef4444", "#991b1b"),
        "info": ("#eff6ff", "#3b82f6", "#1e3a8a"),
    }
    bg, border, text_color = colors.get(tone, colors["info"])
    st.markdown(
        f"""
        <div style="
            background: {bg};
            border-left: 5px solid {border};
            border-radius: 10px;
            padding: 14px 18px;
            margin-bottom: 12px;
        ">
            <div style="font-weight: 700; color: {text_color}; font-size: 1.0rem; margin-bottom: 4px;">
                {title}
            </div>
            <div style="color: #1e293b; font-size: 0.94rem; line-height: 1.5;">
                {body}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def generate_insights(df: pd.DataFrame) -> Tuple[List[Tuple[str, str, str]], List[str]]:
    """Compute real insights and practical suggestions from the active DataFrame."""
    insights: List[Tuple[str, str, str]] = []
    suggestions: List[str] = []

    expense_df = df[df["Transaction_Type"] == "Expense"].copy()
    metrics = get_dataset_metrics(df)

    if expense_df.empty:
        return [("No Expense Data", "Add or load expense records to generate spending insights.", "info")], []

    # 1. Savings observation
    sav_rate = metrics["savings_rate"]
    net_sav = metrics["net_savings"]
    if sav_rate >= 20.0:
        insights.append(
            (
                "Strong Savings Performance",
                f"Your net savings are <b>{format_inr(net_sav)}</b>, representing a <b>{sav_rate:.2f}%</b> savings rate on total income of {format_inr(metrics['total_income'])}.",
                "positive",
            )
        )
        suggestions.append("Consider directing part of your surplus into recurring savings or low-risk investment goals.")
    elif sav_rate >= 0.0:
        insights.append(
            (
                "Positive but Modest Savings Rate",
                f"Net savings stand at <b>{format_inr(net_sav)}</b> (<b>{sav_rate:.2f}%</b> of income). Expenses consumed <b>{100 - sav_rate:.2f}%</b> of total income.",
                "warning",
            )
        )
        suggestions.append(f"Aim to trim discretionary spending by 5–10% to lift your savings rate above 15% (an extra {format_inr(metrics['total_income'] * 0.10, 0)} saved annually).")
    else:
        insights.append(
            (
                "Spending Exceeds Income",
                f"Total expenses ({format_inr(metrics['total_expenses'])}) exceeded total income ({format_inr(metrics['total_income'])}) by <b>{format_inr(abs(net_sav))}</b>.",
                "alert",
            )
        )
        suggestions.append("Review high-value categories immediately and set strict monthly budgets in the Budget Management page.")

    # 2. Highest & lowest spending category (Expense-only)
    cat_totals = expense_df.groupby("Category")["Amount"].sum().sort_values(ascending=False)
    top_cat = str(cat_totals.index[0])
    top_amt = float(cat_totals.iloc[0])
    top_share = top_amt / metrics["total_expenses"] * 100.0
    low_cat = str(cat_totals.index[-1])
    low_amt = float(cat_totals.iloc[-1])

    insights.append(
        (
            f"Top Spending Category: {top_cat}",
            f"<b>{top_cat}</b> accounts for <b>{format_inr(top_amt)}</b> (<b>{top_share:.1f}%</b> of all expenses), whereas <b>{low_cat}</b> is the lowest at <b>{format_inr(low_amt)}</b>.",
            "info",
        )
    )
    suggestions.append(f"Focusing budget controls on your top category (<b>{top_cat}</b>) will deliver the highest impact on overall savings.")

    # 3. Monthly spending increase or decrease (latest 2 full/available months)
    monthly_exp = expense_df.groupby("Transaction_Month")["Amount"].sum().sort_index()
    if len(monthly_exp) >= 2:
        prev_month = str(monthly_exp.index[-2])
        curr_month = str(monthly_exp.index[-1])
        prev_val = float(monthly_exp.iloc[-2])
        curr_val = float(monthly_exp.iloc[-1])
        diff = curr_val - prev_val
        pct_change = (diff / prev_val * 100.0) if prev_val > 0 else 0.0

        if diff > 0:
            insights.append(
                (
                    f"Monthly Spending Increased ({prev_month} → {curr_month})",
                    f"Expenses rose from <b>{format_inr(prev_val)}</b> in {prev_month} to <b>{format_inr(curr_val)}</b> in {curr_month} (<b>+{pct_change:.1f}%</b>, +{format_inr(diff)}).",
                    "warning",
                )
            )
        else:
            insights.append(
                (
                    f"Monthly Spending Decreased ({prev_month} → {curr_month})",
                    f"Expenses dropped from <b>{format_inr(prev_val)}</b> in {prev_month} to <b>{format_inr(curr_val)}</b> in {curr_month} (<b>{pct_change:.1f}%</b>, {format_inr(abs(diff))} lower).",
                    "positive",
                )
            )

        # Categories with increased spending (latest month vs previous month)
        curr_cat = expense_df[expense_df["Transaction_Month"] == curr_month].groupby("Category")["Amount"].sum()
        prev_cat = expense_df[expense_df["Transaction_Month"] == prev_month].groupby("Category")["Amount"].sum()
        all_cats = sorted(set(curr_cat.index) | set(prev_cat.index))
        increases = []
        for cat in all_cats:
            cv = float(curr_cat.get(cat, 0.0))
            pv = float(prev_cat.get(cat, 0.0))
            if cv > pv and (cv - pv) >= 250.0:
                increases.append((cat, cv - pv, cv, pv))
        increases.sort(key=lambda x: x[1], reverse=True)
        if increases:
            top_inc_text = ", ".join(
                [f"<b>{c}</b> (+{format_inr(d, 0)})" for c, d, _, _ in increases[:4]]
            )
            insights.append(
                (
                    f"Categories With Increased Spending ({curr_month} vs {prev_month})",
                    f"Notable category increases: {top_inc_text}.",
                    "warning",
                )
            )
        else:
            insights.append(
                (
                    f"No Major Category Increases ({curr_month} vs {prev_month})",
                    "No expense category increased by ₹250 or more compared to the previous month.",
                    "positive",
                )
            )

    # 4. Payment method observation
    pm_counts = df["Payment_Method"].value_counts()
    if not pm_counts.empty:
        top_pm = str(pm_counts.index[0])
        top_pm_pct = float(pm_counts.iloc[0] / len(df) * 100.0)
        insights.append(
            (
                f"Primary Payment Method: {top_pm}",
                f"<b>{top_pm}</b> is used in <b>{int(pm_counts.iloc[0]):,}</b> transactions (<b>{top_pm_pct:.1f}%</b> of total activity).",
                "info",
            )
        )

    # 5. Unusual expense observations from Isolation Forest (read-only)
    unusual_df = pd.DataFrame()
    has_extra_sources = (
        "Source" in df.columns
        and bool(df["Source"].isin(["Manual (SQLite)", "Uploaded CSV"]).any())
    )
    if not has_extra_sources and ANOMALY_CSV_PATH.exists():
        anom_df = pd.read_csv(ANOMALY_CSV_PATH, encoding="utf-8")
        unusual_df = anom_df[anom_df["Anomaly_Prediction"] == -1].copy()
    else:
        model, encoder, _ = load_ml_artifacts()
        if model is not None and encoder is not None:
            try:
                inf_df = run_inference(df, model, encoder)
                unusual_df = inf_df[inf_df["Anomaly_Prediction"] == -1].copy()
            except Exception:  # noqa: BLE001
                unusual_df = pd.DataFrame()

    if not unusual_df.empty:
        u_total = float(unusual_df["Amount"].sum())
        u_share = (u_total / metrics["total_expenses"] * 100.0) if metrics["total_expenses"] > 0 else 0.0
        top_u = unusual_df.sort_values("Amount", ascending=False).iloc[0]
        insights.append(
            (
                "Unusual Expense Observations (Isolation Forest)",
                f"The saved ML model flagged <b>{len(unusual_df)}</b> unusual expense records totaling <b>{format_inr(u_total)}</b> "
                f"(<b>{u_share:.1f}%</b> of expense value). Largest flagged transaction: <b>{top_u['Description']}</b> ({format_inr(top_u['Amount'])}). "
                "Remember: unusual does not automatically mean fraud — review each flagged item.",
                "alert",
            )
        )
        suggestions.append("Verify the flagged transactions on the ML Anomaly Detection page to separate planned one-off costs (e.g., tuition/laptop) from avoidable spikes.")

    # 6. Budget utilization insights (from SQLite)
    budgets_df = fetch_budgets()
    if not budgets_df.empty:
        latest_b_month = str(budgets_df["Month"].max())
        b_month_df = budgets_df[budgets_df["Month"] == latest_b_month]
        m_exp_by_cat = (
            expense_df[expense_df["Transaction_Month"] == latest_b_month]
            .groupby("Category")["Amount"]
            .sum()
            .to_dict()
        )
        exceeded = []
        near_limit = []
        for _, b in b_month_df.iterrows():
            cat = str(b["Category"])
            limit = float(b["Budget_Amount"])
            spent = float(m_exp_by_cat.get(cat, 0.0))
            pct = (spent / limit * 100.0) if limit > 0 else 0.0
            if pct > 100.0:
                exceeded.append(f"{cat} ({pct:.0f}%)")
            elif pct >= 80.0:
                near_limit.append(f"{cat} ({pct:.0f}%)")

        if exceeded:
            insights.append(
                (
                    f"Budget Overrun Alert ({latest_b_month})",
                    f"Spending exceeded configured budgets in: <b>{', '.join(exceeded)}</b>.",
                    "alert",
                )
            )
            suggestions.append(f"Reallocate or tighten limits for exceeded budget categories in {latest_b_month}.")
        elif near_limit:
            insights.append(
                (
                    f"Approaching Budget Limits ({latest_b_month})",
                    f"Categories above 80% utilization: <b>{', '.join(near_limit)}</b>.",
                    "warning",
                )
            )
        else:
            insights.append(
                (
                    f"Budgets On Track ({latest_b_month})",
                    f"All {len(b_month_df)} budgeted categories for {latest_b_month} are currently under 80% utilization.",
                    "positive",
                )
            )
    else:
        suggestions.append("Set category-wise monthly limits in **Budget Management** to unlock real-time budget utilization alerts.")

    # Mean vs Median skew note
    mean_exp = float(expense_df["Amount"].mean())
    med_exp = float(expense_df["Amount"].median())
    if mean_exp > med_exp * 1.5:
        insights.append(
            (
                "Spending Distribution Skew",
                f"Average expense (<b>{format_inr(mean_exp)}</b>) is significantly higher than the median (<b>{format_inr(med_exp)}</b>), "
                "confirming that a small number of large purchases pull up overall spending.",
                "info",
            )
        )

    return insights, suggestions


def render(df: pd.DataFrame) -> None:
    """Render the AI Insights page."""
    st.markdown("## AI Spending Insights & Recommendations")
    st.caption(
        "Transparent, data-driven observations generated directly from your actual transactions, "
        "SQLite budgets, and Isolation Forest outputs — no paid external APIs required."
    )

    if df.empty:
        st.warning("No transaction data available to generate insights.")
        return

    insights, suggestions = generate_insights(df)

    st.markdown("### Key Financial Observations")
    for title, body, tone in insights:
        _insight_card(title, body, tone=tone)

    st.markdown("---")
    st.markdown("### Practical Recommendations")
    if suggestions:
        for i, tip in enumerate(suggestions, start=1):
            st.markdown(f"**{i}.** {tip}", unsafe_allow_html=True)
    else:
        st.info("No additional recommendations at this time.")

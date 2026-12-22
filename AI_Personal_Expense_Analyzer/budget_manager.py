"""
Budget Management Page — Category-Wise Monthly Budgets (SQLite).
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from database import (
    VALID_CATEGORIES,
    delete_budget,
    fetch_budgets,
    format_inr,
    upsert_budget,
)


def render(df: pd.DataFrame) -> None:
    """Render the monthly category budget management page."""
    st.markdown("## Budget Management")
    st.caption("Set, edit, and track category-wise monthly budgets stored locally in **SQLite**.")

    available_months = sorted(df["Transaction_Month"].dropna().unique().tolist(), reverse=True) if not df.empty else []
    current_ym = date.today().strftime("%Y-%m")
    if current_ym not in available_months:
        available_months.insert(0, current_ym)

    selected_month = st.selectbox("Select Month to Manage (YYYY-MM)", available_months, index=0)

    # Actual expense spending by category for selected month
    if not df.empty:
        month_exp = df[
            (df["Transaction_Type"] == "Expense")
            & (df["Transaction_Month"] == selected_month)
        ]
        actual_by_cat = month_exp.groupby("Category")["Amount"].sum().to_dict()
    else:
        actual_by_cat = {}

    # Form to Set or Edit a Budget
    with st.expander("Set or Update Monthly Budget", expanded=True):
        with st.form("budget_form"):
            bc1, bc2, bc3 = st.columns([1.2, 1.2, 1.0])
            b_cat = bc1.selectbox("Category", VALID_CATEGORIES)
            default_amt = max(1000.0, round(float(actual_by_cat.get(b_cat, 5000.0)), -2))
            b_amt = bc2.number_input("Monthly Budget Limit (INR)", min_value=1.0, max_value=100_000_000.0, value=default_amt, step=500.0)
            bc3.markdown("<br>", unsafe_allow_html=True)
            save_btn = bc3.form_submit_button("Save Budget", type="primary", use_container_width=True)

            if save_btn:
                ok, msg = upsert_budget(month=selected_month, category=b_cat, budget_amount=b_amt)
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    budgets_df = fetch_budgets(month=selected_month)

    if budgets_df.empty:
        st.info(
            f"No budgets configured yet for **{selected_month}**. "
            "Use the form above to set category-wise limits and track utilization."
        )
        return

    # Build comparison table
    rows = []
    for _, b in budgets_df.iterrows():
        cat = str(b["Category"])
        budget_amt = float(b["Budget_Amount"])
        actual_amt = float(actual_by_cat.get(cat, 0.0))
        remaining = budget_amt - actual_amt
        util_pct = (actual_amt / budget_amt * 100.0) if budget_amt > 0 else 0.0
        rows.append(
            {
                "ID": int(b["ID"]),
                "Category": cat,
                "Budget": budget_amt,
                "Actual": actual_amt,
                "Remaining": remaining,
                "Utilization_Pct": util_pct,
            }
        )
    comp_df = pd.DataFrame(rows)

    total_budget = float(comp_df["Budget"].sum())
    total_actual = float(comp_df["Actual"].sum())
    total_rem = total_budget - total_actual
    exceeded_count = int((comp_df["Actual"] > comp_df["Budget"]).sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Budget", format_inr(total_budget))
    k2.metric("Actual Spending", format_inr(total_actual))
    k3.metric("Remaining Budget", format_inr(total_rem))
    k4.metric("Categories Exceeded", f"{exceeded_count}")

    st.markdown("---")
    st.markdown(f"### Budget Progress — {selected_month}")

    for _, r in comp_df.iterrows():
        cat = r["Category"]
        pct = float(r["Utilization_Pct"])
        rem = float(r["Remaining"])
        budget_amt = float(r["Budget"])
        actual_amt = float(r["Actual"])

        col_info, col_del = st.columns([5.2, 0.8])
        with col_info:
            st.markdown(
                f"**{cat}** — Spent **{format_inr(actual_amt)}** of **{format_inr(budget_amt)}** "
                f"({pct:.1f}% · Remaining: **{format_inr(rem)}**)"
            )
            st.progress(min(1.0, max(0.0, pct / 100.0)))
            if pct > 100.0:
                st.error(f"Budget exceeded for **{cat}** by **{format_inr(abs(rem))}**!")
            elif pct >= 80.0:
                st.warning(f"Approaching budget limit for **{cat}** ({pct:.1f}% used).")
        with col_del:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Delete", key=f"del_budget_{int(r['ID'])}", use_container_width=True):
                ok, msg = delete_budget(int(r["ID"]))
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    # Budget vs Actual Plotly chart
    fig = go.Figure()
    fig.add_trace(go.Bar(x=comp_df["Category"], y=comp_df["Budget"], name="Budget Limit", marker_color="#2563eb"))
    fig.add_trace(go.Bar(x=comp_df["Category"], y=comp_df["Actual"], name="Actual Spending", marker_color="#e11d48"))
    fig.update_layout(
        title=f"Budget vs. Actual Spending ({selected_month})",
        barmode="group",
        xaxis_title="Category",
        yaxis_title="Amount (INR)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=380,
        template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)

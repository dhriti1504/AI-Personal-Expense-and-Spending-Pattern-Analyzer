"""
Spending Analytics Page — Deep-Dive Interactive Analysis with Filters.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from database import format_inr


def render(df: pd.DataFrame) -> None:
    """Render the detailed Spending Analytics page."""
    st.markdown("## Spending Analytics")
    st.caption("Filter by month, category, and transaction type to uncover spending patterns in actual data.")

    if df.empty:
        st.warning("No transaction data available for analysis.")
        return

    # Interactive filter bar
    st.markdown("### Filter Controls")
    fc1, fc2, fc3 = st.columns(3)

    all_months = sorted(df["Transaction_Month"].dropna().unique().tolist())
    all_categories = sorted(df["Category"].dropna().unique().tolist())
    all_types = sorted(df["Transaction_Type"].dropna().unique().tolist())

    sel_months = fc1.multiselect("Month (YYYY-MM)", options=all_months, default=all_months)
    sel_cats = fc2.multiselect("Category", options=all_categories, default=all_categories)
    sel_types = fc3.multiselect("Transaction Type", options=all_types, default=all_types)

    filtered = df[
        df["Transaction_Month"].isin(sel_months)
        & df["Category"].isin(sel_cats)
        & df["Transaction_Type"].isin(sel_types)
    ].copy()

    if filtered.empty:
        st.warning("No records match your selected filters. Please widen your filter selection.")
        return

    expense_df = filtered[filtered["Transaction_Type"] == "Expense"].copy()
    income_df = filtered[filtered["Transaction_Type"] == "Income"].copy()

    # Summary metrics (Expense-only highlights + Avg Daily Spend)
    total_income = float(income_df["Amount"].sum())
    total_expense = float(expense_df["Amount"].sum())
    if not expense_df.empty:
        n_days = max(1, (filtered["Date"].max() - filtered["Date"].min()).days + 1)
        avg_daily = total_expense / n_days
        cat_exp = expense_df.groupby("Category")["Amount"].sum().sort_values(ascending=False)
        highest_cat = f"{cat_exp.index[0]} ({format_inr(cat_exp.iloc[0], 0)})"
        lowest_cat = f"{cat_exp.index[-1]} ({format_inr(cat_exp.iloc[-1], 0)})"
    else:
        avg_daily = 0.0
        highest_cat = "N/A"
        lowest_cat = "N/A"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Filtered Expenses", format_inr(total_expense))
    m2.metric("Average Daily Expense", format_inr(avg_daily))
    m3.metric("Highest Spend Category", highest_cat)
    m4.metric("Lowest Spend Category", lowest_cat)

    st.markdown("---")

    # Row 1: Category-wise spending bar + Monthly spending comparison
    c1, c2 = st.columns(2)
    with c1:
        if not expense_df.empty:
            cat_summary = (
                expense_df.groupby("Category")["Amount"]
                .agg(Count="count", Total="sum", Average="mean", Median="median")
                .sort_values("Total", ascending=False)
                .reset_index()
            )
            fig_cat = px.bar(
                cat_summary,
                x="Category",
                y="Total",
                color="Category",
                title="Category-Wise Spending (Expenses Only)",
                text_auto=".2s",
                color_discrete_sequence=px.colors.qualitative.Vivid,
            )
            fig_cat.update_traces(
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Total: ₹%{y:,.2f}<extra></extra>",
            )
            fig_cat.update_layout(showlegend=False, yaxis_title="Total Expense (INR)", height=380, template="plotly_white")
            st.plotly_chart(fig_cat, use_container_width=True)
        else:
            st.info("Select 'Expense' in Transaction Type to view category-wise spending.")

    with c2:
        months_sel = sorted(filtered["Transaction_Month"].unique().tolist())
        m_exp = expense_df.groupby("Transaction_Month")["Amount"].sum().reindex(months_sel, fill_value=0.0)
        m_inc = income_df.groupby("Transaction_Month")["Amount"].sum().reindex(months_sel, fill_value=0.0)
        m_df = pd.DataFrame({"Month": months_sel, "Income": m_inc.values, "Expense": m_exp.values})

        fig_m = go.Figure()
        fig_m.add_trace(go.Bar(x=m_df["Month"], y=m_df["Income"], name="Income", marker_color="#0d9488"))
        fig_m.add_trace(go.Bar(x=m_df["Month"], y=m_df["Expense"], name="Expenses", marker_color="#f43f5e"))
        fig_m.update_layout(
            title="Income vs. Expense Monthly Comparison",
            barmode="group",
            xaxis_title="Month (YYYY-MM)",
            yaxis_title="Amount (INR)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=380,
            template="plotly_white",
        )
        st.plotly_chart(fig_m, use_container_width=True)

    # Row 2: Payment method analysis + Expense distribution histogram
    c3, c4 = st.columns(2)
    with c3:
        pm_df = (
            filtered.groupby("Payment_Method")["Amount"]
            .agg(Transactions="count", Total="sum")
            .sort_values("Total", ascending=False)
            .reset_index()
        )
        fig_pm = px.bar(
            pm_df,
            x="Payment_Method",
            y="Total",
            color="Payment_Method",
            title="Total Value by Payment Method",
            text_auto=".2s",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_pm.update_traces(
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Total: ₹%{y:,.2f}<extra></extra>",
        )
        fig_pm.update_layout(showlegend=False, yaxis_title="Total Amount (INR)", height=370, template="plotly_white")
        st.plotly_chart(fig_pm, use_container_width=True)

    with c4:
        if not expense_df.empty:
            view_cap = st.checkbox("Zoom into regular expenses (≤ ₹10,000)", value=True)
            hist_data = expense_df[expense_df["Amount"] <= 10000] if view_cap else expense_df
            fig_hist = px.histogram(
                hist_data,
                x="Amount",
                nbins=30,
                title="Expense Amount Distribution",
                color_discrete_sequence=["#2563eb"],
                opacity=0.82,
            )
            fig_hist.update_layout(
                xaxis_title="Expense Amount (INR)",
                yaxis_title="Frequency",
                height=340,
                template="plotly_white",
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.info("No expense rows available for amount distribution.")

    # Row 3: Monthly spending by Category heatmap / stacked bar & Weekday analysis
    if not expense_df.empty:
        c5, c6 = st.columns([1.3, 1.0])
        with c5:
            cat_month = (
                expense_df.groupby(["Transaction_Month", "Category"])["Amount"]
                .sum()
                .reset_index()
            )
            fig_stack = px.bar(
                cat_month,
                x="Transaction_Month",
                y="Amount",
                color="Category",
                title="Monthly Spending Breakdown by Category",
                color_discrete_sequence=px.colors.qualitative.Safe,
            )
            fig_stack.update_layout(
                barmode="stack",
                xaxis_title="Month (YYYY-MM)",
                yaxis_title="Expense Amount (INR)",
                height=380,
                template="plotly_white",
            )
            st.plotly_chart(fig_stack, use_container_width=True)

        with c6:
            day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            dow_df = (
                expense_df.groupby("Day_of_Week")["Amount"]
                .sum()
                .reindex(day_order, fill_value=0.0)
                .reset_index()
            )
            dow_df.columns = ["Day_of_Week", "Total_Expense"]
            fig_dow = px.bar(
                dow_df,
                x="Day_of_Week",
                y="Total_Expense",
                title="Spending by Day of Week",
                color="Total_Expense",
                color_continuous_scale="Teal",
            )
            fig_dow.update_layout(
                coloraxis_showscale=False,
                xaxis_title="Day",
                yaxis_title="Total Expense (INR)",
                height=380,
                template="plotly_white",
            )
            st.plotly_chart(fig_dow, use_container_width=True)

        # Category statistics table
        st.markdown("### Category-Wise Expense Summary Table")
        cat_table = (
            expense_df.groupby("Category")["Amount"]
            .agg(Count="count", Total="sum", Average="mean", Median="median", Max="max")
            .sort_values("Total", ascending=False)
            .reset_index()
        )
        cat_table["Share (%)"] = (cat_table["Total"] / total_expense * 100).round(2)
        for col in ["Total", "Average", "Median", "Max"]:
            cat_table[col] = cat_table[col].apply(format_inr)
        st.dataframe(cat_table, use_container_width=True, hide_index=True)

    # Income vs Expense summary line
    st.caption(f"Filtered Period Totals — Income: **{format_inr(total_income)}** · Expenses: **{format_inr(total_expense)}** · Net: **{format_inr(total_income - total_expense)}**")

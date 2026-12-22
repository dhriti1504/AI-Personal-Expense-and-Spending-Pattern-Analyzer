"""
Dashboard Page — Overview KPIs & Interactive Plotly Visualizations.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from database import format_inr, get_dataset_metrics


def _render_kpi_card(label: str, value: str, sublabel: str, accent: str = "#0f766e") -> None:
    """Render a clean styled KPI metric card."""
    st.markdown(
        f"""
        <div style="
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-top: 4px solid {accent};
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
            margin-bottom: 10px;
        ">
            <div style="font-size: 0.78rem; font-weight: 600; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em;">
                {label}
            </div>
            <div style="font-size: 1.48rem; font-weight: 700; color: #0f172a; margin-top: 6px; line-height: 1.2;">
                {value}
            </div>
            <div style="font-size: 0.78rem; color: #475569; margin-top: 4px;">
                {sublabel}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render(df: pd.DataFrame, data_source_note: str) -> None:
    """Render the main overview dashboard page."""
    st.markdown("## Financial Overview Dashboard")
    st.caption(f"Live metrics computed from actual data · Source: **{data_source_note}**")

    if df.empty:
        st.warning("No transaction data available. Run `python generate_dataset.py` and `python preprocess.py`, or add a transaction in **Expense Management**.")
        return

    metrics = get_dataset_metrics(df)
    expense_df = df[df["Transaction_Type"] == "Expense"].copy()
    income_df = df[df["Transaction_Type"] == "Income"].copy()

    # Optional quick date range banner
    min_date = df["Date"].min().strftime("%d %b %Y")
    max_date = df["Date"].max().strftime("%d %b %Y")
    st.info(f"Active period: **{min_date}** to **{max_date}** ({metrics['expense_count']:,} Expense · {metrics['income_count']:,} Income records)")

    # 6 KPI Cards in two clean rows of 3
    row1 = st.columns(3)
    with row1[0]:
        _render_kpi_card(
            "Total Income",
            format_inr(metrics["total_income"]),
            f"{metrics['income_count']:,} income transactions",
            accent="#0d9488",
        )
    with row1[1]:
        _render_kpi_card(
            "Total Expenses",
            format_inr(metrics["total_expenses"]),
            f"{metrics['expense_count']:,} expense transactions",
            accent="#e11d48",
        )
    with row1[2]:
        sav_accent = "#16a34a" if metrics["net_savings"] >= 0 else "#dc2626"
        _render_kpi_card(
            "Net Savings",
            format_inr(metrics["net_savings"]),
            "Income minus total expenses",
            accent=sav_accent,
        )

    row2 = st.columns(3)
    with row2[0]:
        _render_kpi_card(
            "Savings Rate",
            f"{metrics['savings_rate']:.2f}%",
            "Share of income retained",
            accent="#2563eb",
        )
    with row2[1]:
        _render_kpi_card(
            "Total Transactions",
            f"{metrics['total_transactions']:,}",
            f"{df['Source'].nunique()} data source(s) combined",
            accent="#7c3aed",
        )
    with row2[2]:
        _render_kpi_card(
            "Average Expense",
            format_inr(metrics["avg_expense"]),
            "Mean per expense transaction",
            accent="#d97706",
        )

    st.markdown("---")

    # Prepare monthly summary
    months = sorted(df["Transaction_Month"].dropna().unique())
    m_income = income_df.groupby("Transaction_Month")["Amount"].sum().reindex(months, fill_value=0.0)
    m_expense = expense_df.groupby("Transaction_Month")["Amount"].sum().reindex(months, fill_value=0.0)
    monthly_df = pd.DataFrame(
        {"Month": months, "Income": m_income.values, "Expense": m_expense.values}
    )

    # Chart Row 1: Monthly Income vs Expenses + Category-wise Expense Distribution
    col_left, col_right = st.columns([1.35, 1.0])

    with col_left:
        fig_ie = go.Figure()
        fig_ie.add_trace(
            go.Bar(
                x=monthly_df["Month"],
                y=monthly_df["Income"],
                name="Income",
                marker_color="#0d9488",
                hovertemplate="<b>%{x}</b><br>Income: ₹%{y:,.2f}<extra></extra>",
            )
        )
        fig_ie.add_trace(
            go.Bar(
                x=monthly_df["Month"],
                y=monthly_df["Expense"],
                name="Expenses",
                marker_color="#f43f5e",
                hovertemplate="<b>%{x}</b><br>Expenses: ₹%{y:,.2f}<extra></extra>",
            )
        )
        fig_ie.update_layout(
            title="Monthly Income vs. Expenses",
            barmode="group",
            xaxis_title="Month (YYYY-MM)",
            yaxis_title="Amount (INR)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=55, b=20),
            height=380,
            template="plotly_white",
        )
        st.plotly_chart(fig_ie, use_container_width=True)

    with col_right:
        if not expense_df.empty:
            cat_totals = (
                expense_df.groupby("Category")["Amount"]
                .sum()
                .sort_values(ascending=False)
                .reset_index()
            )
            fig_cat = px.pie(
                cat_totals,
                names="Category",
                values="Amount",
                hole=0.46,
                title="Category-Wise Expense Distribution",
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_cat.update_traces(
                textposition="inside",
                textinfo="percent+label",
                hovertemplate="<b>%{label}</b><br>₹%{value:,.2f} (%{percent})<extra></extra>",
            )
            fig_cat.update_layout(
                showlegend=False,
                margin=dict(l=15, r=15, t=55, b=20),
                height=380,
                template="plotly_white",
            )
            st.plotly_chart(fig_cat, use_container_width=True)
        else:
            st.info("No expense transactions to display category breakdown.")

    # Chart Row 2: Monthly Spending Trend + Payment Method Distribution
    col_l2, col_r2 = st.columns([1.35, 1.0])

    with col_l2:
        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Scatter(
                x=monthly_df["Month"],
                y=monthly_df["Expense"],
                mode="lines+markers",
                name="Monthly Expense",
                line=dict(color="#e11d48", width=3),
                marker=dict(size=7),
                fill="tozeroy",
                fillcolor="rgba(225, 29, 72, 0.08)",
                hovertemplate="<b>%{x}</b><br>Expense: ₹%{y:,.2f}<extra></extra>",
            )
        )
        if not monthly_df.empty:
            mean_val = float(monthly_df["Expense"].mean())
            fig_trend.add_hline(
                y=mean_val,
                line_dash="dash",
                line_color="#475569",
                annotation_text=f"Mean: {format_inr(mean_val, 0)}",
                annotation_position="top right",
            )
        fig_trend.update_layout(
            title="Monthly Spending Trend",
            xaxis_title="Month (YYYY-MM)",
            yaxis_title="Total Expense (INR)",
            margin=dict(l=20, r=20, t=55, b=20),
            height=360,
            template="plotly_white",
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    with col_r2:
        pm_counts = (
            df.groupby("Payment_Method")["Amount"]
            .agg(Transactions="count", Total_Amount="sum")
            .sort_values("Transactions", ascending=False)
            .reset_index()
        )
        fig_pm = px.bar(
            pm_counts,
            x="Payment_Method",
            y="Transactions",
            color="Payment_Method",
            title="Payment Method Distribution (All Transactions)",
            text="Transactions",
            color_discrete_sequence=px.colors.qualitative.Prism,
        )
        fig_pm.update_traces(
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Transactions: %{y}<extra></extra>",
        )
        fig_pm.update_layout(
            showlegend=False,
            xaxis_title="Payment Method",
            yaxis_title="Transaction Count",
            margin=dict(l=20, r=20, t=55, b=20),
            height=360,
            template="plotly_white",
        )
        st.plotly_chart(fig_pm, use_container_width=True)

    # Chart Row 3: Daily Expense Trend
    if not expense_df.empty:
        date_idx = pd.date_range(df["Date"].min(), df["Date"].max(), freq="D")
        daily = (
            expense_df.groupby("Date")["Amount"]
            .sum()
            .reindex(date_idx, fill_value=0.0)
            .reset_index()
        )
        daily.columns = ["Date", "Daily_Expense"]
        daily["Rolling_7D"] = daily["Daily_Expense"].rolling(window=7, min_periods=1).mean()

        fig_daily = go.Figure()
        fig_daily.add_trace(
            go.Scatter(
                x=daily["Date"],
                y=daily["Daily_Expense"],
                mode="lines",
                name="Daily Expense",
                line=dict(color="rgba(37, 99, 235, 0.45)", width=1.2),
                hovertemplate="<b>%{x|%d %b %Y}</b><br>Expense: ₹%{y:,.2f}<extra></extra>",
            )
        )
        fig_daily.add_trace(
            go.Scatter(
                x=daily["Date"],
                y=daily["Rolling_7D"],
                mode="lines",
                name="7-Day Rolling Average",
                line=dict(color="#1e3a8a", width=2.4),
                hovertemplate="<b>%{x|%d %b %Y}</b><br>7-Day Avg: ₹%{y:,.2f}<extra></extra>",
            )
        )
        fig_daily.update_layout(
            title="Daily Expense Trend & 7-Day Rolling Average",
            xaxis_title="Date",
            yaxis_title="Expense Amount (INR)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=55, b=20),
            height=340,
            template="plotly_white",
        )
        st.plotly_chart(fig_daily, use_container_width=True)

    # Recent transactions preview
    st.markdown("### Recent Transactions")
    recent = df.sort_values(by=["Date", "Transaction_ID"], ascending=[False, False]).head(10).copy()
    recent["Date"] = recent["Date"].dt.strftime("%Y-%m-%d")
    recent["Amount (INR)"] = recent["Amount"].apply(format_inr)
    st.dataframe(
        recent[
            [
                "Transaction_ID",
                "Date",
                "Description",
                "Category",
                "Amount (INR)",
                "Payment_Method",
                "Transaction_Type",
                "Source",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

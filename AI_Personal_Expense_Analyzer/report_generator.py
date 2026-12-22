"""
Reports Page & PDF/CSV Report Generator.

Provides downloadable:
  1. Complete expense report (CSV)
  2. Monthly expense report (CSV)
  3. Anomaly detection report (CSV)
  4. Monthly summary report (PDF with financial summaries and charts)
"""

from __future__ import annotations

import io
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd
import streamlit as st

from anomaly_detection import load_ml_artifacts, run_inference
from database import ANOMALY_CSV_PATH, format_inr, format_inr_ascii


def build_monthly_pdf(df: pd.DataFrame, selected_month: str) -> bytes:
    """Generate a clean multi-page PDF summary report using Matplotlib PdfPages."""
    month_df = df[df["Transaction_Month"] == selected_month].copy()
    income_df = month_df[month_df["Transaction_Type"] == "Income"]
    expense_df = month_df[month_df["Transaction_Type"] == "Expense"]

    total_income = float(income_df["Amount"].sum())
    total_expense = float(expense_df["Amount"].sum())
    net_savings = total_income - total_expense
    savings_rate = (net_savings / total_income * 100.0) if total_income > 0 else 0.0
    avg_exp = float(expense_df["Amount"].mean()) if not expense_df.empty else 0.0
    max_exp = float(expense_df["Amount"].max()) if not expense_df.empty else 0.0

    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        # ---------------- Page 1: Executive Summary & Table ----------------
        fig = plt.figure(figsize=(8.5, 11))
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0.06, 0.05, 0.88, 0.90])
        ax.axis("off")

        ax.text(0.0, 0.97, "AI PERSONAL EXPENSE & SPENDING PATTERN ANALYZER", fontsize=13.5, fontweight="bold", color="#0f172a")
        ax.text(0.0, 0.94, f"Monthly Financial Summary Report  |  Period: {selected_month}", fontsize=11, color="#0d9488", fontweight="bold")
        ax.text(0.0, 0.915, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  Synthetic / Local Project Data", fontsize=8.5, color="#64748b")
        ax.plot([0.0, 1.0], [0.90, 0.90], color="#cbd5e1", linewidth=1.2)

        # KPI box lines
        kpis = [
            ("Total Income", format_inr_ascii(total_income), "#0d9488"),
            ("Total Expenses", format_inr_ascii(total_expense), "#e11d48"),
            ("Net Savings", format_inr_ascii(net_savings), "#16a34a" if net_savings >= 0 else "#dc2626"),
            ("Savings Rate", f"{savings_rate:.2f}%", "#2563eb"),
            ("Expense Transactions", f"{len(expense_df):,}", "#475569"),
            ("Average Expense", format_inr_ascii(avg_exp), "#d97706"),
        ]
        for idx, (label, val, color) in enumerate(kpis):
            col_i = idx % 2
            row_i = idx // 2
            x0 = 0.0 + col_i * 0.51
            y0 = 0.80 - row_i * 0.085
            ax.add_patch(plt.Rectangle((x0, y0), 0.47, 0.068, facecolor="#f8fafc", edgecolor=color, linewidth=1.3))
            ax.text(x0 + 0.02, y0 + 0.043, label.upper(), fontsize=7.8, fontweight="bold", color="#64748b")
            ax.text(x0 + 0.02, y0 + 0.015, val, fontsize=11.5, fontweight="bold", color="#0f172a")

        ax.text(0.0, 0.585, "Category-Wise Expense Breakdown", fontsize=11.5, fontweight="bold", color="#0f172a")
        if not expense_df.empty:
            cat_tbl = (
                expense_df.groupby("Category")["Amount"]
                .agg(Count="count", Total="sum", Avg="mean")
                .sort_values("Total", ascending=False)
                .reset_index()
            )
            cat_tbl["Share %"] = (cat_tbl["Total"] / total_expense * 100.0).round(1)
            table_rows = [
                [
                    r["Category"],
                    f"{int(r['Count'])}",
                    format_inr_ascii(r["Total"]),
                    f"{r['Share %']:.1f}%",
                    format_inr_ascii(r["Avg"]),
                ]
                for _, r in cat_tbl.iterrows()
            ]
            tbl = ax.table(
                cellText=table_rows,
                colLabels=["Category", "Count", "Total", "Share", "Average"],
                loc="center",
                bbox=[0.0, 0.29, 1.0, 0.275],
                cellLoc="left",
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(8.5)
            for (r_idx, _c_idx), cell in tbl.get_celld().items():
                if r_idx == 0:
                    cell.set_facecolor("#0f172a")
                    cell.set_text_props(color="white", fontweight="bold")
                elif r_idx % 2 == 0:
                    cell.set_facecolor("#f8fafc")
                cell.set_edgecolor("#cbd5e1")
        else:
            ax.text(0.0, 0.52, "No expense records recorded for this month.", fontsize=9.5, color="#64748b")

        ax.text(0.0, 0.245, "Top 5 Largest Expenses This Month", fontsize=11.5, fontweight="bold", color="#0f172a")
        if not expense_df.empty:
            top5 = expense_df.sort_values("Amount", ascending=False).head(5)
            y_pos = 0.21
            for _, r in top5.iterrows():
                d_str = pd.to_datetime(r["Date"]).strftime("%Y-%m-%d")
                line = f"- {d_str} | {r['Category']:<13} | {format_inr_ascii(r['Amount']):>14} | {str(r['Description'])[:40]}"
                ax.text(0.01, y_pos, line, fontsize=8.4, family="monospace", color="#1e293b")
                y_pos -= 0.028
            ax.text(0.0, 0.045, f"Largest single expense: {format_inr_ascii(max_exp)}", fontsize=8.5, color="#64748b")

        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- Page 2: Visual Charts ----------------
        fig2, (ax_c1, ax_c2) = plt.subplots(2, 1, figsize=(8.5, 10.5))
        fig2.patch.set_facecolor("white")

        if not expense_df.empty:
            cat_sum = expense_df.groupby("Category")["Amount"].sum().sort_values(ascending=True)
            ax_c1.barh(cat_sum.index, cat_sum.values, color="#0d9488", edgecolor="#0f172a", linewidth=0.5)
            ax_c1.set_title(f"Category-Wise Expenses — {selected_month}", fontsize=12, fontweight="bold", pad=10)
            ax_c1.set_xlabel("Amount (INR)")
            ax_c1.grid(axis="x", linestyle="--", alpha=0.5)

            daily_exp = expense_df.groupby(expense_df["Date"].dt.day)["Amount"].sum().sort_index()
            ax_c2.bar(daily_exp.index, daily_exp.values, color="#e11d48", edgecolor="#0f172a", linewidth=0.4)
            ax_c2.set_title(f"Daily Expense Breakdown — {selected_month}", fontsize=12, fontweight="bold", pad=10)
            ax_c2.set_xlabel("Day of Month")
            ax_c2.set_ylabel("Expense Amount (INR)")
            ax_c2.grid(axis="y", linestyle="--", alpha=0.5)
        else:
            ax_c1.text(0.5, 0.5, "No expenses in selected month", ha="center", va="center")
            ax_c2.axis("off")

        fig2.suptitle(f"Visual Spending Summary ({selected_month})", fontsize=14, fontweight="bold", y=0.98)
        fig2.tight_layout(rect=[0, 0.02, 1, 0.95])
        pdf.savefig(fig2)
        plt.close(fig2)

    buffer.seek(0)
    return buffer.getvalue()


def _get_anomaly_export_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return latest anomaly detection CSV DataFrame (live if manual rows exist)."""
    has_extra_sources = (
        "Source" in df.columns
        and bool(df["Source"].isin(["Manual (SQLite)", "Uploaded CSV"]).any())
    )
    if not has_extra_sources and ANOMALY_CSV_PATH.exists():
        return pd.read_csv(ANOMALY_CSV_PATH, encoding="utf-8")

    model, encoder, _ = load_ml_artifacts()
    if model is not None and encoder is not None:
        try:
            inf = run_inference(df, model, encoder)
            inf["Date"] = pd.to_datetime(inf["Date"]).dt.strftime("%Y-%m-%d")
            return inf
        except Exception:  # noqa: BLE001
            pass

    if ANOMALY_CSV_PATH.exists():
        return pd.read_csv(ANOMALY_CSV_PATH, encoding="utf-8")
    return pd.DataFrame()


def render(df: pd.DataFrame) -> None:
    """Render the downloadable CSV & PDF Reports page."""
    st.markdown("## Reports & Exports")
    st.caption("Download clean CSV spreadsheets and a formatted multi-page PDF monthly summary report with charts.")

    if df.empty:
        st.warning("No transaction data available to generate reports.")
        return

    available_months = sorted(df["Transaction_Month"].dropna().unique().tolist(), reverse=True)
    selected_month = st.selectbox("Select Month for Monthly Reports (YYYY-MM)", available_months, index=0)

    # Preview metrics for selected month
    m_df = df[df["Transaction_Month"] == selected_month]
    m_inc = float(m_df.loc[m_df["Transaction_Type"] == "Income", "Amount"].sum())
    m_exp = float(m_df.loc[m_df["Transaction_Type"] == "Expense", "Amount"].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric(f"{selected_month} Income", format_inr(m_inc))
    c2.metric(f"{selected_month} Expenses", format_inr(m_exp))
    c3.metric(f"{selected_month} Net", format_inr(m_inc - m_exp))

    st.markdown("---")
    r1, r2 = st.columns(2)

    # 1. Complete Expense Report CSV
    with r1:
        st.markdown("### 1. Complete Expense Report (CSV)")
        st.write("All Expense transactions combined from the active dataset and SQLite manual entries.")
        complete_exp = df[df["Transaction_Type"] == "Expense"].copy()
        complete_exp["Date"] = pd.to_datetime(complete_exp["Date"]).dt.strftime("%Y-%m-%d")
        st.download_button(
            label=f"Download Complete Expense CSV ({len(complete_exp):,} rows)",
            data=complete_exp.to_csv(index=False).encode("utf-8"),
            file_name="complete_expense_report.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # 2. Monthly Expense Report CSV
    with r2:
        st.markdown(f"### 2. Monthly Expense Report ({selected_month} CSV)")
        st.write(f"All Expense transactions strictly within **{selected_month}**.")
        monthly_exp = m_df[m_df["Transaction_Type"] == "Expense"].copy()
        monthly_exp["Date"] = pd.to_datetime(monthly_exp["Date"]).dt.strftime("%Y-%m-%d")
        st.download_button(
            label=f"Download {selected_month} Expense CSV ({len(monthly_exp):,} rows)",
            data=monthly_exp.to_csv(index=False).encode("utf-8"),
            file_name=f"monthly_expense_report_{selected_month}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.markdown("")
    r3, r4 = st.columns(2)

    # 3. Anomaly Detection Report CSV
    with r3:
        st.markdown("### 3. Anomaly Detection Report (CSV)")
        st.write("Isolation Forest predictions, anomaly scores, and review statuses for expense transactions.")
        anom_df = _get_anomaly_export_df(df)
        if not anom_df.empty:
            st.download_button(
                label=f"Download Anomaly Detection CSV ({len(anom_df):,} rows)",
                data=anom_df.to_csv(index=False).encode("utf-8"),
                file_name="anomaly_detection_report.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.warning("Anomaly detection results unavailable. Run `python ml_model.py` first.")

    # 4. Monthly Summary PDF Report
    with r4:
        st.markdown(f"### 4. Monthly Summary Report ({selected_month} PDF)")
        st.write("Two-page PDF containing KPI cards, category breakdown table, top expenses, and charts.")
        try:
            pdf_bytes = build_monthly_pdf(df, selected_month)
            st.download_button(
                label=f"Download {selected_month} Summary PDF",
                data=pdf_bytes,
                file_name=f"monthly_summary_report_{selected_month}.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not generate PDF report: {exc}")

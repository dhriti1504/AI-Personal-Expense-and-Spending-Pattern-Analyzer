"""
AI Personal Expense & Spending Pattern Analyzer
Step 4: Main Streamlit Web Application Entry Point

Run manually in VS Code terminal:
    streamlit run app.py

Opens at: http://localhost:8501
"""

from __future__ import annotations

import streamlit as st

import ai_insights
import anomaly_detection
import budget_manager
import dashboard
import dataset_explorer
import expense_manager
import report_generator
import spending_analytics
from database import init_db, load_combined_transactions


def apply_custom_theme() -> None:
    """Apply clean, modern finance dashboard CSS styling."""
    st.markdown(
        """
        <style>
            .stApp {
                background-color: #f8fafc;
            }
            section[data-testid="stSidebar"] {
                background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
                color: #f8fafc;
            }
            section[data-testid="stSidebar"] * {
                color: #e2e8f0;
            }
            section[data-testid="stSidebar"] .stRadio label:hover {
                color: #2dd4bf !important;
            }
            .brand-box {
                background: rgba(13, 148, 136, 0.16);
                border: 1px solid rgba(45, 212, 191, 0.35);
                border-radius: 12px;
                padding: 14px 14px;
                margin-bottom: 16px;
            }
            .brand-title {
                font-size: 1.08rem;
                font-weight: 700;
                color: #ffffff !important;
                line-height: 1.25;
                margin-bottom: 4px;
            }
            .brand-sub {
                font-size: 0.78rem;
                color: #99f6e4 !important;
            }
            .main-banner {
                background: linear-gradient(135deg, #0f172a 0%, #0f766e 100%);
                color: #ffffff;
                padding: 18px 24px;
                border-radius: 14px;
                margin-bottom: 18px;
                box-shadow: 0 4px 14px rgba(15, 23, 42, 0.12);
            }
            .main-banner h1 {
                font-size: 1.55rem;
                margin: 0;
                color: #ffffff;
                font-weight: 700;
            }
            .main-banner p {
                font-size: 0.88rem;
                margin: 4px 0 0 0;
                color: #ccfbf1;
            }
            div[data-testid="stMetric"] {
                background-color: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 10px;
                padding: 12px 14px;
                box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Configure Streamlit app, initialize SQLite, and route sidebar navigation."""
    st.set_page_config(
        page_title="AI Personal Expense & Spending Pattern Analyzer",
        page_icon="₹",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_custom_theme()

    # Initialize local SQLite database safely
    db_ok, db_msg = init_db()
    if not db_ok:
        st.error(db_msg)

    # Track optional uploaded CSV across pages
    if "custom_dataset" not in st.session_state:
        st.session_state["custom_dataset"] = None
    if "custom_dataset_name" not in st.session_state:
        st.session_state["custom_dataset_name"] = None

    # Sidebar Navigation
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-box">
                <div class="brand-title">AI Personal Expense &amp; Spending Pattern Analyzer</div>
                <div class="brand-sub">Python · ML (Isolation Forest) · SQLite · Streamlit</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        pages = [
            "Dashboard",
            "Expense Management",
            "Dataset Explorer",
            "Spending Analytics",
            "ML Anomaly Detection",
            "Budget Management",
            "AI Insights",
            "Reports & Exports",
        ]
        selected_page = st.radio("Navigation", pages, index=0)

        st.markdown("---")
        if st.session_state["custom_dataset"] is not None:
            st.caption(f"Active CSV: {st.session_state['custom_dataset_name']}")
            if st.button("Use Default Dataset", use_container_width=True):
                st.session_state["custom_dataset"] = None
                st.session_state["custom_dataset_name"] = None
                st.rerun()
        else:
            st.caption("Active CSV: Project Dataset (Read-Only)")

        st.caption("Manual entries & budgets are stored separately in local SQLite (`data/expense_analyzer.db`).")

    # Top application banner
    st.markdown(
        """
        <div class="main-banner">
            <h1>AI Personal Expense &amp; Spending Pattern Analyzer</h1>
            <p>Interactive personal finance dashboard, spending analytics, SQLite budget tracking &amp; Isolation Forest anomaly detection</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Load combined transaction data (base/uploaded CSV + manual SQLite entries)
    combined_df, source_note = load_combined_transactions(
        custom_df=st.session_state.get("custom_dataset"),
        include_sqlite=True,
    )

    # Page Routing
    if selected_page == "Dashboard":
        dashboard.render(combined_df, source_note)
    elif selected_page == "Expense Management":
        expense_manager.render()
    elif selected_page == "Dataset Explorer":
        dataset_explorer.render()
    elif selected_page == "Spending Analytics":
        spending_analytics.render(combined_df)
    elif selected_page == "ML Anomaly Detection":
        anomaly_detection.render(combined_df)
    elif selected_page == "Budget Management":
        budget_manager.render(combined_df)
    elif selected_page == "AI Insights":
        ai_insights.render(combined_df)
    elif selected_page == "Reports & Exports":
        report_generator.render(combined_df)

    # Footer
    st.markdown("---")
    st.caption(
        "AI Personal Expense & Spending Pattern Analyzer · College ML Project · "
        "Synthetic data only — no real banking credentials or external paid AI APIs used."
    )


if __name__ == "__main__":
    main()

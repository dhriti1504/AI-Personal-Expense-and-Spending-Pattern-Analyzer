"""
Machine Learning Anomaly Detection Page.

Reuses the existing trained Isolation Forest model and fitted preprocessing
encoder saved in Step 3 WITHOUT retraining or modifying model files:
  - models/isolation_forest_model.pkl
  - models/feature_encoder.pkl
  - output/anomaly_detection_results.csv (cached baseline reference)
"""

from __future__ import annotations

from datetime import date
from typing import Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from database import (
    ANOMALY_CSV_PATH,
    ENCODER_PATH,
    ML_FEATURE_COLUMNS,
    MODEL_PATH,
    VALID_CATEGORIES,
    VALID_PAYMENT_METHODS,
    add_date_features,
    format_inr,
)


def load_ml_artifacts() -> Tuple[Optional[object], Optional[object], str]:
    """Load the saved Step 3 Isolation Forest model and encoder (read-only)."""
    if not MODEL_PATH.exists() or not ENCODER_PATH.exists():
        missing = []
        if not MODEL_PATH.exists():
            missing.append("models/isolation_forest_model.pkl")
        if not ENCODER_PATH.exists():
            missing.append("models/feature_encoder.pkl")
        return None, None, f"Missing ML artifact(s): {', '.join(missing)}"

    try:
        model = joblib.load(MODEL_PATH)
        encoder = joblib.load(ENCODER_PATH)
        return model, encoder, "OK"
    except Exception as exc:  # noqa: BLE001
        return None, None, f"Failed to load saved ML model files: {exc}"


def run_inference(df: pd.DataFrame, model: object, encoder: object) -> pd.DataFrame:
    """Run read-only anomaly detection on Expense records using exact ml_model.py features."""
    expense_df = df[df["Transaction_Type"] == "Expense"].copy()
    if expense_df.empty:
        return pd.DataFrame()

    expense_df = add_date_features(expense_df)
    expense_df = expense_df.dropna(subset=["Date", "Amount"]).copy()
    expense_df = expense_df[expense_df["Amount"] > 0].copy()

    # Ensure exact feature order matching ml_model.py
    X = expense_df[ML_FEATURE_COLUMNS].copy()
    for col in ["Amount", "Month", "Day", "Is_Weekend"]:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    for col in ["Day_of_Week", "Category", "Payment_Method"]:
        X[col] = X[col].astype(str).str.strip()

    X_encoded = encoder.transform(X)  # type: ignore[attr-defined]
    preds = model.predict(X_encoded)  # type: ignore[attr-defined]
    scores = model.decision_function(X_encoded)  # type: ignore[attr-defined]

    results = expense_df[
        ["Transaction_ID", "Date", "Description", "Category", "Amount", "Payment_Method"]
    ].copy()
    if "Source" in expense_df.columns:
        results["Source"] = expense_df["Source"].values
    else:
        results["Source"] = "Dataset"
    results["Anomaly_Prediction"] = preds.astype(int)
    results["Anomaly_Score"] = np.round(scores, 6)
    results["Transaction_Status"] = np.where(
        results["Anomaly_Prediction"] == -1,
        "Unusual Transaction",
        "Normal Transaction",
    )
    return results.sort_values(by=["Date", "Transaction_ID"], kind="mergesort").reset_index(drop=True)


def render(df: pd.DataFrame) -> None:
    """Render the ML Anomaly Detection page."""
    st.markdown("## Machine Learning Anomaly Detection (Isolation Forest)")
    st.caption(
        "Powered by your saved Step 3 Scikit-learn **Isolation Forest** model "
        "(`models/isolation_forest_model.pkl`) and encoder (`models/feature_encoder.pkl`). "
        "Models are reused in read-only mode — never overwritten."
    )

    st.info(
        "**Important Explanation:** An **Unusual Transaction** is **not necessarily fraud**. "
        "It simply means the transaction differs significantly from the learned spending patterns "
        "(e.g., a laptop purchase, tuition fee, emergency medical bill, or large recurring rent) "
        "and **should be reviewed by a human**."
    )

    model, encoder, status_msg = load_ml_artifacts()
    if model is None or encoder is None:
        st.warning(status_msg)
        st.markdown(
            "To generate the trained model files, run Step 3 in VS Code:\n"
            "```powershell\npython ml_model.py\n```"
        )
        # Fallback gracefully to precomputed CSV if it exists
        if ANOMALY_CSV_PATH.exists():
            st.markdown("Showing previously saved predictions from `output/anomaly_detection_results.csv`:")
            fallback_df = pd.read_csv(ANOMALY_CSV_PATH, encoding="utf-8")
            fallback_df["Date"] = pd.to_datetime(fallback_df["Date"], errors="coerce")
            _display_results(fallback_df, source_label="Cached output/anomaly_detection_results.csv")
        return

    # Decide whether to run live inference on combined dataset (includes manual SQLite/uploaded rows)
    has_extra_sources = (
        "Source" in df.columns
        and bool(df["Source"].isin(["Manual (SQLite)", "Uploaded CSV"]).any())
    )
    if not has_extra_sources and ANOMALY_CSV_PATH.exists():
        results_df = pd.read_csv(ANOMALY_CSV_PATH, encoding="utf-8")
        results_df["Date"] = pd.to_datetime(results_df["Date"], errors="coerce")
        results_df["Source"] = "Dataset"
        source_label = "Precomputed Step 3 Results (output/anomaly_detection_results.csv)"
    else:
        try:
            results_df = run_inference(df, model, encoder)
            source_label = "Live Inference via Saved Isolation Forest Model"
        except Exception as exc:  # noqa: BLE001
            st.error(f"Error running anomaly detection inference: {exc}")
            return

    if results_df.empty:
        st.warning("No Expense transactions found to analyse (Income transactions are excluded).")
        return

    _display_results(results_df, source_label=source_label)

    # Handy real-time single transaction tester (uses the exact saved model + encoder)
    st.markdown("---")
    st.markdown("### Check a Single Hypothetical Expense")
    st.caption("Test how the saved Isolation Forest model scores any new expense (does not save it to the database).")
    with st.form("single_anomaly_check"):
        c1, c2, c3, c4 = st.columns(4)
        test_date = c1.date_input("Date", value=date.today())
        test_cat = c2.selectbox("Category", VALID_CATEGORIES, index=1)
        test_amt = c3.number_input("Amount (INR)", min_value=1.0, max_value=100_000_000.0, value=45000.0, step=500.0)
        test_pm = c4.selectbox("Payment Method", VALID_PAYMENT_METHODS, index=3)
        check_btn = st.form_submit_button("Analyze Transaction", type="primary")

        if check_btn:
            try:
                sample = pd.DataFrame(
                    [
                        {
                            "Amount": float(test_amt),
                            "Month": int(test_date.month),
                            "Day": int(test_date.day),
                            "Is_Weekend": 1 if test_date.weekday() >= 5 else 0,
                            "Day_of_Week": test_date.strftime("%A"),
                            "Category": test_cat,
                            "Payment_Method": test_pm,
                        }
                    ]
                )[ML_FEATURE_COLUMNS]
                X_one = encoder.transform(sample)
                pred = int(model.predict(X_one)[0])
                score = float(model.decision_function(X_one)[0])
                if pred == -1:
                    st.error(
                        f"**Result: Unusual Transaction** (Prediction = `-1`, Anomaly Score = `{score:.4f}`). "
                        "This expense differs from typical patterns and warrants human review."
                    )
                else:
                    st.success(
                        f"**Result: Normal Transaction** (Prediction = `1`, Anomaly Score = `{score:.4f}`). "
                        "This expense aligns with typical spending patterns."
                    )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not score transaction: {exc}")


def _display_results(results_df: pd.DataFrame, source_label: str) -> None:
    """Display anomaly KPIs, interactive charts, unusual table, and download button."""
    total_exp = len(results_df)
    normal_df = results_df[results_df["Anomaly_Prediction"] == 1]
    unusual_df = results_df[results_df["Anomaly_Prediction"] == -1].sort_values(
        by=["Anomaly_Score", "Amount"], ascending=[True, False]
    )
    anomaly_pct = (len(unusual_df) / total_exp * 100.0) if total_exp > 0 else 0.0

    st.caption(f"Source: **{source_label}** · Income transactions excluded from anomaly detection.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Expenses Analysed", f"{total_exp:,}")
    m2.metric("Normal Transactions", f"{len(normal_df):,}")
    m3.metric("Unusual Transactions", f"{len(unusual_df):,}")
    m4.metric("Anomaly Percentage", f"{anomaly_pct:.2f}%")

    # Interactive Charts
    col_scatter, col_hist = st.columns([1.35, 1.0])
    with col_scatter:
        fig_sc = go.Figure()
        fig_sc.add_trace(
            go.Scatter(
                x=normal_df["Date"],
                y=normal_df["Amount"],
                mode="markers",
                name=f"Normal ({len(normal_df)})",
                marker=dict(color="#0d9488", size=6, opacity=0.55),
                text=normal_df["Description"],
                hovertemplate="<b>%{text}</b><br>Date: %{x|%Y-%m-%d}<br>Amount: ₹%{y:,.2f}<extra></extra>",
            )
        )
        fig_sc.add_trace(
            go.Scatter(
                x=unusual_df["Date"],
                y=unusual_df["Amount"],
                mode="markers",
                name=f"Unusual ({len(unusual_df)})",
                marker=dict(color="#e11d48", size=10, symbol="diamond", line=dict(color="#0f172a", width=0.8)),
                text=unusual_df["Description"],
                hovertemplate="<b>%{text}</b><br>Date: %{x|%Y-%m-%d}<br>Amount: ₹%{y:,.2f}<extra></extra>",
            )
        )
        fig_sc.update_layout(
            title="Normal vs. Unusual Expenses Over Time",
            xaxis_title="Date",
            yaxis_title="Expense Amount (INR)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=380,
            template="plotly_white",
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    with col_hist:
        fig_score = px.histogram(
            results_df,
            x="Anomaly_Score",
            color="Transaction_Status",
            nbins=32,
            title="Anomaly Score Distribution",
            color_discrete_map={
                "Normal Transaction": "#0d9488",
                "Unusual Transaction": "#e11d48",
            },
            barmode="overlay",
            opacity=0.78,
        )
        fig_score.add_vline(x=0.0, line_dash="dash", line_color="#1e293b", annotation_text="Boundary (0.0)")
        fig_score.update_layout(
            xaxis_title="Anomaly Score (Lower = More Unusual)",
            yaxis_title="Count",
            legend_title="",
            height=380,
            template="plotly_white",
        )
        st.plotly_chart(fig_score, use_container_width=True)

    # Category-wise unusual spending chart
    if not unusual_df.empty:
        col_c1, col_c2 = st.columns([1.0, 1.2])
        with col_c1:
            cat_unusual = (
                unusual_df.groupby("Category")["Amount"]
                .agg(Count="count", Total="sum")
                .sort_values("Count", ascending=True)
                .reset_index()
            )
            fig_uc = px.bar(
                cat_unusual,
                x="Count",
                y="Category",
                orientation="h",
                title="Unusual Transactions by Category (Count)",
                text="Count",
                color_discrete_sequence=["#f97316"],
            )
            fig_uc.update_traces(textposition="outside")
            fig_uc.update_layout(height=340, template="plotly_white")
            st.plotly_chart(fig_uc, use_container_width=True)

        with col_c2:
            cat_amt = cat_unusual.sort_values("Total", ascending=False)
            fig_ua = px.bar(
                cat_amt,
                x="Category",
                y="Total",
                title="Unusual Spending Amount by Category (INR)",
                text_auto=".2s",
                color_discrete_sequence=["#e11d48"],
            )
            fig_ua.update_traces(textposition="outside")
            fig_ua.update_layout(yaxis_title="Total Amount (INR)", height=340, template="plotly_white")
            st.plotly_chart(fig_ua, use_container_width=True)

        st.markdown("### Detected Unusual Transactions (Sorted by Most Anomalous First)")
        show_u = unusual_df.copy()
        show_u["Date"] = pd.to_datetime(show_u["Date"]).dt.strftime("%Y-%m-%d")
        show_u["Amount (INR)"] = show_u["Amount"].apply(format_inr)
        st.dataframe(
            show_u[
                [
                    "Transaction_ID",
                    "Date",
                    "Description",
                    "Category",
                    "Amount (INR)",
                    "Payment_Method",
                    "Anomaly_Score",
                    "Transaction_Status",
                ]
            ],
            use_container_width=True,
            hide_index=True,
            height=340,
        )

    # Download button for full anomaly results CSV
    download_df = results_df.copy()
    download_df["Date"] = pd.to_datetime(download_df["Date"]).dt.strftime("%Y-%m-%d")
    dl_cols = [
        "Transaction_ID",
        "Date",
        "Description",
        "Category",
        "Amount",
        "Payment_Method",
        "Anomaly_Prediction",
        "Anomaly_Score",
        "Transaction_Status",
    ]
    st.download_button(
        label="Download Anomaly Detection Results (CSV)",
        data=download_df[dl_cols].to_csv(index=False).encode("utf-8"),
        file_name="anomaly_detection_results.csv",
        mime="text/csv",
    )

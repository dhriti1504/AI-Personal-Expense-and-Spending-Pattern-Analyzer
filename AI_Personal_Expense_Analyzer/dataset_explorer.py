"""
Dataset Explorer Page — Inspect Original, Processed & Uploaded CSV Datasets.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database import (
    PROCESSED_CSV_PATH,
    RAW_CSV_PATH,
    add_date_features,
    format_inr,
    load_csv_safe,
    validate_uploaded_csv,
)


def _display_dataset_inspection(df: pd.DataFrame, title: str, key_prefix: str) -> None:
    """Display dimensions, schema, missing values, stats, and interactive filters."""
    st.markdown(f"### {title}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", f"{df.shape[1]}")
    c3.metric("Missing Values", f"{int(df.isna().sum().sum()):,}")
    c4.metric("Duplicate Rows", f"{int(df.duplicated().sum()):,}")

    with st.expander("Column Names, Data Types & Missing Values", expanded=False):
        schema_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Data Type": [str(t) for t in df.dtypes],
                "Non-Null Count": [int(df[c].notna().sum()) for c in df.columns],
                "Missing Count": [int(df[c].isna().sum()) for c in df.columns],
            }
        )
        st.dataframe(schema_df, use_container_width=True, hide_index=True)

    with st.expander("Statistical Summary (Numerical Columns)", expanded=False):
        num_df = df.select_dtypes(include="number")
        if not num_df.empty:
            st.dataframe(num_df.describe().round(2), use_container_width=True)
        else:
            st.info("No numeric columns available.")

    # Interactive category & date filters
    work_df = df.copy()
    has_date = "Date" in work_df.columns
    if has_date:
        work_df["Date_Parsed"] = pd.to_datetime(work_df["Date"], errors="coerce")

    st.markdown("#### Filter Records")
    fc1, fc2, fc3 = st.columns(3)

    if "Category" in work_df.columns:
        cats = sorted(work_df["Category"].dropna().astype(str).unique().tolist())
        selected_cats = fc1.multiselect(
            "Filter by Category",
            options=cats,
            default=cats,
            key=f"{key_prefix}_cats",
        )
        work_df = work_df[work_df["Category"].astype(str).isin(selected_cats)]

    if "Transaction_Type" in work_df.columns:
        types = sorted(work_df["Transaction_Type"].dropna().astype(str).unique().tolist())
        selected_types = fc2.multiselect(
            "Filter by Type",
            options=types,
            default=types,
            key=f"{key_prefix}_types",
        )
        work_df = work_df[work_df["Transaction_Type"].astype(str).isin(selected_types)]

    if has_date and work_df["Date_Parsed"].notna().any():
        min_d = work_df["Date_Parsed"].min().date()
        max_d = work_df["Date_Parsed"].max().date()
        date_range = fc3.date_input(
            "Filter by Date Range",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
            key=f"{key_prefix}_dates",
        )
        if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
            start_d, end_d = date_range
            work_df = work_df[
                (work_df["Date_Parsed"].dt.date >= start_d)
                & (work_df["Date_Parsed"].dt.date <= end_d)
            ]

    display_df = work_df.drop(columns=["Date_Parsed"], errors="ignore").copy()
    st.caption(f"Showing **{len(display_df):,}** of **{len(df):,}** records.")

    if "Amount" in display_df.columns:
        total_amt = float(pd.to_numeric(display_df["Amount"], errors="coerce").sum())
        st.caption(f"Sum of `Amount` in current view: **{format_inr(total_amt)}**")

    st.dataframe(display_df, use_container_width=True, hide_index=True, height=380)

    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered View (CSV)",
        data=csv_bytes,
        file_name=f"{key_prefix}_filtered.csv",
        mime="text/csv",
        key=f"{key_prefix}_dl",
    )


def render() -> None:
    """Render the Dataset Explorer page."""
    st.markdown("## Dataset Explorer")
    st.caption("Inspect the untouched original dataset, the processed dataset, or upload your own CSV for validation and analysis.")

    tab_raw, tab_proc, tab_upload = st.tabs(
        ["Original Dataset", "Processed Dataset", "Upload Custom CSV"]
    )

    with tab_raw:
        raw_df, raw_msg = load_csv_safe(RAW_CSV_PATH)
        if raw_df is None:
            st.error(f"Could not load original dataset (`dataset/expense_dataset.csv`): {raw_msg}")
            st.info("Run `python generate_dataset.py` in VS Code to generate it.")
        else:
            _display_dataset_inspection(raw_df, "Original Synthetic Dataset (Read-Only)", "raw")

    with tab_proc:
        proc_df, proc_msg = load_csv_safe(PROCESSED_CSV_PATH)
        if proc_df is None:
            st.error(f"Could not load processed dataset (`dataset/processed_expense_dataset.csv`): {proc_msg}")
            st.info("Run `python preprocess.py` in VS Code to generate it.")
        else:
            _display_dataset_inspection(proc_df, "Processed Dataset with Engineered Features", "proc")

    with tab_upload:
        st.markdown("### Upload Your Own Transaction CSV")
        st.markdown(
            "Required columns: `Transaction_ID`, `Date` (`YYYY-MM-DD`), `Description`, "
            "`Category`, `Amount` (positive numeric), `Payment_Method`, `Transaction_Type` (`Income` or `Expense`)."
        )

        if st.session_state.get("custom_dataset") is not None:
            st.success(f"A custom uploaded CSV is currently active across the dashboard ({len(st.session_state['custom_dataset']):,} rows).")
            if st.button("Reset to Default Project Dataset"):
                st.session_state["custom_dataset"] = None
                st.session_state["custom_dataset_name"] = None
                st.rerun()

        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
        if uploaded_file is not None:
            try:
                user_df = pd.read_csv(uploaded_file, encoding="utf-8")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Failed to parse uploaded CSV file: {exc}")
                return

            is_valid, issues = validate_uploaded_csv(user_df)
            if not is_valid:
                st.error("Uploaded CSV failed validation:")
                for issue in issues:
                    st.markdown(f"- {issue}")
                return

            st.success("Uploaded CSV passed all validation checks!")
            user_df_feat = add_date_features(user_df)

            if st.button("Use This Uploaded CSV Across All App Pages", type="primary"):
                st.session_state["custom_dataset"] = user_df_feat
                st.session_state["custom_dataset_name"] = uploaded_file.name
                st.success(f"'{uploaded_file.name}' is now active! Navigate to Dashboard or Analytics to explore it.")
                st.rerun()

            _display_dataset_inspection(user_df_feat, f"Uploaded Dataset: {uploaded_file.name}", "upload")

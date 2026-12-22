"""
Expense Management Page — Add, Edit & Delete Transactions (SQLite).

All manual transactions are stored strictly inside the local SQLite database
(data/expense_analyzer.db). The original CSV datasets are never overwritten.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from database import (
    VALID_CATEGORIES,
    VALID_PAYMENT_METHODS,
    VALID_TRANSACTION_TYPES,
    add_transaction,
    delete_transaction,
    fetch_manual_transactions,
    format_inr,
    update_transaction,
)


def render() -> None:
    """Render the manual expense & income transaction management page."""
    st.markdown("## Expense & Income Management")
    st.caption(
        "Add, edit, or delete manual transactions stored locally in **SQLite** (`data/expense_analyzer.db`). "
        "Your original CSV dataset remains untouched, and changes immediately update dashboard metrics."
    )

    tab_add, tab_manage = st.tabs(["Add New Transaction", "Edit / Delete Manual Transactions"])

    # ------------------------------------------------------------------
    # Tab 1: Add New Transaction
    # ------------------------------------------------------------------
    with tab_add:
        st.markdown("### Record a New Transaction")
        with st.form("add_txn_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            with c1:
                txn_date = st.date_input("Transaction Date", value=date.today(), max_value=date.today())
                category = st.selectbox("Category", VALID_CATEGORIES, index=0)
                txn_type = st.radio("Transaction Type", VALID_TRANSACTION_TYPES, index=1, horizontal=True)
            with c2:
                amount = st.number_input("Amount (INR)", min_value=0.01, max_value=100_000_000.0, value=250.0, step=50.0, format="%.2f")
                payment_method = st.selectbox("Payment Method", VALID_PAYMENT_METHODS, index=0)
                description = st.text_input("Description", placeholder="e.g., Swiggy Lunch, Metro Recharge, Stipend")

            st.caption("Tip: For Income records, select `Others` or the most relevant category and set Transaction Type to `Income`.")
            submitted = st.form_submit_button("Save Transaction to SQLite", type="primary", use_container_width=True)

            if submitted:
                ok, message = add_transaction(
                    txn_date=txn_date,
                    description=description,
                    category=category,
                    amount=amount,
                    payment_method=payment_method,
                    transaction_type=txn_type,
                )
                if ok:
                    st.success(message)
                    st.rerun()
                else:
                    st.error(message)

    # ------------------------------------------------------------------
    # Tab 2: View, Edit, Delete Existing Manual SQLite Transactions
    # ------------------------------------------------------------------
    with tab_manage:
        manual_df = fetch_manual_transactions()
        if manual_df.empty:
            st.info("No manual transactions have been added yet. Use the **Add New Transaction** tab to record one.")
            return

        total_manual_inc = float(manual_df.loc[manual_df["Transaction_Type"] == "Income", "Amount"].sum())
        total_manual_exp = float(manual_df.loc[manual_df["Transaction_Type"] == "Expense", "Amount"].sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Manual Entries", f"{len(manual_df):,}")
        m2.metric("Manual Income", format_inr(total_manual_inc))
        m3.metric("Manual Expenses", format_inr(total_manual_exp))

        st.markdown("### Saved Manual Transactions")
        display_df = manual_df.copy()
        display_df["Date"] = pd.to_datetime(display_df["Date"]).dt.strftime("%Y-%m-%d")
        display_df["Amount (INR)"] = display_df["Amount"].apply(format_inr)
        st.dataframe(
            display_df[
                [
                    "Transaction_ID",
                    "Date",
                    "Description",
                    "Category",
                    "Amount (INR)",
                    "Payment_Method",
                    "Transaction_Type",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("---")
        st.markdown("### Edit or Delete a Transaction")

        options = {
            f"{row['Transaction_ID']} | {pd.to_datetime(row['Date']).strftime('%Y-%m-%d')} | {row['Description']} ({format_inr(row['Amount'])})": int(row["DB_ID"])
            for _, row in manual_df.iterrows()
        }
        selected_label = st.selectbox("Select Transaction", list(options.keys()))
        selected_db_id = options[selected_label]
        selected_row = manual_df.loc[manual_df["DB_ID"] == selected_db_id].iloc[0]

        with st.form("edit_txn_form"):
            ec1, ec2 = st.columns(2)
            with ec1:
                edit_date = st.date_input("Date", value=pd.to_datetime(selected_row["Date"]).date())
                cat_idx = VALID_CATEGORIES.index(selected_row["Category"]) if selected_row["Category"] in VALID_CATEGORIES else 0
                edit_category = st.selectbox("Category", VALID_CATEGORIES, index=cat_idx)
                type_idx = VALID_TRANSACTION_TYPES.index(selected_row["Transaction_Type"]) if selected_row["Transaction_Type"] in VALID_TRANSACTION_TYPES else 1
                edit_type = st.radio("Transaction Type", VALID_TRANSACTION_TYPES, index=type_idx, horizontal=True)
            with ec2:
                edit_amount = st.number_input("Amount (INR)", min_value=0.01, max_value=100_000_000.0, value=float(selected_row["Amount"]), step=50.0, format="%.2f")
                pm_idx = VALID_PAYMENT_METHODS.index(selected_row["Payment_Method"]) if selected_row["Payment_Method"] in VALID_PAYMENT_METHODS else 0
                edit_pm = st.selectbox("Payment Method", VALID_PAYMENT_METHODS, index=pm_idx)
                edit_desc = st.text_input("Description", value=str(selected_row["Description"]))

            b_col1, b_col2 = st.columns(2)
            with b_col1:
                update_btn = st.form_submit_button("Update Transaction", type="primary", use_container_width=True)
            with b_col2:
                delete_btn = st.form_submit_button("Delete Transaction", use_container_width=True)

            if update_btn:
                ok, message = update_transaction(
                    record_id=selected_db_id,
                    txn_date=edit_date,
                    description=edit_desc,
                    category=edit_category,
                    amount=edit_amount,
                    payment_method=edit_pm,
                    transaction_type=edit_type,
                )
                if ok:
                    st.success(message)
                    st.rerun()
                else:
                    st.error(message)

            if delete_btn:
                ok, message = delete_transaction(record_id=selected_db_id)
                if ok:
                    st.success(message)
                    st.rerun()
                else:
                    st.error(message)

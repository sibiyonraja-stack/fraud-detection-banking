"""Interactive Fraud Detection in Banking Dashboard built with Streamlit and Altair."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.analysis import run_fraud_eda
from src.cleaning import audit_and_clean_transactions
from src.data_loader import (
    DEFAULT_DATA_PATH,
    compute_kpis,
    enrich_fraud_features,
    filter_transactions,
    load_transactions_data,
)
from src.models import RISK_CHANNELS, RISK_MERCHANTS, score_single_transaction, train_and_evaluate_models

FRAUD_ROSE = "#F43F5E"
LEGIT_TEAL = "#14B8A6"
BLUE_ACCENT = "#38BDF8"
AMBER_WARN = "#F59E0B"
STATUS_COLORS = alt.Scale(domain=["Legitimate", "Fraud"], range=[LEGIT_TEAL, FRAUD_ROSE])

st.set_page_config(
    page_title="Fraud Detection in Banking",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def get_dataset(uploaded_file) -> tuple[pd.DataFrame, dict]:
    if uploaded_file is not None:
        raw_df = load_transactions_data(uploaded_file)
        enriched = enrich_fraud_features(raw_df)
        report = {
            "raw_row_count": int(len(raw_df)),
            "cleaned_row_count": int(len(enriched)),
            "rows_removed": 0,
            "negative_amounts_fixed": 0,
            "missing_values_before": {},
            "missing_values_after": {col: int(enriched[col].isna().sum()) for col in ("Transaction_ID", "Amount_USD") if col in enriched.columns},
            "cleaning_steps_applied": ["Standardized uploaded banking transactions CSV"],
        }
        return enriched, report
    return audit_and_clean_transactions(DEFAULT_DATA_PATH, output_csv_path=None, report_path=None)


@st.cache_resource
def get_trained_models(df_len: int, _df: pd.DataFrame) -> dict:
    return train_and_evaluate_models(_df, output_path=None)


def render_overview_tab(filtered_df: pd.DataFrame) -> None:
    eda = run_fraud_eda(filtered_df, output_path=None)

    row1_left, row1_right = st.columns([1, 2])
    with row1_left:
        st.subheader("Legitimate vs. Fraud Split")
        split_df = filtered_df["Status_Label"].value_counts().rename_axis("Status").reset_index(name="Count")
        donut = (
            alt.Chart(split_df)
            .mark_arc(innerRadius=55, outerRadius=95)
            .encode(
                theta=alt.Theta("Count:Q"),
                color=alt.Color("Status:N", scale=STATUS_COLORS, legend=alt.Legend(title="Status")),
                tooltip=["Status:N", "Count:Q"],
            )
            .properties(height=280)
        )
        st.altair_chart(donut, width="stretch")

    with row1_right:
        st.subheader("Fraud Rate (%) by Channel")
        ch_df = pd.DataFrame(eda["by_channel"])
        ch_chart = (
            alt.Chart(ch_df)
            .mark_bar(color=FRAUD_ROSE, cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("fraud_rate_pct:Q", title="Fraud Rate (%)"),
                y=alt.Y("Channel:N", sort="-x", title=None),
                tooltip=["Channel:N", "fraud_rate_pct:Q", "fraud_tx:Q", "total_tx:Q"],
            )
            .properties(height=280)
        )
        st.altair_chart(ch_chart, width="stretch")

    row2_left, row2_right = st.columns(2)
    with row2_left:
        st.subheader("Fraud Rate (%) by Merchant Category")
        merch_df = pd.DataFrame(eda["by_merchant"])
        merch_chart = (
            alt.Chart(merch_df)
            .mark_bar(color=AMBER_WARN, cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("fraud_rate_pct:Q", title="Fraud Rate (%)"),
                y=alt.Y("Merchant_Category:N", sort="-x", title=None),
                tooltip=["Merchant_Category:N", "fraud_rate_pct:Q", "fraud_tx:Q"],
            )
            .properties(height=300)
        )
        st.altair_chart(merch_chart, width="stretch")

    with row2_right:
        st.subheader("Hourly Fraud Rate Pattern (00–23h)")
        hr_df = pd.DataFrame(eda["hourly_fraud_rate"])
        hr_chart = (
            alt.Chart(hr_df)
            .mark_bar(color=BLUE_ACCENT, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Hour_of_Day:O", title="Hour of Day"),
                y=alt.Y("fraud_rate_pct:Q", title="Fraud Rate (%)"),
                tooltip=["Hour_of_Day:O", "fraud_rate_pct:Q", "fraud_tx:Q", "total_tx:Q"],
            )
            .properties(height=300)
        )
        st.altair_chart(hr_chart, width="stretch")

    st.subheader("Transaction Amount vs. Device Trust Score")
    sample_df = filtered_df.sample(n=min(600, len(filtered_df)), random_state=42)
    scatter = (
        alt.Chart(sample_df)
        .mark_circle(size=65, opacity=0.75)
        .encode(
            x=alt.X("Device_Trust_Score:Q", title="Device Trust Score (0–1)"),
            y=alt.Y("Amount_USD:Q", title="Amount (USD)"),
            color=alt.Color("Status_Label:N", scale=STATUS_COLORS, legend=alt.Legend(title="Status")),
            tooltip=["Transaction_ID:N", "Amount_USD:Q", "Device_Trust_Score:Q", "Channel:N", "Status_Label:N"],
        )
        .properties(height=300)
    )
    st.altair_chart(scatter, width="stretch")


def render_cleaning_eda_tab(filtered_df: pd.DataFrame, cleaning_report: dict) -> None:
    eda = run_fraud_eda(filtered_df, output_path=None)

    st.subheader("Key Fraud Risk Insights")
    for insight in eda["key_insights"]:
        st.markdown(f"- {insight}")

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Data Cleaning Audit")
        st.write(
            f"Raw rows: **{cleaning_report['raw_row_count']:,}** | "
            f"Cleaned rows: **{cleaning_report['cleaned_row_count']:,}** | "
            f"Duplicates removed: **{cleaning_report['rows_removed']}** | "
            f"Negative amounts fixed: **{cleaning_report['negative_amounts_fixed']}**"
        )
        for step in cleaning_report["cleaning_steps_applied"]:
            st.markdown(f"✓ {step}")

        if cleaning_report["missing_values_before"]:
            audit_rows = [
                {
                    "Column": col,
                    "Missing Before": before_cnt,
                    "Missing After": cleaning_report["missing_values_after"].get(col, 0),
                }
                for col, before_cnt in cleaning_report["missing_values_before"].items()
                if before_cnt > 0 or cleaning_report["missing_values_after"].get(col, 0) > 0
            ]
            if audit_rows:
                st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)

    with right:
        st.subheader("Fraud vs. Legitimate Behavioral Comparison")
        prof = eda["profile_comparison"]
        comp_df = pd.DataFrame(
            [
                {"Signal": "Mean Amount (USD)", "Fraud": f"${prof['fraud_mean_amount_usd']:,.2f}", "Legitimate": f"${prof['legit_mean_amount_usd']:,.2f}"},
                {"Signal": "Median Distance (km)", "Fraud": f"{prof['fraud_median_distance_km']} km", "Legitimate": f"{prof['legit_median_distance_km']} km"},
                {"Signal": "Mean Device Trust", "Fraud": f"{prof['fraud_mean_trust_score']}", "Legitimate": f"{prof['legit_mean_trust_score']}"},
                {"Signal": "Mean 1h Velocity", "Fraud": f"{prof['fraud_mean_velocity_1h']}", "Legitimate": f"{prof['legit_mean_velocity_1h']}"},
                {"Signal": "Foreign Tx Fraud Rate", "Fraud": f"{eda['foreign_vs_domestic_rate_pct']['foreign']}%", "Legitimate": f"Domestic: {eda['foreign_vs_domestic_rate_pct']['domestic']}%"},
                {"Signal": "Night Tx Fraud Rate", "Fraud": f"{eda['night_vs_day_rate_pct']['night']}%", "Legitimate": f"Day: {eda['night_vs_day_rate_pct']['day']}%"},
            ]
        )
        st.dataframe(comp_df, width="stretch", hide_index=True)


def render_prediction_models_tab(raw_df: pd.DataFrame) -> None:
    if len(raw_df) < 50 or raw_df["Is_Fraud"].nunique() < 2:
        st.info("Need at least 50 transactions containing both Legitimate and Fraud classes.")
        return

    bundle = get_trained_models(len(raw_df), raw_df)
    eval_data = bundle["evaluation"]
    clf = eval_data["classification_task"]
    lr = clf["logistic_regression"]
    nb = clf["naive_bayes"]
    fin = clf["financial_impact_test"]

    st.subheader("1. Imbalanced Fraud Classification (`Is_Fraud`)")
    st.caption(
        f"Class-Weighted Logistic Regression (tuned threshold={clf['decision_threshold']}) vs. Naive Bayes on stratified 80/20 split."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Weighted LogReg ROC-AUC", f"{lr['roc_auc']:.3f}")
    m2.metric("LogReg Precision / Recall", f"{lr['precision']*100:.1f}% / {lr['recall']*100:.1f}%")
    m3.metric("LogReg F1 Score", f"{lr['f1_score']*100:.1f}%")
    m4.metric("Fraud Prevented (Test)", f"${fin['prevented_fraud_usd']:,.0f}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Top Fraud Risk Signals (Logistic Regression Weights)**")
        weights_df = pd.DataFrame(clf["top_feature_weights"][:10])
        weights_df["Direction"] = weights_df["weight"].apply(lambda w: "Increases Risk (+)" if w >= 0 else "Protective (-)")
        fi_chart = (
            alt.Chart(weights_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("weight:Q", title="Standardized Weight"),
                y=alt.Y("feature:N", sort="-x", title=None),
                color=alt.Color("Direction:N", scale=alt.Scale(domain=["Protective (-)", "Increases Risk (+)"], range=[LEGIT_TEAL, FRAUD_ROSE])),
                tooltip=["feature:N", "weight:Q", "Direction:N"],
            )
            .properties(height=320)
        )
        st.altair_chart(fi_chart, width="stretch")

    with right:
        st.markdown("**Confusion Matrix (Logistic Regression Test Set)**")
        cm = lr["confusion_matrix"]
        cm_df = pd.DataFrame(
            [
                {"Actual": "Legit", "Predicted": "Legit", "Count": cm["tn"]},
                {"Actual": "Legit", "Predicted": "Fraud", "Count": cm["fp"]},
                {"Actual": "Fraud", "Predicted": "Legit", "Count": cm["fn"]},
                {"Actual": "Fraud", "Predicted": "Fraud", "Count": cm["tp"]},
            ]
        )
        cm_chart = (
            alt.Chart(cm_df)
            .mark_rect()
            .encode(
                x=alt.X("Predicted:N", title="Predicted Class"),
                y=alt.Y("Actual:N", title="Actual Class"),
                color=alt.Color("Count:Q", scale=alt.Scale(scheme="reds")),
                tooltip=["Actual:N", "Predicted:N", "Count:Q"],
            )
            .properties(height=320)
        )
        text = cm_chart.mark_text(baseline="middle", fontSize=22, fontWeight="bold").encode(
            text="Count:Q", color=alt.value("#FFFFFF")
        )
        st.altair_chart(cm_chart + text, width="stretch")

    st.divider()
    st.subheader("2. Interactive Real-Time Transaction Fraud Scorer")
    with st.form("fraud_scorer_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            in_amt = st.number_input("Transaction Amount ($)", min_value=1.0, max_value=25000.0, value=1450.0)
            in_avg = st.number_input("30-Day Avg Spend ($)", min_value=5.0, max_value=5000.0, value=110.0)
            in_dist = st.number_input("Distance From Home (km)", min_value=0.0, max_value=15000.0, value=850.0)
        with c2:
            in_vel = st.slider("1-Hour Velocity (tx count)", min_value=0, max_value=10, value=3)
            in_trust = st.slider("Device Trust Score", min_value=0.05, max_value=0.99, value=0.42, step=0.01)
            in_tenure = st.slider("Account Tenure (months)", min_value=1, max_value=144, value=10)
        with c3:
            in_channel = st.selectbox("Channel", options=RISK_CHANNELS)
            in_merchant = st.selectbox("Merchant Category", options=RISK_MERCHANTS)
            in_foreign = st.checkbox("Foreign Country Transaction", value=True)
            in_night = st.checkbox("Night Window (23:00–05:00)", value=True)
        submitted = st.form_submit_button("Score Transaction Fraud Risk")

    if submitted:
        res = score_single_transaction(
            bundle,
            amount_usd=float(in_amt),
            avg_spend_30d_usd=float(in_avg),
            distance_km=float(in_dist),
            velocity_1h=int(in_vel),
            device_trust_score=float(in_trust),
            account_tenure_months=int(in_tenure),
            is_foreign=in_foreign,
            is_night_tx=in_night,
            channel=in_channel,
            merchant_category=in_merchant,
        )
        r1, r2, r3 = st.columns(3)
        r1.metric("Risk Decision", res["decision"])
        r2.metric("Fraud Probability", f"{res['fraud_probability'] * 100:.1f}%")
        r3.metric("Risk Score (0–100)", f"{res['risk_score_100']}")


def render_explorer_tab(filtered_df: pd.DataFrame) -> None:
    st.subheader("Explore Banking Transactions")
    cols = [
        "Transaction_ID",
        "Timestamp",
        "Customer_ID",
        "Amount_USD",
        "Channel",
        "Merchant_Category",
        "Country",
        "Velocity_1h",
        "Device_Trust_Score",
        "Status_Label",
    ]
    display = filtered_df[cols].sort_values("Timestamp", ascending=False).copy()
    display["Timestamp"] = display["Timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    st.dataframe(display, width="stretch", hide_index=True)

    csv_bytes = display.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Filtered Cleaned CSV",
        data=csv_bytes,
        file_name="bank_transactions_filtered_cleaned.csv",
        mime="text/csv",
    )


def main() -> None:
    st.title("🛡️ Fraud Detection in Banking")
    st.caption(
        "End-to-end Data Cleaning, Risk Profiling, Visualization, and Real-Time Fraud Scoring for Banking Transactions."
    )

    with st.sidebar:
        st.header("Transaction Filters")
        uploaded_file = st.file_uploader("Upload Transactions CSV (optional)", type=["csv"])
        raw_df, cleaning_report = get_dataset(uploaded_file)

        search_query = st.text_input("Search Tx ID, Customer, or Merchant", placeholder="e.g. TX-100025, Crypto")
        fraud_filter = st.radio("Transaction Status", options=["All", "Fraud Only", "Legitimate Only"], horizontal=True)
        selected_channels = st.multiselect("Channel", options=sorted(raw_df["Channel"].unique().tolist()))
        selected_merchants = st.multiselect("Merchant Category", options=sorted(raw_df["Merchant_Category"].unique().tolist()))
        selected_countries = st.multiselect("Country", options=sorted(raw_df["Country"].unique().tolist()))
        min_amount = st.slider("Minimum Amount ($)", min_value=0.0, max_value=2500.0, value=0.0, step=50.0)

    filtered_df = filter_transactions(
        raw_df,
        channels=selected_channels,
        merchants=selected_merchants,
        countries=selected_countries,
        fraud_filter=fraud_filter,
        min_amount=min_amount,
        search_query=search_query,
    )

    kpis = compute_kpis(filtered_df)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Transactions", f"{kpis['total_transactions']:,}")
    c2.metric("Fraud Cases", f"{kpis['fraud_count']:,}")
    c3.metric("Fraud Rate", f"{kpis['fraud_rate_pct']}%")
    c4.metric("Fraud Exposure", f"${kpis['fraud_exposure_usd']:,.0f}")
    c5.metric("Avg Fraud Tx", f"${kpis['avg_fraud_amount_usd']:,.0f}")

    if filtered_df.empty:
        st.warning("No transactions match your current filters.")
        return

    t1, t2, t3, t4 = st.tabs(
        ["📊 Risk Overview & Charts", "🧹 Data Cleaning & EDA", "🤖 Fraud Prediction Models", "🔍 Transaction Explorer"]
    )
    with t1:
        render_overview_tab(filtered_df)
    with t2:
        render_cleaning_eda_tab(filtered_df, cleaning_report)
    with t3:
        render_prediction_models_tab(raw_df)
    with t4:
        render_explorer_tab(filtered_df)


if __name__ == "__main__":
    main()

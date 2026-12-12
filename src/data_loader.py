"""Data loading, feature helpers, filtering, and KPI calculations for Banking Fraud Detection."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "bank_transactions.csv"


def load_transactions_data(csv_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load banking transactions CSV, parse timestamps, and standardize string columns."""
    df = pd.read_csv(csv_path)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp", "Transaction_ID"]).copy()

    for col, fallback in (
        ("Merchant_Category", "Unknown"),
        ("Channel", "Unknown"),
        ("Country", "Unknown"),
        ("Customer_ID", "UNKNOWN"),
    ):
        if col in df.columns:
            df[col] = df[col].fillna(fallback).astype(str).str.strip()
            df.loc[df[col] == "", col] = fallback

    numeric_cols = (
        "Amount_USD",
        "Distance_From_Home_km",
        "Customer_Age",
        "Account_Tenure_Months",
        "Velocity_1h",
        "Avg_Spend_30d_USD",
        "Is_Foreign",
        "Is_Night_Tx",
        "Device_Trust_Score",
        "Is_Fraud",
    )
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.sort_values("Timestamp").reset_index(drop=True)


def enrich_fraud_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive temporal and behavioral risk features from cleaned transactions."""
    work = df.copy()
    work["Hour_of_Day"] = work["Timestamp"].dt.hour.astype(int)
    work["Month"] = work["Timestamp"].dt.strftime("%Y-%m")
    work["Amount_to_Avg_Ratio"] = (
        work["Amount_USD"] / np.maximum(1.0, work["Avg_Spend_30d_USD"].fillna(50.0))
    ).round(2)
    work["Log_Amount"] = np.log1p(work["Amount_USD"].clip(lower=0.0)).round(3)
    work["High_Velocity_Flag"] = (work["Velocity_1h"].fillna(0) >= 3).astype(int)
    work["Status_Label"] = work["Is_Fraud"].apply(lambda x: "Fraud" if int(x) == 1 else "Legitimate")
    return work


def filter_transactions(
    df: pd.DataFrame,
    channels: Iterable[str] | None = None,
    merchants: Iterable[str] | None = None,
    countries: Iterable[str] | None = None,
    fraud_filter: str = "All",
    min_amount: float = 0.0,
    search_query: str = "",
) -> pd.DataFrame:
    """Apply interactive dashboard filters to the transactions table."""
    filtered = df.copy()
    if channels:
        filtered = filtered[filtered["Channel"].isin(set(channels))]
    if merchants:
        filtered = filtered[filtered["Merchant_Category"].isin(set(merchants))]
    if countries:
        filtered = filtered[filtered["Country"].isin(set(countries))]
    if fraud_filter == "Fraud Only":
        filtered = filtered[filtered["Is_Fraud"] == 1]
    elif fraud_filter == "Legitimate Only":
        filtered = filtered[filtered["Is_Fraud"] == 0]
    if min_amount > 0.0:
        filtered = filtered[filtered["Amount_USD"] >= min_amount]

    query = search_query.strip().lower()
    if query:
        mask = (
            filtered["Transaction_ID"].str.lower().str.contains(query, regex=False, na=False)
            | filtered["Customer_ID"].str.lower().str.contains(query, regex=False, na=False)
            | filtered["Merchant_Category"].str.lower().str.contains(query, regex=False, na=False)
        )
        filtered = filtered[mask]
    return filtered


def compute_kpis(df: pd.DataFrame) -> dict[str, object]:
    """Compute top-level banking fraud KPIs for the active filter selection."""
    total_tx = int(len(df))
    if total_tx == 0:
        return {
            "total_transactions": 0,
            "fraud_count": 0,
            "fraud_rate_pct": 0.0,
            "total_volume_usd": 0.0,
            "fraud_exposure_usd": 0.0,
            "avg_fraud_amount_usd": 0.0,
        }

    fraud_df = df[df["Is_Fraud"] == 1]
    fraud_count = int(len(fraud_df))
    fraud_rate = round(100.0 * fraud_count / total_tx, 2)
    total_vol = round(float(df["Amount_USD"].sum()), 2)
    fraud_vol = round(float(fraud_df["Amount_USD"].sum()), 2)
    avg_fraud_amt = round(float(fraud_df["Amount_USD"].mean()), 2) if fraud_count > 0 else 0.0

    return {
        "total_transactions": total_tx,
        "fraud_count": fraud_count,
        "fraud_rate_pct": fraud_rate,
        "total_volume_usd": total_vol,
        "fraud_exposure_usd": fraud_vol,
        "avg_fraud_amount_usd": avg_fraud_amt,
    }

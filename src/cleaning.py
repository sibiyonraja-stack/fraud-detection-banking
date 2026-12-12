"""Data cleaning, anomaly sanitization, and quality audit for Banking Fraud Detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.data_loader import DEFAULT_DATA_PATH, enrich_fraud_features, load_transactions_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "bank_transactions_cleaned.csv"
CLEANING_REPORT_PATH = PROJECT_ROOT / "outputs" / "cleaning_report.json"


def audit_and_clean_transactions(
    raw_csv_path: str | Path = DEFAULT_DATA_PATH,
    output_csv_path: str | Path | None = CLEANED_DATA_PATH,
    report_path: str | Path | None = CLEANING_REPORT_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deduplicate, sanitize negative amounts, impute missing values, and export cleaned CSV + audit."""
    raw_df = pd.read_csv(raw_csv_path)
    missing_before = {col: int(raw_df[col].isna().sum()) for col in raw_df.columns}
    dup_before = int(raw_df.duplicated(subset=["Transaction_ID"]).sum())
    neg_amounts_before = int((pd.to_numeric(raw_df["Amount_USD"], errors="coerce") < 0).sum())

    df = load_transactions_data(raw_csv_path)
    df = df.drop_duplicates(subset=["Transaction_ID"], keep="first").reset_index(drop=True)
    rows_removed = int(len(raw_df) - len(df))

    # Sanitize negative amounts and impute missing numerical fields with medians
    df["Amount_USD"] = df["Amount_USD"].abs().fillna(round(float(df["Amount_USD"].abs().median()), 2))
    for num_col in ("Distance_From_Home_km", "Device_Trust_Score", "Velocity_1h", "Avg_Spend_30d_USD"):
        if num_col in df.columns and df[num_col].isna().any():
            med_val = float(df[num_col].median())
            df[num_col] = df[num_col].fillna(round(med_val, 3))

    df["Is_Fraud"] = df["Is_Fraud"].fillna(0).astype(int)
    cleaned_df = enrich_fraud_features(df)

    if output_csv_path is not None:
        out_path = Path(output_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        export_df = cleaned_df.copy()
        export_df["Timestamp"] = export_df["Timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
        export_df.to_csv(out_path, index=False)

    missing_after = {col: int(cleaned_df[col].isna().sum()) for col in raw_df.columns if col in cleaned_df.columns}

    report: dict[str, Any] = {
        "raw_row_count": int(len(raw_df)),
        "cleaned_row_count": int(len(cleaned_df)),
        "duplicate_tx_ids_found": dup_before,
        "rows_removed": rows_removed,
        "negative_amounts_fixed": neg_amounts_before,
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "cleaning_steps_applied": [
            "Removed duplicate Transaction_ID records and sorted chronologically by Timestamp",
            "Sanitized negative Amount_USD anomalies using absolute magnitude validation",
            "Imputed missing Merchant_Category and Channel with 'Unknown'",
            "Imputed missing Distance_From_Home_km and Device_Trust_Score with dataset medians",
            "Derived Hour_of_Day, Month, Amount_to_Avg_Ratio, Log_Amount, and High_Velocity_Flag",
        ],
    }

    if report_path is not None:
        rep_path = Path(report_path)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return cleaned_df, report

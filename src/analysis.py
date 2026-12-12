"""Exploratory Data Analysis (EDA) for Banking Fraud Detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANALYSIS_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "analysis_summary.json"


def _grouped_fraud_rate(df: pd.DataFrame, col: str) -> list[dict[str, Any]]:
    grouped = (
        df.groupby(col, as_index=False)
        .agg(
            total_tx=("Is_Fraud", "size"),
            fraud_tx=("Is_Fraud", "sum"),
            fraud_exposure_usd=("Amount_USD", lambda s: float(s[df.loc[s.index, "Is_Fraud"] == 1].sum())),
        )
        .sort_values("fraud_tx", ascending=False)
    )
    grouped["fraud_rate_pct"] = (100.0 * grouped["fraud_tx"] / grouped["total_tx"]).round(2)
    grouped["fraud_exposure_usd"] = grouped["fraud_exposure_usd"].round(2)
    return grouped.sort_values("fraud_rate_pct", ascending=False).to_dict(orient="records")


def run_fraud_eda(
    df: pd.DataFrame,
    output_path: str | Path | None = ANALYSIS_OUTPUT_PATH,
) -> dict[str, Any]:
    """Compute fraud rates by channel, merchant, time, and risk profile comparisons."""
    total_tx = int(len(df))
    fraud_df = df[df["Is_Fraud"] == 1]
    legit_df = df[df["Is_Fraud"] == 0]

    fraud_count = int(len(fraud_df))
    fraud_rate_pct = round(100.0 * fraud_count / total_tx, 2) if total_tx else 0.0
    total_volume = round(float(df["Amount_USD"].sum()), 2)
    fraud_exposure = round(float(fraud_df["Amount_USD"].sum()), 2)

    by_channel = _grouped_fraud_rate(df, "Channel")
    by_merchant = _grouped_fraud_rate(df, "Merchant_Category")
    by_country = _grouped_fraud_rate(df, "Country")

    hourly_fraud = (
        df.groupby("Hour_of_Day", as_index=False)
        .agg(total_tx=("Is_Fraud", "size"), fraud_tx=("Is_Fraud", "sum"))
        .sort_values("Hour_of_Day")
    )
    hourly_fraud["fraud_rate_pct"] = (100.0 * hourly_fraud["fraud_tx"] / hourly_fraud["total_tx"]).round(2)

    foreign_rate = round(100.0 * float(df.loc[df["Is_Foreign"] == 1, "Is_Fraud"].mean()), 2) if (df["Is_Foreign"] == 1).any() else 0.0
    domestic_rate = round(100.0 * float(df.loc[df["Is_Foreign"] == 0, "Is_Fraud"].mean()), 2) if (df["Is_Foreign"] == 0).any() else 0.0
    night_rate = round(100.0 * float(df.loc[df["Is_Night_Tx"] == 1, "Is_Fraud"].mean()), 2) if (df["Is_Night_Tx"] == 1).any() else 0.0
    day_rate = round(100.0 * float(df.loc[df["Is_Night_Tx"] == 0, "Is_Fraud"].mean()), 2) if (df["Is_Night_Tx"] == 0).any() else 0.0

    profile_comparison = {
        "fraud_mean_amount_usd": round(float(fraud_df["Amount_USD"].mean()), 2) if fraud_count else 0.0,
        "legit_mean_amount_usd": round(float(legit_df["Amount_USD"].mean()), 2) if len(legit_df) else 0.0,
        "fraud_median_distance_km": round(float(fraud_df["Distance_From_Home_km"].median()), 1) if fraud_count else 0.0,
        "legit_median_distance_km": round(float(legit_df["Distance_From_Home_km"].median()), 1) if len(legit_df) else 0.0,
        "fraud_mean_trust_score": round(float(fraud_df["Device_Trust_Score"].mean()), 3) if fraud_count else 0.0,
        "legit_mean_trust_score": round(float(legit_df["Device_Trust_Score"].mean()), 3) if len(legit_df) else 0.0,
        "fraud_mean_velocity_1h": round(float(fraud_df["Velocity_1h"].mean()), 2) if fraud_count else 0.0,
        "legit_mean_velocity_1h": round(float(legit_df["Velocity_1h"].mean()), 2) if len(legit_df) else 0.0,
    }

    top_channel = by_channel[0] if by_channel else {"Channel": "N/A", "fraud_rate_pct": 0.0}
    top_merchant = by_merchant[0] if by_merchant else {"Merchant_Category": "N/A", "fraud_rate_pct": 0.0}

    insights = [
        f"Overall fraud rate is {fraud_rate_pct}% ({fraud_count} of {total_tx:,} transactions), representing ${fraud_exposure:,.2f} in fraud exposure.",
        f"Average fraudulent transaction (${profile_comparison['fraud_mean_amount_usd']:,.2f}) is significantly higher than legitimate transactions (${profile_comparison['legit_mean_amount_usd']:,.2f}).",
        f"Highest-risk channel is '{top_channel['Channel']}' ({top_channel['fraud_rate_pct']}% fraud rate); highest-risk category is '{top_merchant['Merchant_Category']}' ({top_merchant['fraud_rate_pct']}%).",
        f"Foreign transactions experience a {foreign_rate}% fraud rate vs. {domestic_rate}% for domestic transactions.",
        f"Late-night transactions (23:00–05:00) show a {night_rate}% fraud rate vs. {day_rate}% during daytime hours.",
    ]

    summary: dict[str, Any] = {
        "total_transactions": total_tx,
        "fraud_count": fraud_count,
        "fraud_rate_pct": fraud_rate_pct,
        "total_volume_usd": total_volume,
        "fraud_exposure_usd": fraud_exposure,
        "foreign_vs_domestic_rate_pct": {"foreign": foreign_rate, "domestic": domestic_rate},
        "night_vs_day_rate_pct": {"night": night_rate, "day": day_rate},
        "profile_comparison": profile_comparison,
        "by_channel": by_channel,
        "by_merchant": by_merchant,
        "by_country": by_country,
        "hourly_fraud_rate": hourly_fraud.to_dict(orient="records"),
        "key_insights": insights,
    }

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary

"""Unit tests for Banking Fraud Detection cleaning, EDA, filtering, and ML scoring."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis import run_fraud_eda
from src.cleaning import audit_and_clean_transactions
from src.data_loader import DEFAULT_DATA_PATH, compute_kpis, filter_transactions
from src.models import score_single_transaction, train_and_evaluate_models


class TestFraudDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cleaned_df, cls.cleaning_report = audit_and_clean_transactions(
            DEFAULT_DATA_PATH, output_csv_path=None, report_path=None
        )
        cls.model_bundle = train_and_evaluate_models(cls.cleaned_df, output_path=None)

    def test_cleaning_removes_duplicates_and_fixes_negative_amounts(self) -> None:
        self.assertGreaterEqual(self.cleaning_report["rows_removed"], 3)
        self.assertGreaterEqual(self.cleaning_report["negative_amounts_fixed"], 2)
        self.assertTrue((self.cleaned_df["Amount_USD"] >= 0).all())
        self.assertEqual(self.cleaned_df["Device_Trust_Score"].isna().sum(), 0)

    def test_eda_captures_fraud_rates_and_insights(self) -> None:
        summary = run_fraud_eda(self.cleaned_df, output_path=None)
        self.assertEqual(summary["total_transactions"], len(self.cleaned_df))
        self.assertGreater(summary["fraud_count"], 50)
        self.assertGreater(len(summary["by_channel"]), 3)
        self.assertGreaterEqual(len(summary["key_insights"]), 4)

    def test_models_detect_fraud_with_strong_roc_auc(self) -> None:
        lr = self.model_bundle["evaluation"]["classification_task"]["logistic_regression"]
        self.assertGreaterEqual(lr["roc_auc"], 0.78)
        self.assertGreaterEqual(lr["recall"], 0.50)

        high_risk = score_single_transaction(
            self.model_bundle,
            amount_usd=2200.0,
            avg_spend_30d_usd=80.0,
            distance_km=1500.0,
            velocity_1h=4,
            device_trust_score=0.25,
            account_tenure_months=6,
            is_foreign=True,
            is_night_tx=True,
            channel="Online Web",
            merchant_category="Digital Goods & Crypto",
        )
        low_risk = score_single_transaction(
            self.model_bundle,
            amount_usd=35.0,
            avg_spend_30d_usd=95.0,
            distance_km=3.0,
            velocity_1h=1,
            device_trust_score=0.95,
            account_tenure_months=72,
            is_foreign=False,
            is_night_tx=False,
            channel="POS Terminal",
            merchant_category="Grocery",
        )
        self.assertGreater(high_risk["fraud_probability"], low_risk["fraud_probability"])

    def test_filter_and_kpis(self) -> None:
        fraud_only = filter_transactions(self.cleaned_df, fraud_filter="Fraud Only")
        self.assertTrue((fraud_only["Is_Fraud"] == 1).all())
        kpis = compute_kpis(fraud_only)
        self.assertEqual(kpis["fraud_rate_pct"], 100.0)

        empty_kpis = compute_kpis(fraud_only.iloc[0:0])
        self.assertEqual(empty_kpis["total_transactions"], 0)


if __name__ == "__main__":
    unittest.main()

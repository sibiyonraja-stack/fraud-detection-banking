"""End-to-end Fraud Detection in Banking pipeline runner."""

from __future__ import annotations

from src.analysis import run_fraud_eda
from src.chart_exporter import export_all_visuals
from src.cleaning import audit_and_clean_transactions
from src.models import train_and_evaluate_models


def main() -> None:
    cleaned_df, cleaning_report = audit_and_clean_transactions()
    analysis_summary = run_fraud_eda(cleaned_df)
    model_bundle = train_and_evaluate_models(cleaned_df)
    exported = export_all_visuals(
        cleaned_df,
        cleaning_report=cleaning_report,
        analysis_summary=analysis_summary,
        eval_summary=model_bundle["evaluation"],
    )

    clf = model_bundle["evaluation"]["classification_task"]
    lr = clf["logistic_regression"]
    nb = clf["naive_bayes"]
    print(f"Cleaned rows: {cleaning_report['cleaned_row_count']} (removed {cleaning_report['rows_removed']} duplicates, fixed {cleaning_report['negative_amounts_fixed']} negative amounts)")
    print(f"Weighted LogReg -> ROC-AUC: {lr['roc_auc']:.4f}, Precision: {lr['precision']:.4f}, Recall: {lr['recall']:.4f}, F1: {lr['f1_score']:.4f}")
    print(f"Naive Bayes     -> ROC-AUC: {nb['roc_auc']:.4f}, F1: {nb['f1_score']:.4f}")
    print(f"Exported {len(exported['charts'])} charts and {len(exported['screenshots'])} screenshots.")


if __name__ == "__main__":
    main()

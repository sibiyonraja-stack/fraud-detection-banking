# Fraud Detection in Banking — Risk Analytics & Prediction

An end-to-end **Data Science & Analytics** project detecting fraudulent banking transactions across **Data Cleaning**, **Exploratory Risk Analysis (EDA)**, **Graphs & Charts**, **Imbalanced ML Prediction Models**, and an interactive **Streamlit Dashboard**.

## Deliverable Checklist

- **Data Cleaning**: Deduplicated `3` duplicate `Transaction_ID` records -> `2,400` unique transactions, sanitized `2` negative `Amount_USD` anomalies, imputed missing `Merchant_Category`, `Channel`, `Distance_From_Home_km`, and `Device_Trust_Score`, and engineered `Hour_of_Day`, `Amount_to_Avg_Ratio`, `Log_Amount`, and `High_Velocity_Flag` into `data/bank_transactions_cleaned.csv` + `outputs/cleaning_report.json`.
- **Analysis**: Fraud rate segmentation across channels (`Wire Transfer: 6.98%`, `Online Web: 4.84%`), merchant categories (`Electronics: 7.43%`, `Digital Goods & Crypto: 6.70%`), hourly windows (`Night: 9.40%` vs. `Day: 2.95%`), and foreign origin (`6.89%` vs. `0.90%`) saved to `outputs/analysis_summary.json`.
- **Visualization**: 8 high-resolution PNG charts in `outputs/charts/` plus interactive Altair charts inside the Streamlit dashboard.
- **Prediction Models** (Stratified 80/20 split, handling `3.58%` minority fraud class):
  - **Class-Weighted Logistic Regression (F2-tuned threshold = `0.30`)**: `ROC-AUC: 0.9324`, `Recall: 64.7%`, `Accuracy: 91.7%`, preventing `$4,226.91` of `$5,315.53` test-set fraud exposure.
  - **Naive Bayes Classifier**: `ROC-AUC: 0.9230`, `F1: 39.1%`, `Accuracy: 94.2%`.
  - **Ridge Loss Exposure Regressor**: `MAE: 0.352 log-$`, `R²: 0.2074`.
- **Dashboard Creation**: 4-tab Streamlit web app (`app.py`) with transaction filters, real-time fraud risk scorer, and downloadable cleaned CSV.
- **Notebook & Output Screenshots**: `notebooks/fraud_detection_analysis_and_modeling.ipynb` and summary snapshots in `outputs/screenshots/`.

## Output Previews

![Dashboard Overview](outputs/screenshots/dashboard_overview.png)
![Data Cleaning and EDA Summary](outputs/screenshots/eda_analysis_summary.png)
![Prediction Models Evaluation](outputs/screenshots/prediction_models_output.png)

## Project Structure

```text
fraud-detection-banking/
├── .streamlit/
│   └── config.toml                          # Dark risk-analytics theme
├── data/
│   ├── bank_transactions.csv                # Raw transactions (2,403 rows)
│   └── bank_transactions_cleaned.csv        # Cleaned + engineered features (2,400 rows)
├── notebooks/
│   └── fraud_detection_analysis_and_modeling.ipynb
├── outputs/
│   ├── charts/                              # 8 exported PNG visualizations
│   ├── screenshots/                         # Dashboard, EDA, and ML output snapshots
│   ├── analysis_summary.json                # Channel, merchant, hourly & profile EDA
│   ├── cleaning_report.json                 # Before/after data quality audit
│   └── model_evaluation.json                # ROC-AUC, confusion matrix & dollar impact
├── src/
│   ├── data_loader.py                       # Loading, feature enrichment, filtering, KPIs
│   ├── cleaning.py                          # Deduplication, anomaly fix & imputation
│   ├── analysis.py                          # Fraud rate segmentation & risk profiling
│   ├── models.py                            # Class-Weighted LogReg, Naive Bayes & Ridge
│   ├── chart_exporter.py                    # PNG chart & summary screenshot generator
│   └── run_pipeline.py                      # End-to-end CLI runner
├── tests/
│   └── test_fraud_detection.py              # Automated unit tests
├── app.py                                   # Interactive multi-tab Streamlit dashboard
└── requirements.txt
```

## Quick Start

1. Install dependencies (if needed):

   ```bash
   pip install -r requirements.txt
   ```

2. Run the full analytics pipeline (cleaning + EDA + models + charts + screenshots):

   ```bash
   python -m src.run_pipeline
   ```

3. Launch the interactive dashboard:

   ```bash
   streamlit run app.py
   ```

4. Run unit tests:

   ```bash
   python -m unittest discover -s tests -v
   ```

# Fraud Detection & Risk Scoring Pipeline

An end-to-end machine learning pipeline for detecting fraudulent financial transactions and generating risk scores on the **6.36M-row PaySim dataset**, built with a focus on memory efficiency, domain-driven feature engineering, and imbalanced classification evaluation.

## Overview

Real-world payment fraud datasets are massive and heavily imbalanced. This project demonstrates a clean, leakage-free workflow—from chunked local CSV ingestion to threshold-tuned model evaluation and lightweight web deployment via Flask.

- **Dataset:** PaySim Synthetic Financial Dataset (~6.36 million rows, kept locally as `paysim.csv` and ignored by Git)
- **Target Scope:** Filtered to `TRANSFER` and `CASH_OUT` transactions (where fraudulent activity occurs), with multi-type smoke tests for pipeline compatibility
- **Core Stack:** Python, Pandas, Scikit-learn, XGBoost, Flask (with optional `PyArrow` / Parquet compatibility notes)

## Key Features

- **Memory-Efficient Ingestion:** Uses chunked CSV reading (`chunksize=250_000`) in Pandas to handle large files locally without requiring Parquet dependencies on restricted environments.
- **Domain Feature Engineering:**
  - `sender_balance_error` & `receiver_balance_error` — captures discrepancies between expected and actual post-transaction balances.
  - `is_sender_account_emptied` — flags transactions that drain an account to zero.
  - `hour_of_day` — extracts temporal patterns from transaction step timestamps.
- **Leakage-Free ML Pipeline:** Uses a Scikit-learn preprocessing pipeline paired with gradient-boosted models (`XGBClassifier` / `HistGradientBoosting`, with `scale_pos_weight` for class imbalance and `tree_method="hist"` for fast training).
- **Model Benchmarking:** Evaluates XGBoost against baseline models (such as Logistic Regression, Decision Tree, and Random Forest) using **PR-AUC** and **ROC-AUC** instead of misleading accuracy metrics.
- **Feature Importance:** Assessed using **Permutation Importance** (and/or SHAP) to verify which transaction signals drive fraud detection.
- **Threshold Tuning:** Evaluates business trade-offs between Precision and Recall across probability thresholds (e.g., `0.3`, `0.5`, and `0.7`) to align with real-world fraud review capacity.
- **Web Interface:** Served through a lightweight **Flask** app (`app.py`) for interactive transaction risk scoring.

## Project Structure

```text
fraud-risk-scoring-pipeline/
├── .gitignore
├── README.md
├── app.py                  # Flask web application for risk scoring
├── fraud_detect.ipynb      # EDA, chunked CSV loading, feature engineering, evaluation & smoke tests
├── requirements.txt        # Project dependencies
└── train.py                # Training pipeline script
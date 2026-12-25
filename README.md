# Fraud Detection & Risk Scoring Pipeline

An end-to-end machine learning pipeline for detecting fraudulent financial transactions and generating risk scores on the **6.36M-row PaySim dataset**, built with a focus on memory efficiency, domain-driven feature engineering, and imbalanced classification evaluation.

## Overview

Real-world payment fraud datasets are massive and heavily imbalanced. This project demonstrates a clean, leakage-free workflow—from chunked data ingestion to threshold-tuned model evaluation and lightweight web deployment via Flask.

- **Dataset:** PaySim Synthetic Financial Dataset (~6.36 million rows)
- **Target Scope:** Filtered to `TRANSFER` and `CASH_OUT` transactions (where fraudulent activity occurs)
- **Core Stack:** Python, PyArrow, Pandas, Scikit-learn, XGBoost, Flask

## Key Features

- **Memory-Efficient Ingestion:** Uses **PyArrow** and **Pandas** for chunked reading and columnar **Parquet** storage to process 6.36M rows cleanly on standard hardware.
- **Domain Feature Engineering:**
  - `sender_balance_error` & `receiver_balance_error` — captures discrepancies between expected and actual post-transaction balances.
  - `is_sender_account_emptied` — flags transactions that drain an account to zero.
  - `hour_of_day` — extracts temporal patterns from transaction step timestamps.
- **Leakage-Free ML Pipeline:** Uses a Scikit-learn `ColumnTransformer` paired with an `XGBClassifier` (`scale_pos_weight` for class imbalance, `tree_method="hist"` for fast training).
- **Model Benchmarking:** Evaluates XGBoost against **Logistic Regression**, **Decision Tree**, and **Random Forest** baselines using **PR-AUC** (Precision-Recall Area Under the Curve) instead of misleading accuracy metrics.
- **Feature Importance:** Assessed using **Permutation Importance** to verify which transaction signals drive fraud detection.
- **Threshold Tuning:** Evaluates business trade-offs between Precision and Recall across probability thresholds (`0.3`, `0.5`, and `0.7`) to align with real-world fraud review capacity.
- **Web Interface:** Served through a lightweight **Flask** app for interactive transaction risk scoring.

## Project Structure

```text
fraud-risk-scoring-pipeline/
├── app.py                  # Flask web application for risk scoring
├── requirements.txt        # Project dependencies
├── notebooks/              # EDA, feature engineering, and model benchmarking
├── src/                    # Preprocessing and training pipeline scripts
└── README.md

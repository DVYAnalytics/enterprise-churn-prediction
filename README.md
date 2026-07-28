# 🏢 Enterprise Telco Customer Churn Prediction Pipeline

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/scikit--learn-latest-orange.svg)](https://scikit-learn.org/)
[![Model](https://img.shields.io/badge/XGBoost-benchmark-green.svg)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📌 Executive Summary

This repository contains an **end-to-end, production-ready Machine Learning pipeline** designed to predict customer churn for Telecommunications providers. Built with strict enterprise standards, the pipeline eliminates data leakage through custom stateful transformers (`fit`/`transform` paradigm), automates multi-model performance benchmarking, and serializes optimized model artifacts for seamless inference deployment.

---

## 🛠️ Key Architectural Highlights

* **Leak-Free Data Processing (`churn_cleaner.py`):** Implements `TelcoDataCleaner` to compute cleaning and imputation metrics strictly on training distributions before applying them to unseen evaluation sets.
* **Feature Engineering & Transformation (`churn_features.py`):** Encapsulates automated numerical scaling, one-hot encoding, and domain-specific interaction feature creation within a reusable pipeline structure.
* **Multi-Model Benchmarking & Serialization (`churn_trainer.py`):** Automatically trains and evaluates baseline and ensemble algorithms (Logistic Regression, Random Forest, XGBoost), selects the top-performing model, and exports model artifacts (`.joblib`) to disk.
* **Git & Code Hygiene:** Modular directory structure adhering to clean code standards, environment separation, and proper repository versioning.

---

## 🏗️ Repository Architecture

```text
enterprise-churn-prediction/
│
├── data/
│   └── raw/               # Raw dataset storage (telco_churn.csv)
├── models/                # Serialized model and pipeline artifacts (.joblib)
├── src/
│   ├── churn_cleaner.py   # Stateful data cleaning & missing value handling
│   ├── churn_features.py  # Domain feature engineering & feature scaling
│   └── churn_trainer.py   # Training pipeline, evaluation, & artifact export
├── .gitignore             # Data and environment exclusion rules
├── pipeline_requirements.txt  # Explicit python dependencies
└── README.md              # Project documentation
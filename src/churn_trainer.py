"""
churn_trainer.py
----------------
Executes end-to-end model benchmarking, calculates performance metrics,
and serializes pipeline artifacts for inference.
"""

import os
import joblib
import logging
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from src.churn_cleaner import TelcoDataCleaner
from src.churn_features import ChurnFeaturePipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series, model_name: str) -> dict:
    """Calculates classification metrics on test data."""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": model_name,
        "Accuracy": round(accuracy_score(y_test, predictions), 4),
        "Precision": round(precision_score(y_test, predictions), 4),
        "Recall": round(recall_score(y_test, predictions), 4),
        "F1-Score": round(f1_score(y_test, predictions), 4),
        "ROC-AUC": round(roc_auc_score(y_test, probabilities), 4),
    }
    return metrics


def run_training_pipeline(data_path: str):
    """Executes ingestion, preprocessing, training, evaluation, and artifact saving."""
    logging.info(f"Loading raw dataset from {data_path}...")
    df = pd.read_csv(data_path)

    # 1. Stratified Train / Test Split
    train_df, test_df = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df["Churn"]
    )
    logging.info(f"Split data into Train: {train_df.shape[0]} rows | Test: {test_df.shape[0]} rows")

    # 2. Automated Data Cleaning
    cleaner = TelcoDataCleaner()
    clean_train = cleaner.fit(train_df).transform(train_df)
    clean_test = cleaner.transform(test_df)

    # 3. Feature Engineering & Transformation
    fe_pipeline = ChurnFeaturePipeline()
    X_train, y_train = fe_pipeline.fit_transform(clean_train, is_training=True)
    X_test, y_test = fe_pipeline.fit_transform(clean_test, is_training=False)

    # 4. Multi-Model Benchmarking
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
        "XGBoost Classifier": XGBClassifier(n_estimators=100, learning_rate=0.05, eval_metric="logloss",
                                            random_state=42),
    }

    results = []
    best_model = None
    best_model_name = ""
    best_roc_auc = 0.0

    logging.info("Training models and computing performance benchmarks...")
    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test, name)
        results.append(metrics)

        if metrics["ROC-AUC"] > best_roc_auc:
            best_roc_auc = metrics["ROC-AUC"]
            best_model = model
            best_model_name = name

    # Print markdown summary table to console
    results_df = pd.DataFrame(results)
    print("\n" + "=" * 50)
    print("📊 MODEL BENCHMARK RESULTS")
    print("=" * 50)
    print(results_df.to_string(index=False))
    print("=" * 50 + "\n")

    # 5. Serialize Artifacts
    os.makedirs("../models", exist_ok=True)
    logging.info(f"Saving winning model ({best_model_name}) and pipelines to models/...")

    joblib.dump(best_model, "../models/best_model.joblib")
    joblib.dump(cleaner, "../models/cleaner.joblib")
    joblib.dump(fe_pipeline, "../models/fe_pipeline.joblib")

    logging.info("Pipeline execution completed successfully!")


if __name__ == "__main__":
    dataset_file = os.path.join("../data", "raw", "telco_churn.csv")
    if os.path.exists(dataset_file):
        run_training_pipeline(dataset_file)
    else:
        logging.warning(f"File not found: {dataset_file}. Please download the Telco Churn CSV into data/raw/.")
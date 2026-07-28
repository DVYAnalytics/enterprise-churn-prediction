"""
churn_cleaner.py
----------------
Automated data cleaning and missing value imputation pipeline.
Ensures zero data leakage between train and test distributions.
"""

import logging
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


class TelcoDataCleaner:
    def __init__(self):
        self.num_imputer_value = None
        self.cat_imputer_values = {}

    def fit(self, df: pd.DataFrame) -> "TelcoDataCleaner":
        """Calculates training statistics (median for numeric, mode for categorical)."""
        logging.info("Fitting TelcoDataCleaner on training partition...")

        # Coerce TotalCharges to float to handle whitespace strings safely
        total_charges = pd.to_numeric(df["TotalCharges"], errors="coerce")
        self.num_imputer_value = total_charges.median()
        logging.info(f"Learned TotalCharges median imputation value: {self.num_imputer_value:.2f}")

        # Compute mode for object/string columns
        cat_cols = df.select_dtypes(include=["object", "category"]).columns
        for col in cat_cols:
            if col not in ["customerID", "TotalCharges"]:
                self.cat_imputer_values[col] = df[col].mode()[0]

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applies learned cleaning metrics to incoming dataset."""
        df_clean = df.copy()

        # 1. Drop irrelevant identifier columns
        if "customerID" in df_clean.columns:
            df_clean = df_clean.drop(columns=["customerID"])

        # 2. Convert and impute TotalCharges
        df_clean["TotalCharges"] = pd.to_numeric(df_clean["TotalCharges"], errors="coerce")
        df_clean["TotalCharges"] = df_clean["TotalCharges"].fillna(self.num_imputer_value)

        # 3. Impute categorical columns with stored modes
        for col, mode_val in self.cat_imputer_values.items():
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].fillna(mode_val)

        # 4. Map binary target variable 'Churn' to integer
        if "Churn" in df_clean.columns:
            df_clean["Churn"] = df_clean["Churn"].map({"Yes": 1, "No": 0}).astype(int)

        return df_clean
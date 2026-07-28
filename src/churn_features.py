"""
churn_features.py
-----------------
Engineers domain features, performs One-Hot Encoding for categorical features,
and scales continuous variables.
"""

import logging
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


class ChurnFeaturePipeline:
    def __init__(self):
        self.scaler = StandardScaler()
        self.encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlyCost"]
        self.cat_cols = []

    def _create_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Constructs calculated interaction terms."""
        df_out = df.copy()
        # Interaction term: Average billing per month accrued over account lifetime
        df_out["AvgMonthlyCost"] = df_out["TotalCharges"] / (df_out["tenure"] + 1)
        return df_out

    def fit_transform(self, df: pd.DataFrame, is_training: bool = True):
        """Engineers interaction variables, encodes categories, and normalizes numeric values."""
        df_engineered = self._create_domain_features(df)

        if is_training:
            logging.info("Fitting feature scalers and categorical encoders...")
            self.cat_cols = [
                col for col in df_engineered.select_dtypes(include=["object", "category"]).columns
                if col != "Churn"
            ]

            cat_encoded = self.encoder.fit_transform(df_engineered[self.cat_cols])
            num_scaled = self.scaler.fit_transform(df_engineered[self.num_cols])
        else:
            cat_encoded = self.encoder.transform(df_engineered[self.cat_cols])
            num_scaled = self.scaler.transform(df_engineered[self.num_cols])

        # Reconstruct structured DataFrames with proper column alignment
        encoded_cat_names = self.encoder.get_feature_names_out(self.cat_cols)
        df_cat = pd.DataFrame(cat_encoded, columns=encoded_cat_names, index=df.index)
        df_num = pd.DataFrame(num_scaled, columns=self.num_cols, index=df.index)

        X_processed = pd.concat([df_num, df_cat], axis=1)

        if "Churn" in df_engineered.columns:
            return X_processed, df_engineered["Churn"]
        return X_processed
"""Data loading + the preprocessing ColumnTransformer for Telco churn.

Everything that *learns* from data (scaling, one-hot categories, imputation)
lives inside the ColumnTransformer so it can be fit on the training fold only —
no leakage, and the exact same transform is reused at prediction time.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

DATA = Path(__file__).resolve().parents[1] / "data" / "telco_churn.csv"

TARGET = "Churn"
DROP = ["customerID"]

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]


def load_data(path: Path | str = DATA) -> pd.DataFrame:
    """Load the raw CSV and fix the one well-known data-quality issue.

    `TotalCharges` ships as text with 11 blank values — all for tenure-0
    customers who haven't been billed yet. We coerce to numeric and fill those
    with 0 (a brand-new customer's total charge really is 0).
    """
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def split_xy(df: pd.DataFrame):
    X = df.drop(columns=DROP + [TARGET])
    y = df[TARGET]
    return X, y


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", categorical, CATEGORICAL),
    ])


def tenure_band(tenure: pd.Series) -> pd.Series:
    """Readable tenure buckets for EDA (not used as a model feature)."""
    return pd.cut(
        tenure,
        bins=[-1, 12, 24, 48, 60, np.inf],
        labels=["0-12m", "13-24m", "25-48m", "49-60m", "60m+"],
    )
